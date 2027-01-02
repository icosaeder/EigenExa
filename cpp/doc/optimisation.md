# EigenExa optimisation: plan and decisions

This document records the analysis, the architectural decisions and the
roadmap for making the C++ port of EigenExa (`EigenExa/cpp`) faster.
It continues `C++PORT.md` beside it in `cpp/doc` (cited below as *PORT*),
whose "Phase 8" lists the candidates collected during the port. The task
is in `optimisation-task.md`; paths below such as `prototype/` are
relative to `cpp/` (since 2026-12-15 the document, the task and the
prototype live in the repository, no longer in a repository of their
own). Every decision is discussed with Kon before it is
implemented. Status markers:

- **Agreed**: discussed and accepted.
- **Proposed**: suggested, waiting for review.
- **Open**: needs discussion before the relevant step starts.

Rules of work (from `optimisation-task.md`, "Code of Conduct"): small, observable and
testable steps; Kon reviews every change and is the only one who commits;
after 3 failed attempts to fix a step, or about 30 minutes of wall-clock
time, Claude stops and reports; long runs go to Kon's machines.

---

## 1. Goal and scope

1. Review the optimisation candidates of PORT, phase 8, look for further
   ones, and implement those that pay, without losing accuracy
   (track A).
2. Find out whether MRRR, or some of its ideas, can replace the
   divide-and-conquer on the pentadiagonal matrix T (track B). The
   tridiagonal MRRR at hand is `../pmrrr` (branch `int64-support`:
   `PMRRR_Int` is `int64_t` or `int`, chosen at build time).

Planning comes first: no library code changes before the analysis of a
track is written here and agreed.

## 2. Starting point

### Where the time goes

Kon's workstation, n = 10000, 2 x 2 grid, 2 threads per process (PORT,
section 6, "After phase 5", and step 5.0):

| stage                        | time [s] | share | dominated by                              |
|------------------------------|----------|-------|-------------------------------------------|
| reduction to pentadiagonal   | 20.7     | 50 %  | `multiplyMatrix` (v := A u), trailing update |
| divide and conquer           | 14.6     | 35 %  | the merges' `pdgemm`: 13.1 s, 88 % of the stage |
| back-transformation          | 6.4      | 15 %  |                                           |
| total                        | 41.7     |       |                                           |

At larger n the reduction's share grows: 52 % at n = 33000 (2 x 4), 63 %
at n = 46500 (1 x 8) (PORT, step 6.4).

Consequences:
- The reduction is the first target at every size measured so far.
- Replacing the D&C (track B) can save at most the D&C's share: about a
  third of the solve at n = 10000, less at larger n on one node. The
  phase 8 candidate for the merges' `pdgemm` attacks the same 13 s, so
  the two are judged against each other (step B4).
- These shares are from one node with few processes. On many nodes the
  communication of each stage scales differently, so the shares must be
  measured there before the ranking is final (step A0.3).

### Machines

| name        | cores                        | memory per node | use                                 |
|-------------|------------------------------|-----------------|-------------------------------------|
| sandbox     | Claude's VM, few cores       | small           | builds, smoke tests on one process  |
| workstation | 8 physical (Intel Core i9)   | 128 GiB         | the test suite; 2 x 2 grid, 2 threads |
| test queue  | 64 physical, one node        | 256 GiB         | short waiting time; medium n        |
| cluster, AMD   | 96 per node (2 x EPYC 9454)        | 380 GiB | normal queue                        |
| cluster, Intel | 64 per node (2 x Xeon Platinum 8358) | 250 GiB | normal queue                      |

On the cluster up to 1920 cores over several nodes can be requested; the
waiting time is unpredictable and can be a week or more for large
requests. Both cluster processors have AVX-512 and FMA (EPYC 9454 is Zen 4), so
one build target serves both queues (5.2.2, C1).

Consequence for the work: every step is developed so that the
workstation or the test queue can confirm it; cluster runs are batched
(several questions per submission) and never block the next step.

### Memory: the binding constraint

Kon (Q9): a large n has priority over time. The production matrix has
n = 575000 and is the bare minimum; 1M x 1M and beyond is the aim. The
cluster's policy now limits a job to 1920 cores (it was about 5000 when
the Fortran EigenExa could run this size, with enough processes to stay
below its int32 limit).

One local block is n^2 / p doubles; all blocks together 8 n^2 bytes:

| n       | all blocks of one matrix | present solver, 4.1 to 4.3 blocks (PORT, step 6.4) | A and Z only, 2 blocks |
|---------|--------------------------|-----------------------------------------------------|------------------------|
| 575000  | 2463 GiB                 | 10100 to 10600 GiB                                  | 4930 GiB               |
| 1000000 | 7451 GiB                 | 30500 to 32000 GiB                                  | 14900 GiB              |

1920 cores are 20 AMD nodes (7600 GiB) or 30 Intel nodes (7500 GiB).
**The production problem does not fit: it needs about 10100 GiB and
gets 7500** (confirmed by Kon, Q11). The budget
is 3.0 blocks before the operating system and MPI take their part. A
and Z are 2 blocks; the divide-and-conquer touches about 2.3 more (Q2
and U of the merges; PORT, section 1). So:

- with the present algorithm, n = 575000 on 1920 cores needs the D&C's
  workspace cut from 2.3 blocks to clearly below 1;
- an eigensolver for T that writes eigenvectors directly into Z, with
  O(n) workspace per process, needs 2 blocks: 4930 GiB, which fits
  with a third to spare, and 1M x 1M would need 40 AMD nodes instead
  of 85.

This turns the order of 5.2.3 around: what removes the D&C's workspace
comes first, whatever it does to the time; the percent-level items of
phase 8 come after.

## 3. Decisions

### O1. Order of work. **Agreed**

Track A first: A0 (tests and timers), then A1 (review of the phase 8
candidates). Track B's analysis (B1, B2) runs in parallel, on paper only.
No library code before the respective analysis is agreed.

### O2. Tests check mathematics, not the reference. **Agreed** (with section 5.1)

As PORT, phase 8, "Without the reference": the optimisations change the
arithmetic at rounding level, so the tests move from bitwise equality
with the Fortran to residual, orthogonality, eigenvalues of matrices with
a prescribed spectrum (also clustered and degenerate), and per-stage
invariants. This is step A0.1 and precedes every optimisation. Details
are proposed when the step starts.

### O3. Every optimisation is measured alone, before and after. **Proposed**

Each candidate gets a benchmark of its kernel alone where possible (as
`benchmark_reduction`), run in the same session, same configuration,
interleaved, best of the repeats (PORT's practice). A change that is not
measurably faster, or that makes the code harder to read for a gain
within the noise, is not taken.

### O4. Memory before time. **Agreed** (Q13)

Since n = 575000 does not fit into 1920 cores' memory with the present
D&C (section 2), the first goal of the whole work is a solver for T
without block-sized workspace. Route P (6.2.2) is tried first, in a
prototype (B3); the D&C in strips (6.2.3) is the fallback. The
percent-level candidates of phase 8 (5.2.2) follow afterwards. Step
A0.1 (tests without the reference) is needed by both routes and stays
first in track A.

## 4. Roadmap

Steps are split further when they start. *(done)* marks follow PORT's
convention.

**Track A: phase 8**

- A0 Base for measuring and testing
  - A0.1 Tests "without the reference" (O2): which tests exist, which
    are missing, proposal (section 5.1, *agreed*), then implementation
    in the steps A0.1a to A0.1f listed there.
  - A0.2 Timers per stage and per kernel, in the benchmark output, so
    that each later step has its numbers.
  - A0.3 Baseline on the three machines with these timers (Kon runs):
    workstation, test queue, and one cluster submission with several
    sizes and grids.
- A1 Review of the candidates of PORT, phase 8 (section 5.2,
  *proposed*): for each the mechanism, the expected gain, the effect on
  accuracy, and how to measure it. The order below is the one before
  the review; section 5.2.3 revises it.
  Preliminary order, by expected gain against effort:
  1. architecture flags and FMA contraction (PORT, D18);
  2. reduction, `multiplyMatrix` (today 1.16 times slower than the
     reference's kernel), then the other parts of the reduction;
  3. D&C, the merges' `pdgemm` (structure of U);
  4. back-transformation: the m x m triangle of S, overlap of
     communication and computation;
  5. small ones: `CachePadding` on x86, `MPI_Allreduce` for long
     vectors, one parallel region in the reduction, D&C memory, the
     rank threshold in `compute_u` (numerics, not speed).
- A2 Further candidates, found by reading the kernels: hypotheses so
  far are the block sizes of the reduction and the back-transformation,
  the D&C's leaf size and the layout of Q, and the balance of processes
  against threads per node.
- A3 Agreed list and order; then one roadmap step per optimisation.

**Track B: the eigenproblem of the pentadiagonal T (MRRR first, then route P, BI2)**

- B1 *(done: section 6.1)* Literature: MRRR's theory (relatively robust representations,
  differential qd transformations, twisted factorisations); block and
  twisted factorisations of banded matrices; bisection for banded
  matrices; published attempts beyond tridiagonal. Result: section 6.
- B2 *(done: section 6.2, proposed)* Feasibility note with cost models at Kon's sizes, for at least:
  1. MRRR on the band itself;
  2. a hybrid: eigenvalues by bisection with banded Sturm counts,
     eigenvectors from twisted factorisations of the band, clusters
     treated separately;
  3. pentadiagonal to tridiagonal, then `pmrrr`, with the additional
     back-transformation that EigenExa's design avoids.
  Questions to answer for each: accuracy (orthogonality in clusters),
  flops and their BLAS level, parallel scaling, memory.
  Known obstacles to examine (Claude's expectation, not yet checked
  against the literature): the representation theory behind LDL^T is
  specific to bidiagonal factors; so is the stability proof of the qd
  transformations; and a pentadiagonal matrix can have double
  eigenvalues without splitting, which no shift separates.
- B3 *(done: section 6.3; all three criteria met)* Serial prototype of route P outside the library (Python; section
  6.2.6: experiments E1 to E4 and the criteria), then a C++
  micro-benchmark of its kernels.
- B4 *(done)* Decision with Kon: go (Q16). The design of route P in
  the library is section 6.4.

**Implementation of route P** (section 6.4.5, steps S0 to S13; table and
progress in 6.4.5 and 6.4.7)

S0 to S12 *(done)*: the stage `BisectAndInvIter` (BI2: bisection and
inverse iteration, B I I = B I², named like MR³; "B&II" until 2026-12-21,
see 6.4.2, "Renamed after S11") in the library,
an option of `PentaSolver` beside the D&C, distributed, with the
bisection tree, batched counts and the memo of the isolations (S12).
S13, runs at scale and the automatic choice between the D&C and BI2,
follows after the list below.

**Next: everything that does not depend on the cluster** (agreed with
Kon on 9 December 2026; it gathers the open items of track A and of
PORT's phase 8, which were spread over the two documents). One step per
item, each for Kon's review, in this order:

1. A0.1c: tests of the whole solver on the matrix families, without the
   reference.
2. A0.1d: tests of the reduction with the back-transformation, and of
   the back-transformation alone, without the reference (properties:
   T has A's eigenvalues, Q^T A Q = T).
3. A0.2: timers inside the stages, in the benchmark output (5.2.5): the
   reduction's parts (v := A u, trailing update, panel work,
   communication); the D&C's `pdgemm` with its flops and rate; the
   back-transformation's parts; a memory bandwidth measurement in the
   run's own configuration. Decided in Q34, in five steps:
   - A0.2a: all times only with `Options::logTimings`, the stage times
     and BI2's parts (which were measured always);
   - A0.2b: the reduction's parts;
   - A0.2c: the back-transformation's parts;
   - A0.2d: the D&C's parts and its `pdgemm` flops;
   - A0.2e: the benchmark's bandwidth measurement and the rates per
     stage.
   The first baseline with them (Kon, Varuna): 5.2.5, "Baseline".
4. N4: the D&C's deflation statistics (the non-deflated fraction per
   merge, the flops actually done).
5. C1: a CMake option for the architecture flags (e.g. `x86-64-v4`,
   native, none) and the FMA default reconsidered (D18); the first
   build with FMA, checked with the tests of 1 and 2. *(done; default
   `NONE`, Q35)*
6. C7: the back-transformation reduces only the m x m triangle of S;
   its 6 timing slots go.
7. C2: v := A u written as plain loops, judged by a kernel benchmark at
   a small n (in cache) and a large n (bound by memory) against today's
   kernel; the kernel variants and `EIGENEXA_REDUCTION_KERNEL` go.
   *(done, with panels of columns: 5.2.2, C2)*
8. Without the reference: the lockstep tests and the reference's shims
   go wherever 1, 2 and 7 have replaced them by tests of the
   mathematics.
   *(done; Kon: all tests pass on both platforms)* Decided with Kon:
   `test_reduction_invariants`
   on the lockstep grid set (P7: 10 grids x 1, 2, 3 threads, in every
   build) in place of its runs on 1, 2, 4 and 6 x 2; gone:
   `test_pentadiagonal_reduction` (lockstep, reduction),
   `test_back_transformation` (bit for bit against `trbakwy`),
   `tests/support/ReferenceSums`, the shim's 9 routines of the
   reduction's parts (`prd_init`, `prd_panel_load`, `prd_panel_store`,
   `prd_compute_u`, `prd_au`, `prd_compute_v`, `prd_local_2update`,
   `common_2update`, `prd_final`) and `Reference.hpp`'s declarations of
   `trbakwy` and `trbakwy_datacast`; `PentadiagonalReduction` and
   `BackTransformation` have no `protected` members any more. Stay (P6,
   P3, D26): the D&C's lockstep test (Kon: it costs little), the
   comparison with `eigen_sx`, `tree_reduction`, the reference
   comparisons of `scaling` and `vector_redistribution`, and
   `reference_smoke`, `_layout`, `_grid`.
9. C3: the trailing update (one `dgemm` on [u v], larger tiles), only if
   3's timers on the workstation show it well below the BLAS-3 rate.
   *(dropped, Kon: it is not: 5.2.2, C3)*
10. C9: `CachePadding`, a sweep of the solve time over consecutive n on
    the workstation (a measurement, looking for outliers).
    *(measured: no outlier of `CachePadding`; found the D&C's unpadded
    ldq, fixed by C9b: done, 5.2.2, C9)*
11. C12: `compute_u`'s rank threshold, a numerical question for Kon to
    decide by what 1 and 2 show on the families with dependent pairs.
    *Moved forward* (A0.1c's finding): right after 2, as the fix of the
    reduction's dependent pairs: nearly dependent (A0.1c), and exactly
    dependent, i.e. A already tridiagonal and the unscaled all-ones
    matrix (A0.1d). *(done: Q33; the step in 5.2.2, C12)*
12. Kon's table at n = 10000 re-run on Varuna, with S12, pinned threads
    and the build of 5: the starting point of S13's automatic choice.
    *(done: 5.2.5, "After the workstation roadmap")*
    (A first baseline after A0.2: 5.2.5, "Baseline"; Kon repeats it when
    the items before are in.)
13. The roadmap in this document: this list *(done with its writing)*.

**Then, with the cluster**: S13 (runs at scale, the automatic choice
between the D&C and BI2; plan in 6.4.7, *agreed* (Q36 to Q39): S13a to S13d); A0.3 (the baseline on the three machines,
with N1 AOCL on the AMD nodes, N2 processes x threads pinned, N3 block
sizes); C4, C8, C10 as A0.3 shows; then PORT's phase 9 (cleanup of the
public interface).

**Still open from earlier**: the licence of the QD library (Kon checks);
a second safety net for BI2 in the manner of LAPACK's `dstein`, after
S13.

## 5. Track A: analysis

### 5.1 Tests without the reference (step A0.1). **Agreed** (Q2 to Q5)

#### What exists (`cpp/tests`, 22 programs, about 8000 lines)

Three groups, by what happens to them once a stage's arithmetic changes:

1. **Independent of the reference; stay as they are.** Infrastructure:
   `math`, `block_cyclic` (against ScaLAPACK's index tools),
   `local_layout`, `process_grid`, `log` and the failure modes,
   `mpi_smoke`, `mpi_wrappers`, `integer_width`, `digest`,
   `install_tree`, `matrix_generator` (with its Python twin),
   `verification`, `large_leading_dimension`. Stages: `scaling` and
   `vector_redistribution` check known answers (the exponent, the
   expected values at the expected places); the reference is only an
   additional comparison in them.
2. **The whole solver**, `penta_solver`: residual and orthogonality
   below 1e-12 for the test matrix, n = 1 .. 400, several block sizes,
   magnitudes 1e-150 .. 1e100, both grid orders; the bitwise comparison
   with `eigen_sx` is an addition that goes.
3. **Only against the reference; nothing is left of them without it:**
   `pentadiagonal_reduction` and `divide_and_conquer` (lockstep, part by
   part, on 10 grids x 3 thread counts), `back_transformation`,
   `tree_reduction`, and `reference_smoke`, `reference_layout`,
   `reference_grid`.

#### What is missing

- **G1. The stages have no mathematical tests.** All knowledge about
  the reduction, the D&C and the back-transformation taken alone is in
  group 3. After the first optimisation of a stage, only the
  whole-solver test would notice an error there, without saying where.
- **G2. One spectrum.** Every accuracy check uses the test matrix with
  i.i.d. entries: a semicircle spectrum with well-separated eigenvalues
  (PORT, section 3, item 1, announces the others "later"). Clusters and
  exact multiplicities, where the D&C deflates and where MRRR-like
  methods are delicate, are only met by the D&C's lockstep cases
  (clustered, deflating, split, identity), i.e. in group 3. The special
  inputs of the reduction (zero, banded, all ones: D23) likewise.
- **G3. The tolerances do not see a loss of accuracy.** The limit is
  1e-12 for both measures; the solver reaches a residual of about 4e-15
  and an orthogonality of about 1e-16 (PORT, section 6). An
  optimisation could lose two to four digits unnoticed. "Does not hurt
  the accuracy" needs numbers that are recorded and compared, not a
  pass.
- **G4. The measures average.** Both are Frobenius norms over all
  vectors: `||A Z - Z diag(w)||_F / ||A||_F` and `||Z^T Z - I||_F / n`.
  One bad eigenvector among n, or one pair that is not orthogonal,
  changes them by a factor of order 1/sqrt(n) to 1/n of its own size.
  Errors in clusters are of exactly this kind.
- **G5. Eigenvalues against a known answer** are checked only by hand
  (`eigenexa_check.py` against NumPy, for the test matrix). Note that
  small residual and small orthogonality error together already bound
  every eigenvalue error by about `||R|| + ||A|| ||Z^T Z - I||`
  (A is then close to Z diag(w) Z^T; Weyl), so this is a second,
  independent check rather than a gap in principle; the ascending order
  of w is not implied and is not checked anywhere without the reference.

#### Proposal

**P1. Measures** (`support/Verification`): add
- the worst vector: `max_i ||A z_i - w_i z_i||_2 / ||A||_F`;
- the worst pair: `max_{i,j} |(Z^T Z - I)_{ij}|`;
- w ascending (a plain check);
- for known spectra: `max_i |w_i - lambda_i| / max_i |lambda_i|`
  (D8's measure, now inside the C++ tests).
The first two come from the matrices that the computed measures form
anyway (O(n^3), for test sizes). For large n the sampled estimates
stay; they cannot give maxima, so large runs report the Frobenius
measures only (to discuss if the maxima are wanted there too: O(n^2)
per checked vector, so a random subset of vectors is affordable).

**P2. Matrices with a known spectrum** (`support/TestMatrix`). Two
kinds:
- *Prescribed spectrum*, A = Q diag(lambda) Q^T. Two ways to get Q:
  - (a) Q = H_1 ... H_k, k Householder reflectors with vectors from the
    existing hash generator (k about 3). With Q = I - P U^T (compact
    WY; U the n x k reflector vectors, P = U S), R = diag(lambda) U and
    G = U^T diag(lambda) U:
    `A_ij = lambda_i delta_ij - p_i . r_j - r_i . p_j + p_i^T G p_j`
    (p_i, r_i: rows of P, R). After O(n k^2) operations that every
    process does for itself, each element costs O(k) and is computed
    independently, as for the present test matrix: any n, any grid, no
    communication, no extra memory, so it also serves the large runs.
    A is diag(lambda) plus a matrix of rank 2k: dense, but special.
  - (b) Q from the QR factorisation of the test matrix, A formed
    serially with LAPACK/BLAS on every process: a "generic" Q, O(n^3)
    and n^2 memory per process, so only for test sizes.
  Claude's recommendation: (a) for everything, and (b) in addition for
  a few small cases if Kon considers the structure of (a) too special.
  Rounding in forming A moves the eigenvalues by a few eps ||A||, well
  inside the tolerance n eps.
- *Analytic*: a dense matrix whose eigenvalues are known in closed
  form and whose entries are exact, e.g. A_ij = min(i, j) + 1 (0-based)
  with lambda_k = 1 / (4 sin^2((2k - 1) pi / (4n + 2))), k = 1 .. n.
  The reference's benchmark has matrix types of this kind
  (`benchmark/mat_set.f`, `w_test.f`); to look at when the step starts.

Spectra for the prescribed kind (each for several n, with eigenvectors
checked by residual and orthogonality only, since they are not unique
in clusters):

| name       | lambda                                                        | exercises                         |
|------------|---------------------------------------------------------------|-----------------------------------|
| uniform    | equally spaced in [-1, 1]                                     | the plain case                    |
| geometric  | +- kappa^(-i/(n-1)), kappa = 1e8, 1e16                        | many magnitudes, crowding at 0    |
| cluster    | m values within delta of 1 (delta = 1e-6, 1e-10, 1e-14), the rest equally spaced | one tight cluster    |
| pairs      | pairs lambda, lambda (1 + 1e-12)                              | near-double eigenvalues           |
| degenerate | three distinct values -1, 0, 1, a third of n each             | exact multiplicities, deflation, splitting of T |
| identity   | all equal                                                     | the extreme of the above          |
| low rank   | r non-zero values (r = 1, 2, 5), the rest exactly 0           | rank deficiency                   |

Double and near-double eigenvalues ("pairs", "degenerate") matter for
track B in particular: a pentadiagonal T can have them without
splitting.

**P3. The whole solver** (`penta_solver`): the present cases, plus the
families of P2 with all measures of P1; the comparison with `eigen_sx`
goes (with the last lockstep test, see P6).

**P4. The stages, by invariants** (answers G1; no reference):
- *Reduction with back-transformation*: reduce A to T, apply the
  back-transformation to Z = I, which gives Q explicitly; then
  `||A Q - Q T||_F / ||A||_F` and the orthogonality of Q (with their
  maxima). This checks T and the reflectors against each other, on the
  special inputs too (zero, banded, all ones). For small n in addition
  the eigenvalues of T (serial LAPACK on the band) against those of A
  (serial `dsyevd`). Trace and Frobenius norm of T against A's stay as
  cheap checks.
  Comparing T itself with the reference's within a tolerance would not
  work: T is not determined by A up to rounding (with two columns
  reduced at a time, the pair of reflectors is fixed only up to a 2 x 2
  orthogonal transformation, and D23 changes it further), so invariants
  are the right tool.
- *Back-transformation alone*: with arbitrary reflectors (columns of a
  test matrix, normalised by the stage), Q stays orthogonal, and
  applying it to Z equals applying the reflectors one by one serially
  (small n).
- *D&C alone*: pentadiagonal T generated directly, the present kinds
  (random, tridiagonal, split, deflating, clustered, identity, reduced)
  plus banded matrices with prescribed near-multiple eigenvalues; the
  measures of P1 with T in place of A, and the eigenvalues against
  serial LAPACK on the band. The test can write T (d, e, and the
  eigenvalues) to a file with the existing `RawFile`: track B's
  prototype (B3) then works on exactly the same matrices.

**P5. Tolerances from measured numbers** (answers G3). Each test prints
its worst measures per family in its summary line. Kon runs the suite
once on the workstation with the code as it is; the numbers go into a
table in this document (the accuracy baseline), and each tolerance
becomes a small multiple (proposed: 10) of the worst value measured for
its family, in units of eps (or n eps where the measure grows with n).
From then on a loss of one digit fails a test. The large runs of step
A0.3 record the same measures for the benchmark sizes.

**P6. The lockstep tests** stay untouched and keep running in builds
with the reference as long as their stage's arithmetic is unchanged.
The step that first changes a stage's arithmetic removes that stage's
lockstep test (and the shim routines only it uses) in the same
delivery, after P4's test of that stage has passed before and after the
change. `tree_reduction` goes when the last user of the reference's
summation trees goes (D26).
*Applied late* (roadmap item 8): C12 and C2 changed the reduction's
arithmetic and C7 the back-transformation's (at rounding level, for
3 or more grid columns), but their lockstep tests were adapted instead
of removed; item 8 removes them (Claude's oversight, found when Kon
asked for item 8).

**P7. Processes and threads.** The mathematical tests run on the grids
of the lockstep tests (1, 2, 3, 4, 5, 6, 8, 10, 12, 20 processes) with
1, 2 and 3 threads, since the paths differ by grid shape; they are far
cheaper than the lockstep drivers. PORT's rule on who runs what stays
(section 3, item 8): Claude builds and smoke-tests on one process, Kon
runs the suite.
Since item 8: `test_reduction_invariants` (P4) and the D&C's lockstep
test are registered on this grid set (`eigenexa_add_grid_test`,
`<name>.np<p>.threads<t>`). The other mathematical tests keep their
runs for now (Kon runs everything on Varuna; on macOS `quicktest`
skips the grid-set runs on 4 or more processes).

One property is not a matter of taste and must survive every
optimisation: where processes take decisions from floating-point
values (the D&C's deflation, D26), all processes must compute the same
bits, or they disagree about the structure of the merge. A1 marks the
candidates that touch such values.

#### Steps (each a delivery for Kon's review)

- A0.1a P1: the new measures, tested in `test_verification` (known
  answers: a deliberately spoilt vector and a deliberately
  non-orthogonal pair must show in the maxima at their full size).
  *(done)*: `Verification::worstResidual`, `worstPair`,
  their sampled versions `sampledWorstResidual`, `sampledWorstPair`
  (over k columns chosen at random, all for k >= n, O(k n^2)),
  `ascending`, `eigenvalueError`; NaN propagates into every measure
  (also across processes, where `MPI_MAX` alone would leave it to the
  MPI library). `residualMatrix` and `gramMatrix` are now shared by the
  Frobenius and the worst-case measures; `relativeResidual` and
  `orthogonalityError` compute exactly as before. `test_verification`:
  the worst cases against a serial computation by the definitions
  (relative 1e-12), the sampled ones over all columns equal to them and
  over a third at most as large; LAPACK's eigenvectors at rounding level
  (n = 100: worst residual 3e-16, worst pair 2.8e-15); z_5 := z_5 +
  1e-6 z_6 gives a worst pair of 1.00e-6 against an orthogonality of
  1.41e-8 (the factor n / sqrt(2) of G4), and the worst residual
  1e-6 |w_6 - w_5| / ||A||_F, both within a relative 1e-6; a NaN in Z
  makes all four worst-case measures NaN; `ascending` and
  `eigenvalueError` on known answers. Claude's runs (cloud sandbox,
  Ubuntu 24.04, GCC 13.3, Open MPI 4.1.6, Netlib ScaLAPACK, no
  reference): `test_verification` passes on 1, 2, 3, 4 and 6
  processes, the whole CTest suite (76 tests) passes, no warnings with
  `-Wall -Wextra`.
  Kon's run on the workstation (ILP64 build, icpx, MKL 2026.2,
  `MKL_CBWR=COMPATIBLE`), n = 100: LAPACK's eigenvectors give a worst
  residual of 2.70e-16 and a worst pair of 2.9e-15 to 3.1e-15 (the
  Frobenius measures 1.6e-15 and 1.7e-16); the spoilt vector gives
  exactly the values of Claude's run (worst pair 1.00e-6 against
  orthogonality 1.41e-8, worst residual 2.68e-9), on 1, 2 and 4
  processes. All tests pass on macOS and on GNU/Linux.
  Kon's runs: macOS all tests pass. On the workstation (oneAPI 2026.2.1,
  MKL 2026.2) `penta_solver` and `divide_and_conquer.np20` failed their
  bit-for-bit comparisons with the reference by rounding-level
  differences, the same cases every run, also without A0.1a's changes.
  Cause: MKL without its reproducible mode may take different code paths
  for the same call depending on the alignment of the arrays (and on its
  version), and the port and the reference pass arrays at different
  addresses. With `MKL_CBWR=COMPATIBLE` all of them pass (the earlier
  passing runs probably had it set in the shell). Fix (Kon's request):
  the CMake cache variable `EIGENEXA_TEST_MKL_CBWR` (default
  `COMPATIBLE`, empty: not set) puts `MKL_CBWR` into the environment of
  every CTest test (`eigenexa_set_test_environment()` at the end of
  `tests/`, `benchmarks/` and `examples/CMakeLists.txt`); the library
  and the benchmarks run outside CTest are not affected; README updated.
  Claude's check: all 76 tests carry the variable, their other
  environment entries are unchanged, an empty value removes it, and the
  suite passes.
  Consequence for the plan: every comparison that relies on bits being
  equal across two calls of MKL needs this mode. The digests of L10
  (6.4.2) compare runs of the same code on different grids; they need it
  too, or must be confined to arithmetic of our own.
- A0.1b P2: the generators and their test.
  *Finding before implementation:* generator (a) makes a weak test. Q
  differs from I by a matrix of rank k, so every eigenvector of
  Q diag(lambda) Q^T is a unit vector plus a perturbation of about
  sqrt(k / n): A is diag(lambda) plus a small low-rank part. Measured at
  n = 600 (participation ratio 1 / sum_i z_ij^4 of the eigenvectors: 1 for
  a unit vector, about n / 3 for a generic one): (a) with 3 reflectors
  1.0, with 10 reflectors 1.1; (b) 201. The D&C would deflate almost
  everything, and clusters would sit in decoupled unit vectors.
  *Proposed instead (Q21):* (c) Q = S H_1 H_2 H_3, S the orthogonal sine
  transform, S_ik = (2 / (n+1))^{1/2} sin(pi (i+1)(k+1) / (n+1)), with the
  argument (i+1)(k+1) reduced modulo 2(n+1) in integers before the sine
  (Q^T Q - I: 8e-16 at n = 600, 7e-16 at n = 5000; without the reduction
  2.5e-14 and 1.9e-13), and three hashed Householder reflectors.
  Participation 389 (minimum 325) at n = 600. Every element of Q costs
  O(k) after the n x k matrix S P is formed (O(n^2 k), on every process;
  the limit of the generator: n up to a few tens of thousands); every
  process forms its part of A = Q diag(lambda) Q^T by `dgemm` over the
  inner index in blocks, 2 n^3 / p flops, O(256 n) memory, no
  communication. (c) replaces (a) and (b); the analytic matrix stays.
  **Agreed** (Q21).
  *(done)*: `tests/support/KnownSpectrum.hpp/.cpp`:
  `Spectrum` (the families: uniform; geometric 1e8, 1e16; cluster of
  max(n/10, 2) within 1e-6, 1e-10, 1e-14; pairs 1e-12 apart; exact double
  eigenvalues; -1, 0, 1 a third each; identity; rank 1, rank 5; gaps at
  all scales 1 .. 1e-18), `KnownSpectrumMatrix` (generator (c)) and
  `MinMatrix` (min(i, j) + 1, eigenvalues in closed form);
  `test_known_spectrum`. Properties to keep in mind: A is symmetric only
  up to rounding (the solver reads the upper triangle), and its last bits
  depend on the process grid (different `dgemm` shapes); comparisons of
  bits across grids keep using `TestMatrix`.
  Accuracy of the generator, measured in extended precision (cluster
  1e-6, n = 100): entries within 1.6 eps of the exact Q diag(lambda) Q^T,
  eigenvalues of the computed A within 1.0 eps of lambda. Through DSYEVD
  the eigenvalue errors are 4e-16 to 1.5e-14 at n = 100, almost all of it
  DSYEVD's own (10 eps with OpenBLAS, 68 eps with Netlib LAPACK for that
  case); D8's n eps is too tight for n = 2, 3 (errors up to 11 eps
  whatever n), so this test uses 2 n eps, at least 32 eps. Q at n = 100:
  Q^T Q - I 6.7e-16, median participation ratio 55.9 (n / 4 required).
  Cost in Claude's sandbox (1 process, Netlib BLAS at about 2 GFLOP/s):
  constructor 0.27 s, the whole A 60 s at n = 4000 (2 n^3 flops in
  `dgemm`; with MKL one to two orders of magnitude less).
  Claude's runs: `test_known_spectrum` passes on 1, 2, 3, 4 and 6
  processes; the whole suite (79 tests) passes; no warnings.
  Kon's run on the workstation (ILP64, MKL 2026.2, `MKL_CBWR=COMPATIBLE`,
  1, 2 and 4 processes): all checks pass; Q and its participation
  exactly as in Claude's run; eigenvalue errors at n = 100 from 2.8e-16
  (rank 5) to 1.47e-14 (cluster 1e-6, 66 eps: the same case as with
  Netlib LAPACK, so it is that matrix's, not one library's), i.e. the
  largest at a third of the tolerance 4.4e-14. (symmetry, the element
  formula against the product formed serially, the spectrum against
  serial `dsyevd`); a Python twin only if Kon wants it.
- A0.1c P3: `penta_solver` on the families.
  *(done; Kon's review OK, all tests pass on both platforms)*:
  `tests/test_penta_solver_families.cpp` (a
  program of its own, beside `test_penta_solver`, whose comparison with
  `eigen_sx` goes in item 8 of the list in section 4). The whole solver,
  with the D&C and with BI2, on every family of `Spectrum::families()`
  (seed 1), on `MinMatrix` and on the random test matrix (eigenvalues by
  serial `dsyevd`); n = 1, 2, 3, 7, 63, 64, 65, 130, 200, both grid
  orders; the measures of P1 (worst residual, worst pair, both
  Frobenius measures, ascending, eigenvalue error against the known
  eigenvalues). Modes as `test_band_eigensolver`: default (worst values
  per solver and matrix) and `--n N`. CTest: 1, 2, 4 processes and 6 x 2
  threads, 4 to 12 s each.
  - Tolerances, 10 times the worst over Claude's runs on 1, 2, 4 and 6 x 2
    (the known flaw below left out), rounded up: worst residual 3e-14
    (measured 2.3e-15, rank 5), worst pair 7e-14 (6.7e-15, rank 1,
    BI2), residual 5e-14 (4.2e-15), orthogonality 2e-14 (1.1e-15, rank
    1, BI2); eigenvalues A0.1f's 2 n eps, at least 32 eps (measured 3.3
    n eps at n <= 3, under the floor, and 0.24 n eps from n = 63 on). To
    be confirmed by Kon's runs, as in A0.1f.
  - **Finding: the reduction's nearly dependent pairs.** On some
    clustered or degenerate spectra the residual is far above the
    solver's level while the eigenvalues and the orthogonality are fine:
    cluster 1e-14, n = 65 (1, 2, 4 processes) and n = 63 (4 processes),
    worst residual 3.4e-13, residual 6.5e-13, eigenvalue error 3.7e-14
    (2.6 n eps); degenerate, n = 130, seed 9, one process and one
    thread, residual 2.1e-11 (beyond even the benchmark's 1e-12). In a
    scan of 13 families x 10 seeds x 9 sizes on one process and one
    thread: 8 of 1170 solves, all clustered or degenerate. Both
    eigensolvers give the same residual to three digits, the generated A
    is right (symmetric to 1e-16, Q orthogonal to 4e-16), and T's
    eigenvalues agree with A's to 2e-15, as does the D&C's residual on T.
    With Q formed explicitly (the back-transformation applied to I),
    ||A Q - Q T|| / ||A|| is 2.1e-11 with one thread, almost all in
    column 2 of Q, and 2.0e-15 with two; Q orthogonal to 2e-14 in both:
    T lacks an entry of the pair that makes its last columns. It depends
    on the rounding (threads, grid, compiler and libraries): Kon's
    workstation (icpx, MKL) shows the cluster case on 4 processes with
    one thread, residual 6.402e-13, with the port and with the
    reference's `eigen_sx` alike, so it is inherited from EigenExa;
    macOS shows neither case. Claude's reading (to be confirmed in
    A0.1d and the fix): the reduction decides from a rounded s22 whether
    the second reflector of a pair exists (D23); in nearly dependent
    pairs rounding decides, and a dropped remainder of about 1e-11 is
    lost from T. Kon recalls that upstream EigenExa has Kahan summation
    as an option (off by default); more accurate sums would move the
    edge, not remove it. This is the territory of C12, which moves
    forward: A0.1d next (the invariant locates it), then the fix as a
    step of its own (Kon).
  - Until the fix, the test printed the measures the flaw affects (worst
    residual, residual, eigenvalue error) on the families where it was
    seen (cluster 1e-14, degenerate) as "known" instead of failing
    (Kon). *Since C12* (Q33) these families are checked as all others,
    and the test has two more inputs, A already tridiagonal and the
    all-ones matrix (A0.1d's finding).
- A0.1d P4, reduction with back-transformation, and back-transformation
  alone.
  *(for Kon's review)*: `tests/test_reduction_invariants.cpp`.
  1. Reduction with back-transformation: A reduced to T, the
     back-transformation applied to Z = I gives Q; with A, Q and T
     gathered on every process: ||A Q - Q T||_F / ||A||_F (and the column
     of Q where it is largest), ||Q^T Q - I||_F, trace and Frobenius norm
     of T against A's, and up to n = 400 the eigenvalues of T (serial
     `dsyevd` on the dense T) against A's (prescribed, or `dsyevd`).
     Matrices: the 13 families (seed 1), `MinMatrix`, the random test
     matrix, and special inputs: zero, all ones, A already pentadiagonal,
     A already tridiagonal. Block sizes 48/128 (the solver's defaults)
     and 4/16.
  2. Back-transformation alone: arbitrary reflectors (columns of a test
     matrix, rows 0 .. i - 2, the rows below zero as the reduction leaves
     them; the stage's blocks read row i - 1 too, so a nonzero there
     changes Q), with scalars that make each reflector orthogonal (sigma_i
     = -||v_i||^2 / (2 v_i(i - 2)), so that the stage's beta_i = -2 /
     ||v_i||^2): Q orthogonal, and Q equal to the product of the
     reflectors formed serially in the stage's order (column 2 first);
     block sizes 1, 5, 16, 128.
  n = 1 .. 200 and both grid orders as A0.1c; `--n N` one size, one line
  per matrix and block sizes. CTest: 1, 2, 4 processes and 6 x 2
  threads, 5 to 12 s each.
  - Tolerances in units of max(n, 32) eps (the measures grow with n), 10
    times the worst over Claude's runs (1, 2, 4 processes, n = 2 .. 400,
    the known flaws left out), rounded up: ||A Q - Q T|| 2 (measured
    0.16), ||Q^T Q - I|| 12 (1.13, at n = 7), trace 5 (0.41), Frobenius
    norm 2 (0.18), eigenvalues of T 6 (0.56), back-transformation alone
    against the serial product 1 (0.09). The back-transformation agrees
    with the serial product to 1.5e-15 up to n = 400.
  - Kon's review: OK; on macOS `reduction_invariants.np4` failed:
    min(i, j) + 1, n = 63, blocks 4/16, ||A Q - Q T|| 6.2e-14 (4.4 units,
    worst in column 49), 30 times any other matrix on either machine.
    Kon: adjust the tolerance. It is now 10 units rather than 10 times
    4.4, since 44 would let the flaw at A0.1c's size (cluster 1e-14, n =
    65: 46 units) pass unmarked; the value may be a mild case of the
    nearly dependent pairs, so the tolerance is to be tightened again if
    the fix brings it down.
  - **Finding: exactly dependent pairs.** Besides A0.1c's nearly
    dependent pairs (here: cluster 1e-14, ||A Q - Q T|| 6.6e-13, column
    3), the reduction fails on two special inputs:
    - A already tridiagonal: on every grid and with both block sizes,
      ||Q^T Q - I|| up to 4.5 and ||A Q - Q T|| about 1; from n = 20 on
      even T's eigenvalues are wrong (relative error about 0.1); the
      whole solver returns residuals of 0.7 to 1.2 for n = 5 .. 130 (a
      scratch program, 1 and 4 processes, 1 and 2 threads). A banded
      (pentadiagonal) A is fine (||A Q - Q T|| 3.9e-16). Presumably
      inherited from the reference, as the port equals it bit for bit in
      computeReflectors on the lockstep test's banded and rank-deficient
      cases; not yet checked directly, since no lockstep case is
      tridiagonal.
    - The unscaled all-ones matrix: Q not orthogonal (2.9e-2 at n = 65,
      blocks 48/128) or NaN (n = 130, blocks 4/16), where the reference
      gives NaN (D23); the whole solver, which scales A first, is fine on
      it (residual 3e-15 to 4e-15).
    All three are the reduction's handling of dependent pairs (Gram
    pivots t11, s22 that are zero, negative or nearly zero; the masks of
    `computeReflectors`, D23): the fix step after A0.1d (C12, moved
    forward) takes all three, and adds the tridiagonal and all-ones
    inputs to A0.1c's families test.
  - Until the fix, on the four matrices concerned (cluster 1e-14,
    degenerate, tridiagonal, all ones) a measure beyond its tolerance was
    printed as "known" instead of failing, as in A0.1c. *Since C12*
    (Q33) they are checked as all others. The tolerance of ||A Q - Q T||
    stays 10 units until Kon's run on macOS shows whether C12 brought
    min(i, j) + 1 down (in Claude's sandbox it is 1.2e-15 to 1.9e-15
    after C12, on 6 x 2 threads 1.24e-15 before and after).
- A0.1e P4, D&C alone, with the export of T.
  *(done)*: `tests/test_band_eigensolver.cpp`. An eigensolver
  for T has the interface of `DivideAndConquer::solve`; the list
  `solvers()` holds the D&C now and gets route P's stage in S5, which is
  then held to the same checks. Matrices: T from the port's reduction of
  every `Spectrum` family, of `MinMatrix` and of the random test matrix
  (reference eigenvalues: the prescribed ones, or DSYEVD of A), and eight
  kinds generated band by band (random, tridiagonal, split at the leaves,
  deflating, clustered, glued Wilkinson-type, identity, zero diagonal;
  DSYEVD of the dense T). Measures: worst residual, worst pair, both
  Frobenius measures, ascending, eigenvalue error, info. Provisional
  tolerances (A0.1f replaces them): 1e-13 for the vector measures,
  2 n eps (at least 32 eps) for the eigenvalues. Modes: default (n = 1
  .. 200, both grid orders; rank 0 prints the worst values per matrix),
  `--n N` (one size, one line per matrix), `--n N --export DIR` (writes
  d, e, f and the eigenvalues per matrix; `prototype/penta.py`
  `load_band` reads them). CTest: 1, 2, 4 processes, and 6 processes with
  2 threads each.
  Claude's runs (sandbox, Netlib LAPACK): passes on 1, 2, 3, 4, 6
  processes and on 6 x 2 threads; the whole suite (83 tests) passes;
  about 3 s per run. The D&C's worst values over n = 1 .. 200 and both
  orders, all 23 matrices: worst residual 0 to 7.9e-16, worst pair 2.0e-15
  to 5.2e-15, residual up to 1.9e-15, orthogonality up to 4.5e-16,
  eigenvalue error up to 6.4e-15 (tridiagonal).
  First run of route P's prototype on the library's own T (exported at
  n = 200): worst pair 3.0e-16 (reduced random) to 1.1e-15 (reduced
  degenerate, 3 groups of up to 67), residual 1.4e-16 to 9.1e-16, against
  the D&C's 2.4e-15 to 3.7e-15 worst pair on the same matrices; the
  glued matrix gives 7 groups of at most 9. (The prototype divides its
  residual by max |w|, the library's measure by ||T||_F.)
  Kon's runs on the workstation (ILP64, MKL): all checks pass. Worst
  values over n = 1 .. 200 on 4 processes within a factor of about 1.5 of
  Claude's for every measure (worst pair up to 4.4e-15). At n = 2000 (2 x 2
  grid, 2 threads): worst residual up to 5.3e-16, worst pair up to
  9.2e-15 (pairs 1e-12), residual up to 2.6e-15, orthogonality up to
  1.1e-16, eigenvalue error up to 2.4e-14 (reduced random, 0.06 n eps).
- A0.1f P5: Kon's run, the baseline table, the tolerances.
  *(done, for the test of S0; Kon to run)*: `test_band_eigensolver`'s
  tolerances, 10 times the worst value of each measure that the D&C
  reached over all 23 matrices, n = 1 .. 200, both grid orders, on both
  machines, rounded up: worst residual 8e-15 (measured 7.9e-16), worst
  pair 5e-14 (5.2e-15), residual 2e-14 (2.1e-15), orthogonality 5e-15
  (4.5e-16); the eigenvalue tolerance stays 2 n eps, at least 32 eps
  (about 14 times the measured 0.14 n eps). Two choices against the
  wording of P5, open to Kon's veto: one tolerance per measure for all
  matrices rather than one per family (they differ by at most a factor
  of 3), and the eigenvalue tolerance in units of n eps, since that
  error grows with n. The worst pair grows with n too (9.2e-15 at
  n = 2000, so a margin of 5 there); for sizes far beyond 2000 its
  tolerance would have to grow. Claude's runs: passes on 1, 2, 4
  processes, on 6 x 2 threads and with --n 1000.

Kon's answers to Q2 to Q5 are in section 8. Consequences: P2 has both
generators, (b) for a few small cases; P1's two maxima are also
computed in the large runs, on a random subset of vectors (the size of
the subset is a parameter of the benchmark).

### 5.2 Review of the phase 8 candidates (step A1). **Proposed**

Analysis only: read from the code (`cpp/src`) and from the numbers that
PORT records. Everything marked *estimate* or *hypothesis* is Claude's
arithmetic and has not been measured; step A0.2's timers are designed
to confirm or refute exactly these (list at the end).

#### 5.2.1 A model of the solve

Operation counts of the three stages (leading terms, all eigenvectors):

| stage               | flops               | kind                                         |
|---------------------|---------------------|----------------------------------------------|
| reduction           | 4/3 n^3             | half v := A u (our loops), half trailing update (`dgemm`, rank 2 x 48 on tiles of 96 x 32) |
| D&C, no deflation   | 4 n^3               | `pdgemm` (Q := Q2 U)                         |
| back-transformation | 2 n^3               | `dgemm` on tiles                             |

*D&C.* A merge of size m with k non-deflated eigenvalues applies two
rank-one updates. The first multiplies a block-diagonal Q2 (two
`pdgemm` on half the rows each, `nn1`, `nn2`): m k^2 flops. The second
finds Q dense: 2 m k^2. Without deflation (k = m) that is 3 m^3 per
merge, and over the levels 3 n^3 (1 + 1/4 + 1/16 + ...) = 4 n^3: three
times the tridiagonal D&C (4/3 n^3), not twice.

Against the measured times (workstation, n = 10000, PORT section 6 and
step 5.0):

| part                         | flops   | time [s] | rate [GFLOP/s] |
|------------------------------|---------|----------|----------------|
| D&C `pdgemm`, as if no deflation | 4.0e12 | 13.1  | 305            |
| back-transformation          | 2.0e12  | 6.4      | 312            |
| reduction                    | 1.33e12 | 20.7     | 64             |

Two conclusions (*estimates*):

1. **The D&C's `pdgemm` already runs as fast as the
   back-transformation's `dgemm` on tiles**, if the reduced T of the
   test matrix does not deflate, which the equal rates suggest (and
   which is expected: the eigenvectors of a random matrix are not
   localised; PORT, step 5.0, notes that this T deflates far less than a
   random band). On one node the D&C is therefore not slow because of
   ScaLAPACK; it is slow because it does more than half of all flops of
   the solve (4 of 7.3 n^3).
2. **The reduction runs five times slower per flop than the BLAS-3
   stages.** The cause is v := A u (below).

*Measured (A0.2, Kon, Varuna; 5.2.5, "Baseline").* Conclusion 2 and the
bound below hold: v := A u takes 17.3 s, 81 % of the reduction, as
estimated (17 s with B = 40 GB/s). Conclusion 1 was wrong twice, and the
two errors cancel: the reduced T of the test matrix does deflate (the
merges' `pdgemm` did 2.94 n^3, 73 % of 4 n^3; by N4 in the sandbox at
n = 2000, in the upper levels), and `pdgemm` runs at 225 GFLOP/s, 73 % of the
back-transformation's 308; the stage's time is what the estimate gave
(13.1 s). The D&C is still the second largest stage (14.8 s); BI2
solves T in 10.5 s with 41 % less peak memory.

*v := A u is bound by memory bandwidth.* For each pair of reflectors
`multiplyMatrix` reads the local upper triangle once and does 8 flops
per element (two dot products and two row updates, for u_0 and u_1):
8 flops per 8 bytes read. Over all pairs it reads

    sum over the pairs of L^2 / 2 doubles = n^3 / 12 doubles = (2/3) n^3 bytes,

i.e. 667 GB at n = 10000, whatever the kernel looks like. A lower bound
for its time is (2/3) n^3 bytes / B, with B the memory bandwidth of the
machine in the run's configuration. With B = 40 GB/s (a guess for a
desktop processor with two memory channels) that is 17 s of the
reduction's 20.7 s; the trailing update at the BLAS-3 rate would take
about 2 s. PORT guessed the same from another side (section 6, "After
phase 4": the port's kernel is 1.16 times slower than the reference's
at n = 4000, but the stage only about 0.5 % at n = 10000).

If this holds, then at production sizes:
- no rewrite of the kernel, no FMA and no wider vectors make v := A u
  faster; only more bandwidth (all memory channels in use, every
  process on memory of its own NUMA domain) or less traffic does;
- pentadiagonal instead of tridiagonal is exactly a traffic measure:
  two vectors per pass halve the bytes per flop. This is why EigenExa
  is fast, and it prices the D&C: with half-bandwidth h the traffic is
  proportional to 1/h, while a merge applies h rank-one updates, of
  which only the first finds Q2 block-diagonal: (2h - 1) m k^2 flops,
  so (2h - 1) (4/3) n^3 without deflation (4/3 n^3 at h = 1, 4 n^3 at
  h = 2, 20/3 n^3 at h = 3). With the workstation's numbers (v := A u
  about 15 s and `pdgemm` 13 s at h = 2) the two together take about
  34 s at h = 1, 28 s at h = 2 and 32 s at h = 3: h = 2 is the optimum.
  **The optimum moves to a wider band as soon as the eigensolver for T
  gets cheaper** (section 5.2.4, N6): track B is worth more than the
  D&C's share.

#### 5.2.2 The candidates of PORT, phase 8

Gains are *estimates* for the workstation run above (41.7 s).

| # | candidate | verdict | expected gain | accuracy |
|---|-----------|---------|---------------|----------|
| C1 | architecture flags, FMA contraction | do, first; cheap | 0-2 % | rounding level |
| C2 | v := A u rewritten plainly | do, for the code; not for speed | about 0-1 % at large n, more at small n | rounding level (summation order) |
| C3 | reduction, other parts written plainly; trailing update | measure first (A0.2) | 0-5 % | rounding level |
| C4 | D&C: `pdgemm` replaced by local `dgemm` | not on one node; decide after A0.3 | 0 on the workstation; unknown on many nodes | none |
| C5 | D&C: both rank-one updates applied together | drop | none (same flops) | - |
| C6 | D&C: another layout for Q | with C4, if at all | - | none |
| C7 | back-transformation: S triangle, timing slots | do when the stage is touched; trivial | < 0.1 % | changes `MPI_Allreduce`'s order at most |
| C8 | back-transformation: overlap of communication and computation | measure the communication share first (A0.3) | 0 on the workstation; unknown on many nodes | none |
| C9 | `CachePadding` for x86 | measure once, a sweep over n | none expected in general | none |
| C10 | `MPI_Allreduce` for long vectors (`I_MPI_ADJUST_ALLREDUCE`) | try in A0.3, an environment variable | small, at scale only | summation order |
| C11 | one parallel region for the reduction | drop | about 0.1 s of 20.7 s by D24's own estimate | - |
| C12 | `compute_u`: rank threshold | not a speed matter; decide by A0.1's tests | - | changes results for dependent pairs |
| C13 | D&C memory | separate goal (capacity); see N7 | - | none |

Remarks, where the table is not enough:

- **C1.** Our own loops are a small part of the time (v := A u is
  bound by memory; the rest of the reduction's own loops, the D&C's
  secular equation and deflation are about 1.6 s of the D&C plus the
  panel work), the rest is BLAS, which has its own kernels. So the gain
  is small, but it costs one CMake option. Three things to settle:
  (i) one portable target for both cluster queues: Xeon 8358 (Ice
  Lake) and EPYC 9454 (Zen 4) both have AVX-512 and FMA, so
  `-march=x86-64-v4` runs on both (and on the workstation only if its
  i9 has AVX-512: Q7); `-xHost` / `-march=native` ties the binary to
  the build host, and Intel's `-x` options refuse to run on AMD;
  (ii) contraction `ON` is already the default of release builds (D18),
  but without an architecture flag it has no effect (no FMA in the
  x86-64 baseline), so today's release build has never run with FMA:
  the first run with it needs A0.1's tests;
  (iii) the rule that all processes compute the same bits where they
  decide (5.1, P7) holds as long as all nodes of a run execute the same
  instructions: one binary on one kind of node.
  *Step C1 (for Kon's review).* `EIGENEXA_ARCH` (CMake cache string):
  `NONE` (default: the compiler's baseline, as before), `NATIVE`
  (`-march=native`) or any `-march` value (`x86-64-v4` for the
  workstation and both cluster queues; `x86-64-v3`, AVX2 and FMA, for
  Kon's MacBook of 2019, which has no AVX-512). `-march` for every
  compiler, never Intel's `-x` (refuses AMD); checked at configure time
  (an unknown value stops CMake); C++ only and for this directory tree
  only, like D18's flags, so the Fortran reference and programs that use
  the library keep theirs. `Config.hpp` has `EIGENEXA_ARCH_NAME`, and the
  benchmark's digest line names it (`arch=`): it decides the bits with
  the other three. The FMA default stays as D18 decided (contraction
  `ON` in release builds, `OFF` with the reference); C1 only gives it a
  target that has FMA.
  First build with FMA (sandbox, GCC 14, `x86-64-v4`; GCC 13 treats
  contraction `on` as `off` for C++, so there only `std::fma` changed):
  the whole suite (116 tests) passes after one test fix: the kernel
  test compared z^T z of the kernel with the test's own sum of squares
  bit for bit, which holds only if both or neither are contracted; now
  within n eps z^T z. Residual and orthogonality at n = 2000 unchanged
  (5.5e-15 / 1.6e-16 with the D&C, 4.3e-15 / 8.9e-17 with BI2); the
  digests change (contraction), and stay with GCC 13 (no contraction).
  Speed: `std::fma` becomes an instruction (the double-double of BI2),
  and S12b's countBatch with W = 8 gains from AVX-512: 5.8 ns per count
  against 11.6 with the baseline (`benchmark_count`, n = 4000, one
  thread). The solve's stage times in the sandbox (2 cores, Netlib BLAS)
  are too noisy to judge; the measure is Kon's run on Varuna with
  `x86-64-v4` against `NONE` (BLAS is MKL either way, so the gain is in
  our own loops: BI2, the reduction's panel and v := A u, the secular
  equation). Whether the default should change, and whether the
  Makefiles get `-DEIGENEXA_ARCH=...`, is Kon's decision (open).
  *Measured (Kon, Varuna, 2026-12-11; icpx, MKL, ILP64, n = 10000, 2 x 2
  x 2 threads, one run each):*

  | | `NONE` D&C | `NATIVE` D&C | `NONE` BI2 | `NATIVE` BI2 |
  |---|---|---|---|---|
  | total | 42.19 s | 42.02 s | 37.72 s | 37.42 s |
  | reduction (multiply / trailing / panel) | 20.90 (17.40 / 2.11 / 1.02) | 20.76 (17.32 / 2.12 / 0.97) | 20.89 (17.38 / 2.12 / 1.02) | 20.73 (17.31 / 2.11 / 0.97) |
  | eigenproblem of T | 14.89 (secular 1.21) | 14.88 (secular 1.21) | 10.44 (bisection 4.39, vectors 5.84) | 10.31 (bisection 4.53, vectors 5.59) |
  | back-transformation | 6.38 | 6.35 | 6.37 | 6.36 |
  | residual | 5.55e-15 | 5.57e-15 | 4.98e-15 | 4.97e-15 |

  No measurable gain on Varuna (0.4 to 0.8 %, within one run's noise).
  The time is in MKL (`dgemm`, `pdgemm`: unaffected by our flags) and in
  v := A u, which is at the memory bound either way; the panel gains 5 %,
  BI2's vectors 4 %, bisection nothing (icpx calls a `fma` of its own
  math library that dispatches at run time, so `std::fma` was fast
  already; GCC's sandbox gain does not carry over). Accuracy unchanged;
  the bits change (contraction). The trailing update's 315 GFLOP/s in
  all four runs against 257 the day before is MKL's `dgemm` (not our
  code): run-to-run variation of the machine. Kon put
  `-DEIGENEXA_ARCH=NATIVE` into his Makefiles; the library's default
  stays `NONE` (Q35).
- **C2.** Since the kernel is bound by memory at production sizes, the
  rewrite cannot gain there (the port's 16 % at n = 4000 vanish at
  n = 10000). It is still worth doing, for the reasons PORT gives:
  one kernel instead of two build variants, no zeroing below the
  diagonal, less code, and a result that does not depend on the number
  of threads. Proposal: PORT's way 1 (plain loops, `omp simd
  reduction` on the dot products), keeping the unroll-and-jam over 4
  columns, because with a bound on bandwidth the only thing the kernel
  must not do is read A twice; way 2 (`dgemm` with two right-hand
  sides on tiles) reads every tile twice from cache and pays MKL's
  call overhead for very thin products, so it is the second choice. The
  kernel benchmark that PORT asks for stays the judge, at a small n (in
  cache) and a large n (memory bound).
  *Step C2 (for Kon's review).* Way 1, with a structure that makes the
  result independent of the number of threads:
  - the local rows above the last column's diagonal in blocks of 512
    (`kMultiplyRowBlock`), dealt to the threads (`schedule(dynamic, 1)`,
    the largest blocks first); a block computes U u at its rows
    completely (its rows are its own, no per-thread vectors) and its part
    of U^T u by local column; U^T u is the blocks' parts summed in block
    order. The blocks do not depend on the threads, so neither does the
    result (checked: T bit for bit equal with 1, 2 and 3 threads, now
    also a check in `test_reduction_invariants`, part 3; before C2 it
    differed);
  - in a block, columns in groups of 4 (`multiplyGroup`, the
    unroll-and-jam: u and U u read and written once per group) over the
    rows all four have, each column's further rows alone
    (`multiplyColumn`): no rows below a diagonal are read, so A is only
    read (`const`) and the zeroing of the first pair goes;
  - the dot products summed in vector lanes (`omp simd reduction`): the
    bits depend on the vector width (`EIGENEXA_ARCH`) and contraction;
  - the extra traffic: per block its U^T u part, 2 local columns of
    doubles, written and read once (with 512 rows about 0.8 % of the
    triangle's bytes).
  Gone: both variants and their constants, the per-thread vectors and
  `sumOverThreads`, `EIGENEXA_REDUCTION_KERNEL` with
  `EIGENEXA_REDUCTION_KERNEL_INTEL` (`Config.hpp`, the digest line's
  `kernel=`, README), and `multiplyMatrix`'s `width`. D20 is marked
  superseded in PORT. The lockstep test (reference builds; changed, not
  compiled here, as for C12): v within its `kTolerance` (1e-13 relative
  to the largest |v|), A not compared (the port's is `const`, the
  reference zeroes rows below the diagonal), the whole stage by the
  eigenvalues of T; all other parts still bit for bit on the reference's
  inputs. Its `--n N --block-size M` mode times both kernels: the
  benchmark PORT asked for, for Kon's reference build.
  `test_penta_solver` compared PentaSolver with the reference's
  `eigen_sx` bit for bit (reference builds); since C2 by the eigenvalues
  within its `kEigenvalueTolerance` (1e-12 relative), as it did before
  on grids where the reference sums by hand, the eigenvectors through
  the residual and the orthogonality (found by Kon on macOS, where it
  failed in 72 checks with differences at rounding level).
  Sandbox (GCC 13, `NONE`, one process, `red_multiply` of
  `benchmark_solver`, best of 3):

  | n, threads | before C2 | after C2 |
  |---|---|---|
  | 1000, 1 (in cache) | 0.074 s | 0.070 s |
  | 1000, 2 | 0.084 s | 0.069 s |
  | 4000, 1 (in the 260 MiB L3, see below) | 4.80 s, 8.9 GB/s | 3.94 s, 10.8 GB/s |
  | 4000, 2 | 5.09 s | 4.37 s |

  At least as fast here; the judge is Kon's Varuna (icpx, `NATIVE`, MKL):
  `red_multiply` against the baseline's 17.3 s at n = 10000, and the
  lockstep test's `--n` mode for the two kernels side by side.
  *Varuna: slower* (Kon, n = 10000, 2 x 2 x 2, BI2): `red_multiply`
  19.7 s at 33.9 GB/s against the baseline's 17.3 s at 38.6 GB/s. The
  sandbox missed it: its L3 has 260 MiB, so the n = 4000 triangle
  (64 MB) above was never bound by memory. Cause, found with a
  standalone probe (`prototype/bench/c2_probe.cpp` here: the
  kernels on a model local triangle, all processes at once): blocks of
  512 rows read each column in pieces of 4 KiB, every piece a new short
  stream for the hardware prefetcher; the Intel variant streamed 16
  columns down their whole length. Probe on Varuna, 4 processes x 2
  threads, second pass, GB/s:

  | kernel | local 5000 | local 10000 |
  |---|---|---|
  | before C2 (Intel variant) | 40.4 | 38.7 |
  | rows 512 (C2 as above) | 35.4 | 33.9 |
  | rows 1024 | 38.3 | 36.6 |
  | rows 2048 | 40.0 | 38.0 |
  | panels 128 | 40.4 | 38.5 |
  | panels 256 | 40.5 | 39.4 |
  | panels 512 | 40.2 | 39.3 |

  Load imbalance of the blocks is not the cause (simulated: 3 % for
  512 rows, 2 threads).
  *Revision: panels of columns instead of blocks of rows*, which keeps what C2 gained (one kernel, A `const`, no zeroing,
  a result independent of the number of threads):
  - the local columns in panels of 256 (`kMultiplyPanel`, the fastest
    in the probe), dealt to the threads (`schedule(dynamic, 1)`, the
    largest, last ones first); a panel computes U^T u at its columns
    completely and its part of U u by local row, into vectors of its
    own (`m_panelRows`); U u is the panels' parts summed in panel order;
  - in a panel, shares of 16 columns (`kMultiplyShare`) streamed down
    together in chunks of 160 rows (`kMultiplyChunk`), in groups of 4
    (`multiplyGroup`) over the rows all of the share's columns have,
    each column's further rows alone (`multiplyColumn`); at the panel's
    end shares of fewer groups, then single columns;
  - the cost: per panel 2 local columns' worth of row vectors
    (`m_ldv` each), 2/256 = 0.8 % of the local matrix's memory (1.6 MB
    at n = 10000 on 2 x 2) and at most as much extra traffic per
    multiply (a panel's vectors reach only its last column's rows).
  *Done* (Kon: review OK, all tests pass on both platforms). Varuna,
  n = 10000, 2 x 2 x 2, BI2, icpx `NATIVE`: `red_multiply` 17.1 s at
  38.9 GB/s (triad 30.9 GB/s), against 17.3 s at 38.6 GB/s before C2
  and 19.7 s with the row blocks; the reduction 20.5 s, the solve
  37.1 s.
- **C3.** The trailing update makes two `dgemm` calls with k = 48 per
  tile of 96 x 32 elements: very small products, where a BLAS spends a
  noticeable part of its time outside the kernel. Options, if A0.2
  shows the update well below the BLAS-3 rate: one `dgemm` with
  k = 2 x 48 on [u v] and [v u] (one pass over the tile instead of two)
  and larger tiles. Bounded by the update's share, about 2 to 5 s.
  *Dropped (Kon, after C2).* On Varuna (n = 10000, 2 x 2 x 2) the
  update runs at 313 GFLOP/s, the rate of the back-transformation's
  large `dgemm` calls (318), and takes 2.1 of the solve's 37 s: there is
  nothing left to gain.
- **C4.** By 5.2.1 `pdgemm` reaches the rate of local `dgemm` on the
  workstation, so there is nothing to gain there. On many nodes
  `pdgemm` also communicates (it moves O(n^2 / sqrt(p)) doubles per
  process and merge); whether that hurts is a measurement: the same
  rate table as above from a cluster run (A0.3). Only if the rate
  drops clearly is a replacement worth designing.
- **C5.** U_1 U_2 costs 2 k^3, and the block-diagonal Q2 times the
  product m k^2 again: 3 m^3 as now. A true rank-2 secular problem
  instead of two rank-one updates has no established stable method.
- **C7.** *Step C7 (for Kon's review).* Each block's sum over the grid
  column sent S padded to 256 x 256 doubles and 6 timing values that the
  port kept as zeros (D17), in front of W. Now S is computed into its
  own m x m buffer (leading dimension m, also for `dtrsm`), and the
  message is S's lower triangle packed by columns, m (m + 1) / 2
  doubles, then W: with m = 128 8256 instead of 65542 doubles in front
  of W (on Varuna W is 5024 x 128 = 643072, so the message shrinks by
  9 %; the stage's `allreduce` was 0.23 s). Packing and unpacking the
  triangle cost O(m^2) per block. A process without rows of the block
  zeroes the message; otherwise the products fill it entirely, so the
  per-block zeroing of 65542 + W doubles goes too. The bits: unchanged
  where a grid column has at most 2 processes (a sum of two is exact in
  any order; sandbox n = 500 on 1 x 1, 1 x 2, 1 x 3, 2 x 2, 2 x 3:
  digests equal); with 3 or more (3 x 3, 3 x 4) they change at
  rounding level, since MPI chooses its reduction algorithm by the
  message length (residual 3.00e-15 before and after on 3 x 3). The
  lockstep test of the back-transformation compares Z with the
  reference's bit for bit; its grids (1, 2, 4, 6 processes and 1 x 5,
  both orders) have at most 2 rows of processes, as far as Claude can
  see, but only Kon's reference build can tell. The suite (116 tests)
  passes.
- **C8.** The stage reaches 312 GFLOP/s on the workstation, so its
  communication is negligible there. At n = 575000 on a 16 x 16 grid
  each block's message (W: 128 x 36000 doubles, 37 MB, over 16
  processes) is sent 4500 times; minutes in a stage of hours. A
  dedicated communication thread is a lot of machinery for that; C10
  is the cheap first step.
- **C9.** The padding rounds leading dimensions to an odd multiple of
  32 doubles, so on x86 (L1 set stride 4 KiB = 512 doubles) columns 1,
  2, 4 and 8 apart never alias in L1 already; only columns 16 apart do.
  No general effect expected; a sweep of the solve time over
  consecutive n would show outliers if there are any.
  *Step C9 (a measurement; Kon to run).* Precisely: the padding makes
  ld the smallest odd multiple of 32 doubles above the local rows that
  also passes the reference's window tests (L1 set stride 2048 and L2
  65536 doubles, the Fujitsu parameters); so ld grows in steps of 64
  doubles, and on x86 (L1: 4 KiB set stride = 512 doubles; Varuna's L2:
  64 KiB = 8192) ld mod 512 is one of the 8 classes 32, 96, .., 480;
  columns alias in L1 only 16 apart (C2's shares of 16 columns never
  hold two such columns), in L2 only 256 apart. The reduction's vectors
  (`m_ldv`) and the back-transformation's buffers get their own ld the
  same way, nearly always equal to the layout's. On 2 x 2, n = 6000 ..
  7039 covers every class once (ld = 3040 .. 3552, 128 n per ld), so
  the sweep is that range with step 8 (130 runs, 16 per ld; about 25
  minutes with BI2). The tool, `prototype/bench/padding_sweep.py` (not
  in the library, stdlib only): `run` calls `benchmark_solver
  --log-timings` once per n and appends the output to a log; `analyse`
  fits each time key of the RESULT lines by c n^b, prints per key the
  exponent b, the worst deviation, the robust spread (1.48 MAD) and the
  mean deviation per ld, and lists every run beyond max(3 %, 4 x spread)
  (parts below 0.5 s are skipped). Expected: no ld stands out; if one
  does, the next step is to look at which part carries it.
  *Result (Kon, Varuna, 2026-12-14; BI2 and D&C, 130 runs each).*
  - The padding of the solver's arrays: no ld stands out. Per ld the
    median deviation of the solve from the fit is within -0.3 .. +0.6 %
    (BI2); the only reproducible feature is `red_multiply` +1.5 % at
    ld = 3296 (ld mod 512 = 224) in both sweeps, below the noise
    threshold and not acted on.
  - *Disturbed runs*: 14 (BI2) and 10 (D&C) of 130 have the compute
    parts of one process slowed by 1.4 to 2 times (BI2's bisection,
    evenly divided, exactly 2 times) while the others wait (`red_comm`,
    `bt_gather`, `bt_allreduce` up to 1 s); rank 0's own times are
    normal in them. A thread that lost half of its core: threads not
    pinned (two on one core's hyperthreads) or other load. Not the
    solver's; `padding_sweep.py analyse` now leaves out runs with
    `red_comm` above twice its median and reports medians per ld.
    Benchmarks (and item 12) should pin processes and threads.
  - *An outlier that is not `CachePadding`'s*: the D&C's Q has its own
    leading dimension, `ldq = roundUp(ceil(n / rows), 64)` (the
    reference's), not padded. Where it is a multiple of 512 doubles
    (4 KiB, here n = 6017 .. 6144, ldq = 3072: every column in the same
    L1 sets) `dc_pdgemm` runs at 193 instead of 217 GFLOP/s (-11 %,
    the D&C +12 %, the solve +4 %), in all 16 runs of that band and in
    none outside it; where it is an odd multiple of 256 (n = 6529 ..
    6656, ldq = 3328) at 213 to 214 (-2 %). Both band edges match ldq
    exactly. It hits 1 in 8 values of ldq, i.e. of n.
  *Proposed (C9b, for Kon's decision)*: pad ldq as the other arrays,
  `CachePadding::leadingDimension(roundUp(ceil(n / rows), 64), 6, 64,
  128)` (an odd multiple of 32 doubles, at most 64 more rows). Q lives
  in Z's memory (`qSize() <= ld() colCapacity()`), so the layout's
  column capacity has to cover the padded ldq: up to 64 rows more of Q,
  2 % of it at 3000 local rows, 0.4 % at 14400. The D&C's arithmetic
  stays; only if the BLAS's bits depended on the leading dimension
  would the D&C's lockstep test see a difference (and go by P6).
  *Step C9b (Kon agreed; done: review OK, all tests pass on both platforms).*
  - `src/QLayout.hpp/.cpp` (new, internal): Q's block size (64, the
    leaf size; `DivideAndConquer::kLeafSize` is defined by it), its
    padded leading dimension `CachePadding::leadingDimension(roundUp(
    ceil(n / rows), nb), 6, 64, 128)`, its storage columns and its size
    in Z's memory, used by `DivideAndConquer` (`m_ldq`, `m_qColumns`)
    and by `LocalLayout`.
  - `LocalLayout`: the column capacity is ceil(max(workspace, Q's size)
    / ld). Before, Q always fitted the workspace term (checked for
    n = 1 .. 40000 on 9 grids); now the capacity grows where the padded
    Q does not: on 2 x 2 (mb = 128) for 24 % of n by 0.9 % on average,
    at most 64 rows of Q (0.4 % at 14400 local rows; up to a few per
    cent for local sizes near 1000).
  - Tests: `test_reference_layout` (reference builds) checks
    `colCapacity() = max(ny, ceil(Q's size / nx))` and counts the sizes
    where it exceeds `ny`; the D&C's lockstep test runs the reference's
    parts on the port's padded ldq (they take any lld) and checks that
    it is at least the reference's lddz; it compares the driver's Z with
    eigen_dcx's in the local part only, as it did `solve()`'s already
    (the rest of the array, where Q was, now differs: Kon's first run
    failed there, 112 checks on every grid, the local parts equal).
  - *Measured* (Kon, Varuna, the D&C sweep again, same range): no
    outliers; `dc_pdgemm` 215 to 220 GFLOP/s for every undisturbed n
    (before: 193 for n = 6024 .. 6144, 213 to 214 for 6536 .. 6656).
    For n = 6024 .. 6144 the D&C 4.15 -> 3.76 s (-9.5 %), the solve
    10.19 -> 9.79 s (-3.9 %); for 6536 .. 6656 the D&C -1.3 %;
    elsewhere unchanged (D&C +0.2 %, solve +0.05 %: noise). The
    column capacity grew for 32 of the 130 n, by 0.9 to 1.0 %; peak RSS
    +0.16 % on average. Again 14 disturbed runs (unpinned threads).
  - *Pinned* (Kon, the same sweep with the pinning of N2 below): no
    disturbed run (0 of 130, before 14), otherwise the same times (per
    n pinned / unpinned: solve 1.0015 median, every part within
    0.99 .. 1.01 at the median); one outlier left, `dc_secular` at
    n = 6664 +12.9 % (0.07 s). `red_multiply` at ld = 3296 is +1.5 %
    again (the third sweep): reproducible, small, not acted on.
- **C12.** Kept apart from speed. A0.1's families "low rank" and
  "degenerate" and the all-ones matrix produce dependent pairs; if the
  measures of P1 are at the level of the other families there, the
  exact test stays (as LAPACK's `dlarfg`).
  *Revised by A0.1c and A0.1d*: they are not (the findings in 5.1), so
  C12 became the fix of the reduction's dependent pairs, moved forward
  right after A0.1d. *Step C12 (for Kon's review)*: the three rules of
  Q33 in `computeReflectors` (`src/PentadiagonalReduction.cpp`), replacing
  D23 of PORT:
  1. Only the second pass decides whether u_0 depends on u_1: u_0 := 0
     and the second reflector dropped if its s22 <= kDependence t22 of
     that pass (kDependence = 0.5) or s22 <= the negligible size. The
     first pass never drops (its s22 cancels; A0.1c's flaw was a
     cancelled s22 of 0 deciding there).
  2. Negligible: a squared norm <= (eps max |a_ij|)^2, the maximum over
     the upper triangle of A, one `MPI_Allreduce` (MAX) per `reduce()`.
     Only the upper triangle is A: the lower one is not scaled with it,
     and with the full local array the solver's cases of magnitude 1e100
     failed (residual 0.55).
  3. If u_1 is negligible (t11), there is no first reflector, and
     u_0(L - 1) is T's entry as it is: in the first pass it goes to
     e(column - 1) and out of u_0 (the reference's sigma_1 r12 is 0 then,
     and the entry was lost: A already tridiagonal). Row L of the column
     and row L - 1 of u_0 are always zeroed (a stray A(L, column) was left
     in the panel otherwise).
  For every other pair the arithmetic is the reference's, operation by
  operation, so ordinary matrices keep their bits: the digests of
  `benchmark_solver --n 500` on 2 processes (`digest_w=dd53d814da7e8f71`,
  `digest_z=49b83dc8ffd5754c`) are unchanged.
  The number of dependent pairs (u_1 or u_0 counted as zero or
  dependent, or the first pass's s22 not positive) is a statistic of
  the reduction (Q33, Kon): `PentadiagonalReduction::dependentPairs()`,
  the same on every process, printed by `--log-timings` ("reduction n =
  ...: dependent pairs (C12) k"); the lockstep test reads whether it
  grew in a pair. For example, n = 1000 on 2 processes: test matrix,
  cluster 1e-14 and degenerate 0, identity 3, rank 5 18, rank 1 56.
  Results (Claude's sandbox, 1, 2, 4 processes and 6 x 2 threads, n = 1
  .. 200, both orders and both block sizes), ||A Q - Q T|| / ||A|| of
  A0.1d and the worst residual of A0.1c:

  | matrix | before C12 | after C12 | whole solver, worst residual |
  |---|---|---|---|
  | cluster 1e-14 | 6.6e-13 | 2.2e-15 | 6.8e-16 |
  | degenerate | 2.1e-11 (Kon, one thread) | 2.0e-15 | 5.3e-16 |
  | A tridiagonal | about 1, T wrong | 0 (T = A, Q = I) | 4.5e-16 |
  | all ones, unscaled | 2.9e-2 or NaN | 8.6e-15 | 6.0e-15 |

  A scan of 1170 cases (families, sizes, grids) with the prototype: 0
  beyond tolerance, against 8 before. The tests: the "known" lists of
  A0.1c and A0.1d are gone, A0.1c has the tridiagonal and all-ones
  inputs; the whole suite (114 tests) passes. The lockstep test
  (reference builds only) compares the dependent pairs only by the
  finiteness of the port's e and c, and a stage with a dependent pair
  only by its invariants (as D23's stages before); every other pair and
  stage bit for bit as before. Kon compiles and runs it (not compiled
  here, as agreed).

#### 5.2.3 What follows for the order

PORT's list is sound, but by the model its candidates together are
worth a few percent on one node. The large items are elsewhere:

1. v := A u at the bandwidth limit: 30-40 % of the solve (*estimate*);
   attackable only through the platform (N1, N2) or the band (N6);
2. the D&C's 4 n^3 flops: 30-35 %; attackable only by deflating more
   (data dependent, not ours to choose) or by another algorithm
   (track B);
3. the BLAS-3 rate itself, on which 6 of 7.3 n^3 flops depend (N1).

So the proposed order within track A is: A0 (tests, timers, baseline on
three machines, including the platform experiments N1 to N3, which need
no code), then C1, then C2 and C3 (which also retire the lockstep test
of the reduction), then whatever A0.3 shows for C4, C8, C10.

#### 5.2.4 Further candidates (step A2, first list)

- **N1. The BLAS on the AMD nodes.** MKL selects its kernels by
  processor vendor; on EPYC it does not use its AVX-512 code. AMD's
  AOCL (BLIS, with ScaLAPACK) is the vendor's library for Zen 4. With
  82 % of the flops in `dgemm`, the library may matter more there than
  any change of ours. (From Claude's memory of both libraries, not
  checked against current versions.) Needs: the solver linked against
  AOCL on the EPYC queue, one run of each; PORT's D7 keeps the BLAS
  exchangeable.
- **N2. Processes, threads and memory placement per node.** For
  v := A u the bandwidth counts, so every process must sit on its own
  NUMA domain with its pages there (A and Z are allocated and first
  touched by the caller: the example program and Kon's application).
  For the BLAS-3 stages, threads per process. A small matrix of runs
  per machine (e.g. on the 96-core node 4 x 24, 8 x 12, 16 x 6, 24 x 4
  processes x threads, pinned) belongs to A0.3. Also there:
  transparent huge pages (`/sys/kernel/mm/transparent_hugepage/enabled`).
  *Pinning on Varuna* (Kon, Intel MPI and Intel OpenMP; logical
  processors 0 .. 7 are the 8 cores, 8 .. 15 their hyperthreads):
  `I_MPI_PIN_CELL=core KMP_AFFINITY=compact,0,1 OMP_NUM_THREADS=2`
  puts the 4 x 2 threads on 8 different cores. Without
  `I_MPI_PIN_CELL=core`, Intel MPI's domains are made of logical
  processors, and `I_MPI_PIN_DOMAIN=omp` with `OMP_PLACES=cores
  OMP_PROC_BIND=close` put each process's two threads on one core's
  two hyperthreads (n = 6000: 10.6 s instead of 9.45 s);
  `I_MPI_PIN_DOMAIN=omp:platform` and the masks `[3,c,30,c0]` did not
  help either. On the cluster Kon's application uses
  `KMP_AFFINITY=compact,1,0 OMP_NUM_THREADS=2`. Pinning removes the
  disturbed runs of the sweeps (C9) and changes nothing else; the
  cluster's nodes are checked again in A0.3.
- **N3. The solver's parameters.** Reduction block size 48,
  back-transformation block size 128, the D&C's block size 64 (tied to
  the leaf size, a constant) and the tile sizes come from the
  reference, tuned on other machines. The first two are options
  already: a sweep costs runs only.
- **N4. Deflation statistics.** The D&C's cost is 4 n^3 times a factor
  that depends on Kon's matrices; the test matrix is the worst case.
  Cheap to record (k / m per merge, summed flops). It decides how much
  track B can gain in production (Q8).
  *Step N4 (for Kon's review).* The flops are A0.2d's `pdgemmFlops`. The
  rest is `DivideAndConquer::DeflationStatistics`, per level of the
  merge tree (level 1: the merges of two leaves; the last: the merge of
  all of T): the merges, their sizes m summed, per rank-one update the
  kept (non-deflated) k summed (an update skipped for rho = 0 keeps
  none), and the work by 5.2.1's model, m k^2 for the first update and
  2 m k^2 for the second, against 3 m^3 without deflation. A statistic
  of T like C12's dependent pairs: counted always (a few additions per
  merge), logged with `logTimings` in one INFO line ("D&C n = ...: kept
  eigenvalues per level of merges ..."); not in the RESULT line (as
  BI2's statistics). `test_band_eigensolver` checks its consistency
  (top level one merge of all n; k <= m; work <= that without
  deflation). Not every level covers all n: a part without a partner
  waits for the next level (n = 130: 66, then 130). In the sandbox:

  | T of | n | kept, all levels (1st / 2nd update) | top level | work against no deflation |
  |---|---|---|---|---|
  | test matrix | 2000 | 96.2 / 96.1 % | 88.5 / 88.5 % | 81.2 % |
  | cluster 1e-14 | 1000 | 90.5 / 90.1 % | 87.3 / 87.4 % | 77.4 % |
  | degenerate | 1000 | 2.4 / 1.3 % | 0.6 / 0.4 % | 0.0 % |
  | rank 5 | 1000 | 0.0 / 0.0 % | 0.0 / 0.0 % | 0.0 % |

  The test matrix deflates mostly at the top (level 5 of 5 keeps 88.5 %,
  levels 1 and 2 all). The model's 81.2 % against the counted flops:
  27.0 GFLOP = 3.37 n^3, 84 % of the 4.0 n^3 of five levels; the model
  is a good proxy. Kon's matrices: a run with `--log-timings` on one of
  them says how much the D&C costs in production; the measure for
  track B (Q8).
- **N5. Fusing the trailing update with the next pair's v := A u.** The
  update passes over the triangle once per panel anyway; computing the
  first product of the next panel in the same pass saves 1 of 24
  passes (4 %) of the traffic. Complicates the driver; only if 5.2.1
  is confirmed and nothing better is found.
- **N6. A wider band** (half-bandwidth 3 or 4), *only together with
  track B*. The reduction's traffic falls as 1/h, the reflectors and
  the back-transformation stay as they are in cost; what grows is the
  eigenproblem of T. With the present D&C it does not pay (5.2.1); with
  an eigensolver for T whose cost is O(n^2) it would save a further
  third to a half of v := A u. A consequence for track B: methods whose
  cost and accuracy do not depend on h = 2 are worth more than ones
  tied to it. The classical alternative, a two-stage reduction (full to
  a band of about 32 with BLAS 3, then band to tridiagonal, as ELPA2),
  avoids v := A u altogether but adds a second back-transformation of
  about 2 n^3; noted, not proposed.
  *Plan (discussed with Kon, 2026-12-21, after S13; to follow phase 9).*
  Track B is done: BI2 is O(n^2) per T, so the objection above is gone.
  - *What changes.* BI2: little of its algorithm, mostly
    `PentadiagonalKernels.hpp` (the band's storage, the elimination with
    partial pivoting against h pivotal rows with 2h + 1 entries of the
    upper factor and h multipliers per row, the batched counts, solve,
    T z, the Rayleigh quotient; per row about h^2 times the work), and
    the few places that read the band elsewhere (splitting: all h
    off-diagonals zero across the split; Gershgorin; the accuracy
    constants, as the elimination's growth bound grows with h). The
    reduction is the larger part: v := A u for h vectors per pass (now
    2, the reason for h = 2), the panel in h-column steps, the
    dependent pairs (C12) as dependent h-tuples, the redistribution of h
    vectors. The back-transformation takes the half-bandwidth already.
    The D&C and the lockstep tests stay at h = 2.
  - *Why not without the reduction* (Kon's question): on a dense A every
    count and factorisation costs O(n^3), O(n^4) for all eigenvalues;
    the reduction is what makes them O(n h^2). h = n is the trade-off's
    end point.
  - *The payoff* by S13d (BI2's time as h^2, v := A u's as 2 / h, the
    rest constant): h = 4 about 13300 s (-29 %), h = 6 about 12100 s
    (-35 %), h = 8 about 12250 s; the optimum 4 to 6, the smaller end
    safer on degenerate spectra (the 212-bit path grows faster; the
    growth bound).
  - *Steps* (agreed with Kon, 2026-12-22). The reference has no
    general h to follow: `MBAND` is a parameter in a few places of
    `eigen_prd`, but its reflectors (`eigen_prd_compute_u`,
    `eigen_prd_t4x.F`) are written for two columns (a 2 x 2 Gram
    matrix). N6a measures and prototypes outside the library:
    - **N6a1**: a kernel probe in `prototype/bench` (from
      `bench_kernels.cpp`, B3.6): count, countBatch, factorise, solve,
      T z, the Rayleigh quotient, templated on H, in double,
      double-double and quad-double, ns per row for h = 2, 3, 4, 6, 8;
      checks: h = 2 bit for bit against the current kernels, the counts
      against LAPACK on small band matrices, the solves' backward error
      and the pivot growth against h. Sandbox (indicative), Kon on
      Varuna.
      *Probe (2026-12-22):* `prototype/bench/band_kernels.cpp` (build
      and run in its comment; uses the library's `DoubleDouble.hpp`,
      `QuadDouble.hpp`, `PentadiagonalKernels.hpp` and LAPACK's
      `dsyev`). The band as d and o[k-1][i] = T(i, i+k); row r eliminated
      against the pivotal rows r-H .. r-1 (2H + 1 entries each, a ring
      of H + 1); everything else as the library. *Sandbox* (GCC 13,
      `-march=native`, contraction off; 2 cores, noisy: two runs of the
      same kernel differ by up to 30 %):
      - Checks: H = 2 bit for bit with `PentadiagonalKernels` (count,
        countBatch, every factor, solve, apply, rayleigh; double,
        double-double, quad-double); for H = 2, 3, 4, 6, 8 on 10 random
        and graded (row scales 10^-3 .. 10^3) matrices of n = 300, every
        count at about 2500 gaps against `dsyev` right, countBatch equal
        to count; the solve's backward error at most 1.0, 0.8, 1.1, 2.7,
        5.0 eps, the growth max |U| / max |T - xI| at most 2.7, 3.3, 3.4,
        4.2, 5.2 (graded 1.0 to 2.2). No sign of an accuracy problem.
      - Cost, ns per row and the ratio to H = 2 (n = 2000 in cache /
        n = 200000):

        | kernel | H = 3 | H = 4 | H = 6 | H = 8 |
        |---|---|---|---|---|
        | count, double | 2.9 / 1.7 | 4.2 / 2.6 | 8.9 / 2.9 | 13.0 / 3.9 |
        | countBatch x8, double (BI2's bisection) | 1.5 / 1.6 | 2.0 / 2.4 | 8.7 / 3.7 | 46 / 15 |
        | factorise, double-double | 1.3 / 1.3 | 1.8 / 1.7 | 3.8 / 2.7 | 6.0 / 3.4 |
        | solve, double-double | 1.1 / 1.1 | 1.2 / 1.3 | 1.9 / 1.6 | 2.4 / 2.1 |
        | apply, double-double | 1.6 / 1.6 | 2.3 / 2.1 | 4.8 / 2.9 | 6.7 / 4.5 |
        | count, quad-double (the 212-bit path) | 1.8 / 1.9 | 3.1 / 2.3 | 7.3 / 5.6 | 11.9 / 7.5 |

        (H = 2: count 15 / 35, countBatch 7.8 / 12 per shift, factorise
        dd 223 / 312, solve dd 125 / 146, count qd 2241 / 2802 ns per
        row.) Below the model's h^2 (4 at H = 4, 9 at H = 6) except the
        batched count from H = 6 on: as written its W x (3H + 1) row and
        W x (H + 1) x (2H + 1) pivotal rows no longer stay in registers
        and GCC stops vectorising (x4 no better); N6b1 needs another
        layout there.
      - BI2 at S13d by these ratios (bisection 54 s, vectors 85 s,
        exchange 20 s, the last independent of h; the n = 200000
        column, as BI2 counts on all of T): H = 4 about 290 s instead of
        157 (the model said 630); H = 6 about 400 to 430 s (the model
        1410).
        Against the reduction's 14262 s this is small either way; the
        degenerate spectra pay 2.3 to 3 times on the 212-bit path at
        H = 4, 6 to 7 at H = 6.
      - *Varuna* (Kon, 2026-12-22; icpx, `-xHost -fp-model=precise
        -ffp-contract=off`, MKL): every check passed, the same counts; the
        backward error at most 0.8, 1.0, 1.2, 3.3, 7.9 eps, the growth as
        in the sandbox. Ratios to H = 2 at n = 200000 (n = 2000 within a
        few per cent; H = 2: count 17.5, countBatch 8.3 per shift,
        factorise dd 147, solve dd 112, apply dd 27.5, count qd 1628 ns
        per row):

        | kernel | H = 3 | H = 4 | H = 6 | H = 8 |
        |---|---|---|---|---|
        | count, double | 1.63 | 3.15 | 4.16 | 5.77 |
        | countBatch x8, double | 1.72 | 3.03 | 10.7 | 10.2 |
        | factorise, double-double | 1.55 | 2.16 | 3.27 | 4.60 |
        | solve, double-double | 1.19 | 1.43 | 1.89 | 2.36 |
        | apply, double-double | 1.48 | 2.02 | 3.23 | 4.49 |
        | count, quad-double | 1.83 | 2.89 | 5.65 | 9.28 |

        Steadier than the sandbox and below h^2 throughout. The batched
        count gains nothing from H = 6 on (88 and 84 ns per shift against
        the plain count's 73 and 101): icpx too stops vectorising it, so
        N6b1 needs another layout for H >= 6 (then about the plain count's
        ratio, 4.2 and 5.8).
      - *BI2 at S13d by Varuna's ratios* (bisection 54 s by countBatch;
        vectors 85 s, about evenly factorise, solve and apply in
        double-double: 1.9, 2.8, 3.8 at H = 4, 6, 8; exchange 20 s):
        H = 4 about 350 s (+190 against 157); H = 6 about 480 s with a
        batched count that scales (830 as it is); H = 8 about 650 s
        (890). The model's h^2 said 630, 1410, 2510.
      - *The payoff again*, with v := A u still assumed to fall as 2 / h
        (N6a2 checks it; rank 0's multiply 11677 s at S13d) and the rest
        of the reduction and the back-transformation unchanged (N6a3):
        H = 4 about 13000 s (-30 %), H = 6 11200 to 11500 (-39 %), H = 8
        10400 to 10600 (-43 %; the ranges: with and without a batched
        count that scales). With BI2 this cheap the optimum moves up to
        where v := A u stops falling; degenerate spectra pay more on the
        212-bit path (2.9, 5.7, 9.3 times).
      *N6a1 done* (Kon's run on Varuna).
    - **N6a2**: `c2_probe --vectors h`: the C2 kernel with h vectors per
      pass over A, h = 2 to 8, also with fewer columns per group (8
      accumulators now, 32 at h = 8 with groups of 4): whether v := A u
      falls as 2 / h, or where it stops. Kon on Varuna, perhaps one
      CfCA XD2000 node.
      *Probe (2026-12-22):* `prototype/bench/multiply_probe.cpp` (a new
      file rather than `c2_probe --vectors`: c2_probe keeps C2's
      variants). The library's panel kernel (panels of 256, shares of 16,
      chunks of 160) for H vectors, in groups of G = 1, 2, 4 or 8 columns
      and blocks of B vectors (the group's rows of A from memory for the
      first block, from L1 for the others; B x G dot products live); the
      first line is the library's own code. Written with `#pragma omp
      simd` over arrays the generic kernel did not keep its dot products
      in registers (H = 4 took 1.5 times as long, H = 8 1.4 times), so it
      uses GCC's vector extension (eight doubles; icpx is Clang and has
      it). Reported per (H, G, B): GB/s of A, against a plain read of the
      same triangles, and the multiply's cost per reduction against the
      library's, (time / time_lib) x (2 / H). Every result within 1e-14
      of plain loops.
      *Sandbox* (2 processes x 1 thread, contraction on; noisy):
      - n = 3000 (A in the 260 MiB L3, so bound by the kernel's
        arithmetic): the library 32 to 36 GB/s; the best per reduction
        0.79 (H = 2: the generic kernel beats the library's by 10 to
        20 %), 0.76 (H = 3), 0.77 (H = 4), 0.60 (H = 6), 0.70 (H = 8).
      - n = 9000 (A from memory; read 20 GB/s, 10 per process): per
        reduction 0.58 at H = 4 (G = 8, B = 2), 0.55 at H = 6, 0.53 at
        H = 8, against 0.5, 0.33, 0.25 if v := A u stayed at one read of
        A. The kernel runs out of arithmetic first: about 4H flops per
        8 bytes of A, at H = 8 about 4.7 to 5.7 GB/s per core here
        (some 35 % of the 2.1 GHz core's AVX-512 peak), below this
        machine's 10 GB/s per core.
      - So the payoff depends on a node's bandwidth per core against the
        kernel's rate per core: CfCA XD2000 has 4.3 GB/s per core
        (S13c), Varuna about 4.9; both well below the sandbox's 10, so
        H = 6 or 8 may still be bound by memory there.
      - *Varuna* (Kon, 4 processes x 2 threads, pinned; icpx): every
        variant within 1 % of the others for one H; the library's 40.6 /
        39.4 GB/s (local 5000 / 10000), 96 / 95 % of a plain read. Per
        reduction, against the library: H = 3 0.67, H = 4 0.51, H = 6
        0.36, H = 8 0.28 (ideal 0.67, 0.5, 0.33, 0.25): A is read at 80 to
        95 % of a plain read up to H = 8.
      - *CfCA XD2000* (Kon, one node, 16 processes x 7 threads, local
        12500 as S13c's C1a; read 547 GB/s): H = 3 0.68, H = 4 0.52 (G =
        8, B = 2), H = 6 0.38 (G = 4), H = 8 0.30 (G = 4, B = 2 or 4); G
        = 1 is the slowest from H = 6 on (0.44, 0.34). A at 77 to 93 % of
        a plain read.
      - So v := A u falls nearly as 2 / H on both machines up to H = 8;
        G = 4 with B = 2 (the library's group, h / 2 passes of pairs over
        a chunk in L1) is within 2 % of the best everywhere. *N6a2 done.*
    - **N6a3**: a numpy prototype of the reduction to half-bandwidth h:
      panels in h-column steps, the reflectors of an h-tuple from its
      h x h Gram matrix (the generalisation of the pair's), the dependent
      case (C12's successor: pivoted Cholesky with a fallback) on the
      adversarial inputs of A0.1c and A0.1d. The riskiest part, so in
      Python first (Kon).
      *Prototype (2026-12-22):* `prototype/band_reduction.py`. The
      library's shape: upper triangle from the last column, tuples of h
      columns (L = c - h + 1; column c - k keeps its rows from p_k = L -
      1 - k), panels of b columns with deferred two-sided updates (X = A
      U T minus the panel's, X' = X - U (T^T U^T X) / 2), the trailing
      update at a panel's end; the tuple's block W (L x h) gets a QL
      factorisation Q_blk = I - U T U^T (T h x h upper triangular, not
      the pair's diagonal `m_c`). T's entries from Q_blk^T W, the rest
      above the band cut off and its size reported. Three ways to the
      reflectors:
      - *gram*: the library's pair generalised, CholeskyQR2 (twice the
        h x h Gram matrix, one allreduce each, its LDL^T and W := W L^-T)
        with C12's rules, then all reflectors at once by Householder
        reconstruction (Ballard et al. 2015) from the orthogonal columns
        and their pivot rows (gathered with the Gram matrix);
      - *cgs2*: column by column, each column orthogonalised twice
        against the previous ones as they are finally, C12's rules on
        the second projection, the same reconstruction;
      - *householder*: column by column, LAPACK's dgeqr2 mirrored to QL,
        T by dlarft; C12's rule 2 only (a part to eliminate of squared
        norm at most (eps max |a_ij|)^2: no reflector, the part cut off).
      Checks: 13 KnownSpectrum families (random orthogonal Q), min(i,j)
      + 1, zero, all ones (unscaled, 1e100, 1e-100), A already a band of
      half-bandwidth 1, h - 1, h, h + 1, tuples of nearly dependent
      columns (each a copy of its neighbour plus 1e-8, 1e-12, 1e-15),
      graded (10^-6 .. 10^6); n = 1 .. 130 (14 sizes), h = 2, 3, 4, 6,
      8, b = h and 24; in units of n eps: ||A Q - Q T|| / ||A||,
      ||Q^T Q - I||, the eigenvalues of T against A's. 20 s in all.
      - *gram fails from h = 3 on*: up to 3.7e12 units (relative errors
        of 1e-2) on nearly dependent tuples, min(i,j) + 1 and A already
        a band of h - 1; at h = 2 at most 1.4 units everywhere (as C12).
        The cause: in a pass, columns 2 .. h - 1 are projected on columns
        that are themselves not yet re-orthogonalised (for h = 2 the only
        projection is on the untouched first column); a nearly dependent
        column then loses components in the second pass that were the
        first pass's errors, C12's rule 1 ("twice is enough") takes it
        for dependent and drops a real remainder (in the case traced a
        remainder of norm 9e-9, W's third singular value being 6e-9). One Gram matrix per pass cannot avoid this
        (CholeskyQR's cond^2).
      - *cgs2 and householder*: at most 1.4 units in every measure, for
        every family, size, h and b (the largest: all ones and graded);
        cut off above the band at most 13 eps max |a_ij| (cgs2) and 180
        (householder, the all-ones families, whose trailing matrix grows
        to n; the residual is unaffected).
      - The reconstruction needs the "modified LU" of Ballard et al.:
        each S_ii from the sign of the pivot as the elimination reaches
        it; with the signs from B's diagonal, |Y| reached 34 and Q lost
        orthogonality to 1e-12 (A already a band of h + 1, h = 6).
      - Communication: both robust ways need the columns one after the
        other, about 2 h small allreduces (over the grid column) per
        tuple instead of 2, so about 2 n per reduction whatever h (now
        n): at S13d about 1.2e6 calls of 10 to 20 us, 10 to 25 s against
        thousands saved.
      *N6a3 done.*
    - **N6a4** *(2026-12-22)*: the payoff by N6a1 (Varuna's kernel
      ratios), N6a2 (CfCA XD2000's multiply ratios) and N6a3 (+ 2 n
      allreduces), everything else unchanged (the trailing update's,
      the panels' and the back-transformation's flops do not depend on
      h); BI2 split as at S13d (bisection 34 %, vectors 54 %, exchange
      13 %), the ranges with and without a batched count that scales
      from H = 6 on:

      | | now (H = 2) | H = 4 | H = 6 | H = 8 |
      |---|---|---|---|---|
      | S13d, n = 575000 (multiply 11677, BI2 157 s) | 18653 s | 13350 (-28 %) | 11750 to 12100 (-35 to -37 %) | 11000 to 11250 (-40 to -41 %) |
      | C1a, n = 50000, one node (multiply about 169, BI2 24 s) | 286 s | 235 (-18 %) | 231 to 286 (-19 to 0 %) | 244 to 281 (-15 to -2 %) |

      The larger n, the larger H pays (BI2's share is O(n^2) against
      O(n^3)); degenerate spectra pay more on the 212-bit path (2.9,
      5.7, 9.3 times).
      *Decided (Kon, 2026-12-22):* N6b goes ahead; the reflectors of a
      tuple by Householder, column by column; one general path for every
      h, h = 2 included (no special case: the code stays simple; h = 2's
      results change within rounding; if N6 does not work out, git
      reverts it); the code generic in h (a template), not a fixed few.
      And: is h = 8 the end? Kon's question, as everything so far
      improves with h for the large n EigenExa is for (50000 and more).
    - **N6a5** *(2026-12-22; larger H)*: the two probes and the prototype
      for H = 12, 16, 24, 32 as well (`band_kernels --heights`,
      `multiply_probe --vectors`; from H = 12 on the multiply only in
      blocks of B = 2 or 4 vectors and chunks of fewer rows, 24 KiB of u
      and rows: 96 rows at H = 16, 48 at 32). *Sandbox:*
      - Reduction (`band_reduction.py --h 12 .. 32`, Householder): at
        most 0.6 units in every measure, as for small h.
      - BI2's kernels: every count right up to H = 32; the solve's
        backward error grows (44, 52, 203, 62 eps at H = 12, 16, 24, 32,
        against 5 at 8), the growth to 12 (random; 2 graded). Per row
        against H = 2 at n = 200000 (noisy): count 6.1, 8.6, 25, 27;
        factorise dd 7.7, 9.7, 17, 33; apply dd 9.2, 12, 22, 45; count qd
        19, 29, 64, 111: about H^2 / 4 to H^2 / 8 for the counts and
        factorisations; the batched count far worse (as written).
      - The multiply (n = 9000 from memory, 10 GB/s per process): per
        reduction 0.40 at H = 8 (G = 8, B = 2), 0.43 at 12, 0.36 at 16,
        0.46 at 24, 0.62 at 32: from H = 8 on the kernel's arithmetic,
        not the memory, sets its time; at H = 32 it reads A at 10 % of a
        plain read (about 16 flops per byte at 2 GB/s: a quarter of the
        core's peak).
      - So larger h is not free: (1) BI2 grows about as h^2 per row, (2)
        the multiply falls as 2 / h only while it stays bound by memory,
        i.e. while 4h flops per 8 bytes of A at the node's bandwidth per
        core are below what the kernel achieves; this kernel (vector
        extension, about a quarter to a third of the peak) reaches that
        near h = 8 on CfCA XD2000 (A read at 77 % already there). Beyond
        it, the multiply would need a kernel of the quality of dgemm
        (the product is two GEMMs, A U and A^T Y, of rank h on tiles of
        the triangle; tiles of 256 columns read once from memory and
        twice from L2), whose floor is the flops: about the trailing
        update's, 1735 s at S13d.
      - The model at S13d (BI2 by the sandbox's ratios, a batched count
        that scales): with this kernel the optimum is about h = 8 (11000
        s, -41 %); with a dgemm-quality kernel about h = 12 (multiply at
        about 2100 s, BI2 about 900 s: about 9900 s, -47 %), h = 16
        about 10000 s. The optimum grows with n (the multiply's share n^3
        / h against BI2's n^2 h^2: h about n^(1/3)).
      - *Varuna and CfCA XD2000* (Kon, 2026-12-23; XD2000: both probes
        in one job of 16 processes x 7 threads, `band_kernels` on every
        process at once, its 16 tables within a few per cent of each
        other). The multiply per reduction (the best G, B per H):

        | H | 2 | 8 | 12 | 16 | 24 | 32 |
        |---|---|---|---|---|---|---|
        | Varuna | 1.00 | 0.28 | 0.22 | 0.19 | 0.21 | 0.24 |
        | CfCA XD2000 | 1.00 | 0.29 | 0.24 | 0.23 | 0.24 | 0.27 |

        A read at 84, 73, 62, 38, 24 % (Varuna) and 79, 65, 51, 32, 21 %
        (XD2000) of a plain read: from H = 12 on the kernel's arithmetic
        sets the time, and its floor, about 0.23 of today's multiply
        (2700 s at S13d), is reached at H = 12 to 16.
        BI2's kernels at n = 200000 on XD2000, against H = 2 (H = 8, 12,
        16, 24, 32): count, double 3.3, 5.0, 6.7, 11.8, 16.4; countBatch
        x8 11.6, 26, 47, 110, 277 (no better than the plain count from
        H = 6 on, on both machines: N6b1 counts one shift at a time
        there); factorise dd 4.2, 7.6, 11.5, 22, 35; solve dd 2.4, 3.6,
        4.2, 6.0, 7.9; apply dd 4.2, 6.3, 8.5, 12.7, 17; count qd 9.5, 20,
        33, 71, 120. Every count right; the solve's backward error at most
        11, 102, 55, 203, 88 eps (H = 8 .. 32), the growth at most 12.
      - *The payoff at S13d* (BI2 by these ratios: bisection 54 s by the
        batched count scaling as the plain one, vectors 85 s by the mean of
        factorise, solve and apply in double-double, exchange 20 s; the
        multiply by XD2000's line; the rest, 6819 s, unchanged):

        | H | 2 | 8 | 12 | 16 | 24 | 32 |
        |---|---|---|---|---|---|---|
        | multiply, s | 11677 | 3390 | 2800 | 2690 | 2800 | 3150 |
        | BI2, s | 157 | 500 | 790 | 1070 | 1810 | 2590 |
        | total, s | 18653 | 10710 (-43 %) | 10410 (-44 %) | 10570 (-43 %) | 11430 (-39 %) | 12560 (-33 %) |

        And at n = 50000 on one node (C1a: multiply 169 s, BI2 24 s, the
        rest 93 s): H = 4 about 235 s, H = 8 about 220 (-23 %), H = 12
        about 256, H = 16 about 300. So: with this kernel the optimum is
        flat between h = 8 and 16 at n = 575000 (h = 12 best by 3 %) and
        about 6 to 8 at 50000; beyond 16 BI2 and the kernel's arithmetic
        both lose. A kernel of dgemm's quality would lower the multiply's
        floor (perhaps 0.15, 1750 s at S13d: h = 16 about 9640 s, -48 %),
        a later step with its own probe if N6c confirms the rest. *N6a5
        done.*
    - **N6b1** *(for Kon's review)*: BI2's kernels generic in H.
      - `src/BandKernels.hpp`: `SymmetricBand<H>` (the view: d and the H
        diagonals o[k-1][i] = T(i, i+k), zero-padded; for H = 2 o = {e,
        f}), `BandFactors<Real, H>` (2H + 1, H and H per row),
        `BandKernels<H>` with eliminate, count, countBatch, factorise,
        solve, apply, rayleigh: the probe's kernels with the library's
        comments, for H = 2 its operations in its order.
        `BandKernels<H>::kBatchPays = H <= 4`: from H = 6 on countBatch
        counts one shift after the other (the same counts; N6a1, N6a5:
        the interleaved batch no faster there).
      - `src/PentadiagonalKernels.hpp`: `PentadiagonalBand` (d, e, f) with
        `band()` to `SymmetricBand<2>`, `PentadiagonalFactors<Real>` =
        `BandFactors<Real, 2>`, `PentadiagonalKernels` forwarding to
        `BandKernels<2>`: BI2, its tests and `benchmark_count` unchanged
        until N6b2 moves the stage to a band of any H.
      - The pivotal rows: their slots (row mod (H + 1)) once per row, not
        per access; with a modulo per access the plain count was 6 %
        slower than before (13.9 against 13.1 ns per row,
        `benchmark_count --n 20000`), with the slot carried along 4 %
        faster (12.3), the batch within the noise (the sandbox's
        timings vary by 5 to 50 % between runs today: *Kon*, a run of
        `benchmark_count` before and after on Varuna would settle it).
        *Varuna* (Kon, icpx, `build-ilp64`; ns per row and shift, before
        / after): count 17.07 / 13.58 (20 % faster), countBatch W = 2
        7.14 / 7.17, W = 4 5.55 / 8.90 (60 % slower), W = 8 8.62 / 9.27
        (8 % slower; BI2 uses W = 8). GCC 13 with `-march=native` (the
        sandbox, the fastest of 6 alternating runs): 4.70 / 4.56 at W = 8,
        5.64 / 5.82 at W = 4, no regression. So a form icpx compiles less
        well: `prototype/bench/batch_variants.cpp` times the old code
        ("original"), N6b1's ("current"), N6b1's with the old pivots'
        signs as a chain of != on bools in the old order ("chain", for
        H = 2 the old expression), and that without the array of
        pointers to the pivotal rows ("inline"), all for H = 2; GCC
        (quiet run): original 5.39 / 4.36, current 5.82 / 4.62, chain
        5.46 / 4.33, inline 5.64 / 4.30 ns at W = 4 / 8. *Varuna* (Kon,
        icpx with `-ffp-contract=fast`; W = 2 / 4 / 8): original 9.54 /
        5.92 / 7.65, current 7.08 / 8.76 / 9.34, chain 9.01 / 8.24 / 8.31,
        inline 9.03 / 7.77 / 8.42: none as fast as the old code at W = 4
        and 8. Second round of the probe: the old code changed in one
        aspect at a time (m:rows the row from an array of its entries,
        m:array the array of pointers, m:inline the slot at every use,
        m:xor the signs as an int parity; m:old none, m:all all three),
        and "copy", BandKernels' batched branch copied verbatim as a free
        function. GCC: every m: and copy as fast as the old code (5.43 /
        4.29 to 5.54 / 4.38), only "current", the same code as a member
        of BandKernels, 7 % slower (5.83 / 4.57), which no aspect of the
        code explains (moving the batched branch into a member of its
        own did not change it either). *Varuna* (Kon, icpx as before;
        W = 2 / 4 / 8): original 9.65 / 6.03 / 7.79, current 7.11 / 8.76 /
        9.26, m:old 9.58 / 6.10 / 7.80, m:rows 9.05 / 7.38 / 8.44, m:array
        9.43 / 6.06 / 8.56, m:inline 9.55 / 6.14 / 8.00, m:xor 9.67 / 6.13
        / 8.19, m:all 8.95 / 8.13 / 8.34, copy 8.97 / 8.12 / 8.46. So with
        icpx the code, not the class: copy is as slow as current at W = 8
        and as m:all. The row built from an array of its entries in one
        loop over the shifts costs most at W = 4 (+21 %), the array of
        pointers at W = 8 (+10 %), the slot at every use and the int
        parity a little (+3, +5 % at W = 8). GCC's 7 % for the member:
        IPA-SRA (GCC passes the members of the band reference separately
        to a clone, `.isra.0`, of the member but not of the free
        function); with `-fno-ipa-sra` current is as fast as the old code
        (5.42 / 4.34). Pivmin now comes from a volatile, so that no variant
        is specialised for a constant (no change in the timings). Third
        round: generic forms (any H) without the two costly aspects, the
        row set up entry by entry, each entry in a loop of its own over
        the shifts (g:e), against N6b1's (g:s), the pivotal rows inline
        (i) or by the array (a), the signs as the chain (c) or the int
        parity (x); "held copy" the copy as a static member of a class
        template (GCC's IPA-SRA case). GCC: every g: as fast as the old
        code (5.30 / 4.27 to 5.62 / 4.36), held copy 5.83 / 4.57.
        *Varuna* (Kon, icpx as before; W = 2 / 4 / 8): original 9.54 /
        5.97 / 7.74, current 7.06 / 8.73 / 9.26, m:old 9.52 / 5.97 /
        7.79, m:rows 9.00 / 7.38 / 8.43, copy 8.98 / 8.15 / 8.26, held
        copy 7.09 / 8.74 / 9.29, g:e,i,c 9.25 / 8.50 / 8.71, g:e,a,c 9.24
        / 8.34 / 8.38, g:e,i,x 8.85 / 8.52 / 8.59, g:e,a,x 9.37 / 8.24 /
        8.50, g:s,i,c 8.99 / 7.85 / 8.73. No generic form as fast as the
        old code at W = 4 and 8 (the best 7.85 and 8.38 against 5.97 and
        7.74); with icpx the class costs as well (held copy as slow as
        current, copy 4 to 10 % faster). Third attempt without a fix:
        stopped here. *Decision* (Kon): accept the slowdown. If N6c shows
        the speedup for H >= 6, remove the batched count altogether
        rather than carry special forms for a non-default setting (newer
        compilers or processors may change the picture anyway). Out of
        curiosity, one diagnostic round: `-DBATCH_VARIANTS_REPORT` builds
        only original, current and copy, for the compiler's remarks and
        assembly. Clang 18 (the sandbox, `-march=native`; W = 4 / 8):
        original 5.34 / 4.84, current 10.20 / 10.49, copy 10.40 / 10.38,
        g:e,i,c 5.31 / 4.84, g:s,i,c 5.28 / 4.78, g:e,a,* 9.6 / 9.55: with
        clang the array of pointers to the pivotal rows is what costs,
        twice the time. Its remarks: the loops over the shifts in copy
        not vectorised ("runtime pointer checks needed", "cannot identify
        array bounds" for the pivotal row taken from the array, then "not
        beneficial"); in the assembly the original's loops are packed
        (vfnmadd231pd, vgatherqpd), copy's scalar (175 vmovsd). icpx's
        pattern differs (there the g:*,i,* forms are slow too). *icpx*
        (Kon, Varuna, icpx 2026.2.1; remarks and assembly): no loop over
        the shifts vectorised by the loop vectoriser (no remark from it);
        only full unrolling plus straight-line (SLP) vectorisation. The
        original at W = 4: the loops over k and the shifts fully
        unrolled, the row in registers, the exchange without a branch
        (compare into a mask register, masked moves); the only branch the
        rare zero pivot. copy and current at W = 4: the loop over k not
        unrolled, the row on the stack, and the exchange a conditional
        branch choosing between two sets of addresses; whether to
        exchange depends on the data, so the branch is often mispredicted.
        The original at W = 8 compiles to the same branch, which explains
        why it is slower at W = 8 than at W = 4 (7.79 against 6.03). copy
        and current at W = 8: also the loop over the shifts not unrolled,
        the update vectorised across the entries of the row instead of
        the shifts (gathers with a stride of W, a scatter), plus the same
        branch. current against copy: the end of each row (pivmin, signs,
        count) vectorised in copy (a masked load), scalar with a branch
        per shift in current; the source is the same, so a heuristic of
        the compiler that the linkage (internal function against inline
        member) changes. So the slowdown is in icpx's unrolling and
        if-conversion decisions, not in the arithmetic; consistent with
        the decision to accept it.
      - `tests/test_band_kernels.cpp` (CTest `band_kernels`) replaces
        `test_pentadiagonal_kernels`: the same checks (counts, the batched
        counts, the solves against DGBTRF / DGBTRS with kl = ku = H,
        inverse iteration, apply and rayleigh) for H = 2, 3, 4, 6, 8, 12,
        16, on TestBands::all (for H > 2 as a band of H whose further
        diagonals are zero) and for H > 2 on five generated bands (random,
        graded, ones, tridiagonal, outer: only the H-th diagonal, an
        exchange at every step); the bounds of the solves and of inverse
        iteration times max(1, H^2 / 8). Measured: backward errors at
        most 1.8 eps, 3.5 u_dd, 1.0 u_qd for every H; against LAPACK
        1.03 n eps kappa; inverse iteration 20 eps ||T||. 3 minutes on
        one process (the sandbox). First with max(1, H^2 / 16): on Kon's
        Mac (Apple M5) the double-double solve on the ones band, H = 4,
        n = 200, reached 18.4 u_dd against the bound 16 (x86 with FMA
        3.5; most likely the shifts, from the platform's DSYEVD, and the
        ones band's equal entries, which leave the exchanges to the last
        bits); with
        H^2 / 8 the bound at H = 4 is 32, and every measured value so far
        (the probes' 102 eps at H = 12, 203 at 24 included) is within it.
      - Unchanged results: the solver's digests (`benchmark_solver
        --digest`, BI2; n = 1500 on 1 and 4 processes, 1200 degenerate
        and cluster_1e-14, 900 double on 2) the same bits as before.
      - *Reviewed (Kon): OK; the icpx slowdown of the batched count at
        H = 2 accepted (above). Committed.*
    - **N6b2**: the BI2 stage on a band of half-bandwidth h. Decided
      (Kon, 2026-12-23):
      - (B) the stage is not a template: it holds h at run time, and every
        kernel call goes through one dispatch (a switch over the supported
        H calling `BandKernels<H>`); only the kernels are compiled per H.
        (A), the stage a template in H, would compile its ~3000 lines,
        nearly all independent of H, once per H. Kon's concern, that a
        switch is easily forgotten when an H is added or removed: the
        supported H are listed once (`SupportedHalfBandwidths`), and the
        dispatch, the largest H and the tests follow from that list.
      - The supported h: 2, 3, 4, 6, 8, 12, 16, 24, 32 for now; those
        that N6c finds not to pay are removed.
      - Steps, each with the digests at h = 2 bit for bit: **N6b2a** the
        run-time band, factors and dispatch; **N6b2b** the stage on it
        (the cut and Gershgorin's discs for h, the memory estimate, h = 2
        from `PentaSolver`; `PentadiagonalKernels.hpp` removed, with
        `TestBands`, the tests and `benchmark_count`, which gets `--h`);
        **N6b2c** the stage's tests for h > 2 (generated bands against
        LAPACK, accuracy, independence of processes and threads). The
        precision constants (`kGroupGap`, `kRayleighResidual`,
        `kIsolationLimit`) stay unless N6b2c's tests show otherwise
        (N6b1: backward errors at most 3.5 u_dd for every H).
    - **N6b2a** *(for Kon's review)*: the half-bandwidth at run time.
      - `src/BandKernels.hpp`: `SupportedHalfBandwidths` (a
        `std::integer_sequence` of the supported H, the one list),
        `kMaxHalfBandwidth` (its largest, 32); `Band` (the view with h at
        run time: n, h, d, o[kMaxHalfBandwidth], `fixed<H>()` gives the
        `SymmetricBand<H>`); `BandFactors<Real>` without the template
        parameter H, recording the h of the kernels that factorised;
        `BandDispatch` with count, countBatch, factorise, solve (by the
        factors' h), apply, rayleigh and `isSupported(h)`, by a fold over
        the list. An h not in the list aborts the process (a programming
        error: N6b2b's stage checks h first, with `Log::fail`).
      - `tests/test_band_kernels.cpp`: every H of the list (24 and 32
        added, with n up to 80), and 5. the dispatch against
        `BandKernels<H>` bit for bit on every matrix (counts in the three
        types, countBatch, the factors in double-double and h, solve,
        apply, rayleigh), `isSupported` for h = 0 .. 33. Two CTests,
        `band_kernels.narrow` (H <= 8, 2 minutes in the sandbox) and
        `band_kernels.wide` (H > 8, 8 minutes), which ctest -j runs side
        by side (13 minutes as one test with n up to 120 at H = 24, 32).
      - Measured at H = 24 and 32 (the solves' worst over all matrices):
        backward errors 3.69 and 3.80 eps, 3.42 and 5.06 u_dd, 1.00 u_qd;
        against LAPACK 1.03 n eps kappa; inverse iteration 14 eps ||T||:
        no growth with H worth the name, so N6b2c can keep the constants
        unless its own tests say otherwise.
      - *Reviewed (Kon): OK, all tests pass. Committed.*
    - **N6b2b** *(for Kon's review)*: the stage on `Band`.
      - `src/BisectAndInvIter.hpp/.cpp`: `Band` in place of
        `PentadiagonalBand` everywhere, every kernel call through
        `BandDispatch`, `BandFactors<Real>`. The split copy of T: `m_h`,
        `m_d` and `m_offDiagonals` (the h off-diagonals, T(i, i+k) at
        (k-1) n + i) in place of `m_d`, `m_e`, `m_f`.
        - The cut (`isCut`, and the couplings `split` zeroes): all
          h (h + 1) / 2 entries T(j, j+k), k = 1 .. h, j = i-k+1 .. i (j >=
          0). For h = 2 the same three, e_i, f_i, f_{i-1}.
        - Gershgorin's discs (`startInterval`): row i's radius sums
          |T(i, i+k)| for k = 1 .. h, then |T(i-k, i)| for k = 1 .. h: for
          h = 2 the old order (e_i, f_i, e_{i-1}, f_{i-2}), the same bits.
        - `solve` fails (`Log::fail`) for an h that `BandDispatch` does not
          support, before any kernel could abort.
        - `workspaceBytes(grid, n, halfBandwidth, threads, roundBytes)`:
          4 + h doubles per position (m_d, the off-diagonals, m_lower,
          m_upper, m_w; 6 for h = 2 as before), and factors of 3h + 1
          numbers plus h bytes per row (7 numbers for h = 2 as before; the
          h bytes of the exchanges were not counted before: 2 bytes per row
          and thread more at h = 2).
      - `src/PentaSolver.cpp`: passes `Band` with h = 2 (the reduction's
        `kHalfBandwidth`) and the estimate with h = 2.
      - `src/PentadiagonalKernels.hpp` removed (to be removed with `git rm`
        by Kon); `BandKernels.hpp`'s comment refers to it as the former
        header.
      - `tests/support/TestBands.hpp`: `view()` gives `Band` (h = 2); the
        bands themselves stay d, e, f until N6b2c.
      - `tests/test_bisect_and_inv_iter.cpp`: the check of the splitting
        generic in h (the cut and the split copy against the definition:
        T(j, j+k) is zero in the copy if a cut lies after one of the rows
        j .. j+k-1), the norm ||T||_F and the measures on `Band`, the
        counts and products through `BandDispatch`.
      - `benchmarks/benchmark_count.cpp`: `--h` (default 2; T(i, i+k) =
        `TestMatrix::element(i + k, i)`, for h = 2 the T before; the shifts
        over [-r, r), r = 3 sqrt((2h + 1) / 5), 3 for h = 2); RESULT gives
        h. New CTest `count_benchmark.h8`. README: `--h`.
      - `prototype/bench/band_kernels.cpp`: check 1 against the library's
        `BandDispatch` on a `Band` of h = 2 instead of
        `PentadiagonalKernels`.
      - Unchanged results: the solver's digests (`benchmark_solver
        --digest`, BI2, the five cases of N6b1) the same bits as before.
      - *Reviewed (Kon): OK, all tests pass. Committed.*
    - **N6b2c** *(done with R3c)*: the stage's tests for
      h > 2. Stopped by a finding that concerns every h, h = 2 included.
      - Finding: the count is not backward stable for the inertia. The
        stage's tests (generated bands of `TestBands::direct` for every h
        of the list) pass except the "zero diagonal" band (all couplings
        1) at h = 6 (n = 64, 200) and h = 8 (n = 200): eigenvalue errors
        up to 2.5e11 times the tolerance. Cause: the count at x = -1
        exactly, in double, is 27 where 29 or 30 is allowed (quad-double
        29). Probes over integer bands with entries in {-1, 0, 1} (and
        the ones bands) at integer shifts find wrong counts at every h
        but 16, in double and in quad-double, the production kernel at
        h = 2 included (h = 2: 340 of 180000 shifts in double, none in
        quad-double; h = 4: 208 and 42 of 45000). Random bands at the
        eigenvalues of single leading submatrices: no error.
      - Why: the count is Wilkinson's: the signs of the leading principal
        minors, from an elimination with pairwise exchanges. Each sign is
        exact for its own nearby matrix, not one symmetric matrix for all
        of them, so the count is that of no nearby symmetric matrix when
        several leading minors are (nearly) singular together, as in the
        ones bands, whose leading blocks of T + I have rank 1. Druinsky,
        Carlebach, Toledo, "Wilkinson's inertia-revealing factorization
        and its application to sparse matrices" (NLA&A 2018, arXiv
        1511.08547) show the same: not backward stable for the inertia,
        the Givens variant included (n = 2048: 1026 against 1024), the
        cause the singularity of leading minors. Two repairs of the sign
        rule (a scaled replacement of zero pivots; a recount at a shifted
        x on a zero pivot) left h = 2 at 342 and 339 wrong counts: most
        wrong counts arise without an exact zero pivot.
      - Decided (Kon, 2026-12-24): no repair of the sign rule, which no
        search can prove (option (b)); the counts get a symmetric band
        factorisation (option (a)), Kaufman's retraction algorithm: L.
        Kaufman, "The retraction algorithm for factoring banded symmetric
        matrices", NLA&A 14 (2007) 237-254.
        - A congruence (Bunch-Kaufman's algorithm D, 1x1 and 2x2 pivots,
          alpha about 1/3, the pivot test's sigma the whole r-th column)
          with the band restored after each 2x2 pivot by congruences in
          the planes (j, r-2) (stabilized elementary transformations, from
          the second row of Z = E^-1 Y^T, the fill outside the band being
          of rank 1). So the computed D is that of A + E with E
          symmetric, and Sylvester's law gives inertia(A + E) exactly.
        - The count: every 2x2 pivot has det < 0 (alpha lambda^2 >
          |a11| sigma >= |a11 a_rr|, with a margin (1 - alpha) lambda^2),
          so the count is the negative 1x1 pivots plus the 2x2 pivots; no
          pivmin, a zero column an exact zero eigenvalue.
        - At h = 2 no retraction is ever needed (r - p <= 2 keeps the
          band): Bunch-Kaufman's algorithm D for pentadiagonal matrices.
        - Cost on paper 1/2 h^2 (1x1 pivots only) to 5/4 h^2 (2x2 pivots
          only) multiplications per row. The pivot choices depend on the
          shift, so the batched count (shifts in SIMD lanes) does not
          carry over as it is.
        - Accuracy: the paper's losses (Table V) are in solving Ax = b
          (the factors' growth, as with Bunch-Kaufman); `factorise` and
          `solve` keep the pivoted LU. What the count depends on is the
          growth of the reduced matrices (bound 4^(n-1); observed up to
          about 360 at m = 200, Figure 5), to be measured for h <= 32.
        - The paper has no backward-error analysis for the inertia: we
          give one (inertia(D) = inertia(A + E), ||E|| <= c u rho ||A||).
      - Steps: **R1** a Python prototype in the explicit form (the fill
        formed and removed), checked in exact rational arithmetic
        (against an exact inertia) and in double (E = W D W^T - A
        measured, the count against Weyl's bounds from E, the failing
        bands of the finding, growth against the pivoted LU's), h = 2 to
        32; **R2** a C++ probe of the count on the band in double,
        double-double and quad-double (the paper's formulation: Q from Z,
        the fill of rank 1 never formed), the probes' search again, the
        time against the present count for every h; **R3** `count` and
        `countBatch` in the library (`factorise`, `solve` unchanged; the
        digests change), then N6b2c's tests (ready in the sandbox, not
        yet synced).
      - **R1** *(done)*: `prototype/retraction.py`
        (`python3 retraction.py exact | ones | random | search | alpha`,
        `--alpha kaufman | bunch-kaufman`, `--scale` for the search; about
        15 minutes for all on two cores). The algorithm on a dense copy
        (the band checked after every step), on float64 and, on arrays of
        `Fraction`, exactly; with the congruences recorded, W (the inverse
        of their product) and E = W D W^T - (A - x I) in long double. A
        port of the library's count (`wilkinson`, the probe's, which
        agrees with the library) for comparison.
        - The fill, derived for the prototype: after the 2x2 pivot on p,
          p+1 with rho = r - p, in the reduced matrix (0 at p + 2) the
          entries outside the band lie in the columns 0 .. rho-3 and the
          rows m+1 .. rho+m-2 and are y2[i] z2[j]; column rho-2 holds
          y2[i] z2[rho-2] in the same rows (its own band entries end at row
          m-1). The congruences of the planes (j, rho-2) leave no other
          fill. The lower triangle is updated as y[i] . (Y E^-1)[j], so in
          the fill's rows (y1 = 0) the fill is the single product y2[i]
          z2[j] and its residue after the congruence of order u.
        - Exact arithmetic (h = 2 .. 32, integer bands with entries in
          {-2 .. 2}, ones bands, 390 integer shifts per h, both alpha):
          the fill removed exactly, W D W^T = A - x I exactly, the count
          equal to the exact inertia (an independent dense congruence) in
          every case; the interchanges of the retraction are exercised
          (553 of 1515 retractions in a run at h = 4, 6, 8).
        - The probes' search (integer bands {-1, 0, 1}, n = 3 .. 40, every
          tenth the zero-diagonal ones band, shifts -4 .. 4; 556200 shifts
          over h = 2 .. 32, for each alpha): the retraction count never
          wrong; the library's count wrong 2507 times (h = 2: 386 of
          216000, h = 3: 1560 of 108000, h = 4: 503, h = 6: 56, h = 8: 2).
          The failing case of N6b2c (zero diagonal, ones, x = -1): allowed
          29 .. 30 at h = 6, n = 64; retraction 29, library 27 (h = 8, n =
          200: 92 .. 96, retraction 92, library 97 in the sandbox, 88 in
          the VM on Kon's Mac: pivmin follows ||A|| from the platform's
          eigensolver, and the library's count follows the last bits of
          pivmin; the retraction count is the same on both).
        - Generated bands in double (`random`: normal, outer (the h-th
          diagonal 100 times larger: r - p about h, the most retraction),
          graded (1 to 1e-12), ones, zero diagonal; n = 64, 200; 24 shifts
          each in the spectrum, at eigenvalues and at eigenvalues of
          leading submatrices, the ones bands also at -1, 0, 1): no wrong
          count, and every count within Weyl's bound from the measured E.
        - The size of E, worst ||E|| / (u ||A - x I||) over those runs, and
          the growth (max |entry| of the reduced matrices / max |A - x I|;
          the library's elimination for comparison, at most about h):

          | h | E, alpha 1/3 | E, alpha 0.6404 | growth 1/3 | growth 0.6404 |
          |---|---|---|---|---|
          | 2 | 3.7 | 6.0 | 9.1 | 6.7 |
          | 3 | 12.8 | 7.1 | 12.4 | 9.2 |
          | 4 | 14.0 | 10.5 | 19.8 | 10.0 |
          | 6 | 19.5 | 15.9 | 161.9 | 10.3 |
          | 8 | 46.2 | 18.9 | 55.0 | 40.2 |
          | 12 | 84.0 | 275.8 | 806.5 | 74.0 |
          | 16 | 225.6 | 68.4 | 130.8 | 47.8 |
          | 24 | 992.8 | 201.0 | 222.6 | 148.2 |
          | 32 | 3702.3 | 1013.5 | 205.0 | 101.4 |

          From h = 16 on the largest values come from the outer bands; on
          the normal bands E is at most 74 (1/3) and 182 (0.6404) at h = 32.
        - What E follows: || |W| |D| |W^T| || (h = 32, outer, alpha 1/3:
          E 2095 u, || |W||D||W^T| || 3637 ||A||, max |W| 210; for the
          other cases E / || |W||D||W^T| || between 0.2 and 1.1), not the
          retraction (|c| <= 1): the multipliers of 1x1 pivots chosen by
          step 4 (lambda / |a11|, unbounded; up to 54 measured) and of the
          2x2 pivots (up to 24). This is the growth of the factors the
          paper mentions (as Bunch-Kaufman's, Ashcraft, Grimes, Lewis): it
          matters for the count too, not only for solves, because the
          backward error of the congruence is of order u |W| |D| |W^T|.
        - alpha: Bunch-Kaufman's 0.6404 gives less growth than Kaufman's
          1/3 at most h (the alpha study: worst growth over 24 shifts at n
          = 200 at most 10.8 for 0.6404 on normal and outer bands, against
          up to 113 for 1/3), at the price of more 2x2 pivots (1.5 times)
          and a weaker worst-case bound (per 2x2 step with retraction 4 +
          8 / (1 - alpha) = 26 instead of 16).
        - What follows for BI2: at h <= 8 ||E|| <= 46 u ||A - x I|| (19 u
          with 0.6404), and the count is that of A + E, never wrong beyond
          it; at h >= 12 up to
          1000 u (0.6404) on bands with a dominant outer diagonal. The
          double-double and quad-double counts lose about 10 of 106 and
          212 bits there, which leaves `kIsolationLimit` (2^-88) safe; the
          double counts of bisection would place brackets to about 1e-13
          ||B|| on such bands. Whether that harms BI2's results (the
          grouping gap is 64 eps ||B||, eigenvalues are then refined by
          inverse iteration) is for R2 and R3 to measure.
        - Open for Kon: alpha (0.6404 proposed); how to treat large h if
          R3's tests show losses (accept, finish the double bisection with
          double-double counts, or drop large h in N6c).
        - *Reviewed (Kon): OK. Decided: alpha = 0.6404 (Bunch-Kaufman's),
          for its smaller growth; large h decided on R3's results.*
      - **R2** *(done)*:
        `prototype/bench/retraction_count.cpp`, `RetractionCount<H>::count`
        on `SymmetricBand<H>` in double, double-double and quad-double
        (build and run in its header; `-DRETRACTION_CHECKS` checks every
        interchange of the retraction against the band).
        - The count: the reduced matrix's lower band column by column in a
          ring of the columns p .. p + 2H, loaded from T as they enter (no
          pivmin: a zero column is an exact zero eigenvalue). A 2x2 pivot
          in the paper's reverse formulation: the row and column r of B
          become those of the old row p+1 (the interchange), L = Y E^-1,
          the congruences of the retraction (from L's second column, as R1)
          on B, Y and L, B staying in the band (every interchange stays in
          the band of both rows, checked), then the rank-2 correction on
          the band only (one term in the rows from H-1 on, where y1 is
          zero). The fill is never formed. Not done: the paper's split of
          the correction into regions.
        - Found and fixed (here and in R1): the test alpha lambda^2 > |a11|
          sigma underflows for tiny lambda. In the search, quad-double, H
          = 2: a rounding residue lambda = 1.5e-263 over a11 = 0 (an exact
          zero eigenvalue in exact arithmetic), alpha lambda^2 = 0, a 1x1
          pivot on 0, NaN, a count of 9 for 12 .. 13. Now: a11 = 0 with
          lambda != 0 is a 2x2 pivot, and the test is |a11| / lambda <
          alpha (lambda / sigma) (sigma >= lambda).
        - Checks (GCC 13, the sandbox; all pass): the search (as R1's,
          integer shifts -4 .. 4; 68508 shifts over H = 2 .. 32) never
          wrong in double, double-double or quad-double; the library wrong
          373 times in double and 25 in quad-double (H = 2: 50 and 0, H =
          3: 269 and 1, H = 4: 50 and 16, H = 6: 4 and 7, H = 16: 0 and 1).
          Generated bands (normal, outer, graded, ones, zero diagonal; n =
          300): every count at the midpoints of the gaps wider than 1e-9
          ||T|| exact in the three types (about 2170 per H); at the
          eigenvalues and at eigenvalues of leading submatrices (2726 per
          H) within 1e-9 ||T||; the double counts' radius (the distance
          from x within which eigenvalues must be moved to explain the
          count) at most 29 u ||T||.
        - Time (ns per row and shift, 8 shifts across the spectrum, n =
          2000; GCC 13 -O3 -march=native, the sandbox, a few tens of per
          cent noise), retraction / library:

          | H | double normal | double outer | dd normal | qd normal |
          |---|---|---|---|---|
          | 2 | 24.6 / 20.0 | 23.5 / 16.8 | 144 / 186 | 1910 / 2216 |
          | 3 | 25.7 / 40.7 | 29.5 / 36.9 | 157 / 227 | 2697 / 3570 |
          | 4 | 39.8 / 62.4 | 30.3 / 53.1 | 302 / 326 | 3634 / 5736 |
          | 6 | 59.5 / 90.2 | 80.3 / 84.3 | 377 / 505 | 7108 / 12953 |
          | 8 | 47.8 / 155.0 | 58.3 / 141.9 | 392 / 686 | 8653 / 17406 |
          | 12 | 113.9 / 249.6 | 155.3 / 233.0 | 731 / 1472 | 17794 / 40290 |
          | 16 | 161.4 / 254.6 | 232.5 / 227.4 | 1034 / 2273 | 28181 / 67351 |
          | 24 | 340.1 / 559.4 | 550.8 / 507.9 | 2389 / 5427 | 68440 / 180506 |
          | 32 | 302.4 / 562.7 | 895.6 / 747.1 | 2262 / 5532 | 86489 / 238405 |

          n = 200000 (double, normal) the same ratios (H = 2: 21.3 / 17.0,
          H = 8: 68.8 / 177.7, H = 32: 307.7 / 594.4). Per row 0.12 to 0.17
          2x2 pivots; retractions per row 0 (H = 2) to 1.2 (normal, H = 32)
          and 3.7 (outer, H = 32).
        - So the retraction count costs less than the library's single
          count from H = 3 on (0.3 to 0.7 of it on normal bands; on the
          outer bands, where retractions are many, 0.4 to 1.0 up to H = 8
          and 0.7 to 1.2 from H = 12 on), in all three types; more at H = 2
          in double (1.2 to 1.4).
        - But BI2's bisection uses the library's batched count where it
          pays (H <= 4): countBatch x8 is 6.5 ns per row and shift at H =
          2 (normal, GCC), 3.8 times faster than the retraction count (H =
          3: 2.3 to 3.3, H = 4: 1.6 to 2.3). The retraction count has no
          batched form: its pivot choices (1x1 or 2x2, r, the
          interchanges) depend on the shift, so the shifts of a batch walk
          the rows at different speeds. At h = 2, the default, the double
          bisection's counts would become about 3.8 times dearer unless
          the retraction count gets a batched form (interleaved lanes, each
          at its own row) or is specialised for H = 2 (Bunch-Kaufman's
          algorithm D on a pentadiagonal matrix, which never retracts).
          With clang (the sandbox) the library's batch at H = 2 gains less
          (12.1 against the retraction's 17.1).
        - *Reviewed (Kon): OK. Decided: the plain retraction count for every
          h, no batched form and no special H = 2 kernel for now; the aim
          is a larger h (about 16) in the end, where the H = 2 path is not
          needed. Bunch-Kaufman's algorithm D for H = 2 only if larger h
          fails and BI2 goes back to pentadiagonal T.*
      - R3 in three steps: **R3a** the count in the library, the
        signatures unchanged (countBatch one shift after the other, pivmin
        ignored by the counts); **R3b** the signatures and BI2 without the
        batches (count without pivmin, countBatch, `kCountBatch` and the
        batched statistics removed); **R3c** N6b2c's tests (h > 2 in the
        stage), their CTests, and the measurements.
      - **R3a** *(done)*: the retraction count in the library.
        - `src/BandKernels.hpp`: `count` is the retraction count of R2
          (the same code: `Window`, `pivot1`, `pivot2`, `interchange`,
          `congruence`, `kAlpha`; `pivmin` unnamed and unused, kept until
          R3b); `countBatch` calls `count` shift by shift for every H (the
          interleaved branch removed: it gave the former count's counts),
          `kBatchPays` removed; `eliminate` and `factorise` unchanged (the
          count they return is the former one, used by nothing but the
          tests' comparisons of the dispatch); the file comment describes
          the count, its backward error (R1) and its cost (R2).
        - `tests/test_band_kernels.cpp`: check 1c, counts at singular
          leading minors: per H 120 integer bands with entries in {-1, 0,
          1} from the hash (40 for H > 8; n = 3 .. 40) at the shifts -4 ..
          4, and the zero-diagonal ones bands of n = 64 and 200 at -1, 0,
          1; every count in the three types between the eigenvalues below
          x -+ 1e-9 ||T|| (DSYEVD). Checks 1, 1b, 5 unchanged (countBatch
          against count holds trivially now).
        - `prototype/bench/retraction_count.cpp`: the former count (single
          and batched, verbatim) as `FormerCount<H>`, so the comparison
          stays reproducible; check 3, the library's count equal to the
          probe's bit for bit (in the three types, at every shift on an
          eigenvalue of check 2). `band_kernels.cpp`: check 1 without count
          and countBatch (its own count stays the elimination's).
          `batch_variants.cpp`: "current" is the former batched code (the
          same as "held copy").
        - Comments: `BisectAndInvIter.hpp` (`kCountBatch`),
          `benchmark_count.cpp` (countBatch one shift after the other).
        - Results (the sandbox, GCC 13): all 165 tests pass
          (`band_kernels.narrow` 2.7 minutes, `.wide` 6.1). Check 1c with
          the former count (the test compiled against the old header): 6
          failed checks, at H = 2, 3, 4, 6, all on the zero-diagonal ones
          bands. The solver's digests (the five cases of N6b1): the
          eigenvalues' (`digest_w`) the same bits as before, the vectors'
          (`digest_z`) changed, as expected (the brackets, and so the
          starting shifts of inverse iteration, differ in the last bits):
          n = 1500 np 1 0a3d51f2f18c29fa, np 4 bdf098a99ac7573c; 1200
          degenerate 2fb6c8941bb20748, cluster_1e-14 b7969c9bcd7f1758; 900
          double 2a992d6215b1b4d3.
        - *Reviewed (Kon): OK. Committed. From the review: a loop limit
          that is a call is computed once in the init statement
          (C++PORT.md, D11), first in R3a's count, then in all the code
          (below).*
      - **Loop limits** *(done)*: D11's new rule applied
        to all the code (`src`, `tests`, `benchmarks`, `examples`,
        `prototype/bench`): 105 loops, found and rewritten by a script that
        parses every `for` header and skips a limit the body may change
        (an assignment, `push_back`, `erase`, ... on an object of the
        limit), then each looked at by hand: 29 files. Hand-made: the
        bisection's batches under `#pragma omp parallel for` (limit before
        the pragma), the merge of ranges (`r < end && end > 1`, the body
        breaks right after its `erase`), the isolation check of
        `test_bisect_and_inv_iter` (`if (run.size() <= 1) continue;` in
        place of the guard in the condition), names where `end` would
        shadow or clash (`blocks`, `width`, `algorithms`, `sizes`,
        `threads`, `column`). Left: `entry != held.end()` (the body
        erases). The build with `-Wshadow` gives no warnings. Results the
        same bits: the solver's digests equal R3a's.
        - *Reviewed (Kon): OK, all tests pass on macOS and Varuna.
          Committed. benchmark_count on Varuna (icpx), h = 2: the count 13.3
          ns per row and shift, countBatch the same for every W (one shift
          after the other), as expected after R3a.*
      - **R3b** *(done)*: the interface without the
        batched count (scope confirmed by Kon).
        - `src/BandKernels.hpp`: `count(band, x)` without pivmin (in
          `BandKernels<H>` and `BandDispatch`); `countBatch` removed from
          both; `eliminate`'s pivmin documented for factorisations only; the
          file comment says which kernels keep the former bits at H = 2
          (elimination, solves, apply, rayleigh) and that the count and the
          batched count changed.
        - `src/BisectAndInvIter.hpp/.cpp`: the bisection counts every open
          interval's midpoint on its own (`#pragma omp parallel for
          schedule(dynamic)` over them, as before over the batches): `Batch`,
          `kCountBatch` and `BisectionCounts` removed, `bisectRange` returns
          the number of counts (`m_bisectionCounts` an `Index`); every count
          call without pivmin. `countPivmin` removed: the starting interval's
          margin is max(2 n eps ||B||, the smallest normal double) instead
          of 2 n eps ||B|| + eps^2 ||B|| (dstebz's pivmin term; Kon's review
          of the first R3b). The floor keeps B = 0 (and a B of subnormal
          norm) working: a point interval could not give the counts 0 and n.
          Otherwise eps^2 ||B|| is below half an ulp of 2 n eps ||B||, so the
          intervals, and all brackets, keep their bits. The file comment:
          the count's backward error (the retraction's E, R1) in place of
          "a few eps ||B||", no pivmin for counts, the batches as history.
        - `BandKernels<H>::factorise` (and `BandDispatch::factorise`):
          `eliminate` folded into it, returns nothing (the sign count, which
          only the dispatch test compared, removed with its bookkeeping), the
          factors by reference; the arithmetic unchanged, so the factors and
          the solves keep their bits. The file comment keeps the former sign
          count as history. `test_band_kernels` check 5 and
          `prototype/bench/band_kernels.cpp` check 1 compare the factors
          only.
        - Tests: `test_band_kernels` without check 1b (countBatch against
          count) and without countBatch in check 5; `test_bisect_and_inv_iter`
          without the share of batched counts and its check (> 0).
        - `benchmarks/benchmark_count.cpp`: times the count alone (ns per row
          and shift, fastest of --repeat) and prints the number of
          eigenvalues below the shifts, summed, as a check that is the same
          on every machine; any --shifts >= 1; RESULT `ns=... below=...`;
          README and the CMake comment accordingly. The sandbox (GCC 13):
          h = 2 17.0 ns, below = 1013007; h = 8 37.2 ns, below = 1011599.
        - `prototype/bench/retraction_count.cpp`: check 3 without pivmin.
        - Results the same bits: the solver's digests equal R3a's.
        - *Reviewed (Kon): OK, all tests pass on macOS and Varuna.
          Committed.*
      - **R3c** *(done)*: N6b2c's tests of the stage for
        h > 2 (the changes made before the finding, brought onto R3b).
        - `tests/support/TestBands.hpp/.cpp`: `Band` of any h (`h`, `d`,
          `o[k-1][i] = T(i, i+k)` in place of e, f; `view()` for any h;
          `subdiagonals()` for the D&C checks h = 2). `direct(kind, n, h =
          2)`: the ten kinds with their couplings on all h off-diagonals
          (random T(i, i+k) = element(i, i+k); tridiagonal: only k = 1;
          split: zero where a leaf of 64 rows ends after one of the rows i
          .. i+k-1; deflating, clustered: scaled as before; glued: 1e-8 for
          every coupling across a block's end, `i % 21 + k >= 21`; identity;
          zero diagonal with couplings 1; sawtooth and dimerised:
          `withUnitCouplings(name, d, h)`, for h > 2 all h off-diagonals 1),
          named ", h = h" for h > 2. For h = 2 the matrices before, bit for
          bit. `reduce` gives h = 2; `dense` any h.
        - `tests/test_bisect_and_inv_iter.cpp`: "--wide": the direct T of
          every supported h > 2 (`SupportedHalfBandwidths`) instead of those
          of h = 2, n = 1, 2, 3, 7, 64, 200, both grid orders, all checks of
          the stage (splitting, the bisection's certified, narrow, ordered
          brackets and their distance to B's eigenvalues by double-double
          counts and to LAPACK's, grouping, the separated vectors, both
          paths of the groups and 212 bits for all, the same bits on one
          process with one thread) but those that need h = 2 (round sizes,
          constructed and random brackets of S3, the moves over several
          rounds, the D&C); the time per h printed. In both modes the new
          splitting cases of h = 3 and 8. Without "--wide" the output is
          the same as before, digests included.
          `tests/test_band_kernels.cpp` and `test_band_eigensolver.cpp`:
          TestBands' o in place of e, f.
        - `tests/CMakeLists.txt`: `bisect_and_inv_iter.wide.np1` (one
          thread; TIMEOUT 1800) and `bisect_and_inv_iter.wide.np6.threads2`
          (TIMEOUT 3600).
        - Results (the sandbox, GCC 13, one process, one thread; 586 s): all
          checks pass, also the zero-diagonal ones bands that failed before
          R3. 960 cases, 44320 eigenvalues: brackets at most 2 eps ||B||
          wide and within 2 eps ||B|| of B's eigenvalues (double-double
          counts; bounds 2), LAPACK's eigenvalues within 35 eps ||T|| of
          their brackets (bound 64); separated vectors: residual 8.4e-17,
          pairs 1.6e-16; groups on the paths chosen: residual 3.3e-16,
          pairs 4.0e-16, eigenvalue error 0.13 times the tolerance; all in
          212 bits: 8.4e-17, 1.6e-16 (154 vectors by Rayleigh quotient
          iteration, 242 positions to the safety net, none not converged).
          The precision constants (`kGroupGap`, `kRayleighResidual`,
          `kIsolationLimit`) need no change. Time per h: 13.5, 14.7, 22.8,
          30.0, 46.9, 76.0, 148.4, 233.7 s for h = 3 .. 32. On two
          processes (one thread each, 565 s): all checks pass, and the digest
          of Z and w of the direct T is the same as on one,
          def91efe47ac7785. The run on six processes with two threads each
          (the new CTest) is left to Kon's machines.
        - *Reviewed (Kon): OK, all tests pass on macOS and Varuna.
          Committed. N6b2 complete.*
    - **N6b3**: the reduction for h. Decided (Kon, 2026-12-25):
      - Steps: **N6b3a** the reflectors by Householder column by column at
        h = 2 only (the internals of `computeReflectors`; the change of the
        numerics alone: h = 2's results change within rounding, the
        digests change); **N6b3b** h at run time in the reduction (a
        constructor argument, `PentaSolver` still passing 2): the tuple's
        reflectors for any h, its compact WY T (h x h, from the betas and
        U^T U, in `computeUpdateVectors`' allreduce), the update vectors and
        the panel's update for h vectors, v := A u as h / 2 passes of the
        pair kernel over a chunk in L1 (+ one vector for odd h; N6a2),
        the band output, the first panel's base 2 + (n - 2) mod h; at h = 2
        the same bits as N6b3a; tests for every supported h in
        `test_reduction_invariants`, Q formed by the back-transformation of
        that h; **N6b3c** the reduction's workspaceBytes(h), the chunks for
        large h (N6a5), its time per h by `benchmark_solver`.
      - The band output: e in h parts at stride lde, e[k lde + c] = T(c -
        k - 1, c), k = 0 .. h - 1 (eigen_prd's convention; at h = 2 its two
        parts); the back-transformation's betas are the last part.
      - The block size rounded up to a multiple of h (48 fits every h up to
        24; 64 at h = 32).
      - Memory: the multiply's U u vectors per kernel panel of 256 columns
        grow to h / 256 of the local matrix (6 % at h = 16, 12.5 % at 32,
        0.8 % now): accepted for now, counted in the memory estimate,
        revisited in N6c if h >= 16 wins.
      - The statistic `dependentPairs` becomes `dependentColumns`.
    - **N6b3a** *(done)*: the pair's reflectors by
      Householder column by column.
      - `src/PentadiagonalReduction.cpp/.hpp`, `computeReflectors`: the
        second column (global `column`, pivot row L - 1) first: the squared
        norm of its rows 0 .. L - 2 (scaled by each process's local
        maximum, as before), x(L - 1) and A(L, column) summed over the grid
        column by grid column 0 and broadcast along the grid row (every
        sum here so, every process the same bits); sigma_1, u_1, beta_1 as
        before (u_1(L - 1) = x(L - 1) - sigma_1, beta_1 = -u_1(L - 1)
        sigma_1); the first column reflected by it (u_1^T w_0 summed the
        same way); its reflector from its rows 0 .. L - 2 (pivot L - 2),
        its row L - 1 T's entry. Three sums per pair (two without a second
        reflector) where the Gram matrix's two passes took two. The output
        as before (e, m_c = diag(1 / beta), u in the panel and both
        distributions), so the rest of the reduction and the
        back-transformation are unchanged.
      - C12's rules reduce to one: a part to eliminate of squared norm at
        most (eps max |a_ij|)^2 is rounding residue, no reflector (u = 0,
        beta = 1), the pivot entry T's entry as it is; `kDependence` and
        the two passes gone. `dependentColumns()` counts such columns whose
        part was not zero (an A already in the band counts none); the
        solver's log line and the README, `benchmark_solver`'s comment
        accordingly. A pair with L = 2 (the first panel's): the first
        column has nothing to eliminate, no reflector (the Gram pair
        reflected its single entry, a sign change).
      - Results: `test_reduction_invariants` (all its families, the
        dependent ones of C12 included; 30 CTests up to 20 processes) pass,
        the worst values as before within a few per cent (two processes,
        n = 1 .. 200, both orders and block sizes: ||AQ - QT|| at most
        2.06e-15 against 2.09e-15 for the families; all ones 1.32e-14
        against 1.52e-14, its ||Q^T Q - I|| 6.4e-14 against 3.1e-14, the
        tolerance 5.3e-13 at n = 200; A already pentadiagonal now exactly
        0, no reflector, against 3.9e-16). The solver's digests change
        (BI2): n = 1500 np 1 741e14d0ba17133b / 67c2026ac1574062 (w / z),
        np 4 7cba3316ce3c137b / 0b2356c7255b4403; 1200 degenerate
        01cb8a23a38cd139 / 1e1e1878a5e2d086, cluster_1e-14
        99c7882c87a12613 / 6535fb5b33f7b3c8; 900 double 03049ceff995efd0 /
        a21791b9782fe30c.
      - *Reviewed (Kon): OK, all tests pass on macOS and Varuna.
        Committed.* On Kon's macOS (4 processes) min(i, j) + 1 now at most
        1.21e-15 (below 0.1 units of max(n, 32) eps; 4.4 before, the case
        that held the first tolerance at 10).
      - **N6b3a2** *(done)*: the tolerance of ||AQ - QT||
        in `test_reduction_invariants` from 10 to 5 units of max(n, 32) eps
        (P5: 10 times the worst measured, 0.46, the all-ones matrix at
        n = 130 on two processes; every other matrix at most 0.14). Measured
        in the sandbox on 1, 2, 4 processes and 6 processes of 2 threads,
        all matrices, n = 1 .. 200; the worst values of the other measures
        (all ones: ||Q^T Q - I|| 1.44, trace 0.56; norm 0.19, eigenvalues of
        T 0.53) leave their tolerances (12, 5, 2, 6) as they are. The file
        comment's table now has both measurements.
        - *Reviewed (Kon): OK, all tests pass on macOS and Varuna.
          Committed.*
    - **N6b3b** *(done)*: h at run time in the
      reduction.
      - `PentadiagonalReduction(grid, n, blockSize, halfBandwidth, timed)`,
        h = 1 .. 64 (kMaxHalfBandwidth: the kernel's dot products of a
        share on the stack); `PentaSolver` passes its kHalfBandwidth (2),
        e with h parts, the back-transformation's betas from the last;
        `TestBands::reduce` keeps 2. The block size rounded up to a
        multiple of h, then capped at n; firstBase = 2 + (n - 2) mod h
        (2 + n mod 2 at h = 2), so the panels hold whole tuples and the
        first tuple's columns c <= h, with nothing to eliminate, keep their
        entries (no reflector); `finalise` takes the upper parts of the
        columns left of it (e(1) alone broadcast as before, more values
        summed, ordered as the reference's three for odd n).
      - `computeReflectors`: the tuple's columns L .. L + h - 1 from the
        last, each its reflector from one sum of h + 1 values (squared
        norm, pivot, the entries in the band below the pivot), then the
        earlier columns reflected by it (one sum of its k products); 2 h - 1
        sums per tuple (3 at h = 2, about 2 per column for large h). The
        band output e(k lde + c) = T(c - k - 1, c), sigma in the last part.
      - `multiplyMatrix`: the h vectors in passes of two through the pair
        kernel of C2 (plus a one-vector kernel for odd h), each chunk of a
        share passed h / 2 times while it is in the cache, so A is read
        from memory once per tuple; chunk rows min(160, 30 KiB / (16 h))
        rounded down to a multiple of 8 (160 up to h = 12, 120 at 16, 56 at
        32; provisional, N6b3c times them); the messages carry all h
        vectors.
      - `computeUpdateVectors`: the products (u_i^T v_j, u_i^T u_j, and per
        previous column v_l^T u_k, u_l^T u_k; the reference's layout and
        message sizes at h = 2), G symmetrised and corrected by the previous
        columns, v corrected by them two at a time (then one: with odd h the
        count can be odd), the compact WY C (upper triangular, C(0 .. j-1,
        j) = -c_j C u^T u_j), S = C G C^T, v := v C^T - u M.
        `updatePanel`: two k per pass over a column, then one.
      - `VectorRedistribution`: a group of up to maxVectors vectors at a
        stride in one message (`rowsToColumns(length, count, x, ldx, y,
        ldy)`; the pair's call unchanged, the same message for two);
        `test_vector_redistribution` checks 1, 2, 3 and 5 vectors (2 bit for
        bit the pair's).
      - h = 2 bit for bit N6b3a: the digests unchanged (n = 1500 np 1
        741e14d0ba17133b / 67c2026ac1574062, ... as N6b3a), also built
        with FMA (EIGENEXA_ARCH=native) by clang, which contracts a * b + c
        within an expression as Apple's clang does (n = 1500 np 1
        c225a388aa8257c6 / 2c868c33b84626d9 for both), and by gcc. For
        that each sum of products in `computeUpdateVectors` has its first
        two terms in one expression, and an off-diagonal M whose lower part
        is one product adds it to the upper part, as the reference's
        expressions: so the same products are fused.
      - Tests: `test_reduction_invariants --h H` one h, `--wide` every
        supported h > 2 (3, 4, 6, 8, 12, 16, 24, 32) with the tolerances
        of h = 2 (the same units); "pentadiagonal" is now "band" (A already
        in the band of h). The back-transformation alone and the thread
        independence for each h too. New CTests reduction_invariants.wide
        .np1, .np4, .np6.threads2 (30, 47, 79 s in the sandbox). All pass
        in the sandbox on 1, 2, 3, 4, 8 processes and 6 of 2 threads; the
        worst values over all matrices for h = 3 .. 32 on 4 processes, as
        h = 2's: ||AQ - QT|| at most 1.97e-15, ||Q^T Q - I|| 2.22e-14,
        trace 3.5e-15, norm 1.0e-14, eigenvalues of T 1.4e-14. Also h = 1
        and 5 (n = 65, by `--h`). The CTest subset (166 tests, all the
        reduction's grid tests up to 20 processes and the wide ones among
        them; without the BI2 wide and adversarial runs and the solvers'
        runs on 12 to 20 processes) passes.
      - Left for N6b3c: `workspaceBytes(h)` (still h = 2's), the chunk
        rows and the reduction's time per h.
      - *Reviewed (Kon): OK, all tests pass on macOS and Varuna; the four
        choices agreed (h = 1 .. 64, `TestBands` at h = 2, workspaceBytes
        in N6b3c, the label "band"). Committed.*
    - **N6b3c** *(done)*: the reduction's memory and time
      for h.
      - `PentadiagonalReduction::workspaceBytes(grid, n, blockSize, h)`:
        every buffer of h (m_packed, m_panelRows, m_updateProducts, the
        products' operands and groups, the tuple's matrices, the small
        vectors of computeReflectors and finalise, VectorRedistribution's
        for h vectors); `PentaSolver` passes its kHalfBandwidth.
        `test_memory_estimate` also measures the reduction alone for h = 1,
        2, 3, 8, 16, 32, 64 (n = 37, 1000): each process's heap peak against
        its own estimate; measured / estimate 0.89 .. 1.00 on 1, 4 and 6 (2
        threads) processes, the shortfalls a few KiB, within the test's
        slack as at h = 2 before.
      - h = 2's time after N6b3b (sandbox, -march=native, n = 2000, two
        processes): the reduction 9 % slower than N6b3a's, the panel part
        45 %, the multiply 7 %. The panel: the general products were one
        per pass over the rows (each sum's additions wait on each other;
        N6b3a summed four in one pass) and the vector updates small loops
        over h per row. Now the products in groups of up to four per pass
        (a previous column's four at h = 2, as before), the corrections of
        v and v := v C^T - U M in passes over blocks of 512 rows (they
        vectorise): the panel part 12 to 20 % faster than N6b3a's. The
        multiply: N6b3b's chunk rows were a run-time value (6 to 11 %
        slower than the compile-time 160, the fastest of 8 repeats, n =
        1200, one process); the chunk rows are a template parameter of
        multiplyPanel again: 160, 80, 40 or 20, chosen by h (160 up to
        h = 12, then halved until the 2 h vectors' rows fit 30 KiB: 80 up
        to 24, 40 up to 48, 20 beyond); the multiply as N6b3a's. Every
        element's arithmetic unchanged: the digests (also of the FMA builds
        of N6b3b) as N6b3a's.
      - `benchmarks/benchmark_band_reduction`: the reduction stage alone
        for a list of h (`--h 2,4,8`), with `--mf`, `--chunk 160|80|40|20`
        (a constructor argument of the reduction, 0 = by h), `--order`,
        `--repeat`; prints its parts, GFLOP/s and the multiply's GB/s
        (4 n^3 / (3 h) bytes: the remaining matrix read once per tuple). A
        CTest smoke run (n = 300, h = 2, 3, 16). `benchmark_solver` gets h
        with the option in N6b4.
      - Sandbox (indicative only): n = 2000 on two processes, A in the
        cache: the reduction 2.0 to 2.2 s for every h from 1 to 64, the
        multiply 0.35 to 0.45 s (bound by its arithmetic, the same for
        every h), the trailing update 1.4 s, the panel part 0.13 s up to
        h = 16, 0.21 at 32, 0.27 at 64. n = 5000 on one process (A from
        memory): the multiply 12.7 s at h = 2, 8.0 to 11.1 s at h = 16 and
        8.3 to 10.8 s at h = 32 over the chunk sizes; the run-to-run noise
        (about 25 %) is larger than the chunk sizes' differences, so the
        rule stays provisional. On Varuna, with less bandwidth per core,
        larger h should pay more: N6c (`benchmark_band_reduction --n 20000
        --h 2,4,8,16,32`, and `--chunk` for h >= 16).
      - Tests: the digests as N6b3a's; `reduction_invariants` (all 33,
        the wide ones included), `memory_estimate`, `vector_redistribution`,
        `penta_solver` on 1, 2, 4 processes, `penta_solver_families` and
        the new `band_reduction_benchmark` pass (47 CTests).
      - *Reviewed (Kon): OK, all tests pass everywhere; the separate
        benchmark agreed. Committed.*
      - Varuna (Kon, 2026-12-27; n = 20000, 4 processes of 2 threads on a
        2 x 2 grid, pinned to physical cores, fastest of 3):

        | h  | reduction        | multiply | its GB/s | trailing | panel |
        |----|------------------|----------|----------|----------|-------|
        | 2  | 164.7 s          | 136.4 s  | 39.1     | 22.5 s   | 4.9 s |
        | 4  | 98.6 s (1.7x)    | 71.7 s   | 37.2     | 22.5 s   | 3.4 s |
        | 8  | 65.9 s (2.5x)    | 39.3 s   | 33.9     | 22.6 s   | 3.1 s |
        | 16 | 54.2 s (3.0x)    | 27.1 s   | 24.6     | 22.8 s   | 3.4 s |
        | 32 | 59.9 s (2.8x)    | 31.7 s   | 10.5     | 22.0 s   | 5.1 s |

        Up to h = 8 the multiply is bound by the memory (34 to 39 GB/s,
        its time about 1 / h): A read once per tuple works. From h = 16 by
        its arithmetic ((2/3) n^3 for every h: 197 GFLOP/s at h = 16, about
        25 per core; each pass loads A's elements for two vectors only); at
        h = 32 the 16 passes per chunk and 64 vectors' rows cost more. The
        trailing update about 22.5 s for every h (about 30 GFLOP/s per core
        in the BLAS).
      - The chunk rows (`--chunk 160` against the rule's): h = 16 26.9
        against 27.1 s (80), h = 32 32.1 against 31.7 s (40): under 2 %.
        *Decision* (Kon): keep the rule and `--chunk`; the template costs
        nothing at run time and leaves the choice to users who tune for
        their machines.
      - The block size at h = 16 (`--mf`, fastest of 2): 48 54.2 s, 64
        54.1, 96 55.1, 128 55.9, 192 57.6; the trailing update 22.8, 22.0,
        21.9, 22.0, 21.5 s (hardly any gain from the larger rank), the
        panel 3.4, 4.0, 4.9, 5.9, 8.0 s. The default 48 (64 at h = 32)
        stays.
      - For N6c (Kon looks forward to it): a multiply kernel with four
        vectors per pass (half the passes, A's element loaded once for
        four), for h >= 16 if the whole solve chooses such h; the
        trailing update's BLAS rate.
    - **N6b4** *(done)*: h in the solver.
      - Decided (Kon, 2026-12-27): `Options::halfBandwidth`, 0 by default:
        the method's own default (2 for both methods for now; N6c may
        change BI2's without failing the D&C's users); an explicit h must
        suit the method: BI2 2, 3, 4, 6, 8, 12, 16, 24, 32
        (SupportedHalfBandwidths), the D&C 2 only, else `Log::fail` at the
        construction. The reduction block size: any positive value, rounded
        up to a multiple of h (D22 superseded: a fixed "multiple of h"
        would fail the default 48 at h = 32). The back-transformation's
        block stays as it is: its reflectors do not come in tuples, and
        every block size works for every h (the wide reduction tests use
        1, 4, 5, 16, 128 with h = 3 .. 32); the plan's "a multiple of h"
        is dropped.
      - `PentaSolver`: `halfBandwidth()` (the h used), the public
        `kDefaultHalfBandwidth` (2); `solve()` reduces to h, moves the h
        superdiagonals to the front for the methods (part k, T(i, i + k +
        1) at i, zero-padded to n; at h = 2 the reference's arithmetic), BI2
        on the band of h, the back-transformation with h. The memory
        estimate: the band n + 2 h lde doubles, the reduction's, BI2's and
        the back-transformation's workspace for h. The reduction's log line
        has h.
      - `benchmark_solver --half-bandwidth H` (also with `--dryrun`); the
        summary's `h=` after `penta_eigensolver=` (the dry-run CTest's
        pattern accordingly); `red_multiply_gbs` with 4 n^3 / (3 h) bytes.
      - Tests: `test_penta_solver`: BI2 for every supported h > 2, n = 1
        .. 211, two grid orders and block sizes (48/128, 16/64 with an odd
        padding), against the D&C's eigenvalues at h = 2 (128 solves; the
        residual and orthogonality below 1e-12); `Options{}.halfBandwidth`
        0 and `halfBandwidth()` 2; the block size's rounding bit for bit
        (47 / 48 at h = 2 with both methods, 46 / 48 at h = 3, 33 / 48 at
        h = 16). The failure test `penta_solver_odd_block_size` replaced by
        `penta_solver_half_bandwidth_bi2` (h = 5) and `..._dc` (h = 4).
        `test_memory_estimate`: the solver with BI2 for h = 3, 8, 16, 32
        (n = 1000, and 600 with clustered eigenvalues): measured / estimate
        0.32 .. 0.72 (BI2's estimate a bound over all inputs, 0.40 .. 0.41
        at h = 2 on the same grid). The digests at h = 2 as N6b3a's. The
        CTest subset passes (168 tests: all but the BI2 wide and
        adversarial runs and the solvers' runs on 12 to 20 processes).
      - Sandbox, n = 2000 on two processes (A in the cache, so the
        reduction gains nothing; indicative only): the solve 6.3 s at h = 2,
        7.9 at 4, 13.1 at 8, 27.0 at 16, 133 at 32, all of the growth in BI2
        (2.6, 4.3, 9.4, 23.3, 129 s), the residual about 4e-15 for every h.
        Whether the reduction's savings at large n outweigh BI2's growth is
        N6c's question (Varuna, n = 10000 to 20000).
      - *Reviewed (Kon): OK, all tests pass on both platforms. Committed.
        N6b complete.*
      - Varuna (Kon, 2026-12-27; `benchmark_solver --n 20000
        --half-bandwidth h --log-timings`, 4 processes of 2 threads, 2 x 2,
        pinned to physical cores; one solve each, no accuracy check):

        | h  | total  | reduction | BI2: bisection + vectors (exchange) | back-transf. |
        |----|--------|-----------|-------------------------------------|--------------|
        | 2  | 272 s  | 165 s     | 57 s: 34 + 22 (0.8)                 | 51 s         |
        | 4  | 265 s  | 99 s      | 116 s: 75 + 40 (0.8)                | 51 s         |
        | 8  | 395 s  | 66 s      | 277 s: 193 + 81 (2.9)               | 51 s         |
        | 16 | 1204 s | 55 s      | 1099 s: 466 + 601 (32)              | 51 s         |

        At n = 20000 h = 4 is the best, by 2.5 %. BI2's bisection grows 2.2
        to 2.6 times per doubling of h; its vectors 1.8 to 2.0 times up to
        h = 8, but 7.4 times from 8 to 16: 3.7 double-double steps per
        vector at h = 16 against 1.0 below. Scaled to larger n (the
        reduction and the back-transformation as n^3, BI2 as n^2; an
        extrapolation from one size and grid): n = 100000 h = 4 and 8 about
        equal (21500 s against 28300 at h = 2), n = 575000 h = 8 the best
        (3.0e6 s against 5.2e6 at h = 2, 3.4e6 at h = 16). On many nodes
        the reduction's communication grows, BI2's hardly: larger h gains
        more. So the best h depends on n.
    - **N6c**: the choice of h. Plan (Kon, 2026-12-27):
      - **N6c1**: the extra double-double steps of BI2's vectors at wide
        bands (they grow with n and h, and could reach h = 8 at the target
        size): cause and remedy.
      - **N6c2**: the extrapolation checked on Varuna: h = 2, 4, 8 at n =
        30000, one of them with `--check`.
      - **N6c3**: the automatic h (`Options::halfBandwidth` = 0): a cost
        model of n (and the grid), calibrated on those measurements.
      - Later: BI2's count per h (2.2 to 2.6 times per doubling), and the
        multiply kernel with four vectors per pass if h >= 16 pays.
    - **N6c1** *(done)*: the extra double-double steps.
      - Sandbox (n = 3000): 1.0 steps per vector up to h = 16 at n <= 3000,
        2.9 at h = 24; on Varuna 3.7 at h = 16, n = 20000. A trace of every
        vector's residual per step (a scratch build, one process): not the
        eigenvalues (the brackets 4e-16 ||B|| wide, the gaps to the
        neighbours about 1e-4 ||B||), but the stopping rule. The Rayleigh
        quotient iteration stops at ||T z - rho z|| <= 2^-96 ||B|| =
        1.26e-29 ||B|| (S6, set at h = 2, where it reaches about 2^-102).
        After the first solve in double-double the residual is at the
        floor of the solve's backward error, which grows with h (the
        band's elimination with partial pivoting: about 1, 5, 100, 55 eps
        at h = 2, 8, 12, 16, N6a1): at h = 16 its median 1.5e-30, its
        largest 8e-29; at h = 24 its median 1.6e-29, above the target. Then
        the next solves scatter about the floor (1e-30 to 5e-27) until one
        lands below the target, or stop at kMaxRayleighSteps: at h = 16 64
        of 3000 vectors needed more than one solve, 3 all six, 2 ended
        above the target; at h = 24 1704 more than one, 823 all six, 728
        above (counted as unconverged; the log line does not show the
        count). The results are as accurate as at h = 16 (residual 4.9e-15,
        orthogonality 8.6e-17): the extra solves buy nothing.
      - The remedy, tried in the scratch build: a target relative to the
        vector's gap, ||T z - rho z|| <= max(2^-96 ||B||, 2^-60 gap), gap
        the distance of its bracket to the neighbouring brackets in its
        block (an angle error at most residual / gap: below eps / 256, so
        the rounding to double dominates). Test matrix, n = 3000, two
        processes: h = 2 unchanged bit for bit (w and z); h = 16 w the
        same, z differing in the few vectors that stop earlier, the same
        residual and orthogonality; h = 24 2.9 -> 1.0 steps per vector, the
        vectors 133 -> 51 s, w the same, residual 4.92e-15 and
        orthogonality 8.67e-17 as before. Close pairs (pairs 1e-12, n =
        1200): their gaps keep the old target under both rules (1.3, 1.8,
        1.9, 2.5 steps per vector at h = 2, 8, 16, 24 either way), and the
        orthogonality stays 9.5e-17 to 9.6e-17 at every h, the eigenvalue
        error 1 to 1.5 ulps: the vectors that stop above the target are
        still accurate (residual / gap is pessimistic).
      - Implemented (Kon: agreed): `BisectAndInvIter::separatedVector`
        stops at max(kRayleighResidual ||B||, kRayleighAngle min(gap,
        ||B||)), kRayleighAngle = 2^-60, the gap from the neighbouring
        brackets of the block (none at its ends); S6's description and the
        test's accordingly. BI2's log line now shows the separated vectors
        above their target residual and the 212-bit path's unconverged
        vectors (both counted before, but not shown). The digests (n =
        1500 np 1 and 4, 1200 degenerate and cluster_1e-14, 900 double) as
        before: at h = 2 no vector of them stops earlier.
      - *Reviewed (Kon): OK, all tests pass on both platforms. Committed.*
    - **N6c2** *(done)*: the
      extrapolation on Varuna (Kon, 2026-12-27/28; `benchmark_solver
      --log-timings`, 4 processes of 2 threads, 2 x 2, pinned; one solve
      each, with N6c1). 1.0 double-double steps per vector and none above
      the target for every h and n.

        | n     | h  | total   | reduction (multiply, trailing) | BI2: bisection + vectors | back-transf. |
        |-------|----|---------|--------------------------------|--------------------------|--------------|
        | 20000 | 2  | 272.7 s | 165.0 s (136.1, 22.6)          | 57.1 s: 34.3 + 21.6      | 50.6 s       |
        | 20000 | 4  | 265.0 s | 98.5 s (71.6, 22.4)            | 115.7 s: 74.7 + 40.1     | 50.7 s       |
        | 20000 | 8  | 391.3 s | 66.2 s (39.3, 22.6)            | 274.0 s: 191.3 + 81.7    | 51.0 s       |
        | 20000 | 16 | 765.6 s | 54.4 s (26.9, 22.7)            | 660.6 s: 467.5 + 190.2   | 50.6 s       |
        | 30000 | 2  | 920.6 s | 584.2 s (456.6, 111.9)         | 126.3 s: 75.5 + 49.1     | 209.9 s      |
        | 30000 | 4  | 828.9 s | 360.8 s (238.8, 110.5)         | 263.0 s: 169.8 + 91.4    | 205.0 s      |
        | 30000 | 8  | 1065.2 s | 256.7 s (135.8, 110.4)        | 607.1 s: 420.5 + 184.9   | 201.3 s      |
        | 30000 | 16 | 1908.5 s | 234.3 s (111.3, 111.2)        | 1472.9 s: 1039.8 + 431.0 | 201.1 s      |

      - N6c1 at scale: h = 16, n = 20000, the vectors 601 -> 190 s, the
        solve 1204 -> 766 s.
      - The model holds where the choice of h is decided: BI2 grows as
        n^2 (2.21 to 2.27 times from 20000 to 30000, n^2 2.25), the
        multiply as n^3 up to h = 8 (bound by the memory). The differences
        between consecutive h (the multiply and the panel part against
        BI2) at n = 20000, scaled to 30000: h 2 -> 4 saves 222 s
        (measured 222), costs 132 s in BI2 (137); 4 -> 8 saves 111 (104),
        costs 356 (344); 8 -> 16 saves 40 (24: the multiply at h = 16 is
        bound by its arithmetic), costs 870 (866). The break-even sizes:
        h 2 -> 4 at n about 18000, 4 -> 8 about 97000, 8 -> 16 about 650000
        or more. On Varuna (this grid) h = 2 below about 18000, 4 up to
        about 100000, 8 beyond (the target 575000 included); h = 16 pays at
        no size of interest unless the multiply's kernel improves.
      - Independent of h, so not for the choice: from 20000 to 30000 the
        trailing update grew 4.9 times (n^3 3.4; its BLAS rate 235 -> 160
        GFLOP/s), the back-transformation 4.1 times (316 -> 257 GFLOP/s); a
        candidate for later.
      - `--check` at n = 30000 (Kon, 2026-12-29): h = 8 residual 6.529e-15,
        orthogonality 1.082e-17 (the solve 1069.0 s); h = 2 6.519e-15,
        1.083e-17 (922.8 s): h = 8 as accurate as h = 2. The check itself
        took 11541 s, 11 times the solve: a candidate for later, since
        large checked runs cost hours.
      - *Reviewed (Kon): OK.*
    - **N6c3** *(done)*: the automatic h.
      - Decided (Kon, 2026-12-29): `Options::halfBandwidth` = 0 chooses by
        n alone, nothing measured at run time (the same input always gets
        the same h, and the same bits): BI2 h = 2 below n = 20000
        (Varuna's break-even about 18000, under 1 % apart between), 4 below
        100000 (break-even about 97000), 8 from there on; the D&C 2. The
        steps are a table (Kon's review): `PentaSolver::HalfBandwidthRange`
        {n, h}, h from n on, and `PentaSolver::kAutomaticHalfBandwidth`, a
        constexpr std::array of them, {0, 2}, {20000, 4}, {100000, 8}; the
        h of the last step with n at most the size. Changing or adding
        steps changes no other code; static_asserts in PentaSolver.cpp
        check the table (the first step at 0, ascending n, every h one BI2
        supports). The grid does not enter (both sides of the
        trade shrink alike with the processes; no data to calibrate a
        shared node's bandwidth). Calibrated on Varuna, documented as such;
        other machines set h explicitly.
      - `PentaSolver::halfBandwidthFor(options, n)` (public, static) and
        `halfBandwidth(n)` (N6b4's `halfBandwidth()`, unreleased) give the h
        used; the memory estimate, `solve()` and `benchmark_solver`'s
        summary use it, so they agree. The construction checks an explicit
        h only (the automatic one is supported by construction).
      - Behaviour for default users: at n >= 20000 a different T, so the
        results differ in the last bits; equally accurate (N6c2's checks).
        The digests (n <= 1500) as before. The dry-run CTest at n = 575000:
        BI2 h = 8 (its band_mib accordingly), the D&C 2.
      - Tests: `test_penta_solver` checks the automatic h at the
        thresholds (n = 1, 19999, 20000, 99999, 100000, 575000: 2, 2, 4, 4,
        8, 8), the D&C's 2 at 575000, an explicit h kept; README.
      - `memory_estimate`'s CTests: TIMEOUT 300 -> 900 s. Since N6b4 BI2 at
        h = 32 on one process takes most of the test (141 s alone in the
        sandbox), and beside other tests it went over 300 s.
      - The CTests of the solver, the dry runs, the benchmarks and the
        memory estimate pass (34, run together after the timeout's change).
      - *Reviewed (Kon): OK (the table as a constexpr std::array rather
        than a std::vector: its static_asserts), all tests pass. Committed.*
    - Decided (Kon, 2026-12-30), left out for now: the multiply kernel
      with four vectors per pass (h = 16 is not needed at the sizes of
      interest; it may pay for an ultimate n = 1000000), and a faster
      accuracy check (rarely repeated; the sampled check covers the
      routine runs).
    - **N6c4** *(done)*: why the trailing update and the
      back-transformation lose their BLAS rate with n (Kon: the high
      priority; at n = 575000 h = 8 the projection gives them about 58 %
      of the solve, BI2 about 8 %).
      - Not the memory: Varuna has 128 GiB in one NUMA node (the four
        processes peak at 14.8 GB at n = 30000).
      - `benchmark_band_reduction --h 8` (Kon, 2026-12-30): the trailing
        update 22.5, 47.7, 111.3 s at n = 20000, 25000, 30000 ((2/3) n^3 /
        time: 237, 218, 162 GFLOP/s): 2.33 times from 25000 to 30000 where
        n^3 gives 1.73, a cliff; the multiply 33.2 to 33.6 GB/s at all
        three.
      - Both are many small dgemm on tiles of a large matrix: the trailing
        update per panel the local triangle in groups of 32 columns, each
        group's rows in blocks of 96, two dgemm per block with k = 48 (about
        46 million calls of 96 x 32 x 48 per process at n = 30000); the
        back-transformation's update tiles of 128 x 48 of Z, k = its block
        (128). Each tile's columns lie on different 4 KiB pages (stride ld:
        120 KB at n = 30000); the page tables of a 1.8 GB local matrix are
        3.6 MB per process, 14 MB for four, beyond the caches: a candidate
        for a cost that grows with the footprint. The matrices are
        allocated without huge-page advice (std::vector, malloc).
      - The mf sweep at n = 20000 (N6b3c) hardly changed the trailing
        update (22.8 s at 48 to 21.5 at 192), so there it is not bound by
        the matrix's traffic (which falls as 1 / mf).
      - `prototype/bench/trailing_probe.cpp`: the trailing update's calls
        alone on a local triangle of size m (all processes at once), in
        variants: the library's blocks (96 x 32, two dgemm), one dgemm
        with k = 2 width on [u_x v_x] [v_y u_y], tiles of 256 x 64, one
        block per 32-column group; each with 4 KiB pages and with huge
        pages (madvise; the granted huge pages reported). Sizes 10000,
        12500, 15000 (n = 20000, 25000, 30000 on 2 x 2). For Kon's run on
        Varuna with MKL.
      - Varuna (Kon, 2026-12-30; i9-11900K, 8 cores, L2 512 KiB per core,
        L3 16 MiB; transparent huge pages "always"; 4 processes of 2
        threads, GFLOP/s of all processes):

        | m     | 96x32 (lib) | one   | 256x64 | column | huge pages, 96x32 / 256x64 |
        |-------|-------------|-------|--------|--------|----------------------------|
        | 10000 | 218.1       | 229.9 | 270.9  | 178.8  | 219.2 / 272.3              |
        | 12500 | 206.6       | 211.9 | 278.3  | 174.6  | 207.1 / 279.3              |
        | 15000 | 172.6       | 174.6 | 227.4  | 159.0  | 171.1 / 219.2              |

        The probe reproduces the cliff (12500 -> 15000: -16 % with the
        library's blocks). Not the pages: huge pages (granted: 1250 to 2336
        MiB) change nothing. *Decision* (Kon): the library sets no
        requirements on page management. The tiles: 256 x 64 is 24 to 35 %
        faster at every size (the same bits as 96 x 32 with MKL here); one
        dgemm with k = 96 gains 1 to 5 % (and changes the bits); one block
        per 32-column group is slower.
      - The likely cause, from the traffic per element of A per panel: A
        read and written, 16 bytes (the second dgemm finds the block in
        the cache), and the block's rows of u_x and v_x, 2 x 96 x 48 values
        per block of 96 x 32, 3 values = 24 bytes per element: the vectors
        cost more than the matrix, and wider blocks reuse them across more
        columns (256 x 64: 12 bytes; the gain fits roughly). At m = 15000
        the four processes then need about 36 GB/s, Varuna's memory
        bandwidth (the multiply's 33 to 39 GB/s), while at smaller sizes
        part of the vectors comes from the L3: the cliff. The
        back-transformation's tiles (128 x 48, k = 128) have the same
        structure.
      - The probe now sweeps tile shapes (`--variants 96x32,128x64,256x64,
        256x128,256x256,512x128,512x256` by default, also `one`, `column`),
        the speed-up over the first, the blocks per panel; pages `default`
        (no advice, as the solver's arrays), `4k`, `huge`.
      - Tile sweep (Kon, 2026-12-31), GFLOP/s of all processes, speed-up
        over 96 x 32 in brackets; max diff 0 for every shape on both:

        | tile    | Varuna 10000 | 12500        | 15000        | Mac 10000    | 12500        | 15000        |
        |---------|--------------|--------------|--------------|--------------|--------------|--------------|
        | 96x32   | 219.9        | 207.7        | 170.4        | 519.5        | 514.1        | 509.4        |
        | 128x64  | 276.8 (1.26) | 270.7 (1.30) | 228.5 (1.34) | 554.3 (1.07) | 556.3 (1.08) | 550.6 (1.08) |
        | 256x64  | 271.1 (1.23) | 278.8 (1.34) | 218.8 (1.28) | 556.0 (1.07) | 560.8 (1.09) | 547.8 (1.08) |
        | 256x128 | 298.6 (1.36) | 309.9 (1.49) | 230.9 (1.36) | 573.3 (1.10) | 571.1 (1.11) | 551.4 (1.08) |
        | 256x256 | 245.8        | 245.2        | 215.8        | 570.1 (1.10) | 581.3 (1.13) | 571.7 (1.12) |
        | 512x128 | 235.0        | 234.0        | 189.9        | 575.9 (1.11) | 563.8 (1.10) | 553.8 (1.09) |
        | 512x256 | 218.0        | 222.2        | 189.4        | 572.4 (1.10) | 565.9 (1.10) | 559.5 (1.10) |

        Varuna as above (MKL); Mac: Kon's Apple Silicon Mac with OpenBLAS,
        4 processes of 18 threads (no `OMP_NUM_THREADS`), so its rates are
        not comparable with Varuna's. On Varuna the best tile is the largest
        whose A block and vector rows fit the 512 KiB L2 (256 x 128: 256 KiB
        of A, 192 KiB of u_x, v_x rows); 256 x 256 and 512 x 128 (512 KiB of
        A) fall back. The Mac is nearly flat (no cliff with n either), 256 x
        128 within 3 % of its best. The cliff on Varuna remains with every
        tile (256 x 128: 310 -> 231 from 12500 to 15000): then bound by A's
        own traffic, which only a wider panel (mf) reduces.
      - Decided (Kon, 2026-12-31): the trailing update's blocks become 256 x
        128 by default, documented as tuned for a 512 KiB L2 (the rule next
        to the constants); tunable like the multiply's chunk, through the
        constructor of `PentadiagonalReduction` and
        `benchmark_band_reduction --tile`, not a public option.
      - Done:
        - `kTrailingRowBlock` 96 -> 256, `kTrailingColumnBlock` 32 -> 128
          (now public, with the L2 rule and both machines' results);
          the constructor's `trailingRows`, `trailingColumns` (0: those),
          positive else (`Log::fail`); `updateTrailingMatrix` uses them.
        - `benchmark_band_reduction --tile RxC`; the RESULT line gets
          `tile=RxC` (after `chunk=`) and `red_trailing_gflops` ((2/3) n^3
          / red_trailing, after `red_multiply_gbs`); its CTest runs with
          `--tile 7x5` (blocks smaller than the layout's, odd sizes).
        - `test_reduction_invariants --tile RxC`, CTests
          `reduction_invariants.tile.np4` and `.tile.np6.threads2` with 7 x
          5: at the test's sizes (n <= 200) the default 256 x 128 covers a
          column group with one block, so the other CTests no longer reach
          the loop over row blocks (checked: a loop that skipped every
          second row block failed `tile.np4` and passed
          `reduction_invariants.np4.threads1`).
        - Bits: a dgemm's element is its own sum over k in every BLAS
          tried (MKL and OpenBLAS in the probe, the reference BLAS in the
          sandbox), so the blocks change no result: the solver's digests
          (n <= 1500) as before.
        - Sandbox: the digests as before; the CTests of the reduction, the
          solver, BI2 and the benchmarks pass (the full suite ran past the
          sandbox's 30 minutes; `bisect_and_inv_iter.np1`, `.np2` timed out
          at 300 s beside 8 other tests, and passed when run again, 133
          and 77 s).
      - *Reviewed (Kon, 2026-12-31): OK, all tests pass on macOS and
        Varuna. Committed.*
      - The Mac again with 2 threads per process (Kon, 2026-12-31; 4
        processes): 256 x 128 1.18, 1.14, 1.20 times 96 x 32 at m = 10000,
        12500, 15000; the best, 256 x 256 or 512 x 256, 1.18 to 1.23
        (256 x 128 within 6 % of it). The default stays: as the L2 rule
        expects, the Mac's larger caches prefer somewhat larger blocks, and
        the difference there is small.
      - `benchmark_band_reduction --n 30000 --h 8` on Varuna (Kon,
        2026-12-31; 4 processes of 2 threads, pinned), 256 x 128 blocks:

        | mf | time    | multiply | trailing       | panel  | comm  | trailing GFLOP/s |
        |----|---------|----------|----------------|--------|-------|------------------|
        | 48 | 227.9 s | 135.3 s  | 83.3 s         | 7.5 s  | 3.6 s | 216.1            |
        | 96 | 210.7 s | 134.7 s  | 62.7 s         | 11.2 s | 3.4 s | 286.9            |

        With the old 96 x 32 blocks the trailing update took 111.3 s (162
        GFLOP/s): the new blocks 1.34 times, as the probe at m = 15000
        (1.36). mf = 96 another 1.33 times on the trailing update (287
        GFLOP/s, near the probe's 310 at m = 12500, below the cliff): A's
        traffic, halved by the wider panel, was the remaining bound, as
        expected. The panel's work grows with mf (7.5 -> 11.2 s); in all
        -17.2 s (-7.5 %). The multiply (33.3 GB/s, Varuna's bandwidth) is
        now 64 % of the reduction, unchanged by mf.
      - The mf sweep with the new blocks (Kon, 2026-12-31; Varuna as
        above), the reduction's time:

        | mf  | n = 30000, h = 8 | n = 20000, h = 4 | n = 20000, h = 2 | n = 10000, h = 2 |
        |-----|------------------|------------------|------------------|------------------|
        | 48  | 227.9 s          | 94.0 s           | 160.1 s          | 20.58 s          |
        | 64  | 220.0 s          |                  |                  |                  |
        | 96  | 210.7 s          | 92.3 s           | 160.8 s          | 21.32 s          |
        | 128 | 214.2 s          | 93.9 s           |                  |                  |
        | 192 | 220.5 s          |                  |                  |                  |

        The trailing update gains up to mf = 96 and little beyond (n =
        30000: 287 GFLOP/s at 96, 289 at 192); the panel's work grows
        linearly (7.5, 8.7, 11.2, 14.3, 21.1 s at n = 30000). 96 is the
        best for h = 4 and 8 at both local sizes (10000, 15000); at h = 2
        48 is 0.5 % (n = 20000) and 3.6 % (n = 10000) faster, the
        multiply there dominating (83 to 85 %).
      - Decided (Kon, 2026-12-31): the default `reductionBlockSize` becomes
        96, for every h and method (no mf by h: more code for no real
        gain; h = 2 pays only for matrices below EigenExa's range, from
        about 50000 on, where other libraries such as ELPA do better
        anyway). Documented that a small h may prefer a smaller block.
      - Done: `Options::reductionBlockSize` 48 -> 96 (the first default
        apart from the method for T that is not the reference's; its
        comment and the struct's say so); `benchmark_solver --mf`,
        `--mb` and `benchmark_band_reduction --mf` now default to
        `PentaSolver::Options`'s values instead of their own copies;
        README, C++PORT.md (the API sketch, the name table, the
        reduction's description). The tests that pass 48 explicitly (the
        rounding checks, the option tables of `test_penta_solver`) stay;
        `test_memory_estimate`'s reduction-alone case takes the option's
        default instead of its own copy of 48.
        The sandbox's digests change with the benchmark's default: new
        reference digests at mf = 96; at `--mf 48` the old ones.
      - Sandbox: the digests at `--mf 48` as before (n6b3a), at the new
        default new ones; residual and orthogonality at n = 1500 on 4
        processes the same at 48 and 96 (BI2 3.20e-15 / 3.23e-15, 7.5e-17
        both; D&C 4.45e-15 / 4.47e-15, 1.57e-16 / 1.58e-16); the CTests
        pass (125, in two groups).
      - *Reviewed (Kon, 2026-12-31): OK. Committed.*
      - The back-transformation's update next (Kon, 2026-12-31): a probe
        first, `prototype/bench/backtransform_probe.cpp`. Per block of k =
        128 reflectors `applyBlock` passes Z twice: W := V^T Z on tiles of
        64 columns (each tile reads all of V: V's traffic k / 64 = 2 times
        Z's), then Z := Z + V W on 128 x 48 tiles, the row tiles fastest
        (V streamed once per column strip: k / (2 x 48) = 1.33 times Z's
        reading and writing). The probe times both passes on a local Z of
        m x m (as the last blocks, which have all the rows) with other tiles:
        `--w-tiles` (columns per tile, 0 one per thread), `--update-tiles`
        RxC (row tiles fastest) or RxCc (column tiles fastest, W streamed
        once per row strip instead: k / (2 R)). Sandbox: the results equal
        the library's tiles bit for bit with the reference BLAS (rates not
        meaningful there).
      - *Reviewed (Kon, 2026-12-31): OK. Committed.*
      - Probe results (Kon, 2026-12-31; 4 processes of 2 threads; Varuna
        pinned, MKL; the Mac with OpenBLAS), speed-up over the library's
        tiles at m = 10000 / 12500 / 15000, max diff 0 for every tiling on
        both:

        | pass   | tiles   | Varuna             | Mac                |
        |--------|---------|--------------------|--------------------|
        | W      | 64      | 328 / 332 / 326 GF | 588 / 596 / 611 GF |
        | W      | 128     | 1.15 / 1.14 / 1.16 | 1.05 / 1.02 / 1.02 |
        | W      | 256     | 1.24 / 1.21 / 1.22 | 1.10 / 1.05 / 1.07 |
        | W      | 512     | 0.79 / 0.80 / 0.82 | 1.10 / 1.05 / 1.05 |
        | W      | 0       | 0.66 / 0.66 / 0.69 | 1.08 / 1.11 / 1.02 |
        | update | 128x48  | 307 / 318 / 211 GF | 471 / 459 / 458 GF |
        | update | 128x96  | 0.97 / 1.08 / 1.30 | 1.07 / 1.12 / 1.13 |
        | update | 128x192 | 1.30 / 1.33 / 1.57 | 1.15 / 1.18 / 1.22 |
        | update | 128x384 | 1.31 / 1.26 / 1.83 | 1.18 / 1.19 / 1.25 |
        | update | 256x96  | 0.97 / 1.06 / 1.29 | 1.10 / 1.15 / 1.17 |
        | update | 256x192 | 1.14 / 1.09 / 1.44 | 1.16 / 1.24 / 1.22 |
        | update | 128x48c | 1.10 / 1.04 / 1.62 | 1.14 / 1.17 / 1.22 |
        | update | 128x96c | 1.10 / 1.13 / 1.62 | 1.18 / 1.22 / 1.23 |
        | update | 256x48c | 1.30 / 1.28 / 1.75 | 1.22 / 1.24 / 1.31 |

        (GF: GFLOP/s of all processes, the base.) W: on Varuna the
        largest tile whose W part (128 x C) fits the L2 wins, 256 (256
        KiB); 512 (512 KiB) and one tile per thread fall back by a third;
        the Mac is flat. The update: the library's tiles have the cliff of
        the trailing update (318 -> 211 GFLOP/s from 12500 to 15000); wide
        column strips remove it (128x384: 386 at 15000, 1.83 times), as
        expected from V's traffic, k / (2 C) of Z's. 128x384 (the
        library's order) and 256x48c are the best on both machines, within
        a few % of each other.
      - Decided (Kon, 2026-12-31): W's tiles by bytes (256 KiB, so 256
        columns at k = 128, 128 at k = 256, where 256 columns would be the
        512 KiB that fell back), the update's 128 x 384 in the library's
        order; tunable; and options of `benchmark_solver` for later sweeps,
        through public `Options` fields for both the back-transformation
        and the trailing update (0: the library's).
      - Done:
        - `BackTransformation`: `kWTileBytes` (256 KiB) and
          `wTileColumnsFor(blockSize)` (clamped as the block size) replace
          `kWTileColumns` (64); `kUpdateTileColumns` 48 -> 384
          (`kUpdateTileRows` stays 128); public, with the traffic and the
          results; the constructor's `wTileColumns`, `updateTileRows`,
          `updateTileColumns` (0: those; else positive, `Log::fail`). The
          header's "bit for bit equal to the reference" now says why the
          other tiles keep it with the BLAS tried.
        - `PentaSolver::Options`: `reductionUpdateTileRows`,
          `reductionUpdateTileColumns`, `backTransformWTileColumns`,
          `backTransformUpdateTileRows`, `backTransformUpdateTileColumns`
          (at the end of the struct; 0: the library's; negative fails in
          the constructor, CTest `penta_solver_negative_tile`).
        - `benchmark_solver --tile RxC`, `--bt-tiles W,RxC` (W alone keeps
          the update's default); the RESULT line gets `tile=` and
          `bt_tiles=` (impl penta), the tiles used.
        - `test_reduction_invariants --bt-tiles W,RxC`; the CTests
          `reduction_invariants.tile.*` also run the back-transformation in
          tiles of 5 columns and 7 x 3 (at the test's sizes the defaults are
          one tile; checked: a W loop skipping every second tile failed
          `tile.np4` and passed `reduction_invariants.np4.threads1`).
        - README (the options, the benchmark's), C++PORT.md (the API
          sketch).
        - Sandbox: the digests as before (n6c4b), also with tiles of 7 x 5
          and 5, 7 x 3 through `benchmark_solver`; the CTests pass (175, in
          two groups).
      - *Reviewed (Kon, 2027-01-01): OK, all tests pass on both platforms.
        Committed.*
      - The whole solver on Varuna (Kon, 2027-01-01; `benchmark_solver
        --log-timings`, 4 processes of 2 threads, 2 x 2, pinned; BI2, h =
        4, mf = 96; one solve each, the old tiles in the same build with
        `--tile 96x32 --bt-tiles 64,128x48`):

        | n     | tiles | total   | reduction (trailing)         | back-transformation (products, update) | BI2     |
        |-------|-------|---------|------------------------------|----------------------------------------|---------|
        | 20000 | old   | 267.1 s | 100.9 s (21.9 s, 244 GF)     | 50.7 s (25.1, 24.7), 315 GF            | 115.5 s |
        | 20000 | new   | 250.6 s | 92.6 s (13.6 s, 391 GF)      | 42.9 s (21.1, 20.7), 373 GF            | 115.0 s |
        | 30000 | old   | 831.4 s | 366.8 s (110.2 s, 163 GF)    | 205.8 s (85.3, 116.0), 262 GF          | 258.7 s |
        | 30000 | new   | 727.2 s | 320.9 s (64.4 s, 279 GF)     | 146.0 s (70.0, 73.8), 370 GF           | 260.2 s |

        (GF: GFLOP/s.) The solve 6.2 % faster at 20000, 12.5 % at 30000
        (-104 s: trailing -46, products -15, update -42): the gain grows
        with n, as the drops the tiles remove. The back-transformation
        now holds its rate (373 -> 370 GFLOP/s from 20000 to 30000; before
        315 -> 262). Against N6c2 (mf 48, the old tiles) at h = 4: 265.0 ->
        250.6 s and 828.9 -> 727.2 s (-12.3 %). With the old tiles mf = 96
        did not pay (trailing 110.2 against N6c2's 110.5 s at 30000): the
        vectors' traffic bounded the small blocks.
      - The choice of h (N6c3) does not change: it weighs the multiply and
        the panel against BI2, and the tiles change neither; the trailing
        update and the back-transformation cost the same for every h.
      - Where the time goes now (n = 30000, h = 4): the reduction 44 %
        (its multiply 240 s, 33 % of the solve, at 37.5 GB/s, Varuna's
        memory bandwidth), BI2 36 % (bisection 165 s, vectors 93 s), the
        back-transformation 20 %.
    - **N6d**: BI2's bisection (Kon, 2027-01-02: the next step, as it
      applies to every n; at n = 30000, h = 4 the bisection is 23 % of the
      solve, and its cost per doubling of h is what holds h at 8 for the
      target). The analysis (2027-01-01):
      - Bisection time = (counts per eigenvalue) x n eigenvalues x n rows
        per count x (time per row at h) / threads.
      - Counts per eigenvalue: about 53 - log2(n). A simulation of
        `bisectRange`'s tree (its midpoints, final width 2 eps ||B||,
        splits; an exact count on a semicircle spectrum as the test
        matrix's, the Gershgorin interval 1 to 4 times the spectral radius)
        gives 37 to 39 at n = 20000, the 4 processes within 1 %: the first
        log2(n) levels are shared, the rest, about 38, are one bit per
        count.
      - Time per row on Varuna, from N6c2's bisection times (8 threads)
        and those counts: 18, 39, 100, 246 ns at h = 2, 4, 8, 16 (the
        same at n = 20000 and 30000); against the count's 1/2 h^2 to 3
        h^2 flops per row, well below 1 flop per cycle, and growing as
        about h^1.3: each row's fixed work dominates (the pivot test, up
        to h divisions, the window's indexing), scalar and in one chain of
        dependences.
      - `retraction_count --large 20000` on Varuna (Kon, 2027-01-02; icpx
        -O3 -xHost -fp-model=precise -ffp-contract=off, one thread): all
        checks pass; double, normal bands, n = 20000: 13.7, 21.4, 39.8,
        100.3 ns per row at h = 2, 4, 8, 16 (outer bands 1.0 to 1.4 times
        that from h = 4 on), 0.12 to 0.17 2x2 pivots per row, 0.0 to 0.57
        retractions. So the solver's counts take 1.3, 1.8, 2.5, 2.5 times
        the probe's at the same h: something the solver adds (build flags,
        e.g. `EIGENEXA_ARCH`; the reduced band's structure; all threads
        busy; ...).
      - Plan (Kon, 2027-01-02):
        - **N6d1**: measure. Why the solver's count costs 1.3 to 2.5 times
          the probe's: `benchmark_band_reduction --count-shifts S` times
          the library's count (the solver's build) on the reduced band and
          on a random band of the same n and h, one thread alone and all
          threads of all processes at once; `--dump-band` writes the
          reduced band for `retraction_count --band`, which gives its 2x2
          pivots and retractions per row.
        - **N6d2**: a faster count with the same results: interleaved
          counts (one thread advances 2 to 4 independent counts in one
          loop, each at its own row, overlapping their chains of
          dependences; every level of the tree has many open midpoints),
          and the inner loops specialised for the full length h (unrolled).
          Every count does the same operations as now, so the brackets, the
          digests and L5 stay. Prototyped in `retraction_count`, measured
          on Varuna, then ported.
        - **N6d3**: fewer counts (Kon: digests and the grouping's input may
          change): once an interval isolates one eigenvalue, a safeguarded
          secant iteration (Brent-like) on the determinant (the product of
          the count's pivots, a by-product of the count) instead of the
          remaining bisection steps; every evaluation a count, so the
          bracket stays certified; two final counts at the estimate +- eps
          ||B|| for the 2 eps ||B|| bracket the grouping needs; a function
          of T and the position only (L5). Perhaps 38 -> 15 to 20 counts
          per eigenvalue. The design in detail before the code.
      - If N6d2 and N6d3 make the bisection about 4 times cheaper, the
        break-even sizes of N6c3 fall (they scale with BI2's extra cost of
        the larger h, about two thirds of it the bisection): h 4 -> 8 from
        about 97000 to about 45000, 8 -> 16 toward about 500000 (h = 16
        then pays at 575000 only with a faster multiply at h = 16, the
        four-vector kernel).
    - **N6d1** *(done)*: why the solver's count costs 1.3 to 2.5
      times the probe's.
      - `benchmark_band_reduction --count-shifts S`: after the reductions
        of each h (those BI2 supports), the library's count
        (`BandDispatch::count<double>`, the solver's build) on the reduced
        T and on a random band of the same n and h (uniform in [-1, 1)),
        at S shifts at (j + 1/2) / S of the band's spectrum (its ends by
        bisection with the count from Gershgorin's interval), after one
        untimed pass: "alone" (rank 0, one thread, the others waiting) and
        "all" (every thread of every process at once, BI2's load), ns per
        row and count; lines `COUNT ... arch= contract= alone_ns= all_ns=`
        (the build's `EIGENEXA_ARCH` and contraction). Its CTest runs with
        `--count-shifts 4`. `--dump-band PATH`: rank 0 writes T to
        PATH.h<h> ("EXABAND1", n and h as int64, the diagonal, the h
        superdiagonals).
      - `retraction_count --band PATH`: the probe's double count on that
        band at 8 shifts across its spectrum, ns per row, and its 2x2
        pivots, retractions and interchanges per row.
      - Sandbox, n = 2000 on 1 x 2 (GCC, arch none): at h = 8 the reduced
        T costs 1.39 times the random band alone (53.3 against 38.3 ns per
        row), the probe on the dumped T the same (53.6): 0.70 retractions
        and 0.21 interchanges per row, 0.18 2x2 pivots, the profile of
        R2's "outer" bands (0.69 retractions at h = 8) rather than the
        normal ones (0.23). The reduced band's structure is one part of
        the gap; the build and the load are for Varuna to tell.
      - *Reviewed (Kon, 2027-01-02): OK.* Varuna (Kon, 2027-01-02; n =
        20000, 4 processes of 2 threads, pinned; `arch=native`,
        contraction on), ns per row and count:

        | h  | solver (N6c2, estimated) | library, reduced T, all threads (alone) | library, random band | probe, reduced T |
        |----|--------------------------|-----------------------------------------|----------------------|------------------|
        | 2  | 18                       | 15.5 (15.4)                             | 14.9                 | 13.5             |
        | 4  | 39                       | 30.2 (29.8)                             | 24.3                 | 25.3             |
        | 8  | 100                      | 67.9 (67.9)                             | 46.6                 | 55.6             |
        | 16 | 246                      | 171.8 (153.8)                           | 105.2                | 150.3            |

        Not the build (the library 1.02 to 1.22 times the probe, which
        has no contraction) and not the load (all threads at once as one
        alone, 1.12 at h = 16). The reduced T: 1.0 to 1.6 times the random
        band, from its retractions (per row 0.22, 0.70, 1.60 at h = 4, 8,
        16; 2x2 pivots 0.18 at every h). Left: the solver 1.16, 1.27,
        1.47, 1.43 times the library's count on the same T.
      - `retraction_count --band PATH --bisect` (and `--bisect-sample K`
        for large n: K positions spread over each range, each bisected on
        its own): BI2's bisection tree replayed on the band, one thread,
        range by range of 4 contiguous ranges of positions as BI2 on 4
        processes. Sandbox, the dumped T of n = 2000: 42.2 counts per
        eigenvalue (the simulation: 42.4); the deepest levels (shifts
        within a few hundred eps ||B|| of an eigenvalue) cost as the
        others; but the ranges do not: at h = 8 43, 76, 76, 44 ns per row
        and count (the middle of the spectrum needs more 2x2 pivots and
        retractions than its ends), the slowest range 1.28 times the
        mean, and BI2 waits for the slowest process (the allgather); at h
        = 2 1.04. The sampled mode gives the same (44, 75, 75, 45 with 50
        positions per range).
      - So the rest of the gap is probably the load imbalance of BI2's
        bisection over the processes: the positions are split into equal
        contiguous ranges, but a count costs up to 1.8 times as much in
        the middle of the spectrum. To be confirmed on Varuna's T of n =
        20000 with `--bisect-sample`. The remedy keeps the results bit for
        bit (a bracket depends on T and its position only, not on the
        process that bisects it): more, smaller contiguous chunks of
        positions, dealt round-robin to the processes, each process
        bisecting its chunks (the shared top levels repeated per chunk:
        about log2(n) counts per chunk, 0.1 % with 64 chunks at n =
        20000), the brackets gathered and put in order. It belongs to N6d2
        (faster, the same results), as its first and cheapest part.
      - Confirmed on Varuna (Kon, 2027-01-02; `retraction_count --band
        /tmp/band20k.h<h> --bisect-sample 100`, the reduced T of n =
        20000): ns per row and count in the 4 ranges

        | h  | ranges                    | slowest / mean | the bisection's mean |
        |----|---------------------------|----------------|----------------------|
        | 2  | 12.5, 15.5, 15.5, 12.5    | 1.11           | 14.0                 |
        | 4  | 22.3, 34.6, 34.6, 22.5    | 1.21           | 28.5                 |
        | 8  | 42.4, 79.7, 80.4, 42.9    | 1.31           | 61.4                 |
        | 16 | 111.6, 219.9, 220.2, 112.7 | 1.33          | 166.0                |

        The middle of the spectrum costs 1.2 to 2.0 times its ends per
        count; the deepest levels as the others (h = 8: 61.1 against 61.4).
      - The gap explained: the slowest range times the library's count
        against the probe's on the same T (1.15, 1.19, 1.22, 1.14) gives
        17.8, 41.2, 98, 251 ns per row, the solver's 18, 39, 100, 246. So
        the solver's count is the library's count on the reduced T, in
        the slowest process. Three factors: the reduced T's retractions
        (1.0 to 1.6 times a random band), the imbalance of the ranges
        (1.11 to 1.33), and the library's count against the probe's
        (1.14 to 1.22, with contraction against without: for N6d2's
        kernel work).
    - **N6d2a** *(in progress)*: the bisection balanced over the
      processes, the same results. Decided (Kon, 2027-01-02): chunks dealt
      in snake order, 16 per process.
      - `BisectAndInvIter::bisect`: the positions in C =
        `bisectChunkCount(n, p)` = min(n, `kBisectChunksPerProcess` p)
        contiguous chunks (`kBisectChunksPerProcess` = 16; one chunk on one
        process), chunk c holding n c / C .. n (c + 1) / C - 1, dealt by
        `bisectChunkOwner(c, p)`: round r = c / p, process c mod p in even
        rounds, p - 1 - c mod p in odd ones (so that a cost that rises or
        falls within a round cancels over two); each process's chunks
        packed in their order, gathered (allgatherv in rank order) and put
        in the order of the positions.
      - `bisectChunks(chunks, lower, upper)` (was `bisectRange`, which
        remains for one range, the tests' process alone): the roots of all
        chunks and blocks at once, level by level as before, the threads
        over all open midpoints; `Branch::base` places a branch's
        brackets.
      - The brackets as before, bit for bit (a function of T and the
        position): check 6 of `test_bisect_and_inv_iter` (all processes
        against one process alone) and the sandbox's digests.
      - Memory: the gather's buffers (2 n doubles) exist only in
        `bisect`, before BI2's per-thread arrays and the rounds' buffers,
        which are larger; `workspaceBytes` unchanged (its comment says
        so).
      - Sandbox: the digests as before (n6c4b); the CTests pass (170, in
        two groups; `memory_estimate` not run, unchanged).
    - **N6a4**: the payoff curve from N6a1 to N6a3, at S13d's sizes and
      at 50000; Kon decides whether N6b goes ahead and for which h.
    N6b, only if N6a holds, each step with h = 2 bit for bit as before:
    **N6b1** BI2's kernels with a compile-time H and a run-time dispatch
    (h = 2, 4, 6, 8; odd h only if N6a1 gives a reason), tested against
    LAPACK's `dsbev` for h > 2; **N6b2** the BI2 stage on a band of
    half-bandwidth h (splitting, Gershgorin, the accuracy constants, the
    212-bit path, the memory estimate); **N6b3** the reduction for h, in
    parts: the band's output and the vectors' bookkeeping (with
    `VectorRedistribution`), the h-tuple reflectors, the multiply kernel
    of N6a2; **N6b4** the back-transformation's blocks (a multiple of h),
    the option, the memory estimate, the benchmark's
    `--half-bandwidth`; **N6c** measurements on Varuna (n = 10000 to
    20000), then CfCA XD2000 (50000 to 120000), and the default h.
    Decided (Kon): h applies to BI2 only, with the D&C the reduction
    keeps h = 2 (the D&C stays untouched); the reduction block size
    becomes a multiple of h (the default 48 suits h = 2, 3, 4, 6, 8);
    the public names with "penta" (`PentaSolver`, ...) are decided once
    N6 has shown whether h > 2 pays off (renaming is still possible
    before the port goes upstream).
- **N7. Memory through track B.** The D&C needs about 2.3 local blocks
  of workspace besides A and Z (Q2 and U of the merges). A solver for T
  that writes eigenvectors directly needs none of it: about 2 local
  blocks instead of 4.3 per process, i.e. the same n on half the nodes
  or n larger by 1.4 on the same ones. For Kon's target (62 of 64 GiB
  per rank) this may weigh as much as time.

#### 5.2.5 What step A0.2 must measure

So that the hypotheses above stand or fall with the first baseline:

- reduction: v := A u; the trailing update; the panel work
  (reflectors, update vectors, panel update, load and store); the
  communication of all of them together;
- the memory bandwidth of the run's own configuration (a triad over
  large arrays in every process and thread at once, same pinning), to
  compare v := A u with (2/3) n^3 bytes / B;
- D&C: `pdgemm` time and its flops (from the calls' dimensions), so
  the rate; the non-deflated fraction per merge; secular equation,
  deflation, sort, redistribution;
- back-transformation: `dgemm` parts, the block gather, the
  `MPI_Allreduce`;
- per stage the rate in GFLOP/s from the counts of 5.2.1.

All behind the existing `Timings` (rank 0 logs, benchmark summary
line); the timers are a handful of `MPI_Wtime` pairs around calls that
take milliseconds or more, so they do not disturb the solve.

*Revised (Q34, Kon).* The parts are measured only with
`Options::logTimings` (BI2's too, A0.2a), and so are the stage times of
`Timings` (Kon, A0.2a review: the measuring is a service, not part of
the solve, and is kept apart consistently); otherwise all times are 0
and the solve calls no timer. The benchmark prints the stage keys
(`scaling=` .. `backtransform=`) with `--log-timings` only, too. In the
reduction, the parts are measured without their communication: the
compute parts plus `red_comm` give the stage; `red_comm` includes the
waiting for slower processes. In the reduction the timers are finer
than above, about 20 `MPI_Wtime` per pair (some 6 million at n =
575000, at about 20 ns each about 0.1 s), only with `logTimings`. The
bandwidth measurement is in `benchmark_solver` only (`--bandwidth`), not
in the library. The benchmark prints the parts' keys (`red_*`, `bt_*`,
`dc_*`, `bi2_*`) with `--log-timings` only.

*Step A0.2b (for Kon's review).* The reduction's parts,
`PentaSolver::ReductionTimings` in `Timings::reductionParts`: `multiply`
(v := A u, `multiplyMatrix` without its two sums), `trailing`
(`updateTrailingMatrix`), `panel` (the rest: reflectors, update vectors,
panel update, load and store, the set-up of `reduce()` and `finalise()`)
and `communication` (all 12 MPI calls of the reduction and the vectors'
redistribution `rowsToColumns`, whose packing is counted with it). One
`Timer` (A0.2a) per `reduce()`, lapped by a compute part before each MPI
call and by `communication` after it, so that the four add up to
`reduce()` exactly (on rank 0 of a 1 x 2 grid, n = 2000: 0.286 + 0.763 +
0.111 + 0.057 = 1.217 s of the stage's 1.219 s); outside `reduce()` the
timer is disabled, so the parts called alone (the lockstep test) measure
nothing. The INFO line of `logTimings` and the benchmark's per-repeat line
show them; the RESULT line adds `red_multiply= red_trailing= red_panel=
red_comm=` (each the maximum over the processes). The bits are unchanged
(digest of n = 500 on 2 processes with and without `--log-timings`). In
Claude's sandbox (2 cores, Netlib BLAS, one thread per process), n = 2000:
on 1 x 2 the trailing update is 63 % of the reduction and communication
5 %; on 2 x 2 (oversubscribed) communication is 32 %, which is mostly
waiting, and says nothing about the cluster.

*Step A0.2c (for Kon's review).* The back-transformation's parts,
`PentaSolver::BackTransformationTimings` in
`Timings::backTransformationParts` (Kon agreed to the names):
`single` (the normalisation and the reflectors applied one by one, with
their few MPI calls: at most blockSize + 1 reflectors), `gather` (each
block of reflectors into the grid row: pack, `MPI_Allgather`, unpack),
`products` (S := -V^T V and W := V^T Z), `allreduce` (their sums over
the grid column) and `update` (S's diagonal, V := V S^-1, Z := Z + V W).
The same pattern as A0.2b: one `Timer` per `apply()`, consecutive laps
that add up to it (rank 0, 1 x 2, n = 2000: 0.005 + 0.165 + 1.617 +
0.000 + 1.267 = 3.054 s of the stage's 3.054 s; `allreduce` is 0 there,
the grid column has one process), disabled outside `apply()`. In the INFO
line, the benchmark's per-repeat line and the RESULT line (`bt_single=
bt_gather= bt_products= bt_allreduce= bt_update=`); the bits unchanged
(digest as in A0.2b). In the sandbox (Netlib BLAS) `products` is larger
than `update` (1.6 against 1.3 s) at about the same flops (S adds
only a fraction m / (2 local columns)); possibly Netlib's dgemm with the
transposed V; worth a look on Varuna with MKL.

*Step A0.2d (for Kon's review).* The D&C's parts,
`PentaSolver::DivideAndConquerTimings` in `Timings::divideAndConquer`,
consecutive phases each with its own communication (it is interleaved
with the computing there: the rotations' exchanges in the deflation, the
tree sums of the secular equation; `pdgemm` communicates internally):
`leaves` (scaling and tearing of T, the leaves' `dstedc`), `deflation`
(each merge's z, the deflation with its rotations, the grouping of the
columns), `secular` (U := I, roots, Loewner factors, the vectors U),
`pdgemm` (Q := Q2 U, and the deflated columns back), `sort` (ascending
order, unscaling) and `redistribute` (into the caller's layout, the
eigenvalues' broadcast); and `pdgemmFlops`, not a time: 2 m n k of
every `pdgemm` call, from its dimensions (so deflation counts), the same
on every process, also only with `logTimings`. One `Timer` per `solve()`
as in A0.2b and c (rank 0, 1 x 2, n = 2000: 0.041 + 0.155 + 0.301 +
5.332 + 0.019 + 0.014 = 5.862 s of the stage's 5.862 s). Output: the
INFO line, the per-repeat line and the RESULT line (`dc_leaves=
dc_deflation= dc_secular= dc_pdgemm= dc_pdgemm_gflop= dc_sort=
dc_redistribute=`), with the D&C only; all zero with BI2. The test
matrix at n = 2000: 27.0 GFLOP = 3.37 n^3, against 4 n^3 without
deflation (5.2.1); `pdgemm` is 91 % of the stage in the sandbox (Netlib
BLAS, 5 GFLOP/s). The bits unchanged (digest as in A0.2b).

*Step A0.2e (for Kon's review).* In `benchmark_solver` only (Q34):
- `--bandwidth`: a STREAM-like triad a := b + s c over three arrays of
  32 MiB per thread, in every process and thread at once (first touch
  by the threads, the run's own pinning), the fastest of 10 runs
  between barriers, 24 bytes per element; `bandwidth_gbs=`, all
  processes together. It runs *after* the solves and the peak RSS, whose
  `peak_rss_mib` its arrays would otherwise raise (96 MiB per thread).
- With `--log-timings`, the rates from 5.2.1 (all processes together):
  `red_gflops` = (4/3) n^3 / reduction, `red_trailing_gflops` = (2/3)
  n^3 / red_trailing, `red_multiply_gbs` = (2/3) n^3 bytes /
  red_multiply (the bound of 5.2.1, to compare with `bandwidth_gbs`),
  `dc_pdgemm_gflops` = the counted flops / dc_pdgemm (D&C),
  `bt_gflops` = 2 n^3 / backtransform. The times are the maxima over
  the processes, so the rates are those of the slowest.
- A test per method for T (`penta_rates.dc`, `.bi2`, 2 processes,
  n = 200): the summary has the bandwidth, the parts and the rates.

In the sandbox (2 processes x 1 thread, Netlib BLAS, n = 2000): triad
27 GB/s; v := A u 16 GB/s (0.6 of the triad: by 5.2.1 bandwidth-bound,
with some headroom; whether that holds on Varuna is the question of
item 12); trailing update 6.1 GFLOP/s,
`pdgemm` 7.2, back-transformation 5.3 GFLOP/s. A0.2 is complete with
this step; Kon's baseline on Varuna (roadmap item 12) comes with
`--log-timings --bandwidth`.

*Baseline (Kon, Varuna, 2026-12-10).* n = 10000, 4 processes (2 x 2) x
2 threads, ICPX, MKL, ILP64, test matrix; one run each:

| | D&C | BI2 |
|---|---|---|
| total | 42.7 s | 38.2 s |
| reduction | 21.4 s | 21.3 s |
| - v := A u (`red_multiply`) | 17.3 s, 38.6 GB/s | 17.3 s, 38.6 GB/s |
| - trailing update | 2.6 s, 257 GFLOP/s | 2.6 s, 259 GFLOP/s |
| - panel / communication | 1.2 / 0.4 s | 1.2 / 0.4 s |
| eigenproblem of T | 14.8 s (`pdgemm` 13.1 s, 2.94e12 flops, 225 GFLOP/s; secular 1.2 s) | 10.5 s (bisection 4.4 s, vectors 5.9 s) |
| back-transformation | 6.5 s, 308 GFLOP/s (products 3.3, update 2.9 s) | 6.4 s, 312 GFLOP/s |
| triad bandwidth | 31.2 GB/s | 31.3 GB/s |
| peak RSS per process | 915 MiB | 537 MiB |
| residual / orthogonality | 5.6e-15 / 9.6e-17 | 5.0e-15 / 3.7e-17 |

Readings:
- v := A u reads at 38.6 GB/s, more than the triad's 31.2. Caches do not
  explain it (on 2 x 2 only the last few per cent of the pairs fit in
  L3). Either the triad's 24 bytes per element undercount its traffic
  (the write-allocate of a makes 32, i.e. 41.6 GB/s, of which v := A u
  reaches 93 %), or, if ICPX wrote a with streaming stores (its default
  `-qopt-streaming-stores=auto` may), a read-only stream is simply
  faster than a triad on this machine. Either way v := A u runs at the
  machine's read bandwidth: a kernel can gain at most about 10 % (C2 is
  to be judged by staying at the bound), the trailing update (C3) at
  most 12 % of the reduction. Only fewer passes over A per pair would
  gain more (N5, N6; noted, not proposed). A read-only kernel in
  `--bandwidth` would settle which reading is right. *Closed (Kon):* it
  changes nothing we have to do.
- Communication is below 2 % of every stage on one node: nothing to
  learn about it before the cluster (S13, A0.3).
- The back-transformation's `products` (W := V^T Z with S) take 11 %
  longer than its `update` at about the same flops, as in the sandbox.
- Kon will repeat the run when the roadmap's remaining items are in
  (item 12 stays open); other grids or thread counts are not useful on
  Varuna (8 physical cores: 4 x 2 is its configuration).

*After the workstation roadmap (Kon, Varuna, 2026-12-14; item 12).* The
same runs with every item up to C9b in, pinned (N2: `I_MPI_PIN_CELL=core
KMP_AFFINITY=compact,0,1`); and, for comparison, the reference's
`eigen_sx` (`--impl reference`, Kon's LP64 build with the reference),
pinned the same way:

| | D&C | BI2 | reference `eigen_sx` |
|---|---|---|---|
| total | 41.9 s (42.7) | 37.3 s (38.2) | 42.6 s |
| reduction | 20.7 s (21.4) | 20.7 s (21.3) | |
| - v := A u (`red_multiply`) | 17.2 s, 38.7 GB/s (17.3, 38.6) | 17.2 s, 38.7 GB/s | |
| - trailing update | 2.1 s, 312 GFLOP/s (2.6, 257) | 2.1 s, 314 GFLOP/s | |
| - panel / communication | 1.0 / 0.4 s (1.2 / 0.4) | 1.0 / 0.4 s | |
| eigenproblem of T | 14.9 s (`pdgemm` 13.2 s, 223 GFLOP/s; secular 1.2 s) (14.8) | 10.3 s (bisection 4.5 s, vectors 5.7 s) (10.5) | |
| back-transformation | 6.3 s, 316 GFLOP/s (6.5, 308) | 6.3 s, 316 GFLOP/s (6.4, 312) | |
| triad bandwidth | 30.8 GB/s | 30.7 GB/s | 31.3 GB/s |
| peak RSS per process | 915 MiB | 537 MiB | 919 MiB |
| residual / orthogonality | 5.2e-15 / 9.5e-17 | 4.6e-15 / 3.7e-17 | 5.6e-15 / 9.6e-17 |

(In brackets: the baseline above.) Readings:
- Against the reference: BI2 12 % faster with 42 % less memory per
  process; the D&C 1.6 % faster with the same memory. The accuracy is
  the same.
- Against the baseline: 2 % faster. The gain is in the reduction's
  trailing update and panel (2.6 -> 2.1 s, 1.2 -> 1.0 s; already so in
  Kon's runs of 2026-12-11, after C1 and C7, so these runs cannot tie
  it to one step) and the back-transformation (-0.2 s). v := A u is
  where it was, at the read bandwidth (C2 kept it there with one
  kernel), and the D&C too (at n = 10000 its ldq was harmless; C9b
  helps 1 n in 8).
- What is left on one node: the reduction is 49 % of the D&C's solve,
  55 % of BI2's, and 83 % of it is v := A u at the bandwidth bound.
  More would need fewer passes over A (N5, N6: noted, not proposed).
  The rest of the roadmap is about the cluster.

## 6. Track B: analysis (the eigenproblem of T; its answer is route P, BI2)

### 6.1 Literature (step B1)

Sources: the papers listed in 6.1.7, read as abstracts or full texts on
10 November 2026, and the reference's own sources. Statements marked
*(Claude)* are Claude's reasoning, not taken from a paper.

#### 6.1.1 Why MRRR works for tridiagonal matrices

MRRR computes each eigenvector on its own, in O(n) operations, and the
vectors come out orthogonal without ever being orthogonalised against
each other [D1, D2, D3]. Four ingredients make this possible; each is
a theorem about bidiagonal factors:

1. **A relatively robust representation (RRR).** T - sigma I = L D L^T
   with L unit bidiagonal. Small *relative* changes of the 2n - 1
   entries of L and D change the eigenvalues (of a cluster of
   interest) and their invariant subspace only by small relative
   amounts [D4]. The entries of T itself do not have this property.
2. **Eigenvalues to high relative accuracy**, by bisection on Sturm
   counts computed from the factors (differential qd transformations).
3. **The eigenvector of a relatively isolated eigenvalue from a
   twisted factorisation** N_r Delta_r N_r^T, with the twist index r
   chosen where |gamma_r| is smallest: one solve, residual of order
   n eps |lambda|, hence an error angle of order n eps / relgap.
4. **Shifting close to a cluster with mixed relative stability**:
   L_+ D_+ L_+^T = L D L^T - tau I by the differential stationary qd
   transformation, exact for slightly (relatively) perturbed input and
   output. Relative to the new origin the cluster's gaps are large, and
   1. to 3. apply again: the representation tree.

What MRRR buys with this is independence from the *absolute* gaps:
eigenvalues may agree to many digits relative to ||T|| and still get
orthogonal vectors, as long as some shift separates them relatively.
Classical bisection with inverse iteration computes a vector with an
error angle of order eps ||T|| / gap and must orthogonalise explicitly
wherever that is too large (LAPACK's `dstein` does so for gaps below
1e-3 ||T||) *(Claude: the textbook account)*.

Known weaknesses, for the tridiagonal case itself:
- accuracy: MRRR's orthogonality is worse than that of D&C and QR, of
  order n eps against about sqrt(n) eps [D5, P2]; levels of about
  1000 n eps can occur even when all requirements of the algorithm
  are met [P1, after Willems and Lang];
- robustness: a suitable representation is not always found, and then
  nothing is guaranteed [P1]; tight clusters (glued Wilkinson
  matrices) made early versions fail [D6]; a rigorous proof for a
  floating-point implementation on arbitrary tridiagonals is still
  listed as an open problem in 2026 [S1];
- no BLAS 3, and the work per process depends on the clusters;
- a remedy for all three is mixed precision: running the O(n^2)
  tridiagonal stage in a higher precision makes MRRR at least as
  accurate as D&C at little or no cost for the whole dense problem,
  and more robust and scalable [P1, P2].

#### 6.1.2 Beyond tridiagonal: what exists

- **No MRRR for banded or block tridiagonal matrices has been
  published**, as far as this search found. The MRRR literature itself
  says that the theory is known for tridiagonals only [D3], and the
  later papers on bands state that little is known about how the
  ingredients generalise [G1, G2].
- **Block factorisations inside tridiagonal MRRR** [W1]: L D L^T with
  1 x 1 and 2 x 2 blocks in D, with a qd-type shift that keeps mixed
  relative stability. This is the only place where ingredient 4 has
  been extended to blocks; the matrix is still tridiagonal, and the
  analysis fills 38 pages.
- **Twisted factorisations of banded matrices** exist and are unique
  up to the treatment of the twisted block [V1]; the paper points to
  their use for inverse iteration without giving an algorithm, and
  with pivoting the band structure is lost. Twisted *block*
  factorisations with pivoting inside the blocks keep it [G1].
- **The BTF method** [G2, G3]: eigenvalues from elsewhere (they
  tridiagonalise for the eigenvalues only), each eigenvector from a
  twisted block factorisation and about one or two steps of inverse
  iteration; O(n^2 b^2) for all vectors. Reported: fastest of all
  methods compared for well-separated eigenvalues and narrow bands,
  residuals as the standard methods, but **orthogonality lost for
  clustered eigenvalues, up to errors of order 1** (b = 16,
  n = 3072; none of the vectors within n eps for two of seven matrix
  types). No remedy published; the authors call this unsurprising.
  This is ingredient 3 without ingredients 1, 2 and 4.
- **Bisection for bands** needs no tridiagonalisation: the inertia of
  T - x I from a banded elimination with pivoting (Martin and
  Wilkinson's band routines, Gupta, Murata) [I1]. Used in parallel for
  subsets of eigenpairs, with *block inverse iteration and
  reorthogonalisation* for the vectors [I1].
  **EigenExa has this already**: `src/bisect2.F`, `eigen_bisect2`,
  computes all eigenvalues of the pentadiagonal T by bisection on an
  LDL^T count with pivoting between neighbouring diagonal elements
  (`sturm2_LDLT`), distributed over the processes by eigenvalue index.
  `eigen_sx` calls it in mode 'X' to refine the D&C's eigenvalues and
  in mode 'N' for eigenvalues only (the port has mode 'A' only, D1 of
  PORT, so this code was not ported).
- **D&C for bands** is what EigenExa does; the alternatives in the
  literature (block D&C with low-rank coupling [G3], structured or
  spectral D&C [K1]) are O(n^3)-type methods with their own
  workspaces, and gain where eigenvalues cluster or accuracy is
  relaxed. They do not address our cost (no deflation) or memory.
- **Iterative refinement of a whole eigendecomposition**
  (Ogita and Aishima), which the EigenExa group combines with EigenExa
  in mixed precision [U1, O1]: a few matrix products turn approximate
  eigenvectors into accurate, orthogonal ones, with a special
  treatment of clusters [O1]. O(n^3) per step *(Claude)*, so not a
  replacement for an O(n^2) method, but a tool for repairing small
  groups of vectors.
- A survey statement on the whole idea: reducing only to a band and
  solving the band directly is, when eigenvectors are wanted,
  "currently inferior to methods based on a reduction to tridiagonal
  form" [P1, 2013]. EigenExa's `eigen_sx` is the counterexample for
  bandwidth 2 with D&C [F1].

#### 6.1.3 The four ingredients for a pentadiagonal T

*(Claude's assessment, to be worked out in B2.)*

| ingredient | tridiagonal | pentadiagonal |
|------------|-------------|---------------|
| 2'. eigenvalues to *absolute* accuracy eps ‖T‖ | Sturm count | exists: banded inertia with pivoting (`bisect2.F`); O(n) per count, perfectly parallel |
| 3'. one eigenvector from a twisted factorisation, one or two solves | `dlar1v` | exists: banded twisted factorisations [V1, G1, G2]; O(n) per vector |
| 1. representation that defines eigenvalues to *relative* accuracy | L D L^T, theory | nothing known; with 2 x 2 blocks even the tridiagonal case is hard [W1] |
| 2. eigenvalues to relative accuracy | dqds counts | follows from 1., so nothing |
| 4. shift with mixed relative stability | dstqds | a non-commutative qd for 2 x 2 blocks; nothing known |
| multiplicity | simple if unreduced | **up to 2 if unreduced**: no shift can separate a true double eigenvalue, the tree cannot end in singletons |

So the "relative" half of MRRR, the part that makes it more than
inverse iteration, has no counterpart for the band, and building one
would be research in numerical analysis with an open end, not an
adaptation. What is available is the "absolute" half: bisection plus
twisted-factorisation inverse iteration, i.e. the BTF method, with its
known defect in clusters.

How bad is that defect at our sizes? *(Claude.)* With eigenvalues
accurate to eps ‖T‖, two vectors computed independently are
orthogonal to about eps ‖T‖ / gap. The *average* gap of a spectrum of
n eigenvalues is of order ‖T‖ / n, so at n = 575000 even perfectly
"well separated" neighbours come out orthogonal only to about
n eps = 1e-10, and every pair closer than average is worse in
proportion. The D&C delivers 1e-16 (PORT, section 6). At this n the
whole spectrum is one cluster by `dstein`'s criterion. So in double
precision the absolute half alone cannot match the present accuracy
for any matrix, not only for special ones.

#### 6.1.4 Ideas that transfer

1. **Precision instead of relative robustness** *(Claude, following
   the mixed-precision argument of [P1, P2] and [U1])*. The stage for
   T costs O(n^2) while everything around it costs O(n^3); it can
   therefore afford arithmetic that is 10 to 100 times slower. In
   double-double arithmetic (eps about 1e-32) the bound
   eps ‖T‖ / gap gives orthogonality at the level of double precision
   for all gaps down to about 1e-16 ‖T‖, i.e. for all eigenvalues
   that are distinct in double precision at all. Eigenvalues closer
   than that are numerically multiple; for them any orthonormal basis
   of the invariant subspace is a correct answer, obtained by
   orthogonalising within the group. For an unreduced pentadiagonal T
   exact multiplicity is at most 2; larger groups of numerically equal
   eigenvalues do exist (glued matrices) and decide the worst case.
   This replaces ingredients 1, 2 and 4 by brute force and keeps 2'
   and 3'. It needs no theory that does not exist, and it does not
   depend on the bandwidth (5.2.4, N6).
2. **The representation tree as a work plan**: groups of close
   eigenvalues are tasks, singletons are independent; `pmrrr`'s task
   queue and its distribution of eigenvalue indices over processes
   [P3] are a model for the parallel structure whatever the kernel.
3. **The twist index** (where two factorisations meet) as the place
   that makes one solve enough: [G2] evaluate several strategies for
   blocks.
4. **Tridiagonal after all.** `pmrrr` is a complete, distributed,
   int64-capable MRRR for h = 1 (and Elemental's dense eigensolver is
   built on it and reported faster and more scalable than ScaLAPACK's
   [P1]). With a tridiagonal reduction in place of the pentadiagonal
   one, the theory applies as it stands. The price is the traffic of
   v := A u, which doubles (5.2.1); the gain is the D&C and its
   workspace.

#### 6.1.5 What follows for B2

The question "can MRRR be adapted to the pentadiagonal form" has, on
the evidence above, the answer: **not as MRRR**. Its theory does not
exist for bands, and the one published attempt at its eigenvector part
loses orthogonality exactly where MRRR's theory would be needed. But
the goal behind the question, an O(n^2) eigensolver for T that needs
no workspace of the size of Z, can be reached in two other ways, and
with the memory finding of section 2 it has become the most valuable
item of the whole plan. B2 therefore compares, with cost and memory
models at n = 10000 (workstation) and n = 575000 (1920 cores):

- **T: tridiagonal reduction + `pmrrr`** (theory exists, code exists;
  costs traffic in the reduction). After Kon's answers a fallback
  only: he needs an orthogonality of 1e-14 or better (Q12), which
  MRRR in double precision does not give at this n (about n eps =
  1e-10), so `pmrrr` would have to be carried to a higher precision
  as well; and the tridiagonal pipeline of EigenExa is known to him
  as the slower one, as the traffic model of 5.2.1 says it must be.
  B2 keeps it as a cost line for comparison, not as a candidate;
- **P: pentadiagonal + bisection + twisted inverse iteration in
  extended precision + orthogonalisation of numerically multiple
  groups** (no published precedent as a whole, each part has one;
  keeps EigenExa's reduction; the open point is the worst case of
  large groups);
- **D: the present D&C with less workspace**, as the baseline both
  must beat, and as the fallback for inputs where P or T fail.

and names the experiments for B3 that would decide between them (first
of all: the orthogonality that P reaches in double and in
double-double precision on the T's of step A0.1e, serially, in
Python).

#### 6.1.6 Numerically equal eigenvalues in route P (Kon's question)

Kon: if the algorithm finds several eigenvalues equal that in fact
differ slightly, treating them as equal should do no harm. Correct, as
far as the *result* goes: for eigenvalues that agree to working
precision every orthonormal basis of their common invariant subspace
has a residual at rounding level, so it is a correct answer, and it is
what the D&C returns too. The risk is elsewhere:

1. **Work and memory.** A group of c such eigenvalues cannot be done
   vector by vector: its c vectors must be made independent
   (inverse iteration with one shift returns the same vector c times
   unless the starting vectors and an orthogonalisation in every step
   prevent it) and orthogonal, which costs O(n c^2) and needs the c
   vectors in one place. For c of 2 or 20 this is nothing. For c of
   order n it is O(n^3) and a workspace of the size of the group,
   which is what the route is meant to avoid. The D&C handles exactly
   these inputs best (deflation).
2. **How large can c be?** An unreduced pentadiagonal T has
   eigenvalues of multiplicity at most 2 (T - lambda I has rank at
   least n - 2). Higher multiplicities of A, as in the families
   "degenerate" and "low rank" of 5.1, therefore make T *split*: some
   couplings vanish, T falls into blocks, the equal eigenvalues live
   in different blocks, and their vectors are orthogonal because they
   do not overlap. No orthogonalisation is needed, only the detection
   of the split, as in every tridiagonal solver. What remains are
   matrices like the glued Wilkinson ones [D6]: many eigenvalues equal
   to working precision *without* any negligible coupling. They are
   the test for this route (and they are constructed, not generic).
3. **The threshold.** Which eigenvalues count as equal must be decided
   by a number, and the groups must not chain together. In
   double-double the threshold can sit near eps ‖T‖ of double
   precision (1e-16 ‖T‖), ten orders below the average gap at
   n = 575000, so chaining is not expected; in double precision the
   threshold would have to be near the average gap, and everything
   chains (6.1.3).

So the open point of P is not correctness but whether inputs with
large groups in an unsplit T occur in practice, and what the fallback
is when they do (the D&C on that part of the spectrum, or on the
whole T). B3's experiments on the families of 5.1 answer the first.

#### 6.1.7 References

MRRR, tridiagonal:
- [D1] I. S. Dhillon, *A New O(n^2) Algorithm for the Symmetric
  Tridiagonal Eigenvalue/Eigenvector Problem*, PhD thesis, Berkeley,
  1997.
- [D2] I. S. Dhillon, B. N. Parlett, *Multiple representations to
  compute orthogonal eigenvectors of symmetric tridiagonal matrices*,
  Linear Algebra Appl. 387 (2004); *Orthogonal eigenvectors and
  relative gaps*, SIAM J. Matrix Anal. Appl. 25 (2004).
- [D3] I. S. Dhillon, B. N. Parlett, C. Vömel, *The design and
  implementation of the MRRR algorithm*, ACM TOMS 32 (2006); LAWN 162.
  https://www.netlib.org/lapack/lawnspdf/lawn162.pdf
- [D4] B. N. Parlett, I. S. Dhillon, *Relatively robust
  representations of symmetric tridiagonals*, Linear Algebra Appl. 309
  (2000).
- [D5] J. W. Demmel, O. A. Marques, B. N. Parlett, C. Vömel,
  *Performance and accuracy of LAPACK's symmetric tridiagonal
  eigensolvers*, SIAM J. Sci. Comput. 30 (2008).
  https://www.osti.gov/servlets/purl/928868
- [D6] B. N. Parlett, C. Vömel, *How the MRRR algorithm can fail on
  tight eigenvalue clusters*, LAWN 163.
  https://www.netlib.org/lapack/lawnspdf/lawn163.pdf
- [W1] P. R. Willems, B. Lang, *Block factorizations and qd-type
  transformations for the MR3 algorithm*, ETNA 38 (2011), 363-400.
  https://etna.math.kent.edu/vol.38.2011/pp363-400.dir/pp363-400.pdf
  (and P. Willems' thesis, Wuppertal 2010; *Twisted factorizations and
  qd-type transformations for the MR3 algorithm*, SIAM J. Matrix Anal.
  Appl. 33 (2012).)
- [P1] M. Petschow, *MRRR-based Eigensolvers for Multi-core Processors
  and Supercomputers*, PhD thesis, RWTH Aachen, 2013.
  https://arxiv.org/abs/1401.4950
- [P2] M. Petschow, E. S. Quintana-Ortí, P. Bientinesi, *Improved
  accuracy and parallelism for MRRR-based eigensolvers: a mixed
  precision approach*, SIAM J. Sci. Comput. 36 (2014).
  https://arxiv.org/abs/1304.1864
- [P3] M. Petschow, E. Peise, P. Bientinesi, *High-performance solvers
  for dense Hermitian eigenproblems*, SIAM J. Sci. Comput. 35 (2013)
  (PMRRR, the code in `../pmrrr`). https://arxiv.org/abs/1205.2107
- [S1] *Linear Systems and Eigenvalue Problems: Open Questions from a
  Simons Workshop*, 2026. https://arxiv.org/abs/2602.05394

Bands and blocks:
- [V1] C. Vömel, J. Slemons, *Twisted factorization of a banded
  matrix*, BIT 49 (2009), 433-447.
- [G1] W. N. Gansterer, G. König, *On twisted factorizations of block
  tridiagonal matrices*, Procedia Computer Science 1 (2010), 279-287.
- [G2] G. König, M. Moldaschl, W. N. Gansterer, *Computing
  eigenvectors of block tridiagonal matrices based on twisted block
  factorizations*, J. Comput. Appl. Math. 236 (2012), 3696-3703.
  https://pmc.ncbi.nlm.nih.gov/articles/PMC3587346
- [G3] M. Moldaschl, W. N. Gansterer, *Comparison of eigensolvers for
  symmetric band matrices*, Sci. Comput. Program. 90 (2014), 55-66.
  https://pmc.ncbi.nlm.nih.gov/articles/PMC4617464
- [I1] H. Ishigami, H. Hasegawa, K. Kimura, Y. Nakamura, *A parallel
  bisection and inverse iteration solver for a subset of eigenpairs of
  symmetric band matrices*, in Eigenvalue Problems: Algorithms,
  Software and Applications in Petascale Computing, Springer 2017,
  31-50 (full text read, Kon's copy). A shared-memory solver for a few
  hundred eigenpairs of bands with w = 64 and 256. Eigenvalues:
  Murata's bisection, i.e. counts from an LU factorisation without
  pivoting while far from an eigenvalue (three times fewer flops) and
  from Martin and Wilkinson's elimination with pivoting when close.
  Eigenvectors: inverse iteration on a pivoted band LU (`dgbtrf`),
  three iterations in all their runs, with clusters by Peters and
  Wilkinson's criterion (gaps below 1e-3 max |lambda|) orthogonalised
  blockwise (block Gram-Schmidt twice, BLAS 3). Cost O(l w^2 n) for
  the solves plus O(c^2 n) for a cluster of c eigenvalues. It is the
  classical method made parallel: nothing in it avoids
  orthogonalising, and for all eigenpairs of a large matrix its
  cluster criterion makes the whole spectrum one cluster.
- [K1] A. Šušnjara, D. Kressner, *A fast spectral divide-and-conquer
  method for banded matrices*, Numer. Linear Algebra Appl. (seen as a
  citation only).

EigenExa and refinement:
- [F1] T. Fukaya, T. Imamura, *Performance evaluation of the EigenExa
  eigensolver on Oakleaf-FX: tridiagonalization versus
  pentadiagonalization*, IPDPS Workshops 2015 (abstract only).
- [U1] Y. Uchino, T. Imamura, *High-performance eigensolver combining
  EigenExa and iterative refinement*, SC24 Workshops, 2024 (abstract
  only).
- [O1] T. Ogita, K. Aishima, *Iterative refinement for symmetric
  eigenvalue decomposition* I and II (clustered eigenvalues), Japan J.
  Indust. Appl. Math. 35 (2018), 36 (2019).

Not found, though looked for: any paper that carries relative
robustness, qd-type shifts or a representation tree over to matrices
of bandwidth above 1.

### 6.2 Feasibility of an O(n^2) eigensolver for T (step B2). **Proposed**

Claude's design sketch and models; nothing here has been run. The
constants are estimates with a stated range, and 6.2.6 lists the
experiments that replace them by measurements.

#### 6.2.1 Requirements

From Kon's answers (Q8, Q9, Q11, Q12):

- R1 memory: A and Z plus workspace far below one local block, so that
  n = 575000 fits into 7.5 TiB (2 blocks are 4.8 TiB);
- R2 accuracy: orthogonality 1e-14 or better for every pair, residual
  at the present level, for arbitrary spectra;
- R3 time: not slower than the D&C at production sizes; faster is
  welcome but second to R1;
- R4 no dependence on special structure of the input; inputs that are
  hard for the method must still be solved, more slowly at worst;
- R5 (Kon's rule 2 of `task.md`) code that Kon can read, test in
  pieces and maintain.

#### 6.2.2 Route P: bisection and inverse iteration in extended precision

Input d, e, f (diagonal and two subdiagonals of T): 3n numbers, known
to every process. Output w and Z_T, element-cyclic, in the memory of
Z. Four parts:

**P1. Splitting.** Where all three entries that couple rows <= i with
rows > i (T(i-1, i+1), T(i, i+1), T(i, i+2)) are below c eps ‖T‖, T is
cut into independent blocks (the perturbation is of the size of the
rounding errors of the reduction). Each block is solved for itself;
vectors of different blocks are orthogonal exactly.

**P2. Eigenvalues, in double precision.** Bisection with the count
#{eigenvalues < x} = number of negative pivots of an L D L^T
factorisation of T - x I with pivoting, O(n) per count, as
`bisect2.F`. The first levels of the bisection are shared by many
eigenvalues, so about log2(1/eps) - log2(n) + a few = 35 to 40 counts
per eigenvalue at n = 575000. Result: for each index i a bracket of
width a few eps ‖T‖ that is *certified* by its counts to contain
eigenvalue i. Every process takes a contiguous share of the indices;
no communication.

**P3. Eigenvectors, in extended precision.** For eigenvalue i, with
the working type Real = double-double (about 32 digits):
1. two steps of inverse iteration in double precision (pivoted band
   LU of T - mu I, O(n)) give a starting vector;
2. Rayleigh quotient iteration in Real: mu := z^T T z, solve
   (T - mu I) x = z with a pivoted band LU in Real, z := x / ‖x‖;
   two or three steps (cubic convergence), ended when
   ‖T z - mu z‖ <= c eps_Real ‖T‖;
3. safeguard: mu must stay inside the certified bracket of P2
   (refined in Real by a few counts if needed); otherwise the step is
   replaced by bisection. So no eigenvector is computed twice and none
   is skipped;
4. z is rounded to double and scattered to the processes of its grid
   column, in batches of a few dozen vectors.

Why this is accurate (R2): the computed z_i has a residual of order
eps_Real ‖T‖, so its angle to the true eigenvector is at most about
eps_Real ‖T‖ / gap_i, and two computed vectors are orthogonal to the
sum of their angles. With eps_Real = 1e-32, all gaps above
tau := 100 eps ‖T‖ = 1e-14 ‖T‖ give 1e-16 or better before rounding;
rounding z to double adds about eps per pair. This is the classical
analysis of inverse iteration, with no assumption beyond a backward
stable band solve.

**P4. Groups.** Consecutive eigenvalues with gaps below tau form a
group of c >= 2 (a true double eigenvalue is the case c = 2). For a
group:
1. c vectors from P3 with *one* shift for the group and c random
   starting vectors, two steps: they span the invariant subspace of
   the group to eps_Real ‖T‖ / (gap to the rest of the spectrum);
2. orthonormalise the c vectors (in double precision, twice);
3. Rayleigh-Ritz inside the group: H = V^T (T - mu I) V, c x c, formed
   in Real; its eigenvectors (LAPACK, double) rotate V. This brings
   the residuals back to eps ‖T‖ whatever the width of the group.
Small groups are done by the process that owns them, as part of P3.
A group too large for one process is orthonormalised in place in Z,
distributed, with BLAS 3 (O(n c^2) flops, c x c workspace), after P3
has written its vectors there: the worst case, c of order n, costs
O(n^3) like the D&C but still needs no block of workspace (c = n/3:
c^2 is a ninth of a block).

Properties:

| | route P |
|---|---|
| flops | about 3000 to 4000 n^2 for h = 2, proportional to h^2; groups add O(n c^2) each |
| memory (R1) | O(n) per thread, plus the batch buffers of P3.4: megabytes to a few GiB per process |
| parallelism | every eigenvalue independent: processes by index share, threads by `omp for`; no communication except the scatter of finished vectors |
| data dependence | time independent of the spectrum, except groups |
| bandwidth | any h (5.2.4, N6) |
| code (R5) | one algorithm written once over a type Real (template): double for tests of the logic, double-double for production, `__float128` as a check; the parts are testable alone: count against LAPACK's eigenvalues, band LU against `dgbtrf`, the double-double type against `__float128` |

What is new and what is not: P1, P2 and P4.2-3 are textbook; P3 is
inverse iteration, with the precision argument of [P1, P2] in place of
MRRR's representations. The combination has no published precedent
that this search found, so its behaviour on hard inputs is to be
established by experiment (6.2.6) before any library code.

#### 6.2.3 Route D: the present D&C in less memory

The workspace is w (n numbers), Q2 and U, one local block each
(`DivideAndConquer.cpp`: `q2 = w + n`, `u = q2 + ldq2 * nq`), because a
merge computes Q := Q2 U out of place. It can be computed in strips
instead: for a strip I of rows, copy Q(I, :) (permuted as the
deflation prescribes) into a buffer, and overwrite Q(I, J) :=
buffer U(:, J) for strips J of columns, where U(:, J) is *generated*
when needed from the secular equation's roots and z (each column of U
is a closed formula in O(k) data). Workspace: two strips instead of
two blocks; flops: unchanged, plus the regeneration of U once per row
strip (a fraction 1 / (strip rows) of the product's flops).

| | route D in strips |
|---|---|
| flops | 4 n^3 without deflation, as now |
| memory (R1) | A, Z and two strips: 2.1 to 2.3 blocks |
| numerics | exactly the present ones; no new risk |
| code | a rewrite of the merge (deflation's column grouping, the secular equation's distribution, the product) around strips; the most intricate part of the port |

#### 6.2.4 Route T as a cost line

Tridiagonal reduction and `pmrrr`: 2 blocks, O(n^2) for the
eigenproblem, but v := A u moves twice the bytes (5.2.1), and `pmrrr`
in double precision gives about n eps orthogonality, short of R2. Not
a candidate (Q12, 6.1.5); listed for the comparison only.

#### 6.2.5 Comparison

Time of the stage for T only. Estimates; the range in brackets is the
uncertainty of the constant.

| | workstation, n = 10000, 8 cores | cluster, n = 575000, 1920 cores | memory beyond A and Z | R2 | risk |
|---|---|---|---|---|---|
| D&C now | 14.6 s (measured) | does not fit | 2.3 blocks | yes | - |
| D in strips | about 15 s | 3 to 6 hours, if `pdgemm` scales | 0.1 to 0.3 blocks | yes | engineering only |
| P | about 7 s (2.5 to 20 s) | about 2 minutes (1 to 6 minutes) | about 0 | expected yes; to be shown | numerics of groups; effort for double-double |
| T (`pmrrr`, double) | about 1 s, plus about 13 s in the reduction | minutes, plus hours in the reduction | about 0 | no (1e-10) | - |

How the numbers come about:
- P: per eigenvector and row about 35 counts in double precision at
  about 20 cycles (a recurrence with a division) and about 8 solves or
  counts in double-double at about 150 cycles: about 2000 cycles per
  (row x vector), within a factor of 3 either way. Times n^2, divided
  by the cores: 0.57 us x 1e8 / 8 at 3.5 GHz, and 0.74 us x 3.3e11 /
  1920 at 2.7 GHz. The recurrences do not vectorise along the rows,
  but they do across eigenvalues (8 shifts per AVX-512 register); not
  assumed here.
- D&C at n = 575000: 4 n^3 = 7.6e17 flops at 20 to 40 GFLOP/s per
  core (the workstation's `pdgemm` reaches 38).
- T: `pmrrr`'s own time is not modelled; the reduction's surplus is
  the bound of 5.2.1 once more.

Reading of the table:
1. **R1 is met by D in strips and by P.** D in strips is the safe way:
   nothing new numerically. P is the way that also removes more than
   half of the flops of the whole solve, at production size a few
   hours per run.
2. At the workstation's size P and the D&C are about equal; P's
   advantage grows as n.
3. P is the only route that does not get dearer with a wider band, so
   it is also the precondition for N6 (less traffic in v := A u, the
   other bound on the time).
4. P's risk is concentrated in two questions that a serial prototype
   can answer in days, before any library code: does it reach R2 on
   all families of 5.1, and how large do groups get for inputs that
   are not constructed for it.

**Recommendation:** B3 for route P now; D in strips is kept as the
fallback and is taken up if B3 fails its criteria. Both give R1, so
the production problem becomes solvable either way.

#### 6.2.6 Step B3: the experiments

A serial prototype outside the library, in Python with NumPy:
double-double built from error-free transformations on arrays, every
recurrence running over all eigenvalues at once (one array element per
shift), so that n of a few thousand takes seconds. T comes from a
plain Householder reduction of A to bandwidth 2 inside the prototype
(the same class of T as the library's); later also from the library's
own T, exported by the test of step A0.1e.

- E1 *accuracy.* Worst-pair orthogonality and worst-vector residual
  (5.1, P1) of route P with Real = double and Real = double-double,
  against LAPACK's D&C on the same T. Matrices: the random test matrix
  (n = 500 to 4000), all spectra of 5.1 (P2), pentadiagonal matrices
  generated directly (random, glued Wilkinson-type, the D&C test's
  kinds).
  Expected: double about eps ‖T‖ / gap (1e-12 and worse); 
  double-double at 1e-16 outside groups.
- E2 *the T of degenerate inputs.* For "degenerate", "low rank",
  "identity", "cluster": the size of the coupling entries along T, the
  blocks that P1 finds as a function of its threshold c, and the group
  sizes that remain.
- E3 *groups.* P4 on the groups of E1 and E2: accuracy after
  orthonormalisation and Rayleigh-Ritz; iteration counts and how often
  the safeguard of P3.3 acts.
- E4 *the constant.* A C++ micro-benchmark of the three kernels
  (count in double; band LU and solve in double-double and in
  `__float128`), run by Kon on the workstation: cycles per row, to
  replace the 2000 above.

Criteria for going on to a design in the library (step B4, with Kon):
- worst-pair orthogonality <= 1e-14 (R2; aim 1e-15) and worst residual
  within 10 times the D&C's, on every matrix of E1;
- on the families that are not constructed to defeat the method, no
  group larger than a few dozen after splitting, or else P4's
  large-group path shown to work on them;
- E4 gives a stage time at n = 10000 not above the D&C's.

### 6.3 The prototype of route P (step B3)

Code: `prototype/` (Python 3 with NumPy only). Every step is a small
delivery with its own test; results are recorded here.

#### B3.1 Count and bisection in double precision *(done; Kon to run)*

`prototype/penta.py`:
- `reduce_to_penta(a)`: a plain Householder reduction of a dense
  symmetric matrix to (d, e, f), so that the prototype has T's of the
  kind the library produces;
- `count(d, e, f, x, pivmin)`: the number of eigenvalues below each
  shift of the array x. Sturm's theorem on the leading principal minors
  of T - x I, from Gaussian elimination with row interchanges in Martin
  and Wilkinson's arrangement: row r is eliminated against the pivotal
  rows r-2 and r-1 and swapped with them where its entry is larger, so
  that all multipliers are at most 1 and only rows up to r are involved
  in det_r. This is the pivoted count that [I1] uses close to an
  eigenvalue (not the L D L^T of `bisect2.F`, whose pivoting between
  neighbouring diagonal elements has no error analysis that Claude
  knows of; to be compared in E4 for speed). State per shift: two rows
  of five numbers;
- `bisect_all(d, e, f)`: all eigenvalues, with a bracket per index
  certified by two counts.
All shifts are advanced together (arrays with one element per shift),
which is also the shape of a SIMD kernel.

`prototype/test_b31.py [n]` compares with `numpy.linalg.eigvalsh` on
eight kinds of T (reduced: random, uniform spectrum, a cluster of n/4
eigenvalues within 1e-10, three eigenvalues of multiplicity n/3;
direct: random pentadiagonal, tridiagonal, identity, zero diagonal).
Claude's runs (the VM on Kon's computer), n = 7, 200, 1000: no wrong
count at any shift between two eigenvalues; all brackets narrower than
eps |T|; the midpoints differ from NumPy's eigenvalues by at most
19 eps |T| at n = 200 and 83 eps |T| at n = 1000 (|T|: the Gershgorin
bound), i.e. at the level at which two correct solvers differ (D8 of
PORT: n eps). About 9 s per matrix at n = 1000.

To run: `cd prototype && python3 test_b31.py 1000`.

#### B3.2 Inverse iteration in double precision: the baseline *(done; Kon to run)*

`penta.py`: the count's elimination became `eliminate(d, e, f, x,
pivmin, keep)`, which also returns the factors (swaps, multipliers,
pivotal rows; `count` calls it); `solve(factors, b)` repeats the row
operations on the right-hand sides and substitutes back;
`apply(d, e, f, z)` is T z; `inverse_iteration(d, e, f, w)` computes
one vector per eigenvalue, each on its own: random start, three solves
with the fixed shift w_i, no orthogonalisation of any kind.

`test_b32.py [n]` measures the worst pair, max |z_i^T z_j|, and the
worst residual, max |T z_i - w_i z_i| / |T|, against
`numpy.linalg.eigh` (LAPACK's D&C) on the same T. Claude's run,
n = 1000 (n = 300 looks the same):

| T | smallest gap / \|T\| | eps \|T\| / gap | pair | residual | pair, D&C | residual, D&C |
|---|---|---|---|---|---|---|
| random dense, reduced | 4.6e-05 | 4.8e-12 | 8.6e-14 | 1.2e-15 | 5.1e-15 | 2.3e-15 |
| uniform spectrum | 2.0e-03 | 1.1e-13 | 3.5e-14 | 2.4e-15 | 3.5e-15 | 2.5e-15 |
| geometric, kappa 1e8 | 2.0e-10 | 1.1e-06 | 2.6e-11 | 1.9e-16 | 2.3e-15 | 1.9e-15 |
| cluster of n/10 within 1e-6 | 2.0e-08 | 1.1e-08 | 6.0e-09 | 1.9e-15 | 3.6e-15 | 2.5e-15 |
| cluster of n/10 within 1e-10 | 2.0e-12 | 1.1e-04 | 1.6e-05 | 1.0e-15 | 3.0e-15 | 2.7e-15 |
| cluster of n/10 within 1e-14 | 0 | 1 | 1.0 | 9.4e-16 | 4.1e-15 | 3.1e-15 |
| pairs, 1e-12 apart | 5.6e-16 | 0.4 | 3.0e-03 | 1.1e-15 | 4.0e-15 | 2.3e-15 |
| -1, 0, 1, each n/3 times | 0 | 1 | 1.0 | 3.0e-16 | 1.8e-15 | 2.6e-15 |
| rank 5 | 3.7e-24 | 1 | 1.0 | 2.5e-16 | 1.2e-15 | 6.3e-16 |
| random pentadiagonal | 2.4e-06 | 9.2e-11 | 1.8e-13 | 2.9e-16 | 2.1e-15 | 2.0e-15 |
| glued Wilkinson type, glue 1e-8 | 0 | 1 | 1.0 | 1.0e-15 | 3.1e-15 | 1.7e-15 |
| identity | 0 | 1 | 0.16 | 0 | 0 | 0 |

Findings:
- The residuals of inverse iteration are as good as the D&C's or
  better, for every matrix: each vector alone is an excellent
  eigenvector. The elimination with interchanges and the replaced zero
  pivots work.
- The orthogonality follows eps |T| / gap, as 6.1.3 said (the bound
  is pessimistic by a factor of 3 to 50 here), and is lost completely
  where eigenvalues coincide to working precision. Even for the
  friendliest spectrum (uniform) the worst pair is 10 times the
  D&C's, and for the random matrix 17 times, at n = 1000 only.
- The D&C's worst pair is 2e-15 to 5e-15 at n = 1000: this, not the
  averaged 1e-16 of PORT's measure, is the level that Kon's
  requirement of 1e-14 (Q12) is to be compared with.
- So the two things route P adds are exactly what is missing:
  precision for the separated eigenvalues (B3.3, B3.4) and the
  treatment of groups (B3.5).

To run: `cd prototype && python3 test_b32.py 1000` (about 4 minutes).

#### B3.3 Double-double numbers on arrays *(done; Kon to run)*

`prototype/dd.py`: the class `DD` (two arrays hi, lo; about 32 digits,
eps_dd = 2^-105 = 2.5e-32) with + - * /, also mixed with doubles and
arrays, negation, comparisons, indexing and assignment to items, and
the functions `where`, `absolute`, `sqrt`. Built from the error-free
transformations of Knuth and Dekker, in the accurate variants of the QD
library (Hida, Li, Bailey). NumPy has no fused multiply-add, so exact
products use Veltkamp's splitting (17 flops instead of 2; overflow
above 2^996, which does not occur here); the C++ version would use
`std::fma`. Infinities, NaNs and division by zero are not handled.

`test_b33.py` compares 20000 random operands (full 106-bit mantissas,
magnitudes 2^-30 to 2^30) with `mpmath` at 200 bits. Claude's run,
worst relative error in units of eps_dd: sum and difference 0.9,
product 1.8, quotient 1.2, square root 3.1; the same mixed with
doubles; a sum with cancellation of 40 bits exact; (1 + 1e-20) - 1 =
1e-20; all comparisons, `where`, `absolute` and item assignments
right, including operands that differ in lo only.

To run: `cd prototype && python3 test_b33.py` (needs `mpmath`;
about half a minute).

#### B3.4 Rayleigh quotient iteration in double-double *(done; Kon to run)*

`penta.py`: `eliminate`, `solve` and `apply` now use `where` and
`absolute` of `dd.py` and run unchanged on doubles and on `DD` (the
type of the shift decides); new are `column_dot`, `normalise` and
`rayleigh_quotient_iteration(d, e, f, lower, upper, z, steps)`: from
the vectors of two inverse iteration steps in double precision, each
step takes the Rayleigh quotient as shift if it lies in the certified
bracket of its eigenvalue (else keeps the previous shift), solves in
double-double and normalises. Every vector on its own; no
orthogonalisation. (In `test_b32.py` the family "pairs" was wrong: its
pairs closed to distance 0 at one end of the spectrum; now every pair
is 1e-12 apart. The table of B3.2 has the old family in that row.)

`test_b34.py [n] [steps] [case]`. Claude's run, n = 1000, 3 steps;
"pair" = max |z_i^T z_j|, "residual" = max |T z_i - w_i z_i| / |T|,
both for the vectors rounded to double; "res. dd" the residual before
rounding:

| T | smallest gap / \|T\| | pair, double | pair, dd | residual, dd | res. dd | pair, D&C | residual, D&C |
|---|---|---|---|---|---|---|---|
| random dense, reduced | 4.6e-05 | 8.5e-14 | **5.3e-16** | 1.6e-16 | 1.9e-31 | 5.1e-15 | 2.3e-15 |
| uniform spectrum | 2.0e-03 | 3.5e-14 | **6.0e-16** | 1.6e-16 | 2.8e-31 | 3.5e-15 | 2.5e-15 |
| geometric, kappa 1e8 | 2.0e-10 | 2.6e-11 | **4.4e-16** | 1.2e-16 | 9.0e-32 | 2.3e-15 | 1.9e-15 |
| cluster of n/10 within 1e-6 | 2.0e-08 | 7.7e-09 | **6.4e-16** | 1.8e-16 | 3.3e-31 | 3.6e-15 | 2.5e-15 |
| cluster of n/10 within 1e-10 | 2.0e-12 | 1.9e-05 | **7.8e-16** | 2.4e-16 | 2.4e-31 | 3.0e-15 | 2.7e-15 |
| pairs, 1e-12 apart | 1.0e-12 | 2.2e-05 | **6.6e-16** | 1.3e-16 | 2.9e-31 | 4.0e-15 | 2.3e-15 |
| random pentadiagonal | 2.4e-06 | 1.8e-13 | **2.8e-16** | 1.8e-16 | 1.5e-31 | 2.1e-15 | 2.0e-15 |
| cluster of n/10 within 1e-14 | 0 | 1.0 | 1.0 | 1.8e-16 | 4.9e-17 | 4.1e-15 | 3.1e-15 |
| -1, 0, 1, each n/3 times | 0 | 1.0 | 1.0 | 1.9e-16 | 2.7e-17 | 1.8e-15 | 2.6e-15 |
| rank 5 | 3.7e-24 | 1.0 | 1.0 | 1.6e-16 | 9.3e-21 | 1.2e-15 | 6.3e-16 |
| glued Wilkinson type | 0 | 1.0 | 1.0 | 1.4e-16 | 2.8e-18 | 3.1e-15 | 1.7e-15 |
| identity | 0 | 0.16 | 0.16 | 0 | 3.1e-31 | 0 | 0 |

Findings:
- **Wherever the eigenvalues are distinct in double precision, route
  P is more accurate than the D&C**: worst pair 3e-16 to 8e-16 against
  2e-15 to 5e-15, worst residual 1e-16 to 2e-16 against 2e-15 to
  3e-15, down to gaps of 1e-12 |T| (seven of twelve matrices; the
  same at n = 200 and 300). The vectors are, in effect, the correctly
  rounded eigenvectors of T: the iteration reaches residuals of 1e-31
  before rounding. Criterion 1 of 6.2.6 (pair <= 1e-14, aim 1e-15) is
  met with a factor of 10 to spare on these.
- **Two steps are enough**: with 2 steps the table is the same to two
  digits; with 1 step only "pairs" is worse (1.5e-14). The cost model
  of 6.2.5 assumed about 8 double-double solves or counts per vector;
  it is 2 factorisations and solves, plus Rayleigh quotients.
- **The five matrices with eigenvalues equal to working precision are
  unchanged**, as they must be: their brackets hold several
  eigenvalues, and vectors computed independently for one bracket are
  the same vector or arbitrary ones of the subspace. Their residuals
  are fine (1e-16); what is missing is P1 (identity) and P4 (the
  others): step B3.5.

To run: `cd prototype && python3 test_b34.py 1000` (about 5 minutes;
`python3 test_b34.py 300 2` for two steps).

#### B3.5 Groups, and the whole of route P *(done; Kon to run)*

`penta.py`:
- `find_groups(lower, upper, norm)` splits the indices into runs.
  Rule 1: neighbours whose brackets are closer than `GROUP_GAP` = 64
  eps |T| belong together. Rule 2: a group of two or more absorbs its
  neighbours as long as they are closer than `GROUP_SEPARATION` = 1000
  times the group's shift distance (below), so that every group is
  well separated from the rest; clusters inside clusters become one
  group.
- `group_eigenvectors(...)`: block inverse iteration with *one* shift
  for the group, placed below it at the distance
  delta = max(4 width, 16 eps |T|). All eigenvalues of the group are
  then amplified by nearly the same factor, so the vectors stay well
  conditioned whatever the gaps inside the group are, and the rest of
  the spectrum is damped by rho = (delta + width) / (gap - delta) per
  step; the number of steps follows from rho (3 or 4 in the tests).
  Per step: one solve per vector in double-double (one factorisation
  for the whole group), rounding to double, Householder QR in double
  precision (`numpy.linalg.qr`). At the end Rayleigh-Ritz in the group,
  with (T - mu I) V formed in double-double.
- `eigensystem(d, e, f)`: bisection, the separated eigenvalues as in
  B3.4 with 2 Rayleigh quotient steps, the groups as above.

Two things differ from the sketch of 6.2.2:
- The first version followed P4 literally (groups by gaps alone, three
  steps) and failed on the glued Wilkinson matrix (pair 1.0): there the
  clusters have structure at all scales, a group of 4 next to singles
  at the distance of the group's own width, so one shift cannot
  separate them. Rule 2 is the repair. It is the place where the
  missing theory of 6.1.3 shows: a cluster that is not separated must
  be treated as a whole.
- **The orthonormalisation of a group needs double precision only.**
  Because the common shift keeps the vectors well conditioned, the
  extended precision is needed in the solves alone, O(n) per vector.
  The O(n c^2) part of a group of c is then ordinary BLAS 3: for
  c = n / 3 about 0.2 n^3 flops per step, in place in Z, at `dgemm`
  speed. So large groups cost a fraction of what the D&C costs now,
  and P1 (splitting) is not needed for correctness: "identity" and
  "rank 5" are solved as one group of n and of n - 5.

`test_b35.py [n] [case]` (two families added to `test_b32.py`: exact
double eigenvalues, and gaps drawn at all scales from 1 to 1e-18).
Claude's runs; "groups": number and largest size.

n = 300:

| T | groups | pair, P | residual, P | \|w - w D&C\| / \|T\| | pair, D&C | residual, D&C |
|---|---|---|---|---|---|---|
| random dense, reduced | 0 | 4.3e-16 | 1.3e-16 | 7.1e-16 | 2.0e-15 | 1.5e-15 |
| uniform spectrum | 0 | 4.2e-16 | 1.3e-16 | 4.4e-16 | 1.6e-15 | 1.9e-15 |
| geometric, kappa 1e8 | 0 | 2.0e-16 | 1.4e-16 | 3.9e-16 | 1.4e-15 | 1.1e-15 |
| cluster of n/10 within 1e-6 | 0 | 4.4e-16 | 1.6e-16 | 4.4e-16 | 1.9e-15 | 2.0e-15 |
| cluster of n/10 within 1e-10 | 0 | 4.4e-16 | 1.6e-16 | 5.6e-16 | 1.7e-15 | 1.7e-15 |
| cluster of n/10 within 1e-12 | 0 | 3.9e-16 | 1.7e-16 | 7.8e-16 | 1.8e-15 | 1.9e-15 |
| cluster of n/10 within 1e-14 | 1, 30 | 1.0e-15 | 7.0e-16 | 8.9e-16 | 1.7e-15 | 2.5e-15 |
| pairs, 1e-12 apart | 0 | 4.4e-16 | 1.5e-16 | 6.7e-16 | 1.9e-15 | 1.8e-15 |
| double eigenvalues | 150, 2 | 5.0e-16 | 3.7e-16 | 7.8e-16 | 1.8e-15 | 2.1e-15 |
| -1, 0, 1, each n/3 times | 3, 101 | 1.7e-15 | 9.0e-16 | 6.7e-16 | 1.1e-15 | 2.5e-15 |
| rank 5 | 1, 295 | 1.9e-15 | 2.6e-16 | 3.3e-16 | 1.1e-15 | 4.3e-16 |
| gaps at all scales 1 .. 1e-18 | 50, 8 | 8.3e-16 | 2.6e-16 | 1.1e-15 | 1.7e-15 | 1.7e-15 |
| random pentadiagonal | 0 | 2.2e-16 | 1.8e-16 | 9.2e-16 | 1.3e-15 | 1.7e-15 |
| glued Wilkinson type, glue 1e-8 | 8, 14 | 1.1e-15 | 2.2e-16 | 7.7e-16 | 2.1e-15 | 1.4e-15 |
| identity | 1, 300 | 1.1e-15 | 0 | 0 | 0 | 0 |

n = 1000 (six of them): random dense 5.3e-16 / 1.6e-16 (D&C 5.1e-15 /
2.3e-15); cluster within 1e-14 (one group of 100) 1.4e-15 / 7.9e-16;
-1, 0, 1 (groups of 334) 2.1e-15 / 1.2e-15 (D&C 1.8e-15 / 2.6e-15);
rank 5 (one group of 995) 3.1e-15 / 2.1e-16 (D&C 1.2e-15 / 6.3e-16);
glued Wilkinson (9 groups, largest 47) 1.6e-15 / 3.9e-16; identity
1.2e-15 / 0.

Against the criteria of 6.2.6:
1. *Worst pair <= 1e-14, residual within 10 times the D&C's, on every
   matrix:* met. Worst pair 3.1e-15 (the D&C's worst: 5.1e-15), worst
   residual 1.2e-15 (D&C: 3.1e-15), over all fifteen kinds of T at
   n = 300 and the six at n = 1000. Where no group is involved, P is
   three to ten times better than the D&C; inside groups it is at the
   D&C's level (the QR and the rotation are double-precision work,
   like the D&C's).
2. *Groups:* the large-group path works on the degenerate families and
   costs O(n c^2) in double precision, so their size is a matter of
   time, not of feasibility.
3. *The constant (E4):* open, step B3.6.

Open points, for the design in the library (B4), none of them a known
obstacle:
- the two thresholds (64 and 1000) are choices that work on these
  matrices; they want an argument (rule 1 from the error bound of
  6.2.2, rule 2 from the number of steps one is willing to take) and
  a wider set of matrices, in particular T's from the library's own
  reduction at larger n;
- a spectrum in which rule 2 keeps absorbing (clusters nested at every
  scale and of large size) yields one large group: correct, but its
  cost approaches O(n^3); "gaps at all scales" did not do this (50
  groups of at most 8);
- the distributed form of a large group (QR of a part of Z in place)
  and the scattering of vectors are design work;
- in the prototype every group is factorised in its own Python loop,
  hence 71 s for the 150 pairs of "double eigenvalues"; in compiled
  code a group of two costs two solves.

To run: `cd prototype && python3 test_b35.py 300` (about 3 minutes),
`python3 test_b35.py 1000 degenerate` for one case at n = 1000.

#### B3.6 The cost of the kernels (E4) *(done; run by Kon on the workstation)*

`prototype/bench/bench_kernels.cpp` (C++17, one file, `make`): the
kernels of `penta.py` written once over a type `Real` and instantiated
for `double`, a `DoubleDouble` struct (as `dd.py`, products with
`std::fma`) and `__float128`: `eliminate` (count only, or keeping the
factors), `solve`, `rayleigh` (T z, z^T T z, z^T z); one shift at a
time. In addition `countBatch`: the count in double precision for 16
shifts at once, every statement a loop over the shifts. The program
checks at start that the compiler has left the double-double
arithmetic intact, that the counts of the three types agree on 200
shifts and that `countBatch` equals the plain count; it prints the
residual of a solve per type, nanoseconds per row for n = 2000 and
n = 500000, and the stage time from the model

    per eigenvector and row: 40 counts (double)
                             + 1 factorisation + 2 solves (double)
                             + 2 x (factorisation + solve + 2 rayleigh) (Real).

Claude's run in the VM on Kon's Mac (Core i9-9880H, 2.3 GHz nominal,
GCC 11.4, `-O3 -march=native -ffp-contract=off`, AVX2), nanoseconds
per row at n = 200000:

| | count | factorise | solve | rayleigh | residual of the solve |
|---|---|---|---|---|---|
| double | 17.8 | 21.0 | 22.1 | 2.5 | 4.5e-17 |
| double-double | 192 | 191 | 129 | 53 | 2.5e-33 |
| `__float128` | 572 | 585 | 389 | 355 | 5.7e-35 |
| double, 16 shifts at once | 13.5 | | | | |

Model: 1630 ns per (row x vector) with double-double, of which the
bisection is 44 %; with cores like this one, 20 s at n = 10000 on 8
cores and 280 s at n = 575000 on 1920 cores. With `__float128` 4100 ns
(51 s and 12 minutes).

Findings:
- The estimate of 6.2.5 (2000 cycles, i.e. about 0.6 us at 3.5 GHz)
  was too low by a factor of about 2.5, inside its stated range but at
  the upper end. The count in double precision takes about 45 cycles
  per row, not 20: it is a chain of dependent operations with two
  divisions per row (`-O3` instead of `-O2` gained a third; writing the
  swap without a branch gained nothing, so it is not the branches).
  Double-double costs about 10 times double, `__float128` about 30
  times: double-double is the type to use, `__float128` serves as a
  check.
- **Criterion 3 (stage time at n = 10000 not above the D&C's 14.6 s)
  is not decided by this run.** The VM gives 20 s with 8 of its cores;
  the workstation's cores are faster by an unknown factor, probably
  1.5 to 2, which would put route P between 10 and 14 s: at the D&C's
  level, not clearly below. At production size the stage stays at
  minutes against hours either way.
- Where the time can still go down, in the order of expected gain:
  1. *SIMD across shifts.* Since one elimination is a dependency
     chain, several shifts in the lanes of one register cost little
     more than one. `countBatch` is written for this, but GCC 11 does
     not vectorise it as written ("control flow in loop"); the 13.5 ns
     come from the processor overlapping the 16 chains. icpx may do
     better; otherwise the loops need masks written out. Potential: a
     factor of 4 (AVX2) to 8 (AVX-512) on the bisection, and the same
     idea for the double-double kernels.
  2. *Fewer counts.* 40 bisection steps per eigenvalue are the naive
     number. Bisection is only needed until every eigenvalue is alone
     in its bracket (about log2(n) + 4 steps); from there a few
     Rayleigh quotient steps in double precision reach full accuracy,
     and two counts certify the result. About half of the bisection's
     time.
  3. One Rayleigh quotient per step instead of two.
  None of this is needed at production size; it decides only whether
  small problems (n of a few thousand) get slower than today.

To run on the workstation (both compilers, for comparison):

    cd prototype/bench
    make && ./bench_kernels
    make clean && make CXX=icpx && ./bench_kernels

and send the output; the interesting lines are the table and whether
"double, batch" drops well below "double" with icpx.

Kon's run on the workstation (Core i9-11900K), nanoseconds per row
at n = 500000 (n = 2000 is the same within a few percent):

| | count | factorise | solve | rayleigh | residual of the solve |
|---|---|---|---|---|---|
| g++: double | 11.8 | 12.9 | 12.8 | 1.6 | 4.5e-17 |
| g++: double-double | 125 | 129 | 94 | 28 | 2.9e-33 |
| g++: `__float128` | 297 | 296 | 201 | 193 | 5.7e-35 |
| g++: double, 16 shifts at once | 7.6 | | | | |
| icpx: double | 18.1 | 18.1 | 13.5 | 1.1 | 4.5e-17 |
| icpx: double-double | 107 | 111 | 96 | 26 | 2.9e-33 |
| icpx: `__float128` | 265 | 261 | 183 | 159 | **3.0e-01** |
| icpx: double, 16 shifts at once | **3.4** | | | | |

The model's stage time at n = 10000 on 8 cores (the D&C: 14.6 s):

| | ns per (row x vector) | bisection's part | stage time |
|---|---|---|---|
| g++, counts one at a time | 1067 | 44 % | 13.3 s |
| g++, counts in batches | 900 | 34 % | 11.3 s |
| icpx, counts one at a time | 1288 | 56 % | 16.1 s |
| icpx, counts in batches | 698 | 19 % | 8.7 s |

and at n = 575000 on 1920 such cores 120 to 220 s.

Reading:
- The workstation's cores are 1.5 times faster than the VM's on
  these kernels, as guessed.
- **icpx vectorises `countBatch`**: 3.4 ns per row and shift against
  18.1 one at a time, a factor of 5.3 (g++: 7.6 against 11.8, no SIMD,
  only overlapping chains). The idea of B3.6, item 1, works without
  hand-written masks, with the compiler of the cluster.
- The double-double kernels themselves are *faster* with icpx
  (count and factorisation 107 to 111 ns against 125 to 129; solve and
  Rayleigh quotient equal within 7 %). What is faster with g++ is the
  plain double count taken one shift at a time (11.8 against 18.1 ns),
  and since the model's line "double-double" contains 40 of those, its
  total came out lower for g++. Why icpx's scalar double count is
  slower was not looked into; with batches it does not matter.
- With batched counts under icpx the bisection is down to 19 % of the
  stage, and the double-double part (2 factorisations, 2 solves, 4
  Rayleigh quotients: 520 of 698 ns) is now what counts. The same
  batching applies to it; not measured yet.
- **A defect to clear up:** with icpx the `__float128` solve has a
  residual of 0.3, i.e. it is wrong, while its counts agree with the
  other types and g++'s `__float128` solve is right (5.7e-35). Either
  icpx's handling of `__float128` under these flags or a fault in the
  benchmark that g++ happens to hide; not diagnosed (Claude has no
  icpx). It does not touch any conclusion here (`__float128` is only
  the check and is 2.5 times slower than double-double), but the
  cross-check of the double-double solve against `__float128` is
  therefore only valid for g++ so far. Their residuals (2.9e-33) are
  identical under both compilers.

#### Where B3 stands

| criterion of 6.2.6 | result |
|---|---|
| 1. accuracy on every matrix | met (B3.5): worst pair 3.1e-15, worst residual 1.2e-15; the D&C: 5.1e-15, 3.1e-15 |
| 2. groups | met (B3.5): degenerate inputs solved, groups cost BLAS 3 in double precision |
| 3. time at n = 10000 not above the D&C's 14.6 s | met by the model with the kernels measured on the workstation (B3.6): 8.7 s with icpx and batched counts, 11.3 to 13.3 s with g++; not yet a run of the whole stage, and without the scatter of the vectors and without groups |

All three criteria of B3 are met. Kon's decision (Q16): go; the design
is section 6.4.

#### A first look at E2: the T of degenerate inputs

n = 300, reduced with `reduce_to_penta`; "coupling" at row i: the
largest of the three entries that connect rows <= i with rows > i,
relative to |T|.

| spectrum of A | what T looks like |
|---|---|
| 20 eigenvalues in [1, 2], the other 280 exactly 0 | after row 23 every coupling is at 1e-17: the rest of T is zero up to rounding |
| the same with the 280 at 1e-14 (noise) | after row 23 every coupling is at 2e-15: the rest of T is a block of norm 1e-14 |
| -1, 0, 1, each 100 times | couplings of 3e-15, 2e-14, 1e-13, 8e-13 at rows 5, 11, 17, 23, **growing by a factor of about 7 from block to block**; from then on T does not split (median coupling 5e-4) |
| 100 eigenvalues within 1e-10 of 1 | no small coupling (minimum 7e-12) |

Consequences:
- **Numerically low rank** (Kon's case of many eigenvalues at the
  1e-14 level, Q14): harmless for route P. The reduction itself
  separates the significant part; what is left is a block of T whose
  norm is at rounding level, which P1 cuts off against |T| and which
  needs no eigenvector computation worth the name.
- **Large multiplicities of significant eigenvalues do not make T
  split**, except for the first few blocks: rounding in the reduction
  destroys the exact structure. T then carries groups of the full
  multiplicity (here 100 eigenvalues equal to about 1e-15). So P4's
  path for large groups (orthonormalisation in place in Z and
  Rayleigh-Ritz) is not a rare fallback: for degenerate applications
  it is part of the normal work, and its cost O(n c^2) and its accuracy
  belong to the criteria of B3 (E3). The statement of 6.1.6, item 2,
  that such inputs make T split, holds in exact arithmetic only.

#### B3.7 Groups without surprises (Q23) *(done)*

Kon's concern (Q23): neither (a) nor (b) is free of corner cases; an
input could make the solver much slower, or run out of memory on a
cluster where other matrices of the same size work. For a library meant
for upstream that is not acceptable.

**Requirements on the worst case** (agreed in the discussion of Q23):
1. memory independent of the input (hard: no out-of-memory surprise);
2. time at most about the D&C's 4 n^3 without deflation, on every
   input (soft: a slow run, never a failed one). The D&C is about 35 %
   of the whole solve (n = 10000: reduction 20.7 s, D&C 14.6 s,
   back-transformation 6.4 s), so this bound keeps the whole solve
   within its present time;
3. accuracy R2 on every input, and no failure path.

**Why groups exist at all.** A vector computed on its own with unit
roundoff u is off by an angle of about u ||T|| C / gap. Two such
vectors are orthogonal enough once the gaps are large against
u ||T||; rule 1 (64 eps ||T||) is this for double-double. So groups
are a numerical matter for distinct eigenvalues, and a mathematical one
only for exactly equal eigenvalues, whose vectors are not unique and
must be made orthogonal explicitly. Orthogonalising a group of c costs
O(n c) per vector, O(n c^2) per group; computing a vector in higher
precision costs O(n) per vector, whatever c is.

**Three layers** (Kon's ideas of a fixed cap on groups and of
"double-double-double" precision, worked out):
1. *Splitting*: T is cut where its couplings are negligible (below
   eps ||T||, a perturbation within the reduction's own error); each
   block is a problem of its own, with thresholds relative to its own
   norm. Vectors of different blocks are orthogonal by their supports.
   This removes the exact multiplicities of a T that falls apart
   (identity, deflating, low rank) and makes a tail of eigenvalues at
   the 1e-14 level (Kon's case, E2) a block of its own scale.
2. *Each vector on its own, in the precision its gaps need*:
   double-double where the gaps exceed about 64 eps ||B|| (B the block),
   triple-double (u = 2^-159) or quad-double (u = 2^-212) for clustered
   eigenvalues, after isolating them by bisection in that precision.
   Distinct eigenvalues with gaps above about 1e-30 ||B||
   (triple-double) or 1e-46 ||B|| (quad-double) then need no group.
   Exact multiplicities inside an unsplit block are at most double when
   all outermost entries f are nonzero (rank of T - lambda I at least
   n - 2), so what is left there are pairs.
3. *Safety net*: what is still closer (exact pairs, or inputs like
   Wilkinson's W+ of size 2m + 1, whose pairs are about 1 / (m!)^2
   apart, beyond any fixed precision for m of 30 or more) is a group,
   computed in blocks of at most B vectors in place in Z, each block
   orthogonalised against the earlier blocks it interacts with (all of
   them for a degenerate cluster, the neighbours only for a graded
   chain): memory B n per process, time at most about 2 n c^2 flops,
   i.e. 2 n^3 for c = n.

**Step 1: the gap measurement** *(done)*. `prototype/gaps.py`: the
eigenvalues that double precision cannot separate (neighbours closer
than 1e3 eps ||B||) are recomputed by bisection with Martin and
Wilkinson's count in 400-bit arithmetic (gmpy2/MPFR; the doubles of T
are exact there, so eigenvalues are resolved to about 1e-100 ||B||);
the interval is widened until the counts agree with the indices, since
LAPACK's eigenvalues can be off by more than 200 eps ||T|| at
n = 2000. Checked against mpmath on Wilkinson's W+ 21 (top pair
7.160e-14 apart, mpmath 7.160e-14). Then rule 1 with the grouping gap
of each precision (64 eps ||B|| u / u_dd: 1.4e-14 for double-double,
1.6e-30 triple-double, 1.8e-46 quad-double; and 1e-90, "equal").
Splitting: cuts where all couplings across are at most eps ||T||.

The library's 23 kinds of T at n = 200 and 500 (all), 1000 and 2000
(the six with the smallest gaps), and production-like and adversarial T
at n = 300 (prototype's reduction). Indices in groups / largest group;
"-": none. Ten kinds have no group at any precision (random, uniform,
geometric 1e8, cluster 1e-6 and 1e-10, pairs 1e-12, min(i, j) + 1,
tridiagonal, split, zero diagonal) and are not listed.

| T | n | DD, whole T | DD, split | TD, QD (split) | smallest gap / \|\|T\|\| |
|---|---|---|---|---|---|
| identity (diagonal) | 200 .. 1000 | n / n, equal | - (n blocks) | - | 0 |
| reduced identity | 200, 500, 1000, 2000 | n / n | n / n (does not split) | - | 3.4e-19, 7.7e-21, 1.1e-20, 3.1e-21 |
| reduced degenerate (-1, 0, 1) | 200, 500, 1000, 2000 | n / n/3 | n / n/3 | - | 2.6e-19, 7.5e-20, 3.0e-20, 4.1e-21 |
| reduced double | 200, 500 | n / 2 | n / 2 | - | 8.8e-19, 5.4e-18 |
| reduced rank 1 | 200, 500, 1000, 2000 | n-1 / n-1 | 8, 11, 21, 34 | - | 1.1e-21, 1.8e-23, 3.1e-22, 4.3e-23 |
| reduced rank 5 | 200, 500 | n-5 / n-5 | 5, 17 | - | 2.3e-20, 3.4e-21 |
| deflating | 200, 500, 1000, 2000 | n / n | about n / 110 .. 361 | - | 4.1e-19, 1.8e-20, 1.8e-20, 2.5e-23 |
| clustered | 200, 500, 1000, 2000 | 56 .. 580 / 19 .. 178 | the same | - | 9.0e-24, 2.3e-24, 2.3e-24, 1.1e-24 |
| reduced cluster 1e-14 | 200, 500, 1000 | n/10 / n/10 | the same | - | 3.4e-16, 2.0e-17, 1.8e-17 |
| reduced geometric 1e16 | 200, 500 | 36 / 36, 99 / 99 | 29, 84 | - | 3.4e-17, 6.1e-18 |
| reduced all scales | 200, 500 | 86 / 4, 259 / 6 | the same | - | 3.6e-17, 8.9e-18 |
| glued | 200, 500 | 58 / 9, 175 / 23 | the same | - | 5.7e-18, 1.0e-18 |
| 30 in [1, 2], 270 at noise 1e-14 | 300 | 270 / 270 | 267 / 267 | - | 1.2e-18 |
| 30 in [1, 2], 270 exact zeros | 300 | 270 / 270 | 4 / 4 | - | 1.3e-21 |
| 150 in [-1, 1], 150 at noise 1e-14 | 300 | 150 / 150 | 149 / 149 | - | 4.8e-18 |
| geometric 1e-16 .. 1 | 300 | 59 / 59 | 52 / 52 | - | 5.7e-18 |
| 0, 1, 2, each 100 times | 300 | 300 / 100 | 300 / 100 | - | 6.4e-19 |
| Wilkinson W+ 21, 51, 101, 201 | | 2, 30, 80, 182 / 2 | the same | TD -, 16, 66, 166 / 2; QD -, 4, 54, 154 / 2; equal to 100 digits -, -, 24, 124 / 2 | 6.5e-15, 1.1e-52, 0, 0 |

Reading:
1. **No group is left at the gaps of triple-double or quad-double on
   any T from a reduction, nor on any direct kind but Wilkinson's W+**:
   distinct eigenvalues are never closer than 1.1e-24 ||T|| in these
   cases, against grouping gaps of 1.6e-30 (TD) and 1.8e-46 (QD).
   The exact multiplicities of a diagonal T are removed by splitting.
   Wilkinson's W+ leaves only pairs (largest group 2 everywhere), the
   cheapest possible case for the safety net.
2. **Splitting alone is not enough**: the reduced identity, degenerate
   and double, and the tails at the 1e-14 level, do not split (the
   reduction's rounding keeps their couplings above eps ||T||); they are
   whole groups of up to n at double-double.
3. **The smallest gaps shrink with n**, irregularly: from n = 200 to
   2000 by a factor of 8 (clustered) to 16000 (deflating), i.e. 1 to 4
   orders of magnitude per decade of n. Extrapolated to n = 575000 (2.5
   decades beyond 2000), the worst cases could fall below the grouping
   gap of triple-double (the deflating kind: about 1e-33), but stay at
   least 13 orders of magnitude above that of quad-double. So
   quad-double is the safe choice for layer 2; triple-double would
   probably leave groups at production size.
4. **The extra precision is needed for many vectors on such inputs**:
   all n for the reduced identity, degenerate and deflating kinds, 90 %
   in the case of a tail at the 1e-14 level. Isolating them took about
   16 counts per eigenvalue in high precision beyond the double
   bisection (31353 counts for the 2000 eigenvalues of the reduced
   identity). Rough cost if quad-double operations cost about 6 times
   double-double ones: about 16 counts and 3 solves in quad-double per
   such vector, about 9 times a separated vector; for a T where all
   vectors need it, about 9 times the stage's double-double time, i.e.
   tens of minutes at n = 575000 by the model of 6.2.5 (2 minutes,
   range 1 to 6), against the 3 to 6 hours of the D&C. To be measured.

Consequence: the three layers look feasible. Layer 2 in quad-double
removes all groups from every realistic T seen; layer 3 is a safety net
that, on the inputs seen, only meets pairs (Wilkinson). Its bounded worst
case (memory B n, time 2 n c^2) is still needed for inputs built to
defeat any fixed precision.

**Step 1a: the cost of quad-double** *(done; run by Kon on the
workstation)*. `prototype/bench/bench_kernels.cpp` has a fourth
number type, `QuadDouble`: the accurate operations of the QD library
(Hida, Li, Bailey; QD 2.3: `ieee_add`, `accurate_mul`, `accurate_div`,
the renormalisations), transcribed with attribution, products with
`std::fma`. QD's default addition ("sloppy") is not used: it has no
error bound under cancellation, and the count and the solve consist of
cancellations (d - x). Checks: the counts agree with the other three
types; the solve's residual is 3.4e-66 (double-double 2.5e-33).

Sandbox (Intel Xeon, 2.1 GHz; g++ -O3 -march=native), nanoseconds per
row, large n:

| type | count | factorise | solve | rayleigh |
|---|---|---|---|---|
| double | 18.6 | 20.0 | 19.0 | 2.5 |
| double-double | 156 | 153 | 105 | 27 |
| quad-double | 1575 | 1666 | 1061 | 578 |
| __float128 | 439 | 449 | 304 | 298 |

Quad-double costs about 10 times double-double per kernel (my guess
of 6 was too low), and is slower than __float128 (113 bits).

How many counts in quad-double: the 16 per eigenvalue of step 1 included
the refinement that `gaps.py` does to measure the gaps. Isolating alone,
with neighbours sharing the bisection tree, took 1.2 to 2.3 counts per
clustered eigenvalue (n = 500: reduced identity, degenerate, rank 1,
deflating, clustered). The model takes 4.

The worst inputs (every vector in quad-double: the reduced identity,
degenerate, deflating kinds), with the model of B3.6 plus 4 counts and
the Rayleigh quotient iteration in quad-double:

| | n = 10000, 8 cores | n = 575000, 1920 cores |
|---|---|---|
| stage, double-double (batched counts), no groups | 14.1 s | 194 s |
| stage, every vector in quad-double | 189 s | 2598 s (43 min) |
| D&C without deflation, 4 n^3 at 20 .. 40 GFLOP/s per core | 12 .. 25 s (measured 14.6 s) | 2.8 .. 5.5 h |

Reading:
1. At production size, layer 2 in quad-double meets requirement 2 even
   on the worst inputs (43 minutes against 3 to 6 hours).
2. At small n it does not: route P is O(n^2) with a large constant, the
   D&C O(n^3) with a small one. On the worst inputs the stage takes 13
   times the D&C's time at n = 10000; the two meet at about
   n = 130000 (for the same cores).
3. Per clustered vector, quad-double costs about 14 us per row more than
   double-double, i.e. as much as about 4e5 flops of `dgemm` per row.
   Orthogonalising a group of c costs about 2 c flops per row and
   vector. So for groups below about 2e5 eigenvalues, orthogonalising
   in double precision (layer 3) is cheaper than quad-double, by a
   factor of 200 for c = 1000. Quad-double is worth its cost only where
   orthogonalising cannot give the accuracy: wide groups, whose members
   need their own vectors (chains, nested clusters; B3.5's cascade).
   Narrow groups (width below a few eps ||T||: the reduced identity,
   degenerate, double, and the tails at the 1e-14 level) need no
   Rayleigh-Ritz (L8), and any orthonormal basis of their subspace has
   residuals at the level of their width (to be checked in 1b, with
   the subspace's own accuracy, which depends on the group's distance
   to the rest).
4. Hence a sharper split of the work: narrow groups by layer 3
   (blocked QR in place in Z: memory B n, 2 n c^2 flops); wide groups
   by layer 2 (quad-double, each vector on its own). Requirement 2 at
   small n then depends on how large wide groups get: a graded spectrum
   at n = 10000 chains about 29 % of its eigenvalues (Q23), so
   quad-double for those would take about 4 times the D&C there.

Kon's runs on the workstation (Intel Core i9-11900K, one thread;
`make` with g++ and `make CXX=icpx`), nanoseconds per row, large n:

| type | count g++ / icpx | factorise | solve | rayleigh |
|---|---|---|---|---|
| double | 11.8 / 18.1 | 12.9 / 18.1 | 12.7 / 13.4 | 1.6 / 1.1 |
| double, batched count | 7.3 / 3.4 | | | |
| double-double | 125 / 107 | 129 / 111 | 94 / 97 | 28 / 26 |
| quad-double | 1385 / 1439 | 1364 / 1410 | 847 / 899 | 459 / 455 |
| __float128 | 299 / 265 | 295 / 263 | 199 / 183 | 193 / 160 |

| | n = 10000, 8 cores | n = 575000, 1920 cores |
|---|---|---|
| stage, double-double, batched counts | 11.1 s / 8.7 s | 153 s / 120 s |
| stage, every vector in quad-double | 152 s / 155 s | 2089 s / 2131 s (35 min) |
| D&C | 14.6 s (measured) | 2.8 .. 5.5 h (4 n^3) |

- The same picture as in the sandbox: quad-double costs 11 to 13 times
  double-double per kernel; on the worst inputs the stage takes about
  10 times the D&C at n = 10000 and a fifth of it at n = 575000; the
  two meet at about n = 100000. Per clustered vector quad-double costs
  about 11 us per row more than double-double, as much as 3.4e5 to
  4.3e5 flops of `dgemm` (30 to 38 GFLOP/s), so orthogonalising is the
  cheaper tool for groups below about 2e5 (reading 3 above stands).
- icpx is faster only where it vectorises (the batched count: 3.4
  against 7.3 ns) and slightly in double-double; the scalar kernels are
  chains of dependent operations with data-dependent selects (the row
  interchanges), so their speed is set by latencies and the compiler
  has little to win, and icpx's double count is even slower (18 against
  12 ns; how it compiles the selects is the likely reason, not checked).
- `__float128` with icpx: the solve's residual is 0.3 again, while the
  counts agree with the other types: open point 4 of 6.4.6, since
  diagnosed as a miscompilation of the benchmark's residual loop by icpx
  (the solve itself is right); irrelevant for the library.

**Step 1b: accuracy of the three layers** *(done; prototype)*.
`prototype/layers.py` (`eigensystem(d, e, f)`) and `prototype/test_b37.py`
(measures of `test_b32.py`, against `numpy.linalg.eigh` on the same T):
1. splitting where all couplings across a cut are at most eps ||T||;
2. per block B: bisection in double precision, rule 1 alone with
   64 eps ||B|| (no rule 2); separated eigenvalues by the double-double
   path of B3.4; a group that is narrow (width <= 4 eps ||B||) and well
   separated (B3.5's rho <= 1e-3) by B3.5's block iteration without
   Rayleigh-Ritz; every other group vector by vector in 212 bits (MPFR
   standing in for quad-double): isolation by bisection with shared
   tree, each interval narrowed to 1/100 of its distance to the others,
   inverse iteration from its midpoint with the Rayleigh quotient as
   shift while it stays inside, until ||T z - rho z|| <= 2^-205 ||B||;
3. safety net: neighbours closer than 1.8e-46 ||B|| (judged by their
   distance, even where the counts split them) as a sub-group in 212
   bits: one shift, block inverse iteration, Gram-Schmidt.

Results (worst over each set; D&C in brackets):

| set | worst pair | worst residual | groups in 212 bits (largest) |
|---|---|---|---|
| the 23 kinds, n = 200 | 5.9e-16 (2.5e-15) | 6.3e-16 (9.2e-15) | up to 20 groups; 200 |
| the 23 kinds, n = 500 | 8.6e-16 (3.4e-15) | 1.0e-15 (2.1e-14) | up to 55 groups; 500 |
| production-like and Wilkinson, n = 21 .. 300 | 4.0e-16 (1.6e-15) | 3.5e-16 (1.3e-14) | 267 (the tail at 1e-14) |
| Wilkinson 21, 51, 101 with the safety net forced | 8.0e-17 (1.5e-15) | 1.6e-16 (2.3e-15) | 27 pairs in the net |

On every matrix the worst pair is below the D&C's (by a factor of 1.3
for the reduced degenerate kind at n = 500, mostly 3 to 20), and so is
the worst residual. Eigenvalues agree with the D&C's
to 6.3e-15 ||T||.

Two faults of the first version, found by these runs:
- *A pair too close for quad-double, split by the counts.* The counts
  in 212 bits are exact enough to separate eigenvalues 1e-48 apart
  (Wilkinson's W+ 101, safety net forced); the two vectors, computed on
  their own, were then 1.4e-4 from orthogonal. Fix: neighbours whose
  intervals lie within 1.8e-46 ||B|| of each other go to the safety
  net, whether or not the bisection separated them.
- *A fixed number of steps.* With 4 steps, one of the 500 vectors of
  the reduced identity (n = 500) reached a residual of only 3.6e-32
  against a gap of 7.8e-19 to its neighbour: pair 4.6e-14. Its random
  start was nearly orthogonal to its eigenvector, so the first Rayleigh
  quotient lay near the neighbour (and was rightly rejected). Fix: steps
  until the residual is at quad-double level (at most 10); on average
  4.0 to 4.2 factorisations per vector, as before.

Where the work went:
- The narrow block path took only small groups: the 2 x 250 pairs of
  "reduced double", Wilkinson's pairs, a few groups of 2 to 23. The large
  groups are wider than 4 eps ||B||: reduced identity (500 eigenvalues)
  50 eps, degenerate 6 to 9, deflating 18 to 21, the tails at 1e-14 38
  and 69, cluster 1e-14 59, the graded chains 500 to 900 (in units of
  eps ||B||); and some narrow ones have neighbours too close for the
  block iteration (clustered: width 0 to 1, but rho > 1e-3).
- So the 212-bit path did most groups: per vector 8.3 to 11 counts (the
  isolation 1.2 to 2.3, the narrowing to 1/100 the rest) and 4.0 to 4.2
  factorisations with solve and product.

Cost, with these measured numbers and Kon's g++ kernels of 1a (every
vector in quad-double, the worst inputs): about 23700 ns per row and
vector, i.e. 297 s at n = 10000 on 8 cores (the D&C: 14.6 s) and
68 minutes at n = 575000 on 1920 cores (the D&C: 2.8 to 5.5 hours).
1a's model (4 counts, 2 steps) had half of that.

Reading:
1. **Accuracy: the layers work**, on every matrix we have, including
   the degenerate, graded, nested and Wilkinson kinds, with a margin of
   one to two orders of magnitude to Kon's 1e-14.
2. **Memory: as required.** No step holds more than a few vectors of
   length n per process besides Z (the safety net: its sub-groups were
   pairs); nothing of size c^2.
3. **Time: requirement 2 holds at production size, not at small n**,
   for inputs where most vectors need quad-double (20 times the D&C at
   n = 10000). Three levers, not yet tried:
   - (a) a wider "narrow" path: below about 64 eps ||B||, B3.5's block
     iteration without rotation (the reduced identity, degenerate,
     deflating, the tails at 1e-14 would all go there); cheap (BLAS 3),
     but its vectors' residuals are of the order of the group's width,
     up to 64 eps ||B|| = 1.4e-14 ||B||, above the D&C's (about 1e-15);
   - (b) a cheaper 212-bit path: narrowing to 1/2 instead of 1/100
     (about 6 counts less per vector; possibly a step more), and the
     iterative refinement of 1a (solves in double-double, only the
     residual in quad-double; about 5 times cheaper per step);
   - (c) accepting it: at small n the D&C fits in memory and is the
     faster choice; route P is chosen where memory requires it (L1's
     option, perhaps chosen automatically from n and the memory).

**Step 1c: more groups to the block path (lever a)** *(done; prototype)*.
`layers.py` has two parameters for it (`test_b37.py --narrow X --cap C`;
the defaults keep 1b): `NARROW`, the width up to which a well-separated
group takes B3.5's block iteration *without* rotation, and `RR_CAP`, the
size up to which a well-separated group takes it *with* the Rayleigh-Ritz
rotation, whatever its width (memory c^2, bounded by the cap). Runs on
the n = 500 kinds that have groups and the production-like T (n = 300):

| variant | moved to the block path | worst pair | worst residual |
|---|---|---|---|
| 1b: NARROW = 4 eps | small groups only | 8.6e-16 | 1.0e-15 |
| NARROW = 16 eps | degenerate, rank 1 and 5, part of deflating, 0/1/2 | 7.2e-16 | 4.6e-15 |
| NARROW = 64 eps | also reduced identity (500), all of deflating, the tail of 267 | 7.2e-16 | 1.0e-14 |
| RR_CAP = 1000 | every well-separated group (also the tail of 149, width 69 eps) | 2.3e-15 | 1.2e-15 |
| the D&C, same T | | 3.4e-15 | 1.3e-14 |

- Without rotation the residuals grow with the width, as expected (the
  vectors are any orthonormal basis of the group's subspace): at
  64 eps ||B|| they reach the D&C's level, no longer below it.
- With the rotation up to a cap, every residual is below the D&C's
  (worst 1.2e-15) and every pair too (worst 2.3e-15: the QR in double
  precision of the reduced identity's 500 vectors). The 212-bit path
  is left with the groups whose neighbours are too close for the block
  iteration (clustered, glued, all scales) and the graded chains: of
  the 500 vectors, 140 for "clustered" (28 %), 84 for geometric 1e16
  (17 %), 81 for all scales (16 %), 14 for glued (3 %), none for the
  reduced identity, degenerate, deflating, cluster 1e-14 and the tails.
- Above the cap (at production size the reduced identity is a group of
  n), a narrow group can still go without rotation (residual about its
  width); a wide one goes to 212 bits.

Hence the order of the paths for a group (well separated: rho <= 1e-3):
block with rotation up to the cap; block without rotation if narrow;
otherwise each vector in 212 bits. To decide: the cap (memory c^2 per
process holding the group, e.g. 1000: 8 MB) and NARROW (16 eps keeps
residuals near 4e-15).

**Step 1d: a cheaper 212-bit path (lever b)** *(done; prototype)*.
Four switches in `layers.py` (`test_b37.py --stop-gap --narrowing X
--isolation 106 --refine`; the defaults keep 1b):
- b1 `STOP_GAP`: stop at ||T z - rho z|| <= 2^-58 x the distance to the
  neighbours (an angle of about 3.5e-18 to the eigenvector, enough for
  pairs of 1e-16), instead of 2^-205 ||B|| for every vector;
- b2 `NARROWING`: isolation narrows each interval to 1/2 of its
  distance to the others instead of 1/100;
- b3 `ISOLATION_BITS = 106`: the counts of the isolation in
  double-double; neighbours closer than 2^-88 ||B|| (where 106-bit
  counts are not safe) are isolated again with counts in 212 bits;
- b4 `REFINE`: residual inverse iteration (Neumaier)
  x := x - M^-1 (T x - rho x), with M = T - sigma I factorised and
  solved in double-double and only T x, rho and the residual in 212
  bits. The shift is fixed: the midpoint of the interval after
  narrowing it with 106-bit counts to 2^-20 x its distance to the
  others. The first step is plain inverse iteration, then each step
  contracts by about (|lambda - sigma| + c u_dd ||B||) / distance, and
  the residual in 212 bits keeps the fixed point exact. Vectors closer
  than 2^-80 ||B|| to a neighbour (where the u_dd term no longer
  contracts) keep 1b's quad-double path.

The new columns of `test_b37.py` count per vector in 212 bits the counts
(c212, c106), factorisations (f212; f106 and solves s106) and products
(p212), and turn them into ns per row with Kon's g++ kernels of 1a:
count 1385 / 125 (212 / 106 bits), factorisation + solve + product 2670
(212), factorisation 129 and solve 94 (106), product with the residual
in 212 bits 760 (459 measured for T z and the dot products, about 300
*estimated* for the vector updates). As in 1c, `RR_CAP = 0` so that
every group not narrow goes to the 212-bit path.

Each switch alone, and all four (ns per row and vector, on two kinds,
n = 200; accuracy unchanged in every line):

| switches | reduced degenerate | clustered |
|---|---|---|
| none (1b) | 23200 | 25300 |
| b1 | 20700 | 23000 |
| b2 | 18400 | 20600 |
| b3 | 12000 | 12200 |
| b4 | 20800 | 22500 |
| b1 + b4 | 17400 | 19600 |
| all four | 6300 | 6500 |

All four on every set of 1b (worst over each set; D&C in brackets):

| set | worst pair | worst residual | ns per row and vector |
|---|---|---|---|
| the 23 kinds, n = 200 | 5.9e-16 (2.5e-15) | 6.3e-16 (9.2e-15) | 6200 to 6500 |
| the 23 kinds, n = 500 | 8.6e-16 (3.4e-15) | 1.0e-15 (2.1e-14) | 6200 to 6400 |
| production-like and Wilkinson, n = 21 .. 300 | 4.0e-16 (1.6e-15) | 3.5e-16 (1.3e-14) | 5700 to 6300 |
| Wilkinson with the safety net forced | 8.0e-17 (1.5e-15) | 1.6e-16 (2.3e-15) | net as in 1b |

The worst pairs and residuals are those of 1b, to two digits. Per
vector: 22 to 24 counts in 106 bits (the isolation, the narrowing to
1/2 and the narrowing to 2^-20 before the factorisation), one
factorisation and 3 solves in 106 bits, 4 products in 212 bits, no
212-bit count or factorisation (except neighbours closer than
2^-88 ||B||, which are rare: none outside the forced Wilkinson cases).
The time goes about half to the counts (2800 ns) and half to the
products (3000 ns, of which the estimated part is 1200). The narrowing
before the factorisation is at its optimum: 2^-10 or 2^-30 instead of
2^-20 cost 6700 to 6950 ns (fewer counts and more steps, or the
reverse).

Two faults of the first version of b4, found by these runs:
- *A shift that followed the Rayleigh quotient* (as in 1b's
  quad-double path, and refactorised only when it changed): with the
  wide intervals of b2 the shift could settle nearer to a neighbour
  than to its eigenvalue, and with all four switches 31 of the 500
  vectors of "clustered" did not converge (pairs up to 1.0; also
  degenerate, rank 1 and 5, geometric 1e16, the tails, the forced
  Wilkinson). Fix: the fixed shift above. With it every vector
  converges in 3 steps.
- *The Rayleigh shift may leave the interval by its width* (1b's
  rule): with intervals as wide as half the distance, that reaches a
  neighbour. Fix, also in 1b's path: at most a quarter of the distance
  to the neighbours (`safeguard()`).
(And `gmpy2.local_context` is deprecated; replaced by `gmpy2.context`.)

Cost, scaled from 1b (every vector in 212 bits, the worst inputs): 23700
becomes about 6300 ns per row and vector, i.e. about 80 s instead of
297 s at n = 10000 on 8 cores (the D&C: 14.6 s), and about 18 minutes
instead of 68 at n = 575000 on 1920 cores. With 1c's cap the 212-bit
path keeps at most 28 % of the vectors on our kinds (clustered), which
would be about 22 s at n = 10000 *(an estimate: the other paths and the
groups at that size are not measured)*.

Reading:
1. Lever (b) costs no accuracy and cuts the 212-bit path by a factor
   of 3.6; the biggest single part is b3 (counts in 106 bits), but only
   all four together remove every 212-bit count and factorisation.
2. With (a) and (b) together, inputs that need quad-double at all are
   within a small factor of the D&C at n = 10000 (estimate above), and
   well below it at production size.
3. What is left is half counts, half products in 212 bits; the products
   are the part not yet measured in C++ (the vector updates).

Kon's decisions: all four switches of lever (b) (they act on different
parts: b3 makes the counts cheap, which b4's narrowing relies on, b2
needs fewer of them, b4 removes the 212-bit factorisations and solves,
and b1 cuts b4's steps from 7 to 3; each one alone saves 10 to 50 %,
together 72 %); 1c's cap 1000 and NARROW 16 eps; and the step of
residual inverse iteration measured in C++ instead of estimated.

**The step measured in C++** (`bench/bench_kernels.cpp`, kernels
`refinementA/B/C`; quad-double as in 1a). One step is three passes over
x around the solve in double-double: A (x := c x with the previous
step's scaling, T x with T's doubles times quad-double, x^T T x and
x^T x), B (r = T x - rho x, rounded to double-double for the solve;
||r||^2 in double) and C (x := x - delta; ||x||^2 in double). A check
runs the iteration on the middle eigenvalue of a random T (shift to
2^-95 ||T|| by double-double counts, random start): the residual falls
by about 27 orders per step, to 2e-66 ||T|| at the third step (n = 2000
and 500000). In the cloud container (g++, one thread; Kon's machine to
come), ns per row:

| pass | n = 2000 | n = 500000 |
|---|---|---|
| A | 500 | 458 |
| B | 87 | 74 |
| C | 28 | 36 |
| A + B + C | 615 | 568 |

So the product with the residual costs about 570 to 615 ns, not the
760 estimated (the vector updates B and C about 110, not 300; A is
1a's rayleigh). The program prints the 212-bit path of 1d with the
prototype's counts (22.5 counts, one factorisation and 3 solves in
double-double, 4 passes A + B, 3 passes C): 5800 ns per row and vector
in the container, against 6300 with the estimate.

Kon's runs (Varuna, one thread, n = 2000 / 500000):

| | g++ | icpx |
|---|---|---|
| A | 483 / 440 | 415 / 365 |
| B | 81 / 71 | 72 / 67 |
| C | 26 / 34 | 25 / 27 |
| A + B + C | 590 / 545 | 512 / 459 |
| 212-bit path of 1d, ns per row and vector | 5387 | 4622 |
| the same, n = 10000 on 8 cores | 67 s | 58 s |
| the same, n = 575000 on 1920 cores | 15 min | 13 min |
| every vector in quad-double (1a's model) | 12608 | 12237 |
| double-double, batched counts (no groups) | 901 | 672 |

The check converges in both builds (2e-66 at the third step). Against
the D&C (14.6 s measured at n = 10000; 2.8 to 5.5 hours at
n = 575000): if *every* vector took the 212-bit path, 4 to 4.6 times
the D&C at n = 10000 and 11 to 25 times less at production size. With
1c's cap at most 28 % of the vectors of our kinds take it (an
estimate, as above: about 16 to 19 s at n = 10000).

*On "212 bits".* A quad-double is the unevaluated sum of four doubles;
each has a 53-bit significand, so it carries 4 x 53 = 212 bits of
significand (and a double's exponent range); the other 44 of its 256
bits are the four signs and exponents. Likewise a double-double has
106 bits. The QD library's accurate operations are correct to about
2^-209 (its eps), double-double's to about 2^-104, so MPFR at 212 and
106 bits is slightly optimistic; the thresholds used have margin:
GAP_QD = 2^-152 ||B||, LIMIT_106 = 2^-88, REFINE_GAP = 2^-80.

**Step 1e: larger n, and inputs built against the safety net**
*(done; Q24 decided)*. The configuration
agreed after 1d (`test_b37.py --cap 1000 --narrow 16 --stop-gap
--narrowing 0.5 --isolation 106 --refine`); the ns column now uses
Kon's Varuna kernels (g++), and the column 212v gives the share of the
vectors that took the 212-bit path.

*The 23 kinds at n = 1000.* Worst pair 3.1e-15 (D&C 6.4e-15), worst
residual 1.4e-15 (D&C 3.6e-14). The 212-bit path takes the same shares
as at n = 500: clustered 27 %, geometric 1e16 and all scales 18 %,
glued 1 %, all others 0 (their groups go to the block path with
rotation, up to the reduced identity's group of 1000); per vector
22.4 to 23.8 counts in 106 bits, one factorisation and 3 solves: about
5400 to 5550 ns per row and vector, as at n = 200 and 500. One thing
grows with the group: the block path's pairs (QR in double precision)
reach 3.1e-15 for the reduced identity's 1000 vectors (D&C 9.2e-16),
2.5e-15 for degenerate (1.4e-15), 2.0e-15 for deflating (1.1e-15): still
well below 1e-14; a second QR pass would bring them to about eps if
wanted.

*Inputs built against the safety net* (`adversary.py`,
`test_b37.py --adversary`). Wilkinson's W+ repeated: the diagonal rises
and falls between 0 and m, k times, couplings 1. Each peak holds
localised eigenvectors; neighbouring peaks see each other only through
a valley, about 1 / (m!)^2, so each level of the peaks is a cluster of
k eigenvalues closer than any fixed precision. With alternating valleys
(raised bottoms) the peaks pair up and a level splits into two bands.

| T | n | configuration | groups in 212 bits / net (largest) | worst pair | worst residual |
|---|---|---|---|---|---|
| sawtooth, m = 30, k = 8 | 481 | 1e | 10 (8) / 2 (2) | 1.0e-15 | 1.8e-16 |
| the same | 481 | forced (cap 0, narrow 0) | 62 (16) / 41 (8) | 7.8e-16 | 1.5e-16 |
| dimerised, 24 peaks | 1073 | 1e | 11 (24) / 2 (2) | 1.3e-15 | 2.1e-16 |
| the same | 1073 | forced | 73 (48) / 37 (12) | **1.0** | 1.4e-16 |

(D&C: pairs 1.3e-15 and 1.9e-15.) "Forced" sends every group to the
212-bit path, as a group above the cap would at large n (a sawtooth of
k > 1000 peaks). Costs: the vectors closer than 2^-80 ||B|| to a
neighbour take 1b's quad-double path, about 28000 to 39000 ns per row
and vector, against 5400 for the 1d path.

The failure (dimerised, forced): the top level has two bands of 12,
gaps 1.5e-45 to 6.3e-45 inside a band (the grouping gap of quad-double
is 5.6e-45 here), 4.3e-44 between them. The bands break into sub-nets
and single intervals that alternate at distances near the grouping gap;
a sub-net's width (up to about 5e-44) is then larger than its distance
to its neighbours. The safety net places its one shift 4 widths below
its sub-group, i.e. nearer to the neighbours below than to the sub-group
itself, and its block converges to the neighbours' vectors: two vectors
equal (pair 1.0), residuals still 1e-16. The same weakness as Q23's
rule 2 addresses for B3.5's groups, one level down: the net assumes its
sub-group is far from the rest compared with its width, and the merge
by distance alone does not ensure that. A quick experiment that merged
only adjacent sub-nets (not the singles between them) did not help
(pair 0.75). Options: Q24.

*Q24 decided: (a) and (c)*, in `layers.py`:
- `with_margins()`: after the isolation, each sub-group of the net must
  satisfy B3.5's damping condition against the intervals next to it,
  rho = (delta + width) / (gap - delta) <= 1e-3 with the net's shift
  distance delta = max(4 width, 16 u_qd ||B||) (the lower neighbour
  against the shift, the upper one beyond the sub-group); otherwise it
  absorbs its nearer neighbour (a single or another sub-group) and looks
  again. At the ends of the group the neighbours are rule 1's, at least
  64 eps ||B|| away.
- `net_group()`: as many steps as rho needs (rho^steps <= 2^-60, at least
  2), and `NET_BLOCK`: blocks of that many vectors, each orthogonalised
  in every step against the blocks before it (memory B n per process in
  the library).
- `CHECK_NETS` (c): the largest |z^T y| of a net's vector z and any other
  vector y of its group, printed by `test_b37.py` as "check".

| T | configuration | nets (largest) | absorbed | worst pair | check |
|---|---|---|---|---|---|
| sawtooth, m = 30, k = 8 | forced | 41 (8) | 0 | 7.8e-16 | 7.8e-16 |
| dimerised, 24 peaks | forced | 34 (24: the two bands) | 13 | **1.1e-15** | 8.9e-16 |
| the same two | forced, nets in blocks of 4 | as above | as above | 7.8e-16, 1.1e-15 | 1.1e-15, 8.9e-16 |
| the same two | 1e | 2 (2) | 0 | 1.0e-15, 1.3e-15 | 2.2e-16, 4.4e-16 |
| Wilkinson 51, 101 (extra) | forced | 2 (2), 27 (2) | 0 | 1.3e-16, 1.3e-16 | 2.2e-16, 6.7e-16 |

(D&C: 1.3e-15 and 1.9e-15 on the two built inputs.) Every net needed 2
steps (rho far below 1e-3 once the margin holds). Nothing else changes:
the 23 kinds at n = 200 with the 1e configuration give worst pair
1.6e-15, residual 9.9e-16; the extras as before.

Open point of (a): the absorption stops at the ends of the group. If a
net grew to the whole group and to a width of several eps ||B||, rule
1's gap would no longer damp enough (rho >= 1 at about 6 eps ||B||;
the prototype raises an error there, steps grow as rho nears 1). Not
seen, and hard to reach: such a group is then the double-precision
block path's case (B3.5/1c, with its cap), which the paths try first.
To be settled with the library's net (S11).

*The 23 kinds at n = 2000* (Kon's run on Varuna, same configuration).
Worst pair 2.9e-15 (reduced degenerate; the D&C's worst 1.1e-14, reduced
pairs 1e-12), worst residual 1.6e-15 (the D&C's 1.1e-14, geometric 1e16).

| kind | 212v | group / path | ns per row and vector | pair (D&C) |
|---|---|---|---|---|
| reduced identity | 99 % | one group of 1988, above the cap: 212 bits | 5396 | 7.0e-16 (1.1e-15) |
| clustered | 29 % | 42 groups, up to 178 | 5408 | 1.3e-16 (1.7e-15) |
| geometric 1e16 | 20 % | one group of 402 (not well separated) | 5296 | 8.1e-16 (5.8e-15) |
| all scales | 19 % | 159 groups, up to 7 | 5600 | 1.1e-15 (4.1e-15) |
| glued | 2 % | 6 groups, up to 18 | 5363 | 1.8e-15 (4.0e-15) |
| degenerate | 0 | 3 groups of 667: block path | | 2.9e-15 (1.3e-15) |
| deflating | 0 | 22 groups, up to 361: block path | | 2.1e-15 (1.1e-15) |

- Nothing per vector grows with n: 21.7 to 24.2 counts in 106 bits, one
  factorisation and 3 solves, no count or factorisation in 212 bits (no
  vector closer than 2^-80 ||B|| to a neighbour, no net) at n = 200, 500,
  1000, 2000. The shares of the 212-bit path stay those of n = 500 and
  1000 (27 to 29 %, 18 to 20 %).
- What changes is the cap: from n = 1001 on, the reduced identity's group
  goes to the 212-bit path (99 % of its vectors), as every group larger
  than 1000 and wider than 16 eps ||B|| will. That is the worst case of
  1d's estimate (every vector in 212 bits; on Varuna 58 to 67 s at
  n = 10000, 4 to 4.6 times the D&C; 13 to 15 minutes at n = 575000, 11
  to 25 times less than the D&C). Its pairs are better than the block
  path's (7.0e-16 against 3.1e-15 at n = 1000).
- The block path's pairs grow with the group (2.9e-15 for 667 vectors,
  2.1e-15 for 361); a second QR pass would bring them to about eps.

**Outcome of B3.7** *(agreed, Kon)*. The design for groups, replacing rule
2 (Q23):
1. Splitting at couplings <= eps ||B|| (block-relative thresholds).
2. Per block: bisection in double precision (batched counts), grouping
   by rule 1 alone (64 eps ||B||).
3. Separated eigenvalues: B3.4's double-double path.
4. A group well separated (B3.5's rho <= 1e-3): up to RR_CAP = 1000
   vectors B3.5's block iteration with Rayleigh-Ritz (memory c^2: 8 MB);
   larger but narrow (<= 16 eps ||B||) the same without rotation.
5. Every other group vector by vector in 212 bits (1d): isolation with
   counts in 106 bits (212 below 2^-88 ||B||), intervals narrowed to 1/2
   of their distance; vectors farther than 2^-80 ||B|| from their
   neighbours by residual inverse iteration (double-double factorisation,
   quad-double residual), closer ones by Rayleigh quotient iteration in
   quad-double (1b); stop at an angle of 2^-58 to the eigenvector.
6. Safety net for neighbours closer than 1.75e-46 ||B||: with margins
   (Q24 (a)), in blocks of B vectors (memory B n), its vectors checked
   in debug builds (Q24 (c)).

Against the requirements: memory independent of the input (Z, the cap's
c^2, the net's B n, a few vectors of n); accuracy better than the D&C's
on every input we have (the worst pair 2.9e-15, the block path's), with
no failure path seen; time: the worst case, every vector in 212 bits, 4
to 4.6 times the D&C at n = 10000 and 11 to 25 times faster at
production size. So at small n the D&C stays the faster choice where it
fits in memory (L1's option; perhaps chosen automatically from n and the
memory: 1b's lever (c)).

Open, to be settled in the library's steps: the net's margin at the ends
of a group (step 1e, Q24); a second QR pass in the block path (optional);
the automatic choice between the D&C and route P.

**Closed** (Kon): the results are solid; the library follows this
outcome, 6.4 revised (S5 onwards).

### 6.4 Route P in the library: design (step B4). **Agreed in outline** (Q16 to Q20)

Kon's decision (Q16): go. This section lays out the implementation.
Decisions are numbered L1, L2, ...; L1 and L4 and the order of the
steps are agreed (Q17 to Q20), the others are **Proposed** and are
agreed or changed when their step starts. Names of classes and options
are suggestions.

**Revised after B3.7** (Q23 resolved): 6.4.1, L7, L8 and L12 are
rewritten, L13 to L17 are new (all *Proposed*), and the steps from S5 on
are planned anew (6.4.5); S0 to S4 are done and unchanged, except that
S5 takes rule 2 out of S4's grouping.

Not checked against the code while writing (the computer was not
reachable): details of the existing interfaces (`MPI::` wrappers,
`LocalLayout`, the conventions of PORT's D11) are from the earlier
reading and are verified when each step starts.

#### 6.4.1 What is built

A new stage with the interface of `DivideAndConquer`: input d and e
(the diagonal and the two subdiagonals of T, as the reduction leaves
them), output w (ascending) and Z_T in the element-cyclic layout, in
the memory of Z. Inside, the layers of B3.7's outcome:

1. splitting: T falls apart where all couplings across a cut are at
   most eps ||T|| (L13); each block is solved on its own, with its own
   ||B||;
2. per block: eigenvalues by bisection in double precision, a
   certified bracket per index (S3); grouping by rule 1 alone,
   64 eps ||B|| (L12);
3. separated eigenvalues: starting vector by inverse iteration in
   double precision, two Rayleigh quotient steps in double-double
   (B3.4);
4. groups that are well separated and fit on one process: block
   inverse iteration with one shift, QR in double precision,
   Rayleigh-Ritz (B3.5; L7, L8), the "block path";
5. every other group vector by vector in 212 bits (`QuadDouble`, L14):
   isolation with double-double counts, residual inverse iteration, the
   "212-bit path" (L15);
6. the safety net, for neighbours closer than quad-double can separate
   (L16).

Paths 4 and 5 lead to the same accuracy. Path 5 takes any group, with a
few vectors of memory per thread and its work spread over the processes
like that of the separated eigenvalues; path 4 is the cheaper one where
it applies.

#### 6.4.2 Decisions

**L1. A second stage beside the D&C, chosen by an option. Agreed**
(Q17). `PentaSolver::Options::eigensolver` = `DivideAndConquer`
(default) or `InverseIteration`. *Named in S11* (Kon): the option is
`Options::pentaEigensolver` (`PentaEigensolver::DivideAndConquer` or
`InverseIteration`) and the stage time `Timings::pentaEigenproblem` (was
`divideAndConquer`): "eigensolver" is the whole library, this stage
solves the subproblem of the pentadiagonal T. Its parts are public too,
`Timings::inverseIteration` (Kon). *Renamed after S11* (Kon): the method
is `BisectAndInvIter`, "B&II" (bisection and inverse iteration, the
pair of LAPACK's dstebz and dstein; Rayleigh-Ritz, considered, is only
the block path's projection), beside `DivideAndConquer`, "D&C": the enum
value, the class and its files (`src/BisectAndInvIter.hpp/.cpp`, the test
`test_bisect_and_inv_iter`), `BisectAndInvIterTimings` and
`Timings::bisectAndInvIter`, the log lines ("B&II"), the benchmark's
`--penta-eigensolver dc|bii` and `bii_*` fields. Earlier entries keep the
old names. *Renamed after S13* (Kon, 2026-12-21): the short name "B&II"
became "BI2" (B I I = B I², named like MR³ for MRRR; easier to say aloud),
in the code, the log lines, the benchmark (`bi2`, `bi2_*`, `--bi2-round-mib`),
the CTest names and throughout this document, earlier entries included,
except this one and the S11 rename's; logs from before say B&II and bii
(the scripts in `prototype/bench` read both). The D&C stays as it is: it is the
reference for the new stage in the tests, and the default until the
new stage has run at scale. Whether it is removed later, or kept for
small n, is decided after step S13. *Changed (Q36)*: BI2 becomes the
default in S13a, without an automatic choice; the D&C stays an option. The class of the new stage is
`InverseIteration`.

**L2. Half-bandwidth 2, fixed.** The kernels are written for the
pentadiagonal T (`kHalfBandwidth` = 2, as the other stages). A wider
band (5.2.4, N6) is a later project; the kernels are small enough to
be generalised then.

**L3. The number type.** *(implemented in S1)* `DoubleDouble` is a small header in `src/`
(two doubles, the operations of `prototype/dd.py`, products with
`std::fma`). The kernels are templates over `Real`, instantiated for
`double` and `DoubleDouble`. `__float128` is not used by the library;
a test may use it as a check where the compiler has it. The library's
floating-point model (PORT, D18: never reassociate) is exactly what the
type needs; the library checks at start-up, as the benchmark does,
that the arithmetic is intact (one sum, one quotient).

**L4. Two implementations of each kernel: plain first, batched
second. Agreed** (Q18). The plain one handles one shift at a time and
reads like `bench_kernels.cpp`; with it the whole stage is built and
tested (steps S2 to S8). The batched one handles W shifts at once
(every statement a loop over the shifts, as `countBatch`); it is added
afterwards as an optimisation, kernel by kernel, each measured (O3)
and tested to give the plain kernel's bits. The plain kernels stay as
the readable definition of the arithmetic.

**L5. Every process decides from the same numbers.** The brackets of
all n eigenvalues are gathered on all processes (2n doubles) before
the grouping, so `find_groups` gives the same groups everywhere. This
is the property of 5.1, P7, by construction; the stage has no other
place where processes decide from floating-point values of their own.

**L6. Who computes which vector.** Column j of Z lies in grid column
j mod cols. Vector j is computed by the process in that grid column
whose grid row is (j div cols) mod rows: every process computes about
n / p vectors, each of them whole (n entries), keeps its own rows and
sends the others to the processes of its grid column. So all
communication of the stage is inside the grid columns. The vectors
travel in rounds of a fixed batch (64 vectors, to be tuned): all
processes of a grid column exchange one batch each in one collective.
Buffers: batch x n doubles to send and as much to receive, 0.6 GiB per
process at n = 575000.
- *Revised after S11* (Q31): no ownership by column any more; the items
  are dealt in balanced rounds (assign()), the isolations round-robin.
- *Revised in S12c* (Q32): the isolations in contiguous ranges of the
  212-bit positions, one per process, with a memo of counts per thread.
- *Revised in S10a* (Q29): a group of the block path and a sub-group of
  the net are computed by the owner of their first position's column, and
  their columns lie in several grid columns, so the exchange of a round is
  one alltoallv over the whole grid (the data is still Z once). Only a
  vector's block rows travel. Every process knows every process's items,
  so the counts of a round are computed, not exchanged. Buffers: the
  round's vectors, the packed send buffer and the receive buffer, about
  max(batch, largest item) x n doubles each (0.9 GiB at n = 575000; the
  round's vectors could be packed directly later).

**L7. A group goes to the block path or to the 212-bit path.
Revised after B3.7. Agreed** (Q25). A rule-1 group of c vectors takes the
block path if it is well separated (B3.5's rho <= `kBlockRho` = 1e-3)
and small: c <= `kBlockPathCap` = 128 (Q28; was `kRotationCap` = 1000, B3.7 1c) and its n x c array
fits a budget per process (Q27: `kBlockBudget` = 512 MiB, i.e.
c <= 116 at n = 575000). The process that owns its first index
computes all its vectors, orthonormalises them with LAPACK and scatters
them like any others. Every other group takes the 212-bit path (L15),
whose vectors are owned and computed one by one like separated ones
(L6).
- *Dropped*: the old second half of L7, large groups orthonormalised in
  place in Z by a blocked Gram-Schmidt (the old S11). The 212-bit path
  takes them with less memory and no communication of its own, at the
  cost B3.7 measured: in the worst case (every vector in 212 bits) 13 to
  15 minutes at n = 575000 on 1920 cores, against 2.8 to 5.5 hours for
  the D&C; 4 to 4.6 times the D&C at n = 10000, where the D&C fits in
  memory and stays the choice (L1).
- *Alternative*: keep the in-Z path for large narrow groups (cheaper at
  small n), at the price of the old S11's blocked Gram-Schmidt and its
  communication.

**L8. Rayleigh-Ritz on every group of the block path. Revised after
B3.7. Agreed** (Q25). The block path only takes groups of at most 1000
vectors (L7), so the rotation is a c x c problem for LAPACK on one
process; with it every residual on the block path is at rounding level
(B3.7 1c: 1.2e-15). B3.7 1c's block path without rotation for narrow
groups (`NARROW` = 16 eps ||B||) only mattered for groups above the cap,
which go to the 212-bit path now, so it is not built. The block path's
pairs grow with c (2.9e-15 for 667 vectors at n = 2000); a second pass
of the QR would bring them to about eps (open point, 6.4.6).

**L9. No stored multipliers for single vectors.** A Rayleigh quotient
step factorises T - mu I afresh, so the row operations are applied to
the right-hand side during the elimination, and only the pivotal rows
(5 numbers per row) are kept for the back substitution. For a group
(one shift, many right-hand sides) the full factors of the one shift
are kept. Workspace per thread: 5 x 16 bytes x n per shift in work,
i.e. 46 MiB at n = 575000, times the width of a batch.

**L10. Starting vectors are a function of the index.** The random
starting vector of eigenvector j (and of a group's vector j) comes
from the hash of the test-matrix generator (SplitMix64 of j and the
row). Together with L5 and L6 this makes the result of the separated
eigenvalues independent of the numbers of processes and threads, bit
for bit, which the D&C never was (PORT, D27). A test checks it by
digests over the grids.

**L11. No scaling of T.** All thresholds are relative to |T| (the
Gershgorin bound, as in the prototype); T = 0 gives w = 0 and Z = I.
The D&C's scaling of T is not needed.

**L12. Thresholds as named constants with their reasons. Agreed** (Q22);
**revised after B3.7** *(Proposed)*. `kGroupGap` = 64 (units of
eps ||B||): from the bound of 6.2.2, eps_dd ||B|| C / gap, with a factor
of about 100 for the constant C of the band solve. `kGroupSeparation`
(rule 2) is removed with rule 2 (Q23). New, from B3.7:

| constant | value | reason |
|---|---|---|
| `kBlockRho` | 1e-3 | B3.5's damping per step of the block iteration; at most 7 steps |
| `kBlockPathCap` | 128 | the largest group of the block path: above, its Gram-Schmidt in double-double makes it dearer than the 212-bit path (Q28; was `kRotationCap` = 1000, 1c) |
| `kIsolationLimit` | 2^-88 ||B|| | neighbours closer are isolated again with quad-double counts (1d) |
| `kRefineGap` | 2^-80 ||B|| | vectors closer to a neighbour take quad-double Rayleigh quotient iteration (1d) |
| `kRefineNarrowing` | 2^-20 | the shift of residual inverse iteration: its interval narrowed to this times its distance (1d, the optimum) |
| `kStopAngle` | 2^-58 | stop at a residual of this times the distance: an angle of 3.5e-18 (1d) |
| `kNetGap` | 64 eps u_dd ||B|| = 1.75e-46 ||B|| | quad-double's grouping gap: closer neighbours form a sub-group of the safety net (1b) |
| `kMaxSteps` | 10 | steps of a vector in 212 bits; 3 were needed (1b, 1d) |

They are checked on the library's own T in S8, S11 and S13 before they
are called settled.

**L13. Splitting first. New. Agreed** (Q25; was open point 2). T is cut
between rows i and i + 1 where e_i, f_i and f_{i-1} are all at most
eps ||T|| (as `layers.py`); the couplings dropped change T by at most
about 2 eps ||T||. Each block is a T of its own (thresholds relative to
its ||B||), its eigenvalues are merged with the others' in ascending
order at the end, and its vectors are zero outside its rows. Not only an
optimisation: without it a T with exactly decoupled parts (identity,
exact zeros, "30 in [1,2], 270 exact zeros") would put equal eigenvalues
into one group of the 212-bit path and its safety net. All processes
split the same T the same way (L5).

**L14. `QuadDouble`. New. Agreed** (Q25; the licence: Kon checks). A header `src/QuadDouble.hpp`
like `DoubleDouble` (L3): four doubles, the *accurate* operations of the
QD library of Hida, Li and Bailey (ieee_add, accurate_mul,
accurate_div, the renormalisations) as transcribed in
`prototype/bench/bench_kernels.cpp` (B3.7 1a); not QD's default "sloppy"
addition, which has no error bound under cancellation, on which counts
and solves depend. Exact products by `std::fma` or Veltkamp's splitting,
as `DoubleDouble`. The kernels' templates are instantiated for it. QD's
licence (BSD-style, LBNL) asks to keep its notice in the transcription;
to be checked for the upstream contribution (6.4.6).

**L15. The 212-bit path. New. Agreed** (Q25). For the indices of a
group (B3.7 1d, with one change for L10):
1. *Isolation, per index.* Each index i is bisected on its own from its
   bracket with double-double counts, keeping count(lo) <= i <
   count(hi), until it is alone (count(lo) = i, count(hi) = i + 1) and
   its interval is at most half its distance to the neighbouring
   intervals; below `kIsolationLimit` ||B|| with quad-double counts,
   down to `kNetGap` ||B|| / 4. The prototype bisected a group with a
   shared tree; per index, every interval is a function of T and i
   alone (L10), at the price of about log2(c) more counts per vector
   (to be measured in S8). "Half the distance to the neighbouring
   intervals" needs the neighbours' intervals: the indices are done in
   rounds, each followed by a gather (L5), until every interval meets
   it.
2. *The same decisions everywhere.* From the gathered intervals every
   process derives the same distances, the same sub-groups of the safety
   net and their margins (L16).
3. *Each vector by its owner* (L6): its interval narrowed with
   double-double counts to `kRefineNarrowing` times its distance, T -
   sigma I factorised once in double-double at the midpoint, then
   x := x - M^-1 (T x - rho x) with T x, rho and the residual in
   quad-double, until ||T x - rho x|| <= `kStopAngle` times the distance
   (at most `kMaxSteps`). Vectors closer than `kRefineGap` ||B|| to a
   neighbour take B3.7 1b's Rayleigh quotient iteration in quad-double
   instead.

Cost (B3.7 1d, Varuna, g++ / icpx): about 5400 / 4600 ns per row and
vector. Memory per thread: the factors in double-double and x, T x
(quad-double) and the right-hand side (double-double): about 200 bytes
per row, 110 MiB at n = 575000.

**L16. The safety net. New** *(Proposed; (a) and (c) agreed in Q24)*. Indices whose isolation
ends together at `kNetGap` ||B|| / 4, and neighbours within `kNetGap` ||B||
(judged by distance, not by whether the counts split them), form a
sub-group; each sub-group must keep a margin, rho <= `kBlockRho` against
the intervals next to it, or absorbs its nearer neighbour and looks
again (Q24 (a)). The owner of its first index computes it: one shift
below it, block inverse iteration in quad-double, as many steps as rho
needs, in blocks of B vectors (proposed B = 8: memory 8 n quad-doubles),
each block orthogonalised twice in every step against the blocks before
it; then the vectors are scattered like a group's. Debug builds check
each sub-group's vectors against the rest of its group (Q24 (c)).

**L17. The order of the vectors.** w ascending over all blocks; vectors
of equal eigenvalues (from different blocks, or within a sub-group of
the net) in the order of their block and index. Every process sorts the
same gathered numbers (L5).
- *How* (Q29, S10): a vector's column is fixed before it is computed,
  as the rank of its bracket's midpoint (ties by position; S10a), since
  ownership (L6) is by column and buffering the vectors until all
  eigenvalues are known would double Z's memory. Within a block that is
  already the final order; eigenvalues of different blocks within a few
  eps ||T|| can come out the other way, and S10b moves those columns
  (within grid rows) after w is gathered, so that w ascends as the D&C's.
  Not rare, as first thought: where many blocks have eigenvalues within a
  few eps ||T|| (deflating, reduced rank 1), most columns move, in long
  cycles; S10b's moves are therefore taken in bounded rounds.

#### 6.4.3 Memory and time at n = 575000 (p = 256, e.g. 8 threads)

Per process: A and Z 2 x 9.6 GiB; exchange buffers 0.6 GiB (0.9 GiB
with the three buffers of S10a, L6); work of
the threads 8 x 46 MiB x batch width 8 = 2.9 GiB for the separated
eigenvalues, or 8 x 110 MiB for the 212-bit path (L15); a group of the
block path up to the budget, 0.6 GiB (L7); the safety net 8 n
quad-doubles, 0.15 GiB (L16), and the vectors of a sub-group on its
owner (S10a; Q30: unbounded, the one part that depends on the input);
brackets and T a few MiB. About 23 GiB in
any case, against 30 GiB available per process (7.5 TiB / 256) and about
41 GiB with the D&C. Nothing depends on the input but which of these is
in use. Time of the stage by the model of B3.6: 2 to 4 minutes without
groups; with every vector in 212 bits (the worst case, B3.7 1d with
Kon's kernels) 13 to 15 minutes; the D&C 2.8 to 5.5 hours.

#### 6.4.4 Tests

The new stage is tested like the stages of 5.1, P4, and needs the same
tools, so three steps of A0.1 come first (S0).

- `DoubleDouble`: exact identities, random operands against
  `__float128` where available and against the error bounds otherwise.
- Kernels: the count against the eigenvalues of LAPACK's band solver
  at shifts between them; the solve against `dgbtrf` / `dgbtrs`
  (residuals in double-double); batched against plain, bit for bit.
- Bisection: every bracket contains its eigenvalue of LAPACK's and is
  at most 2 eps |T| wide; the same brackets for every number of
  processes and threads. (S3: DSYEVD proved less accurate than the
  brackets; the eigenvalue is checked by counts in double-double, and
  LAPACK's loosely, 6.4.7.)
- `find_groups`: on constructed brackets (no group; one tight group;
  a group next to singles at its own width, the glued case; nested
  clusters).
- The stage alone, on T generated directly and T from the reduction:
  the families of 5.1 and of `test_b32.py` (fifteen kinds), with the
  measures of P1 (worst pair, worst residual, w ascending, w against
  LAPACK), on the grids of the lockstep tests and with 1, 2, 3
  threads; the same test runs the D&C, so both stages are held to the
  same tolerances (5.1, P5).
- Reproducibility (L10): digests of Z equal over grids and threads for
  the families without groups.
- `QuadDouble` (L14): as `DoubleDouble`, against exact references
  (operands of few significant bits, whose results are exact in 212
  bits) and a table of known answers generated with MPFR by a prototype
  script; error bounds of the QD paper.
- Splitting (L13): constructed T with exact and with tiny couplings;
  eigenvalues merged in order, vectors zero outside their blocks.
- The 212-bit path and the net (L15, L16): the 23 T, the extras of
  `test_b37.py` and two adversarial T added to `TestBands` (the sawtooth
  and the dimerised W+ of B3.7 1e), with every group forced into the
  212-bit path (an option of the test) and with the paths free; the
  prototype's measures; counts and steps per vector printed; the check
  of Q24 (c) on.
- The whole solver with the option of L1: `test_penta_solver`'s cases.

#### 6.4.5 Steps

Each is one delivery for Kon's review, with its test; Kon runs the
suite and commits. The order is as listed (Q19: S0 first; Q20: the
production run is not urgent, so the batched kernels and fewer counts
(now S12) keep their place after the integration).

| step | content | observable result |
|---|---|---|
| S0 | from A0.1: the measures (A0.1a), the matrix families (A0.1b), the test of an eigensolver for T, applied to the D&C (A0.1e) | the D&C's accuracy baseline per family, with tolerances (A0.1f for this stage) |
| S1 | `DoubleDouble` and its test | error bounds as in B3.3 |
| S2 | plain kernels over `Real`: count, factorise, solve, Rayleigh quotient | agreement with LAPACK's band routines |
| S3 | bisection on one process with threads; then over processes, brackets gathered (L5) | brackets as specified, same for all grids |
| S4 | `find_groups` | the constructed cases |
| S5 | splitting (L13); rule 1 alone: rule 2 taken out of S4's `findGroups`; bisection and grouping per block | the groups of the 23 T at n = 200 equal those of `layers.py` (split, rule 1) |
| S6 | separated eigenvalues on one process (B3.4): starting vector, Rayleigh quotient iteration, w and Z | the families without groups pass the stage test |
| S7 | `QuadDouble` and its test (L14); the kernels of S2 for it | error bounds; the kernels' checks of S2 in 212 bits |
| S8 | the 212-bit path on one process (L15) with the safety net (L16) | every T, the adversarial ones too, passes with all groups forced into it; counts per vector against the prototype's |
| S9 | the block path on one process (L7, L8) and the choice of the path | all families pass on one process with the paths free; the share of each path |
| S10a | distribution: columns by the brackets' midpoints, ownership and exchange in rounds (L6); the isolations gathered (L15); block groups and nets on their owners | all families on all grids, the same bits as on one process with one thread |
| S10b | the order (L17, Q29): w gathered, columns swapped where it does not ascend; digests (L10) | w ascending; digests equal over all grids |
| S11 | integration: the option of L1, timings per part, `benchmark_solver` | Kon's run at n = 10000: time, accuracy and peak memory against the D&C; thresholds on the library's T |
| S12 | batched kernels (L4), then fewer counts (bisection until isolated, Rayleigh quotient steps in double precision, two certifying counts); revised: S12a bisection tree, S12b batched counts, S12c memo of the isolations (Q32) | each measured alone and in S11's run |
| S13 | runs at scale: test queue (one node, n about 100000), then the cluster | time and memory against the model of 6.4.3; decision about the D&C (L1) and an automatic choice |

After S8 every input is right on one process (slow for large groups,
which S9 makes cheap where it can); after S10 the memory goal is reached
for every input. The old S11 (large groups in Z) is no longer needed
(L7). S12 only concerns the time.

#### 6.4.6 Open points

1. *Wide and large groups* (L8): **resolved by B3.7** (Q23): they take
   the 212-bit path, without a Rayleigh-Ritz problem of their size.
2. *Splitting* (P1): **now part of the design** (L13).
3. *The tuning numbers*: exchange batch, width of the kernel batches,
   the budget of the block path (L7), the net's block B (L16); measured
   in S11 and S13.
4. *icpx and `__float128`* (B3.6, again in B3.7 1a): **diagnosed: a
   miscompilation by icpx 2026.2.1 at -O3**, not a fault of the
   benchmark and not of `__float128` arithmetic.
   `prototype/bench/float128_diag.cpp` compares the benchmark's kernels in
   `__float128` with quad-double, step by step, decoding every
   `__float128` from its bits. Conversions, + - * /, the select of the
   interchanges, the elimination, the solve and its solution are all
   right; only the residual check of `measure()` is wrong, at -O3 only.
   Two verbatim copies of that loop in functions of their own differ in
   result with icpx -O3: the one compiled as a scalar loop (forced by
   `#pragma clang loop vectorize(disable)`, and so in `measure()`) is
   wrong from row 3 on, the one that icpx stripmines and vectorises is
   right. The assembly (`make asm`) shows why. icpx implements
   `__float128` by calls that take their operands by address (`__mulq`,
   `__subq`, `__dtoq`, `__qtod`). It peels rows 0 and 1, and in the loop
   from row 2 it carries y[r] to the next iteration as y[r-1], as
   *the address of a stack slot*, 256(%rsp). But at the start of the
   next iteration it stores the new y[r] into that same slot as an
   operand of the diagonal product, before the product e[r-1] y[r-1]
   reads it. So from row 3 on, the term e[r-1] y[r-1] is computed with
   y[r]: the wrong residuals of rows 3 to 7 are exactly
   e[r-1] (y[r-1] - y[r]) to all printed digits (2.325472, 1.221698,
   -1.510118, 1.312892, -0.6133557). The "right" copy has the same
   fault in its fallback for short loops (n <= 65: slot 608(%rsp)), so
   it is wrong there too (predicted, and confirmed by Kon:
   `./float128_diag 50 2000`, rows 3 to 49 wrong at n = 50). Consequences:
   any icpx-compiled `__float128` loop that reuses a value from the
   previous iteration may be wrong; the library does not use the type,
   and the S1 test uses it only as a reference where its own sanity
   check passes. Reproducer for a report to Intel:
   `prototype/bench/icpx_float128_repro.cpp` (one file, no dependencies;
   the loop in three variants against a per-row reference, bit for bit).
   Kon's run: with plain `icpx -O3` all three variants are wrong at
   n = 50 and 2000, each first at row 3, off by exactly
   e[r-1] (y[r-1] - y[r]); with the benchmark's flags the plain loop
   escapes (it is vectorised) and the other two are wrong; with -O0 all
   are right. Kon files it with Intel.
5. *The reduction's memory traffic* (5.2.1) is untouched by all this;
   once route P runs at scale, the wider band (N6) is the next lever
   for the time, and phase 8's small items (5.2.2) follow.
6. *The net's margin at the ends of a group* (B3.7 1e; **decided, Q26**:
   a clear failure for now, a second net perhaps after S13): the absorption
   of Q24 (a) stops there; a sub-group that grew to a whole group of
   several eps ||B|| width would not be damped enough by rule 1's gap
   (the prototype stops with an error; not seen, and such a group meets
   the block path first). To be settled in S8 so that the stage has no
   failure path.
7. *A second QR pass on the block path* (L8): **decided, Q28**:
   Gram-Schmidt in double-double instead (a second QR does not help).
8. *An automatic choice between the D&C and route P* (L1), from n and
   the memory: route P is the faster one only at large n. After S13.
9. *QD's licence* (L14): the notice in `QuadDouble.hpp`, and whether
   upstream accepts it; to be asked before S7 is merged.

#### 6.4.7 Progress

- **S0** *(done)*: the steps A0.1a, A0.1b, A0.1e and A0.1f of section
  5.1; the D&C's accuracy baseline and the tolerances of
  `test_band_eigensolver`.
- **S1** *(done)*: `src/DoubleDouble.hpp` (header only) and
  `tests/test_double_double.cpp` (no MPI; CTest `double_double`).
  - The type as L3 and `prototype/dd.py`: the error-free two-sum,
    quick-two-sum and two-product, then +, -, *, / (also with doubles), a
    square root, abs, comparisons, `toDouble`, `normalised`, and
    `arithmeticIntact()` for the start-up check of L3.
  - The exact product is `std::fma` where the target has a hardware FMA
    (`FP_FAST_FMA`), otherwise Veltkamp's splitting (a library call to
    `fma` without the instruction would be slow); both give the same
    bits (the error of a product is unique), which the test checks on
    20000 operands.
  - Floating-point model: no product inside an expression that
    contraction could fuse differently (the cross term of the
    multiplication in separate statements), so the bits are the same
    with contraction off and on and with and without FMA instructions:
    one checksum of 100000 random operations for `-O2` and for `-O2
    -march=native -ffp-contract=on`. `-ffp-contract=fast` (not a library
    setting) changes bits but not accuracy; `-ffast-math` breaks the
    arithmetic, and `arithmeticIntact()` and the test report it.
  - Errors against a 113-bit reference (`__float128`, 20000 random
    operands), in u_dd = 2^-106, with the test's bounds: sum 2.27 (4),
    difference 1.86 (4), product 3.24 (8), quotient 2.47 (8), with a
    double 1.67, 2.22, 0.50 (4, 8, 8), square root 6.93 (16), sum with
    40 bits of cancellation 0 (4).
  - A mistake of the test's own, found on the way: converting hi + lo to
    the 113-bit type is not always exact (a double-double can span more
    than 113 bits when lo lies far below hi's last bit), which after a
    cancellation looked like an error of 1e10 u_dd. The reference of a
    sum is now (a.hi + b.hi) + (a.lo + b.lo), each pair exact.
  - The reference type must pass a sanity check (1 + 2^-112 > 1, 3 (1/3)
    = 1 within 2^-110) or its comparisons are skipped with a message: the
    `__float128` results of icpx in B3.6 were wrong, and macOS on arm64
    may have no 113-bit type at all; the known-answer checks run
    everywhere.
  - Claude's runs: passes with GCC 13 at -O2, -O3 and -march=native; the
    whole suite (84 tests) passes.
  - Kon's runs: macOS (GCC 16, a 113-bit reference type available) the
    same worst values as Claude's GCC run to the last digit; workstation,
    icpx, LP64 (contraction off) and ILP64 (contraction on) identical to
    each other (sum 1.42, difference 1.84, product 3.49, quotient 2.52,
    with a double 1.60, 2.17, 0.50, square root 6.66 u_dd), all within
    the bounds; all three use Veltkamp's splitting (no `FP_FAST_FMA`
    without architecture flags).
  - Side question, resolved: icpx's worst values differed from GCC's
    because its operands did. `std::uniform_real_distribution` and
    `uniform_int_distribution` are not specified bit for bit, and icpx
    uses another libstdc++ than the workstation's g++. With operands from
    the raw output of `mt19937_64` (`prototype/bench/dd_bits.cpp`), the
    checksums of 100000 operands, of the double-double results and of the
    `__float128` references are identical for GCC 11 (the VM, also with
    `-march=native -ffp-contract=on`), the workstation's g++ and icpx
    2026.2.1: the double-double arithmetic gives the same bits across
    compilers, and icpx's `__float128` is right for + - * /. So the wrong
    `__float128` solve of B3.6 (6.4.6, item 4) was most likely a fault of
    that benchmark, not of icpx. Lesson for tests that compare bits across
    platforms: random numbers from the generators' raw output or from
    `TestMatrix::splitMix64`, never from the standard distributions.
  - Naming (Kon): `DoubleDouble` stays, the name of the QD library and of
    most of the literature; "double-word" (Joldes, Muller, Popescu) was
    the alternative; "quadruple" and "Float128" would suggest IEEE
    binary128, which this is not.
  - Follow-up (Kon): `test_double_double` takes its operands from the raw
    output of `mt19937_64` now, so its printed worst values are the same
    with every compiler (GCC 13: sum 1.96, product 3.52, quotient 2.18,
    square root 7.51 u_dd).
- **S2** *(done)*: `src/PentadiagonalKernels.hpp` (header
  only), `tests/support/TestBands.hpp/.cpp`,
  `tests/test_pentadiagonal_kernels.cpp` (CTest `pentadiagonal_kernels`,
  one process).
  - The plain kernels of L4 as templates over `Real` (double,
    `DoubleDouble`), a port of `prototype/bench/bench_kernels.cpp`:
    `eliminate` (Martin and Wilkinson's arrangement, count by the signs of
    det_r / det_{r-1}), `count`, `factorise`, `solve`, `apply` (T z) and
    `rayleigh` (z^T T z and z^T z in one pass); T as a view
    `PentadiagonalBand` (d, e, f, zero-padded) and the factors in
    `PentadiagonalFactors` (7 Real and 2 bytes per row; L9's leaner form
    for single vectors is an optimisation for later).
  - `TestBands`: the 23 matrices of `test_band_eigensolver` (A0.1e),
    moved into the test support so that both tests (and S5) use them.
    Checked: the band test's printed output on 1 and 4 processes, at both
    sizes, and the 23 exported files are byte for byte those before the
    move.
  - The test, on all 23 matrices, n = 1, 2, 3, 7, 64, 200, in double and
    double-double: 7970 counts (gap midpoints, below and above the
    spectrum), all exact; 575 solves: backward error at most 1.25 eps and
    1.98 u_dd (bound 16), agreement with LAPACK's DGBTRF/DGBTRS at most
    0.34 n eps kappa (bound 32); two steps of inverse iteration at
    LAPACK's eigenvalues: residual at most 14.8 eps ||T|| (bound 64);
    T z and z^T T z against the dense products within a tenth of their
    bounds.
  - Three mistakes of the test's own, found by its first run: (1) pivmin
    for double-double solves must be about u_dd ||T||, not eps ||T||: a
    pivot that is exactly zero is replaced by pivmin, which enters the
    backward error (it showed as exactly eps = 2^53 u_dd); now documented
    at `eliminate`. (2) T = 0 (the family "double" at n = 2): pivmin
    underflows; the test skips inverse iteration there (the stage's own
    case, L11). (3) One step of inverse iteration from a random start is
    not enough at n = 2, 3 (up to 2152 eps ||T||): two steps.
  - Claude's runs: passes (GCC 13, also with -march=native); the whole
    suite (85 tests) passes.
  - Kon's runs: passes on the workstation (icpx, LP64 and ILP64, the same
    numbers for both) and on macOS. Worst values over all runs: backward
    error 1.85 eps and 2.52 u_dd, LAPACK agreement 0.38 n eps kappa,
    inverse iteration 24.7 eps ||T||, all well within their bounds; the
    counts are exact everywhere. The other values differ between machines
    because the reduced test matrices and the LAPACK used differ (MKL on
    the workstation), as the band test's own numbers show.
  - icpx warned that the lambda in the test's `lapackSolve` captured
    `ldab` needlessly (a constant); the band parameters kl, ku, ldab are
    now `constexpr` and not captured.
- **S3** *(done)*: `src/InverseIteration.hpp/.cpp` (new: the
  stage's class of L1, so far with its bisection), `tests/test_inverse_iteration.cpp`
  (CTest `inverse_iteration` on 1, 2, 4 processes, and `.np1.threads3`,
  `.np6.threads2`).
  - Where: the class `InverseIteration` with the parts of the stage as
    protected members, tested by a class derived from it, as
    `DivideAndConquer` and its lockstep test. S4 to S7 add their parts
    there. *Proposed.*
  - The bisection, as the prototype's `bisect_all`, one index at a time
    with the plain `count` in double precision (L4): every bracket starts
    as Gershgorin's interval widened by 2 n eps ||T|| + pivmin (dstebz's
    margin), pivmin = eps^2 ||T||, ||T|| the larger magnitude of
    Gershgorin's ends. Result: [lower_i, upper_i) with
    count(lower_i) <= i < count(upper_i).
  - Stopping rule *(Proposed; differs from the prototype)*: halve until
    the bracket is at most 2 eps ||T|| wide (6.4.4), or until no double
    lies between its ends (only T = 0). The prototype always did 64 steps;
    the brackets now cost 53 counts at most (46 on average in the test).
    Narrower brackets would not help: the counts are exact only for a
    matrix within a few eps ||T|| of T, and the eigenvalues come from the
    Rayleigh quotients, not from the brackets.
  - Distribution *(Proposed)*: process k of p does the indices
    n k / p .. n (k + 1) / p - 1, its threads split them statically; the
    brackets are gathered on every process (L5, two `allgatherv`). Every
    bracket is a function of T and i alone, so the result does not depend
    on the processes and threads, by construction.
  - A property for S4: two brackets are identical or disjoint and in
    order (upper_i <= lower_j for i < j unless identical), even if the
    computed count were not monotone in x: two indices see the same
    midpoints while they share an interval, and at a count c, i goes up
    only if j does. Documented in the header and checked by the test.
  - Failure *(Proposed)*: `Log::fail` (code 2, as a failed D&C) if
    ||T|| is not finite or above a quarter of the largest double (the
    midpoints would overflow; the pipeline's scaling keeps T far below),
    or if the counts at the ends of the starting interval are not 0 and n
    (as dstebz's info = 4). All processes have the same numbers, so they
    fail together.
  - The test, on the 23 matrices of `TestBands` at n = 1, 2, 3, 7, 64, 200,
    both grid orders (6 x 23 x 2 = 276 runs, 12742 brackets): certified by
    recounting; at most 2 eps ||T|| wide; in order; the same bits as all
    indices on one process with one thread. Worst width 2.0 eps ||T||
    (bound 2).
  - Against the true eigenvalue: the first version checked LAPACK's
    eigenvalues (DSYEVD of the dense T) within 16 eps ||T|| of the
    brackets and failed for two matrices at n = 200 by 21 eps ||T||.
    Counts in double-double at the brackets' ends agreed with the brackets
    and put DSYEVD's eigenvalue on the wrong side: here DSYEVD is the less
    accurate of the two. So the test now certifies every bracket, widened
    by delta, with double-double counts (exact for a matrix within about
    u_dd ||T|| of T): delta at most 0.125 eps ||T|| was needed (bound 2),
    and LAPACK's eigenvalues remain a loose check (bound 64; 21 measured).
  - Claude's runs: passes (GCC 13); the whole suite passes but the np4
    cases of the benchmarks and examples, which my sandbox (2 cores now)
    cannot start.
  - Kon's review: no anonymous namespaces (the code's convention).
    `kEps` is a member of `InverseIteration`; the same cleanup in
    `KnownSpectrum.cpp` (A0.1b): `equallySpaced` became a private member of
    `Spectrum`, the hash value a public member `TestMatrix::value` (the
    formula of TestMatrix.hpp, which `element` now calls with min and max),
    and pi `std::numbers::pi` (C++20). The outputs of the tests that use
    them and the exported bands are byte for byte the same.
  - Kon's runs: all five tests pass on the workstation (LP64 and ILP64,
    the same numbers) and on macOS. Worst values over all runs: width
    2.0 eps ||T||, distance from T's eigenvalue 0.25 eps ||T|| (macOS),
    LAPACK 23.7 eps ||T|| (macOS), 53 counts per eigenvalue at most.
    The values differ slightly with the number of threads (e.g. 46.19 or
    46.21 counts on average, on both systems): the test matrices are
    reduced with the run's threads, and the reduction's T depends on them
    in the last bits. Within a run, the brackets are the same bits on
    every grid, as checked.
- **S4** *(done; but see Q23)*: `findGroups`, `group` and
  `shiftDistance` in `InverseIteration`, the runs in `m_runs` (a list of
  (first, end), single eigenvalues included); the constants of L12 as
  members `kGroupGap`, `kGroupSeparation` with their reasons (Q22).
  - Rule 2 in one pass from left to right with the settled runs on a
    stack, O(n), instead of the prototype's deletions from a list
    (O(n^2) when many runs merge). The test keeps a literal port of the
    prototype's loop and requires the same runs on 2286 cases: the
    brackets of all T of the S3 test, ten constructed cases (no group,
    one tight group, glued, nested to the right and to the left,
    right-then-left, two groups, identical, n = 0, 1) with their
    expected run sizes, and 2000 sets of random brackets (gaps of random
    scale 1e-17 .. 1, some identical). Also checked: the runs cover
    0 .. n-1 in order, neighbouring runs are more than 64 eps ||T||
    apart, every group is separated by rule 2. Mutations: computing the
    group's requirement only once (no cascade) is caught (31 failures);
    swapping the order of the left and right checks is not, because on
    all 2286 cases both orders give the same runs.
  - The groups of the T at n = 200 (printed by the test):

    | T | groups | indices in groups | largest | rule 1 alone: groups, largest |
    |---|---|---|---|---|
    | reduced geometric 1e16 | 1 | 200 | 200 | 1, 36 |
    | reduced cluster 1e-14 | 1 | 20 | 20 | 1, 20 |
    | reduced double | 100 | 200 | 2 | 100, 2 |
    | reduced degenerate | 3 | 200 | 67 | 3, 67 |
    | reduced identity, identity, deflating | 1 | 200 | 200 | 1, 200 |
    | reduced rank 1, rank 5 | 1 | 199, 195 | 199, 195 | the same |
    | reduced all scales | 1 | 200 | 200 | 36, 4 |
    | clustered | 3 | 155 | 71 | 5, 19 |
    | glued | 7 | 63 | 9 | 8, 9 |
    | the other 11 | 0 | 0 | 0 | 0 |

    "Geometric 1e16" and "all scales" become one group of the whole
    spectrum, of width about ||T||: Q23.
  - Kon's runs: all five tests pass on the workstation (LP64, ILP64) and
    on macOS, with the same group table everywhere.

- **S5** *(done)*: splitting (L13) and rule 1 alone, in
  `InverseIteration` and `tests/test_inverse_iteration.cpp`.
  - `split` cuts T after row i where |e_i|, |f_i|, |f_{i-1}| <= eps ||T||
    (`isCut`) and keeps a copy of T with these couplings set to zero
    (`m_d`, `m_e`, `m_f`), so that every block (`m_blocks`: rows
    first .. end-1 and its own starting interval and ||B||) is a
    zero-padded band of its own (`blockBand`). Positions p of a block
    [a, b) hold its eigenvalue p - a; the merge in ascending order comes
    at the end (L17).
  - Bisection per block: `bracket` (one index of one band: S3's loop),
    `bisectRange` over positions (each finds its block, `blockOf`, by a
    binary search), so a T of many tiny blocks (the identity) still has
    one parallel loop; thresholds relative to ||B||; the counts at the
    ends of every block's starting interval are checked (0 and its
    size). Counts per eigenvalue: 41.9 on average now (46.2 before), the
    trivial blocks costing almost none.
  - Grouping: rule 2 removed (`kGroupSeparation`, `shiftDistance`; the
    latter returns with the block path, S9); `findGroups` is rule 1 per
    block, with the block's norm; runs never cross a block's end.
  - The test: the splitting's checks (cuts exactly where the couplings
    are small, the copy equal to T but at the cuts) on every T and on
    constructed T (identity, T = 0, a coupling of eps ||T|| cut and one
    of 2 eps ||T|| not, couplings by f alone across a zero e on either
    side); the bisection's checks 1 to 4 per block, check 5 (LAPACK's
    eigenvalues of the unsplit T) against the brackets in the order of
    their midpoints, check 6 unchanged; the grouping checked by its
    defining property (neighbours together exactly when at most
    64 eps ||B|| apart) instead of against the prototype's loop; the
    constructed cases with rule 1's sizes (glued "1 10 1 1", nested
    "2 1 1 1 1", a chain of 12 at 60 eps one group). Mutations caught:
    a cut that ignores f_{i-1}, a copy that keeps f_{i-1}.
  - Blocks and groups at n = 200 (printed by the test): identity 200
    blocks; reduced rank 1 and rank 5 191 blocks with one group of 9 and
    5; geometric 1e16 8 blocks, one group of 29; deflating 6 blocks, 5
    groups up to 110; split 4 blocks; the others one block, groups as
    rule 1 alone gave in S4 (all scales 36 groups of at most 4,
    clustered 5 up to 19, glued 8 up to 9, degenerate 3 of 67, reduced
    identity and cluster 1e-14 one group of 200 and 20, double 100
    pairs). Equal to `layers.py` (split, rule 1) on the same T for all
    23. A first comparison differed for "reduced rank 1" (192 blocks
    and a group of 8 in the prototype): it used the T exported earlier,
    whose coupling at row 190 is 0.72 eps ||T||, against 1.44 in the T of
    this run (the reduction's last bits depend on the run); on a fresh
    export both agree.
  - Claude's runs: the whole suite (90 tests) passes (GCC 13, 2 cores,
    oversubscribed).
  - Kon's review: OK; all tests pass on macOS and on the workstation
    (GNU/Linux).
- **S6** *(done)*: the separated eigenvalues on one process, in
  `InverseIteration` (`startValue`, `separatedVector`, `separated`,
  `ascendingOrder`) and `tests/test_inverse_iteration.cpp`.
  - Per run of one position p (eigenvalue i of block B): two steps of
    inverse iteration in double precision at the bracket's midpoint
    from the start vector of L10 (`startValue(p, row)`: SplitMix64 of a
    seed, the position and the row, the formula of
    `TestMatrix::value`); then Rayleigh quotient iteration in
    double-double, the shift following rho while it stays within the
    bracket widened by its width and 2 eps ||B|| (B3.4), until
    ||T z - rho z|| <= 2^-96 ||B|| (`kRayleighResidual`), at most 6 solves
    (`kMaxRayleighSteps`). w = rho and z rounded to double; z is zero
    outside B's rows. Agreed change against B3.4: the residual test
    instead of always two solves.
  - `separated(z, ldz)` fills column p of an n x n Z and `m_w[p]` for
    every run of one (OpenMP, dynamic schedule; every vector is a function
    of T and p, so the bits do not depend on the threads); positions in
    groups keep the brackets' midpoints in `m_w` until S8, S9.
    `ascendingOrder(w)`: the positions sorted by w, ties by position
    (L17).
  - Solves in double-double: 0.89 per vector on average (none for the
    blocks of one row), 2 at most; the residual test stops after one
    solve where B3.4 always did two. Worst residual in double-double
    before rounding 1.25e-29 ||B|| (just below the target; the iteration
    jumps from about 1e-16 to below it in one step).
  - The test, on the 23 T at all sizes and grids (9870 vectors): worst
    residual 2.6e-16 (tolerance 8e-15), worst pair 1.5e-16 (5e-14), against
    the unsplit T; eigenvalues within 0.094 of the tolerance
    max(2 n, 32) eps of DSYEVD's; every vector reached the residual; the
    same bits with one thread and on every process. The measures sum in
    double-double: a first version summed the dot products in double and
    showed pairs of 1.3e-15, the rounding of a dot product of length 200
    itself, not of the vectors.
  - At n = 200 against the D&C on the same T, measured the same way
    (ours: the separated eigenvalues only; D&C: all vectors): pairs 2e-17
    to 1.5e-16 against 1.9e-15 to 5.1e-15, residuals 7e-18 to 2.6e-16
    against 1.1e-16 to 5.5e-16. The largest residual, 2.6e-16 for
    geometric 1e16, is the splitting's (8 blocks; couplings of up to
    eps ||T|| dropped). The vectors are, in effect, correctly rounded, as
    in B3.4.
  - Claude's runs: the whole suite (90 tests) passes (GCC 13).
  - Kon's review: OK; all tests pass on macOS and on the workstation.
- **S7** *(done)*: `src/QuadDouble.hpp` (header only),
  `tests/test_quad_double.cpp` (CTest `quad_double`, no MPI); the kernels
  of S2 for it (`PentadiagonalKernels::magnitude` for `QuadDouble`) and
  `tests/test_pentadiagonal_kernels.cpp` in quad-double too.
  - The type as L14: four doubles, the accurate operations of QD 2.3.12
    (Hida, Li, Bailey; files qd_inline.h, qd_real.cpp), checked against
    QD's own sources (fetched from a mirror, `scibuilder/QD` on GitHub,
    for the transcription only): ieee_add, the product with a double,
    accurate_mul, accurate_div, sqrt and the two renormalisations; exact
    products by `DoubleDouble::twoProduct`; QD's notice kept in the
    file comment. Three changes against QD, documented: the O(eps^4)
    terms of the product as separate statements (QD writes products
    inside one sum, which contraction could fuse differently), r^2 by
    the accurate product in sqrt (QD's `sqr`), and `toDouble` rounds
    x[0] + x[1]. Also `toDoubleDouble`, comparisons, `abs`,
    `arithmeticIntact()`.
  - The reference of the test is exact, without MPFR and without a table
    (a change against the plan, which proposed a table generated with
    MPFR): Shewchuk's expansion arithmetic in the test represents sums
    and products of doubles exactly, with the same error-free
    transformations; the error of a quotient q follows exactly from the
    remainder |a - q b| / |a|, that of a square root s from a - s^2.
  - Results on 20000 random operand pairs (212-bit values from the raw
    output of mt19937_64), in units of 2^-209 (QD's eps): sum 0.025,
    difference 0.028, product 0.015, quotient 0.029, sum with a double
    0.015, product with a double 0.025, square root 0.026, sums with 100
    bits of cancellation 0 (exact). Bounds from QD's documentation
    (docs/qd.tex, eps_qd = 2^-211): 2 eps_qd = 0.5 for the sums, eps_qd =
    0.25 for the products, QD's eps (1) for the quotient and the square
    root. The measured errors are far below: random components of either
    sign carry more than 212 bits. All results normalised
    (|x[i+1]| <= ulp(x[i]) / 2).
  - Mutations: two Newton steps instead of three in sqrt give 5.3 (caught);
    dropping the O(eps^4) terms of the product gives 0.077 (below its
    bound: such a product is still accurate to 212 bits, QD's "sloppy"
    one); dropping the remainder loops of ieee_add changes nothing on
    random operands.
  - The checksum of the bits of all results is the same for g++ -O2,
    -O2 -ffp-contract=off, -O2 -march=native -ffp-contract=on (hardware
    FMA) and even -O3 -march=native -ffp-contract=fast:
    6099f6e54b79ebdf. The operands come from the raw generator output, so
    every compiler should print it.
  - The kernels in quad-double, on the 23 T at n = 1 .. 200 (11955 counts,
    575 solves, now in all three precisions): counts exact; backward error
    of the solves 1.00 u_qd (bound 16; double 1.25 eps, double-double
    1.98 u_dd); against LAPACK 0.342 n eps kappa as the others; inverse
    iteration 14.69 eps ||T|| (the shift is only a double); apply and
    z^T T z within their bounds.
  - Claude's runs: the whole suite (91 tests) passes (GCC 13).
  - Kon's review: OK; all tests pass on macOS and on the workstation, and
    the checksum is the same everywhere.
- **S8a** *(done)*: the 212-bit path on one process, every group taking
  it, in `InverseIteration` (`isolate`, `groupVector`, `grouped`, the
  constants of L12's table) and `tests/test_inverse_iteration.cpp`.
  - *Isolation per position, without rounds* (a change against L15 as
    planned): bisection from the bracket with double-double counts,
    below 2^-88 ||B|| in quad-double (the ends recounted; where the more
    precise counts disagree with an end, the interval is widened by w,
    2 w, ... until they agree), until eigenvalue i is alone in [lo, hi)
    *and* in [lo - w, hi + w). The second test makes w a lower bound of
    the distance d to all other eigenvalues, from the position's own
    counts: no neighbour's interval is needed, so no rounds and no
    gathers, and the interval is a function of T and p alone (L10).
    (L15 planned narrowing to half the distance to the neighbouring
    intervals, which needs those intervals; touching intervals made that
    impossible without many rounds.)
  - Each vector as in B3.7 1d: d >= 2^-80 ||B||: narrowing with
    double-double counts to 2^-20 d (not below 2^-100 ||B||), one
    factorisation in double-double, residual inverse iteration with T x,
    rho and the residual in quad-double; d < 2^-80 ||B||: Rayleigh
    quotient iteration in quad-double with the shift kept within min(w,
    d/4) of the interval; both until ||T x - rho x|| <= max(2^-58 d,
    2^-205 ||B||), at most 10 solves, from the start vector of L10.
  - Positions not isolated above 2^-154 ||B|| are counted and left (column
    zero) for the safety net, S8b. **Finding:** the test T have one such
    case, "zero diagonal" at n = 3, T = [0 1 1; 1 0 1; 1 1 0] with the
    exact double eigenvalue -1: a pentadiagonal T with f != 0 can have
    eigenvalues of multiplicity 2, so the net is not only for built
    inputs. (A first version failed the stage there, as planned for
    S8b's open point; it now waits for S8b.)
  - The test: all vectors (separated and grouped) against the unsplit T,
    the stage test's tolerances; eigenvalues against DSYEVD; every vector
    converged; the same bits with one thread and on every process. On
    the 23 T at all sizes and grids: 2868 vectors in 212 bits; worst
    residual 2.6e-16 and worst pair 1.5e-16 over all vectors (D&C at
    n = 200: pairs 1.9e-15 to 5.1e-15); e.g. reduced identity (one group
    of 200) pair 1.3e-16, degenerate 1.0e-16, deflating 1.1e-16.
  - Work per vector: 30.9 counts in double-double, 0.09 in quad-double,
    one factorisation and 3.00 solves in double-double, 4.00 products in
    quad-double, 20 widenings in all; no vector closer than 2^-80 ||B||
    (the quad-double Rayleigh quotient iteration is not exercised by
    these T; S8b's adversarial T will). The prototype's tree did 22 to
    24 counts: per position about 7 more (log2 of the group size and the
    margin test), as L15 expected. With Kon's kernels (B3.7 1d, g++):
    about 6400 ns per row and vector instead of 5400.
  - Claude's runs: the whole suite (91 tests) passes (GCC 13).
  - Kon's review: OK, with one change of style: loops that end by a break
    inside are written `while (true)`, not `for (;;)` (the step counter
    counted at the end of the body). All tests pass on macOS and on the
    workstation.
- **S8b** *(done)*: the safety net (L16, Q24, Q26) in `InverseIteration`
  (`netGroups`, `netVectors`, `grouped` in three phases), the adversarial
  T in `TestBands`, and the test.
  - `grouped`: (1) all positions of all groups isolated (in parallel);
    (2) per group the sub-groups of the net (serial, from the isolations
    alone, so the same on every process): consecutive intervals joined
    while the next upper end lies within kNetGap ||B|| (2^-152) of the
    last lower end; a not isolated position left alone joins its nearer
    neighbour; then margins: delta = max(4 W, 16 2^-212 ||B||) below the
    sub-group, rho = max((delta + W) / (below - delta), (delta + W) /
    (above + W + delta)) with the distances to the next intervals (beyond
    the group the next brackets of the block); while rho > 1e-3 the
    nearer neighbour is absorbed; a sub-group without margin, or wider than
    eps ||B||, fails the stage with a message naming the rows and the D&C
    (Q26); (3) the vectors in parallel: single positions as in S8a, each
    sub-group on one thread: T - sigma I in quad-double, blocks of 8
    vectors (`kNetBlock`), Gram-Schmidt twice per step in quad-double
    against the earlier blocks as stored in Z (doubles) and the block's own,
    max(2, ceil(60 ln 2 / -ln rho)) steps, eigenvalues the Rayleigh
    quotients. Debug builds (no NDEBUG) check every sub-group's vectors
    against all of their group in double-double, at most 1e-14 (Q24 (c);
    checked to fire when forced).
  - *A fault of S8a, found by the adversarial T*: the quad-double Rayleigh
    quotient iteration (distance below 2^-80 ||B||) started at the
    midpoint of the isolation's interval, whose width is about the
    distance, so the start could be as near to a neighbour as to its
    eigenvalue: two vectors did not converge (pairs 3.2e-10 and 0.98).
    Fix: the interval is first narrowed to 2^-20 d (quad-double counts
    below 2^-88 ||B||), as in the other path.
  - `TestBands`: new direct kinds "sawtooth" and "dimerised" (B3.7 1e, cut
    off after n rows), and `sawtooth(m, k)`, `dimerised(peaks)` for the
    whole matrices of the prototype; the D&C's band test runs the kinds
    too (worst pair 2.9e-15 and 2.4e-15).
  - The test: the main run as before, now with the two new kinds; the
    whole sawtooth 30 x 8 (n = 481) and dimerised 24 peaks (n = 1073) in a
    run of their own (`--adversarial`, CTest
    `inverse_iteration.adversarial`, one process, about 2 minutes here:
    their isolations count in quad-double far below 2^-88 ||B||), without
    the rerun on one thread.
  - Results, main run (all T at all sizes and grids): worst residual
    2.6e-16, worst pair 1.5e-16 over all vectors; 3452 vectors in 212 bits
    (34.4 counts in double-double and 8.9 in quad-double per vector), 394
    of them by quad-double Rayleigh quotient iteration; sub-groups of the
    net: zero diagonal n = 3 one pair (the exact double eigenvalue -1),
    sawtooth n = 200 26 sub-groups of up to 3, dimerised n = 200 7 pairs;
    none absorbed; at most 3 steps.
  - Adversarial run: worst residual 4.3e-18, worst pair 1.3e-16; sawtooth
    30 x 8: 41 sub-groups of up to 8 (none absorbed); dimerised 24 peaks:
    34 sub-groups of up to 24, 15 neighbours absorbed (the two bands of a
    level merged, as in the prototype), 2 steps; every vector converged.
    The prototype's forced run gave pairs 7.8e-16 and 1.1e-15.
  - Test times (2 cores here): main run 40 s per process (16 s before: the
    new kinds' quad-double counts), adversarial 2 min 15 s. The whole
    suite (92 tests) passes; also a build without NDEBUG (-O2), main and
    adversarial runs.
  - Kon's review: OK; all tests pass on macOS and on the workstation.
- **S9** *(done)*: the block path on one
  process and the choice of the path, in `InverseIteration`
  (`shiftDistance` back, `blockRho`, `takesBlockPath`, `blockVectors`,
  `grouped` with a fourth phase; `kRotationCap` = 1000, `kBlockBudget` =
  512 MiB), `Lapack.hpp` (DGEQRF, DORGQR) and the test.
  - The choice (L7, Q27): a group takes the block path if rho = (delta +
    W) / (g - delta) <= 1e-3 (delta = max(4 W, 16 eps ||B||), g the gap to
    the next brackets of the block, at most 4 ||B||), c <= 1000 and its
    block rows x c doubles fit 512 MiB; otherwise the 212-bit path.
    `m_blockPath` = false (for the tests) sends all to the 212-bit path.
  - The block path as `penta.group_eigenvectors` (B3.5) with L8: one shift
    mu = low - delta, T - mu I factorised in double-double, steps
    min(12, max(2, ceil(ln 1e-18 / ln rho))) + 1, each: every vector
    solved and normalised in double-double, rounded, Householder QR
    (DGEQRF, DORGQR); Rayleigh-Ritz with each column of (T - mu I) V in
    double-double, H = V^T R by DGEMV column by column (no n x c R),
    DSYEVD, V Y by DGEMM straight into Z. Memory: V and H. Each group on
    one thread, LAPACK and BLAS called from it.
  - The test runs every T twice: paths free (S9) and all groups in 212
    bits (S8 as before), each with all checks (tolerances, eigenvalues,
    every vector converged, the same bits with one thread and on every
    process); per path worst values; the adversarial run both ways too.
  - Results, main run, paths free: 628 groups (3266 vectors, the largest
    200) on the block path, 348 vectors in 212 bits, no sub-group of the
    net (the clusters of the new kinds are well separated: block path);
    worst residual 2.8e-16; **worst pair 3.3e-15, on the block path**
    (reduced cluster 1e-14, a group of 20: 3.3e-15; reduced identity
    2.7e-15, degenerate 2.5e-15, deflating 2.5e-15; the D&C on the same T
    1.9e-15 to 5.1e-15). All groups in 212 bits: pair 1.5e-16 as in S8.
    Adversarial, paths free: 114 groups (1310 vectors, largest 48) on the
    block path, pair 3.3e-15; 2 pairs left to the net in each matrix.
  - Open point 7 measured (experiments, not kept): a second Householder
    QR of V Y brings the worst pair only to 2.3e-15 (residual 3.4e-16):
    the orthogonality of Householder QR in double precision is the
    limit, not the rotation. Gram-Schmidt twice in double-double on V Y
    brings it to 5.2e-16 (most groups about 1e-16), at O(n c^2)
    double-double operations: per row and vector about 40 c ns, i.e.
    more than the 212-bit path (about 6400 ns) above c of about 150.
    Decision: Q28.
  - Reproducibility: the same bits with one thread here (reference
    LAPACK/BLAS); with MKL the test environment sets MKL_CBWR.
  - Test times (2 cores here): main run 48 s per process, adversarial
    2 min 35 s. Claude's runs: the whole suite (92 tests) passes.
  - *Q28 decided (Kon): (b) with a cap.* Every group of the block path is
    orthogonalised after the rotation by Gram-Schmidt twice in
    double-double, in place in Z (column j held in double-double against
    the final columns before it; one vector of memory). The block path's
    cap is now the size above which that makes it dearer than the 212-bit
    path, `kBlockPathCap` = 128 (an estimate: about 20 to 40 c ns per row
    and vector against about 6400; to be settled with S11's timings); it
    replaces `kRotationCap` = 1000, so no constant is added. Results: main
    run, paths free, worst pair 5.2e-16 (reduced double's 100 pairs; the
    others about 1e-16; before 3.3e-15), worst residual 3.3e-16; the
    reduced identity (200) now takes the 212-bit path; adversarial 5.7e-16.
  - *Named constants* (Kon's review): the numbers inside the code became
    members with a reason each: the precisions `kEpsDD` = 2^-105 and
    `kEpsQD` = 2^-211 (machine epsilons, 2^(1 - bits)); pivmin by
    `countPivmin(eps, norm)` = eps^2 ||B|| for counts and
    `solvePivmin(eps, norm)` = eps ||B|| for factorisations (replacing
    `bisectionPivmin` and eight inline formulas; for double-double counts
    2^-210 instead of 2^-212, for quad-double 2^-422 and 2^-211 instead of
    2^-418 and 2^-212, the refinement's factorisation 2^-105 instead of
    2^-106: all tiny against the counts' and solves' own errors);
    `shiftDistance(width, norm, eps)` with `kShiftWidths` = 4 and
    `kShiftFloor` = 16 for the block path (eps of double) and the net
    (eps_qd); `kNoNeighbour` = 4, `kMinSteps` = 2, `kBlockDamping` =
    1e-18, `kBlockMaxSteps` = 12, `kNetDamping` = 2^-60, `kShiftSlack` =
    1/4, `kDoubleSteps` = 2. Hexadecimal literals stay for powers of two
    (0x1p-105 is 2^-105 exactly). Results unchanged but for the last
    bits; all tests pass.
  - Kon's review: OK; all tests pass on macOS and on the workstation (MKL:
    the block path gives the same bits with one thread and on every
    process).
- **S10a** *(done)*: the distribution (L6 as revised, Q29) in
  `InverseIteration`: `order` (m_column: the rank of each bracket's
  midpoint, ties by position), `owner` (column j: grid column j mod cols,
  grid row (j div cols) mod rows), `plan` (the items of all processes:
  separated eigenvalues, positions of the 212-bit path, sub-groups of the
  net, groups of the block path; each process isolates the 212-bit
  positions of its columns, the isolations are gathered with allgatherv,
  ten doubles each, and every process builds the same sub-groups),
  `computeItem`, and `vectors` (the rounds: `kExchangeBatch` = 64 vectors
  per process, an item larger than that alone; one alltoallv over the
  grid per round with the counts computed from the items, only block rows
  sent; w gathered at the end), `wholeColumn` and `checkNets` (Q24 (c) in
  the distributed Z, debug builds). `separated()` and `grouped()` are gone:
  one process is the grid of one. `blockVectors` and `netVectors` write
  into a buffer of their block's rows.
  - *A bug since S6, found by the new test*: a block of one zero row (B =
    0, ||B|| = 0) gave a NaN vector and eigenvalue (pivmin is then the
    smallest normal double, and the start vector overflows). The old
    checks missed it, as `std::max(worst, NaN)` keeps worst. Fixed: a
    block of one row is solved exactly (eigenvalue d, vector 1); every
    block B = 0 is one (zero couplings are cut). The test now checks that
    every entry of Z and every eigenvalue is finite.
  - The test: every T on the test's grid (np 1, 2, 4, 6, threads 1 to 3,
    both grid orders) into an element-cyclic Z filled with NaN, gathered,
    the paths free and all groups in 212 bits: the measures and
    tolerances as before, every vector counted once (statistics summed
    over the processes), the columns of a block in order, and **the same
    bits, Z and w, as the stage on one process with one thread**.
  - Results (main run, one process): paths free, worst residual 3.3e-16,
    worst pair 4.0e-16 (block path 3.7e-16); all in 212 bits, pair
    2.4e-16; at most 4 rounds, 110 vectors in one round (a group of the
    block path). The reduced T depend on the reduction's thread count, so
    worst values move slightly between runs with other thread counts
    (e.g. reduced double 5.2e-16 or 3.3e-16), not by this stage.
  - Also checked (not kept): `kExchangeBatch` = 3 on 6 processes (34
    rounds, uneven items per process): all checks pass; a build without
    NDEBUG on 4 processes (the net's check on the distributed Z): passes.
  - Test times (2 cores here): np1 44 s, np4 74 s, np6 with 2 threads
    110 s, adversarial 3.5 min. The whole suite (92 tests) passes.
  - Q30 decided (Kon): (b), a sub-group of the net held whole by its
    owner, unbounded and documented (the file comment's memory paragraph).
  - Kon's review: pointers into arrays as `&z[j * ldz]` instead of
    `z + j * ldz`; applied in `InverseIteration.cpp`, its test and the one
    place in `PentadiagonalKernels.hpp` (`&factors.upper[5 r]`). Ranges
    given by their ends (`assign(band.d, band.d + n)`, `x(z, z + n)`) stay:
    `&p[n]` names the element one past the end. All tests pass.
  - Kon: the same in the whole codebase, consistently. Found with
    libclang (every +, -, +=, -=, ++, -- whose result is a pointer;
    clang-tidy's pointer-arithmetic check also flags every subscript of a
    pointer, so it does not fit): 353 sites in 25 files, 226 of them
    pointers into arrays, now `&p[i]` (with `static_cast<std::size_t>` for
    a `std::vector`, whose `.data()` goes), rewritten by a script from the
    syntax tree and the long lines wrapped by hand; recorded in D11 of
    C++PORT.md. Checks: the floating-point instructions of every changed
    object file are the same as before (counted per instruction; the other
    45 object files disassemble identically: only registers and addresses
    moved); the whole suite passes; the tests of the Fortran reference
    (not built here) compile (`-fsyntax-only`). A build with
    `-D_GLIBCXX_ASSERTIONS` found the one trap of `&v[i]`: a `std::vector`
    requires i < size, where `.data() + i` allowed i = size. In
    `Verification` (np 4, a process without local rows, `&xRows[0]` of an
    empty vector) and, by reading, `VectorRedistribution` (a segment empty
    at the end of the buffer), the vector is now indexed instead; the
    hardened build then passes the whole suite.
  - The 89 ranges given to algorithms by two pointers (`std::copy` 41,
    `std::fill` 24, vectors built or assigned from pointers 23,
    `std::all_of` 1): decided (Kon), their ends stay `p + n`, the one
    exception, recorded in D11. `&z[n - 1]` as the end would drop the last
    element (an algorithm's end is one past it); counts (`copy_n`,
    `fill_n`, `std::span`) were the alternative.
  - Kon's review: OK (S10a and the pointers).
- **S10b** *(done)*: the order (L17, Q29) in `InverseIteration`
  and a digest of distributed matrices that does not depend on the grid
  (L10).
  - `arrange`, the last step of `vectors`: every process sorts the
    positions by the gathered w (ties by position), `m_column` becomes
    that rank, and the columns whose place changes move there. A move
    keeps a column's rows, so it stays in its grid row: one alltoallv over
    `rowComm` per round. The moves are not rare (L17): in the tests up to
    190 of 200 columns (deflating; reduced rank 1 189), in long cycles. A
    first version held a whole cycle per round, which for such a matrix at
    n = 575000 could be most of Z; now a cycle a_0 -> ... -> a_(L-1) ->
    a_0 is taken from its end (a_(L-1) -> a_0 first, held by its receiver
    until the cycle's last move, then a_(L-2) -> a_(L-1), ..., a_0 ->
    a_1), so every column is sent before its place is overwritten, and a
    round takes `kExchangeBatch` moves across cycles. Memory: two buffers
    of 64 local columns and at most two held columns. Nothing is exchanged
    when nothing moves.
  - `Digest::ofDistributedMatrix` (test support): the sum modulo 2^64 of a
    hash of every entry's row, column and bits (`TestMatrix::splitMix64`),
    each process summing its own; the same on every grid, so runs on
    different grids compare (the existing digest of the benchmark
    combines the local parts in rank order and depends on the grid).
    `test_digest`: the same on the grid in both orders as on one process
    with the whole matrix; one bit, and two entries swapped, change it.
  - The test: w ascends with the column, ties in the order of the
    positions (replaces S10a's check of the columns within a block); the
    digests of Z and w equal those of the stage on one process with one
    thread (besides the bits); the T with moved columns are listed, and
    the moves must have run over more than one round somewhere (they do:
    3 rounds). Rank 0 prints a digest of the direct T's digests (paths
    free): bb763f25ba563b51 in separate runs on 1 process with 3 threads,
    2, 4, and 6 processes with 2 threads (the reduced T are left out:
    they depend on the reduction's number of threads).
  - Also checked (not kept): `kExchangeBatch` = 3 on 6 processes (64
    rounds of moves, cycles split across rounds): all checks pass, the
    same digest. The debug build (the net's check on the arranged Z) and
    the build with `-D_GLIBCXX_ASSERTIONS` on 4 processes pass. The whole
    suite passes.
  - Kon's review: OK; all tests pass on macOS and the workstation. S10 is
    complete.

- **S11** *(done)*: integration (L1 as named by Kon).
  - `PentaSolver`: `Options::pentaEigensolver`; with `InverseIteration`
    the stage takes the D&C's input, d and the shifted subdiagonals
    (zero-padded, n entries each: `PentadiagonalBand`'s layout; a first
    version passed n - 1 and n - 2 entries, which crashed at n = 1 and read
    past the arrays above), and `InverseIteration::solve` (bisect, group,
    vectors; w ascending) writes w and Z, which the back-transformation
    takes as the D&C's. The D&C's LP64 check (`checkIntegerLimits`) only
    for the D&C.
  - Timings: `Timings::pentaEigenproblem` (was `divideAndConquer`) and
    `Timings::inverseIteration` with the parts bisection (split, brackets),
    grouping (groups, paths, isolations with their gather, the net),
    vectors (all paths, round by round), exchange (the rounds' exchange and
    the gather of w), order (the moves). With `logTimings` the INFO line
    of the times shows the parts, and a second INFO line the statistics
    (`InverseIteration::Statistics::describe`: blocks, separated, 212-bit
    path with counts per vector, net, block path, items and rounds, moved
    columns), summed over the processes. The stage's statistics types and
    its `solve`, `timings`, `statistics` are public in `InverseIteration`
    (a first public section, D11).
  - `benchmark_solver`: `--penta-eigensolver dc|ii`, `--log-timings`; the
    parts in the solve line and in `RESULT` (`ii_bisection` .. `ii_order`,
    each the maximum over the processes), `penta_eigenproblem` instead of
    `dc`, and `penta_eigensolver=`. README and C++PORT.md (D9) updated.
  - Tests: `test_penta_solver` solves every case again with the inverse
    iteration (residual and orthogonality below 1e-12, w ascending and
    within `kEigenvalueTolerance` = 1e-12 relative of the D&C's on the
    same T; the parts' times at most the stage's, zero with the D&C);
    `penta_solver_log_timings_ii` checks both INFO lines;
    `penta_ii_accuracy.n64/n257.np*` run the benchmark with ii (with the
    eigenvalues against numpy, as `penta_accuracy`). Here, n = 1000 on 4
    processes: residual 2.8e-15, orthogonality 7.9e-17.
  - `benchmark_solver --spectrum FAMILY`: instead of the test matrix (whose
    T has only separated eigenvalues: no group, no other path) the matrix
    with the known eigenvalues of one of the tests' families
    (`KnownSpectrumMatrix`, `Spectrum::families()`, the name with '_' for
    ' '), and the largest eigenvalue error against them (`eigenvalue_error`;
    `matrix=` in `RESULT`).
  - First measurements here (cloud VM, 2 processes, 1 thread, n = 1500;
    times of the stage, s; residual, orthogonality the same order for both
    everywhere, the inverse iteration's orthogonality 0.9e-16 to 1.0e-16,
    the D&C's 1.0e-16 to 1.7e-16):

    | matrix | paths of the inverse iteration | D&C | inverse iteration |
    |---|---|---|---|
    | test matrix (n = 3000) | all separated | 22.7 | 8.2 (bisection 5.2) |
    | cluster 1e-10 | all separated | 4.2 | 2.2 |
    | double | block path, 750 pairs | 2.3 | 3.3 |
    | cluster 1e-14 | 150 by 212 bits | 2.2 | 4.0 |
    | degenerate | 1493 by 212 bits (groups of 500) | 0.09 | 19.6 |
    | identity | 1499 by 212 bits (one group) | 0.06 | 19.2 |

    Peak memory (whole solve) 43 MiB against 57 MiB at n = 1500, 104
    against 166 MiB at n = 3000. On highly degenerate spectra the D&C
    deflates almost everything and is 200 to 300 times faster: far from
    the model's 4 to 4.6 (B3.7, which had no such spectrum); the inverse
    iteration costs there what the 212-bit path costs per vector (about 35
    counts in double-double). The block path does not help (not kept:
    `kBlockPathCap` = 2000 gave 28 and 73 s, its Gram-Schmidt O(n c^2) on
    one thread), so 128 stands. For L1 / S13: the automatic choice, or a
    cheaper treatment of large groups, matters for such inputs.
  - Kon's review: OK; all tests pass on macOS and the workstation.
  - **Kon's run at n = 10000** (workstation, MKL, 2 x 2 grid, 2 threads per
    process; `--check` computed; stage times in s, the parts the maximum
    over the processes):

    | matrix | paths of the inverse iteration | D&C | inverse iteration | bisection / grouping / vectors / exchange | total D&C / ii |
    |---|---|---|---|---|---|
    | test matrix | 10000 separated | 15.0 | 18.6 | 12.5 / 0.0 / 5.9 / 0.2 | 42.2 / 45.9 |
    | cluster 1e-14 | 9001 separated, 999 by 212 bits | 13.1 | 30.4 | 12.3 / 2.6 / 15.3 / 0.3 | 40.4 / 57.7 |
    | pairs 1e-12 | 10000 separated | 16.1 | 19.2 | 12.4 / 0.0 / 6.5 / 0.4 | 43.4 / 46.5 |
    | double | 5000 pairs by the block path | 10.6 | 27.6 | 12.4 / 0.0 / 15.0 / 15.3 | 37.8 / 54.9 |
    | degenerate | 9923 by 212 bits, 65 blocks, 2059 columns moved | 0.93 | 145.1 | 11.2 / 35.5 / 98.1 / 0.4 | 28.1 / 172.3 |
    | all scales | 4006 separated, 2562 by 212 bits, 1342 block groups (largest 8) | 10.6 | 55.9 | 12.5 / 4.5 / 33.3 / 6.6 | 37.9 / 83.2 |

    - Accuracy: the inverse iteration's orthogonality 1.73e-17 to 1.76e-17
      everywhere (the D&C 2.0e-17 to 9.7e-17), residual 4.2e-15 to 4.4e-15
      (4.4e-15 to 5.0e-15), the eigenvalues against the prescribed ones as
      good or better (1.1e-16 to 1.3e-14; the D&C 1.8e-15 to 1.3e-14; both
      1.3e-14 on degenerate, the generator's level).
    - Memory: peak 540 to 549 MiB against 902 to 924 MiB, -41 %, on every
      matrix (memory independent of the input, as designed).
    - Costs per vector (core-seconds, 8 cores): separated 4.7 ms; 212-bit
      path 0.10 s (cluster) and 0.11 s (degenerate), 21 times as much;
      bisection 9.9 ms per eigenvalue: two thirds of the stage on the test
      matrix, which is where the inverse iteration is behind the D&C there.
    - *Load imbalance (a flaw of S10a's ownership)*: on "double" the
      exchange's maximum (15.3 s) equals the vectors' time: every group is
      a pair whose first column is even, so its owner (grid column j mod
      cols, L6) is always in grid column 0, and two of the four processes
      compute all vectors while the others wait in the exchange. All
      scales shows the same, less (6.6 s). Ownership by column (L6) bought
      nothing since the exchange became one alltoallv over the grid
      (S10a): see Q31.
    - Degenerate spectra: the D&C deflates almost everything (0.93 s); the
      inverse iteration takes 156 times as long, 6.1 times in total. Not in
      the model of B3.7, which had no such spectrum: for S13 (the automatic
      choice) or a cheaper treatment of large groups.
    - `kBlockPathCap` = 128 (Q28) stands: no group between 9 and 128 here
      (the block path's largest was 8; degenerate's groups are thousands),
      and at n = 1500 the block path lost on groups of 500 and 1499.
    - The computed check (`--check`) took 427 s per run; `--check-samples
      16` estimates the same in seconds.

- **Rename** *(for Kon's review)*: `InverseIteration` -> `BisectAndInvIter`,
  "B&II" (see L1; C++PORT.md D9 and the exception in D11). A rename only:
  identifiers, files (`src/BisectAndInvIter.hpp/.cpp`,
  `tests/test_bisect_and_inv_iter.cpp`), CTest names
  (`bisect_and_inv_iter.*`, `penta_bii_accuracy.*`,
  `penta_solver_log_timings_bii`), log lines, the benchmark's option value
  and fields, README. "Inverse iteration" stays where it means the vector
  step (the stage's own comments, the kernels' test). All tests pass.

- **Q31** *(done)*: balanced rounds in `BisectAndInvIter`.
  - `assign`: the items, in the order of their positions, cut into rounds
    of about p x `kExchangeBatch` vectors; within a round, the items by
    estimated cost, largest first (ties by position), each to the process
    with the least estimated work in the round among those holding fewer
    than `kRoundShare` (2) x `kExchangeBatch` vectors of it (a min-heap of
    (work, rank); a full process leaves it for the round). `cost`: vectors
    x block rows x the weight of the path, `kCostSeparated` 1,
    `kCostBlock` 1.3, `kCost212` 21 (also the net), from Kon's run.
    `owner` (by column, L6) is gone; the isolations are dealt round-robin.
    The rest of `vectors` is unchanged: every process now has the same
    number of rounds, some empty.
  - The bits do not change (who computes a vector does not change it): the
    digest of the direct T is still bb763f25ba563b51 on every grid.
  - Test: `checkAssignment` on every T and grid, with items made up over
    T's positions (pairs on the block path, every seventh item one 212-bit
    position): every item has a process and every process items (the flaw
    of S10a), a process holds fewer than `kRoundShare` x `kExchangeBatch`
    vectors of a round before its last item, and in rounds where no process
    reached that, the estimated work differs by at most the largest item's
    (the property of the greedy choice). A mutation (all items to rank 0)
    fails it.
  - Before and after, here (n = 1500, 2 processes of one thread, grid
    1 x 2; stage, and the maxima of its vectors and exchange, s): double
    3.75 (2.43, 2.45) -> 2.49 (1.24, 0.07): both processes compute, the
    wait is gone; all scales 6.22 (4.34, 0.58) -> 6.24 (4.40, 0.24): the
    wait halves, the stage is bound by its 212-bit work.
  - Kon's review: OK; all tests pass on macOS and the workstation.
- **S12, plan revised** (Kon): a measurement first. The batched count of
  L4 (W shifts per call, each statement a loop over them, as
  `countBatch`) gives the same counts as the plain one, but GCC 13 does
  not vectorise it as written: best of five runs here (n = 4000, ns per
  row and shift, plain / batched) 16.9 / 14.0 at -O3 (W = 2, 4, 8 all
  about 1.2 times), 18.6 / 7.9 with -march=native at W = 4 only (13.5 at
  W = 8). The factor 4 to 8 of the plan would need SIMD written per
  instruction set (AVX2, AVX-512, NEON), not wanted in the library for
  this gain. New order: S12a the bisection tree (fewer counts, the same
  bits); S12b interleaved counts on each level of the tree (the batched
  count, kept if Kon's machines show a gain); S12c the same tree for the
  isolations of the 212-bit path, and why that path costs about twice the
  prototype's model; fewer counts by stopping early (bisection until
  isolated, Rayleigh quotient steps in double precision, two certifying
  counts) only afterwards, if still needed, as it changes the brackets.
- **S12a**: the bisection tree. Every index of a
  block bisects the same intervals as long as they hold it, so
  `bisectRange` counts per interval instead of per index: an interval
  with the indices first .. end - 1 counts its midpoint once and splits
  into the interval below (the indices below the count) and above;
  level by level, all blocks at once, the threads over a level's
  midpoints (schedule dynamic). The brackets are bit for bit those of
  bisecting each index alone (`bracket`, which moves into the test as
  `bracketAlone`, the reference): the digest of the direct T is still
  bb763f25ba563b51 on every grid.
  - Counts per eigenvalue in the test's main run: 26.4 on average (53 at
    most: one eigenvalue per block; per index it was 52 to 53 for every
    eigenvalue, log2(1 / eps) + 1).
  - The bisection's time here (2 processes of one thread; before ->
    after, s): test matrix n = 3000 4.05 -> 2.90 (-28 %); cluster 1e-14
    n = 1500 0.99 -> 0.77 (-23 %); all scales 1.10 -> 0.41 (-63 %);
    degenerate 0.96 -> 0.003 (the cluster shares nearly every level).
  - Test: check 7, the tree's brackets against `bracketAlone` for every
    position of every T and grid (bit for bit), besides check 6 (one
    process, one thread).
  - Kon's review: OK; all tests pass on macOS and the workstation.
- **S12b**: interleaved counts on the levels of the
  tree. `PentadiagonalKernels::countBatch<Real, W>` counts at W shifts
  of the same band: the rows are brought in one by one as in
  `eliminate`, each step of a row a loop over the shifts, the branches
  that depend on the numbers (the exchange, the skipped elimination at a
  zero pivot, pivmin) written as selects, every entry by the same
  expression as in `eliminate` (so a contraction to FMA, D18, is the same
  in both). The counts equal `count`'s; the bits of the stage do not
  change (the digest of the direct T is still bb763f25ba563b51).
  - In `bisectRange`, the midpoints of a level that lie in one block are
    counted `kCountBatch` = 8 at a time, the rest of the block's (fewer
    than 8) one by one with `count`; the threads take the batches. Which
    midpoints share a batch depends on the processes' ranges; it does
    not matter, since both kernels give the same counts. In the test's
    main run 86 % of the counts are batched.
  - The gain depends on whether the compiler vectorises the loops over
    the shifts, which needs the target's vector instructions
    (-march=native, -xHost; NEON is always there on arm64). Here (GCC 13,
    `benchmark_count`, n = 4000, ns per row and shift, fastest of 5):
    without -march: count 13.5, W = 4 12.3, W = 8 12.0 (1.1 times); with
    -march=native (AVX-512): count 14.2, W = 4 6.3, W = 8 5.0 (2.8
    times); Clang 18 the same (4.7 at W = 8). The bisection of the stage
    (2 processes of one thread, S12a -> S12b, s, three runs each): without
    -march no change beyond the noise (test matrix n = 3000 about 2.0 ->
    2.0; cluster 1e-14 n = 1500 0.50 -> 0.49; all scales 0.23 -> 0.21);
    with -march=native test matrix 2.2 -> 0.94, cluster 1e-14 0.56 ->
    0.23, all scales 0.25 -> 0.10 (2.3 to 2.4 times).
  - The vectoriser is fragile: `negativeRatio ^= exchange ? 1 : 0`
    instead of `^= static_cast<int>(exchange)`, or a `bool` flag instead
    of an `int`, and GCC no longer vectorises (10.5 instead of 6.1 ns
    at W = 4). The kernel's comment says so; `benchmark_count` shows it.
  - Tests: `test_pentadiagonal_kernels` check 1b, `countBatch` against
    `count` for W = 1, 2, 4, 8 in double at T's eigenvalues and the
    doubles next to them, at the diagonal entries (a first pivot exactly
    zero) and at the clear shifts, and in double-double (W = 4) and
    quad-double (W = 2) at the clear shifts: 134620 counts, all equal
    (mutations, `>=` in the exchange or no pivmin, fail it).
    `test_bisect_and_inv_iter` prints the share of batched counts and
    requires some; check 7 (the brackets against `bracketAlone`, which
    uses `count`) now also compares the two kernels on real midpoints.
    `benchmark_count` (new; a small run is the test `count_benchmark`)
    measures count against W = 2, 4, 8 and fails if a count differs.
  - Kon's review: OK; all tests pass on macOS and the workstation.
  - Kon's `benchmark_count` (ns per row and shift, count / W = 2, 4, 8;
    no count differs anywhere): workstation, -O3 -march=native, g++
    9.73 / 8.64, 5.75, 3.54 (2.75 times at W = 8); icpx 15.06 / 11.21,
    9.87, 8.66 (1.74 times); icpx at -O2 15.83 / 8.92, 6.08, 6.85; macOS
    (Intel laptop of 2019, not representative) 15.53 / 14.65, 13.23,
    15.03. Kept, with `kCountBatch` = 8 (the best width or close to it
    with every compiler).
  - Why icpx is slower (its optimisation report, and `perf stat` on the
    whole benchmark, Kon): not branch misses, which icpx's unswitching of
    the selects into branches might have caused (8.5 million against
    g++'s 8.3 million), but blocked store forwarding: 70.2 million
    `ld_blocks.store_forward` against 30.4 million, at 2.10 against 1.51
    billion cycles (5.5 against 4.3 billion instructions). icpx
    vectorises the 4- and 5-entry loops over the small arrays `row` and
    `pivot` that were just written entry by entry, so the vector loads
    wait for the stores; this costs the plain `count` as much as the
    batched one. In the batched kernel at -O3 icpx also does not
    vectorise the loop over the shifts and spills registers (W = 8).
    Not tuned now: the code is right with every compiler and the
    batching gains with all of them. Whether it matters is seen in S13
    on the cluster (icpx on Intel, AOCC, upstream LLVM like Clang 18,
    on AMD). A compiler-neutral idea for then: the entries of the row
    and the pivotal rows in named scalars instead of small arrays, which
    leaves no small loops to vectorise (g++ also has blocked store
    forwarding, fewer).
- **S12c**: the cost of the 212-bit path (Q32). Kon's review: OK; all
  tests pass on both platforms. S12 is complete; fewer counts by
  stopping early stays an idea for later.
  - The analysis of Q32 replaced the planned tree for the isolations by
    a memo of counts (Kon agreed to all three points of Q32).
  - `isolate(p, memo, statistics)`: every count looks up the memo (key:
    block, double-double or quad-double, the point after rounding to the
    type) and adds what it counts. `CountMemo` is a `std::map`; a thread's
    memo is emptied before a position once it holds more than
    `kCountMemoLimit` = 4096 points (about 0.5 MB). Counts taken from it
    are a new statistic (`countsShared`, in the BI2 log line as "more
    shared").
  - `plan()`: the 212-bit positions in contiguous ranges, process q
    taking q m / p .. (q + 1) m / p - 1 of the m positions; the threads
    take chunks of `kIsolationChunk` = 32 consecutive positions
    (schedule dynamic), each thread with one memo.
  - `groupVector()`: z = x times the reciprocal of the length in
    quad-double. Final normalisation per row and vector 525 -> 148 ns
    (cluster 1e-14). The digest of the direct T (paths free) is
    unchanged, bb763f25ba563b51: it has no vector of the 212-bit path.
  - Grouping (which holds the isolations) at n = 1500, 2 processes of
    one thread: degenerate 3.2 -> 0.81 s, cluster 1e-14 0.21 -> 0.08 s,
    all scales 0.30 -> 0.17 to 0.23 s. The vectors' times are within
    this machine's noise (about 10 % today).
  - Test (`test_bisect_and_inv_iter`, all groups in 212 bits, rank 0):
    every position of every group isolated with one memo for all, in
    order, and with a fresh memo: the same bits; the counts made plus
    those taken from a memo the same both ways (a fresh memo also serves
    points one isolation reaches twice); the share printed (62.5 % of
    the isolations' counts in the test) and required to be positive.
- **S13: plan** *(agreed with Kon's changes, 2026-12-15: Q36 to Q39)*.
  Runs at scale, batched with what is left of A0.3 (N1 AOCL on the AMD
  nodes, N3 block sizes; N2's placement only as far as a square grid
  leaves a choice).
  - *Goals.* (1) BI2 at the production size, n = 575000 on at most 1920
    cores: memory per process against 6.4.3, time per stage, accuracy.
    (2) The data for the users' choice between the stages (no automatic
    choice, Q36) and for whether the D&C stays. (3) The tuning numbers
    of 6.4.6, point 3. (4) A0.3's baseline on the test queue and the
    cluster.
  - *The square grid.* Kon's production code demands it, so every run
    uses one: p = q^2 processes of t threads, e.g. one Intel node (64
    cores) 16 x 4 or 64 x 1; 6 AMD nodes (576 cores) 144 x 4; 20 AMD
    nodes 900 x 2 (1800 of the 1920 cores) or 400 x 4 (1600). Kon picks:
    400 x 4 (Q40: BI2 does not fit as 900 x 2; four threads per process
    also give BLAS more threads).
  - *Queues* (Kon, Q39): `dev_cpu_il` (Intel, 8 nodes of 64 cores and
    249600 MiB, 30 minutes) for the small runs; `cpu` (AMD, 96 cores and
    380000 MiB per node, 72 hours) for the large ones. The two
    architectures differ; accepted. The memory: use nearly all of it,
    adapt if a job is killed for memory.
  - *Known from Varuna* (test matrix, 2 x 2 x 2, pinned): the stages
    cross at n of about 6300 (n = 6000: D&C 3.66 s, BI2 3.81 s;
    n = 7032: 5.64 s and 5.18 s; n = 10000: 14.9 s and 10.3 s); between
    6000 and 10000 BI2's stage grows as n^1.96, the D&C's as n^2.75.
    Peak RSS per process at n = 10000: D&C 915 MiB, BI2 537 MiB, one
    block being 191 MiB (4.8 and 2.8 blocks, with the fixed part of MPI
    and the runtime).
  - *Kon's baseline* (the Fortran EigenExa, 2024, Intel Ice Lake, MKL,
    older versions of everything): n = 575000 in 10708 s on about 5000
    cores; and

    | n | 2560 cores | 5000 cores |
    |---|---|---|
    | 50000 | 40 s | 47 s |
    | 150000 | 553 s | 273 s |
    | 250000 | 3300 s | 1007 s |
    | 350000 | 5772 s | 2562 s |

    On 5000 cores the time grows as n^3 from 150000 on (350000 to
    575000 predicts 11360 s, measured 10708).
  - *What the time will be* (a model, to be checked in S13d). The
    reduction reads (2/3) n^3 bytes, 1.3e17 at n = 575000, at the
    machine's read bandwidth (5.2.5: Varuna's v := A u runs at it). 20
    AMD nodes at an assumed 0.6 TB/s each (to be measured with
    `--bandwidth`) need about 3 hours for it, which is already Kon's
    baseline; the back-transformation's 2 n^3 = 3.8e17 flops add 1.5 to
    2 hours, BI2 minutes (6.4.3). So 4.5 to 6 hours on 1920 cores.
    *Kon's target* (2026-12-15): the baseline per core, i.e. no slower
    than 10708 s x 5000 / 1920 = 27900 s, about 7.7 hours, at
    n = 575000 on 1920 cores; the model is within it. The reduction is
    bound by the memory bandwidth, so the target depends mostly on the
    nodes' bandwidth (S13c, S13d measure it); fewer bytes per pair (N5,
    N6, noted in 5.2.4) would be the lever if it is missed.
  - *A second cluster* (Kon, later, after the work in progress): 23
    Intel nodes of 112 cores and 256 GiB, 2576 cores, 24 hours. At
    n = 575000 BI2's 2 blocks take 4930 of its 5888 GiB.
  - **S13a** (workstation, code, for review): the default and the
    preparations, so that nothing in a cluster job fails after hours of
    waiting for something a workstation can tell.
    1. BI2 the default (Q36): `Options::pentaEigensolver =
       BisectAndInvIter`; the D&C stays an option; the tests that rely
       on the default keep testing both stages explicitly.
       *Step S13a1 (done: Kon's review OK, the tests pass on macOS and
       Varuna, 2026-12-15).* `PentaSolver.hpp`: the default
       and its documentation. Tests: `test_penta_solver` names the D&C
       in its cases (BI2 follows each, as before) and in its
       `--log-timings` and `--lp64-limit` modes (the latter is the
       D&C's limit; with BI2 the sandbox's LP64 build went on to solve
       n = 46400 and ran out of memory: BI2's limits are S13a3's
       audit), and checks that the default is BI2;
       `test_large_leading_dimension` takes `--penta-eigensolver dc|bi2`
       and runs with both (`large_leading_dimension.dc.np*`, `.bi2.np*`;
       before only the D&C). `benchmark_solver`: without
       `--penta-eigensolver` the library's default (bi2), with `--impl
       reference` dc; its accuracy tests (`penta_accuracy`,
       `reference_accuracy`) name dc, as they meant it. README.
    2. `benchmark_solver --dryrun` (Kon's name, as in his production
       pipeline): no solve. It prints per process the sizes of A and Z
       (ld x column capacity) and of each stage's workspace (reduction,
       back-transformation, the D&C with Q, BI2's fixed parts and its
       exchange buffers), their peak, and, with `--memory-per-process
       GIB`, whether it fits. The stages give their workspace sizes as
       static functions (as `QLayout`).
       *Step S13a2 (done: Kon's review OK, the tests pass on macOS and
       Varuna, 2026-12-15; the code stays as it is, Q40, Q41).* A new
       public function: `static PentaSolver::MemoryEstimate
       PentaSolver::memoryEstimate(n, processes, threads, options)`,
       the estimate of the process with the largest peak, in bytes, by
       part: `matrices` (A, Z), `eigenvalues`, `band` (d, e and the
       shifted e, held through all stages), `reduction`,
       `pentaEigenproblem`, `backTransformation`; `solver()` = band +
       the largest stage, `peak()` = all; `inputDependent` with BI2.
       Static, allocates and communicates nothing, so one process can
       check a job of 960 (the grid is the constructor's, `rowsFor`).
       Each stage has `static std::size_t workspaceBytes(const GridPlace
       &, n, ...)`, next to its constructor so that the two change
       together; `GridPlace` (new, `ProcessGrid.hpp`) is a grid
       position without communicators (`ProcessGrid::place()`).
       - Counted: every buffer the stage allocates (its members and the
         largest of its transient vectors): the reduction's panel and
         vectors with `VectorRedistribution`'s buffers and C2's panel
         rows; the back-transformation's (its block buffers only where
         there are blocks, n >= mb + 2); the D&C's `m_work` whole (see
         Q41), `m_iwork`, the deflation's arrays, the leaves' `dsyevd`
         work, the threads' Loewner factors, `TreeReduction`'s buffers,
         `sort()` and `redistribute()`'s lists; BI2's arrays of all
         positions (the isolations as if every position took the 212-bit
         path), per thread its dearest path (the block path with up to
         `kBlockPathCap` vectors within `kBlockBudget`, else the net's
         `kNetBlock` quad-double vectors), the rounds' three buffers
         (`kRoundShare kExchangeBatch` vectors plus the largest item,
         taken as `kBlockPathCap`) and the moves' buffers. Not counted:
         MPI, BLAS, LAPACK, ScaLAPACK (pdgemm's buffers), the debug
         builds' `checkNets`.
       - `benchmark_solver --dryrun [--processes P] [--threads T]
         [--memory-per-process GIB]`: the table and a `RESULT dryrun`
         line (`*_mib` keys, `input_dependent`, with a limit `limit_mib`
         and `fits`); exit code 1 if it does not fit. Only with `--impl
         penta`; the arrays of `--check` and `--spectrum` not counted.
         Tests `penta_dryrun.{dc,bi2}` (n = 575000, 960 x 2, from one
         process) and `.limit` (5 GiB: `fits=0`).
       - Test `test_memory_estimate` (`memory_estimate.np{1,2,4}`, and
         `.np{1,4}.threads2`): replaces the global operator new and
         delete (`HeapCounter`: bytes alive, their peak), solves the
         test matrix at n = 1 .. 1000 and the cluster 1e-10 and pairs
         1e-12 spectra at n = 600 with both stages, and checks the heap's
         peak during `solve()` (maximum over the processes) <= the
         estimate's `solver()` + 1 MiB. In the sandbox, measured /
         estimated: the D&C 0.98 to 1.00 from n = 37 on (0.8 at n = 1);
         BI2 0.3 to 0.7 (it is a bound: every thread on its dearest
         path, the rounds full).
       - *What it says for S13d* (MiB per process; the AMD node has
         380000 MiB):

         | n = 575000 | A + Z | T, BI2 | T, D&C | peak BI2 | per node | peak D&C | per node |
         |---|---|---|---|---|---|---|---|
         | 900 x 2 (45/node) | 5635 | 3914 | 11380 | 9575 | 421 GiB | 17041 | 749 GiB |
         | 400 x 4 (20/node) | 12671 | 5109 | 25461 | 17806 | 348 GiB | 38158 | 745 GiB |
         | 1600 x 1 (80/node) | 3193 | 3317 | 6449 | 6536 | 511 GiB | 9669 | 755 GiB |

         (Node: 371 GiB.) The D&C does not fit on 20 nodes in any
         shape, also with only its touched pages (Q41). BI2 fits as
         400 x 4 (with 23 GiB to spare for MPI and the rest), not as
         900 x 2: its estimate there is 3.9 GiB per process, of which
         the rounds' buffers are about 2.5 GiB, a part that grows with n but
         not with p (Q40). At n = 50000 on one Intel node (S13c 1):
         64 x 1 BI2 905, D&C 1817 MiB per process; 16 x 4 2886 and
         7225: both fit.
    3. An audit of the 32-bit limits at n = 575000 and 1000000 on 400
       to 1920 processes: every MPI count (an `int`), the ScaLAPACK
       descriptors and BLAS integers (ILP64 build required: n^2 >
       2^31). Where a limit can be exceeded, a check at the start, as
       the D&C's `checkIntegerLimits`, so that the job stops at once
       with a message.
       *Step S13a3 (for Kon's review).* The audit, over `src/`:
       - *MPI.* Every message goes through `MPI` (`MPI.hpp`, D6): 64-bit
         counts and displacements, the MPI-4 large-count functions or
         chunks of 2^28 elements; no other MPI call takes a count (the
         rest create and free communicators). The largest messages at
         n = 575000 on 400 processes: the D&C's redistribution (a local
         block, 8.3e8 doubles, above the chunk limit: large count or
         chunks), BI2's rounds (at most 256 n = 1.5e8). Nothing to do.
       - *Message tags.* `TreeReduction` (the D&C's sums and products)
         tags with the receiver's rank in the grid, as the reference;
         MPI guarantees tags up to 32767 only. New: the D&C's
         `checkIntegerLimits` compares p - 1 with `MPI_TAG_UB` (the
         sandbox's Open MPI: 2^31 - 1, so not testable here; were an
         MPI's bound below p - 1, the D&C now stops at once with a
         message, before the reduction). The other point-to-point
         messages (the D&C's column exchanges) use one fixed tag; BI2,
         the reduction and the back-transformation use collectives only.
       - *BLAS, LAPACK, ScaLAPACK.* Every integer argument of the
         reduction, the back-transformation and BI2 is at most n, a
         local dimension, the block size or a leading dimension (`lda`,
         `ldz`, and the stages' own `ldv`, all at most about ld), all
         converted with `Lapack::toInt` or bounded by those that are;
         offsets into arrays are computed in `Index` and passed as
         pointers. The one product of two dimensions is PBLAS's
         addressing of the D&C's local Q (`checkIntegerLimits`, step
         6.0). New: `PentaSolver::solve` checks n itself up front
         (BI2's block path passes the block's rows to `dgeqrf`; before,
         that was checked only there). BI2 has no other LP64 limit: an
         LP64 build serves it at any size the memory allows.
       - *Where LP64 ends* (the D&C's local Q, 2^31 elements; by
         `QLayout`): n = 575000 needs p >= 196 (p = 144: 2.30e9),
         n = 1000000 needs p >= 484 (p = 400: 2.51e9) on square grids.
         S13d's 400 x 4 at n = 575000: 8.3e8, so LP64 would do even for
         the D&C; ILP64 is needed only for the D&C below those p.
       - *`int` in the code.* The remaining `static_cast<int>` are ranks,
         grid coordinates and step counts; nothing derived from n.
       - *The benchmark.* `--check` without `--check-samples` runs
         `pdgemm` on A and Z, whose local arrays PBLAS addresses in
         `Lapack::Int`: with LP64 libraries and a local array of 2^31
         elements or more it now fails at the start (before allocating),
         suggesting `--check-samples`; test `benchmark_check_lp64_limit`
         (n = 46400 on one process, LP64 builds only).
       - Unchanged: the test support's `Verification` (its `Lapack::Int
         m = n` narrows only for n >= 2^31).
  - **S13b** (workstation, Kon): the crossover at small n, for the
    documentation of the choice. n = 1000 .. 10000 (step 1000), both
    stages, the test matrix and two spectra (`--spectrum cluster_1e-10`,
    `rank_5`: the D&C's deflation against BI2's 212-bit path), pinned.
    About 20 minutes.
    *Step S13b (done, 2026-12-16).* `prototype/bench/crossover.py`: `run`
    calls `benchmark_solver` for every n, matrix and method (both methods
    of a pair one after the other), with `--log-timings --check
    --check-samples 16`, the fastest of 3 repeats below n = 5000, and
    appends to a log (a stopped sweep resumes after its last run);
    `analyse` prints per matrix the totals and the times of T of both
    methods, their ratios, orthogonality, the eigenvalue error, peak RSS
    and BI2's paths, and the crossover (the smallest n from which BI2
    is faster at every larger n of the sweep).
    - *A change to the plan, for Kon:* cluster_1e-10 and rank_5 do not
      reach BI2's dear paths (all its eigenvalues separated; rank_5
      splits T into about n blocks), so they show only the D&C's
      deflation. The sweep adds cluster_1e-14 (a tenth of the vectors on
      the 212-bit path), double (every vector a pair of the block path)
      and degenerate (BI2's worst case: every vector on the 212-bit
      path while the D&C deflates almost everything; S12, Kon's run at
      n = 10000: 145 s against 0.93 s). In the sandbox (2 processes of
      one thread, n = 1000, totals D&C / BI2): test 0.87 / 0.86,
      cluster 1e-10 0.91 / 0.89, rank 5 0.45 / 0.44, cluster 1e-14
      0.91 / 1.02, double 0.76 / 0.79, degenerate 0.48 / 4.42 (T 0.035
      / 3.97 s). About 35 minutes on the workstation by S12's times; the
      plan's three matrices alone (`--matrices test cluster_1e-10
      rank_5`) about 12.
    - *Results* (Varuna, 2 x 2 x 2 threads, pinned, Q42a in, 2026-12-16;
      totals D&C / BI2 at n = 10000, the crossover of the totals; every
      check passed):

      | matrix | D&C | BI2 | ratio | BI2 faster from | T: D&C / BI2 |
      |---|---|---|---|---|---|
      | test | 42.0 | 37.5 | 0.89 | 7000 | 14.9 / 10.4 |
      | cluster_1e-10 | 43.4 | 37.9 | 0.87 | 6000 | 16.3 / 10.8 |
      | rank_5 | 27.5 | 27.2 | 0.99 | 1000 | 0.43 / 0.12 |
      | cluster_1e-14 | 40.2 | 45.6 | 1.13 | (not up to 10000) | 13.2 / 18.5 |
      | double | 37.6 | 36.8 | 0.98 | 10000 | 10.5 / 9.8 |
      | degenerate | 27.9 | 115.6 | 4.14 | (not up to 10000) | 0.93 / 88.5 |

      Peak RSS per process at 10000: D&C 886 to 923 MiB, BI2 538 to
      546 MiB (all matrices). Orthogonality: D&C 3.8e-17 to 9.8e-17,
      BI2 3.7e-17; eigenvalue errors of both 1e-16 to 2.3e-14 (the D&C's
      largest on cluster_1e-14).
    - *Model* (from 8000 to 10000): reduction and back-transformation,
      the same for both, grow as n^3.03; BI2's T as n^2 (1.94 to 2.02:
      its vectors cost O(n) each); the D&C's T as n^2.8 where it does
      not deflate (test, clusters, double: its pdgemm) and as n^1.9
      where it deflates almost everything (degenerate). So:
      cluster_1e-14 crosses at about 15000 (T 41 / 42 s; predicted at
      20000: totals 307 / 291 s, ratio 0.95); double at 10000, ratio
      0.89 at 20000. degenerate has no crossover: BI2's T stays about
      95 times the D&C's, but its share of the total falls as 1/n, ratio
      2.6 at 20000, 1.6 at 50000, 1.3 at 100000, 1.06 at 575000 (one
      node's rates; on the cluster the 212-bit path parallelises
      perfectly while the reduction communicates, so likely less).
    - *The model checked at 15000 and 20000* (Varuna, the same setup;
      totals D&C / BI2, predicted in brackets):

      | matrix | 15000 | 20000 |
      |---|---|---|
      | cluster_1e-14 | 131.7 / 133.2 (132 / 133) | 310.3 / 290.4 (307 / 291) |
      | degenerate | 93.6 / 290.2 (93 / 290) | 220.9 / 571.0 (220 / 570) |

      Within 1 %. cluster_1e-14 crosses between 15000 and 20000 (ratio
      1.01, then 0.94); degenerate: ratio 3.10, then 2.58, BI2's T 94
      times the D&C's at both. Peak RSS at 20000: D&C 3245 to 3260 MiB,
      BI2 1756 MiB per process. Every check passed.
    - *Conclusion (S13b, Kon):* BI2 stays the default. It is faster from
      n = 6000 to 7000 on on every matrix whose spectrum is not
      degenerate, from about 15000 on with tight clusters (a tenth of
      its vectors on the 212-bit path), takes about half the D&C's
      memory, and had no accuracy problem in any variant (Q42). The D&C
      is an advanced option for spectra known to be highly degenerate:
      there BI2's extra time falls only as 1/n of the total (by the
      model 2.6 times at 20000, 1.3 at 100000, 1.06 at 575000 on one
      node's rates).
    - Why degenerate still matters for the choice of the default: BI2's
      extra cost there is the 212-bit path, O(n^2) work (about 9 us per
      row and vector, Q32), while the solve is O(n^3); its share shrinks
      with n. At n = 575000 on 1600 cores the worst case would add about
      575000^2 x 9 us / 1600 = 31 minutes to a solve of about 5 hours.
      The sweep shows where the two meet on the workstation.
    - *Found by the sweep (Varuna, 2026-12-15): the D&C's accuracy depends
      on MKL's code path.* cluster_1e-10, n = 1000, 2 x 2 grid, 2 threads,
      `--check-samples 16`, without `MKL_CBWR` (residual / orthogonality
      / eigenvalue error; each configuration the same bits run after run):

      | variant | residual | orthogonality | eigenvalue error |
      |---|---|---|---|
      | one solve | 2.7e-15 | 1.2e-16 | 8.9e-16 |
      | `--repeat 2` or `3` | 1.5e-09 | 1.0e-09 | 1.3e-10 |
      | `--repeat 3 --log-timings` | 1.0e-13 | 1.1e-12 | 2.6e-14 |
      | the same, `MKL_ENABLE_INSTRUCTIONS=AVX2` | 7.3e-09 | 8.2e-09 | 5.9e-13 |
      | the same, one thread | 3.6e-14 | 2.4e-13 | 4.3e-15 |
      | the same, `MKL_CBWR=COMPATIBLE` (also `,STRICT`) | 2.8e-15 | 1.3e-16 | 6.7e-16 |
      | BI2, `--repeat 3 --log-timings` | 2.2e-15 | 5.8e-17 | 8.9e-16 |

      Nothing in the solver reads memory it did not write (in the
      sandbox: Z, w and the D&C's workspace filled with NaN before each
      solve, `MALLOC_PERTURB_`: the same bits); the sandbox's reference
      LAPACK is accurate in every variant. What changes between the
      variants is the heap, so the alignment of the arrays the D&C hands
      to MKL, and MKL chooses its code path by it (the reason for
      `MKL_CBWR`). The eigenvalues are wrong too, so the fault is where
      they are computed: most likely MKL's `dlaed4` (the secular equation;
      here 100 poles 2e-12 apart, terms of about 1e12 that cancel), not
      yet proven (Q42). *Wrong guess, see Q42: Netlib's `dlaed4` fails
      the same way; the cause is MKL's `dnrm2`, whose bits differ
      between the processes, and the fix is our own norm.* Why the tests never showed it: every CTest test
      runs with `MKL_CBWR=COMPATIBLE` (`EIGENEXA_TEST_MKL_CBWR`, for the
      bit-for-bit comparisons with the reference), the one setting that
      hides it. BI2 calls no `dlaed4` and is accurate in every variant.
  - **S13c** (`dev_cpu_il`: Intel Xeon Platinum 8358, 64 cores and
    249000 MiB per node, hyperthreading on, at most 8 nodes, 30
    minutes; planned with Kon, 2026-12-16). Goals: the time model on
    real nodes (the node's bandwidth, the scaling from 1 to 8 nodes, the
    communication's share per stage), `--dryrun` against the measured
    peak, the block sizes and the threads per process, and from all of
    it S13d's forecast. Times below by Varuna's rates per core (an
    Ice Lake node's about 300 GB/s is Varuna's per core) with perfect
    scaling; memory is no limit here (`--dryrun`, BI2: 40 to 76 GiB of
    the node's 243), time is.

    | run | nodes | p x t | n | method, options | tests | model |
    |---|---|---|---|---|---|---|
    | C1a | 1 | 16 x 4 | 50000 | bi2 | bandwidth, the baseline; pinning (`I_MPI_DEBUG=4`) | 8 min |
    | C1b | 1 | 16 x 4 | 50000 | dc | the same | 10 min |
    | C1c | 1 | 64 x 1 | 50000 | bi2 | processes against threads | 8 min |
    | C2a | 4 | 64 x 4 | 100000 | bi2 | 4 nodes | 15 min |
    | C2b | 4 | 64 x 4 | 100000 | dc | the same | 19 min |
    | C2c | 4 | 64 x 4 | 100000 | bi2, `--order R` | the placement (N2, as far as a square grid allows) | 15 min |
    | C3a | 8 | 256 x 2 | 120000 | bi2 | 8 nodes (no square grid of 4 threads fills them) | 15 min |
    | C3b | 8 | 64 x 8 | 120000 | bi2 | the same, 8 threads | 15 min |
    | C4a | 1 | 16 x 4 | 50000 | bi2, `double` | the block path across processes | 8 min |
    | C4b | 1 | 16 x 4 | 50000 | bi2, `degenerate` | the 212-bit path across processes (its balance) | 13 min |
    | C5a to C5d | 1 | 16 x 4 | 50000 | bi2, `--mf` 32, 64; `--mb` 64, 256 | N3 | 8 min each |

    n = 120000 on 8 nodes, not 150000 (Kon): 150000 needs about 25
    minutes by the model. Each run is one job: `--dryrun` with
    `--memory-per-process` (the node's `--mem` over its processes; the
    job stops if it does not fit), then the solve with `--log-timings
    --check --check-samples 16 --bandwidth`, without `MKL_CBWR`. The
    build: `EIGENEXA_ARCH=icelake-server` (explicit, so the login node's
    processor does not matter), MKL, ILP64. The job and submit scripts
    are Kon's (private, outside the repository); the tables come from
    `prototype/bench/cluster_summary.py`: per run the stages, the
    reduction's v := A u rate against the run's own triad bandwidth, the
    communication's share of the reduction, the back-transformation's
    rate, both normalised to cores x seconds / n^3 (constant under
    perfect scaling), peak RSS against `--dryrun`, residual,
    orthogonality, and BI2's parts and paths.
    *Ran on another cluster* (2026-12-17; the first was taken offline):
    CfCA XD2000's test queue, Intel Xeon Platinum 8480+ (Sapphire Rapids), 112
    cores and 256 GiB per node, up to 40 nodes, 30 minutes; Kon's
    adaptation (7 threads per process, 16 per node; C1c 100 x 1; C3 on
    16 nodes; `srun`), `EIGENEXA_ARCH=sapphirerapids`, a newer CMake
    installed locally and a GCC >= 10 for ICPX's libstdc++ (`<compare>`,
    `<numbers>`). Times in s; "red", "BT": cores x s / n^3 x 1e12:

    | run | nodes | p x t | n | what | total | reduction | T | BT | v := A u GB/s (of triad) | comm | red | BT |
    |---|---|---|---|---|---|---|---|---|---|---|---|---|
    | C1a | 1 | 16 x 7 | 50000 | bi2 | 285.8 | 205.4 | 24.4 | 56.0 | 493 (102 %) | 3.7 % | 184 | 50 |
    | C1b | 1 | 16 x 7 | 50000 | dc | 410.3 | 205.5 | 149.9 | 54.8 | 493 (102 %) | 3.6 % | 184 | 49 |
    | C1c | 1 | 100 x 1 | 50000 | bi2 | 331.4 | 237.8 | 25.0 | 68.4 | 422 (97 %) | 42.7 % | 190 | 55 |
    | C2a | 4 | 64 x 7 | 100000 | bi2 | 559.9 | 424.0 | 24.5 | 111.0 | 1976 (102 %) | 7.3 % | 190 | 50 |
    | C2b | 4 | 64 x 7 | 100000 | dc | 834.7 | 423.9 | 298.5 | 112.0 | 1976 (102 %) | 7.2 % | 190 | 50 |
    | C2c | 4 | 64 x 7 | 100000 | bi2, order R | 559.5 | 421.5 | 24.5 | 113.2 | 1979 (102 %) | 6.0 % | 189 | 51 |
    | C3a | 16 | 256 x 7 | 120000 | bi2 | 259.9 | 197.0 | 9.6 | 52.9 | 8137 (105 %) | 14.1 % | 204 | 55 |
    | C3b | 16 | 64 x 28 | 120000 | bi2 | 472.7 | 392.1 | 11.5 | 68.6 | 3748 (49 %) | 15.2 % | 407 | 71 |
    | C4a | 1 | 16 x 7 | 50000 | bi2, double | 283.4 | 204.8 | 22.0 | 56.6 | 493 | 3.8 % | 184 | 51 |
    | C4b | 1 | 16 x 7 | 50000 | bi2, degenerate | 445.8 | 205.1 | 185.3 | 55.4 | 492 | 4.0 % | 184 | 50 |
    | C5a/b | 1 | 16 x 7 | 50000 | bi2, mf 32 / 64 | 293.0 / 283.1 | 212.5 / 203.2 | | | | | 190 / 182 | |
    | C5c/d | 1 | 16 x 7 | 50000 | bi2, mb 64 / 256 | 299.7 / 285.0 | | | 69.8 / 55.1 | | | | 63 / 49 |

    Every check passed (residual 4.6e-15 to 9.0e-15, orthogonality
    1.3e-17 to 9.0e-17; without `MKL_CBWR`). Peak RSS against
    `--dryrun`: BI2 0.55 to 0.93, D&C 0.73, but 1.41 for C1c (100
    processes per node: about 300 MiB per process the estimate leaves
    out, MPI's own).
    - *The reduction* runs at the node's triad bandwidth (about 485 GB/s
      per node, 4.3 GB/s per core): v := A u, about 82 % of it, cannot
      go faster with this algorithm. It scales: cores x s / n^3 184 on
      1 node, 190 on 4, 204 on 16 (the communication's share 3.7, 7.3,
      14.1 %). Placement (`--order R`) changes nothing.
    - *Threads:* 100 x 1 spends 43 % of the reduction communicating;
      64 x 28 halves v := A u's bandwidth (49 % of triad): a process of
      28 threads spans more than one NUMA domain (8480+: 56 cores per
      socket; first touch puts its block on one). 7 threads per process
      is right here; on another node, at most a NUMA domain's cores.
    - *Block sizes:* mf 64 1 % faster than 48 (within the noise; 32 3 %
      slower); mb 128 = 256, 64 25 % slower in the back-transformation.
      The defaults stay.
    - *Back-transformation:* 4.5 TFLOP/s per node (about 62 % of the
      8480+'s FP64 peak at base clock), 18.0 on 4 nodes, 65.4 on 16
      (91 %).
    - *BI2's paths* (`cluster_summary.py` reading the `.err` files):
      double all 50000 vectors on the block path; degenerate 49673 on
      the 212-bit path; the others all separated.
    - *T:* BI2's time scales as n^2 / p (24.4 s at 50000 on 1 node,
      24.5 s at 100000 on 4, 9.6 s at 120000 on 16); the D&C's as
      n^3 / p (149.9, 298.5 s): at 100000 on 4 nodes it is 12 times
      BI2's, a third of the total. degenerate: BI2's T 185 s (7.6
      times its normal 24; on Varuna 95 times the D&C's T); the total
      446 s against the D&C's about 265 s (205 + 56 + a few seconds of
      deflated T): ratio about 1.7, the model's 1.6 for 50000.
    - *n = 575000 on this cluster* (see Q43): A and Z take 4.81 TiB, so
      at least 20 of its nodes for them alone; on 23 nodes (2576 cores),
      361 x 7 (19 x 19, 16 per node): A + Z 219 GiB of the node's 250,
      about 1.9 GiB per process left for the band, BI2 (its estimate:
      6.7 GiB, its realistic need about 2 GiB: two round buffers of 128
      vectors of n doubles, 7 threads' separated path), MPI. Does not
      fit as it is. Time by these rates (red 204 to 215, BT 55, BI2's
      T 1.1e-6 cores x s / n^2): reduction 4.3 to 4.5 h, BT 1.2 h, T 2.5
      min: 5.4 to 5.7 h on 2527 cores, against the per-core parity of
      10708 x 5000 / 2527 s = 5.9 h (on a different machine than 2024's).
  - **S13d** (`cpu`, AMD; one submission each, after S13c):
    1. a step up: n = 200000 on 6 nodes (576 cores), both stages, plus
       BI2 at 300000; N1 (MKL against AOCL) here;
    2. the goal: n = 575000 with BI2 on 20 nodes as 400 x 4 (Q40),
       `--check` with a few
       samples, after `--dryrun` says it fits; then 250000 and 350000
       on the same nodes, for Kon's table.
    From each run: the stage times against the model above, the
    communication's share per stage, peak RSS against `--dryrun` and
    6.4.3, residual and orthogonality, BI2's path statistics.
    *Changed (2026-12-18):* the AMD cluster is offline; S13d runs on
    CfCA XD2000's 512 GiB queue (Xeon 8480+, 459 GiB per job and node, 24 h;
    Kon checked the queue, so no step up first): n = 575000, BI2, 23
    nodes, 361 x 7 (19 x 19, 16 processes per node, 2527 cores),
    `--log-timings --check --check-samples 16 --bandwidth` after
    `--dryrun` (17.5 GiB of 28.2 per process, 0.5 GiB per process kept
    for MPI); 10 h requested, the model says 5.4 to 5.7 h, the per-core
    parity 5.9 h. Job script Kon's (private), from the S13e code.
    *Result (2026-12-20, job 367709):* 18653 s = 5.18 h (the model
    5.4 to 5.7 h). Residual 1.1e-14, orthogonality 1.2e-17 (16 samples).
    Peak RSS 15288 MiB per process (`--dryrun`: 17903, 0.85; of 28867).

    | stage | s | share | cores x s / n^3 x 1e12 (S13c, 16 nodes) |
    |---|---|---|---|
    | reduction | 14262.5 | 76.5 % | 189.6 (204.3) |
    | BI2 | 157.0 | 0.8 % | |
    | back-transformation | 4232.9 | 22.7 % | 56.3 (54.8) |

    - Reduction: v := A u at 10808 GB/s, 102 % of the run's triad
      (10570 GB/s, 468 per node); rank 0's parts: multiply 11677,
      trailing 1735, panel 225, communication 626 s (4.4 %). The
      summary's maxima over the processes show communication up to
      6610 s: waiting, most likely of the last node's 9 processes, whose
      larger share of the node's bandwidth finishes their multiply early.
    - BI2: 55 rounds, at most 29 vectors per process and round (S13e's
      prediction); bisection 54, vectors 83 to 86, exchange 20 to 25 s;
      all 575000 eigenvalues separated.
    - Back-transformation: 89.8 TFLOP/s; products 1689 to 1773, update
      2163 to 2313, gather 180 to 854, allreduce 200 to 393 s (rank 0 /
      maximum).
    - Against 2024's baseline: 4.71e7 core-seconds against 5.35e7
      (10708 s on 5000 cores): 0.88, 12 % fewer per core (another
      machine: a comparison, not a proof).
    - The original goal (n >= 575000 on <= 1920 cores) fits on this
      queue: 256 x 7 = 1792 cores on 16 nodes, `--dryrun` 23.1 GiB of
      28.2 per process; by this run's core-seconds 7.3 h, below the
      7.75 h of per-core parity at 1920 cores.
  - *Decisions after S13* (Kon): whether the D&C stays (as an option
    and as the tests' reference) or goes; a second safety net (Q26);
    the next levers (N5, N6 for the reduction's bytes, against the
    baseline; C4, C8, C10 for the communication, as the runs show).
    *Decided (Kon, 2026-12-21):* the D&C stays (an option; the fallback
    BI2's message names); A0.3's AMD part out of scope for now; C4,
    C8, C10 dropped (S13d: the reduction's communication 4.4 % on rank
    0, the back-transformation's gather and allreduce 2 to 6 %); Q26
    deferred indefinitely, a known limitation; next PORT's phase 9 (the
    public interface), then N6 (its plan above). The short name "B&II"
    becomes "BI2" (6.4.2, after "Renamed after S11"). The library prints only
    with `Options::logTimings` (and a fatal error's message before
    `MPI_Abort`); no finer control: a program that needs one replaces
    `Log`.

## 7. Open questions

## 8. Resolved questions

- **Q43** BI2's memory for n = 575000 on CfCA XD2000 (S13c): Q40 again, now
  binding. With 256 GiB and 112 cores per node, A and Z leave about
  1.9 GiB per process on 23 nodes (361 x 7). BI2 needs about 2 GiB
  there (its estimate, a bound, 6.7 GiB): the rounds' two buffers
  (`kRoundShare kExchangeBatch` = 128 vectors plus an item, n doubles
  each: 1.2 to 2.4 GB) and, per thread, its path (separated: about
  146 n bytes, 84 MB; the bound counts the block path's
  `kBlockBudget`, 512 MiB, per thread). Proposed (S13e, small): (1)
  the rounds' buffers by bytes (a process's vectors per round at most
  max(threads, kRoundBudget / (8 n)), kRoundBudget about 256 MiB: 58
  vectors at 575000; about twice as many rounds, now about 25 at 361
  processes), (2) the block path's budget per process, shared by its
  threads (a group waits for budget rather than taking 512 MiB per
  thread), (3) the estimate follows both. BI2's realistic need at
  575000 then about 1.3 GiB (two buffers of 268 MB, 7 x 84 MB, 190 MB
  of positions), its bound about 1.8 GiB: 361 x 7 fits, with 0.1 to
  0.6 GiB per process for MPI (C1c: about 0.3) — tight. Together with
  (or instead of) it: fewer, larger processes, 169 x 14 on 22 nodes
  (8 per node, if a NUMA domain has 14 cores; C3b's 28 threads
  spanned two): half the per-process costs per node. Kon?
  *Update (2026-12-18):* not binding on CfCA XD2000 after all. The queue for
  S13d has 512 GiB installed per node (the documentation's "256 GB"
  is wrong in most places): Linux sees 503 GiB (540.2e9 bytes; the rest
  firmware and kernel), Slurm grants at most `--mem=470000` MiB (459
  GiB; the rest for the system). 23 nodes: 10.3 TiB. 361 x 7 has 28.2
  GiB per process (0.5 GiB kept for MPI), and `--dryrun`'s bound fits
  up to n of about 700000 (peak 28386 MiB at 700000; 750000 does not);
  with BI2's realistic need (about 2 GiB) up to about 780000. Time by
  S13c's rates: about 10 h at 700000, 14 h at 780000 (n^3), within
  the 24 h. Q43's change would lift the bound towards the realistic
  limit; not needed for 575000. Open whether to do it (a general
  library: BI2's buffers grow with n, not with n / p).
  *Kon (2026-12-18): do it now* (his concern, the performance: the
  rounds below n of about 262000 are unchanged; at 575000 on 361
  processes about 55 instead of about 25, as many as C1a already ran
  at 50000 on 16, whose exchange took 1.5 s in all).
  *Step S13e (done: Kon's review OK, the tests pass on macOS and
  Varuna, 2026-12-18).* (1) `BisectAndInvIter::roundBatch(n,
  roundBytes)`: the vectors per process and round, kExchangeBatch (64)
  or fewer where kRoundShare of them of n doubles exceed `roundBytes`,
  at least 1; `m_roundBatch` replaces kExchangeBatch in `assign()`.
  `roundBytes` is a new option, `PentaSolver::Options::
  bisectAndInvIterRoundBytes` (256 MiB, as `BisectAndInvIter::
  kRoundBytes`, a `static_assert` keeps the two equal; please check the
  API), and `benchmark_solver --bi2-round-mib M`. At 256 MiB: 64 up to
  n = 262144, 29 at 575000. (2) The block path computes in place, in
  its item's part of the round's buffer (`blockVectors`: V is z; z := V
  Y by `kInPlaceRows` = 256 rows at a time through a buffer of 256 x c),
  instead of a V of up to `kBlockBudget` per thread: no shared budget
  and no waiting needed (the earlier proposal), and the threads' paths
  cost some n doubles each. (3) `workspaceBytes` follows: at 575000 on
  361 x 7 the bound of T 3833 MiB instead of 6888 (now led by the net's
  512 n bytes per thread, 2.1 GB, and an item of the block path in both
  buffers); the peak 17.5 GiB per process. Tests: `roundBatch()`'s
  values; for every band and grid of `test_bisect_and_inv_iter`,
  `m_roundBatch = 1` gives the same bits of Z and w as the default, and
  `assign()` keeps its bounds (`checkRoundBatch`); the in-place block
  path passes the accuracy checks. Sandbox: n = 2000, double, 4
  processes: 8 rounds at the default, 500 at `--bi2-round-mib 0.01`,
  the same `digest_z`, T 1.73 / 1.72 s.
- **Q42** The D&C and MKL (S13b's finding).
  1. *Netlib's `dlaed4`* (`prototype/bench/netlib_dlaed4/relink.sh`,
     `benchmark_solver_netlib`; Varuna, the variants of S13b): fails as
     well (one solve 2.7e-15; `--repeat 2` residual 1.9e-10; `--repeat 3
     --log-timings` 9.2e-10; AVX2 3.9e-10; one thread 2.8e-09; with
     `MKL_CBWR=COMPATIBLE` 2.8e-15). Not `dlaed4`.
  2. *The reference* (`--impl reference`, the same MKL, LP64): accurate
     in every variant (2.8e-15, orthogonality 1.2e-16).
  3. *The cause* (sandbox): the D&C needs the same numbers on every
     process. Every process normalises z itself (`normaliseZ`, from the
     summed z, which is identical everywhere) with the library's
     `dnrm2`, then decides the deflation, rho and the secular equations
     of its roots from it; the processes of a grid column also normalise
     the same eigenvector of the update each (`rankOneVectors`). MKL's
     `dnrm2` sums in an order that depends on the alignment of its
     vector, and the alignment differs between the processes once their
     heaps differ (rank 0 prints; the repeats, `--log-timings`):
     different bits on different processes. In the sandbox, one ulp
     added to |z| on rank 0 only (`std::nextafter`, a temporary patch)
     gives residual 6.8e-08, orthogonality 2.4e-08, eigenvalue error
     3.7e-08 (cluster_1e-10, n = 1000, 2 x 2, 2 threads): the D&C turns
     an ulp of disagreement into 1e-8. `MKL_CBWR=COMPATIBLE` makes
     `dnrm2` the same everywhere, hence its cure; the reference is
     spared, probably because its arrays sit at the same alignment on
     every process.
  4. *Step Q42a (done: Kon's review OK, the tests pass on macOS and
     Varuna, 2026-12-16).* First try: our own norm
     (`norm2`, a plain loop) in place of both `dnrm2` calls. It broke the
     lockstep test on macOS (`divide_and_conquer.np*`: `normaliseZ`'s rho
     and z no longer the bits of the reference's `dnrm2`, and everything
     after them). Second, now: `normaliseZ` keeps `dnrm2` and broadcasts
     rank 0's |z| (a member now, collective; one broadcast of one double
     per update, two per merge: about 2 n / 64 per solve, below a second
     at n = 575000). Under `MKL_CBWR` rank 0's bits are the reference's,
     so the lockstep test holds. Sandbox, the temporary patch again (one
     ulp on one rank, before the broadcast): rank 0 4.0e-15 / 1.7e-16
     (the perturbed value, now on every process), ranks 1 and 3 the bits
     of the unperturbed run. `rankOneVectors`' `dnrm2` stays: there the
     processes of a grid column normalise the same column each, an ulp
     apart at worst, but nothing is decided from it (orthogonality about
     1e-16). Open: the same column's `dlaed4` on those processes (MKL's,
     by the alignment of its buffers) — Varuna's variants tell whether
     that matters too (they should all be accurate, with the same
     `digest_w` but for the one thread).
     New tests `penta_accuracy_without_cbwr.{cluster_1e-10,
     cluster_1e-14,pairs_1e-12,degenerate}.{dc,bi2}`: n = 1000 on 4
     processes of 2 threads, `--check --repeat 3 --log-timings`, with
     `MKL_CBWR` unset (`cmake -E env --unset`, registered after
     `eigenexa_set_test_environment`); with MKL they would have failed
     before Q42a.
  5. *Kon (2026-12-15):* no check of the processes' agreement in the
     library (the fix suffices); the accuracy tests also without
     `MKL_CBWR` (above); BI2 is not affected.
  6. *Varuna with Q42a* (`q42_variants.sh`, MKL's `dlaed4`): every
     variant accurate. Residual / orthogonality / eigenvalue error: one
     solve 2.7e-15 / 1.2e-16 / 8.9e-16; `--repeat 2` 2.8e-15 / 1.3e-16;
     `--repeat 3 --log-timings` 2.7e-15 / 1.2e-16; with AVX2 2.8e-15 /
     1.2e-16; one thread 2.7e-15 / 1.2e-16; `MKL_CBWR=COMPATIBLE`
     2.8e-15 / 1.3e-16. So the disagreement on |z| was the whole cause;
     `rankOneVectors`' per-process `dnrm2` and `dlaed4` do not matter
     measurably here. The `digest_w` differ between the variants (MKL's
     paths round differently: the eigenvalues agree to rounding, not to
     the bit), which is fine as long as the processes of one run agree.
     Resolved; S13b restarts with a fresh log (the D&C changed).
- **Q41** The D&C's `m_work`: allocated with the reference's size,
  about 4 local blocks (6.4.3 and its comment in `DivideAndConquer.hpp`:
  about 2.3 used, the rest never touched, so never resident). The
  estimate counts it whole, as the heap test measures allocations; on a
  system without overcommit it is also what the job needs. (a) Keep it
  so (a bound, the safe side), or (b) report the touched part as well
  (needs a careful bound of the merges', the sort's and the
  redistribution's offsets), or (c) allocate only that (a D&C change,
  then (a) is exact again). The D&C does not fit S13d either way; my
  preference is (a) now and (c) only if the D&C stays (S13's decision).
  Kon (2026-12-15): (a); a job should not rely on overcommit. If the
  workspace shrinks, then as (c), a real fix of the D&C's logic; not a
  priority now.
- **Q40** BI2's round buffers at scale (found by S13a2's estimate).
  Each process computes up to `kRoundShare kExchangeBatch` = 128
  vectors of a round (plus one item) and holds them twice (computed and
  packed for the alltoallv), each with all n rows of its block: 2 x 256
  x n doubles at worst, 1.2 to 2.4 GB at n = 575000, whatever p. Z's
  local block is n^2 / p doubles, so the buffers are about 512 p / n
  blocks: 0.2 of a block at n = 10000 on 4 processes, 0.8 of a
  block on 900 processes at n = 575000, and they decide whether 900 x 2
  fits on 20 nodes. Proposal (S13a2b, small): limit a process's vectors
  per round by bytes, e.g. to max(threads, kRoundBudget / (8 n)) with
  kRoundBudget about 256 MiB (at n = 575000: 58 vectors instead of 128,
  so the rounds double from about 10 to about 20: one alltoallv each,
  negligible against the vectors' minutes), and pack in place where an
  item's rows go to one process. The estimate follows. Alternatively
  keep the constants and run 400 x 4. Kon (2026-12-15): keep the code
  and run 400 x 4, which may even be better than 900 x 2: more threads
  per process for BLAS. S13d uses 400 x 4.
- **Q39** The cluster's limits (S13). Kon: `cpu_il` (Intel, 64 cores
  and 249600 MiB per node, 72 hours), `cpu` (AMD, 96 cores and 380000
  MiB per node, 72 hours), both with enough nodes for 1920 cores;
  `dev_cpu_il` (Intel, 8 nodes, 30 minutes) and `dev_cpu` (AMD, 1 node,
  30 minutes). S13c uses `dev_cpu_il`, S13d `cpu`; the difference of
  architecture is accepted. The memory left by the operating system is
  not known: use nearly all of it, adapt if a job is killed. Kon's
  baseline (Fortran EigenExa, 2024, Ice Lake): n = 575000 in 10708 s on
  about 5000 cores, and the table of S13's plan; the target is that
  time per core (Kon): at most about 27900 s on 1920 cores.
- **Q38** The matrices at scale (S13). Kon: not the production matrices
  in this phase. They may be very different, and the library is to stay
  generic for upstream; Kon tests his pipeline after this work. S13
  uses the test matrix and the tests' spectra.
- **Q37** S13a before any cluster job. Kon: yes; the option is named
  `--dryrun`, as in his production pipeline.
- **Q36** The automatic choice between the D&C and BI2 (L1). Claude
  proposed `PentaEigensolver::Automatic` with a threshold n. Kon: no
  automatic choice and no heuristics. BI2 becomes the default; the D&C
  stays a choice of the user. EigenExa is meant for large matrices
  (from about 100000), where BI2 should clearly win; at n about 10000
  other libraries (ELPA) are generally faster anyway. Both stages are
  still tested at scale (S13). Also from Kon's review of the plan: no
  sweep of grids in S13c (square grids only, as his production code
  demands).

- **Q35** The default of `EIGENEXA_ARCH` (C1). Kon proposes `NATIVE`:
  he compiles the library on the cluster for every deployment. Claude's
  view: `NONE`, with `NATIVE` in Kon's Makefiles (done). Arguments: on
  Varuna `NATIVE` gains nothing measurable (C1, "Measured"); a
  general-purpose library built with `-march=native` on a cluster's
  login node may run on compute nodes of another processor generation
  (an illegal instruction at best, other bits on some nodes at worst,
  against P7), and package builds (Spack, distributions) expect a
  portable default and set their own `-march`. For `NATIVE`: no
  forgotten flag on Kon's machines, and the gains on other compilers
  (GCC: `std::fma` and AVX-512 in the counts, 2 x in the sandbox).
  Decided (Kon): `NONE` stays the default (a login node may differ from
  the compute nodes, even if not on Kon's cluster: the library is
  generic); Kon's Makefiles keep `NATIVE` for now, possibly back to
  `NONE` for the release.

- **Q34** The timers of A0.2 (5.2.5). Claude's proposal: per stage a
  struct of part times as BI2's, in `PentaSolver::Timings` and the
  benchmark's RESULT line; (1) the reduction's parts without their
  communication, so that they add up to the stage with `red_comm`; (2)
  timers always on (the cost about 0.1 s at n = 575000); (3) the
  bandwidth measurement in the benchmark only; (4) the steps reduction,
  back-transformation, D&C, bandwidth and rates.
  Decided (Kon): (1) yes, the waiting time in `red_comm` is acceptable;
  (2) no: the parts are measured only with `logTimings`, and BI2's too,
  so that the measuring is fully on demand (later possibly under a
  `#define`, for now the flag); (3) yes; (4) yes, with one more step
  first, BI2's times only with `logTimings` (A0.2a). In the review of
  A0.2a (Kon): the stage times too, not for the cost of the timer calls
  but for the structure: the time measuring is a service operation, not
  part of the solve, and is treated the same way everywhere.

- **Q33** The reduction's dependent pairs (C12). A0.1c and A0.1d found
  three failures of `computeReflectors`, all in its handling of
  dependent pairs, inherited from the reference: a nearly dependent pair
  whose first pass cancels to s22 = 0 drops u_0 there and loses a
  remainder of about 1e-11 from T (cluster 1e-14, degenerate); A already
  tridiagonal (u_1 = 0) loses the entry u_0(L - 1), since T gets
  sigma_1 r12 = 0, and leaves A(L, column) in the panel; the unscaled
  all-ones matrix keeps reducing rounding noise, the noise shrinks to
  1e-77 and the scalars overflow (NaN; D23 only caught a negative s22).
  Claude's proposal, three rules: (1) only the second pass decides
  dependence, by s22 <= 0.5 t22 of that pass ("twice is enough": a
  vector that loses more than a factor 1/sqrt(2) of its norm in the
  re-orthogonalisation was rounding residue in the span of u_1) or by
  s22 negligible; (2) negligible relative to A: a squared norm <=
  (eps max |a_ij|)^2 (an absolute threshold such as DBL_MIN / eps does
  not stop the all-ones noise); (3) for u_1 = 0, u_0(L - 1) goes to T
  as it is, and the rows that the back-transformation reads are always
  zeroed. Ordinary matrices keep their bits. For the lockstep test, the
  dependent pairs are compared only by finiteness and their stages by
  the invariants.
  Decided (Kon): all three rules; the lockstep test is modified without
  being compiled here, Kon compiles and runs it.
  Follow-up (Kon's review): the lockstep test needs to know which pairs
  were dependent, but the library has no members that only a test reads
  (PORT, step 4.3). Claude's options: (a) the number of dependent pairs
  as a real statistic of the reduction, printed by `logTimings`, the test
  reading its increments; (b) no member, the test recognising dependent
  pairs by their outputs (a sigma of exactly 0, or NaN), but then a
  whole stage that differs could only be checked by its eigenvalues and
  invariants. Decided (Kon): (a).

- **Q32** The cost of the 212-bit path (S12c). Kon's run of S11 put a
  vector of this path at about 1.6 times the prototype's model per row
  (B3.7 1d: 6300 ns with Kon's kernels). Measured here per row and vector
  (one process, one thread, n = 1500; degenerate / cluster 1e-14 / all
  scales): isolation 2040 / 1450 / 1100 ns (14.1 / 10.2 / 7.0 counts in
  double-double), narrowing to 2^-20 d 2910 / 2850 / 2920 (20 counts),
  factorisation about 150, iteration (4 products, 3 solves) about 3500,
  final normalisation about 530 (n divisions in quad-double, not in the
  model); total 9155 / about 8450 / about 8300. A count in double-double
  costs 146 ns per row here (125 in the model), so the path is about 1.15
  to 1.25 times the model: more counts (31 to 34 instead of 22 to 24;
  the margin test alone about 5) and the normalisation. The threads
  scale here (2 physical cores); Kon's run used 4 processes of 2 threads
  on 8 physical cores with hyperthreading, the threads not pinned
  (KMP_AFFINITY or OMP_PROC_BIND for the runs of S13), which may explain
  the rest. Levers measured:
  - batched counts in double-double (`countBatch<DoubleDouble, W>`): no
    gain (134 to 141 ns per row against 136): the double-double
    operations are bound by throughput, not by latency. Dropped.
  - shared counts: every point the isolations count, kept once per block
    and type: isolation counts per vector 14.1 -> 3.6 (degenerate), 10.2
    -> 3.4 (cluster 1e-14), 7.0 -> 4.4 (all scales), about -17, -12 and
    -4 % of the path's time.
  - the narrowing's 20 counts (a third of the time): the intervals are
    disjoint after the isolation, nothing to share; 2^-20 is the
    prototype's optimum.
  Claude's proposal: (1) a memo of counts (map from block, type and point
  to the count) instead of a bisection tree: the same bits by
  construction (a count is a function of its point), it also serves the
  margin test and the widenings, and `isolate()` keeps its form; one memo
  per thread, which takes chunks of consecutive positions; (2) the
  positions of the 212-bit path in contiguous ranges, one per process
  (instead of Q31's round-robin, which would share almost nothing at
  1920 processes); (3) the final normalisation by the reciprocal of the
  length (one division instead of n; the last bits of Z change).
  Decided (Kon): all three; a new digest only matters for the tests.

- **Q31** The
  ownership of the items (found in Kon's run of S11). S10a
  gives an item to the owner of its first column (L6), which puts all
  groups of the same size in the same grid columns when their first
  columns repeat modulo cols (all pairs: grid column 0), and rounds of 64
  vectors take very different times when they mix paths (a 212-bit vector
  costs 21 separated ones). Since the exchange is one alltoallv over the
  grid (S10a), the computing process can be any. Claude's proposal:
  *balanced rounds*: the items, in the order of their positions, are cut
  into global rounds of about p x kExchangeBatch vectors; within a round,
  each item goes to the process with the least estimated work so far
  (largest items first; ties by rank), the estimate being vectors x a
  weight of the path (separated 1, block path per vector 1.3, 212-bit 21,
  from this run), among the processes that hold fewer than 2 x
  kExchangeBatch vectors of the round (so a process's buffer stays bounded
  when the others take the expensive items; an item larger than that
  alone). The same plan on every process (L5), the same bits (every vector
  is still a function of T and its position). The isolations are dealt round-robin. Alternative: round-robin
  of the items without weights (simpler, but rounds mixing paths stay
  unbalanced).
  Decided (Kon): the proposal, not round-robin; implemented after S11
  (see the progress).

- **Q30** The memory of a sub-group of the net (found in S10a): its owner
  holds all its vectors until they are sent, c x block rows doubles,
  which depends on the input. Decided (Kon): (b), unbounded and
  documented. Such sub-groups are improbable; where memory runs out, the
  operating system stops the run, but an input that fits in memory is
  solved. (a), the block path's budget with a loud failure beyond it,
  would refuse inputs that could be solved; (c), reading the earlier
  blocks back from the distributed Z, is complex for inputs built
  against the library.

- **Q29** The order of Z's columns in the distributed stage (S10): the
  D&C's contract stays, w strictly ascending (Kon). Columns are fixed
  before the vectors by the brackets' midpoints (S10a), and the
  inversions between blocks are moved at the end (S10b; not rare, see
  L17). The
  alternative, w ascending only up to a few eps ||T|| between blocks, is
  not taken. S10 is done in two parts, S10a and S10b (Kon).

- **Q28** The block path's orthogonality (S9, open point 7): (b),
  Gram-Schmidt twice in double-double after the rotation on every group
  of the block path, with the block path's cap set where that makes it
  dearer than the 212-bit path (`kBlockPathCap` = 128, replacing the cap
  of 1000; Kon: no extra constant). A second Householder QR was measured
  and does not help (2.3e-15).
- **Q23** Rule 2 of the grouping cascades on graded spectra (found in
  S4: "geometric 1e16" and "all scales" became one group of n of width
  ||T||). Resolved by the study B3.7 (6.3): rule 2 is dropped; groups by
  rule 1 alone, computed by the layers of B3.7's outcome (splitting, the
  block path for well-separated groups that fit, every other group
  vector by vector in 212 bits, a safety net with margins). Kon: closed,
  6.4 revised accordingly (L7, L8, L12 to L17, steps S5 onwards).
- **Q27** The memory of the block path is a byte count, `kBlockBudget` =
  512 MiB by default (Kon: easier to tune), not "two exchange batches":
  c <= min(1000, 512 MiB / (8 x block rows)), i.e. 1000 at n = 10000 and
  116 at n = 575000.
- **Q26** S8 in two parts (Kon): S8a the 212-bit path without the safety
  net, S8b the net (L16) with the adversarial T of B3.7 1e in
  `TestBands`. Open point 6 (a net that cannot get its margin because it
  spans its whole group): (i), the stage fails with a clear message that
  names the input's kind and the D&C (L1); a loud failure on an
  unsupported input is a correct result within the library's known
  limits. A second net (ascending blocks with projection, dstein's way)
  may follow after the full-scale runs on the cluster.
- **Q25** The revised plan of 6.4 after B3.7 (Kon): L7 (the old S11
  dropped; groups that do not fit the block path take the 212-bit path),
  L8 (rotation on every group of the block path; no path without it),
  L13 (splitting required), L14 (`QuadDouble`; Kon checks the BSD
  licence for upstream), L15 (isolation per index, in rounds with
  gathers), and the order of the steps (the 212-bit path, S8, before the
  block path, S9).
- **Q24** The safety net needs a margin (B3.7, step 1e): (a), rule 2 at
  the net's level, computed in blocks; and (c), checking the net's
  vectors, in debug builds (Kon: a correct and accurate result matters
  more than speed on such inputs, which are improbable in practice).
  Other options were (b), projecting computed neighbours out of the
  net's block. Prototype and results: B3.7, step 1e.
- **Q22** S4 as proposed: L12's constants, the runs as a list, the
  grouping in one linear pass checked against the prototype's loop
  (Kon).
- **Q21** Generator (c), the sine transform times three reflectors,
  replaces (a) and (b) (Kon).
- **Q16** Go for route P in the library (Kon); design in 6.4.
- **Q17** A second stage beside the D&C, chosen by an option; the D&C
  is the default until S12; the name `InverseIteration` is fine (Kon).
- **Q18** Plain kernels first, batched ones later (Kon).
- **Q19** S0 (the three steps of A0.1) is the first step (Kon).
- **Q20** The production run is not urgent: the steps keep their order
  (Kon).
- **Q15** In Kon's own project the eigenvectors of eigenvalues below
  1e-14 are not needed, but the library stays general-purpose: no
  shortcut for subsets in the design. The work is meant to be offered
  upstream (Imamura-san, EigenExa's lead) when it is finished. So
  route P must deliver all eigenpairs of arbitrary matrices at the
  D&C's accuracy.
- **Q13** Route P is tried first (B3); the D&C in strips is the
  fallback (Kon). O4 agreed with it.
- **Q14** The application is degenerate by nature: clusters of similar
  eigenvalues, and possibly a group of very small ones (1e-14) that
  are zeroed afterwards; whether significant eigenvalues can be equal
  is not certain, maybe (Kon). See 6.3, "A first look at E2".
- **Q11** Confirmed (Kon): about 7.5 TiB on either queue; memory is
  the main bottleneck (and memory access limits the time).
- **Q12** Orthogonality of 1e-10 is not acceptable; at least 1e-14
  (Kon). The present tolerance of the tests is 10 times the measured
  baseline (Q4), i.e. tighter still.
- **Q7** The workstation: Intel Core i9-11900K (AVX-512, so
  `-march=x86-64-v4` runs on all three machines), 2 memory channels,
  50 GB/s by specification (not measured). With it the bound of 5.2.1
  for v := A u at n = 10000 is 13.3 s of the reduction's 20.7 s.
- **Q8** The production matrices can be arbitrary; no structure of the
  spectrum may be relied on (Kon). So the D&C's worst case (no
  deflation) and, for track B, clusters of any kind must be planned
  for.
- **Q9** A large n has priority over time (Kon; section 2, "Memory").
- **Q10** AOCL 5.0 and the AOCC compiler are installed on the cluster;
  untested so far (Kon).
- **Q2** Prescribed spectra: generator (a) for most tests, (b) for a few
  small cases (Kon).
- **Q3** The worst-vector and worst-pair measures also in the large
  runs, on a random subset of vectors (Kon).
- **Q4** Tolerances at 10 times the measured baseline (Kon).
- **Q5** A stage's lockstep test is removed by the step that first
  changes the stage's arithmetic: test time is valuable (Kon).
- **Q6** AMD nodes: 2 x EPYC 9454 (Zen 4, 48 cores each, AVX-512);
  Intel nodes: 2 x Xeon Platinum 8358 (Ice Lake, 32 cores each,
  AVX-512).
- **Q1** Memory is in GiB (workstation 128, test queue 256). Cluster,
  normal queues: 96 cores and 380 GiB per node (AMD EPYC), or 64 cores
  and 250 GiB per node (Intel Ice Lake).
