/**
 * @file PentadiagonalReduction.hpp
 * @brief Reduction of the symmetric A to band form of half-bandwidth h,
 *        A = Q T Q^T (library-internal; roadmap phase 4; h at run time
 *        since N6b3b, pentadiagonal for h = 2).
 *
 * Replaces eigen_prd (src/eigen_prd.F and the files eigen_prd_t*.F,
 * eigen_t1.F it calls), which has h = 2 (MBAND). The columns are reduced
 * from the right, h at a time (a tuple), in panels of blockSize columns;
 * doc/C++PORT.md, phase 4, describes the algorithm for h = 2. On exit, A
 * holds the Householder reflectors of Q (read by BackTransformation), d the
 * diagonal of T and e its h superdiagonals.
 *
 * reduce() runs the whole stage. Its parts: the data movement around the
 * panels (initialise, loadPanel, storePanel, finalise; step 4.2), the
 * tuple's reflectors (computeReflectors, 4.3), v := A u (multiplyMatrix,
 * 4.4), its corrections and the update of the panel (computeUpdateVectors,
 * updatePanel, 4.5), and the update of the matrix left of the panel
 * (updateTrailingMatrix, 4.6). At h = 2 the results are bit for bit those
 * of the pentadiagonal reduction before N6b3b (N6b3a's).
 *
 * OpenMP: every member is called from one thread, outside parallel regions;
 * the members that compute in parallel open their own regions, and all
 * communication happens on the calling thread between them (as in
 * BackTransformation; the reference instead keeps one parallel region
 * around the whole stage, with its master thread communicating).
 *
 * All indices are 0-based. The reference's 1-based i_base, the number of
 * columns left of a panel, is the 0-based global column of the panel's
 * first column here ("base").
 *
 * Fortran / reference names: m_orig = blockSize, m = min(blockSize, n),
 * MBAND = m_h, w = m_panel, u_x, u_y, v_x, v_y = m_ux, m_uy,
 * m_vx, m_vy (leading dimension nv = m_ldv), d_t = m_diagonal, c = m_c,
 * i_base = base, m0 = width, i - 1 = column (the last column of a tuple),
 * L = column - h + 1 (its first), TRD_COMM_WORLD = comm, x_COMM_WORLD = colComm,
 * y_COMM_WORLD = rowComm; in eigen_prd_au: x_pos = rowLength, y_pos =
 * columnLength, n2 (iloop_end) = columnCount (the kernel itself is not the
 * reference's since optimisation.md C2).
 */
#pragma once

#include "EigenExa/PentaSolver.hpp"
#include "EigenExa/Types.hpp"
#include "Math.hpp"
#include "SolverLayout.hpp"
#include "Timer.hpp"
#include "VectorRedistribution.hpp"

#include <algorithm>
#include <limits>
#include <vector>

namespace EigenExa
{

class ProcessGrid;
struct GridPlace;

/// Pentadiagonal reduction for one matrix size; owns its workspace.
class PentadiagonalReduction
{
private:
    const ProcessGrid &m_grid;
    SolverLayout m_layout;
    Index m_n = 0;

    /// Half-bandwidth h of T: the reflectors come in tuples of h (the reference's MBAND, 2).
    Index m_h = 2;

    /// Columns per panel: min(blockSize rounded up to a multiple of h, n) (the reference's m).
    Index m_blockSize = 1;

    /// Rows per chunk of the multiply's kernel for this h (kMultiplyChunk, fewer for h > 12; multiplyPanel).
    Index m_chunkRows = 1;

    /// Local rows per block of updateTrailingMatrix (kTrailingRowBlock unless the constructor sets it).
    Index m_trailingRows = 1;

    /// Local columns per group of updateTrailingMatrix (kTrailingColumnBlock unless the constructor sets it).
    Index m_trailingColumns = 1;

    /// Leading dimension of the panel buffer m_panel: m_layout.ld().
    Index m_ldPanel = 1;

    /**
     * Leading dimension of the vector buffers (the reference's nv): the
     * local rows ceil(n / rows) plus 2, padded against cache thrashing
     * (CachePadding, unroll 6, windows 64 and 96). Also enough for the
     * column-distributed vectors (ceil(n / cols), cols >= rows).
     */
    Index m_ldv = 1;

    /// The panel's local columns, all local rows (the reference's w); m_ldPanel x m_blockSize.
    std::vector<double> m_panel;

    /// Reflectors u and the vectors v of the current panel, row and column distribution; m_ldv x m_blockSize each.
    std::vector<double> m_ux, m_uy, m_vx, m_vy;

    /// Diagonal of A by local column, while the panels are worked on (the reference's d_t); m_ldv.
    std::vector<double> m_diagonal;

    /**
     * The scalars of the current tuple's reflectors (the reference's c,
     * diag(1 / beta_0, 1 / beta_1) at h = 2): c_k = 1 / beta_k, so that
     * H_k = I - c_k u_k u_k^T; h.
     */
    std::vector<double> m_c;
    /**
     * C12: a column's part to eliminate of squared norm at most this is
     * rounding residue (no reflector): (eps max |a_ij|)^2, set by reduce().
     */
    double m_negligible = 0.0;
    /**
     * The dependent columns of the current reduce() (N6b3a; the dependent
     * pairs of C12 before): columns whose part to eliminate was not zero
     * but negligible, so dropped; the same on every process; a statistic
     * (dependentColumns()).
     */
    Index m_dependentColumns = 0;

    /// Copies the reflectors from the row to the column distribution.
    VectorRedistribution m_redistribution;

    /// Number of panels: ceil((n - firstBase()) / blockSize), 0 if n <= firstBase().
    Index panelCount() const;

    /**
     * Global column of the first column of panel @p panel (0 = the leftmost;
     * they are processed from the last to the first): the columns left of
     * the first panel are already in the band.
     */
    Index panelBase(Index panel) const { return firstBase() + panel * m_blockSize; }

    /// Number of columns of panel @p panel: min(blockSize, n - base); a multiple of h.
    Index panelWidth(Index panel) const { return std::min(m_blockSize, m_n - panelBase(panel)); }

    /**
     * Columns before the first panel: 2 + (n - 2) mod h for n >= 2 (2 + n
     * mod 2 at h = 2, the reference's), n for n < 2. So the panels' columns
     * are whole tuples; the first tuple's leftmost columns may be in the band
     * already (column c <= h; computeReflectors), and the columns before it
     * are (firstBase() - 1 <= h).
     */
    Index firstBase() const { return m_n >= 2 ? 2 + (m_n - 2) % m_h : m_n; }

    /**
     * @brief Before the panels (the reference's eigen_prd_init): d := the
     *        diagonal of A (summed over the processes in finalise()), e := 0,
     *        and the strictly lower triangle of A (its local rows) := 0. The
     *        reference also zeroes the padding rows up to lda, which nothing
     *        reads; the port leaves them alone (D31), so that a large lda
     *        costs no memory.
     * @param d   n elements.
     * @param e   h parts of n elements, part k at e + k lde.
     */
    void initialise(double *a, Index lda, double *d, double *e, Index lde) const;

    /**
     * @brief Loads the panel of global columns base .. base + width - 1
     *        (the reference's eigen_prd_panel_load): its local columns,
     *        local rows 0 .. localRowCount(base + width) - 1, into
     *        m_panel; the diagonal elements of A of the global columns
     *        0 .. base + width - 2 into m_diagonal (by local column) and
     *        := 0 in A; the first width columns of m_ux, m_vx (rows up to
     *        ceil((base + width) / rows)) and of m_uy, m_vy (rows up to
     *        ceil((base + width) / cols)) := 0.
     */
    void loadPanel(double *a, Index lda, Index base, Index width);

    /**
     * @brief Stores the panel back (the reference's eigen_prd_panel_store):
     *        for each of its local columns, global column g, the local rows
     *        of the global rows 0 .. g from m_panel into A; the diagonal of
     *        the global columns 0 .. base - 1 back from m_diagonal.
     */
    void storePanel(double *a, Index lda, Index base, Index width) const;

    /**
     * @brief After the panels (the reference's eigen_prd_final). Collective
     *        over the grid.
     *  - e(k lde + c) := A(c - k - 1, c) for the columns c = 1 ..
     *    firstBase() - 1 left of the first panel and k = 0 .. c - 1 (their
     *    whole upper parts, in the band), on the owner of the element (0
     *    elsewhere), and the element := 0 in A;
     *  - on the owners of diagonal elements: d(g) and A(g, g) swapped (A
     *    gets back the original diagonal, d the diagonal of T);
     *  - d summed over all processes (each element has one owner, the
     *    others contribute 0);
     *  - the entries of e from the first step made known everywhere: if
     *    there is one (firstBase() = 2), e(1) broadcast from its owner along
     *    its grid column, then along the grid rows (as the reference for
     *    even n: the same value, and its signed zero kept); else all summed
     *    over all processes, ordered by part, then column (the reference's
     *    e(1), e(2), e(lde + 2) for odd n);
     *  - e(k lde + c) := 0 for c <= k (no element T(c - k - 1, c)).
     * Only entries 0 .. n - 1 of each part of e are written. (For n = 1
     * the reference also sums e(1), e(2), e(lde + 2), which lie beyond n,
     * and so multiplies whatever they hold by the number of processes.)
     */
    void finalise(double *a, Index lda, double *d, double *e, Index lde);

    /**
     * @brief The tuple's Householder reflectors for the global columns
     *        L .. column, L = column - h + 1, of the panel that starts at
     *        @p base, by Householder column by column (N6b3a for h = 2;
     *        until then the reference's eigen_prd_compute_u,
     *        src/eigen_prd_t4x.F: the pair's Gram matrix twice, with C12's
     *        rules for dependent pairs). Collective over the grid; call from
     *        one thread.
     *
     * The tuple's rows 0 .. L - 1 (the part above the band) are reduced to
     * the band, the last column first (a QL factorisation of that block):
     *  1. the tuple's panel columns (local rows up to ceil(column / rows))
     *     are broadcast along the grid row from their owners, so that every
     *     process of a grid row holds all of them; x_k := their rows
     *     0 .. L - 1, k = 0 .. h - 1 (column L + k);
     *  2. for k = h - 1 down to 0, with p = L + k - h the pivot row of
     *     column L + k:
     *     - the squared norm of x_k's rows 0 .. p - 1 (each process scales
     *       by its local maximum), x_k(p), and the column's entries in the
     *       band below the pivot, rows p + 1 .. L + k - 1 (from x_k below L,
     *       from the panel column from L on), summed over the grid column
     *       by grid column 0 and broadcast along the grid row (so every
     *       process has the same bits; so are all sums here);
     *     - if p > 0 and the squared norm exceeds m_negligible: sigma_k =
     *       -sign(||x_k(0 .. p)||, x_k(p)), u_k = x_k with u_k(p) = x_k(p) -
     *       sigma_k, beta_k = -u_k(p) sigma_k, H_k = I - u_k u_k^T / beta_k;
     *       else (C12: a part to eliminate of squared norm at most
     *       m_negligible = (eps max |a_ij|)^2 is rounding residue, or there
     *       is none) no reflector: u_k = 0, beta_k = 1, sigma_k = x_k(p)
     *       (counted in m_dependentColumns if the part was not zero);
     *       u_k's rows p + 1 .. L - 1 := 0 (they are T's now);
     *     - the earlier columns reflected by it: x_j := x_j - u_k (u_k^T
     *       x_j) / beta_k, j < k, on the rows 0 .. L - 1 (the k products in
     *       one sum);
     *     - e((h - 1) lde + L + k) = sigma_k (if p >= 0), and the entries
     *       below the pivot into their parts, e((L + k - r - 1) lde + L + k)
     *       for row r; m_c[k] = 1 / beta_k;
     *  3. the panel columns' rows L .. L + k - 1 (T's now) and u's := 0;
     *     u back into the panel columns, and to the column distribution
     *     (m_uy, length L + 1, all h in one message; VectorRedistribution),
     *     with zero padding.
     * The reflector of column L + k keeps to the rows 0 .. L + k - h that
     * the back-transformation reads. In the first panel's first tuple the
     * columns L + k <= h have nothing to eliminate (p <= 0) and keep all
     * their entries in the band. 2 h - 1 sums over the grid column per tuple
     * (fewer without reflectors). The reflectors are kept in m_ux, m_uy at
     * the panel slots of the columns. The results equal the reference's
     * within rounding, not bit for bit.
     */
    void computeReflectors(Index base, Index column, double *e, Index lde);

    /**
     * @brief v := A_L u for the tuple's reflectors of the global columns
     *        L .. column, L = column - h + 1, of the panel that starts at
     *        @p base (the reference's eigen_prd_au, src/eigen_prd_t2.F, with
     *        a kernel of its own since C2). Collective over the grid; call
     *        from one thread (it opens its own parallel region).
     *
     * A_L = A(0 .. L - 1, 0 .. L - 1) is the part of A still to be reduced,
     * and u_0 .. u_{h-1} are the tuple's reflectors (rows 0 .. L - 1; in
     * m_ux, m_uy at the panel slot of column L on, from computeReflectors).
     * A is read from its strictly upper triangle (its diagonal is in
     * m_diagonal while a panel is worked on; the lower triangle is not read
     * as data):
     * @f[
     *   v_k = U u_k + U^T u_k + D u_k, \qquad k = 0 .. h - 1,
     * @f]
     * with U the strictly upper triangle of A_L and D its diagonal.
     *  1. The kernel (C2), by panels of kMultiplyPanel local columns dealt
     *     to the threads (multiplyPanel): each panel computes U^T u_k at
     *     its columns completely, and its part of U u_k by local row (into
     *     its own vectors of m_panelRows), the vectors in pairs (passes)
     *     over each chunk of A while it is in the cache, so that A is read
     *     from memory once per tuple.
     *  2. U u_k: the panels' parts summed in panel order. The panels do
     *     not depend on the number of threads, and neither does the
     *     result; the dot products are summed in vector lanes
     *     (`omp simd reduction`), so it depends on the target's vector
     *     width (EIGENEXA_ARCH) and on contraction (D18).
     *  3. U^T u_k summed over the grid column (colComm; local columns up
     *     to ceil((L + 2) / cols), the reference's y_pos at h = 2), then
     *     added, with D u_k, at this process's diagonal elements g < L
     *     (where the column and the row distribution meet).
     *  4. v_k summed over the grid row (rowComm), all h in one message.
     * The result is in m_vx at the panel slots of the tuple's columns: local
     * rows of the global rows < L, and zeros up to ceil(L / rows). Nothing
     * else of m_vx is written. A is only read (strictly upper triangle).
     */
    void multiplyMatrix(const double *a, Index lda, Index base, Index column);

    /**
     * @brief The vectors of the rank-2h update for the tuple's reflectors of
     *        the global columns L .. column, L = column - h + 1 (the
     *        reference's eigen_prd_compute_v, src/eigen_prd_t6_3.F, for
     *        h = 2). Collective over the grid column; call from one thread (it
     *        opens its own parallel regions).
     *
     * The panel's tuples are applied to the trailing matrix only after the
     * panel (A := A - U V^T - V U^T, step 4.6), so v = A_L u from
     * multiplyMatrix still lacks the updates of the panel's previous tuples
     * (the columns right of this tuple, panel slots slot + h .. width - 1,
     * slot = L - base). With u = [u_0 .. u_{h-1}] the tuple's reflectors and
     * v = [v_0 .. v_{h-1}] in m_ux, m_vx at the tuple's slots, all rows < L:
     *  1. v's padding := 0 (VectorRedistribution::padRows, length L);
     *  2. the products u_i^T v_j (all i, j), u_i^T u_j (i < j), and for each
     *     previous column l the products v_l^T u_k, u_l^T u_k (k from h - 1
     *     down to 0); each summed over the rows in blocks of kProductBlock
     *     (each block's sum added to the total in order), then over the grid
     *     column (MPI_Allreduce in place: the tuple's products alone for the
     *     panel's first tuple, else padded to a multiple of 2 h and followed
     *     by the previous columns', as the reference's message at h = 2);
     *  3. G_ij := (u_i^T v_j + u_j^T v_i) / 2; v := v - (U V^T + V U^T) u
     *     over the previous columns (two at a time, then one), and G
     *     corrected accordingly (G := G - the previous columns' terms; G is
     *     then u^T A' u for the updated matrix A');
     *  4. the tuple's transformation H_0 .. H_{h-1} = I - u C u^T, with C
     *     upper triangular: C_kk = c_k (m_c), C(0 .. j - 1, j) = -c_j C u^T
     *     u_j (h = 2: [c_0, -c_1 c_0 u_0^T u_1; 0, c_1]); S := C G C^T, M :=
     *     its symmetric part's lower triangle with the diagonal halved; v :=
     *     v C^T - u M (generalising v - (u^T v / 2 u^T u) u of a single
     *     reflector);
     *  5. v to the column distribution (m_vy; VectorRedistribution, length
     *     L, all h in one message), and v's padding := 0 again.
     * Every sum is in ascending order of its index, starting with its first
     * term, so that h = 2 is the reference's arithmetic, operation by
     * operation; it does not depend on the number of threads.
     */
    void computeUpdateVectors(Index base, Index width, Index column);

    /**
     * @brief The rank-2h update of the panel's columns left of the tuple:
     *        W := W - sum_k (u_k v_k^T + v_k u_k^T), k from h - 1 down to 0,
     *        on the panel buffer's local columns of the global columns
     *        base .. L - 1 and the local rows of the global rows < L =
     *        column - h + 1 (the reference's eigen_prd_local_2update,
     *        src/eigen_prd_t5.F, for h = 2). Local; call from one thread (it
     *        opens its own parallel region).
     *
     * Each element: w := ((w - u_k(r) v_k(c)) - v_k(r) u_k(c)) - ... for
     * k = h - 1 down to 0, with u, v in the row distribution at row r and in
     * the column distribution at column c, as the reference (h = 2: u_S
     * first, then u_F); two k per pass over a column, then one. The
     * reference's unrolling by 6 columns and blocks of 64 rows do not change
     * the arithmetic, and neither does the split over the threads here (the
     * reference runs it on one thread).
     */
    void updatePanel(Index base, Index column);

    /**
     * @brief After the panel of global columns base .. base + width - 1:
     *        A := A - U V^T - V U^T on the columns left of it (the
     *        reference's eigen_common_2update, src/eigen_t1.F). Local; call
     *        from one thread (it opens its own parallel region).
     *
     * U and V are the panel's width reflectors and update vectors (m_ux,
     * m_vx in the row distribution, m_uy, m_vy in the column distribution).
     * A is updated by blocks, in the reference's pattern (its loop type 2)
     * with larger blocks (N6c4): the local columns of the global columns <
     * base in groups of m_trailingColumns (kTrailingColumnBlock); for each
     * group, the local rows of the global rows <= its last column in blocks
     * of m_trailingRows (kTrailingRowBlock), and in each row block the
     * group's columns from the first whose global index is >= that of the
     * block's first row. So the blocks cover the upper
     * triangle and the diagonal, and also elements below the diagonal
     * within a block (their values are dead: nothing reads A's lower
     * triangle as data). Each block: A_b := A_b - U_b V_b^T, then
     * A_b := A_b - V_b U_b^T, two dgemm calls with k = width (the BLAS's
     * own rounding, so equal to the reference only with the same BLAS; the
     * blocks change no element of the upper triangle with the BLAS tried,
     * kTrailingRowBlock); the blocks dealt round-robin to the threads in
     * this order, as the reference (which does not change the arithmetic).
     */
    void updateTrailingMatrix(double *a, Index lda, Index base, Index width);

    /// Leading dimension of the vectors u and v (the reference's CSTAB_get_optdim(n / rows + 2, 6, 64, 96)).
    static Index vectorLeadingDimension(Index n, int gridRows);

    /**
     * Local columns per panel of the matrix-vector kernel (C2): the unit of
     * work dealt to the threads and of the partial sums of U u, so that the
     * result does not depend on the number of threads. Each panel has its
     * own U u vectors (h m_ldv), about h / kMultiplyPanel of the local
     * matrix's memory and of its bytes per multiply (accepted for now,
     * N6b3). A multiple of kMultiplyShare; 256 was the fastest of 128, 256
     * and 512 on Varuna at h = 2 (optimisation.md, C2).
     */
    static constexpr Index kMultiplyPanel = 256;

    /**
     * Columns of a panel streamed down together, chunk by chunk (as the
     * reference's Intel variant): long sequential reads of each column,
     * which the hardware prefetcher follows; blocks of a few hundred rows
     * per column instead cost 10 to 15 % of the bandwidth (the C2 probe).
     */
    static constexpr Index kMultiplyShare = 16;

    /// Rows per chunk of a share: its rows of u and U u (5 KiB at h = 2) stay in the L1 cache while the share's
    /// columns pass.
    static constexpr Index kMultiplyChunk = 160;

    /**
     * The bytes of a chunk's rows of u and U u (2 h vectors) at most: for
     * h > 12 the chunks have kMultiplyChunk / 2, / 4 or / 8 rows (N6b3b,
     * N6b3c). The chunk's rows are a template parameter of multiplyPanel:
     * a run-time count made the multiply 6 to 11 % slower at h = 2
     * (optimisation.md, N6b3c).
     */
    static constexpr Index kMultiplyChunkBytes = 30720;

    /// The fewest rows per chunk: kMultiplyChunk / 8 (h up to 96 fits kMultiplyChunkBytes).
    static constexpr Index kMultiplyChunkMin = kMultiplyChunk / 8;

    /// Columns per group of the kernel: an unroll-and-jam that reads and writes the rows' vectors once per group.
    static constexpr Index kMultiplyGroup = 4;

    static_assert(kMultiplyPanel % kMultiplyShare == 0 && kMultiplyShare % kMultiplyGroup == 0,
                  "a panel is made of whole shares, a share of whole groups");

    /**
     * Per panel of the kernel: its parts of U u_k by local row, m_ldv each
     * (h m_ldv per panel, resized as needed).
     */
    std::vector<double> m_panelRows;

    /// Per panel of the kernel: the local rows its last column has above the diagonal (those its parts cover).
    std::vector<Index> m_panelRowCounts;

    /// The tuple's h vectors packed for one reduction (the reference's u_t, v_t in eigen_prd_au); h m_ldv.
    std::vector<double> m_packed;

    /// Rows per block of the sums in computeUpdateVectors (the reference's LX in eigen_prd_compute_v).
    static constexpr Index kProductBlock = 1024;

    /**
     * The products of computeUpdateVectors (at h = 2 the reference's
     * u_t(1:4, *)): the tuple's, u_i^T v_j at i h + j, then u_i^T u_j (i < j)
     * at h^2 + j (j - 1) / 2 + i, padded to productHead() (at h = 2: u_F^T
     * v_F, u_F^T v_S, u_S^T v_F, u_S^T v_S, u_S^T u_F, 3 zeros); then 2 h
     * per previous column l, v_l^T u_k and u_l^T u_k for k from h - 1 down
     * to 0; productHead() + 2 h blockSize.
     */
    std::vector<double> m_updateProducts;

    /// The tuple's products in m_updateProducts for half-bandwidth @p h: h^2 + h (h - 1) / 2.
    static Index tupleProducts(Index h) { return h * h + h * (h - 1) / 2; }

    /// Where the previous columns' products start: tupleProducts(h) rounded up to a multiple of 2 h.
    static Index productHead(Index h) { return Math::roundUp(tupleProducts(h), 2 * h); }

    /// The products of a tuple at most (m_updateProducts, m_products): productHead(h) + 2 h blockSize.
    static Index productCapacity(Index h, Index blockSize) { return productHead(h) + 2 * h * blockSize; }


    /// The operands of each product of computeUpdateVectors (x, y, place in m_updateProducts).
    struct Product
    {
        const double *x;
        const double *y;
        Index place;
    };

    /**
     * The products in groups of up to kProductGroup, consecutive in
     * m_products: each group summed in one pass over the rows, its sums
     * independent chains (one product per pass waits on its own additions;
     * at h = 2 a previous column's four products are one group, as in the
     * reference). Each sum is still in ascending order of the rows.
     */
    std::vector<Product> m_products;

    /// The products summed together in one pass at most.
    static constexpr Index kProductGroup = 4;

    /// The first product of each group in m_products, and one past the last group's end.
    std::vector<Index> m_productGroups;

    /// Sums @p K products of @p group over the rows begin .. end - 1 and adds them to their places in @p sums.
    template <int K>
    static void sumProductGroup(const Product *group, Index begin, Index end, double *sums);

    /// Rows per task of the vector updates of computeUpdateVectors (the vectors' rows stay in the L1 cache).
    static constexpr Index kUpdateRowBlock = 512;

    /// The tuple's small matrices of computeUpdateVectors, h x h each, column-major: G, C, G C^T, M.
    std::vector<double> m_tupleMatrices;

    /// Whether reduce() measures the times of its parts (Options::logTimings; Q34).
    bool m_timed = false;
    /// The times of the parts of the last reduce() (all 0 unless m_timed).
    PentaSolver::ReductionTimings m_timings;
    /**
     * The timer of the parts in the current reduce(): each part laps it at
     * its end, a compute part (m_timings.multiply, .trailing, .panel)
     * before each MPI call, m_timings.communication after it, so that the
     * four add up to reduce(). Disabled outside reduce().
     */
    Timer m_timer{false};


    /**
     * @brief Panel @p panel of the kernel of multiplyMatrix (C2): for its
     *        local columns c < @p columnCount and the local rows r above
     *        their diagonals, U^T u_k at c := sum_r a(r, c) u_k(r) (into
     *        @p packed at c and columnLength + c: complete, the panel's
     *        columns belong to it alone), and the panel's part of U u_k at
     *        r := sum_c a(r, c) u_k(c) (into its vectors of m_panelRows,
     *        rows 0 .. m_panelRowCounts[panel] - 1).
     *
     * Columns in shares of kMultiplyShare streamed down together in chunks
     * of kMultiplyChunk rows over the rows all of a share's columns have,
     * in groups of kMultiplyGroup (multiplyGroup); the rest of each column
     * alone (multiplyColumn); no zeros below the diagonal are read. At the
     * panel's end, shares of fewer groups, then single columns.
     *
     * The h vectors in passes of two (multiplyGroup, multiplyColumn), then
     * one for odd h (multiplyGroupSingle, multiplyColumnSingle), each chunk
     * of a share passed h / 2 times while it is in the cache; the chunks
     * have ChunkRows = m_chunkRows rows. At h = 2 one pass, the kernel of
     * C2.
     *
     * @param slot  Panel slot of the tuple's first column (u in m_ux, m_uy).
     */
    template <Index ChunkRows>
    void multiplyPanel(const double *a, Index lda, Index slot, Index columnCount, Index panel, double *packed,
                       Index columnLength);

    /**
     * @brief The kernel on @p count rows of a group of kMultiplyGroup columns
     *        (at a + j lda): rows_k(r) += sum_j a(r, j) y_k(j), and
     *        w_k(j) += sum_r a(r, j) u_k(r) (the sum over the rows in
     *        vector lanes, then added to w_k(j)).
     *
     * The arrays must not overlap (__restrict, so that the compilers
     * vectorise).
     *
     * @param u0, u1        The reflectors (row distribution) at the rows.
     * @param y0, y1        The reflectors (column distribution) at the group's kMultiplyGroup columns.
     * @param rows0, rows1  U u_k at the rows, added to.
     * @param w0, w1        The group's kMultiplyGroup dot products, added to.
     */
    static void multiplyGroup(const double *__restrict a, Index lda, const double *__restrict u0,
                              const double *__restrict u1, const double *y0, const double *y1, Index count,
                              double *__restrict rows0, double *__restrict rows1, double *w0, double *w1);

    /// The same for one column: rows_k(r) += a(r) y_k, and w_k += sum_r a(r) u_k(r) (added to, not assigned).
    static void multiplyColumn(const double *__restrict a, const double *__restrict u0, const double *__restrict u1,
                               double y0, double y1, Index count, double *__restrict rows0, double *__restrict rows1,
                               double &w0, double &w1);

    /// multiplyGroup for one vector (the last of odd h).
    static void multiplyGroupSingle(const double *__restrict a, Index lda, const double *__restrict u,
                                    const double *y, Index count, double *__restrict rows, double *w);

    /// multiplyColumn for one vector.
    static void multiplyColumnSingle(const double *__restrict a, const double *__restrict u, double y, Index count,
                                     double *__restrict rows, double &w);

public:
    /// The largest half-bandwidth the reduction takes (the kernel's dot products of a share are on the stack).
    static constexpr Index kMaxHalfBandwidth = 64;

    /**
     * Local rows per block of updateTrailingMatrix: 256 (N6c4; the
     * reference's BLAS_CHUNK_M was 96, Fujitsu's not ported, D17). Each block
     * costs, besides A's block, its rows of u_x and v_x (2 x rows x width
     * values), and the second dgemm finds the block in the cache: so the
     * largest block that fits a core's L2 cache together with those rows was
     * the fastest. On Varuna (i9-11900K, 512 KiB L2 per core; 4 processes of
     * 2 threads; trailing_probe) 256 x 128 (256 KiB of A, 192 KiB of vectors
     * at width 48) ran 1.36 to 1.49 times the reference's 96 x 32, larger
     * blocks fell back; on an Apple Silicon Mac (OpenBLAS) every block from
     * 128 x 64 on 1.07 to 1.13 times, 256 x 128 within 3 % of the best. A
     * CPU with a larger L2 may prefer larger blocks: the constructor's
     * trailingRows, trailingColumns set them (Options::
     * reductionUpdateTileRows, reductionUpdateTileColumns;
     * benchmark_band_reduction --tile).
     */
    static constexpr Index kTrailingRowBlock = 256;

    /// Local columns per group of updateTrailingMatrix: 128 (N6c4, see kTrailingRowBlock; the reference's
    /// BLAS_CHUNK_N was 32).
    static constexpr Index kTrailingColumnBlock = 128;

    /// The columns per panel for @p blockSize and @p h: blockSize rounded up to a multiple of h, at most n.
    static Index panelColumns(Index n, Index blockSize, Index h) { return std::min(Math::roundUp(blockSize, h), n); }

    /**
     * Rows per chunk of the multiply's kernel for @p h (m_chunkRows):
     * kMultiplyChunk halved until the 2 h vectors' rows fit
     * kMultiplyChunkBytes, at least kMultiplyChunkMin (160 up to h = 12, 80
     * up to 24, 40 up to 48, 20 beyond).
     */
    static Index chunkRows(Index h)
    {
        Index rows = kMultiplyChunk;
        while (rows > kMultiplyChunkMin && 2 * h * rows * static_cast<Index>(sizeof(double)) > kMultiplyChunkBytes)
        {
            rows /= 2;
        }
        return rows;
    }

    /**
     * @brief Prepares the reduction of n x n matrices on @p grid to band
     *        form of half-bandwidth @p halfBandwidth.
     * @param grid           Process grid; must outlive this object.
     * @param n              Matrix size, n >= 1.
     * @param blockSize      Columns per panel (the reduction block size,
     *                       m_forward), positive; rounded up to a multiple of
     *                       h (N6b3), then capped at n.
     * @param halfBandwidth  h, 1 .. kMaxHalfBandwidth (2: pentadiagonal, the
     *                       reference's).
     * @param timed          Whether reduce() measures the times of its parts
     *                       (timings(); Options::logTimings).
     * @param chunkRows      The multiply's rows per chunk: 0 (default)
     *                       chunkRows(h); else one of kMultiplyChunk / 1, 2,
     *                       4, 8 (benchmark_band_reduction --chunk, N6b3c).
     * @param trailingRows   The trailing update's local rows per block: 0
     *                       (default) kTrailingRowBlock; else positive
     *                       (benchmark_band_reduction --tile, N6c4). The
     *                       blocks do not change the BLAS's arithmetic per
     *                       element with the BLAS tried (MKL, OpenBLAS,
     *                       reference), so the results neither.
     * @param trailingColumns  Its local columns per group: 0 (default)
     *                       kTrailingColumnBlock; else positive.
     */
    PentadiagonalReduction(const ProcessGrid &grid, Index n, Index blockSize, Index halfBandwidth, bool timed,
                           Index chunkRows = 0, Index trailingRows = 0, Index trailingColumns = 0);

    /**
     * @brief The bytes this process's reduction of n x n matrices on @p grid
     *        to half-bandwidth @p halfBandwidth allocates (its buffers and
     *        the largest of reduce()'s), without A (PentaSolver::
     *        memoryEstimate, S13a2; any h since N6b3c). A bound where a size
     *        depends on the progress (the panels' U u vectors: those of the
     *        first multiply); not the MPI's and the BLAS's own memory, and
     *        not the kernel's dot products on the threads' stacks.
     */
    static std::size_t workspaceBytes(const GridPlace &grid, Index n, Index blockSize, Index halfBandwidth);

    PentadiagonalReduction(const PentadiagonalReduction &) = delete;
    PentadiagonalReduction &operator=(const PentadiagonalReduction &) = delete;

    /**
     * @brief Reduces A to band form of half-bandwidth h (the reference's
     *        eigen_prd for h = 2). Collective over the grid; call from one
     *        thread, outside parallel regions.
     *
     * initialise(); for each panel, from the last to the first: loadPanel(),
     * for each tuple of its columns from the right computeReflectors(),
     * multiplyMatrix(), computeUpdateVectors() and updatePanel(), then
     * storePanel() and updateTrailingMatrix(); finally finalise().
     *
     * @param a    The local array of the symmetric A (its upper triangle
     *             and diagonal are read; distributed as m_layout, leading
     *             dimension @p lda). On exit: the Householder reflectors of
     *             Q (read by BackTransformation, with this h) and the
     *             original diagonal.
     * @param d    n elements: the diagonal of T, on every process.
     * @param e    The h superdiagonals of T, on every process, part k at
     *             e + k lde (k = 0 .. h - 1): e(k lde + c) = T(c - k - 1, c)
     *             for c = k + 1 .. n - 1, and 0 for c <= k. The last part
     *             holds the scalars the back-transformation needs (its beta).
     * @param lde  Offset between the parts of @p e, >= n.
     */
    void reduce(double *a, Index lda, double *d, double *e, Index lde);

    /// The dependent columns of the last reduce() (the same on every process): a statistic of the input.
    Index dependentColumns() const { return m_dependentColumns; }

    /// The times of the parts of the last reduce() on this process (all 0 unless timed).
    const PentaSolver::ReductionTimings &timings() const { return m_timings; }
};

}  // namespace EigenExa
