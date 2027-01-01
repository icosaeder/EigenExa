/**
 * @file test_reduction_invariants.cpp
 * @brief The reduction and the back-transformation by their invariants,
 *        without the reference (optimisation.md, 5.1, P4, step A0.1d).
 *
 * 1. Reduction with back-transformation. A is reduced to the band T of
 *    half-bandwidth h (PentadiagonalReduction; h = 2 unless "--wide" or
 *    "--h"), the back-transformation of that h is applied to Z = I, which
 *    gives Q explicitly; then, with A, Q and T gathered on every process:
 *     - ||A Q - Q T||_F / ||A||_F, and the column of Q where it is largest;
 *     - ||Q^T Q - I||_F;
 *     - trace and Frobenius norm of T against A's (relative to ||A||_F);
 *     - for n <= kEigenvalueRows, the eigenvalues of T (serial dsyevd on
 *       the dense T) against those of A (prescribed, or serial dsyevd),
 *       relative to max |lambda|.
 *    The matrices: every family of Spectrum::families() (seed 1), MinMatrix,
 *    the random test matrix (TestMatrix, seed 1), and special inputs: zero,
 *    all ones, A already in the band ("band"), A already tridiagonal. Block
 *    sizes: reduction 48 and back-transformation 128 (PentaSolver's
 *    defaults), and 4 and 16 (the reduction's rounded up to a multiple of
 *    h).
 * 2. Back-transformation alone, with arbitrary reflectors: the columns of a
 *    test matrix (seed 7) as reflectors v_i (rows 0 .. i - h of column i),
 *    their scalars chosen so that every reflector I + beta_i v_i v_i^T is
 *    orthogonal (beta_i = -2 / ||v_i||^2, passed as the reduction would:
 *    sigma_i = -||v_i||^2 / (2 v_i(i - h))); Q from Z = I. Checks: Q
 *    orthogonal, and Q equal to the product of the reflectors formed
 *    serially, one by one in the stage's order (column h first, column
 *    n - 1 last), to within kSerialTolerance. Block sizes 1, 5, 16, 128.
 * 3. The reduction's T does not depend on the number of threads (C2): the
 *    random test matrix, n = 130 and 1000 (block sizes 48 and 4), reduced
 *    with 1 thread and with omp_get_max_threads(), d and e bit for bit
 *    equal (meaningful in the runs with more than one thread, np6.threads2).
 *
 * The reduction's dependent pairs (C12, found by A0.1c and this test):
 * nearly dependent pairs (cluster 1e-14, degenerate), A already tridiagonal
 * and the unscaled all-ones matrix failed here before the fix of step C12
 * (optimisation.md); they are checked as every other matrix. Since N6b3a
 * the reflectors are Householder's column by column, without the pairs'
 * Gram matrix; the inputs stay.
 *
 * Tolerances (P5), in units of max(n, 32) eps, since the measures grow with
 * n: 10 times the worst value measured, rounded up. "Before C12": Claude's
 * sandbox, Netlib LAPACK, 1, 2, 4 processes, n = 2 .. 400, without the
 * failing matrices; "N6b3a": the same sandbox, 1, 2, 4 processes and 6
 * processes of 2 threads, the default run (n = 1 .. 200), all matrices:
 *
 *     measure                     before C12            N6b3a                     tolerance
 *     ||A Q - Q T||_F / ||A||_F   0.16 (rank 5)         0.46 (all ones, n = 130)  5
 *     ||Q^T Q - I||_F             1.13 (rank 1, n = 7)  1.44 (all ones, n = 200)  12
 *     trace                       0.41 (all scales)     0.56 (all ones, n = 130)  5
 *     Frobenius norm              0.18 (all scales)     0.19 (all scales, n = 65) 2
 *     eigenvalues of T            0.56 (cluster 1e-06)  0.53 (cluster 1e-06)      6
 *     back-transformation alone   0.09 (n = 7)          -                         1
 *
 * The first tolerance was 10 until N6b3a: on Kon's macOS (4 processes,
 * blocks 4/16) min(i, j) + 1 at n = 63 reached 4.4, a mild case of the
 * reduction's nearly dependent pairs; with N6b3a's Householder reflectors
 * it is below 0.1 there. The all-ones matrix (not in the first
 * measurement) is the worst of three measures now; the tolerances of
 * ||Q^T Q - I|| and the trace stay, 8 and 9 times its values.
 *
 * Runs, both grid orders: default n = 1, 2, 3, 7, 63, 64, 65, 130, 200,
 * rank 0 prints the worst values per matrix; "--n N": only that size, grid
 * order 'C', one line per matrix and block sizes. h = 2 by default; "--h H"
 * that h; "--wide" (N6b3b; CTests reduction_invariants.wide.*) every h > 2
 * of SupportedHalfBandwidths (BandKernels.hpp), each with the tolerances
 * above (the same units of max(n, 32) eps for every h). "--tile RxC" the
 * trailing update's blocks (N6c4; CTests reduction_invariants.tile.*, 7x5:
 * many blocks per group at these sizes, where the default 256 x 128 covers
 * a group with one); "--bt-tiles W,RxC" the back-transformation's tiles,
 * the columns of W and the update's (N6c4; the same CTests with 5,7x3: its
 * defaults, 256 and 128 x 384, are one tile at these sizes).
 *
 * Returns 0 on every rank if all checks pass.
 */
#include "BackTransformation.hpp"
#include "BandKernels.hpp"
#include "Checks.hpp"
#include "KnownSpectrum.hpp"
#include "Lapack.hpp"
#include "Math.hpp"
#include "PentadiagonalReduction.hpp"
#include "ProcessGrid.hpp"
#include "TestMatrix.hpp"
#include "Verification.hpp"

#include "EigenExa/LocalLayout.hpp"

#include <mpi.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace EigenExa::Testing
{

/// The tests of the reduction and the back-transformation by their invariants (static members only).
class ReductionInvariantsTest
{
private:
    static constexpr double kEps = std::numeric_limits<double>::epsilon();
    // Tolerances in units of max(n, kFloorRows) eps (see the file comment).
    static constexpr double kSimilarityTolerance = 5.0;     ///< ||A Q - Q T||_F / ||A||_F
    static constexpr double kOrthogonalityTolerance = 12.0; ///< ||Q^T Q - I||_F
    static constexpr double kTraceTolerance = 5.0;          ///< |trace T - trace A| / ||A||_F
    static constexpr double kNormTolerance = 2.0;           ///< |||T||_F - ||A||_F| / ||A||_F
    static constexpr double kEigenvalueTolerance = 6.0;     ///< max |lambda(T) - lambda(A)| / max |lambda(A)|
    static constexpr double kSerialTolerance = 1.0;         ///< back-transformation alone: max |Q - Q_serial|
    static constexpr Index kFloorRows = 32;
    /// The eigenvalues of T are compared up to this size (serial dsyevd twice).
    static constexpr Index kEigenvalueRows = 400;
    static constexpr std::uint64_t kSeed = 1;
    static constexpr std::uint64_t kReflectorSeed = 7;

    static inline int m_rank = 0;
    /// The half-bandwidth h of the current run.
    static inline Index m_h = 2;

    /// The trailing update's blocks, local rows and columns ("--tile"; 0: the reduction's default).
    static inline Index m_tileRows = 0;
    static inline Index m_tileColumns = 0;

    /// The back-transformation's tiles ("--bt-tiles W,RxC"; 0: its defaults): columns of W, rows and columns of
    /// the update.
    static inline Index m_wTileColumns = 0;
    static inline Index m_updateTileRows = 0;
    static inline Index m_updateTileColumns = 0;

    /// A test matrix: its name, its eigenvalues (empty: by dsyevd), a function of the global indices.
    struct Matrix
    {
        std::string name;
        std::vector<double> lambda;
        std::function<std::vector<double>(const ProcessGrid &grid, const LocalLayout &layout, Index ld)> local;
    };

    /// The measures of one reduction with back-transformation.
    struct Measures
    {
        double similarity = 0.0;   ///< ||A Q - Q T||_F / ||A||_F
        Index worstColumn = -1;    ///< the column of Q where A Q - Q T is largest
        double orthogonality = 0.0;
        double trace = 0.0;        ///< |trace T - trace A| / ||A||_F
        double norm = 0.0;         ///< |||T||_F - ||A||_F| / ||A||_F
        double eigenvalues = 0.0;  ///< max |lambda(T) - lambda(A)| / max |lambda(A)|, n <= kEigenvalueRows

        void include(const Measures &m)
        {
            const auto worse = [](double a, double b) { return std::isnan(a) || std::isnan(b) ? NAN : std::max(a, b); };
            if (m.similarity > similarity || std::isnan(m.similarity))
            {
                worstColumn = m.worstColumn;
            }
            similarity = worse(similarity, m.similarity);
            orthogonality = worse(orthogonality, m.orthogonality);
            trace = worse(trace, m.trace);
            norm = worse(norm, m.norm);
            eigenvalues = worse(eigenvalues, m.eigenvalues);
        }
    };

    /// The pairs of block sizes (reduction, back-transformation).
    struct BlockSizes
    {
        Index reduction = 48;
        Index backTransformation = 128;
    };

    static std::vector<BlockSizes> blockSizes() { return {{48, 128}, {4, 16}}; }

    /// A matrix given element by element, f(i, j) for i <= j (A is symmetric).
    static Matrix byElements(const std::string &name, std::function<double(Index, Index)> f)
    {
        return {name, {}, [f](const ProcessGrid &, const LocalLayout &layout, Index ld) {
                    std::vector<double> a(static_cast<std::size_t>(ld * layout.colCapacity()), 0.0);
                    for (Index jl = 0, cols = layout.localCols(); jl < cols; ++jl)
                    {
                        const Index j = layout.globalCol(jl);
                        for (Index il = 0, rows = layout.localRows(); il < rows; ++il)
                        {
                            const Index i = layout.globalRow(il);
                            a[static_cast<std::size_t>(il + jl * ld)] = f(std::min(i, j), std::max(i, j));
                        }
                    }
                    return a;
                }};
    }

    /// The matrices of size @p n (the same on every process).
    static std::vector<Matrix> matrices(Index n)
    {
        std::vector<Matrix> all;
        for (const Spectrum &spectrum : Spectrum::families())
        {
            auto known = std::make_shared<KnownSpectrumMatrix>(spectrum.values(n), kSeed);
            all.push_back({spectrum.name(), known->eigenvalues(),
                           [known](const ProcessGrid &, const LocalLayout &layout, Index ld) {
                               return known->local(layout, ld);
                           }});
        }
        all.push_back({"min(i, j) + 1", MinMatrix::eigenvalues(n),
                       [n](const ProcessGrid &grid, const LocalLayout &layout, Index ld) {
                           std::vector<double> a(static_cast<std::size_t>(ld * layout.colCapacity()), 0.0);
                           MinMatrix::fillLocal(n, grid.rows(), grid.cols(), grid.myRow(), grid.myCol(), a.data(),
                                                ld);
                           return a;
                       }});
        all.push_back({"test matrix", {}, [](const ProcessGrid &, const LocalLayout &layout, Index ld) {
                           return TestMatrix::local(layout.n(), kSeed, layout, ld);
                       }});
        all.push_back(byElements("zero", [](Index, Index) { return 0.0; }));
        all.push_back(byElements("all ones", [](Index, Index) { return 1.0; }));
        all.push_back(byElements("band", [](Index i, Index j) {
            return j - i <= m_h ? TestMatrix::element(kSeed, j, i) : 0.0;
        }));
        all.push_back(byElements("tridiagonal", [](Index i, Index j) {
            return j - i <= 1 ? TestMatrix::element(kSeed, j, i) : 0.0;
        }));
        return all;
    }

    /// The local array @p local (layout of @p grid, leading dimension @p ld) as a full n x n matrix on every process.
    static std::vector<double> gatherFull(const ProcessGrid &grid, const LocalLayout &layout, const double *local,
                                          Index ld)
    {
        const Index n = layout.n();
        std::vector<double> full(static_cast<std::size_t>(n * n), 0.0);
        for (Index jl = 0, cols = layout.localCols(); jl < cols; ++jl)
        {
            const Index j = layout.globalCol(jl);
            for (Index il = 0, rows = layout.localRows(); il < rows; ++il)
            {
                full[static_cast<std::size_t>(layout.globalRow(il) + j * n)] =
                    local[static_cast<std::size_t>(il + jl * ld)];
            }
        }
        // Every entry is owned by one process; the others add zeros, which keeps it exact.
        MPI_Allreduce(MPI_IN_PLACE, full.data(), static_cast<int>(full.size()), MPI_DOUBLE, MPI_SUM, grid.comm());
        return full;
    }

    /// C := A B, all n x n, column-major (serial dgemm).
    static std::vector<double> multiply(Index n, const std::vector<double> &a, const std::vector<double> &b,
                                        bool transposeA)
    {
        std::vector<double> c(static_cast<std::size_t>(n * n), 0.0);
        if (n == 0)
        {
            return c;
        }
        const Lapack::Int size = Lapack::toInt(n, "n", MPI_COMM_SELF);
        const double one = 1.0;
        const double zero = 0.0;
        dgemm_(transposeA ? "T" : "N", "N", &size, &size, &size, &one, a.data(), &size, b.data(), &size, &zero,
               c.data(), &size, 1, 1);
        return c;
    }

    static double frobenius(const std::vector<double> &a)
    {
        double sum = 0.0;
        for (const double value : a)
        {
            sum += value * value;
        }
        return std::sqrt(sum);
    }

    // ---- 1. Reduction with back-transformation ---------------------------------------

    static Measures reduceAndMeasure(GridOrder gridOrder, const Matrix &matrix, Index n, const BlockSizes &sizes)
    {
        const ProcessGrid grid(MPI_COMM_WORLD, gridOrder);
        const LocalLayout layout(n, grid.rows(), grid.cols(), grid.myRow(), grid.myCol(), sizes.backTransformation);
        const Index ld = layout.ld();
        std::vector<double> a = matrix.local(grid, layout, ld);
        const std::vector<double> fullA = gatherFull(grid, layout, a.data(), ld);

        const Index lde = Math::roundUp(std::max<Index>(n, 1), 4);
        std::vector<double> d(static_cast<std::size_t>(n));
        std::vector<double> e(static_cast<std::size_t>(m_h * lde), 0.0);
        {
            PentadiagonalReduction reduction(grid, n, std::min(sizes.reduction, std::max<Index>(n, 2)), m_h, false, 0,
                                             m_tileRows, m_tileColumns);
            reduction.reduce(a.data(), ld, d.data(), e.data(), lde);
        }
        // T, dense: T(c - k - 1, c) = e(k lde + c).
        std::vector<double> t(static_cast<std::size_t>(n * n), 0.0);
        for (Index c = 0; c < n; ++c)
        {
            t[static_cast<std::size_t>(c + c * n)] = d[static_cast<std::size_t>(c)];
            for (Index k = 0, parts = std::min(m_h, c); k < parts; ++k)
            {
                const double value = e[static_cast<std::size_t>(k * lde + c)];
                t[static_cast<std::size_t>(c - k - 1 + c * n)] = value;
                t[static_cast<std::size_t>(c + (c - k - 1) * n)] = value;
            }
        }

        // Q = Q I by the back-transformation.
        std::vector<double> q(static_cast<std::size_t>(ld * layout.colCapacity()), 0.0);
        for (Index jl = 0, cols = layout.localCols(); jl < cols; ++jl)
        {
            const Index j = layout.globalCol(jl);
            if (j % grid.rows() == grid.myRow())
            {
                q[static_cast<std::size_t>(layout.localRow(j) + jl * ld)] = 1.0;
            }
        }
        {
            BackTransformation backTransformation(grid, n, sizes.backTransformation, m_h, false, m_wTileColumns,
                                                  m_updateTileRows, m_updateTileColumns);
            std::vector<double> beta(e.begin() + (m_h - 1) * lde, e.begin() + (m_h - 1) * lde + n);
            backTransformation.apply(a.data(), ld, beta.data(), q.data(), ld);
        }
        const std::vector<double> fullQ = gatherFull(grid, layout, q.data(), ld);

        Measures m;
        const double normA = frobenius(fullA);
        const double scale = normA > 0.0 ? normA : 1.0;
        // A Q - Q T, column by column; Q T from the band.
        const std::vector<double> aq = multiply(n, fullA, fullQ, false);
        double sum = 0.0;
        double worstColumn = -1.0;
        for (Index j = 0; j < n; ++j)
        {
            double column = 0.0;
            for (Index i = 0; i < n; ++i)
            {
                double qt = 0.0;
                for (Index k = std::max<Index>(0, j - m_h), last = std::min(n - 1, j + m_h);
                     k <= last; ++k)
                {
                    qt += fullQ[static_cast<std::size_t>(i + k * n)] * t[static_cast<std::size_t>(k + j * n)];
                }
                const double r = aq[static_cast<std::size_t>(i + j * n)] - qt;
                column += r * r;
            }
            sum += column;
            if (column > worstColumn)
            {
                worstColumn = column;
                m.worstColumn = j;
            }
        }
        m.similarity = std::sqrt(sum) / scale;
        // Q^T Q - I.
        std::vector<double> gram = multiply(n, fullQ, fullQ, true);
        for (Index i = 0; i < n; ++i)
        {
            gram[static_cast<std::size_t>(i + i * n)] -= 1.0;
        }
        m.orthogonality = frobenius(gram);
        // Trace and Frobenius norm.
        double traceA = 0.0;
        double traceT = 0.0;
        for (Index i = 0; i < n; ++i)
        {
            traceA += fullA[static_cast<std::size_t>(i + i * n)];
            traceT += d[static_cast<std::size_t>(i)];
        }
        m.trace = std::abs(traceT - traceA) / scale;
        m.norm = std::abs(frobenius(t) - normA) / scale;
        // Eigenvalues of T against A's.
        if (n <= kEigenvalueRows)
        {
            std::vector<double> lambda = matrix.lambda;
            if (lambda.empty())
            {
                Checks::check(Verification::serialEigensystem(n, fullA, lambda, nullptr) == 0,
                              matrix.name + ": dsyevd of A");
            }
            // A T with NaN (a flaw of the reduction) has no eigenvalues: NaN, judged as the other measures.
            std::vector<double> mu;
            m.eigenvalues = Verification::serialEigensystem(n, t, mu, nullptr) == 0
                                ? Verification::eigenvalueError(mu.data(), lambda.data(), n)
                                : NAN;
        }
        return m;
    }

    static std::string format(const char *pattern, double value)
    {
        char text[64];
        std::snprintf(text, sizeof(text), pattern, value);
        return text;
    }

    /// A tolerance of @p factor units of max(n, kFloorRows) eps.
    static double tolerance(double factor, Index n)
    {
        return factor * static_cast<double>(std::max(n, kFloorRows)) * kEps;
    }

    static void check(const Measures &m, Index n, const std::string &where)
    {
        Checks::check(m.similarity <= tolerance(kSimilarityTolerance, n),
                      where + format(": ||A Q - Q T|| / ||A|| %.2e", m.similarity) + " (worst in column " +
                          std::to_string(m.worstColumn) + ")" +
                          format(", tolerance %.2e", tolerance(kSimilarityTolerance, n)));
        Checks::check(m.orthogonality <= tolerance(kOrthogonalityTolerance, n),
                      where + format(": ||Q^T Q - I|| %.2e", m.orthogonality) +
                          format(", tolerance %.2e", tolerance(kOrthogonalityTolerance, n)));
        Checks::check(m.trace <= tolerance(kTraceTolerance, n),
                      where + format(": trace %.2e", m.trace) + format(", tolerance %.2e", tolerance(kTraceTolerance, n)));
        Checks::check(m.norm <= tolerance(kNormTolerance, n),
                      where + format(": Frobenius norm %.2e", m.norm) +
                          format(", tolerance %.2e", tolerance(kNormTolerance, n)));
        Checks::check(m.eigenvalues <= tolerance(kEigenvalueTolerance, n),
                      where + format(": eigenvalues of T %.2e", m.eigenvalues) +
                          format(", tolerance %.2e", tolerance(kEigenvalueTolerance, n)));
    }

    // ---- 3. T independent of the number of threads -------------------------------------

    /// T (d, then the h parts of e) of the random test matrix of size @p n, reduced with @p threads threads.
    static std::vector<double> reduceWithThreads(Index n, Index blockSize, int threads)
    {
        const ProcessGrid grid(MPI_COMM_WORLD, GridOrder::ColumnMajor);
        const LocalLayout layout(n, grid.rows(), grid.cols(), grid.myRow(), grid.myCol(), blockSize);
        const Index ld = layout.ld();
        std::vector<double> a = TestMatrix::local(n, kSeed, layout, ld);
        std::vector<double> de(static_cast<std::size_t>((1 + m_h) * n), 0.0);  // d, then e's parts at lde = n
        const int saved = omp_get_max_threads();
        omp_set_num_threads(threads);
        {
            PentadiagonalReduction reduction(grid, n, blockSize, m_h, false, 0, m_tileRows, m_tileColumns);
            reduction.reduce(a.data(), ld, de.data(), &de[static_cast<std::size_t>(n)], n);
        }
        omp_set_num_threads(saved);
        return de;
    }

    // ---- 2. Back-transformation alone ------------------------------------------------

    /// max |Q - Q_serial| and ||Q^T Q - I||_F for arbitrary reflectors (see the file comment).
    static std::pair<double, double> backTransformationAlone(GridOrder gridOrder, Index n, Index blockSize)
    {
        const ProcessGrid grid(MPI_COMM_WORLD, gridOrder);
        const LocalLayout layout(n, grid.rows(), grid.cols(), grid.myRow(), grid.myCol(), blockSize);
        const Index ld = layout.ld();
        // Reflector i: rows 0 .. i - h of column i of the test matrix; the rows below are zero, as the reduction
        // leaves them (the blocks read row i - h + 1 too).
        const auto entry = [](Index i, Index j) {
            return i + m_h <= j ? TestMatrix::element(kReflectorSeed, i, j) : 0.0;
        };
        std::vector<double> a(static_cast<std::size_t>(ld * layout.colCapacity()), 0.0);
        for (Index jl = 0, cols = layout.localCols(); jl < cols; ++jl)
        {
            for (Index il = 0, rows = layout.localRows(); il < rows; ++il)
            {
                a[static_cast<std::size_t>(il + jl * ld)] = entry(layout.globalRow(il), layout.globalCol(jl));
            }
        }
        // sigma_i = -||v_i||^2 / (2 v_i(i - h)): the stage's beta_i = 1 / (v_i(i - h) sigma_i) = -2 / ||v_i||^2.
        std::vector<double> sigma(static_cast<std::size_t>(n), 0.0);
        std::vector<double> scalar(static_cast<std::size_t>(n), 0.0);
        for (Index i = m_h; i < n; ++i)
        {
            double squares = 0.0;
            for (Index r = 0; r <= i - m_h; ++r)
            {
                squares += entry(r, i) * entry(r, i);
            }
            sigma[static_cast<std::size_t>(i)] = -squares / (2.0 * entry(i - m_h, i));
            scalar[static_cast<std::size_t>(i)] = -2.0 / squares;
        }
        std::vector<double> q(static_cast<std::size_t>(ld * layout.colCapacity()), 0.0);
        for (Index jl = 0, cols = layout.localCols(); jl < cols; ++jl)
        {
            const Index j = layout.globalCol(jl);
            if (j % grid.rows() == grid.myRow())
            {
                q[static_cast<std::size_t>(layout.localRow(j) + jl * ld)] = 1.0;
            }
        }
        {
            BackTransformation backTransformation(grid, n, blockSize, m_h, false, m_wTileColumns, m_updateTileRows,
                                                  m_updateTileColumns);
            std::vector<double> beta = sigma;
            backTransformation.apply(a.data(), ld, beta.data(), q.data(), ld);
        }
        const std::vector<double> fullQ = gatherFull(grid, layout, q.data(), ld);

        // Serially: Z := I; for i = h .. n - 1: Z := (I + scalar_i v_i v_i^T) Z.
        std::vector<double> z(static_cast<std::size_t>(n * n), 0.0);
        for (Index i = 0; i < n; ++i)
        {
            z[static_cast<std::size_t>(i + i * n)] = 1.0;
        }
        for (Index i = m_h; i < n; ++i)
        {
            const Index length = i - m_h + 1;
            for (Index j = 0; j < n; ++j)
            {
                double product = 0.0;
                for (Index r = 0; r < length; ++r)
                {
                    product += entry(r, i) * z[static_cast<std::size_t>(r + j * n)];
                }
                product *= scalar[static_cast<std::size_t>(i)];
                for (Index r = 0; r < length; ++r)
                {
                    z[static_cast<std::size_t>(r + j * n)] += entry(r, i) * product;
                }
            }
        }
        double difference = 0.0;
        for (std::size_t k = 0, end = z.size(); k < end; ++k)
        {
            difference = std::max(difference, std::abs(fullQ[k] - z[k]));
        }
        std::vector<double> gram = multiply(n, fullQ, fullQ, true);
        for (Index i = 0; i < n; ++i)
        {
            gram[static_cast<std::size_t>(i + i * n)] -= 1.0;
        }
        return {difference, frobenius(gram)};
    }

    static void printHeader()
    {
        std::printf("%-18s %-8s %10s %7s %10s %10s %10s %10s\n", "matrix", "blocks", "||AQ-QT||", "column",
                    "||QTQ-I||", "trace", "norm", "eig. T");
    }

    static void printLine(const std::string &matrix, const std::string &blocks, const Measures &m)
    {
        std::printf("%-18s %-8s %10.2e %7lld %10.2e %10.2e %10.2e %10.2e\n", matrix.c_str(), blocks.c_str(),
                    m.similarity, static_cast<long long>(m.worstColumn), m.orthogonality, m.trace, m.norm,
                    m.eigenvalues);
    }

    static std::string blocksName(const BlockSizes &sizes)
    {
        return std::to_string(sizes.reduction) + "/" + std::to_string(sizes.backTransformation);
    }

    /// Sections 1 to 3 for the current h (m_h); @p onlyN > 0: only that size.
    static void runHalfBandwidth(Index onlyN, const std::vector<GridOrder> &orders, const std::vector<Index> &sizes)
    {
        // 1. Reduction with back-transformation.
        std::vector<std::string> order;
        std::map<std::string, Measures> worst;
        if (m_rank == 0 && onlyN > 0)
        {
            std::printf("reduction with back-transformation, h = %lld, n = %lld\n", static_cast<long long>(m_h),
                        static_cast<long long>(onlyN));
            printHeader();
        }
        for (const GridOrder gridOrder : orders)
        {
            for (const Index n : sizes)
            {
                for (const Matrix &matrix : matrices(n))
                {
                    if (std::find(order.begin(), order.end(), matrix.name) == order.end())
                    {
                        order.push_back(matrix.name);
                    }
                    for (const BlockSizes &blocks : blockSizes())
                    {
                        const Measures m = reduceAndMeasure(gridOrder, matrix, n, blocks);
                        check(m, n,
                              matrix.name + ", h = " + std::to_string(m_h) + ", blocks " + blocksName(blocks) +
                                  ", order " + ProcessGrid::orderLetter(gridOrder) + ", n = " + std::to_string(n));
                        worst[matrix.name].include(m);
                        if (m_rank == 0 && onlyN > 0)
                        {
                            printLine(matrix.name, blocksName(blocks), m);
                            std::fflush(stdout);
                        }
                    }
                }
            }
        }
        if (m_rank == 0 && onlyN == 0)
        {
            std::printf("reduction with back-transformation, h = %lld, worst values over n = 1 .. 200, both grid "
                        "orders and block sizes (tolerances %.0f, %.0f, %.0f, %.0f, %.0f times max(n, %lld) eps):\n",
                        static_cast<long long>(m_h), kSimilarityTolerance, kOrthogonalityTolerance, kTraceTolerance,
                        kNormTolerance, kEigenvalueTolerance, static_cast<long long>(kFloorRows));
            printHeader();
            for (const std::string &matrix : order)
            {
                printLine(matrix, "all", worst[matrix]);
            }
        }

        // 2. Back-transformation alone.
        double worstSerial = 0.0;
        double worstOrthogonality = 0.0;
        for (const GridOrder gridOrder : orders)
        {
            for (const Index n : sizes)
            {
                for (const Index blockSize : {1, 5, 16, 128})
                {
                    const auto [serial, orthogonality] = backTransformationAlone(gridOrder, n, blockSize);
                    const std::string where = "back-transformation alone, h = " + std::to_string(m_h) +
                                              ", block size " + std::to_string(blockSize) + ", order " +
                                              ProcessGrid::orderLetter(gridOrder) + ", n = " + std::to_string(n);
                    Checks::check(serial <= tolerance(kSerialTolerance, n),
                                  where + format(": max |Q - Q_serial| %.2e", serial) +
                                      format(", tolerance %.2e", tolerance(kSerialTolerance, n)));
                    Checks::check(orthogonality <= tolerance(kOrthogonalityTolerance, n),
                                  where + format(": ||Q^T Q - I|| %.2e", orthogonality) +
                                      format(", tolerance %.2e", tolerance(kOrthogonalityTolerance, n)));
                    worstSerial = std::max(worstSerial, serial);
                    worstOrthogonality = std::max(worstOrthogonality, orthogonality);
                }
            }
        }
        if (m_rank == 0)
        {
            std::printf("back-transformation alone, h = %lld (block sizes 1, 5, 16, 128): max |Q - Q_serial| %.2e, "
                        "||Q^T Q - I|| %.2e (tolerances %.0f and %.0f times max(n, %lld) eps)\n",
                        static_cast<long long>(m_h), worstSerial, worstOrthogonality, kSerialTolerance,
                        kOrthogonalityTolerance, static_cast<long long>(kFloorRows));
        }

        // 3. T independent of the number of threads.
        for (const auto &[n, blockSize] : {std::pair<Index, Index>{130, 48}, std::pair<Index, Index>{1000, 4}})
        {
            if (onlyN == 0)
            {
                Checks::check(Checks::sameBits(reduceWithThreads(n, blockSize, 1),
                                               reduceWithThreads(n, blockSize, omp_get_max_threads())),
                              "T with 1 and " + std::to_string(omp_get_max_threads()) + " threads, h = " +
                                  std::to_string(m_h) + ", n = " + std::to_string(n) + ", block size " +
                                  std::to_string(blockSize) + ": not bit for bit equal");
            }
        }
    }

public:
    ReductionInvariantsTest() = delete;

    /// Runs all checks; returns the exit code.
    static int run(int argc, char **argv)
    {
        int provided = MPI_THREAD_SINGLE;
        MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
        MPI_Comm_rank(MPI_COMM_WORLD, &m_rank);

        Index onlyN = 0;
        Index onlyH = 0;
        bool wide = false;
        for (int i = 1; i < argc; ++i)
        {
            if (std::strcmp(argv[i], "--wide") == 0)
            {
                wide = true;
            }
            else if (i + 1 < argc && std::strcmp(argv[i], "--n") == 0)
            {
                onlyN = std::atoll(argv[++i]);
            }
            else if (i + 1 < argc && std::strcmp(argv[i], "--h") == 0)
            {
                onlyH = std::atoll(argv[++i]);
            }
            else if (i + 1 < argc && std::strcmp(argv[i], "--tile") == 0)
            {
                const std::string tile = argv[++i];
                const std::size_t times = tile.find('x');
                m_tileRows = std::atoll(tile.substr(0, times).c_str());
                m_tileColumns = times == std::string::npos ? 0 : std::atoll(tile.substr(times + 1).c_str());
            }
            else if (i + 1 < argc && std::strcmp(argv[i], "--bt-tiles") == 0)
            {
                const std::string tiles = argv[++i];
                const std::size_t comma = tiles.find(',');
                const std::size_t times = tiles.find('x');
                m_wTileColumns = std::atoll(tiles.substr(0, comma).c_str());
                if (comma != std::string::npos)
                {
                    m_updateTileRows = std::atoll(tiles.substr(comma + 1, times - comma - 1).c_str());
                    m_updateTileColumns = times == std::string::npos ? 0 : std::atoll(tiles.substr(times + 1).c_str());
                }
            }
        }
        const std::vector<GridOrder> orders =
            onlyN > 0 ? std::vector<GridOrder>{GridOrder::ColumnMajor}
                      : std::vector<GridOrder>{GridOrder::ColumnMajor, GridOrder::RowMajor};
        const std::vector<Index> sizes =
            onlyN > 0 ? std::vector<Index>{onlyN} : std::vector<Index>{1, 2, 3, 7, 63, 64, 65, 130, 200};

        // The half-bandwidths: 2, "--h H" that one, "--wide" every supported h > 2.
        std::vector<Index> heights;
        if (wide)
        {
            []<int... Hs>(std::vector<Index> &list, std::integer_sequence<int, Hs...>) {
                (list.push_back(Hs), ...);
            }(heights, SupportedHalfBandwidths{});
            std::erase(heights, Index{2});
        }
        else
        {
            heights.push_back(onlyH > 0 ? onlyH : 2);
        }
        for (const Index h : heights)
        {
            m_h = h;
            const auto start = std::chrono::steady_clock::now();
            runHalfBandwidth(onlyN, orders, sizes);
            if (wide && m_rank == 0)
            {
                const std::chrono::duration<double> seconds = std::chrono::steady_clock::now() - start;
                std::printf("h = %lld: %.1f s\n", static_cast<long long>(h), seconds.count());
                std::fflush(stdout);
            }
        }

        const int result = Checks::summarise("reduction and back-transformation by their invariants");
        MPI_Finalize();
        return result;
    }
};

}  // namespace EigenExa::Testing

int main(int argc, char **argv)
{
    return EigenExa::Testing::ReductionInvariantsTest::run(argc, argv);
}
