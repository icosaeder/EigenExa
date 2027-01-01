/**
 * @file BackTransformation.hpp
 * @brief Back-transformation Z := Q Z of the eigenvectors of the
 *        pentadiagonal T to those of A (library-internal; roadmap phase 3).
 *
 * Replaces eigen_common_trbakwy (the reference's C++ in
 * src/trbakwy4/trbakwy4.hpp; the Fortran src/trbakwy4.F only forwards to it).
 *
 * The reduction leaves Q as a product of Householder reflectors in the
 * columns of A: the reflector of global column i (0-based, i >=
 * halfBandwidth) is v_i = a(0 .. i - halfBandwidth, i), distributed like A,
 * and its scalar is derived from beta (the second half of the reduction's e).
 * Applying the reflector of column i to Z means
 * @f[
 *   w := \beta_i Z^T v_i, \qquad Z := Z + v_i w^T .
 * @f]
 * The stage has three parts (doc/C++PORT.md, roadmap phase 3):
 *  1. normalisation: beta_i := 1 / (a(i - halfBandwidth, i) beta_i), or 1
 *     where that product is 0, for the first singleReflectorCount() columns;
 *  2. single reflectors: the first singleReflectorCount() reflectors one by
 *     one (this file, step 3.1);
 *  3. blocks of blockSize reflectors, the rest: gathering a block V of
 *     reflectors into the grid row (step 3.2), applying it at once in the
 *     compact WY form (step 3.3):
 *       S := -V^T V (lower triangle), W := V^T Z, both summed over the
 *       grid column; diag(S) := diag(S) / 2 (1 where 0);
 *       V := V S^-1; Z := Z + V W.
 *
 * Bit for bit equal to the reference (D18: no contraction in builds with the
 * reference): the BLAS calls have the reference's shapes (single
 * reflectors: ddot on the first localCols mod 8 columns, dgemv / dger on
 * groups of 8 columns, daxpy on the remainder; blocks: S in 16 x 16 tiles,
 * dtrsm on the rows of V split over the threads as in the reference), but
 * for the tiles of W and of the update, larger than the reference's 64
 * columns and 128 x 48 since N6c4 (kWTileBytes, kUpdateTileRows): a
 * dgemm's element is its own sum over k, so the tiles change no result
 * with the BLAS tried (MKL, OpenBLAS, the reference BLAS;
 * backtransform_probe). Every tile is computed by one BLAS call, so apart
 * from the dtrsm split the result does not depend on the number of
 * threads. Exception: for block sizes not divisible by 16, the reference's
 * last S tiles are one row and column larger and read beyond V (undefined
 * behaviour); here they end at the block's size, so the results can differ
 * at rounding level.
 *
 * Fortran / reference names: n, nvec = n (mode 'A', D1), iblk =
 * halfBandwidth, m = blockSize, nx = singleReflectorCount(), v1 = the
 * reflector, ss1 = the products w, x_COMM_WORLD = colComm, y_COMM_WORLD =
 * rowComm, TRD_COMM_WORLD = comm.
 */
#pragma once

#include "EigenExa/PentaSolver.hpp"
#include "EigenExa/Types.hpp"
#include "SolverLayout.hpp"
#include "Timer.hpp"

#include <algorithm>
#include <vector>

namespace EigenExa
{

class ProcessGrid;
struct GridPlace;

/// Back-transformation of the eigenvectors for one matrix size; owns its workspace.
class BackTransformation
{
private:
    /// Largest block size (the reference's nsm).
    static constexpr Index kMaxBlockSize = 256;

    /// Columns of Z per dgemv / dger call (the reference's groups of 8).
    static constexpr Index kGroupWidth = 8;

    /// The doubles of the lower triangle of an m x m matrix, with its diagonal.
    static constexpr Index triangleSize(Index m) { return m * (m + 1) / 2; }

    /// Tile size of S = -V^T V (the reference's blas_chunk1, blas_chunk2).
    static constexpr Index kSTile = 16;

    /// The rows of V per thread in V := V S^-1 are a multiple of this.
    static constexpr Index kSolveRowMultiple = 16;

public:
    /**
     * Bytes of a tile of W = V^T Z (blockSize x columns): 256 KiB, so
     * kWTileBytes / (8 blockSize) columns of Z per tile, 256 at the default
     * block size 128 (N6c4; the reference's blas_chunk3 was 64 columns).
     * Each tile reads all of V, so wider tiles read V less often (V's
     * traffic blockSize / columns times Z's); but the BLAS keeps the tile of
     * W in the core's L2 cache while it sums over the rows. On Varuna
     * (i9-11900K, 512 KiB L2 per core; 4 processes of 2 threads, MKL;
     * backtransform_probe) 256 columns (256 KiB) ran 1.21 to 1.24 times 64,
     * 512 columns (512 KiB) and one tile per thread 0.66 to 0.82 times; on
     * an Apple Silicon Mac (OpenBLAS) every width 1.02 to 1.11 times 64. The
     * constructor's wTileColumns sets the columns (Options::backTransformWTileColumns).
     */
    static constexpr Index kWTileBytes = Index{256} << 10;

    /**
     * Rows of Z per tile of the update Z := Z + V W: 128 (the reference's
     * chunk_m), with kUpdateTileColumns 384 (its chunk_n was 48; N6c4). The
     * row tiles run fastest, so V is read once per strip of
     * kUpdateTileColumns columns: its traffic blockSize / (2 x columns)
     * times Z's reading and writing, 1.33 at 48 columns, 0.17 at 384. On
     * Varuna (as kWTileBytes) 128 x 384 ran 1.26 to 1.83 times 128 x 48 at
     * local sizes 10000 to 15000 (removing a drop from 318 to 211 GFLOP/s
     * between 12500 and 15000), on the Mac 1.18 to 1.25 times; the best or
     * within a few % of it on both. The constructor's updateTileRows,
     * updateTileColumns set them (Options::backTransformUpdateTileRows,
     * backTransformUpdateTileColumns).
     */
    static constexpr Index kUpdateTileRows = 128;

    /// Columns of Z per tile of the update (see kUpdateTileRows).
    static constexpr Index kUpdateTileColumns = 384;

    /// The default columns of Z per tile of W for @p blockSize reflectors per block (clamped as the
    /// constructor's; kWTileBytes).
    static constexpr Index wTileColumnsFor(Index blockSize)
    {
        const Index block = std::clamp<Index>(blockSize, 1, kMaxBlockSize);
        return std::max<Index>(kWTileBytes / (static_cast<Index>(sizeof(double)) * block), 1);
    }

private:
    const ProcessGrid &m_grid;
    SolverLayout m_layout;
    Index m_n = 0;
    Index m_blockSize = 1;
    Index m_halfBandwidth = 0;

    /// Columns of Z per tile of W (wTileColumnsFor(m_blockSize) unless the constructor sets it).
    Index m_wTileColumns = 1;

    /// Rows and columns of Z per tile of the update (kUpdateTileRows, kUpdateTileColumns unless set).
    Index m_updateTileRows = 1;
    Index m_updateTileColumns = 1;

    /// One reflector, local rows (the reference's v1).
    std::vector<double> m_reflector;

    /// w = Z^T v for the local columns of Z (the reference's ss1).
    std::vector<double> m_products;

    /// This process's columns of a block of reflectors, packed for the gather.
    std::vector<double> m_packed;

    /// The packed columns of all processes of the grid row (the reference's trbk_buf).
    std::vector<double> m_gathered;

    /// A block of reflectors V, local rows (the reference's v1, v2, v3).
    std::vector<double> m_block;

    /// S of a block, blockSize x blockSize with leading dimension blockSize (lower triangle and diagonal tiles).
    std::vector<double> m_s;

    /**
     * The message that sums a block's products over the grid column: S's
     * lower triangle packed by columns (triangleSize(blockSize) doubles),
     * then W (blockSize x local columns of Z). The reference sent all of S
     * padded to 256 x 256 and 6 timing values (the reference's ss1, ss2,
     * ss3; optimisation.md C7).
     */
    std::vector<double> m_blockProducts;

    /// Whether apply() measures the times of its parts (Options::logTimings; Q34).
    bool m_timed = false;
    /// The times of the parts of the last apply() (all 0 unless m_timed).
    PentaSolver::BackTransformationTimings m_timings;
    /// The timer of the parts in the current apply(): each part laps it at its end (disabled outside apply()).
    Timer m_timer{false};

    /**
     * Number of leading columns whose reflectors are applied one by one
     * (the reference's nx): ((n - halfBandwidth) mod blockSize) +
     * halfBandwidth, at most n; the rest comes in whole blocks.
     */
    Index singleReflectorCount() const;

    /**
     * @brief Part 1: beta_i := 1 / (a(i - halfBandwidth, i) beta_i) for
     *        halfBandwidth <= i < count (1 where the product is 0); beta_i := 0
     *        for i < halfBandwidth. Collective over the grid.
     */
    void normalise(const double *a, Index lda, double *beta, Index count) const;

    /**
     * @brief Part 2 for global column @p column: Z := Z + v (scale Z^T v)^T
     *        with the reflector v of that column. Collective over the grid.
     */
    void applySingleReflector(Index column, double scale, const double *a, Index lda, double *z, Index ldz);

    /**
     * Leading dimension of a block of reflectors V: the reference's nm
     * (padded against cache thrashing, CachePadding) for lda = the layout's
     * ld(). The reference derives it from the caller's lda, so that V (and
     * its three buffers) grow with the caller's padding; the port's V holds
     * the local rows only (step 6.3).
     */
    Index blockLeadingDimension() const;

    /// The same for a layout's leading dimension @p ld (for workspaceBytes()).
    static Index blockLeadingDimension(Index ld);

    /**
     * @brief Part 3, first step: gathers the block of reflectors of global
     *        columns first .. first + blockSize - 1 into every process of
     *        the grid row (the reference's trbakwy_datacast). Collective over
     *        the grid row.
     *
     * Column j of @p v gets the local rows of a(:, first + j) whose global
     * row is below first + blockSize - halfBandwidth (as many as the longest
     * reflector of the block has); of these, the rows with global row
     * >= first + j are set to 0. Rows of @p v below that are not touched.
     *
     * @param first Global column of the block's first reflector.
     * @param a     The reflectors (local part of A).
     * @param lda   Leading dimension of @p a.
     * @param v     Output: the block, blockSize columns.
     * @param ldv   Leading dimension of @p v, at least the local rows.
     */
    void gatherBlock(Index first, const double *a, Index lda, double *v, Index ldv);

    /**
     * @brief Part 3, second step: applies the block of reflectors of global
     *        columns first .. first + blockSize - 1, gathered into m_block
     *        (leading dimension @p ldv), to Z (the reference's
     *        eigen_trbakwy_block_body). Collective over the grid column.
     */
    void applyBlock(Index first, double *z, Index ldz, Index ldv);

public:
    /**
     * @brief Prepares the back-transformation for n x n matrices on @p grid.
     * @param grid          Process grid; must outlive this object.
     * @param n             Matrix size, n >= 1.
     * @param blockSize     Reflectors per block (m_backward); clamped to
     *                      [1, 256] as in the reference.
     * @param halfBandwidth Half-bandwidth of T (2 for the pentadiagonal T).
     * @param timed         Whether apply() measures the times of its parts
     *                      (timings(); Options::logTimings).
     * @param wTileColumns  Columns of Z per tile of W: 0 (default)
     *                      wTileColumnsFor(blockSize), else positive (N6c4;
     *                      Options::backTransformWTileColumns, tests).
     * @param updateTileRows  Rows of Z per tile of the update: 0 (default)
     *                      kUpdateTileRows, else positive.
     * @param updateTileColumns  Its columns: 0 (default)
     *                      kUpdateTileColumns, else positive.
     */
    BackTransformation(const ProcessGrid &grid, Index n, Index blockSize, Index halfBandwidth, bool timed,
                       Index wTileColumns = 0, Index updateTileRows = 0, Index updateTileColumns = 0);

    /**
     * @brief The bytes this process's back-transformation of n x n matrices
     *        on @p grid allocates, without A and Z
     *        (PentaSolver::memoryEstimate, S13a2); the gathered block for
     *        its largest local rows. Not the MPI's and the BLAS's memory.
     */
    static std::size_t workspaceBytes(const GridPlace &grid, Index n, Index blockSize, Index halfBandwidth);

    /**
     * @brief Z := Q Z. Collective over the grid.
     *
     * @param a    The reflectors, as the reduction left them in A (local part).
     * @param lda  Leading dimension of @p a.
     * @param beta The second half of the reduction's e (n elements, on every
     *             process); normalised in place (part 1), as in the reference.
     * @param z    In: local part of the eigenvectors of T. Out: those of A.
     * @param ldz  Leading dimension of @p z.
     */
    void apply(const double *a, Index lda, double *beta, double *z, Index ldz);

    /// The times of the parts of the last apply() on this process (all 0 unless timed).
    const PentaSolver::BackTransformationTimings &timings() const { return m_timings; }
};

}  // namespace EigenExa
