/**
 * @file BandKernels.hpp
 * @brief BI2's kernels on a symmetric band T of half-bandwidth H: Gaussian
 *        elimination of T - x I (the eigenvalue count and the factors),
 *        solves with the factors, and T z (library-internal; optimisation.md,
 *        N6, step N6b1).
 *
 * The kernels of the former PentadiagonalKernels.hpp (route P, L4, steps
 * S2, S12b; removed in N6b2b), written for any half-bandwidth H, a
 * compile-time constant (the rows of the elimination are arrays of 3H + 1
 * numbers, which the compiler keeps in registers where they fit); for H = 2
 * they perform its operations in its order, so they give its bits (checked
 * in N6b1 by prototype/bench/band_kernels.cpp, and by the solver's digests).
 *
 * Every kernel is a template over the number type Real, double,
 * DoubleDouble (L3) or QuadDouble (L14): the same code computes in double
 * precision (bisection, starting vectors), in double-double (the Rayleigh
 * quotient iteration) and in quad-double (the 212-bit path, step S8).
 *
 * The elimination (Martin and Wilkinson's arrangement, as in their band
 * routines). The rows of T - x I are brought in one by one. Row r is
 * eliminated against the pivotal rows r-H .. r-1 in turn, and before each
 * elimination it is exchanged with the pivotal row if its entry in the pivot
 * column is larger in magnitude. So every multiplier is at most 1 in
 * magnitude (partial pivoting), and only rows 0 .. r are involved when row r
 * is done, which gives the leading principal minors:
 *     det_r = (-1)^(exchanges so far) * (product of the pivots of rows 0 .. r),
 *     det_r / det_{r-1} = (-1)^(exchanges of row r)
 *                         * (pivots of rows r-H .. r after row r)
 *                         / (pivots of rows r-H .. r-1 before row r).
 * By Sturm's theorem, the number of eigenvalues of T below x is the number
 * of sign changes in det_0 = 1, det_1, ..., det_n, i.e. the number of r with
 * det_r / det_{r-1} < 0; only signs are needed, never the minors themselves.
 * Exchanges widen the upper band: a pivotal row holds the columns r .. r+2H.
 * A pivot that is exactly zero (x an eigenvalue of a leading principal
 * submatrix) is replaced by pivmin > 0, the convention of LAPACK's
 * bisection; then the factors are never singular, and inverse iteration
 * with x at an exact eigenvalue still works (as LAPACK's dstein).
 *
 * Accuracy: Gaussian elimination with partial pivoting of a band matrix is
 * backward stable, with a growth of the entries bounded by a constant that
 * depends on the bandwidth only; so the computed count is the exact count of
 * a matrix close to T - x I (the count is right at every x far enough from
 * all eigenvalues), and a solve has a small backward error. Both grow with
 * H: measured (N6a1, N6a5) the solve's backward error at most about 1, 5,
 * 100, 55 eps at H = 2, 8, 12, 16 and the growth at most 2.7, 5.2, 6.1, 7.8
 * on random bands; the tests measure both (tests/test_band_kernels.cpp).
 *
 * Cost per row: count and factorise about 3 (H + 1) H flops and H
 * divisions (the factorisation storing 3H + 1 numbers), solve about 6H
 * flops and 1 division, apply 4H + 1. Workspace of a factorisation:
 * 3H + 1 Real and H bytes per row (BandFactors).
 *
 * The half-bandwidth at run time (N6b2a; Kon: decision B). BI2 holds h at
 * run time, as Band (a view of T with h off-diagonals); BandDispatch calls
 * BandKernels<H> for H = h, one switch per call (negligible against its
 * O(n) work). The supported half-bandwidths are listed once, in
 * SupportedHalfBandwidths: the dispatch, kMaxHalfBandwidth and the tests
 * follow from that list. The factors record their h, so a solve goes to the
 * kernels that factorised.
 */
#pragma once

#include "DoubleDouble.hpp"
#include "QuadDouble.hpp"

#include "EigenExa/Types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <utility>
#include <vector>

namespace EigenExa
{

/**
 * @brief The symmetric band T of half-bandwidth H as H + 1 arrays (a view;
 *        the arrays are not owned): d[i] = T(i, i), o[k-1][i] = T(i, i+k)
 *        for k = 1 .. H.
 *
 * The arrays have n elements each and are zero-padded: o[k-1][i] = 0 for
 * i + k >= n (the kernels read them as the entries of row r beyond the
 * matrix, which must be zero). For H = 2: o = {e, f}, the layout of the
 * subdiagonals that PentaSolver hands to its eigensolver (e and e + lde).
 */
template <int H>
struct SymmetricBand
{
    static_assert(H >= 1, "half-bandwidth at least 1");

    Index n = 0;
    const double *d = nullptr;
    std::array<const double *, H> o{};
};

/// The factors of T - x I from BandKernels<H>::factorise, for solves (of BandKernels<h>).
template <class Real>
struct BandFactors
{
    Index n = 0;
    int h = 0;                             ///< The half-bandwidth H of the kernels that factorised
    std::vector<Real> upper;               ///< 2H + 1 per row: pivotal row r, columns r .. r+2H
    std::vector<Real> multiplier;          ///< H per row: of row r against the pivotal rows r-H .. r-1
    std::vector<std::uint8_t> exchanged;   ///< H per row: whether row r was exchanged with them first
};

/// The kernels on the symmetric band of half-bandwidth H (stateless: static members only).
template <int H>
class BandKernels
{
private:
    static constexpr int kWidth = 2 * H + 1;  ///< Entries of a pivotal row: columns r .. r+2H.
    static constexpr int kRow = 3 * H + 1;    ///< Entries of row r during its elimination: columns r-H .. r+2H.
    static constexpr int kSlots = H + 1;      ///< Pivotal rows held: r-H .. r, at index (row mod (H + 1)).

    /// Entry c = 0 .. 2H of row r of T without the shift: column r - H + c (zero outside the band and the matrix).
    static double entry(const SymmetricBand<H> &band, Index r, int c)
    {
        if (c < H)  // left of the diagonal: T(r, r - (H - c)) = o[H - c - 1][r - (H - c)]
        {
            const Index column = r - H + c;
            return column >= 0 ? band.o[static_cast<std::size_t>(H - c - 1)][column] : 0.0;
        }
        return c == H ? band.d[r] : band.o[static_cast<std::size_t>(c - H - 1)][r];
    }

    /// (T z)_r: row r of T times z, in the order d, then the entries left, then right of the diagonal.
    template <class Real>
    static Real rowTimes(const SymmetricBand<H> &band, const Real *z, Index r)
    {
        const Index n = band.n;
        Real value = Real(band.d[r]) * z[r];
        for (int k = 1; k <= H; ++k)
        {
            if (r >= k)
            {
                value = value + Real(band.o[static_cast<std::size_t>(k - 1)][r - k]) * z[r - k];
            }
        }
        for (int k = 1; k <= H; ++k)
        {
            if (r + k < n)
            {
                value = value + Real(band.o[static_cast<std::size_t>(k - 1)][r]) * z[r + k];
            }
        }
        return value;
    }

public:
    BandKernels() = delete;

    /**
     * Whether countBatch() interleaves its shifts. It pays while its W rows
     * and W x (H + 1) pivotal rows stay in registers: measured (N6a1, N6a5;
     * GCC 13 and icpx) 2 to 3 times faster per shift than count() up to
     * H = 4, no faster from H = 6 on (the compilers stop vectorising it).
     * Otherwise countBatch() counts one shift after the other.
     */
    static constexpr bool kBatchPays = H <= 4;

    /// |x| for the number types.
    static double magnitude(double x) { return std::abs(x); }
    static DoubleDouble magnitude(const DoubleDouble &x) { return DoubleDouble::abs(x); }
    static QuadDouble magnitude(const QuadDouble &x) { return QuadDouble::abs(x); }

    /**
     * @brief Gaussian elimination of T - x I (see the file comment).
     * @param band    T.
     * @param x       The shift.
     * @param pivmin  Replaces a pivot that is exactly zero; > 0. It perturbs
     *                T - x I by up to pivmin. For a count, any tiny value
     *                will do. For factors that are used in solves, take about
     *                the unit roundoff of Real times ||T|| (u ||T||, u = 2^-53
     *                or 2^-106): larger, and the solve's backward error is
     *                pivmin / ||T|| (eps ||T|| in a double-double solve gave
     *                a backward error of eps, step S2); for T = 0 it must not
     *                underflow.
     * @param factors If not null: the factors, for solve() (resized here).
     * @return The number of eigenvalues of T below x (exactly: of the
     *         matrix the elimination effectively factorised).
     */
    template <class Real>
    static Index eliminate(const SymmetricBand<H> &band, const Real &x, const Real &pivmin,
                           BandFactors<Real> *factors)
    {
        const Index n = band.n;
        const Real zero(0.0);
        if (factors != nullptr)
        {
            factors->n = n;
            factors->h = H;
            factors->upper.assign(static_cast<std::size_t>(kWidth * n), zero);
            factors->multiplier.assign(static_cast<std::size_t>(H * n), zero);
            factors->exchanged.assign(static_cast<std::size_t>(H * n), 0);
        }
        // The pivotal rows r-H .. r, at index (row mod (H + 1)); zero before row 0.
        Real pivotal[kSlots][kWidth];
        for (auto &pivotalRow : pivotal)
        {
            for (Real &value : pivotalRow)
            {
                value = zero;
            }
        }
        Index below = 0;
        Index rowSlot = 0;  // r mod (H + 1)
        for (Index r = 0; r < n; ++r, rowSlot = rowSlot == H ? 0 : rowSlot + 1)
        {
            // Row r of T - x I, columns r-H .. r+2H (the last H are fill-in).
            Real row[kRow];
            for (int c = 0; c < H; ++c)
            {
                row[c] = Real(entry(band, r, c));
            }
            row[H] = Real(band.d[r]) - x;
            for (int c = H + 1; c < kWidth; ++c)
            {
                row[c] = Real(entry(band, r, c));
            }
            for (int c = kWidth; c < kRow; ++c)
            {
                row[c] = zero;
            }
            // The pivotal rows r-H .. r-1, and whether det_r / det_{r-1} < 0; first the signs of the old pivots.
            Real *pivots[H];
            bool negativeRatio = false;
            for (int k = 0; k < H; ++k)
            {
                pivots[k] = pivotal[rowSlot + 1 + k <= H ? rowSlot + 1 + k : rowSlot + k - H];
                negativeRatio = negativeRatio != (pivots[k][0] < zero);
            }

            // Eliminate the entry in column r-H+k (row[k]) against pivotal row r-H+k, k = 0 .. H-1.
            for (int k = 0; k < H; ++k)
            {
                if (r < H - k)
                {
                    continue;
                }
                Real *pivot = pivots[k];
                const bool exchange = magnitude(row[k]) > magnitude(pivot[0]);
                for (int c = 0; c < kWidth; ++c)
                {
                    const Real larger = exchange ? row[k + c] : pivot[c];
                    row[k + c] = exchange ? pivot[c] : row[k + c];
                    pivot[c] = larger;
                }
                negativeRatio = negativeRatio != exchange;
                Real m = zero;
                if (!(pivot[0] == zero))  // else row[k] is zero too: nothing to eliminate
                {
                    m = row[k] / pivot[0];
                    for (int c = 1; c < kWidth; ++c)
                    {
                        row[k + c] = row[k + c] - m * pivot[c];
                    }
                }
                if (factors != nullptr)
                {
                    factors->exchanged[static_cast<std::size_t>(H * r + k)] = exchange ? 1 : 0;
                    factors->multiplier[static_cast<std::size_t>(H * r + k)] = m;
                }
            }
            if (row[H] == zero)
            {
                row[H] = pivmin;
            }
            bool newSigns = false;
            for (int k = 0; k < H; ++k)
            {
                newSigns = newSigns != (pivots[k][0] < zero);
            }
            negativeRatio = (negativeRatio != newSigns) != (row[H] < zero);
            below += negativeRatio ? 1 : 0;

            if (factors != nullptr && r >= H)  // pivotal row r-H is final now
            {
                const Real *done = pivots[0];
                for (int c = 0; c < kWidth; ++c)
                {
                    factors->upper[static_cast<std::size_t>(kWidth * (r - H) + c)] = done[c];
                }
            }
            Real *current = pivotal[rowSlot];
            for (int c = 0; c < kWidth; ++c)
            {
                current[c] = row[H + c];
            }
        }
        if (factors != nullptr)  // the last H pivotal rows
        {
            for (Index r = n >= H ? n - H : 0; r < n; ++r)
            {
                for (int c = 0; c < kWidth; ++c)
                {
                    factors->upper[static_cast<std::size_t>(kWidth * r + c)] = pivotal[r % kSlots][c];
                }
            }
        }
        return below;
    }

    /// The number of eigenvalues of T below @p x (eliminate without factors).
    template <class Real>
    static Index count(const SymmetricBand<H> &band, const Real &x, const Real &pivmin)
    {
        return eliminate<Real>(band, x, pivmin, nullptr);
    }

    /**
     * @brief The counts at W shifts at once (L4, step S12b):
     *        below[s] = count(band, x[s], pivmin) for s = 0 .. W-1, the same
     *        operations on the same numbers for every shift, so the same
     *        counts.
     *
     * With kBatchPays, the shifts are interleaved: the rows are brought in
     * one by one as in eliminate(), and each step of a row (setting it up,
     * the H eliminations, the sign of the ratio) is a loop over the W
     * shifts. The W eliminations are independent chains of divisions and
     * products, which the processor overlaps (and a compiler may vectorise
     * the loops over the shifts). The branches of eliminate() that depend on
     * the numbers are selects here, so every shift takes the same path:
     *  - the exchange with the pivotal row takes the larger entry either
     *    way;
     *  - where the pivot is zero, eliminate() skips the elimination; here
     *    the multiplier is not divided and the eliminated entries are not
     *    taken (the row keeps its entries, as there);
     *  - a pivot that is exactly zero is replaced by pivmin.
     * Every entry is formed by the same expression as in eliminate(), so a
     * contraction to FMA (D18) is the same in both. Without kBatchPays,
     * count() for one shift after the other.
     */
    template <class Real, int W>
    static void countBatch(const SymmetricBand<H> &band, const Real *x, const Real &pivmin, Index *below)
    {
        if constexpr (!kBatchPays)
        {
            for (int s = 0; s < W; ++s)
            {
                below[s] = count<Real>(band, x[s], pivmin);
            }
        }
        else
        {
            const Index n = band.n;
            const Real zero(0.0);
            // The pivotal rows r-H .. r, at index (row mod (H + 1)); entry c for shift s at [c][s]; zero before
            // row 0.
            Real pivotal[kSlots][kWidth][W];
            for (auto &pivotalRow : pivotal)
            {
                for (auto &value : pivotalRow)
                {
                    for (Real &shift : value)
                    {
                        shift = zero;
                    }
                }
            }
            Index counts[W] = {};
            for (Index r = 0; r < n; ++r)
            {
                // The pivotal rows r-H .. r-1, at index (row mod (H + 1)).
                Real (*pivots[H])[W];
                for (int k = 0; k < H; ++k)
                {
                    pivots[k] = pivotal[(r + 1 + k) % kSlots];
                }
                // Row r of T - x_s I, columns r-H .. r+2H (the last H are fill-in), and whether
                // det_r / det_{r-1} < 0, first the old pivots' signs. As an int, 1 or 0, changed by
                // ^= static_cast<int>(...): GCC 13 does not vectorise the loops with a bool, nor with
                // ^= (exchange ? 1 : 0) (benchmark_count shows it).
                Real entries[kWidth];
                for (int c = 0; c < kWidth; ++c)
                {
                    entries[c] = Real(entry(band, r, c));
                }
                Real row[kRow][W];
                int negativeRatio[W];
                for (int s = 0; s < W; ++s)
                {
                    for (int c = 0; c < kRow; ++c)
                    {
                        row[c][s] = c < kWidth ? (c == H ? entries[c] - x[s] : entries[c]) : zero;
                    }
                    int parity = 0;
                    for (int k = 0; k < H; ++k)
                    {
                        parity ^= static_cast<int>(pivots[k][0][s] < zero);
                    }
                    negativeRatio[s] = parity;
                }

                // Eliminate the entry in column r-H+k (row[k]) against pivotal row r-H+k, k = 0 .. H-1.
                for (int k = 0; k < H; ++k)
                {
                    if (r < H - k)
                    {
                        continue;
                    }
                    Real (*pivot)[W] = pivots[k];
                    for (int s = 0; s < W; ++s)
                    {
                        // After the exchange: the pivotal row, and row r (entries from column r-H+k on).
                        const bool exchange = magnitude(row[k][s]) > magnitude(pivot[0][s]);
                        Real larger[kWidth];
                        Real smaller[kWidth];
                        for (int c = 0; c < kWidth; ++c)
                        {
                            const Real rowEntry = row[k + c][s];
                            const Real pivotEntry = pivot[c][s];
                            larger[c] = exchange ? rowEntry : pivotEntry;
                            smaller[c] = exchange ? pivotEntry : rowEntry;
                        }
                        negativeRatio[s] ^= static_cast<int>(exchange);
                        const bool nonzero = !(larger[0] == zero);
                        const Real m = nonzero ? smaller[0] / larger[0] : zero;
                        row[k][s] = smaller[0];
                        for (int c = 1; c < kWidth; ++c)
                        {
                            const Real eliminated = smaller[c] - m * larger[c];
                            row[k + c][s] = nonzero ? eliminated : smaller[c];
                        }
                        for (int c = 0; c < kWidth; ++c)
                        {
                            pivot[c][s] = larger[c];
                        }
                    }
                }

                Real (*current)[W] = pivotal[r % kSlots];
                for (int s = 0; s < W; ++s)
                {
                    row[H][s] = row[H][s] == zero ? pivmin : row[H][s];
                    int oldSigns = 0;
                    for (int k = 0; k < H; ++k)
                    {
                        oldSigns ^= static_cast<int>(pivots[k][0][s] < zero);
                    }
                    const int newSign = row[H][s] < zero;
                    counts[s] += (negativeRatio[s] ^ oldSigns) ^ newSign;
                    for (int c = 0; c < kWidth; ++c)
                    {
                        current[c][s] = row[H + c][s];
                    }
                }
            }
            for (int s = 0; s < W; ++s)
            {
                below[s] = counts[s];
            }
        }
    }

    /// The factors of T - x I into @p factors; returns the count as eliminate().
    template <class Real>
    static Index factorise(const SymmetricBand<H> &band, const Real &x, const Real &pivmin,
                           BandFactors<Real> &factors)
    {
        return eliminate<Real>(band, x, pivmin, &factors);
    }

    /**
     * @brief Solves (T - x I) y = b in place in @p b (n elements) with the
     *        factors of factorise(): the elimination's row operations on b,
     *        then back substitution with the pivotal rows. The factors must
     *        be of BandKernels<H> (factors.h == H; BandDispatch::solve
     *        chooses by it).
     */
    template <class Real>
    static void solve(const BandFactors<Real> &factors, Real *b)
    {
        const Index n = factors.n;
        for (Index r = 0; r < n; ++r)
        {
            for (int k = 0; k < H; ++k)
            {
                const Index j = r - H + k;
                if (j < 0)
                {
                    continue;
                }
                if (factors.exchanged[static_cast<std::size_t>(H * r + k)] != 0)
                {
                    const Real held = b[r];
                    b[r] = b[j];
                    b[j] = held;
                }
                b[r] = b[r] - factors.multiplier[static_cast<std::size_t>(H * r + k)] * b[j];
            }
        }
        for (Index r = n - 1; r >= 0; --r)
        {
            const Real *upper = &factors.upper[static_cast<std::size_t>(kWidth * r)];
            Real value = b[r];
            for (Index c = 1; c < kWidth && r + c < n; ++c)
            {
                value = value - upper[c] * b[r + c];
            }
            b[r] = value / upper[0];
        }
    }

    /// y := T z (n elements each; y and z must not overlap).
    template <class Real>
    static void apply(const SymmetricBand<H> &band, const Real *z, Real *y)
    {
        const Index n = band.n;
        for (Index r = 0; r < n; ++r)
        {
            y[r] = rowTimes(band, z, r);
        }
    }

    /**
     * @brief The two sums of the Rayleigh quotient of @p z: zTz = z^T T z and
     *        zz = z^T z, in one pass, without storing T z (the quotient is
     *        zTz / zz).
     */
    template <class Real>
    static void rayleigh(const SymmetricBand<H> &band, const Real *z, Real &zTz, Real &zz)
    {
        const Index n = band.n;
        zTz = Real(0.0);
        zz = Real(0.0);
        for (Index r = 0; r < n; ++r)
        {
            const Real value = rowTimes(band, z, r);
            zTz = zTz + z[r] * value;
            zz = zz + z[r] * z[r];
        }
    }
};

/**
 * The half-bandwidths that Band and BandDispatch support (N6b2; Kon: 2 to 32
 * for now, those that N6c finds not to pay will be removed). The one list:
 * the dispatch, kMaxHalfBandwidth and the tests follow from it. Ascending.
 */
using SupportedHalfBandwidths = std::integer_sequence<int, 2, 3, 4, 6, 8, 12, 16, 24, 32>;

/// The largest supported half-bandwidth: the size of Band::o.
inline constexpr int kMaxHalfBandwidth = []<int... Hs>(std::integer_sequence<int, Hs...>) {
    return std::max({Hs...});
}(SupportedHalfBandwidths{});

/**
 * @brief The symmetric band T of half-bandwidth h, h at run time (a view;
 *        the arrays are not owned): d[i] = T(i, i), o[k-1][i] = T(i, i+k) for
 *        k = 1 .. h, n elements each, zero-padded as SymmetricBand's; o[k-1]
 *        for k > h is unused.
 */
struct Band
{
    Index n = 0;
    int h = 0;
    const double *d = nullptr;
    std::array<const double *, kMaxHalfBandwidth> o{};

    /// The view for BandKernels<H> (H = h).
    template <int H>
    SymmetricBand<H> fixed() const
    {
        SymmetricBand<H> band;
        band.n = n;
        band.d = d;
        for (int k = 0; k < H; ++k)
        {
            band.o[static_cast<std::size_t>(k)] = o[static_cast<std::size_t>(k)];
        }
        return band;
    }
};

/**
 * BandKernels<H> for H = h of a Band (or of the factors) at run time
 * (stateless: static members only). The members are BandKernels'; h must be
 * supported (isSupported(); BI2 checks it before), else the process aborts.
 */
class BandDispatch
{
private:
    /// An unsupported h: a programming error (the callers check isSupported() first).
    [[noreturn]] static void unsupported(int h)
    {
        std::fprintf(stderr, "BandDispatch: half-bandwidth %d is not supported\n", h);
        std::abort();
    }

    /// f(std::integral_constant<int, H>{}) for H = h of SupportedHalfBandwidths; its result.
    template <class Result, class Function, int... Hs>
    static Result visit(int h, Function &&f, std::integer_sequence<int, Hs...>)
    {
        if constexpr (std::is_void_v<Result>)
        {
            const bool found = ((h == Hs ? (f(std::integral_constant<int, Hs>{}), true) : false) || ...);
            if (!found)
            {
                unsupported(h);
            }
        }
        else
        {
            Result result{};
            const bool found =
                ((h == Hs ? (result = f(std::integral_constant<int, Hs>{}), true) : false) || ...);
            if (!found)
            {
                unsupported(h);
            }
            return result;
        }
    }

    template <class Result, class Function>
    static Result visit(int h, Function &&f)
    {
        return visit<Result>(h, std::forward<Function>(f), SupportedHalfBandwidths{});
    }

public:
    BandDispatch() = delete;

    /// Whether @p h is one of SupportedHalfBandwidths.
    static constexpr bool isSupported(int h)
    {
        return []<int... Hs>(int value, std::integer_sequence<int, Hs...>) {
            return ((value == Hs) || ...);
        }(h, SupportedHalfBandwidths{});
    }

    /// BandKernels<h>::count.
    template <class Real>
    static Index count(const Band &band, const Real &x, const Real &pivmin)
    {
        return visit<Index>(band.h, [&]<int H>(std::integral_constant<int, H>) {
            return BandKernels<H>::template count<Real>(band.fixed<H>(), x, pivmin);
        });
    }

    /// BandKernels<h>::countBatch.
    template <class Real, int W>
    static void countBatch(const Band &band, const Real *x, const Real &pivmin, Index *below)
    {
        visit<void>(band.h, [&]<int H>(std::integral_constant<int, H>) {
            BandKernels<H>::template countBatch<Real, W>(band.fixed<H>(), x, pivmin, below);
        });
    }

    /// BandKernels<h>::factorise.
    template <class Real>
    static Index factorise(const Band &band, const Real &x, const Real &pivmin, BandFactors<Real> &factors)
    {
        return visit<Index>(band.h, [&]<int H>(std::integral_constant<int, H>) {
            return BandKernels<H>::template factorise<Real>(band.fixed<H>(), x, pivmin, factors);
        });
    }

    /// BandKernels<factors.h>::solve.
    template <class Real>
    static void solve(const BandFactors<Real> &factors, Real *b)
    {
        visit<void>(factors.h, [&]<int H>(std::integral_constant<int, H>) {
            BandKernels<H>::template solve<Real>(factors, b);
        });
    }

    /// BandKernels<h>::apply.
    template <class Real>
    static void apply(const Band &band, const Real *z, Real *y)
    {
        visit<void>(band.h, [&]<int H>(std::integral_constant<int, H>) {
            BandKernels<H>::template apply<Real>(band.fixed<H>(), z, y);
        });
    }

    /// BandKernels<h>::rayleigh.
    template <class Real>
    static void rayleigh(const Band &band, const Real *z, Real &zTz, Real &zz)
    {
        visit<void>(band.h, [&]<int H>(std::integral_constant<int, H>) {
            BandKernels<H>::template rayleigh<Real>(band.fixed<H>(), z, zTz, zz);
        });
    }
};

}  // namespace EigenExa
