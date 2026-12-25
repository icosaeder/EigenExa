/**
 * @file BandKernels.hpp
 * @brief BI2's kernels on a symmetric band T of half-bandwidth H: the
 *        eigenvalue count (Kaufman's retraction algorithm), Gaussian
 *        elimination of T - x I (the factors), solves with the factors, and
 *        T z (library-internal; optimisation.md, N6, steps N6b1, N6b2c R3).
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
 * The count (N6b2c, R1 to R3): the number of eigenvalues of T below x is
 * the number of negative eigenvalues of T - x I, which a congruence
 * preserves (Sylvester's law of inertia). L. Kaufman's retraction algorithm
 * ("The retraction algorithm for factoring banded symmetric matrices",
 * Numer. Linear Algebra Appl. 14 (2007) 237-254) reduces T - x I by
 * congruences to a block diagonal of 1x1 and 2x2 pivots, keeping the band:
 *  - at row p, lambda = max |S(i, p)| (i > p; r its first row); a 1x1 pivot
 *    if |S(p, p)| >= alpha lambda or alpha lambda^2 <= |S(p, p)| sigma
 *    (sigma = max |S(i, r)|, the diagonal included), else a 2x2 pivot on p
 *    and r after the interchange of p+1 and r (Bunch and Kaufman's
 *    algorithm D, alpha = (1 + sqrt 17) / 8; the tests as ratios, and
 *    S(p, p) = 0 with lambda != 0 always a 2x2 pivot: alpha lambda^2
 *    underflows for a tiny lambda);
 *  - a 2x2 pivot has a negative determinant (|S(p, p) S(r, r)| <= |S(p, p)|
 *    sigma < alpha lambda^2), so one negative eigenvalue: the count is the
 *    negative 1x1 pivots plus the 2x2 pivots; a zero 1x1 pivot (lambda = 0)
 *    is an exact zero eigenvalue, not below x (no pivmin);
 *  - after a 2x2 pivot with rho = r - p >= 3 the Schur complement would
 *    leave a fill of rank 1 outside the band (columns 0 .. rho-3, rows
 *    H+1 .. rho+H-2 of the reduced matrix, counted from p + 2); the
 *    retraction removes it by congruences in the planes (j, rho-2),
 *    j = 0 .. rho-3 (stabilized elementary transformations from the second
 *    column of L = Y E^-1, E the pivot and Y its coupling). In the paper's
 *    reverse formulation they are applied to the trailing matrix B and to
 *    the rows of Y and L first, B staying in the band, and the rank-2
 *    correction Y E^-1 Y^T is then subtracted on the band only: the fill is
 *    never formed.
 * Every rounding error is a symmetric perturbation (one entry stands for
 * S(i, j) and S(j, i); the correction's part outside the band, zero in exact
 * arithmetic, is not formed), so the count is exactly the inertia of T - x I
 * + E for a symmetric E: by Weyl's theorem it can be wrong only by
 * eigenvalues within ||E|| of x. Not so the signs of the leading principal
 * minors from the elimination below (Martin and Wilkinson, the count up to
 * N6b2c): each sign belongs to its own nearby matrix, and the count can be
 * wrong far beyond rounding where several leading minors are singular
 * together (N6b2c; Druinsky, Carlebach, Toledo, NLA&A 2018). ||E|| is of
 * the order of u || |W| |D| |W^T| || (W the inverse of the congruences),
 * which grows with H: measured (R1) at most 19 u ||T - x I|| up to H = 8,
 * up to 1000 u at H = 32 on bands with a dominant outer diagonal.
 *
 * The elimination (Martin and Wilkinson's arrangement, as in their band
 * routines; for the factors). The rows of T - x I are brought in one by one. Row r is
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
 * det_r / det_{r-1} < 0 (only signs are needed); eliminate() returns that
 * number, but BI2 counts with count() (above).
 * Exchanges widen the upper band: a pivotal row holds the columns r .. r+2H.
 * A pivot that is exactly zero (x an eigenvalue of a leading principal
 * submatrix) is replaced by pivmin > 0, the convention of LAPACK's
 * bisection; then the factors are never singular, and inverse iteration
 * with x at an exact eigenvalue still works (as LAPACK's dstein).
 *
 * Accuracy: Gaussian elimination with partial pivoting of a band matrix is
 * backward stable, with a growth of the entries bounded by a constant that
 * depends on the bandwidth only, so a solve has a small backward error. It
 * grows with H: measured (N6a1, N6a5) at most about 1, 5, 100, 55 eps at
 * H = 2, 8, 12, 16 and the growth at most 2.7, 5.2, 6.1, 7.8 on random
 * bands; the tests measure both (tests/test_band_kernels.cpp).
 *
 * Cost per row: count between 1/2 H^2 (1x1 pivots only) and about 3 H^2
 * flops (2x2 pivots with retraction; measured R2: 0.3 to 0.7 of the former
 * count's time on random bands from H = 3 on, 1.2 to 1.4 at H = 2 in
 * double), a window of (2H + 2 rounded up to a power of 2) (H + 1) Real on
 * the stack (135 KiB in quad-double at H = 32); factorise about
 * 3 (H + 1) H flops and H divisions (storing 3H + 1 numbers), solve about
 * 6H flops and 1 division, apply 4H + 1. Workspace of a factorisation:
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

    // ---- The retraction count (see the file comment).

    /// Bunch and Kaufman's alpha, (1 + sqrt 17) / 8 (Kon, after R1: less growth than Kaufman's 1/3).
    static constexpr double kAlpha = 0.64038820320220756;
    /// Smallest power of 2 not below @p value.
    static constexpr int powerOfTwoAtLeast(int value)
    {
        int power = 1;
        while (power < value)
        {
            power *= 2;
        }
        return power;
    }
    static constexpr int kWindowSlots = powerOfTwoAtLeast(2 * H + 2);  ///< Columns held: p .. p + 2H.
    static constexpr int kWindowColumn = H + 1;                        ///< Column j: S(j + k, j), k = 0 .. H.
    static constexpr int kCoupling = 2 * H;  ///< Rows of Y: the reduced rows 0 .. rho + H - 2.

    /// The reduced matrix S of the count: its lower band, column by column, columns loaded from T as they enter.
    template <class Real>
    struct Window
    {
        Real column[kWindowSlots][kWindowColumn];
        Index loaded = 0;  ///< Columns 0 .. loaded-1 have been loaded.

        Real *at(Index j) { return column[j & (kWindowSlots - 1)]; }
        /// S(i, j) = S(j, i) for |i - j| <= H.
        Real &entry(Index i, Index j) { return i >= j ? at(j)[i - j] : at(i)[j - i]; }

        /// Loads the columns up to @p upTo - 1 of T - x I.
        void load(const SymmetricBand<H> &band, const Real &x, Index upTo)
        {
            for (const Index end = std::min(band.n, upTo); loaded < end; ++loaded)
            {
                Real *c = at(loaded);
                c[0] = Real(band.d[loaded]) - x;
                for (int k = 1; k <= H; ++k)
                {
                    c[k] = Real(band.o[static_cast<std::size_t>(k - 1)][loaded]);
                }
            }
        }
    };

    /// The 1x1 pivot S(p, p) on the rows p+1 .. p+length: S(i, j) -= l_i S(j, p), l_i = S(i, p) / S(p, p).
    template <class Real>
    static void pivot1(Window<Real> &w, Index p, int length)
    {
        const Real *columnP = w.at(p);
        const Real a11 = columnP[0];
        Real l[H];
        for (int k = 0; k < length; ++k)
        {
            l[k] = columnP[k + 1] / a11;
        }
        for (int j = 0; j < length; ++j)  // column p+1+j, rows p+1+j .. p+length
        {
            Real *column = w.at(p + 1 + j);
            const Real aj = columnP[j + 1];
            for (int t = 0; j + t < length; ++t)
            {
                column[t] = column[t] - l[j + t] * aj;
            }
        }
    }

    /// S := P S P for the interchange P of rows and columns g < b (both from base on, b - g <= H): the retraction
    /// keeps the entries of both within the band of both (columns base .. g + H; R2).
    template <class Real>
    static void interchange(Window<Real> &w, Index n, Index base, Index g, Index b)
    {
        const Index last = std::min(n - 1, g + H);
        for (Index k = base; k <= last; ++k)
        {
            if (k != g && k != b)
            {
                std::swap(w.entry(g, k), w.entry(b, k));
            }
        }
        std::swap(w.entry(g, g), w.entry(b, b));
    }

    /// S := T S T^T with T = I - c e_g e_b^T: row and column g minus c times row and column b.
    template <class Real>
    static void congruence(Window<Real> &w, Index n, Index base, Index g, Index b, const Real &c)
    {
        const Real gb = w.entry(g, b);
        w.entry(g, g) = w.entry(g, g) - c * gb - c * (gb - c * w.entry(b, b));
        const Index last = std::min(n - 1, g + H);
        for (Index k = base; k <= last; ++k)
        {
            if (k != g)
            {
                w.entry(g, k) = w.entry(g, k) - c * w.entry(b, k);
            }
        }
    }

    /**
     * The 2x2 pivot on p and r (after the interchange of p+1 and r), in the
     * reverse formulation: B (the reduced matrix from p + 2, its row r now
     * the old row p+1), Y (y1: the coupling of p, y2: of the old row r) and
     * L = Y E^-1 (l0, l1); the retraction's congruences on B and on the rows
     * of Y and L; then S(i, j) -= y1[i] l0[j] + y2[i] l1[j] for i >= j on the
     * band (y1[i] = 0 from i = H-1 on). Indices of Y and L from base = p + 2.
     */
    template <class Real>
    static void pivot2(Window<Real> &w, Index n, Index p, Index r)
    {
        const Real zero(0.0);
        const int rho = static_cast<int>(r - p);
        const Index base = p + 2;
        const Index reduced = n - base;  // order of B
        const int ny1 = static_cast<int>(std::min<Index>(H - 1, reduced));
        const int ny2 = static_cast<int>(std::min<Index>(rho + H - 1, reduced));
        const int nw = static_cast<int>(std::min<Index>(H, reduced));
        const Real a = w.entry(p, p);
        const Real b = w.entry(r, p);
        const Real c = w.entry(r, r);
        Real y1[kCoupling];
        Real y2[kCoupling];
        Real old[kCoupling];  // the couplings of the old row p+1, which become row r of B
        for (int t = 0; t < ny2; ++t)
        {
            const Index i = base + t;
            if (i == r)
            {
                y1[t] = w.entry(p + 1, p);
                y2[t] = w.entry(p + 1, r);
                old[t] = w.entry(p + 1, p + 1);
            }
            else
            {
                y1[t] = t < ny1 ? w.entry(i, p) : zero;
                y2[t] = w.entry(i, r);
                old[t] = t < nw ? w.entry(i, p + 1) : zero;
            }
        }
        if (rho > 1)
        {
            for (int t = 0; t < ny2; ++t)
            {
                w.entry(base + t, r) = old[t];
            }
        }
        // L = Y E^-1, E = [a b; b c] (as LAPACK's dsytf2).
        const Real d11 = c / b;
        const Real d22 = a / b;
        const Real f = (Real(1.0) / (d11 * d22 - Real(1.0))) / b;
        Real l0[kCoupling];
        Real l1[kCoupling];
        for (int t = 0; t < ny2; ++t)
        {
            l0[t] = f * (d11 * y1[t] - y2[t]);
            l1[t] = f * (d22 * y2[t] - y1[t]);
        }
        // The retraction: congruences in the planes (j, rho-2), while column j would have fill.
        if (rho >= 3)
        {
            const int pivotRow = rho - 2;
            const Index lastFill = std::min<Index>(rho + H - 2, reduced - 1);
            for (int j = 0; j < rho - 2; ++j)
            {
                if (j + H + 1 > lastFill)
                {
                    break;
                }
                if (magnitude(l1[j]) > magnitude(l1[pivotRow]))
                {
                    interchange(w, n, base, base + j, base + pivotRow);
                    std::swap(y1[j], y1[pivotRow]);
                    std::swap(y2[j], y2[pivotRow]);
                    std::swap(l0[j], l0[pivotRow]);
                    std::swap(l1[j], l1[pivotRow]);
                }
                if (l1[pivotRow] == zero)
                {
                    continue;  // both zero: no fill in column j
                }
                const Real q = l1[j] / l1[pivotRow];
                congruence(w, n, base, base + j, base + pivotRow, q);
                y1[j] = y1[j] - q * y1[pivotRow];
                y2[j] = y2[j] - q * y2[pivotRow];
                l0[j] = l0[j] - q * l0[pivotRow];
                l1[j] = zero;
            }
        }
        // The correction on the band.
        for (int j = 0; j < ny2; ++j)
        {
            Real *column = w.at(base + j);
            const int end = std::min(ny2, j + H + 1);
            const int split = std::max(j, std::min(end, ny1));
            for (int i = j; i < split; ++i)
            {
                column[i - j] = column[i - j] - (y1[i] * l0[j] + y2[i] * l1[j]);
            }
            for (int i = split; i < end; ++i)
            {
                column[i - j] = column[i - j] - y2[i] * l1[j];
            }
        }
    }

public:
    BandKernels() = delete;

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
     * @return The number of r with det_r / det_{r-1} < 0 (Wilkinson's
     *         count, see the file comment; not used for bisection).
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

    /**
     * @brief The number of eigenvalues of T below @p x, by the retraction
     *        algorithm (see the file comment).
     * @param pivmin Not used (the count needs no replacement of zero pivots);
     *               kept in the signature until step R3b.
     */
    template <class Real>
    static Index count(const SymmetricBand<H> &band, const Real &x, const Real & /*pivmin*/)
    {
        const Index n = band.n;
        const Real zero(0.0);
        const Real alpha(kAlpha);
        Window<Real> w;
        Index below = 0;
        Index p = 0;
        while (p < n)
        {
            w.load(band, x, p + 2 * H + 1);
            const Index top = std::min(n, p + H + 1);  // rows p+1 .. top-1 of column p
            const Real *columnP = w.at(p);
            const Real a11 = columnP[0];
            Real lambda = zero;
            Index r = p;
            for (Index i = p + 1; i < top; ++i)
            {
                const Real v = magnitude(columnP[i - p]);
                if (v > lambda)
                {
                    lambda = v;
                    r = i;
                }
            }
            bool two = false;
            if (!(lambda == zero))
            {
                if (a11 == zero)
                {
                    two = true;
                }
                else if (magnitude(a11) < alpha * lambda)
                {
                    Real sigma = zero;  // column r, its diagonal included (sigma >= lambda)
                    for (Index i = std::max(p, r - H), last = std::min(n - 1, r + H); i <= last; ++i)
                    {
                        const Real v = magnitude(w.entry(i, r));
                        sigma = v > sigma ? v : sigma;
                    }
                    two = magnitude(a11) / lambda < alpha * (lambda / sigma);
                }
            }
            if (!two)
            {
                below += a11 < zero ? 1 : 0;
                if (!(lambda == zero))
                {
                    pivot1(w, p, static_cast<int>(top - p - 1));
                }
                p += 1;
            }
            else
            {
                below += 1;
                pivot2(w, n, p, r);
                p += 2;
            }
        }
        return below;
    }

    /**
     * @brief The counts at W shifts: below[s] = count(band, x[s], pivmin),
     *        one shift after the other.
     *
     * The retraction count's pivots (1x1 or 2x2, r, the interchanges)
     * depend on the shift, so shifts cannot share its operations as the
     * former count's batch did (S12b, interleaved up to H = 4). Kept for BI2's
     * bisection until step R3b.
     */
    template <class Real, int W>
    static void countBatch(const SymmetricBand<H> &band, const Real *x, const Real &pivmin, Index *below)
    {
        for (int s = 0; s < W; ++s)
        {
            below[s] = count<Real>(band, x[s], pivmin);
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
