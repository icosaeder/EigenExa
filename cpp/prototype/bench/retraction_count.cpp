// Step R2 (optimisation.md, N6b2c): the count of eigenvalues below a shift
// by Kaufman's retraction algorithm on the band, as a probe: its correctness
// in double, double-double and quad-double, and its cost against the
// library's count before R3 (FormerCount<H>, below: BandKernels<H>::count
// and countBatch up to R2). Since R3 the library's count is this one
// (check 3). Not part of the library.
//
// L. Kaufman, "The retraction algorithm for factoring banded symmetric
// matrices", Numer. Linear Algebra Appl. 14 (2007) 237-254. The prototype,
// with the derivation of the fill: prototype/retraction.py (R1).
//
// The count reduces T - x I by congruences to 1x1 and 2x2 blocks
// (Bunch-Kaufman's algorithm D, alpha = (1 + sqrt 17) / 8, Kon's choice
// after R1); the count is the negative 1x1 pivots plus the 2x2 pivots (each
// has det < 0). The reduced matrix is kept as its lower band, column by
// column: window[j mod kSlots][k] = S(j + k, j), k = 0 .. H, the columns p
// .. p + 2H live, loaded from T as they enter. A 2x2 pivot on p and p+1
// after the interchange of p+1 and r (rho = r - p) uses the paper's reverse
// formulation (section 2, (8)): with B the trailing matrix after the
// interchange, Y its coupling to the pivot, E the pivot, the congruences Q
// in the planes (j, rho-2) (from the second column of L = Y E^-1, as the
// prototype's z2) are applied to B and to the rows of Y and L first; B stays
// in the band throughout, and then the rank-2 correction Y E^-1 Y^T, in
// its transformed form, is subtracted on the band only (its part outside
// the band is zero in exact arithmetic). So the fill is never formed. The
// correction is y1[i] l0[j] + y2[i] l1[j] for i >= j (only y2[i] l1[j] in
// the rows i >= H-1, where y1 is zero). Not yet: the paper's split of the
// correction into regions, which saves a further part of its cost.
//
// Checks (any failure: exit code 1):
//   1. The probes' search of N6b2c: integer bands with entries in {-1, 0, 1}
//      (every tenth the band of ones with zero diagonal), n = 3 .. 40, at the
//      integer shifts -4 .. 4: the count within the eigenvalues of dsyev
//      within 1e-9 ||T|| of the shift, in double, double-double and
//      quad-double. The former count is checked the same way and its wrong
//      counts reported (not a failure).
//   2. Generated bands (normal, outer, graded, ones, zero diagonal), n = 300:
//      at the midpoints of the gaps between dsyev's eigenvalues wider than
//      1e-9 ||T||, the count exact, in the three types; at the eigenvalues and
//      at eigenvalues of leading submatrices, within 1e-9 ||T||; reported:
//      the radius of the double counts (the smallest r such that the count
//      lies between the eigenvalues below x - r and below x + r) in u ||T||.
//   3. The library's count (BandKernels<H>::count, since R3) equals this
//      probe's bit for bit at the shifts on eigenvalues of check 2, in the
//      three types.
// Timing: ns per row of the count, retraction against the former count, in
// double, double-double and quad-double, at 8 shifts across the spectrum of
// a normal and of an outer band (n = 2000; --large N adds the double counts
// at n = N); with the 2x2 pivots and retractions per row. Where the former
// count batched its double counts (kBatchPays, H <= 4, as BI2's bisection
// did), also its countBatch of the 8 shifts, per shift.
//
// Build (from this directory; IEEE semantics for double-double and
// quad-double, as band_kernels.cpp):
//   g++ -std=c++20 -O3 -march=native -ffp-contract=off -I../../src -I../../include
//       -o retraction_count retraction_count.cpp -llapack
//   icpx -std=c++20 -O3 -xHost -fp-model=precise -ffp-contract=off -I../../src -I../../include
//       -o retraction_count retraction_count.cpp -qmkl=sequential
// (one command line each; -DRETRACTION_CHECKS adds the check that every
// interchange of the retraction leaves nothing outside the band)
// Run: ./retraction_count [--quick] [--large N] [--seconds S] [--heights 2,4,8]
//      ./retraction_count --band PATH [--seconds S] [--bisect | --bisect-sample K]
// --band (N6d1): instead of the checks and timings above, the double count's
// time (ns per row and shift) and its 2x2 pivots and retractions per row on
// the band in PATH (benchmark_band_reduction --dump-band: "EXABAND1", n and h
// as int64, the diagonal, the h superdiagonals), at 8 shifts at (j + 1/2) / 8
// of its spectrum (the ends by bisection with the count from Gershgorin's
// interval). --bisect adds BI2's bisection of all its eigenvalues as
// BisectAndInvIter::bisectRange does it (one block, the same starting
// interval, midpoints, final width 2 eps ||B|| and splits; one thread),
// range by range of 4 contiguous ranges of positions (as BI2 on 4
// processes): the counts per eigenvalue, their time per row, that time at
// the deepest levels (the last 8, the shifts within a few hundred eps ||B||
// of an eigenvalue) and at the others, and each range's time per count.
// --bisect-sample K: K positions spread over each range, each bisected on its
// own (53 counts each, the top levels not shared), for large n.

#include "BandKernels.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

using EigenExa::BandKernels;
using EigenExa::DoubleDouble;
using EigenExa::Index;
using EigenExa::QuadDouble;
using EigenExa::SymmetricBand;

extern "C" void dsyev_(const char *jobz, const char *uplo, const int *n, double *a, const int *lda, double *w,
                       double *work, const int *lwork, int *info, std::size_t, std::size_t);

// --------------------------------------------------------------------------
// The retraction count
// --------------------------------------------------------------------------

/// What a count did: 2x2 pivots, congruences of the retraction, and their interchanges.
struct Statistics
{
    Index twos = 0;
    Index retractions = 0;
    Index interchanges = 0;
};

static constexpr double kAlpha = 0.64038820320220756;  // (1 + sqrt 17) / 8, Bunch and Kaufman's alpha

static constexpr int powerOfTwoAtLeast(int value)
{
    int p = 1;
    while (p < value)
    {
        p *= 2;
    }
    return p;
}

template <int H>
class RetractionCount
{
private:
    static constexpr int kSlots = powerOfTwoAtLeast(2 * H + 2);  ///< Columns held: p .. p + 2H.
    static constexpr int kColumn = H + 1;                       ///< S(j + k, j), k = 0 .. H.
    static constexpr int kFill = 2 * H;                         ///< Rows of Y: reduced rows 0 .. rho + H - 2.

    template <class Real>
    static Real magnitude(const Real &x)
    {
        return BandKernels<H>::magnitude(x);
    }

    /// The reduced matrix's lower band.
    template <class Real>
    struct Window
    {
        Real column[kSlots][kColumn];
        Index loaded = 0;  ///< Columns 0 .. loaded-1 have been loaded from T.

        Real *at(Index j) { return column[j & (kSlots - 1)]; }
        /// S(i, j) = S(j, i), |i - j| <= H.
        Real &entry(Index i, Index j) { return i >= j ? at(j)[i - j] : at(i)[j - i]; }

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

    /// S := P S P for the interchange P of g < b (both >= base, b - g <= H): the entries are within the band of both.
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
#ifdef RETRACTION_CHECKS
        for (Index k = last + 1, end = std::min(n - 1, b + H); k <= end; ++k)
        {
            if (!(w.entry(b, k) == Real(0.0)))
            {
                std::fprintf(stderr, "interchange: S(%ld, %ld) != 0 outside the band of %ld\n", static_cast<long>(b),
                             static_cast<long>(k), static_cast<long>(g));
                std::abort();
            }
        }
#endif
        std::swap(w.entry(g, g), w.entry(b, b));
    }

    /// S := T S T^T, T = I - c e_g e_b^T (row and column g minus c times row and column b).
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

public:
    RetractionCount() = delete;

    /// The number of eigenvalues of T below @p x.
    template <class Real>
    static Index count(const SymmetricBand<H> &band, const Real &x, Statistics *statistics = nullptr)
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
            Real *cp = w.at(p);
            const Real a11 = cp[0];
            Real lambda = zero;
            Index r = p;
            for (Index i = p + 1; i < top; ++i)
            {
                const Real v = magnitude(cp[i - p]);
                if (v > lambda)
                {
                    lambda = v;
                    r = i;
                }
            }
            // The tests as ratios: alpha lambda^2 > |a11| sigma underflows for tiny lambda (in the search, a
            // rounding residue of 1.5e-263 in quad-double over a11 = 0), and a 1x1 pivot on a11 = 0 follows.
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
                pivot2(w, n, p, r, statistics);
                p += 2;
            }
        }
        return below;
    }

private:
    /// The 1x1 pivot S(p, p) on the rows p+1 .. p+length.
    template <class Real>
    static void pivot1(Window<Real> &w, Index p, int length)
    {
        Real *cp = w.at(p);
        const Real a11 = cp[0];
        Real l[H];
        for (int k = 0; k < length; ++k)
        {
            l[k] = cp[k + 1] / a11;
        }
        for (int j = 0; j < length; ++j)  // column p+1+j, rows p+1+j .. p+length: S(i, j) -= l_i a_j
        {
            Real *c = w.at(p + 1 + j);
            const Real aj = cp[j + 1];
            for (int t = 0; j + t < length; ++t)
            {
                c[t] = c[t] - l[j + t] * aj;
            }
        }
    }

    /// The 2x2 pivot on p and r (interchanged with p+1), the retraction, the correction.
    template <class Real>
    static void pivot2(Window<Real> &w, Index n, Index p, Index r, Statistics *statistics)
    {
        const Real zero(0.0);
        const int rho = static_cast<int>(r - p);
        const Index base = p + 2;
        const Index reduced = n - base;  // order of the reduced matrix
        const int ny1 = static_cast<int>(std::min<Index>(H - 1, reduced));
        const int ny2 = static_cast<int>(std::min<Index>(rho + H - 1, reduced));
        const int nw = static_cast<int>(std::min<Index>(H, reduced));
        const Real a = w.entry(p, p);
        const Real b = w.entry(r, p);
        const Real c = w.entry(r, r);
        // Y: the couplings of p (y1) and of the old row r (y2) with the reduced rows, after the interchange (the old
        // row p+1 is at r); v: those of the old row p+1, which become row r of B.
        Real y1[kFill];
        Real y2[kFill];
        Real v[kFill];
        for (int t = 0; t < ny2; ++t)
        {
            const Index i = base + t;
            if (i == r)
            {
                y1[t] = w.entry(p + 1, p);
                y2[t] = w.entry(p + 1, r);
                v[t] = w.entry(p + 1, p + 1);
            }
            else
            {
                y1[t] = t < ny1 ? w.entry(i, p) : zero;
                y2[t] = w.entry(i, r);
                v[t] = t < nw ? w.entry(i, p + 1) : zero;
            }
        }
        if (rho > 1)  // B: row and column r become those of the old row p+1
        {
            for (int t = 0; t < ny2; ++t)
            {
                w.entry(base + t, r) = v[t];
            }
        }
        // L = Y E^-1 (E = [a b; b c], as LAPACK's dsytf2)
        const Real d11 = c / b;
        const Real d22 = a / b;
        const Real f = (Real(1.0) / (d11 * d22 - Real(1.0))) / b;
        Real l0[kFill];
        Real l1[kFill];
        for (int t = 0; t < ny2; ++t)
        {
            l0[t] = f * (d11 * y1[t] - y2[t]);
            l1[t] = f * (d22 * y2[t] - y1[t]);
        }
        if (statistics != nullptr)
        {
            ++statistics->twos;
        }
        // The retraction: congruences in the planes (j, rho-2) of the reduced matrix, on B and on the rows of Y, L.
        if (rho >= 3)
        {
            const int bb = rho - 2;
            const Index last = std::min<Index>(rho + H - 2, reduced - 1);  // the fill's last row
            for (int j = 0; j < rho - 2; ++j)
            {
                if (j + H + 1 > last)
                {
                    break;  // no fill in this column or the later ones
                }
                if (magnitude(l1[j]) > magnitude(l1[bb]))
                {
                    interchange(w, n, base, base + j, base + bb);
                    std::swap(y1[j], y1[bb]);
                    std::swap(y2[j], y2[bb]);
                    std::swap(l0[j], l0[bb]);
                    std::swap(l1[j], l1[bb]);
                    if (statistics != nullptr)
                    {
                        ++statistics->interchanges;
                    }
                }
                if (l1[bb] == zero)
                {
                    continue;  // both zero: no fill here
                }
                const Real q = l1[j] / l1[bb];
                congruence(w, n, base, base + j, base + bb, q);
                y1[j] = y1[j] - q * y1[bb];
                y2[j] = y2[j] - q * y2[bb];
                l0[j] = l0[j] - q * l0[bb];
                l1[j] = zero;
                if (statistics != nullptr)
                {
                    ++statistics->retractions;
                }
            }
        }
        // The correction on the band: S(i, j) -= y1[i] l0[j] + y2[i] l1[j], i >= j (y1[i] = 0 from i = H-1).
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
};

// --------------------------------------------------------------------------
// The library's count before R3 (Martin and Wilkinson's elimination, the
// signs of the leading principal minors; BandKernels<H>::count and
// countBatch up to N6b2c R2), kept here for the comparison
// --------------------------------------------------------------------------

template <int H>
class FormerCount
{
private:
    static constexpr int kWidth = 2 * H + 1;
    static constexpr int kRow = 3 * H + 1;
    static constexpr int kSlots = H + 1;

    template <class Real>
    static Real magnitude(const Real &x)
    {
        return BandKernels<H>::magnitude(x);
    }

    static double entry(const SymmetricBand<H> &band, Index r, int c)
    {
        if (c < H)
        {
            const Index column = r - H + c;
            return column >= 0 ? band.o[static_cast<std::size_t>(H - c - 1)][column] : 0.0;
        }
        return c == H ? band.d[r] : band.o[static_cast<std::size_t>(c - H - 1)][r];
    }

public:
    /// Whether countBatch interleaves its shifts (as BI2's bisection did up to R3).
    static constexpr bool kBatchPays = H <= 4;

    /// The count of BandKernels<H>::eliminate (without factors).
    template <class Real>
    static Index count(const SymmetricBand<H> &band, const Real &x, const Real &pivmin)
    {
        const Index n = band.n;
        const Real zero(0.0);
        Real pivotal[kSlots][kWidth];
        for (auto &pivotalRow : pivotal)
        {
            for (Real &value : pivotalRow)
            {
                value = zero;
            }
        }
        Index below = 0;
        for (Index r = 0; r < n; ++r)
        {
            const Index rowSlot = r % kSlots;
            Real row[kRow];
            for (int c = 0; c < kRow; ++c)
            {
                row[c] = c < kWidth ? Real(entry(band, r, c)) : zero;
            }
            row[H] = Real(band.d[r]) - x;
            Real *pivots[H];
            bool negativeRatio = false;
            for (int k = 0; k < H; ++k)
            {
                pivots[k] = pivotal[(rowSlot + 1 + k) % kSlots];
                negativeRatio = negativeRatio != (pivots[k][0] < zero);
            }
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
                if (!(pivot[0] == zero))
                {
                    const Real m = row[k] / pivot[0];
                    for (int c = 1; c < kWidth; ++c)
                    {
                        row[k + c] = row[k + c] - m * pivot[c];
                    }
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
            Real *current = pivotal[rowSlot];
            for (int c = 0; c < kWidth; ++c)
            {
                current[c] = row[H + c];
            }
        }
        return below;
    }

    /// BandKernels<H>::countBatch before R3: interleaved where kBatchPays, verbatim.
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
};

// --------------------------------------------------------------------------
// Test matrices
// --------------------------------------------------------------------------

/// A band with its arrays (zero-padded as SymmetricBand requires).
struct OwnedBand
{
    Index n = 0;
    int h = 0;
    std::vector<double> d;
    std::vector<std::vector<double>> o;

    OwnedBand(Index size, int halfBandwidth)
        : n(size), h(halfBandwidth), d(static_cast<std::size_t>(size), 0.0),
          o(static_cast<std::size_t>(halfBandwidth), std::vector<double>(static_cast<std::size_t>(size), 0.0))
    {
    }

    template <int H>
    SymmetricBand<H> view() const
    {
        SymmetricBand<H> band;
        band.n = n;
        band.d = d.data();
        for (int k = 0; k < H; ++k)
        {
            band.o[static_cast<std::size_t>(k)] = o[static_cast<std::size_t>(k)].data();
        }
        return band;
    }

    void pad()
    {
        for (int k = 1; k <= h; ++k)
        {
            for (Index i = std::max<Index>(0, n - k); i < n; ++i)
            {
                o[static_cast<std::size_t>(k - 1)][static_cast<std::size_t>(i)] = 0.0;
            }
        }
    }

    /// The leading m x m block, dense, column-major.
    std::vector<double> dense(Index m) const
    {
        std::vector<double> a(static_cast<std::size_t>(m * m), 0.0);
        for (Index i = 0; i < m; ++i)
        {
            a[static_cast<std::size_t>(i + i * m)] = d[static_cast<std::size_t>(i)];
            for (int k = 1; k <= h && i + k < m; ++k)
            {
                const double v = o[static_cast<std::size_t>(k - 1)][static_cast<std::size_t>(i)];
                a[static_cast<std::size_t>(i + (i + k) * m)] = v;
                a[static_cast<std::size_t>(i + k + i * m)] = v;
            }
        }
        return a;
    }
};

static std::vector<double> eigenvalues(std::vector<double> a, Index size)
{
    const int n = static_cast<int>(size);
    std::vector<double> w(static_cast<std::size_t>(n));
    if (n == 0)
    {
        return w;
    }
    int info = 0;
    int lwork = -1;
    double query = 0.0;
    dsyev_("N", "U", &n, a.data(), &n, w.data(), &query, &lwork, &info, 1, 1);
    lwork = static_cast<int>(query);
    std::vector<double> work(static_cast<std::size_t>(lwork));
    dsyev_("N", "U", &n, a.data(), &n, w.data(), work.data(), &lwork, &info, 1, 1);
    if (info != 0)
    {
        std::fprintf(stderr, "dsyev failed: info = %d\n", info);
        std::exit(2);
    }
    return w;
}

static const char *const kKinds[] = {"normal", "outer", "graded", "ones", "zero diagonal"};

static OwnedBand generated(Index n, int h, int kind, unsigned seed)
{
    std::mt19937_64 random(seed);
    std::normal_distribution<double> normal;
    OwnedBand t(n, h);
    for (Index i = 0; i < n; ++i)
    {
        const double g = kind == 2 ? std::pow(10.0, -12.0 * static_cast<double>(i) / static_cast<double>(n)) : 1.0;
        t.d[static_cast<std::size_t>(i)] = kind == 3 ? 1.0 : kind == 4 ? 0.0 : normal(random) * g;
        for (int k = 1; k <= h; ++k)
        {
            double v = kind >= 3 ? 1.0 : normal(random) * g;
            if (kind == 1 && k == h)
            {
                v *= 100.0;
            }
            t.o[static_cast<std::size_t>(k - 1)][static_cast<std::size_t>(i)] = v;
        }
    }
    t.pad();
    return t;
}

// --------------------------------------------------------------------------
// Checks
// --------------------------------------------------------------------------

static int g_failures = 0;

static double normOf(const std::vector<double> &lambda)
{
    return lambda.empty() ? 0.0 : std::max(std::abs(lambda.front()), std::abs(lambda.back()));
}

/// The eigenvalues below x - tolerance and below x + tolerance.
static std::pair<Index, Index> allowed(const std::vector<double> &lambda, double x, double tolerance)
{
    Index low = 0;
    Index high = 0;
    for (const double l : lambda)
    {
        low += l < x - tolerance ? 1 : 0;
        high += l < x + tolerance ? 1 : 0;
    }
    return {low, high};
}

/// The smallest r such that the count c lies between the eigenvalues below x - r and below x + r.
static double radius(const std::vector<double> &lambda, double x, Index c)
{
    const Index below = allowed(lambda, x, 0.0).first;
    Index equalOrBelow = 0;
    for (const double l : lambda)
    {
        equalOrBelow += l <= x ? 1 : 0;
    }
    if (c < below)
    {
        return x - lambda[static_cast<std::size_t>(c)];
    }
    if (c > equalOrBelow)
    {
        return lambda[static_cast<std::size_t>(c - 1)] - x;
    }
    return 0.0;
}

struct SearchResult
{
    long shifts = 0;
    long wrong[3] = {0, 0, 0};  // retraction: double, double-double, quad-double
    long former[2] = {0, 0};    // the former count: double, quad-double
};

template <int H>
static SearchResult search(int trials)
{
    std::mt19937_64 random(static_cast<unsigned>(H * 1000 + 1));
    std::uniform_int_distribution<int> value(-1, 1);
    std::uniform_int_distribution<int> size(3, 40);
    SearchResult result;
    for (int trial = 0; trial < trials; ++trial)
    {
        const Index n = size(random);
        const bool ones = trial % 10 == 0;
        OwnedBand t(n, H);
        for (Index i = 0; i < n; ++i)
        {
            t.d[static_cast<std::size_t>(i)] = ones ? 0.0 : value(random);
            for (int k = 0; k < H; ++k)
            {
                t.o[static_cast<std::size_t>(k)][static_cast<std::size_t>(i)] = ones ? 1.0 : value(random);
            }
        }
        t.pad();
        const SymmetricBand<H> band = t.view<H>();
        const std::vector<double> lambda = eigenvalues(t.dense(n), n);
        const double norm = normOf(lambda);
        const double pivmin = std::max(4.9e-32 * norm, 2.3e-308);
        for (int xi = -4; xi <= 4; ++xi)
        {
            const double x = xi;
            const auto [low, high] = allowed(lambda, x, 1e-9 * norm);
            auto outside = [&](Index c) { return c < low || c > high; };
            result.shifts += 1;
            result.wrong[0] += outside(RetractionCount<H>::template count<double>(band, x)) ? 1 : 0;
            result.wrong[1] += outside(RetractionCount<H>::template count<DoubleDouble>(band, DoubleDouble(x))) ? 1 : 0;
            result.wrong[2] += outside(RetractionCount<H>::template count<QuadDouble>(band, QuadDouble(x))) ? 1 : 0;
            result.former[0] += outside(FormerCount<H>::template count<double>(band, x, pivmin)) ? 1 : 0;
            result.former[1] +=
                outside(FormerCount<H>::template count<QuadDouble>(band, QuadDouble(x), QuadDouble(pivmin))) ? 1 : 0;
        }
    }
    return result;
}

template <int H>
static void checkGenerated(Index n, int seeds)
{
    double worstRadius = 0.0;
    long midpoints = 0;
    long onEigenvalues = 0;
    for (int kind = 0; kind < 5; ++kind)
    {
        for (int seed = 0; seed < (kind >= 3 ? 1 : seeds); ++seed)
        {
            const OwnedBand t = generated(n, H, kind, static_cast<unsigned>(H * 100 + kind * 10 + seed));
            const SymmetricBand<H> band = t.view<H>();
            const std::vector<double> lambda = eigenvalues(t.dense(n), n);
            const double norm = normOf(lambda);
            const double tolerance = 1e-9 * norm;
            // Midpoints of the wide gaps: exact counts.
            for (std::size_t i = 0, end = lambda.size(); i + 1 < end; ++i)
            {
                if (lambda[i + 1] - lambda[i] <= 2 * tolerance)
                {
                    continue;
                }
                const double x = 0.5 * (lambda[i] + lambda[i + 1]);
                const Index expected = static_cast<Index>(i + 1);
                const Index c[3] = {RetractionCount<H>::template count<double>(band, x),
                                    RetractionCount<H>::template count<DoubleDouble>(band, DoubleDouble(x)),
                                    RetractionCount<H>::template count<QuadDouble>(band, QuadDouble(x))};
                ++midpoints;
                for (int type = 0; type < 3; ++type)
                {
                    if (c[type] != expected)
                    {
                        ++g_failures;
                        std::printf("  FAILED: H = %d %s, x = %.17g (midpoint %zu): count %ld (type %d), expected %ld\n",
                                    H, kKinds[kind], x, i, static_cast<long>(c[type]), type,
                                    static_cast<long>(expected));
                    }
                }
            }
            // At eigenvalues of T and of leading submatrices: within the tolerance; the radius of the double counts.
            std::vector<double> xs(lambda.begin(), lambda.end());
            std::mt19937_64 random(static_cast<unsigned>(H + kind));
            for (int s = 0; s < 40; ++s)
            {
                const Index m = std::uniform_int_distribution<Index>(1, n - 1)(random);
                const std::vector<double> sub = eigenvalues(t.dense(m), m);
                xs.push_back(sub[std::uniform_int_distribution<std::size_t>(0, sub.size() - 1)(random)]);
            }
            if (kind >= 3)
            {
                xs.insert(xs.end(), {-1.0, 0.0, 1.0});
            }
            for (const double x : xs)
            {
                const auto [low, high] = allowed(lambda, x, tolerance);
                const Index c[3] = {RetractionCount<H>::template count<double>(band, x),
                                    RetractionCount<H>::template count<DoubleDouble>(band, DoubleDouble(x)),
                                    RetractionCount<H>::template count<QuadDouble>(band, QuadDouble(x))};
                ++onEigenvalues;
                for (int type = 0; type < 3; ++type)
                {
                    if (c[type] < low || c[type] > high)
                    {
                        ++g_failures;
                        std::printf("  FAILED: H = %d %s, x = %.17g: count %ld (type %d), allowed %ld .. %ld\n", H,
                                    kKinds[kind], x, static_cast<long>(c[type]), type, static_cast<long>(low),
                                    static_cast<long>(high));
                    }
                }
                worstRadius = std::max(worstRadius, radius(lambda, x, c[0]) / (0x1p-53 * norm));
                const bool same = BandKernels<H>::template count<double>(band, x) == c[0] &&
                                  BandKernels<H>::template count<DoubleDouble>(band, DoubleDouble(x)) == c[1] &&
                                  BandKernels<H>::template count<QuadDouble>(band, QuadDouble(x)) == c[2];
                if (!same)
                {
                    ++g_failures;
                    std::printf("  FAILED: H = %d %s, x = %.17g: the library's count differs\n", H, kKinds[kind], x);
                }
            }
        }
    }
    std::printf("  H = %2d: %6ld midpoints exact, %5ld shifts on eigenvalues; radius of the double counts %.1f u ||T||\n",
                H, midpoints, onEigenvalues, worstRadius);
}

// --------------------------------------------------------------------------
// Timing
// --------------------------------------------------------------------------

static double g_seconds = 0.3;
static volatile Index g_sink = 0;

/// Seconds per call of @p work: repeated until g_seconds have passed, the best of 3 such runs.
template <class Work>
static double timePerCall(Work &&work)
{
    double best = 1e300;
    for (int run = 0; run < 3; ++run)
    {
        const auto start = std::chrono::steady_clock::now();
        long calls = 0;
        double elapsed = 0.0;
        do
        {
            work();
            ++calls;
            elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        } while (elapsed < g_seconds / 3);
        best = std::min(best, elapsed / static_cast<double>(calls));
    }
    return best;
}

/// ns per row and shift: retraction and the former count in double, double-double, quad-double; 2x2 pivots and retractions
/// per row.
template <int H>
static void timeCounts(Index n, int kind, bool doubleOnly)
{
    const OwnedBand t = generated(n, H, kind, 4242);
    const SymmetricBand<H> band = t.view<H>();
    // Shifts across the spectrum: Gershgorin's radius is at most about the row sums; the spectrum of a normal band
    // lies within about 2 sqrt(2H + 1) (outer: 200 sqrt 2).
    const double reach = kind == 1 ? 100.0 * std::sqrt(2.0) * 2.0 : 2.0 * std::sqrt(2.0 * H + 1.0);
    std::array<double, 8> xs{};
    for (std::size_t s = 0, end = xs.size(); s < end; ++s)
    {
        xs[s] = reach * (-0.875 + 0.25 * static_cast<double>(s));
    }
    Statistics statistics;
    for (const double x : xs)
    {
        RetractionCount<H>::template count<double>(band, x, &statistics);
    }
    const double per = 1e9 / (static_cast<double>(n) * static_cast<double>(xs.size()));
    auto timeBoth = [&](auto zero) {
        using Real = decltype(zero);
        const double retraction = timePerCall([&] {
            Index sum = 0;
            for (const double x : xs)
            {
                sum += RetractionCount<H>::template count<Real>(band, Real(x));
            }
            g_sink = sum;
        });
        const double library = timePerCall([&] {
            Index sum = 0;
            for (const double x : xs)
            {
                sum += FormerCount<H>::template count<Real>(band, Real(x), Real(1e-300));
            }
            g_sink = sum;
        });
        return std::pair<double, double>{retraction * per, library * per};
    };
    const auto [rd, ld] = timeBoth(0.0);
    std::printf("  H = %2d %-6s n = %7ld: double %7.1f / %7.1f (%.2f)", H, kKinds[kind], static_cast<long>(n), rd, ld,
                rd / ld);
    if constexpr (FormerCount<H>::kBatchPays)  // BI2's bisection uses the batched count here
    {
        const double batch = timePerCall([&] {
                                 Index counted[8];
                                 FormerCount<H>::template countBatch<double, 8>(band, xs.data(), 1e-300, counted);
                                 g_sink = counted[0];
                             }) *
                             per;
        std::printf(" [former countBatch x8 %.1f (%.2f)]", batch, rd / batch);
    }
    if (!doubleOnly)
    {
        const auto [rdd, ldd] = timeBoth(DoubleDouble(0.0));
        const auto [rqd, lqd] = timeBoth(QuadDouble(0.0));
        std::printf(", dd %7.1f / %7.1f (%.2f), qd %8.1f / %8.1f (%.2f)", rdd, ldd, rdd / ldd, rqd, lqd, rqd / lqd);
    }
    const double rows = static_cast<double>(n) * static_cast<double>(xs.size());
    std::printf("; per row 2x2 %.3f, retractions %.3f\n", static_cast<double>(statistics.twos) / rows,
                static_cast<double>(statistics.retractions) / rows);
}

/// Reads a band written by benchmark_band_reduction --dump-band; n = 0 if the file is not one.
static OwnedBand readBand(const std::string &path)
{
    OwnedBand t(0, 0);
    std::FILE *file = std::fopen(path.c_str(), "rb");
    if (file == nullptr)
    {
        return t;
    }
    char magic[8] = {};
    std::int64_t header[2] = {};
    if (std::fread(magic, 1, 8, file) == 8 && std::string(magic, 8) == "EXABAND1" &&
        std::fread(header, sizeof(std::int64_t), 2, file) == 2 && header[0] > 0 && header[1] > 0)
    {
        OwnedBand band(header[0], static_cast<int>(header[1]));
        bool complete = std::fread(band.d.data(), sizeof(double), band.d.size(), file) == band.d.size();
        for (std::vector<double> &part : band.o)
        {
            complete = complete && std::fread(part.data(), sizeof(double), part.size(), file) == part.size();
        }
        if (complete)
        {
            t = std::move(band);
        }
    }
    std::fclose(file);
    return t;
}

/// The point in [low, high] where the count passes @p target (the first x with count(x) > target), by bisection.
template <int H>
static double countBoundary(const SymmetricBand<H> &band, double low, double high, Index target)
{
    for (int step = 0; step < 60; ++step)
    {
        const double middle = low + 0.5 * (high - low);
        (RetractionCount<H>::template count<double>(band, middle) > target ? high : low) = middle;
    }
    return high;
}

/// --band: the double count on @p t (see the file comment).
template <int H>
static void timeBand(const OwnedBand &t)
{
    const SymmetricBand<H> band = t.view<H>();
    double low = 1e300;
    double high = -1e300;
    for (Index i = 0; i < t.n; ++i)
    {
        double radius = 0.0;
        for (int k = 1; k <= H; ++k)
        {
            radius += std::abs(t.o[static_cast<std::size_t>(k - 1)][static_cast<std::size_t>(i)]);
            if (i >= k)
            {
                radius += std::abs(t.o[static_cast<std::size_t>(k - 1)][static_cast<std::size_t>(i - k)]);
            }
        }
        low = std::min(low, t.d[static_cast<std::size_t>(i)] - radius);
        high = std::max(high, t.d[static_cast<std::size_t>(i)] + radius);
    }
    const double lambdaMin = countBoundary(band, low, high, 0);
    const double lambdaMax = countBoundary(band, low, high, t.n - 1);
    std::array<double, 8> xs{};
    for (std::size_t s = 0, end = xs.size(); s < end; ++s)
    {
        xs[s] = lambdaMin + (static_cast<double>(s) + 0.5) / static_cast<double>(end) * (lambdaMax - lambdaMin);
    }
    Statistics statistics;
    for (const double x : xs)
    {
        RetractionCount<H>::template count<double>(band, x, &statistics);
    }
    const double seconds = timePerCall([&] {
        Index sum = 0;
        for (const double x : xs)
        {
            sum += RetractionCount<H>::template count<double>(band, x);
        }
        g_sink = sum;
    });
    const double rows = static_cast<double>(t.n) * static_cast<double>(xs.size());
    std::printf("band n = %ld, H = %d, spectrum [%.6g, %.6g] (Gershgorin [%.6g, %.6g]): double %.1f ns per row and "
                "shift; per row 2x2 %.3f, retractions %.3f, interchanges %.3f\n",
                static_cast<long>(t.n), H, lambdaMin, lambdaMax, low, high, seconds / rows * 1e9,
                static_cast<double>(statistics.twos) / rows, static_cast<double>(statistics.retractions) / rows,
                static_cast<double>(statistics.interchanges) / rows);
}

// --------------------------------------------------------------------------

using Heights = std::integer_sequence<int, 2, 3, 4, 6, 8, 12, 16, 24, 32>;
static std::vector<int> g_heights = {2, 3, 4, 6, 8, 12, 16, 24, 32};

static bool selected(int h) { return std::find(g_heights.begin(), g_heights.end(), h) != g_heights.end(); }

template <int... Hs>
static void runAll(bool quick, Index large, std::integer_sequence<int, Hs...>)
{
    const int scale = quick ? 1 : 4;
    std::printf("Check 1: the search (integer bands {-1, 0, 1}, n = 3 .. 40, shifts -4 .. 4); wrong counts\n");
    auto searchOne = [&](auto hc) {
        constexpr int H = decltype(hc)::value;
        if (!selected(H))
        {
            return;
        }
        const int trials = scale * std::max(25, 1500 / (H * H / 4 + 1));
        const SearchResult r = search<H>(trials);
        std::printf("  H = %2d: %6ld shifts, retraction %ld / %ld / %ld (double / dd / qd), former %ld / %ld (double / "
                    "qd)\n",
                    H, r.shifts, r.wrong[0], r.wrong[1], r.wrong[2], r.former[0], r.former[1]);
        g_failures += static_cast<int>(r.wrong[0] + r.wrong[1] + r.wrong[2]);
    };
    (searchOne(std::integral_constant<int, Hs>{}), ...);

    std::printf("Check 2: generated bands, n = 300\n");
    auto generatedOne = [&](auto hc) {
        constexpr int H = decltype(hc)::value;
        if (selected(H))
        {
            checkGenerated<H>(300, quick ? 1 : 2);
        }
    };
    (generatedOne(std::integral_constant<int, Hs>{}), ...);
    std::printf("%s (%d failures)\n", g_failures == 0 ? "All checks passed" : "CHECKS FAILED", g_failures);

    std::printf("Timing: ns per row and shift, retraction / former count (ratio)\n");
    auto timeOne = [&](auto hc) {
        constexpr int H = decltype(hc)::value;
        if (!selected(H))
        {
            return;
        }
        timeCounts<H>(2000, 0, false);
        timeCounts<H>(2000, 1, false);
        if (large > 0)
        {
            timeCounts<H>(large, 0, true);
        }
    };
    (timeOne(std::integral_constant<int, Hs>{}), ...);
}

/// Positions split into this many contiguous ranges by --bisect, as BI2 splits them over 4 processes.
static constexpr Index kBisectRanges = 4;

/// --bisect: BI2's bisection tree on @p t (BisectAndInvIter::bisectRange for one block, range by range); with
/// @p sample > 0 instead @p sample positions spread over each range, each bisected on its own.
template <int H>
static void bisectBand(const OwnedBand &t, Index sample)
{
    const SymmetricBand<H> band = t.view<H>();
    const double eps = std::numeric_limits<double>::epsilon();
    // BisectAndInvIter::startInterval: Gershgorin's interval (the row's couplings in the library's order), widened
    // by 2 n eps ||B||, at least by the smallest normal double.
    double low = 1e300;
    double high = -1e300;
    for (Index i = 0; i < t.n; ++i)
    {
        double radius = 0.0;
        for (int k = 1; k <= H; ++k)
        {
            radius += std::abs(t.o[static_cast<std::size_t>(k - 1)][static_cast<std::size_t>(i)]);
        }
        for (int k = 1; k <= H; ++k)
        {
            if (i >= k)
            {
                radius += std::abs(t.o[static_cast<std::size_t>(k - 1)][static_cast<std::size_t>(i - k)]);
            }
        }
        low = std::min(low, t.d[static_cast<std::size_t>(i)] - radius);
        high = std::max(high, t.d[static_cast<std::size_t>(i)] + radius);
    }
    const double norm = std::max(std::abs(low), std::abs(high));
    const double widen = std::max(2.0 * static_cast<double>(t.n) * eps * norm, std::numeric_limits<double>::min());
    low -= widen;
    high += widen;
    const double width = 2.0 * eps * norm;

    struct Branch
    {
        Index first, end;
        double low, high;
    };
    struct Cost
    {
        Index counts = 0;
        double seconds = 0.0;
    };
    const double rows = static_cast<double>(t.n);
    const auto nsPerRow = [&](const Cost &cost) {
        return cost.counts > 0 ? cost.seconds / (rows * static_cast<double>(cost.counts)) * 1e9 : 0.0;
    };
    std::vector<Cost> levels;  // all ranges together, per level
    std::vector<Cost> ranges(static_cast<std::size_t>(kBisectRanges));
    for (Index range = 0; range < kBisectRanges; ++range)
    {
        const Index rangeFirst = t.n * range / kBisectRanges;
        const Index rangeEnd = t.n * (range + 1) / kBisectRanges;
        std::vector<Branch> level;
        if (sample == 0)
        {
            level.push_back({rangeFirst, rangeEnd, low, high});
        }
        for (Index j = 0; j < sample && sample > 0; ++j)
        {
            const Index position = rangeFirst + (rangeEnd - rangeFirst) * j / sample;
            level.push_back({position, position + 1, low, high});
        }
        std::vector<Branch> next;
        for (std::size_t depth = 0; !level.empty(); ++depth)
        {
            if (levels.size() <= depth)
            {
                levels.emplace_back();
            }
            next.clear();
            for (const Branch &branch : level)
            {
                const double middle = branch.low + 0.5 * (branch.high - branch.low);
                if (!(branch.high - branch.low > width && branch.low < middle && middle < branch.high))
                {
                    continue;
                }
                const auto start = std::chrono::steady_clock::now();
                const Index below = RetractionCount<H>::template count<double>(band, middle);
                const double seconds =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                levels[depth].counts += 1;
                levels[depth].seconds += seconds;
                ranges[static_cast<std::size_t>(range)].counts += 1;
                ranges[static_cast<std::size_t>(range)].seconds += seconds;
                const Index split = std::clamp(below, branch.first, branch.end);
                if (branch.first < split)
                {
                    next.push_back({branch.first, split, branch.low, middle});
                }
                if (split < branch.end)
                {
                    next.push_back({split, branch.end, middle, branch.high});
                }
            }
            level.swap(next);
        }
    }
    Cost total;
    Cost deep;  // the last 8 levels with counts: the shifts within a few hundred eps ||B|| of an eigenvalue
    for (std::size_t k = 0; k < levels.size(); ++k)
    {
        total.counts += levels[k].counts;
        total.seconds += levels[k].seconds;
        if (k + 9 >= levels.size())
        {
            deep.counts += levels[k].counts;
            deep.seconds += levels[k].seconds;
        }
    }
    const Cost shallow{total.counts - deep.counts, total.seconds - deep.seconds};
    const double eigenvalues = sample > 0 ? static_cast<double>(sample * kBisectRanges) : rows;
    std::printf("bisect n = %ld, H = %d%s: %.1f counts per eigenvalue (%zu levels), %.1f ns per row and count; the "
                "last 8 levels %.1f, the others %.1f\n",
                static_cast<long>(t.n), H, sample > 0 ? " (sampled, each position on its own)" : "",
                static_cast<double>(total.counts) / eigenvalues, levels.size(), nsPerRow(total), nsPerRow(deep),
                nsPerRow(shallow));
    // The ranges' shares: their ns per row and count (their counts differ by about 1 % in the full tree).
    double slowest = 0.0;
    double sum = 0.0;
    std::printf("  %ld ranges of positions (as BI2 on %ld processes), ns per row and count:",
                static_cast<long>(kBisectRanges), static_cast<long>(kBisectRanges));
    for (const Cost &cost : ranges)
    {
        std::printf(" %.1f", nsPerRow(cost));
        slowest = std::max(slowest, nsPerRow(cost));
        sum += nsPerRow(cost);
    }
    std::printf("; the slowest %.2f times the mean\n", slowest / (sum / static_cast<double>(kBisectRanges)));
}

/// --band: timeBand (and bisectBand with --bisect) for the band's H, if it is one of Heights.
template <int... Hs>
static bool runBand(const OwnedBand &t, bool bisect, Index sample, std::integer_sequence<int, Hs...>)
{
    bool done = false;
    auto one = [&](auto hc) {
        constexpr int H = decltype(hc)::value;
        if (t.h == H)
        {
            timeBand<H>(t);
            if (bisect)
            {
                bisectBand<H>(t, sample);
            }
            done = true;
        }
    };
    (one(std::integral_constant<int, Hs>{}), ...);
    return done;
}

int main(int argc, char **argv)
{
    bool quick = false;
    Index large = 0;
    std::string bandPath;
    bool bisect = false;
    Index sample = 0;
    for (int i = 1; i < argc; ++i)
    {
        const std::string argument = argv[i];
        if (argument == "--quick")
        {
            quick = true;
        }
        else if (argument == "--large" && i + 1 < argc)
        {
            large = std::atol(argv[++i]);
        }
        else if (argument == "--band" && i + 1 < argc)
        {
            bandPath = argv[++i];
        }
        else if (argument == "--bisect")
        {
            bisect = true;
        }
        else if (argument == "--bisect-sample" && i + 1 < argc)
        {
            bisect = true;
            sample = std::atol(argv[++i]);
        }
        else if (argument == "--seconds" && i + 1 < argc)
        {
            g_seconds = std::atof(argv[++i]);
        }
        else if (argument == "--heights" && i + 1 < argc)
        {
            g_heights.clear();
            for (const char *p = argv[++i]; *p != '\0';)
            {
                g_heights.push_back(std::atoi(p));
                while (*p != '\0' && *p != ',')
                {
                    ++p;
                }
                if (*p == ',')
                {
                    ++p;
                }
            }
        }
        else
        {
            std::fprintf(stderr, "usage: retraction_count [--quick] [--large N] [--seconds S] [--heights 2,4,...]\n"
                                 "       retraction_count --band PATH [--seconds S] [--bisect | --bisect-sample K]\n");
            return 2;
        }
    }
    if (!DoubleDouble::arithmeticIntact() || !QuadDouble::arithmeticIntact())
    {
        std::fprintf(stderr, "double-double or quad-double arithmetic is broken (fast-math or contraction?)\n");
        return 2;
    }
    if (!bandPath.empty())
    {
        const OwnedBand t = readBand(bandPath);
        if (t.n == 0)
        {
            std::fprintf(stderr, "retraction_count: %s is not a band of benchmark_band_reduction --dump-band\n",
                         bandPath.c_str());
            return 2;
        }
        if (!runBand(t, bisect, sample, Heights{}))
        {
            std::fprintf(stderr, "retraction_count: H = %d is not one of the probe's\n", t.h);
            return 2;
        }
        return 0;
    }
    runAll(quick, large, Heights{});
    return g_failures == 0 ? 0 : 1;
}
