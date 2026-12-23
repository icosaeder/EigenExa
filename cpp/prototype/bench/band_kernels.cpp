// Step N6a1 (optimisation.md, N6): BI2's kernels on a symmetric band of
// half-bandwidth H instead of the pentadiagonal T (H = 2), as a probe: their
// cost per row and their accuracy against H. Not part of the library.
//
// The kernels are those of src/PentadiagonalKernels.hpp (now
// src/BandKernels.hpp, N6b1) written for any H:
// Gaussian elimination of T - x I with partial pivoting (row r eliminated
// against the H pivotal rows r-H .. r-1, which hold 2H + 1 entries each
// after the exchanges), the count of eigenvalues below x from the signs of
// the pivots, the batched count (W shifts at once), the factors and the
// solve with them, T z and the Rayleigh quotient. With H = 2 they perform
// the library's operations in the library's order.
//
// Checks (any failure: exit code 1):
//   1. H = 2 against the library's kernels (BandDispatch on a Band of h = 2;
//      PentadiagonalKernels until N6b2b), bit for bit: count, countBatch,
//      factorise (every factor), solve, apply, rayleigh, in double,
//      double-double and quad-double.
//   2. Every H: countBatch equals count, bit for bit.
//   3. Every H: the counts at the midpoints between the eigenvalues of
//      LAPACK's dsyev (where the gap is wider than 1e-9 ||T||) on random and
//      graded band matrices.
//   4. Every H, reported (not a pass/fail): the solve's backward error
//      ||(T - x I) y - b|| / ((||T - x I|| ||y|| + ||b||) eps) in double, and
//      the growth max |U| / max |T - x I| of the factors, at shifts on and
//      next to the eigenvalues.
// Timing: ns per row of each kernel for each H, in cache (n = 2000) and out
// of it (n = 200000), and the ratio to the first H.
//
// Build (from this directory; no -ffast-math, and with icpx -fp-model=precise:
// the double-double and quad-double arithmetic needs IEEE semantics as
// written; contraction off, so that the H = 2 check compares like with like):
//   g++ -std=c++20 -O3 -march=native -ffp-contract=off -I../../src -I../../include
//       -o band_kernels band_kernels.cpp -llapack
//   icpx -std=c++20 -O3 -xHost -fp-model=precise -ffp-contract=off -I../../src -I../../include
//       -o band_kernels band_kernels.cpp -qmkl=sequential
// (one command line each)
// Run: ./band_kernels [--quick] [--large N] [--seconds S] [--heights 2,4,8,16]
// (H = 2, 3, 4, 6, 8, 12, 16, 24, 32 compiled; all by default)

#include "BandKernels.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

using EigenExa::DoubleDouble;
using EigenExa::Index;
using EigenExa::BandDispatch;
using EigenExa::QuadDouble;
using Library = EigenExa::BandKernels<2>;

extern "C" void dsyev_(const char *jobz, const char *uplo, const int *n, double *a, const int *lda, double *w,
                       double *work, const int *lwork, int *info, std::size_t jobzLength, std::size_t uploLength);

// --------------------------------------------------------------------------
// The band and its kernels for any H
// --------------------------------------------------------------------------

/// A symmetric band of half-bandwidth H: d[i] = T(i, i), o[k-1][i] = T(i, i+k), zero where i + k >= n.
template <int H>
struct Band
{
    Index n = 0;
    std::vector<double> d;
    std::array<std::vector<double>, H> o;

    /// The library's view (H = 2 only).
    EigenExa::Band pentadiagonal() const
    {
        static_assert(H == 2);
        EigenExa::Band band;
        band.n = n;
        band.h = 2;
        band.d = d.data();
        band.o[0] = o[0].data();
        band.o[1] = o[1].data();
        return band;
    }

    double operator()(Index i, Index j) const
    {
        if (i > j)
        {
            std::swap(i, j);
        }
        const Index k = j - i;
        return k == 0 ? d[static_cast<std::size_t>(i)] : k <= H ? o[k - 1][static_cast<std::size_t>(i)] : 0.0;
    }
};

template <class Real, int H>
struct BandFactors
{
    Index n = 0;
    std::vector<Real> upper;              ///< 2H + 1 per row: pivotal row r, columns r .. r+2H
    std::vector<Real> multiplier;         ///< H per row: of row r against the pivotal rows r-H .. r-1
    std::vector<std::uint8_t> exchanged;  ///< H per row
};

template <int H>
struct BandKernels
{
    static constexpr int kWidth = 2 * H + 1;  ///< Entries of a pivotal row.
    static constexpr int kRow = 3 * H + 1;    ///< Entries of row r: columns r-H .. r+2H.
    static constexpr int kSlots = H + 1;      ///< Pivotal rows held: r-H .. r.

    template <class Real>
    static Real rowTimes(const Band<H> &band, const Real *z, Index r)
    {
        const Index n = band.n;
        Real value = Real(band.d[r]) * z[r];
        for (int k = 1; k <= H; ++k)
        {
            if (r >= k)
            {
                value = value + Real(band.o[k - 1][r - k]) * z[r - k];
            }
        }
        for (int k = 1; k <= H; ++k)
        {
            if (r + k < n)
            {
                value = value + Real(band.o[k - 1][r]) * z[r + k];
            }
        }
        return value;
    }

    /// Row r of T - x I without the shift: entries for columns r-H .. r+H (the rest is fill-in).
    static void rowEntries(const Band<H> &band, Index r, double *entries)
    {
        for (int k = 0; k < H; ++k)  // column r-H+k, offset H-k below the diagonal
        {
            const Index column = r - H + k;
            entries[k] = column >= 0 ? band.o[H - k - 1][column] : 0.0;
        }
        entries[H] = band.d[r];
        for (int k = 1; k <= H; ++k)
        {
            entries[H + k] = band.o[k - 1][r];
        }
    }

    template <class Real>
    static Index eliminate(const Band<H> &band, const Real &x, const Real &pivmin, BandFactors<Real, H> *factors)
    {
        const Index n = band.n;
        const Real zero(0.0);
        if (factors != nullptr)
        {
            factors->n = n;
            factors->upper.assign(static_cast<std::size_t>(kWidth * n), zero);
            factors->multiplier.assign(static_cast<std::size_t>(H * n), zero);
            factors->exchanged.assign(static_cast<std::size_t>(H * n), 0);
        }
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
            double entries[2 * H + 1];
            rowEntries(band, r, entries);
            Real row[kRow];
            for (int c = 0; c < kRow; ++c)
            {
                row[c] = c <= 2 * H ? (c == H ? Real(entries[c]) - x : Real(entries[c])) : zero;
            }
            // Pivotal row r-H+k at slot (r-H+k) mod (H+1) = (r+1+k) mod (H+1).
            bool negativeRatio = false;
            for (int k = 0; k < H; ++k)
            {
                negativeRatio = negativeRatio != (pivotal[(r + 1 + k) % kSlots][0] < zero);
            }
            for (int k = 0; k < H; ++k)
            {
                if (r < H - k)
                {
                    continue;
                }
                Real *pivot = pivotal[(r + 1 + k) % kSlots];
                const bool exchange = Library::magnitude(row[k]) > Library::magnitude(pivot[0]);
                for (int c = 0; c < kWidth; ++c)
                {
                    const Real larger = exchange ? row[k + c] : pivot[c];
                    row[k + c] = exchange ? pivot[c] : row[k + c];
                    pivot[c] = larger;
                }
                negativeRatio = negativeRatio != exchange;
                Real m = zero;
                if (!(pivot[0] == zero))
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
                newSigns = newSigns != (pivotal[(r + 1 + k) % kSlots][0] < zero);
            }
            negativeRatio = (negativeRatio != newSigns) != (row[H] < zero);
            below += negativeRatio ? 1 : 0;

            if (factors != nullptr && r >= H)  // pivotal row r-H is final now
            {
                const Real *done = pivotal[(r + 1) % kSlots];
                for (int c = 0; c < kWidth; ++c)
                {
                    factors->upper[static_cast<std::size_t>(kWidth * (r - H) + c)] = done[c];
                }
            }
            Real *current = pivotal[r % kSlots];
            for (int c = 0; c < kWidth; ++c)
            {
                current[c] = row[H + c];
            }
        }
        if (factors != nullptr)
        {
            for (Index r = std::max<Index>(n - H, 0); r < n; ++r)
            {
                for (int c = 0; c < kWidth; ++c)
                {
                    factors->upper[static_cast<std::size_t>(kWidth * r + c)] = pivotal[r % kSlots][c];
                }
            }
        }
        return below;
    }

    template <class Real>
    static Index count(const Band<H> &band, const Real &x, const Real &pivmin)
    {
        return eliminate<Real>(band, x, pivmin, nullptr);
    }

    template <class Real, int W>
    static void countBatch(const Band<H> &band, const Real *x, const Real &pivmin, Index *below)
    {
        const Index n = band.n;
        const Real zero(0.0);
        Real pivotal[kSlots][kWidth][W];
        for (auto &pivotalRow : pivotal)
        {
            for (auto &entry : pivotalRow)
            {
                for (Real &value : entry)
                {
                    value = zero;
                }
            }
        }
        Index counts[W] = {};
        for (Index r = 0; r < n; ++r)
        {
            double entries[2 * H + 1];
            rowEntries(band, r, entries);
            Real row[kRow][W];
            int negativeRatio[W];
            for (int s = 0; s < W; ++s)
            {
                for (int c = 0; c < kRow; ++c)
                {
                    row[c][s] = c <= 2 * H ? (c == H ? Real(entries[c]) - x[s] : Real(entries[c])) : zero;
                }
                int parity = 0;
                for (int k = 0; k < H; ++k)
                {
                    parity ^= static_cast<int>(pivotal[(r + 1 + k) % kSlots][0][s] < zero);
                }
                negativeRatio[s] = parity;
            }
            for (int k = 0; k < H; ++k)
            {
                if (r < H - k)
                {
                    continue;
                }
                Real (*pivot)[W] = pivotal[(r + 1 + k) % kSlots];
                for (int s = 0; s < W; ++s)
                {
                    const bool exchange =
                        Library::magnitude(row[k][s]) > Library::magnitude(pivot[0][s]);
                    Real larger[kWidth];
                    Real smaller[kWidth];
                    for (int c = 0; c < kWidth; ++c)
                    {
                        const Real entry = row[k + c][s];
                        const Real pivotEntry = pivot[c][s];
                        larger[c] = exchange ? entry : pivotEntry;
                        smaller[c] = exchange ? pivotEntry : entry;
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
                    oldSigns ^= static_cast<int>(pivotal[(r + 1 + k) % kSlots][0][s] < zero);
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

    template <class Real>
    static Index factorise(const Band<H> &band, const Real &x, const Real &pivmin, BandFactors<Real, H> &factors)
    {
        return eliminate<Real>(band, x, pivmin, &factors);
    }

    template <class Real>
    static void solve(const BandFactors<Real, H> &factors, Real *b)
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

    template <class Real>
    static void apply(const Band<H> &band, const Real *z, Real *y)
    {
        for (Index r = 0; r < band.n; ++r)
        {
            y[r] = rowTimes(band, z, r);
        }
    }

    template <class Real>
    static void rayleigh(const Band<H> &band, const Real *z, Real &zTz, Real &zz)
    {
        zTz = Real(0.0);
        zz = Real(0.0);
        for (Index r = 0; r < band.n; ++r)
        {
            const Real value = rowTimes(band, z, r);
            zTz = zTz + z[r] * value;
            zz = zz + z[r] * z[r];
        }
    }
};

// --------------------------------------------------------------------------
// Test matrices
// --------------------------------------------------------------------------

/// Entries uniform in [-1, 1]; with @p graded, T(i, j) scaled by s_i s_j, s_i = 10^u, u uniform in [-3, 3].
template <int H>
Band<H> randomBand(Index n, std::uint64_t seed, bool graded)
{
    std::mt19937_64 generator(seed);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    std::vector<double> scale(static_cast<std::size_t>(n), 1.0);
    if (graded)
    {
        for (double &s : scale)
        {
            s = std::pow(10.0, 3.0 * uniform(generator));
        }
    }
    Band<H> band;
    band.n = n;
    band.d.resize(static_cast<std::size_t>(n));
    for (Index i = 0; i < n; ++i)
    {
        band.d[i] = uniform(generator) * scale[i] * scale[i];
    }
    for (int k = 1; k <= H; ++k)
    {
        auto &o = band.o[k - 1];
        o.assign(static_cast<std::size_t>(n), 0.0);
        for (Index i = 0; i + k < n; ++i)
        {
            o[i] = uniform(generator) * scale[i] * scale[i + k];
        }
    }
    return band;
}

/// max over rows of the sum of |T(i, j)| (the infinity norm).
template <int H>
double normInf(const Band<H> &band)
{
    double norm = 0.0;
    for (Index i = 0; i < band.n; ++i)
    {
        double sum = 0.0;
        for (Index j = std::max<Index>(0, i - H); j <= std::min(band.n - 1, i + H); ++j)
        {
            sum += std::abs(band(i, j));
        }
        norm = std::max(norm, sum);
    }
    return norm;
}

template <int H>
std::vector<double> eigenvalues(const Band<H> &band)
{
    const int n = static_cast<int>(band.n);
    std::vector<double> a(static_cast<std::size_t>(n) * n, 0.0);
    for (int j = 0; j < n; ++j)
    {
        for (int i = std::max(0, j - H); i <= std::min(n - 1, j + H); ++i)
        {
            a[static_cast<std::size_t>(j) * n + i] = band(i, j);
        }
    }
    std::vector<double> w(static_cast<std::size_t>(n));
    int lwork = -1;
    int info = 0;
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

// --------------------------------------------------------------------------
// Checks
// --------------------------------------------------------------------------

static int g_failures = 0;

static void check(bool condition, const std::string &what)
{
    if (!condition)
    {
        ++g_failures;
        if (g_failures <= 20)
        {
            std::printf("  FAILED: %s\n", what.c_str());
        }
    }
}

template <class Real>
static bool sameBits(const Real &a, const Real &b)
{
    return std::memcmp(&a, &b, sizeof(Real)) == 0;
}

template <class Real>
static bool sameBits(const std::vector<Real> &a, const std::vector<Real> &b)
{
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(Real)) == 0);
}

/// Check 1 for one number type.
template <class Real>
static void checkPentadiagonal(const Band<2> &band, const std::vector<double> &shifts, const char *type)
{
    const EigenExa::Band view = band.pentadiagonal();
    const Index n = band.n;
    const Real pivmin(1e-300);
    std::mt19937_64 generator(7);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    std::vector<Real> b(static_cast<std::size_t>(n)), z(static_cast<std::size_t>(n));
    for (Index i = 0; i < n; ++i)
    {
        z[i] = Real(uniform(generator));
    }
    for (const double shift : shifts)
    {
        const Real x(shift);
        const std::string at = std::string(type) + ", x = " + std::to_string(shift);
        check(BandKernels<2>::count<Real>(band, x, pivmin) == BandDispatch::count<Real>(view, x, pivmin),
              "H = 2 count, " + at);
        BandFactors<Real, 2> mine;
        EigenExa::BandFactors<Real> library;
        const Index c1 = BandKernels<2>::factorise<Real>(band, x, pivmin, mine);
        const Index c2 = BandDispatch::factorise<Real>(view, x, pivmin, library);
        check(c1 == c2 && sameBits(mine.upper, library.upper) && sameBits(mine.multiplier, library.multiplier) &&
                  mine.exchanged == library.exchanged,
              "H = 2 factorise, " + at);
        for (Index i = 0; i < n; ++i)
        {
            b[i] = Real(uniform(generator));
        }
        std::vector<Real> y1 = b, y2 = b;
        BandKernels<2>::solve<Real>(mine, y1.data());
        BandDispatch::solve<Real>(library, y2.data());
        check(sameBits(y1, y2), "H = 2 solve, " + at);
    }
    std::vector<Real> y1(static_cast<std::size_t>(n)), y2(static_cast<std::size_t>(n));
    BandKernels<2>::apply<Real>(band, z.data(), y1.data());
    BandDispatch::apply<Real>(view, z.data(), y2.data());
    check(sameBits(y1, y2), std::string("H = 2 apply, ") + type);
    Real a1, b1, a2, b2;
    BandKernels<2>::rayleigh<Real>(band, z.data(), a1, b1);
    BandDispatch::rayleigh<Real>(view, z.data(), a2, b2);
    check(sameBits(a1, a2) && sameBits(b1, b2), std::string("H = 2 rayleigh, ") + type);
}

static void checkAgainstLibrary()
{
    std::printf("Check 1: H = 2 against the library's kernels, bit for bit\n");
    for (const bool graded : {false, true})
    {
        const Band<2> band = randomBand<2>(500, graded ? 11 : 10, graded);
        const std::vector<double> w = eigenvalues(band);
        std::vector<double> shifts = {w.front() - 1.0, w.back() + 1.0, 0.0};
        for (std::size_t i = 0; i < w.size(); i += 37)
        {
            shifts.push_back(w[i]);
            shifts.push_back(0.5 * (w[i] + w[std::min(i + 1, w.size() - 1)]));
        }
        checkPentadiagonal<double>(band, shifts, "double");
        checkPentadiagonal<DoubleDouble>(band, shifts, "double-double");
        checkPentadiagonal<QuadDouble>(band, shifts, "quad-double");
        const EigenExa::Band view = band.pentadiagonal();
        for (std::size_t s = 0; s + 8 <= shifts.size(); s += 8)
        {
            Index mine[8], library[8];
            BandKernels<2>::countBatch<double, 8>(band, &shifts[s], 1e-300, mine);
            BandDispatch::countBatch<double, 8>(view, &shifts[s], 1e-300, library);
            check(std::equal(mine, mine + 8, library), "H = 2 countBatch");
        }
    }
}

/// Checks 2 to 4 for one H.
template <int H>
static void checkBand(Index n, int matrices)
{
    std::size_t counted = 0, skipped = 0;
    double worstBackward = 0.0, worstGrowth = 0.0, worstGrowthGraded = 0.0;
    for (int m = 0; m < matrices; ++m)
    {
        const bool graded = m % 2 == 1;
        const Band<H> band = randomBand<H>(n, 1000 * H + m, graded);
        const std::vector<double> w = eigenvalues(band);
        const double norm = normInf(band);
        const double pivmin = 1e-300;

        // 3: the counts at the midpoints of the gaps wider than 1e-9 ||T||; 2: countBatch equals count.
        std::vector<double> points;
        std::vector<Index> expected;
        points.push_back(w.front() - 0.1 * norm);
        expected.push_back(0);
        for (std::size_t i = 0; i + 1 < w.size(); ++i)
        {
            if (w[i + 1] - w[i] > 1e-9 * norm)
            {
                points.push_back(0.5 * (w[i] + w[i + 1]));
                expected.push_back(static_cast<Index>(i + 1));
            }
            else
            {
                ++skipped;
            }
        }
        points.push_back(w.back() + 0.1 * norm);
        expected.push_back(n);
        for (std::size_t p = 0; p < points.size(); ++p)
        {
            const Index c = BandKernels<H>::template count<double>(band, points[p], pivmin);
            check(c == expected[p], "H = " + std::to_string(H) + (graded ? " graded" : "") + ": count at gap " +
                                        std::to_string(p) + " is " + std::to_string(c) + ", expected " +
                                        std::to_string(expected[p]));
            ++counted;
        }
        for (std::size_t p = 0; p + 8 <= points.size(); p += 8)
        {
            Index batch[8];
            BandKernels<H>::template countBatch<double, 8>(band, &points[p], pivmin, batch);
            for (int s = 0; s < 8; ++s)
            {
                check(batch[s] == BandKernels<H>::template count<double>(band, points[p + s], pivmin),
                      "H = " + std::to_string(H) + ": countBatch differs from count");
            }
        }

        // 4: backward error and growth at shifts on and next to eigenvalues.
        std::mt19937_64 generator(99 + m);
        std::uniform_real_distribution<double> uniform(-1.0, 1.0);
        std::vector<double> b(static_cast<std::size_t>(n));
        for (std::size_t i = 0; i < w.size(); i += std::max<std::size_t>(1, w.size() / 16))
        {
            for (const double x : {w[i], w[i] + 1e-8 * norm, w[i] + 1e-3 * norm})
            {
                BandFactors<double, H> factors;
                BandKernels<H>::template factorise<double>(band, x, norm * 0x1p-53, factors);
                double largest = 0.0;
                for (const double u : factors.upper)
                {
                    largest = std::max(largest, std::abs(u));
                }
                double entries = 0.0;
                for (Index r = 0; r < n; ++r)
                {
                    for (Index j = std::max<Index>(0, r - H); j <= std::min(n - 1, r + H); ++j)
                    {
                        entries = std::max(entries, std::abs(band(r, j) - (r == j ? x : 0.0)));
                    }
                }
                const double growth = largest / entries;
                (graded ? worstGrowthGraded : worstGrowth) = std::max(graded ? worstGrowthGraded : worstGrowth, growth);
                for (double &value : b)
                {
                    value = uniform(generator);
                }
                std::vector<double> y = b;
                BandKernels<H>::template solve<double>(factors, y.data());
                // Residual (T - x I) y - b in double-double.
                std::vector<DoubleDouble> ydd(y.begin(), y.end()), ty(static_cast<std::size_t>(n));
                BandKernels<H>::template apply<DoubleDouble>(band, ydd.data(), ty.data());
                double residual = 0.0, ynorm = 0.0, bnorm = 0.0;
                for (Index r = 0; r < n; ++r)
                {
                    const DoubleDouble value = ty[r] - DoubleDouble(x) * ydd[r] - DoubleDouble(b[r]);
                    residual = std::max(residual, std::abs(value.hi));
                    ynorm = std::max(ynorm, std::abs(y[r]));
                    bnorm = std::max(bnorm, std::abs(b[r]));
                }
                const double shiftedNorm = norm + std::abs(x);
                const double backward = residual / ((shiftedNorm * ynorm + bnorm) * 0x1p-53);
                if (std::isfinite(backward))
                {
                    worstBackward = std::max(worstBackward, backward);
                }
                else
                {
                    check(false, "H = " + std::to_string(H) + ": solve not finite");
                }
            }
        }
    }
    std::printf("  H = %d: %zu counts checked (%zu gaps below 1e-9 ||T|| skipped); backward error of the solve "
                "<= %.1f eps; growth max |U| / max |T - xI| <= %.2f (random), %.2f (graded)\n",
                H, counted, skipped, worstBackward, worstGrowth, worstGrowthGraded);
}

// --------------------------------------------------------------------------
// Timing
// --------------------------------------------------------------------------

static double g_seconds = 0.3;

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

static volatile double g_sink = 0.0;

constexpr int kKernels = 12;
static const char *const kKernelNames[kKernels] = {
    "count double",     "countBatch double x8 (per shift)", "countBatch double x4 (per shift)", "factorise double",
    "solve double",
    "factorise dd",     "solve dd",                         "apply dd",         "rayleigh dd",
    "count qd",         "factorise qd",                     "solve qd"};

template <int H>
static std::array<double, kKernels> timeKernels(Index n)
{
    const Band<H> band = randomBand<H>(n, 77, false);
    const double norm = normInf(band);
    const double x = 0.123 * norm;
    std::array<double, 8> xs;
    for (int s = 0; s < 8; ++s)
    {
        xs[s] = x + s * 1e-3 * norm;
    }
    std::array<double, kKernels> t{};
    const double rows = static_cast<double>(n);
    std::vector<double> b(static_cast<std::size_t>(n), 1.0);
    std::vector<DoubleDouble> bdd(static_cast<std::size_t>(n), DoubleDouble(1.0)), ydd(static_cast<std::size_t>(n));
    // The factors of large H take (3H + 1) numbers per row: at most 128 MiB of them for quad-double (n = 43000 at
    // H = 32), on a band of that many rows; the times are per row either way.
    const Index nf = std::min<Index>(n, (Index{1} << 27) / ((3 * H + 1) * static_cast<Index>(sizeof(QuadDouble))));
    const Band<H> fband = nf == n ? band : randomBand<H>(nf, 77, false);
    const double frows = static_cast<double>(nf);
    std::vector<QuadDouble> fbqd(static_cast<std::size_t>(nf), QuadDouble(1.0));
    std::vector<DoubleDouble> fbdd(static_cast<std::size_t>(nf), DoubleDouble(1.0));
    BandFactors<double, H> fd;
    BandFactors<DoubleDouble, H> fdd;
    BandFactors<QuadDouble, H> fqd;
    BandKernels<H>::template factorise<double>(band, x, 1e-300, fd);
    BandKernels<H>::template factorise<DoubleDouble>(fband, DoubleDouble(x), DoubleDouble(1e-300), fdd);
    BandKernels<H>::template factorise<QuadDouble>(fband, QuadDouble(x), QuadDouble(1e-300), fqd);

    t[0] = timePerCall([&] { g_sink = BandKernels<H>::template count<double>(band, x, 1e-300); }) / rows;
    t[1] = timePerCall([&] {
               Index below[8];
               BandKernels<H>::template countBatch<double, 8>(band, xs.data(), 1e-300, below);
               g_sink = below[0];
           }) / (8 * rows);
    t[11] = timePerCall([&] {
                Index below[4];
                BandKernels<H>::template countBatch<double, 4>(band, xs.data(), 1e-300, below);
                g_sink = below[0];
            }) / (4 * rows);
    t[2] = timePerCall([&] { g_sink = BandKernels<H>::template factorise<double>(band, x, 1e-300, fd); }) / rows;
    t[3] = timePerCall([&] {
               std::vector<double> y = b;
               BandKernels<H>::template solve<double>(fd, y.data());
               g_sink = y[0];
           }) / rows;
    t[4] = timePerCall([&] {
               g_sink = BandKernels<H>::template factorise<DoubleDouble>(fband, DoubleDouble(x), DoubleDouble(1e-300),
                                                                         fdd);
           }) / frows;
    t[5] = timePerCall([&] {
               std::vector<DoubleDouble> y = fbdd;
               BandKernels<H>::template solve<DoubleDouble>(fdd, y.data());
               g_sink = y[0].hi;
           }) / frows;
    t[6] = timePerCall([&] {
               BandKernels<H>::template apply<DoubleDouble>(band, bdd.data(), ydd.data());
               g_sink = ydd[0].hi;
           }) / rows;
    t[7] = timePerCall([&] {
               DoubleDouble a, c;
               BandKernels<H>::template rayleigh<DoubleDouble>(band, bdd.data(), a, c);
               g_sink = a.hi;
           }) / rows;
    t[8] = timePerCall([&] {
               g_sink = BandKernels<H>::template count<QuadDouble>(band, QuadDouble(x), QuadDouble(1e-300));
           }) / rows;
    t[9] = timePerCall([&] {
               g_sink = BandKernels<H>::template factorise<QuadDouble>(fband, QuadDouble(x), QuadDouble(1e-300), fqd);
           }) / frows;
    t[10] = timePerCall([&] {
                std::vector<QuadDouble> y = fbqd;
                BandKernels<H>::template solve<QuadDouble>(fqd, y.data());
                g_sink = y[0].x[0];
            }) / frows;
    for (double &value : t)
    {
        value *= 1e9;
    }
    return t;
}

// The half-bandwidths compiled; --heights selects among them.
constexpr int kHeights[] = {2, 3, 4, 6, 8, 12, 16, 24, 32};
static std::vector<int> g_heights(std::begin(kHeights), std::end(kHeights));

static bool selected(int h) { return std::find(g_heights.begin(), g_heights.end(), h) != g_heights.end(); }

template <int... Hs>
static std::vector<std::array<double, kKernels>> timeAll(Index n, std::integer_sequence<int, Hs...>)
{
    std::vector<std::array<double, kKernels>> t;
    ((selected(Hs) ? t.push_back(timeKernels<Hs>(n)) : void()), ...);
    return t;
}

template <int... Hs>
static void checkAll(Index n, int matrices, std::integer_sequence<int, Hs...>)
{
    ((selected(Hs) ? checkBand<Hs>(n, matrices) : void()), ...);
}

using Heights = std::integer_sequence<int, 2, 3, 4, 6, 8, 12, 16, 24, 32>;

static void printTimes(Index n)
{
    const std::vector<std::array<double, kKernels>> t = timeAll(n, Heights{});
    std::printf("\nns per row, n = %ld (ratio to the first H in brackets; factorise and solve in double-double and"
                " quad-double on at most 128 MiB of factors)\n",
                static_cast<long>(n));
    std::printf("%-34s", "kernel");
    for (const int h : g_heights)
    {
        std::printf(" %16s", ("H = " + std::to_string(h)).c_str());
    }
    std::printf("\n");
    constexpr int kOrder[kKernels] = {0, 1, 11, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    for (int i = 0; i < kKernels; ++i)
    {
        const int k = kOrder[i];
        std::printf("%-34s", kKernelNames[i]);
        for (std::size_t h = 0; h < t.size(); ++h)
        {
            std::printf(" %8.1f (%5.2f)", t[h][k], t[h][k] / t[0][k]);
        }
        std::printf("\n");
    }
}

int main(int argc, char **argv)
{
    bool quick = false;
    Index large = 200000;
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
        else if (argument == "--seconds" && i + 1 < argc)
        {
            g_seconds = std::atof(argv[++i]);
        }
        else if (argument == "--heights" && i + 1 < argc)
        {
            g_heights.clear();
            for (const char *p = argv[++i]; *p != '\0';)
            {
                const int h = std::atoi(p);
                if (std::find(std::begin(kHeights), std::end(kHeights), h) == std::end(kHeights))
                {
                    std::fprintf(stderr, "H = %d is not compiled (2, 3, 4, 6, 8, 12, 16, 24, 32)\n", h);
                    return 2;
                }
                g_heights.push_back(h);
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
            std::fprintf(stderr, "usage: band_kernels [--quick] [--large N] [--seconds S] [--heights 2,4,...]\n");
            return 2;
        }
    }
    if (!DoubleDouble::arithmeticIntact() || !QuadDouble::arithmeticIntact())
    {
        std::fprintf(stderr, "double-double or quad-double arithmetic is broken (fast-math or contraction?)\n");
        return 2;
    }

    checkAgainstLibrary();
    std::printf("Checks 2 to 4: random and graded band matrices, n = 300\n");
    const int matrices = quick ? 4 : 10;
    checkAll(300, matrices, Heights{});
    std::printf("%s (%d failures)\n", g_failures == 0 ? "All checks passed" : "CHECKS FAILED", g_failures);

    printTimes(2000);
    if (!quick)
    {
        printTimes(large);
    }
    return g_failures == 0 ? 0 : 1;
}
