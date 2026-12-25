/**
 * @file test_band_kernels.cpp
 * @brief Tests of BI2's kernels on a symmetric band of half-bandwidth H
 *        (src/BandKernels.hpp; optimisation.md, 6.4, steps S2 and S7, and N6,
 *        steps N6b1, N6b2a and N6b2c R3), in double, in double-double and in
 *        quad-double, for every H of SupportedHalfBandwidths (2, 3, 4, 6, 8,
 *        12, 16, 24, 32).
 *
 * The matrices, on one process (the reduction needs MPI):
 *  - every H: every matrix of TestBands::all (23 kinds of pentadiagonal T,
 *    reduced and direct), for H > 2 as a band of half-bandwidth H whose
 *    diagonals beyond the second are zero;
 *  - H > 2 also: bands of half-bandwidth H generated diagonal by diagonal
 *    (entries from TestMatrix's hash, seed 3): "random band"; "graded band"
 *    (T(i, j) s_i s_j with s_i = 10^(3 h_i), h_i from the hash in [-1, 1));
 *    "ones band" (every entry of the band 1: n - H eigenvalues 0 for
 *    n > 2H + 1, the rest clustered); "tridiagonal band" (only the first
 *    diagonal, random); "outer band" (only the H-th diagonal, random: the
 *    eliminations exchange rows at every step);
 * for n = 1, 2, 3, 7, 64, 200 (H > 4: 1, 2, 3, 7, 40, 120; H > 16: 1, 2, 3,
 * 7, 40, 80, so that the quad-double checks take minutes), with ||T|| the
 * largest row sum of |T| and the reference eigenvalues by LAPACK's DSYEVD of
 * the dense T. The bounds of the solves and of inverse iteration grow with
 * the bandwidth, by g = max(1, H^2 / 8) (1 at H = 2, then 1.125, 2, 4.5, 8,
 * 18, 32, 72, 128 at H = 3, 4, 6, 8, 12, 16, 24, 32): Gaussian elimination with partial
 * pivoting of a band is backward stable with a growth that depends on the
 * bandwidth only (N6a1 and N6a5 measured backward errors of about 1, 5,
 * 100, 55 eps at H = 2, 8, 12, 16 on random bands of n = 300, at shifts on
 * the eigenvalues; here on macOS (Apple M5) the double-double solve on the
 * ones band at H = 4, n = 200, reached 18.4 u_dd, beyond H^2 / 16's 16 u_dd,
 * most likely as the shifts come from the platform's DSYEVD and the ones
 * band's equal entries leave the exchanges to the last bits).
 *  1. count: below the smallest eigenvalue 0, above the largest n, and at
 *     the midpoint of every gap wider than 1e3 n eps ||T|| between two
 *     eigenvalues exactly the number of eigenvalues below; in double,
 *     double-double and quad-double;
 *  1b. countBatch (S12b) gives count()'s counts: in double at T's
 *     eigenvalues and the doubles next to them, at the diagonal entries and
 *     at the shifts of 1, for W = 1, 2, 4, 8; in double-double (W = 4) and
 *     quad-double (W = 2) at the shifts of 1 (since R3 countBatch counts
 *     one shift after the other);
 *  1c. counts where leading principal minors are singular together
 *     (N6b2c; the count before R3, from the signs of the leading minors,
 *     was wrong there in double and in quad-double): integer bands with
 *     entries in {-1, 0, 1} from the hash (n = 3 .. 40) at the integer
 *     shifts -4 .. 4, and the band of ones with zero diagonal (n = 64, 200;
 *     at h = 6, n = 64, x = -1 the former count gave 27 for 29 .. 30) at
 *     -1, 0, 1: every count, in double, double-double and quad-double,
 *     between the eigenvalues (DSYEVD) below x - 1e-9 ||T|| and those below
 *     x + 1e-9 ||T||;
 *  2. factorise and solve, at up to 8 of these midpoints and at -2 ||T||
 *     (well conditioned), right-hand side b from a hash:
 *     - backward error ||b - (T - x I) y||_inf / (||T - x I||_inf ||y||_inf
 *       + ||b||_inf), the residual formed in the solve's own precision:
 *       at most 16 g eps in double, 16 g u_dd = 16 g 2^-106 in
 *       double-double, 16 g u_qd = 16 g 2^-209 (QD's eps) in quad-double;
 *     - agreement with LAPACK's band solver (DGBTRF, DGBTRS with
 *       kl = ku = H) in double: ||y - y_LAPACK||_inf / ||y_LAPACK||_inf at
 *       most 32 g n eps kappa, with kappa = max_i |lambda_i - x| /
 *       min_i |lambda_i - x| (the condition number of T - x I); for all
 *       three solves of the kernels;
 *  3. inverse iteration: two solves with x = lambda_k (LAPACK's eigenvalue,
 *     k = first, middle, last) and one factorisation, normalised:
 *     ||T y - lambda_k y||_2 at most 64 g eps ||T|| in double, double-double
 *     and quad-double (x is accurate only to double precision; one step from
 *     a random start is not enough at small n, where the start can be
 *     almost orthogonal to the eigenvector); skipped for T = 0. The identity
 *     with x = 1 (every pivot exactly zero, replaced by pivmin) gives a
 *     finite y.
 * The solves use pivmin = 2 u ||T||, u the unit roundoff of their precision
 * (for quad-double u_qd = 2^-209):
 * a pivot that is exactly zero is replaced by it, a perturbation that enters
 * the backward error.
 *  4. apply and rayleigh against the dense product: |T z - (T z)_dense|
 *     entry by entry at most 8 eps ||T|| ||z||_inf; z^T T z within
 *     8 n eps ||T|| ||z||_2^2 and z^T z exactly the sum of squares formed in
 *     the same order; in double-double and quad-double the same quantities
 *     agree with the double ones within these bounds.
 *  5. the run-time dispatch (N6b2a): BandDispatch on the Band view of T
 *     (h = H) gives BandKernels<H>'s results bit for bit: count in double,
 *     double-double and quad-double at the shifts of 1, countBatch (W = 8),
 *     factorise and solve in double-double (the factors equal, h recorded),
 *     apply and rayleigh in double; BandDispatch::isSupported holds exactly
 *     for the supported H (checked once, for 0 .. kMaxHalfBandwidth + 1).
 * Rank 0 prints the worst value of every measure per H. Returns 0 if all
 * checks pass. Argument "narrow": only H <= 8; "wide": only H > 8 (CTest
 * runs the two as band_kernels.narrow and band_kernels.wide); none: all.
 */
#include "Checks.hpp"
#include "DoubleDouble.hpp"
#include "Lapack.hpp"
#include "BandKernels.hpp"
#include "ProcessGrid.hpp"
#include "QuadDouble.hpp"
#include "TestBands.hpp"
#include "TestMatrix.hpp"
#include "Verification.hpp"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

extern "C"
{
    /// DGBTRF: LU factorisation with partial pivoting of a general band matrix.
    void dgbtrf_(const EigenExa::Lapack::Int *m, const EigenExa::Lapack::Int *n, const EigenExa::Lapack::Int *kl,
                 const EigenExa::Lapack::Int *ku, double *ab, const EigenExa::Lapack::Int *ldab,
                 EigenExa::Lapack::Int *ipiv, EigenExa::Lapack::Int *info);

    /// DGBTRS: solves with the factors of DGBTRF.
    void dgbtrs_(const char *trans, const EigenExa::Lapack::Int *n, const EigenExa::Lapack::Int *kl,
                 const EigenExa::Lapack::Int *ku, const EigenExa::Lapack::Int *nrhs, const double *ab,
                 const EigenExa::Lapack::Int *ldab, const EigenExa::Lapack::Int *ipiv, double *b,
                 const EigenExa::Lapack::Int *ldb, EigenExa::Lapack::Int *info, std::size_t transLength);
}

namespace EigenExa::Testing
{

/// A symmetric band of half-bandwidth H with reference eigenvalues: d[i] = T(i, i), o[k-1][i] = T(i, i+k).
template <int H>
struct TestBand
{
    std::string name;
    Index n = 0;
    std::vector<double> d;
    std::array<std::vector<double>, H> o;
    std::vector<double> lambda;  ///< The reference eigenvalues, ascending

    /// The kernels' view of T.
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

    /// T(i, j) for |i - j| <= H, else 0.
    double at(Index i, Index j) const
    {
        const Index k = std::abs(i - j);
        const Index row = std::min(i, j);
        return k == 0 ? d[static_cast<std::size_t>(i)]
                      : k <= H ? o[static_cast<std::size_t>(k - 1)][static_cast<std::size_t>(row)] : 0.0;
    }

    /// The dense n x n T, column-major.
    std::vector<double> dense() const
    {
        std::vector<double> a(static_cast<std::size_t>(n * n), 0.0);
        for (Index j = 0; j < n; ++j)
        {
            for (Index i = std::max<Index>(0, j - H), last = std::min(n - 1, j + H); i <= last; ++i)
            {
                a[static_cast<std::size_t>(i + j * n)] = at(i, j);
            }
        }
        return a;
    }
};

/// The tests of BandKernels<H> (static members only).
template <int H>
class BandKernelsTest
{
private:
    using Kernels = BandKernels<H>;
    using Band = TestBand<H>;

    static constexpr double kEps = std::numeric_limits<double>::epsilon();
    static constexpr double kUnitDD = 0x1p-106;
    static constexpr double kUnitQD = 0x1p-209;

    /// The growth of the bounds of the solves and of inverse iteration with the bandwidth: max(1, H^2 / 8).
    static constexpr double kGrowth = H * H > 8 ? H * H / 8.0 : 1.0;

    /// The worst values over all matrices, for the summary.
    struct Worst
    {
        double backwardDouble = 0.0, backwardDD = 0.0, backwardQD = 0.0;  // in eps, u_dd and u_qd
        double lapackDouble = 0.0, lapackDD = 0.0, lapackQD = 0.0;        // in units of n eps kappa
        double inverseDouble = 0.0, inverseDD = 0.0, inverseQD = 0.0;     // in units of eps ||T||
        double apply = 0.0, rayleigh = 0.0;             // in their bounds' units
        int counts = 0, solves = 0;
        int batchedCounts = 0;
        int degenerateCounts = 0;  // shifts of check 1c (each in the three types)
        int dispatched = 0;  // shifts of the dispatch's comparisons
    };

    static Worst m_worst;

    static std::string format(const char *pattern, double value)
    {
        char text[96];
        std::snprintf(text, sizeof(text), pattern, value);
        return text;
    }

    /// The largest row sum of |T|.
    static double norm(const Band &band)
    {
        const Index n = band.n;
        double result = 0.0;
        for (Index i = 0; i < n; ++i)
        {
            double sum = 0.0;
            for (Index j = std::max<Index>(0, i - H), last = std::min(n - 1, i + H); j <= last; ++j)
            {
                sum += std::abs(band.at(i, j));
            }
            result = std::max(result, sum);
        }
        return result;
    }

    /// A vector of n values in [-1, 1) from the hash of TestMatrix (portable).
    static std::vector<double> hashVector(Index n, std::uint64_t seed)
    {
        std::vector<double> v(static_cast<std::size_t>(n));
        for (Index i = 0; i < n; ++i)
        {
            v[static_cast<std::size_t>(i)] = TestMatrix::element(seed, i, n + i);
        }
        return v;
    }

    /// The shifts at the midpoints of the gaps wider than 1e3 n eps ||T||, with the number of eigenvalues below.
    static std::vector<std::pair<double, Index>> clearShifts(const Band &band, double tNorm)
    {
        std::vector<std::pair<double, Index>> shifts;
        const std::vector<double> &lambda = band.lambda;
        const double gap = 1e3 * static_cast<double>(band.n) * kEps * tNorm;
        for (Index i = 0; i + 1 < band.n; ++i)
        {
            const double lower = lambda[static_cast<std::size_t>(i)];
            const double upper = lambda[static_cast<std::size_t>(i + 1)];
            if (upper - lower > gap)
            {
                shifts.emplace_back(lower + 0.5 * (upper - lower), i + 1);
            }
        }
        return shifts;
    }

    /// The eigenvalues of the dense T by DSYEVD, ascending.
    static Band withOwnEigenvalues(Band band)
    {
        band.lambda.clear();
        Checks::check(Verification::serialEigensystem(band.n, band.dense(), band.lambda, nullptr) == 0,
                      band.name + ": DSYEVD failed");
        return band;
    }

    /// A pentadiagonal T of TestBands as a band of half-bandwidth H (the diagonals beyond the second zero).
    static Band embedded(const TestBands::Band &pentadiagonal)
    {
        Band band;
        band.name = H == 2 ? pentadiagonal.name : pentadiagonal.name + " in a band of " + std::to_string(H);
        band.n = pentadiagonal.n;
        band.d = pentadiagonal.d;
        for (int k = 0; k < H; ++k)
        {
            band.o[static_cast<std::size_t>(k)] =
                k == 0 ? pentadiagonal.e
                       : k == 1 ? pentadiagonal.f : std::vector<double>(static_cast<std::size_t>(band.n), 0.0);
        }
        return withOwnEigenvalues(band);
    }

    /// The bands of half-bandwidth H generated diagonal by diagonal (H > 2; see the file comment).
    static std::vector<Band> generated(Index n)
    {
        constexpr std::uint64_t kSeed = 3;
        std::vector<Band> bands;
        for (const char *kind : {"random band", "graded band", "ones band", "tridiagonal band", "outer band"})
        {
            Band band;
            band.name = kind;
            band.n = n;
            band.d.assign(static_cast<std::size_t>(n), 0.0);
            std::vector<double> scale(static_cast<std::size_t>(n), 1.0);
            if (band.name == "graded band")
            {
                for (Index i = 0; i < n; ++i)
                {
                    scale[static_cast<std::size_t>(i)] = std::pow(10.0, 3.0 * TestMatrix::element(kSeed + 1, i, i));
                }
            }
            for (int k = 0; k <= H; ++k)
            {
                std::vector<double> &diagonal =
                    k == 0 ? band.d : band.o[static_cast<std::size_t>(k - 1)];
                diagonal.assign(static_cast<std::size_t>(n), 0.0);
                const bool used = band.name == "tridiagonal band" ? k <= 1
                                  : band.name == "outer band"     ? k == 0 || k == H
                                                                  : true;
                for (Index i = 0; used && i + k < n; ++i)
                {
                    const double value =
                        band.name == "ones band" ? 1.0 : TestMatrix::element(kSeed, i, i + k);
                    diagonal[static_cast<std::size_t>(i)] =
                        value * scale[static_cast<std::size_t>(i)] * scale[static_cast<std::size_t>(i + k)];
                }
            }
            bands.push_back(withOwnEigenvalues(band));
        }
        return bands;
    }

    // ---- 1. Counts ------------------------------------------------------------------

    static void checkCounts(const Band &band, double tNorm)
    {
        const Index n = band.n;
        const double pivmin = kEps * kEps * std::max(tNorm, std::numeric_limits<double>::min());
        std::vector<std::pair<double, Index>> shifts = clearShifts(band, tNorm);
        if (n > 0)
        {
            shifts.emplace_back(band.lambda.front() - 1.0 - tNorm, 0);
            shifts.emplace_back(band.lambda.back() + 1.0 + tNorm, n);
        }
        int wrong = 0;
        for (const auto &[x, expected] : shifts)
        {
            wrong += Kernels::template count<double>(band.view(), x, pivmin) != expected;
            wrong += Kernels::template count<DoubleDouble>(band.view(), DoubleDouble(x), DoubleDouble(pivmin)) != expected;
            wrong += Kernels::template count<QuadDouble>(band.view(), QuadDouble(x), QuadDouble(pivmin)) != expected;
        }
        m_worst.counts += static_cast<int>(3 * shifts.size());
        Checks::check(wrong == 0, band.name + ", n = " + std::to_string(n) + ": " + std::to_string(wrong) +
                                      " wrong counts of " + std::to_string(3 * shifts.size()));
    }

    /**
     * The counts of countBatch<Real, W> over @p shifts in groups of W (the
     * last group filled up with its first shift) against count() at every
     * shift: the number of shifts where they differ.
     */
    template <class Real, int W>
    static int batchDifferences(const Band &band, const std::vector<Real> &shifts, const Real &pivmin)
    {
        const std::size_t size = shifts.size();
        int differ = 0;
        for (std::size_t start = 0; start < size; start += W)
        {
            std::array<Real, W> x;
            std::array<Index, W> below{};
            for (std::size_t j = 0, end = x.size(); j < end; ++j)
            {
                x[j] = shifts[start + j < size ? start + j : start];
            }
            Kernels::template countBatch<Real, W>(band.view(), x.data(), pivmin, below.data());
            for (std::size_t j = 0, end = x.size(); j < end && start + j < size; ++j)
            {
                differ += below[j] != Kernels::template count<Real>(band.view(), x[j], pivmin) ? 1 : 0;
            }
        }
        m_worst.batchedCounts += static_cast<int>(size);
        return differ;
    }

    /**
     * countBatch against count (S12b): in double at T's eigenvalues and the
     * doubles next to them (where a count depends most on the arithmetic),
     * at the diagonal entries (a first pivot exactly zero) and at the clear
     * shifts, for W = 1, 2, 4, 8; in double-double (W = 4) and quad-double
     * (W = 2) at the clear shifts.
     */
    static void checkBatchedCounts(const Band &band, double tNorm)
    {
        const double pivmin = kEps * kEps * std::max(tNorm, std::numeric_limits<double>::min());
        std::vector<double> shifts;
        for (const double lambda : band.lambda)
        {
            shifts.push_back(lambda);
            shifts.push_back(std::nextafter(lambda, -HUGE_VAL));
            shifts.push_back(std::nextafter(lambda, HUGE_VAL));
        }
        shifts.insert(shifts.end(), band.d.begin(), band.d.end());
        std::vector<DoubleDouble> shiftsDD;
        std::vector<QuadDouble> shiftsQD;
        for (const auto &[x, expected] : clearShifts(band, tNorm))
        {
            shifts.push_back(x);
            shiftsDD.emplace_back(x);
            shiftsQD.emplace_back(x);
        }
        int differ = batchDifferences<double, 1>(band, shifts, pivmin);
        differ += batchDifferences<double, 2>(band, shifts, pivmin);
        differ += batchDifferences<double, 4>(band, shifts, pivmin);
        differ += batchDifferences<double, 8>(band, shifts, pivmin);
        differ += batchDifferences<DoubleDouble, 4>(band, shiftsDD, DoubleDouble(pivmin));
        differ += batchDifferences<QuadDouble, 2>(band, shiftsQD, QuadDouble(pivmin));
        Checks::check(differ == 0, band.name + ", n = " + std::to_string(band.n) + ": " + std::to_string(differ) +
                                       " batched counts differ from count()");
    }

    // ---- 2. Solves ------------------------------------------------------------------

    /// y := (T - x I)^-1 b by LAPACK's DGBTRF and DGBTRS.
    static std::vector<double> lapackSolve(const Band &band, double x, std::vector<double> b)
    {
        const Index n = band.n;
        constexpr Lapack::Int kl = H, ku = H, ldab = 2 * kl + ku + 1;
        const Lapack::Int nn = static_cast<Lapack::Int>(n), one = 1;
        std::vector<double> ab(static_cast<std::size_t>(ldab * n), 0.0);
        // AB(kl + ku + i - j, j) = A(i, j), 0-based, for |i - j| <= H.
        const auto at = [&ab](Index i, Index j) -> double & {
            return ab[static_cast<std::size_t>((kl + ku + i - j) + j * ldab)];
        };
        for (Index j = 0; j < n; ++j)
        {
            for (Index i = std::max<Index>(0, j - H), last = std::min(n - 1, j + H); i <= last; ++i)
            {
                at(i, j) = band.at(i, j) - (i == j ? x : 0.0);
            }
        }
        std::vector<Lapack::Int> pivots(static_cast<std::size_t>(n));
        Lapack::Int info = 0;
        dgbtrf_(&nn, &nn, &kl, &ku, ab.data(), &ldab, pivots.data(), &info);
        Checks::check(info == 0, band.name + ": DGBTRF info " + std::to_string(info));
        dgbtrs_("N", &nn, &kl, &ku, &one, ab.data(), &ldab, pivots.data(), b.data(), &nn, &info, 1);
        return b;
    }

    /// The backward error of y as a solution of (T - x I) y = b, formed in Real.
    template <class Real>
    static double backwardError(const Band &band, double x, const std::vector<double> &b, const std::vector<Real> &y,
                                double tNorm)
    {
        const Index n = band.n;
        std::vector<Real> ty(static_cast<std::size_t>(n));
        Kernels::template apply<Real>(band.view(), y.data(), ty.data());
        double residual = 0.0, yNorm = 0.0, bNorm = 0.0;
        for (Index i = 0; i < n; ++i)
        {
            const Real r = Real(b[static_cast<std::size_t>(i)]) - (ty[static_cast<std::size_t>(i)] -
                                                                    Real(x) * y[static_cast<std::size_t>(i)]);
            residual = std::max(residual, std::abs(toDouble(r)));
            yNorm = std::max(yNorm, std::abs(toDouble(y[static_cast<std::size_t>(i)])));
            bNorm = std::max(bNorm, std::abs(b[static_cast<std::size_t>(i)]));
        }
        return residual / ((tNorm + std::abs(x)) * yNorm + bNorm);
    }

    static double toDouble(double x) { return x; }
    static double toDouble(const DoubleDouble &x) { return x.toDouble(); }
    static double toDouble(const QuadDouble &x) { return x.toDouble(); }

    /// The unit roundoff of Real: eps / 2 for double, 2^-106 for double-double, 2^-209 (QD's eps) for quad-double.
    template <class Real>
    static double unitRoundoff()
    {
        if constexpr (std::is_same_v<Real, double>)
        {
            return 0.5 * kEps;
        }
        else if constexpr (std::is_same_v<Real, DoubleDouble>)
        {
            return kUnitDD;
        }
        else
        {
            return kUnitQD;
        }
    }

    /**
     * pivmin for the solves in Real: twice the unit roundoff times ||T||. A
     * pivot that is exactly zero is replaced by pivmin, a perturbation of
     * T - x I that enters the backward error; so it must be of the order of
     * the precision of the solve (eps ||T|| in a double-double solve showed
     * a backward error of eps = 2^53 u_dd).
     */
    template <class Real>
    static double solvePivmin(double tNorm)
    {
        return 2.0 * unitRoundoff<Real>() * tNorm;
    }

    /// y := (T - x I)^-steps b with one factorisation, normalised after each solve but the last.
    template <class Real>
    static std::vector<Real> kernelSolve(const Band &band, double x, const std::vector<double> &b, double tNorm,
                                         int steps = 1)
    {
        BandFactors<Real> factors;
        Kernels::template factorise<Real>(band.view(), Real(x), Real(solvePivmin<Real>(tNorm)), factors);
        std::vector<Real> y(b.begin(), b.end());
        for (int step = 0; step < steps; ++step)
        {
            if (step > 0)
            {
                Real sum(0.0);
                for (const Real &value : y)
                {
                    sum = sum + value * value;
                }
                const Real scale = Real(1.0) / Real(std::sqrt(toDouble(sum)));
                for (Real &value : y)
                {
                    value = value * scale;
                }
            }
            Kernels::template solve<Real>(factors, y.data());
        }
        return y;
    }

    static void checkSolves(const Band &band, double tNorm)
    {
        const Index n = band.n;
        if (n == 0)
        {
            return;
        }
        std::vector<std::pair<double, Index>> shifts = clearShifts(band, tNorm);
        if (shifts.size() > 8)  // 8 of them, spread over the spectrum
        {
            std::vector<std::pair<double, Index>> spread;
            for (std::size_t k = 0; k < 8; ++k)
            {
                spread.push_back(shifts[k * (shifts.size() - 1) / 7]);
            }
            shifts = spread;
        }
        shifts.emplace_back(-2.0 * std::max(tNorm, 1.0), 0);
        const std::vector<double> b = hashVector(n, 17);
        const std::string where0 = band.name + ", n = " + std::to_string(n);
        for (const auto &shift : shifts)
        {
            const double x = shift.first;
            const std::string where = where0 + format(", x = %.6g", x);
            const std::vector<double> yDouble = kernelSolve<double>(band, x, b, tNorm);
            const std::vector<DoubleDouble> yDD = kernelSolve<DoubleDouble>(band, x, b, tNorm);
            const std::vector<QuadDouble> yQD = kernelSolve<QuadDouble>(band, x, b, tNorm);

            const double backwardDouble = backwardError<double>(band, x, b, yDouble, tNorm) / kEps;
            const double backwardDD = backwardError<DoubleDouble>(band, x, b, yDD, tNorm) / kUnitDD;
            const double backwardQD = backwardError<QuadDouble>(band, x, b, yQD, tNorm) / kUnitQD;
            constexpr double kBackward = 16.0 * kGrowth;
            Checks::check(backwardDouble <= kBackward, where + format(": backward error %.2f eps", backwardDouble));
            Checks::check(backwardDD <= kBackward,
                          where + format(": backward error %.2f u_dd (double-double)", backwardDD));
            Checks::check(backwardQD <= kBackward,
                          where + format(": backward error %.2f u_qd (quad-double)", backwardQD));
            m_worst.backwardDouble = std::max(m_worst.backwardDouble, backwardDouble);
            m_worst.backwardDD = std::max(m_worst.backwardDD, backwardDD);
            m_worst.backwardQD = std::max(m_worst.backwardQD, backwardQD);

            // Agreement with LAPACK, in units of n eps kappa.
            double nearest = HUGE_VAL, farthest = 0.0;
            for (const double lambda : band.lambda)
            {
                nearest = std::min(nearest, std::abs(lambda - x));
                farthest = std::max(farthest, std::abs(lambda - x));
            }
            const double kappa = nearest > 0.0 ? farthest / nearest : HUGE_VAL;
            const std::vector<double> yLapack = lapackSolve(band, x, b);
            double differenceDouble = 0.0, differenceDD = 0.0, differenceQD = 0.0, scale = 0.0;
            for (Index i = 0; i < n; ++i)
            {
                const double reference = yLapack[static_cast<std::size_t>(i)];
                differenceDouble = std::max(differenceDouble, std::abs(yDouble[static_cast<std::size_t>(i)] - reference));
                differenceDD = std::max(differenceDD, std::abs(yDD[static_cast<std::size_t>(i)].toDouble() - reference));
                differenceQD = std::max(differenceQD, std::abs(yQD[static_cast<std::size_t>(i)].toDouble() - reference));
                scale = std::max(scale, std::abs(reference));
            }
            const double unit = static_cast<double>(n) * kEps * kappa * scale;
            const double lapackDouble = differenceDouble / unit, lapackDD = differenceDD / unit;
            const double lapackQD = differenceQD / unit;
            constexpr double kLapack = 32.0 * kGrowth;
            Checks::check(lapackDouble <= kLapack, where + format(": against LAPACK %.2f n eps kappa", lapackDouble));
            Checks::check(lapackDD <= kLapack,
                          where + format(": against LAPACK %.2f n eps kappa (double-double)", lapackDD));
            Checks::check(lapackQD <= kLapack,
                          where + format(": against LAPACK %.2f n eps kappa (quad-double)", lapackQD));
            m_worst.lapackDouble = std::max(m_worst.lapackDouble, lapackDouble);
            m_worst.lapackDD = std::max(m_worst.lapackDD, lapackDD);
            m_worst.lapackQD = std::max(m_worst.lapackQD, lapackQD);
            ++m_worst.solves;
        }
    }

    // ---- 3. Inverse iteration ---------------------------------------------------------

    /// ||T y - lambda y|| / ||y|| after two steps of inverse iteration with the shift lambda.
    template <class Real>
    static double inverseIterationResidual(const Band &band, double lambda, double tNorm)
    {
        const Index n = band.n;
        std::vector<Real> y = kernelSolve<Real>(band, lambda, hashVector(n, 23), tNorm, 2);
        Real sum(0.0);
        for (const Real &value : y)
        {
            sum = sum + value * value;
        }
        const double length = std::sqrt(toDouble(sum));
        std::vector<Real> ty(static_cast<std::size_t>(n));
        Kernels::template apply<Real>(band.view(), y.data(), ty.data());
        double residual = 0.0;
        for (Index i = 0; i < n; ++i)
        {
            const double r = toDouble(ty[static_cast<std::size_t>(i)] - Real(lambda) * y[static_cast<std::size_t>(i)]);
            residual += r * r;
        }
        return std::sqrt(residual) / length;
    }

    static void checkInverseIteration(const Band &band, double tNorm)
    {
        const Index n = band.n;
        if (n == 0 || tNorm == 0.0)  // T = 0: every vector is an eigenvector (the stage's own case, L11)
        {
            return;
        }
        const double scale = kEps * tNorm;
        for (const Index k : {Index{0}, n / 2, n - 1})
        {
            const double lambda = band.lambda[static_cast<std::size_t>(k)];
            const std::string where = band.name + ", n = " + std::to_string(n) + ", k = " + std::to_string(k);
            const double residualDouble = inverseIterationResidual<double>(band, lambda, tNorm) / scale;
            const double residualDD = inverseIterationResidual<DoubleDouble>(band, lambda, tNorm) / scale;
            const double residualQD = inverseIterationResidual<QuadDouble>(band, lambda, tNorm) / scale;
            constexpr double kInverse = 64.0 * kGrowth;
            Checks::check(std::isfinite(residualDouble) && residualDouble <= kInverse,
                          where + format(": inverse iteration residual %.2f eps ||T||", residualDouble));
            Checks::check(std::isfinite(residualDD) && residualDD <= kInverse,
                          where + format(": inverse iteration residual %.2f eps ||T|| (double-double)", residualDD));
            Checks::check(std::isfinite(residualQD) && residualQD <= kInverse,
                          where + format(": inverse iteration residual %.2f eps ||T|| (quad-double)", residualQD));
            m_worst.inverseDouble = std::max(m_worst.inverseDouble, residualDouble);
            m_worst.inverseDD = std::max(m_worst.inverseDD, residualDD);
            m_worst.inverseQD = std::max(m_worst.inverseQD, residualQD);
        }
    }

    // ---- 4. apply and rayleigh ------------------------------------------------------------

    static void checkProducts(const Band &band, double tNorm)
    {
        const Index n = band.n;
        if (n == 0)
        {
            return;
        }
        const std::string where = band.name + ", n = " + std::to_string(n);
        const std::vector<double> z = hashVector(n, 29);
        const std::vector<double> dense = band.dense();
        std::vector<double> tz(static_cast<std::size_t>(n));
        Kernels::template apply<double>(band.view(), z.data(), tz.data());
        std::vector<DoubleDouble> zDD(z.begin(), z.end()), tzDD(static_cast<std::size_t>(n));
        Kernels::template apply<DoubleDouble>(band.view(), zDD.data(), tzDD.data());
        std::vector<QuadDouble> zQD(z.begin(), z.end()), tzQD(static_cast<std::size_t>(n));
        Kernels::template apply<QuadDouble>(band.view(), zQD.data(), tzQD.data());

        double zMax = 0.0, zz = 0.0, zTzDense = 0.0, applyWorst = 0.0;
        for (Index i = 0; i < n; ++i)
        {
            zMax = std::max(zMax, std::abs(z[static_cast<std::size_t>(i)]));
        }
        const double applyUnit = 8.0 * kEps * std::max(tNorm, std::numeric_limits<double>::min()) * zMax;
        for (Index i = 0; i < n; ++i)
        {
            double product = 0.0;
            for (Index j = 0; j < n; ++j)
            {
                product += dense[static_cast<std::size_t>(i + j * n)] * z[static_cast<std::size_t>(j)];
            }
            applyWorst = std::max(applyWorst, std::abs(tz[static_cast<std::size_t>(i)] - product) / applyUnit);
            applyWorst = std::max(applyWorst,
                                  std::abs(tzDD[static_cast<std::size_t>(i)].toDouble() - product) / applyUnit);
            applyWorst = std::max(applyWorst,
                                  std::abs(tzQD[static_cast<std::size_t>(i)].toDouble() - product) / applyUnit);
            zz += z[static_cast<std::size_t>(i)] * z[static_cast<std::size_t>(i)];
            zTzDense += z[static_cast<std::size_t>(i)] * product;
        }
        Checks::check(applyWorst <= 1.0, where + format(": apply against the dense product %.2f of the bound", applyWorst));

        double zTz = 0.0, zzKernel = 0.0;
        Kernels::template rayleigh<double>(band.view(), z.data(), zTz, zzKernel);
        DoubleDouble zTzDD, zzDD;
        Kernels::template rayleigh<DoubleDouble>(band.view(), zDD.data(), zTzDD, zzDD);
        QuadDouble zTzQD, zzQD;
        Kernels::template rayleigh<QuadDouble>(band.view(), zQD.data(), zTzQD, zzQD);
        const double rayleighUnit = 8.0 * static_cast<double>(n) * kEps *
                                    std::max(tNorm, std::numeric_limits<double>::min()) * zz;
        const double rayleighWorst = std::max({std::abs(zTz - zTzDense), std::abs(zTzDD.toDouble() - zTzDense),
                                               std::abs(zTzQD.toDouble() - zTzDense)}) /
                                     rayleighUnit;
        Checks::check(rayleighWorst <= 1.0, where + format(": z^T T z %.2f of the bound", rayleighWorst));
        // The same sum in the same order, but the compiler may fuse either into FMA or not (D18, C1):
        // equal up to one rounding per term.
        Checks::check(std::abs(zzKernel - zz) <= static_cast<double>(n) * kEps * zz,
                      where + format(": z^T z differs from the sum of squares by %.2e (relative)",
                                     std::abs(zzKernel - zz) / std::max(zz, std::numeric_limits<double>::min())));
        Checks::check(std::abs(zzDD.toDouble() - zz) <= static_cast<double>(n) * kEps * zz,
                      where + ": z^T z in double-double");
        Checks::check(std::abs(zzQD.toDouble() - zz) <= static_cast<double>(n) * kEps * zz,
                      where + ": z^T z in quad-double");
        m_worst.apply = std::max(m_worst.apply, applyWorst);
        m_worst.rayleigh = std::max(m_worst.rayleigh, rayleighWorst);
    }

    // ---- 5. The run-time dispatch ---------------------------------------------------------

    /// The Band view of T (h = H) for BandDispatch.
    static EigenExa::Band runtimeView(const Band &band)
    {
        EigenExa::Band view;
        view.n = band.n;
        view.h = H;
        view.d = band.d.data();
        for (int k = 0; k < H; ++k)
        {
            view.o[static_cast<std::size_t>(k)] = band.o[static_cast<std::size_t>(k)].data();
        }
        return view;
    }

    /// The bits of a number, for the comparisons bit for bit.
    static bool same(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }
    static bool same(const DoubleDouble &a, const DoubleDouble &b) { return same(a.hi, b.hi) && same(a.lo, b.lo); }

    static void checkDispatch(const Band &band, double tNorm)
    {
        const Index n = band.n;
        const std::string where = band.name + ", n = " + std::to_string(n) + ": BandDispatch";
        const EigenExa::Band view = runtimeView(band);
        const double pivmin = kEps * kEps * std::max(tNorm, std::numeric_limits<double>::min());
        int differ = 0;
        std::vector<double> shifts;
        for (const auto &[x, expected] : clearShifts(band, tNorm))
        {
            shifts.push_back(x);
        }
        shifts.push_back(-2.0 * std::max(tNorm, 1.0));
        for (const double x : shifts)
        {
            differ += BandDispatch::count<double>(view, x, pivmin) !=
                      Kernels::template count<double>(band.view(), x, pivmin);
            differ += BandDispatch::count<DoubleDouble>(view, DoubleDouble(x), DoubleDouble(pivmin)) !=
                      Kernels::template count<DoubleDouble>(band.view(), DoubleDouble(x), DoubleDouble(pivmin));
            differ += BandDispatch::count<QuadDouble>(view, QuadDouble(x), QuadDouble(pivmin)) !=
                      Kernels::template count<QuadDouble>(band.view(), QuadDouble(x), QuadDouble(pivmin));
        }
        for (std::size_t start = 0, end = shifts.size(); start < end; start += 8)
        {
            std::array<double, 8> x{};
            std::array<Index, 8> viaDispatch{}, direct{};
            for (std::size_t j = 0, width = x.size(); j < width; ++j)
            {
                x[j] = shifts[start + j < end ? start + j : start];
            }
            BandDispatch::countBatch<double, 8>(view, x.data(), pivmin, viaDispatch.data());
            Kernels::template countBatch<double, 8>(band.view(), x.data(), pivmin, direct.data());
            differ += viaDispatch != direct ? 1 : 0;
        }
        if (n > 0)
        {
            const DoubleDouble x(shifts.front()), pivminDD(solvePivmin<DoubleDouble>(tNorm));
            BandFactors<DoubleDouble> viaDispatch, direct;
            differ += BandDispatch::factorise<DoubleDouble>(view, x, pivminDD, viaDispatch) !=
                      Kernels::template factorise<DoubleDouble>(band.view(), x, pivminDD, direct);
            differ += viaDispatch.h != H || direct.h != H || viaDispatch.n != n;
            for (std::size_t i = 0, end = direct.upper.size(); i < end; ++i)
            {
                differ += same(viaDispatch.upper[i], direct.upper[i]) ? 0 : 1;
            }
            for (std::size_t i = 0, end = direct.multiplier.size(); i < end; ++i)
            {
                differ += same(viaDispatch.multiplier[i], direct.multiplier[i]) ? 0 : 1;
            }
            differ += viaDispatch.exchanged != direct.exchanged;
            const std::vector<double> b = hashVector(n, 37);
            std::vector<DoubleDouble> y1(b.begin(), b.end()), y2(b.begin(), b.end());
            BandDispatch::solve<DoubleDouble>(viaDispatch, y1.data());
            Kernels::template solve<DoubleDouble>(direct, y2.data());
            std::vector<double> t1(static_cast<std::size_t>(n)), t2(static_cast<std::size_t>(n));
            BandDispatch::apply<double>(view, b.data(), t1.data());
            Kernels::template apply<double>(band.view(), b.data(), t2.data());
            double a1 = 0.0, a2 = 0.0, z1 = 0.0, z2 = 0.0;
            BandDispatch::rayleigh<double>(view, b.data(), a1, z1);
            Kernels::template rayleigh<double>(band.view(), b.data(), a2, z2);
            for (Index i = 0; i < n; ++i)
            {
                differ += same(y1[static_cast<std::size_t>(i)], y2[static_cast<std::size_t>(i)]) ? 0 : 1;
                differ += same(t1[static_cast<std::size_t>(i)], t2[static_cast<std::size_t>(i)]) ? 0 : 1;
            }
            differ += same(a1, a2) && same(z1, z2) ? 0 : 1;
        }
        m_worst.dispatched += static_cast<int>(shifts.size());
        Checks::check(differ == 0, where + ": " + std::to_string(differ) + " results differ from BandKernels<" +
                                       std::to_string(H) + ">'s");
    }

    // ---- 1c. Counts at singular leading minors ------------------------------------------

    /// The counts of @p band at @p shifts within the eigenvalues within 1e-9 ||T|| (see the file comment, 1c).
    static void checkDegenerate(const Band &band, const std::vector<double> &shifts)
    {
        const double tNorm = norm(band);
        const double tolerance = 1e-9 * tNorm;
        const double pivmin = kEps * kEps * std::max(tNorm, std::numeric_limits<double>::min());
        int wrong = 0;
        for (const double x : shifts)
        {
            Index low = 0;
            Index high = 0;
            for (const double lambda : band.lambda)
            {
                low += lambda < x - tolerance ? 1 : 0;
                high += lambda < x + tolerance ? 1 : 0;
            }
            const Index counted[3] = {
                Kernels::template count<double>(band.view(), x, pivmin),
                Kernels::template count<DoubleDouble>(band.view(), DoubleDouble(x), DoubleDouble(pivmin)),
                Kernels::template count<QuadDouble>(band.view(), QuadDouble(x), QuadDouble(pivmin))};
            for (const Index c : counted)
            {
                wrong += c < low || c > high ? 1 : 0;
            }
        }
        m_worst.degenerateCounts += static_cast<int>(shifts.size());
        Checks::check(wrong == 0, band.name + ", n = " + std::to_string(band.n) + ": " + std::to_string(wrong) +
                                      " counts outside the eigenvalues near the shifts");
    }

    static void checkDegenerateCounts()
    {
        constexpr int kBands = H <= 8 ? 120 : 40;
        constexpr std::uint64_t kSeed = 7;
        for (int b = 0; b < kBands; ++b)
        {
            Band band;
            band.name = "integer band " + std::to_string(b);
            band.n = 3 + b % 38;
            for (int k = 0; k <= H; ++k)
            {
                std::vector<double> &diagonal = k == 0 ? band.d : band.o[static_cast<std::size_t>(k - 1)];
                diagonal.assign(static_cast<std::size_t>(band.n), 0.0);
                for (Index i = 0; i + k < band.n; ++i)
                {
                    // -1, 0 or 1 from the hash's [-1, 1)
                    const double value = TestMatrix::element(kSeed + static_cast<std::uint64_t>(b), i, i + k);
                    diagonal[static_cast<std::size_t>(i)] = std::floor(1.5 * (value + 1.0)) - 1.0;
                }
            }
            checkDegenerate(withOwnEigenvalues(band), {-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0});
        }
        for (const Index n : {Index{64}, Index{200}})
        {
            Band band;
            band.name = "ones band, zero diagonal";
            band.n = n;
            band.d.assign(static_cast<std::size_t>(n), 0.0);
            for (int k = 1; k <= H; ++k)
            {
                std::vector<double> &diagonal = band.o[static_cast<std::size_t>(k - 1)];
                diagonal.assign(static_cast<std::size_t>(n), 0.0);
                for (Index i = 0; i + k < n; ++i)
                {
                    diagonal[static_cast<std::size_t>(i)] = 1.0;
                }
            }
            checkDegenerate(withOwnEigenvalues(band), {-1.0, 0.0, 1.0});
        }
    }

    /// The identity with x = 1: every pivot exactly zero, replaced by pivmin; y must be finite.
    static void checkSingular()
    {
        const Band band = embedded(TestBands::direct("identity", 7));
        const double tNorm = 1.0;
        bool finite = true;
        for (const double value : kernelSolve<double>(band, 1.0, hashVector(7, 31), tNorm))
        {
            finite = finite && std::isfinite(value);
        }
        Checks::check(finite, "identity, x = 1: not finite");
        finite = true;
        for (const DoubleDouble &value : kernelSolve<DoubleDouble>(band, 1.0, hashVector(7, 31), tNorm))
        {
            finite = finite && std::isfinite(value.hi) && std::isfinite(value.lo);
        }
        Checks::check(finite, "identity, x = 1: not finite (double-double)");
        finite = true;
        for (const QuadDouble &value : kernelSolve<QuadDouble>(band, 1.0, hashVector(7, 31), tNorm))
        {
            for (const double component : value.x)
            {
                finite = finite && std::isfinite(component);
            }
        }
        Checks::check(finite, "identity, x = 1: not finite (quad-double)");
        Checks::check(Kernels::template count<double>(band.view(), 1.0, solvePivmin<double>(tNorm)) == 0,
                      "identity, x = 1: count not 0");
    }

public:
    BandKernelsTest() = delete;

    /// Every check on every matrix for H; rank 0 prints the worst values. Collective (on MPI_COMM_SELF).
    static void run(int rank)
    {
        m_worst = Worst{};
        const ProcessGrid grid(MPI_COMM_SELF, GridOrder::ColumnMajor);
        const std::vector<Index> sizes = H <= 4    ? std::vector<Index>{1, 2, 3, 7, 64, 200}
                                         : H <= 16 ? std::vector<Index>{1, 2, 3, 7, 40, 120}
                                                   : std::vector<Index>{1, 2, 3, 7, 40, 80};
        for (const Index n : sizes)
        {
            std::vector<Band> bands;
            for (const TestBands::Band &reduced : TestBands::all(grid, n))
            {
                // T's own eigenvalues: those of A differ by the reduction's rounding errors.
                bands.push_back(embedded(reduced));
            }
            if constexpr (H > 2)
            {
                for (Band &band : generated(n))
                {
                    bands.push_back(std::move(band));
                }
            }
            for (const Band &band : bands)
            {
                const double tNorm = norm(band);
                checkCounts(band, tNorm);
                checkBatchedCounts(band, tNorm);
                checkSolves(band, tNorm);
                checkInverseIteration(band, tNorm);
                checkProducts(band, tNorm);
                checkDispatch(band, tNorm);
            }
        }
        checkSingular();
        checkDegenerateCounts();
        if (rank == 0)
        {
            std::printf("H = %d: %d batched counts against count(); %d counts, %d counts at singular leading "
                        "minors, %d solves (each in double, double-double and quad-double); BandDispatch at %d "
                        "shifts; worst values:\n",
                        H, m_worst.batchedCounts, m_worst.counts, m_worst.degenerateCounts, m_worst.solves,
                        m_worst.dispatched);
            std::printf("  backward error of the solves   %6.2f eps   %6.2f u_dd   %6.2f u_qd   (bounds %.0f)\n",
                        m_worst.backwardDouble, m_worst.backwardDD, m_worst.backwardQD, 16.0 * kGrowth);
            std::printf("  against LAPACK's band solver   %6.3f, %6.3f, %6.3f n eps kappa   (bound %.0f)\n",
                        m_worst.lapackDouble, m_worst.lapackDD, m_worst.lapackQD, 32.0 * kGrowth);
            std::printf("  inverse iteration residual     %6.2f, %6.2f, %6.2f eps ||T||   (bound %.0f)\n",
                        m_worst.inverseDouble, m_worst.inverseDD, m_worst.inverseQD, 64.0 * kGrowth);
            std::printf("  apply, z^T T z                 %6.3f, %6.3f of their bounds\n", m_worst.apply,
                        m_worst.rayleigh);
        }
    }
};

template <int H>
typename BandKernelsTest<H>::Worst BandKernelsTest<H>::m_worst;

}  // namespace EigenExa::Testing

int main(int argc, char **argv)
{
    int provided = MPI_THREAD_SINGLE;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    using namespace EigenExa::Testing;
    // The half-bandwidths of the part (see the file comment).
    constexpr int kNarrow = 8;
    const std::string part = argc > 1 ? argv[1] : "";
    const auto inPart = [&part](int h) {
        return part.empty() || (part == "narrow" && h <= kNarrow) || (part == "wide" && h > kNarrow);
    };
    Checks::check(part.empty() || part == "narrow" || part == "wide", "unknown part \"" + part + "\"");
    // Every supported half-bandwidth of the part, and isSupported() exactly for all of them.
    [rank, &inPart]<int... Hs>(std::integer_sequence<int, Hs...>) {
        ((inPart(Hs) ? BandKernelsTest<Hs>::run(rank) : void()), ...);
        for (int h = 0; h <= EigenExa::kMaxHalfBandwidth + 1; ++h)
        {
            Checks::check(EigenExa::BandDispatch::isSupported(h) == ((h == Hs) || ...),
                          "BandDispatch::isSupported(" + std::to_string(h) + ")");
        }
    }(EigenExa::SupportedHalfBandwidths{});
    const int result = EigenExa::Testing::Checks::summarise(part.empty() ? "band kernels" : "band kernels, " + part);
    MPI_Finalize();
    return result;
}
