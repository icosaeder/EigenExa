/**
 * @file benchmark_count.cpp
 * @brief The eigenvalue count of BI2's bisection (BandKernels' count, the
 *        retraction count since N6b2c R3a) for the band T of
 *        half-bandwidth h, through BandDispatch as BI2 (N6b2b): time per row
 *        and shift. Up to N6b2c R3b it compared the count with the batched
 *        count (countBatch, step S12b; optimisation.md, L4), which went with
 *        the retraction count.
 *
 * Usage (one process, no mpiexec needed):
 *   benchmark_count [--n N] [--h H] [--shifts S] [--repeat R]
 *
 *   --n       rows of T; default 4000 (T and the count's window stay in the
 *             cache: the count is bound by its arithmetic)
 *   --h       half-bandwidth of T, one of SupportedHalfBandwidths; default 2
 *   --shifts  shifts per measurement; default 512
 *   --repeat  measurements, the fastest is reported; default 5
 *
 * T has the entries of TestMatrix::element (portable) in [-1, 1): T(i, i+k)
 * = element(i + k, i) (for h = 2 the T before N6b2b); the shifts are spread
 * over [-r, r), r = 3 sqrt((2h + 1) / 5) (3 for h = 2), where most of T's
 * eigenvalues lie.
 *
 * Output: the time and the number of eigenvalues below the shifts, summed
 * over the shifts (the same on every machine, as a check), then
 *   RESULT n=4000 h=2 shifts=512 ns=13.3 below=...
 * (ns per row and shift).
 */
#include "BandKernels.hpp"
#include "TestMatrix.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace EigenExa::Benchmarks
{

using Testing::TestMatrix;

/// The benchmark (static members only).
class CountBenchmark
{
private:
    static constexpr Index kDefaultRows = 4000;
    static constexpr Index kDefaultShifts = 512;
    static constexpr int kDefaultRepeat = 5;
    static constexpr std::uint64_t kSeed = 5;
    /// The shifts lie in [-r, r), r = kShiftRange sqrt((2h + 1) / kShiftWidth): T's spectral radius grows so.
    static constexpr double kShiftRange = 3.0;
    static constexpr double kShiftWidth = 5.0;
    static constexpr int kDefaultHalfBandwidth = 2;

    /// The time in ns per row and shift of one measurement: the counts at all shifts into @p below.
    static double measure(const Band &band, const std::vector<double> &shifts, std::vector<Index> &below)
    {
        const auto start = std::chrono::steady_clock::now();
        for (std::size_t s = 0, end = shifts.size(); s < end; ++s)
        {
            below[s] = BandDispatch::count<double>(band, shifts[s]);
        }
        const auto stop = std::chrono::steady_clock::now();
        const double nanoseconds = std::chrono::duration<double, std::nano>(stop - start).count();
        return nanoseconds / (static_cast<double>(band.n) * static_cast<double>(shifts.size()));
    }

    [[noreturn]] static void usage(const std::string &message)
    {
        std::fprintf(stderr,
                     "benchmark_count: %s\nusage: benchmark_count [--n N] [--h H] [--shifts S] [--repeat R]\n",
                     message.c_str());
        std::exit(2);
    }

public:
    CountBenchmark() = delete;

    static int run(int argc, char **argv)
    {
        Index n = kDefaultRows;
        int h = kDefaultHalfBandwidth;
        Index shiftCount = kDefaultShifts;
        int repeat = kDefaultRepeat;
        for (int k = 1; k < argc; ++k)
        {
            const std::string option = argv[k];
            if (k + 1 >= argc)
            {
                usage("missing value of " + option);
            }
            const long long value = std::atoll(argv[++k]);
            if (option == "--n")
            {
                n = value;
            }
            else if (option == "--h")
            {
                h = static_cast<int>(value);
            }
            else if (option == "--shifts")
            {
                shiftCount = value;
            }
            else if (option == "--repeat")
            {
                repeat = static_cast<int>(value);
            }
            else
            {
                usage("unknown option " + option);
            }
        }
        if (n < 1 || shiftCount < 1 || repeat < 1)
        {
            usage("--n, --shifts and --repeat must be at least 1");
        }
        if (!BandDispatch::isSupported(h))
        {
            usage("--h must be a supported half-bandwidth (2, 3, 4, 6, 8, 12, 16, 24, 32)");
        }

        // T, zero-padded (Band), and the shifts.
        const auto size = static_cast<std::size_t>(n);
        std::vector<double> d(size);
        std::vector<std::vector<double>> o(static_cast<std::size_t>(h), std::vector<double>(size, 0.0));
        for (Index i = 0; i < n; ++i)
        {
            d[static_cast<std::size_t>(i)] = TestMatrix::element(kSeed, i, i);
            for (int k = 1; k <= h && i + k < n; ++k)
            {
                o[static_cast<std::size_t>(k - 1)][static_cast<std::size_t>(i)] = TestMatrix::element(kSeed, i + k, i);
            }
        }
        Band band;
        band.n = n;
        band.h = h;
        band.d = d.data();
        for (int k = 0; k < h; ++k)
        {
            band.o[static_cast<std::size_t>(k)] = o[static_cast<std::size_t>(k)].data();
        }
        const double range = kShiftRange * std::sqrt((2.0 * h + 1.0) / kShiftWidth);
        std::vector<double> shifts(static_cast<std::size_t>(shiftCount));
        for (Index s = 0; s < shiftCount; ++s)
        {
            shifts[static_cast<std::size_t>(s)] = range * TestMatrix::element(kSeed + 1, s, n + s);
        }

        // The fastest of the measurements.
        double fastest = std::numeric_limits<double>::infinity();
        std::vector<Index> below(shifts.size());
        for (int round = 0; round < repeat; ++round)
        {
            fastest = std::min(fastest, measure(band, shifts, below));
        }
        long long sum = 0;
        for (const Index b : below)
        {
            sum += static_cast<long long>(b);
        }

        std::printf("n = %lld, h = %d, %lld shifts, fastest of %d measurements:\n", static_cast<long long>(n), h,
                    static_cast<long long>(shiftCount), repeat);
        std::printf("  count  %7.2f ns per row and shift\n", fastest);
        std::printf("  eigenvalues below the shifts, summed: %lld\n", sum);
        std::printf("RESULT n=%lld h=%d shifts=%lld ns=%.3f below=%lld\n", static_cast<long long>(n), h,
                    static_cast<long long>(shiftCount), fastest, sum);
        return 0;
    }
};

}  // namespace EigenExa::Benchmarks

int main(int argc, char **argv)
{
    return EigenExa::Benchmarks::CountBenchmark::run(argc, argv);
}
