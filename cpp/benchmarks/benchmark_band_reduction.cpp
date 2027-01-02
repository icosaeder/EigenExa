/**
 * @file benchmark_band_reduction.cpp
 * @brief The reduction stage alone (PentadiagonalReduction) to the band of
 *        half-bandwidth h, for one or more h on the test matrix: time,
 *        its parts, and rates (N6b3c). PentaSolver reduces to h = 2 until
 *        N6b4 gives it the option; benchmark_solver times the whole solve.
 *
 * Usage (under mpiexec):
 *   benchmark_band_reduction [--n N] [--h H,H,...] [--mf M] [--chunk C] [--tile RxC] [--order C|R] [--repeat R]
 *                            [--seed S] [--count-shifts S] [--dump-band PATH]
 *
 *   --n       matrix size; default 4000
 *   --h       half-bandwidths, 1 .. 64; default 2
 *   --mf      the reduction block size before its rounding up to a multiple of
 *             h; default PentaSolver::Options's (96)
 *   --chunk   the multiply's rows per chunk, 160, 80, 40 or 20 for every h;
 *             default 0: the reduction's choice for each h
 *             (PentadiagonalReduction::chunkRows)
 *   --tile    the trailing update's blocks, local rows x columns, e.g. 256x128;
 *             default the reduction's (kTrailingRowBlock x
 *             kTrailingColumnBlock, N6c4)
 *   --order   process grid order; default C
 *   --repeat  timed reductions per h (A is refilled before each), the fastest
 *             is reported; default 3
 *   --seed    test matrix (support/TestMatrix.hpp); default 1
 *   --count-shifts  after the reductions of each h, time BI2's count
 *             (BandDispatch::count in double, N6d1) at S shifts across the
 *             spectrum of the reduced band T and of a random band of the
 *             same n and h (entries uniform in [-1, 1)), for the h BI2
 *             supports (BandDispatch::isSupported); default 0: not
 *   --dump-band  rank 0 writes T of each h (the last repeat's) to
 *             PATH.h<h> for retraction_count --band (N6d1): "EXABAND1",
 *             n and h as int64, the diagonal, then the h superdiagonals,
 *             part k holding T(i, i + k + 1) at i (zero for i >= n - k - 1),
 *             all as native doubles
 *
 * Each reduction runs between barriers; its time and its parts
 * (PentaSolver::ReductionTimings: multiply, trailing, panel, communication)
 * are the maximum over the processes, in the fastest repeat.
 *
 * Output: one line per h, then a summary per h
 *   RESULT n=4000 p=4 grid=2x2 threads=2 h=8 mf=96 chunk=160 tile=256x128 time=... red_multiply=...
 *          red_trailing=... red_panel=... red_comm=... red_gflops=... red_multiply_gbs=...
 *          red_trailing_gflops=... dependent=...
 * mf: the block size used (rounded up to a multiple of h, at most n);
 * chunk: the multiply's rows per chunk for this h. red_gflops = (4/3) n^3 /
 * time (the leading term for every h); red_multiply_gbs = 4 n^3 / (3 h)
 * bytes / red_multiply: the upper triangle of the remaining matrix read
 * once per tuple of h columns (2/3 n^3 at h = 2, as benchmark_solver's);
 * red_trailing_gflops = (2/3) n^3 / red_trailing: the rank-2 mf updates of
 * the upper triangle (for every h; the blocks' elements below the diagonal
 * not counted);
 * dependent: the columns without a reflector whose part was not zero (C12).
 *
 * The count (--count-shifts): the shifts lie at (j + 1/2) / S of the band's
 * spectrum [lambda_min, lambda_max] (its ends by bisection with the count
 * from Gershgorin's interval). After one untimed pass, "alone": rank 0's
 * first thread counts the S shifts while every other process waits in a
 * barrier; "all": every thread of every process counts the S shifts at once
 * (the load of BI2's bisection); both in ns per row and count, the latter
 * the slowest thread's. One line per h and band, then
 *   COUNT n=20000 h=8 band=reduced shifts=16 p=4 threads=2 arch=... contract=1 alone_ns=... all_ns=...
 */
#include "BandKernels.hpp"
#include "BuildDetails.hpp"
#include "CommandLine.hpp"
#include "EigenExa/LocalLayout.hpp"
#include "EigenExa/PentaSolver.hpp"
#include "Math.hpp"
#include "PentadiagonalReduction.hpp"
#include "ProcessGrid.hpp"
#include "TestMatrix.hpp"

#include <mpi.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace EigenExa::Benchmarks
{

using Testing::CommandLine;
using Testing::TestMatrix;

/// The benchmark (static members only).
class BandReductionBenchmark
{
private:
    static constexpr Index kDefaultSize = 4000;
    /// The layout's block size (PentaSolver's default back-transformation block, which sets A's ld).
    static constexpr Index kLayoutBlockSize = 128;
    static constexpr int kDefaultRepeat = 3;
    static constexpr std::uint64_t kDefaultSeed = 1;
    /// Bisection steps to the ends of the spectrum for the count's shifts (--count-shifts).
    static constexpr int kBoundarySteps = 60;

    /// One reduction's measurements (each the maximum over the processes).
    struct Measurement
    {
        double time = std::numeric_limits<double>::infinity();
        PentaSolver::ReductionTimings parts;
        Index dependent = 0;
    };

    [[noreturn]] static void usage(const std::string &message, int rank)
    {
        if (rank == 0)
        {
            std::fprintf(stderr,
                         "benchmark_band_reduction: %s\nusage: benchmark_band_reduction [--n N] [--h H,H,...] "
                         "[--mf M] [--chunk C] [--tile RxC] [--order C|R] [--repeat R] [--seed S] "
                         "[--count-shifts S] [--dump-band PATH]\n",
                         message.c_str());
        }
        MPI_Finalize();
        std::exit(2);
    }

    /// One reduction of the test matrix to half-bandwidth @p h; T in @p d and @p e (at lde = n rounded up to 4).
    static Measurement reduceOnce(const ProcessGrid &grid, Index n, Index h, Index blockSize, Index chunk,
                                  Index tileRows, Index tileColumns, std::uint64_t seed, std::vector<double> &d,
                                  std::vector<double> &e)
    {
        const LocalLayout layout(n, grid.rows(), grid.cols(), grid.myRow(), grid.myCol(), kLayoutBlockSize);
        const Index ld = layout.ld();
        std::vector<double> a = TestMatrix::local(n, seed, layout, ld);
        const Index lde = Math::roundUp(n, 4);
        d.assign(static_cast<std::size_t>(n), 0.0);
        e.assign(static_cast<std::size_t>(h * lde), 0.0);

        PentadiagonalReduction reduction(grid, n, blockSize, h, true, chunk, tileRows, tileColumns);
        MPI_Barrier(grid.comm());
        const double start = MPI_Wtime();
        reduction.reduce(a.data(), ld, d.data(), e.data(), lde);
        MPI_Barrier(grid.comm());
        const double stop = MPI_Wtime();

        const PentaSolver::ReductionTimings &parts = reduction.timings();
        double values[5] = {stop - start, parts.multiply, parts.trailing, parts.panel, parts.communication};
        MPI_Allreduce(MPI_IN_PLACE, values, 5, MPI_DOUBLE, MPI_MAX, grid.comm());
        Measurement measurement;
        measurement.time = values[0];
        measurement.parts = {values[1], values[2], values[3], values[4]};
        measurement.dependent = reduction.dependentColumns();
        return measurement;
    }

    /// A band owned: the diagonal and the h superdiagonals, part k holding T(i, i + k + 1) at i (zero at the end).
    struct OwnedBand
    {
        Index n = 0;
        Index h = 0;
        std::vector<double> d;
        std::vector<double> o;  // part k at k n

        Band view() const
        {
            Band band;
            band.n = n;
            band.h = static_cast<int>(h);
            band.d = d.data();
            for (Index k = 0; k < h; ++k)
            {
                band.o[static_cast<std::size_t>(k)] = &o[static_cast<std::size_t>(k * n)];
            }
            return band;
        }
    };

    /// T from the reduction's d and e (as PentaSolver gives it to BI2).
    static OwnedBand reducedBand(Index n, Index h, const std::vector<double> &d, const std::vector<double> &e)
    {
        const Index lde = Math::roundUp(n, 4);
        OwnedBand band{.n = n, .h = h, .d = d, .o = std::vector<double>(static_cast<std::size_t>(h * n), 0.0)};
        for (Index k = 0; k < h; ++k)
        {
            for (Index i = 0; i + k + 1 < n; ++i)
            {
                band.o[static_cast<std::size_t>(k * n + i)] = e[static_cast<std::size_t>(k * lde + i + k + 1)];
            }
        }
        return band;
    }

    /// A random band of the same n and h: entries uniform in [-1, 1) (TestMatrix::value), zero beyond the end.
    static OwnedBand randomBand(Index n, Index h, std::uint64_t seed)
    {
        OwnedBand band{.n = n,
                       .h = h,
                       .d = std::vector<double>(static_cast<std::size_t>(n)),
                       .o = std::vector<double>(static_cast<std::size_t>(h * n), 0.0)};
        for (Index i = 0; i < n; ++i)
        {
            band.d[static_cast<std::size_t>(i)] = TestMatrix::value(seed, static_cast<std::uint64_t>(i), 0);
            for (Index k = 0; k < h && i + k + 1 < n; ++k)
            {
                band.o[static_cast<std::size_t>(k * n + i)] =
                    TestMatrix::value(seed, static_cast<std::uint64_t>(i), static_cast<std::uint64_t>(k + 1));
            }
        }
        return band;
    }

    /// Writes @p band to @p path (the format of --dump-band).
    static void writeBand(const OwnedBand &band, const std::string &path)
    {
        std::FILE *file = std::fopen(path.c_str(), "wb");
        if (file == nullptr)
        {
            std::fprintf(stderr, "benchmark_band_reduction: cannot write %s\n", path.c_str());
            return;
        }
        const std::int64_t header[2] = {band.n, band.h};
        std::fwrite("EXABAND1", 1, 8, file);
        std::fwrite(header, sizeof(std::int64_t), 2, file);
        std::fwrite(band.d.data(), sizeof(double), band.d.size(), file);
        std::fwrite(band.o.data(), sizeof(double), band.o.size(), file);
        std::fclose(file);
        std::printf("wrote %s\n", path.c_str());
    }

    /// Gershgorin's interval of @p band.
    static std::pair<double, double> gershgorin(const OwnedBand &band)
    {
        double low = std::numeric_limits<double>::infinity();
        double high = -low;
        for (Index i = 0; i < band.n; ++i)
        {
            double radius = 0.0;
            for (Index k = 0; k < band.h; ++k)
            {
                radius += std::abs(band.o[static_cast<std::size_t>(k * band.n + i)]);
                if (i >= k + 1)
                {
                    radius += std::abs(band.o[static_cast<std::size_t>(k * band.n + i - k - 1)]);
                }
            }
            low = std::min(low, band.d[static_cast<std::size_t>(i)] - radius);
            high = std::max(high, band.d[static_cast<std::size_t>(i)] + radius);
        }
        return {low, high};
    }

    /// The point in [low, high] where the count passes @p target (the first x with count(x) > target), by bisection.
    static double countBoundary(const Band &band, double low, double high, Index target)
    {
        for (int step = 0; step < kBoundarySteps; ++step)
        {
            const double middle = low + 0.5 * (high - low);
            if (BandDispatch::count<double>(band, middle) > target)
            {
                high = middle;
            }
            else
            {
                low = middle;
            }
        }
        return high;
    }

    /// The count's time on @p band at @p shifts shifts (see the file comment); rank 0 prints a line and returns COUNT.
    static std::string timeCount(const ProcessGrid &grid, const OwnedBand &owned, Index shifts, const char *name)
    {
        const Band band = owned.view();
        const auto [low, high] = gershgorin(owned);
        const double lambdaMin = countBoundary(band, low, high, 0);
        const double lambdaMax = countBoundary(band, low, high, owned.n - 1);
        std::vector<double> xs(static_cast<std::size_t>(shifts));
        for (Index j = 0; j < shifts; ++j)
        {
            xs[static_cast<std::size_t>(j)] =
                lambdaMin + (static_cast<double>(j) + 0.5) / static_cast<double>(shifts) * (lambdaMax - lambdaMin);
        }
        const auto countAll = [&]() {
            Index sum = 0;
            for (const double x : xs)
            {
                sum += BandDispatch::count<double>(band, x);
            }
            return sum;
        };
        const double rowCounts = static_cast<double>(owned.n) * static_cast<double>(shifts);

        // Alone: rank 0, one thread (after one untimed pass, so that the band is in the caches as in BI2's
        // bisection).
        Index aloneSum = countAll();
        MPI_Barrier(grid.comm());
        double alone = 0.0;
        if (grid.rank() == 0)
        {
            const double start = MPI_Wtime();
            aloneSum = countAll();
            alone = MPI_Wtime() - start;
        }
        MPI_Barrier(grid.comm());

        // All: every thread of every process.
        Index mismatches = 0;
        const double start = MPI_Wtime();
#pragma omp parallel reduction(+ : mismatches)
        {
            const Index sum = countAll();
            mismatches += grid.rank() == 0 && sum != aloneSum ? 1 : 0;
        }
        double all = MPI_Wtime() - start;
        MPI_Allreduce(MPI_IN_PLACE, &all, 1, MPI_DOUBLE, MPI_MAX, grid.comm());

        char line[512];
        std::snprintf(line, sizeof(line),
                      "COUNT n=%lld h=%lld band=%s shifts=%lld p=%d threads=%d arch=%s contract=%d alone_ns=%.2f "
                      "all_ns=%.2f",
                      static_cast<long long>(owned.n), static_cast<long long>(owned.h), name,
                      static_cast<long long>(shifts), grid.size(), omp_get_max_threads(), EIGENEXA_ARCH_NAME,
                      EIGENEXA_FP_CONTRACT_ENABLED, alone / rowCounts * 1e9, all / rowCounts * 1e9);
        if (grid.rank() == 0)
        {
            std::printf("count h = %2lld, %s band (spectrum [%.6g, %.6g]): alone %.2f ns per row, all %d x %d "
                        "threads %.2f ns per row%s\n",
                        static_cast<long long>(owned.h), name, lambdaMin, lambdaMax, alone / rowCounts * 1e9,
                        grid.size(), omp_get_max_threads(), all / rowCounts * 1e9,
                        mismatches == 0 ? "" : " (COUNTS DIFFER between the threads)");
            std::fflush(stdout);
        }
        return line;
    }

public:
    BandReductionBenchmark() = delete;

    static int run(int argc, char **argv)
    {
        int provided = MPI_THREAD_SINGLE;
        MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
        int rank = 0;
        int processes = 1;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &processes);

        Index n = kDefaultSize;
        std::vector<Index> heights = {2};
        Index blockSize = PentaSolver::Options{}.reductionBlockSize;
        Index chunkRows = 0;
        Index tileRows = PentadiagonalReduction::kTrailingRowBlock;
        Index tileColumns = PentadiagonalReduction::kTrailingColumnBlock;
        GridOrder order = GridOrder::ColumnMajor;
        int repeat = kDefaultRepeat;
        std::uint64_t seed = kDefaultSeed;
        Index countShifts = 0;
        std::string dumpBand;
        for (int k = 1; k < argc; ++k)
        {
            const std::string option = argv[k];
            if (k + 1 >= argc)
            {
                usage("missing value of " + option, rank);
            }
            const std::string value = argv[++k];
            if (option == "--n")
            {
                n = std::atoll(value.c_str());
            }
            else if (option == "--h")
            {
                heights.clear();
                for (const std::string &item : CommandLine::splitList(value))
                {
                    heights.push_back(std::atoll(item.c_str()));
                }
            }
            else if (option == "--mf")
            {
                blockSize = std::atoll(value.c_str());
            }
            else if (option == "--chunk")
            {
                chunkRows = std::atoll(value.c_str());
            }
            else if (option == "--tile")
            {
                const std::size_t times = value.find('x');
                if (times == std::string::npos)
                {
                    usage("--tile must be RxC, e.g. 256x128", rank);
                }
                tileRows = std::atoll(value.substr(0, times).c_str());
                tileColumns = std::atoll(value.substr(times + 1).c_str());
            }
            else if (option == "--order")
            {
                order = ProcessGrid::orderFromLetter(value.empty() ? 'C' : value[0]);
            }
            else if (option == "--repeat")
            {
                repeat = std::atoi(value.c_str());
            }
            else if (option == "--seed")
            {
                seed = static_cast<std::uint64_t>(std::atoll(value.c_str()));
            }
            else if (option == "--count-shifts")
            {
                countShifts = std::atoll(value.c_str());
            }
            else if (option == "--dump-band")
            {
                dumpBand = value;
            }
            else
            {
                usage("unknown option " + option, rank);
            }
        }
        if (n < 1 || blockSize < 1 || repeat < 1 || heights.empty() || tileRows < 1 || tileColumns < 1 ||
            countShifts < 0)
        {
            usage("--n, --mf, --repeat and both --tile sizes must be at least 1, --count-shifts at least 0, --h not "
                  "empty",
                  rank);
        }
        for (const Index h : heights)
        {
            if (h < 1 || h > PentadiagonalReduction::kMaxHalfBandwidth)
            {
                usage("--h must be 1 .. " + std::to_string(PentadiagonalReduction::kMaxHalfBandwidth), rank);
            }
        }

        {
            // The grid (its communicators) before MPI_Finalize.
            const ProcessGrid grid(MPI_COMM_WORLD, order);
            const int threads = omp_get_max_threads();
            const double cube = static_cast<double>(n) * static_cast<double>(n) * static_cast<double>(n);
            std::vector<std::string> results;
            std::vector<std::string> countResults;
            for (const Index h : heights)
            {
                Measurement fastest;
                std::vector<double> d;
                std::vector<double> e;
                for (int round = 0; round < repeat; ++round)
                {
                    const Measurement measurement =
                        reduceOnce(grid, n, h, blockSize, chunkRows, tileRows, tileColumns, seed, d, e);
                    if (measurement.time < fastest.time)
                    {
                        fastest = measurement;
                    }
                }
                const Index used = PentadiagonalReduction::panelColumns(n, blockSize, h);
                const Index chunk = chunkRows > 0 ? chunkRows : PentadiagonalReduction::chunkRows(h);
                const double gflops = 4.0 / 3.0 * cube / fastest.time / 1e9;
                const double multiplyBytes = 4.0 * cube / (3.0 * static_cast<double>(h));
                const double multiplyRate =
                    fastest.parts.multiply > 0.0 ? multiplyBytes / fastest.parts.multiply / 1e9 : 0.0;
                const double trailingRate =
                    fastest.parts.trailing > 0.0 ? 2.0 / 3.0 * cube / fastest.parts.trailing / 1e9 : 0.0;
                char line[512];
                std::snprintf(line, sizeof(line),
                              "RESULT n=%lld p=%d grid=%dx%d threads=%d h=%lld mf=%lld chunk=%lld tile=%lldx%lld "
                              "time=%.6f red_multiply=%.6f red_trailing=%.6f red_panel=%.6f red_comm=%.6f "
                              "red_gflops=%.3f red_multiply_gbs=%.3f red_trailing_gflops=%.3f dependent=%lld",
                              static_cast<long long>(n), processes, grid.rows(), grid.cols(), threads,
                              static_cast<long long>(h), static_cast<long long>(used), static_cast<long long>(chunk),
                              static_cast<long long>(tileRows), static_cast<long long>(tileColumns), fastest.time,
                              fastest.parts.multiply, fastest.parts.trailing, fastest.parts.panel,
                              fastest.parts.communication, gflops, multiplyRate, trailingRate,
                              static_cast<long long>(fastest.dependent));
                results.emplace_back(line);
                if (rank == 0)
                {
                    std::printf("h = %2lld: %.3f s (multiply %.3f, trailing %.3f, panel %.3f, communication %.3f), "
                                "%.2f GFLOP/s, multiply %.2f GB/s, trailing %.2f GFLOP/s\n",
                                static_cast<long long>(h), fastest.time, fastest.parts.multiply, fastest.parts.trailing,
                                fastest.parts.panel, fastest.parts.communication, gflops, multiplyRate, trailingRate);
                    std::fflush(stdout);
                }
                if (countShifts > 0 || !dumpBand.empty())
                {
                    const OwnedBand reduced = reducedBand(n, h, d, e);
                    if (rank == 0 && !dumpBand.empty())
                    {
                        writeBand(reduced, dumpBand + ".h" + std::to_string(h));
                    }
                    if (countShifts > 0 && !BandDispatch::isSupported(static_cast<int>(h)))
                    {
                        if (rank == 0)
                        {
                            std::printf("count h = %2lld: not one of BI2's half-bandwidths, not timed\n",
                                        static_cast<long long>(h));
                        }
                    }
                    else if (countShifts > 0)
                    {
                        countResults.push_back(timeCount(grid, reduced, countShifts, "reduced"));
                        countResults.push_back(timeCount(grid, randomBand(n, h, seed), countShifts, "random"));
                    }
                }
            }
            if (rank == 0)
            {
                for (const std::string &line : results)
                {
                    std::printf("%s\n", line.c_str());
                }
                for (const std::string &line : countResults)
                {
                    std::printf("%s\n", line.c_str());
                }
            }
        }
        MPI_Finalize();
        return 0;
    }
};

}  // namespace EigenExa::Benchmarks

int main(int argc, char **argv)
{
    return EigenExa::Benchmarks::BandReductionBenchmark::run(argc, argv);
}
