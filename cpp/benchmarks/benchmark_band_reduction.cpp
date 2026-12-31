/**
 * @file benchmark_band_reduction.cpp
 * @brief The reduction stage alone (PentadiagonalReduction) to the band of
 *        half-bandwidth h, for one or more h on the test matrix: time,
 *        its parts, and rates (N6b3c). PentaSolver reduces to h = 2 until
 *        N6b4 gives it the option; benchmark_solver times the whole solve.
 *
 * Usage (under mpiexec):
 *   benchmark_band_reduction [--n N] [--h H,H,...] [--mf M] [--chunk C] [--tile RxC] [--order C|R] [--repeat R]
 *                            [--seed S]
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
 */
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
                         "[--mf M] [--chunk C] [--tile RxC] [--order C|R] [--repeat R] [--seed S]\n",
                         message.c_str());
        }
        MPI_Finalize();
        std::exit(2);
    }

    /// One reduction of the test matrix to half-bandwidth @p h.
    static Measurement reduceOnce(const ProcessGrid &grid, Index n, Index h, Index blockSize, Index chunk,
                                  Index tileRows, Index tileColumns, std::uint64_t seed)
    {
        const LocalLayout layout(n, grid.rows(), grid.cols(), grid.myRow(), grid.myCol(), kLayoutBlockSize);
        const Index ld = layout.ld();
        std::vector<double> a = TestMatrix::local(n, seed, layout, ld);
        const Index lde = Math::roundUp(n, 4);
        std::vector<double> d(static_cast<std::size_t>(n));
        std::vector<double> e(static_cast<std::size_t>(h * lde));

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
            else
            {
                usage("unknown option " + option, rank);
            }
        }
        if (n < 1 || blockSize < 1 || repeat < 1 || heights.empty() || tileRows < 1 || tileColumns < 1)
        {
            usage("--n, --mf, --repeat and both --tile sizes must be at least 1, --h not empty", rank);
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
            for (const Index h : heights)
            {
                Measurement fastest;
                for (int round = 0; round < repeat; ++round)
                {
                    const Measurement measurement =
                        reduceOnce(grid, n, h, blockSize, chunkRows, tileRows, tileColumns, seed);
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
            }
            if (rank == 0)
            {
                for (const std::string &line : results)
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
