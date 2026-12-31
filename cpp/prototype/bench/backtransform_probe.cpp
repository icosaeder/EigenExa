// Step N6c4 (optimisation.md, N6c): the back-transformation's two BLAS passes
// per block of reflectors, with other tiles, as a probe. Not part of the
// library.
//
// BackTransformation::applyBlock applies a block of k reflectors V (local
// rows x k, k = m_backward, default 128) to the local part of Z (rows x cols)
// in two passes over Z, between them the sum of W over the grid column:
//   W := V^T Z   dgemm("T", "N", k, C, rows) on tiles of C = kWTileColumns
//                (64) columns of Z, dealt to the threads in contiguous ranges
//                (schedule(static)); each tile reads all of V;
//   Z := Z + V W dgemm("N", "N", R, C, k) on tiles of R x C =
//                kUpdateTileRows x kUpdateTileColumns (128 x 48), the row
//                tiles fastest, dealt likewise.
// The traffic per block, without caches: Z is read by the first pass and read
// and written by the second (rows cols, 3 times); V is read once per tile of
// the first pass (k / 64 = 2 times Z's reading at k = 128) and, with the row
// tiles fastest, once per column strip of the second (k / (2 x 48) = 1.33
// times Z's reading and writing); with the column tiles fastest the second
// pass instead streams W once per row strip (k / (2 R)).
//
// The model: every process holds Z, m x m (rows = cols = m, as the last blocks
// of the back-transformation, whose rows grow from few to all), leading
// dimension as the library's layout (m rounded up to 8, plus 8); V, m x k, its
// leading dimension the smallest odd multiple of 32 >= that (the first step
// of the library's CachePadding); W, k x m (leading dimension k). All
// processes work at the same time, so that they share the memory bus as in
// the solver; the time is the slowest process's. The S tiles, V := V S^-1 and
// the communication are left out (their cost does not depend on these tiles).
//
// The variants:
//   --w-tiles      columns of Z per tile of the first pass, a list; 0: one
//                  tile per thread (cols / threads columns). The first is the
//                  base of the "speed-up" column (default: 64, the library's)
//   --update-tiles tiles of the second pass, RxC (row tiles fastest, as the
//                  library) or RxCc (column tiles fastest), a list; the first
//                  is the base (default: 128x48, the library's)
// Reported per (m, pass, variant): the tiles per block, seconds per block,
// GFLOP/s of all processes (2 k rows cols flops per pass) and per process,
// the speed-up over the first variant of the pass, and, at the first size,
// the largest difference to the library's tiles (64, 128x48).
//
// Build (from this directory; BLAS with 32-bit integers, single-threaded
// inside the OpenMP threads, as the library's calls):
//   mpiicpx -std=c++20 -O3 -xHost -qopenmp -qmkl=sequential -o backtransform_probe backtransform_probe.cpp
//   mpicxx -std=c++20 -O3 -march=native -fopenmp -o backtransform_probe backtransform_probe.cpp -lopenblas
// Run (pinned as the solver; options: --sizes 10000,12500,15000 --block 128 --repeats 4 --w-tiles ...
//  --update-tiles ...):
//   I_MPI_PIN_CELL=core KMP_AFFINITY=compact,0,1 OMP_NUM_THREADS=2 mpiexec -n 4 ./backtransform_probe

#include <mpi.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

extern "C" void dgemm_(const char *transa, const char *transb, const int *m, const int *n, const int *k,
                       const double *alpha, const double *a, const int *lda, const double *b, const int *ldb,
                       const double *beta, double *c, const int *ldc, std::size_t, std::size_t);

namespace BacktransformProbe
{

using Index = std::int64_t;

/// The process's arrays: Z (rows x cols at ldz), V (rows x k at ldv), W (k x cols at k).
struct Arrays
{
    Index rows = 0;
    Index cols = 0;
    Index k = 0;
    Index ldz = 0;
    Index ldv = 0;
    double *z = nullptr;
    const double *v = nullptr;
    double *w = nullptr;
};

/// A tiling of the second pass: R x C, the row tiles fastest or not.
struct UpdateTiles
{
    Index rows = 128;
    Index cols = 48;
    bool rowsFastest = true;
};

Index ceilDiv(Index a, Index b) { return (a + b - 1) / b; }

/// The first pass, W := V^T Z, on tiles of @p tileColumns columns of Z (0: one per thread).
Index productPass(const Arrays &x, Index tileColumns)
{
    const Index columns = tileColumns > 0 ? tileColumns : ceilDiv(x.cols, omp_get_max_threads());
    const Index tiles = ceilDiv(x.cols, columns);
    const int k = static_cast<int>(x.k);
    const int rows = static_cast<int>(x.rows);
    const int ldv = static_cast<int>(x.ldv);
    const int ldz = static_cast<int>(x.ldz);
    const double one = 1.0;
    const double zero = 0.0;
#pragma omp parallel for schedule(static)
    for (Index t = 0; t < tiles; ++t)
    {
        const Index c0 = t * columns;
        const int n = static_cast<int>(std::min(columns, x.cols - c0));
        dgemm_("T", "N", &k, &n, &rows, &one, x.v, &ldv, &x.z[c0 * x.ldz], &ldz, &zero, &x.w[c0 * x.k], &k, 1, 1);
    }
    return tiles;
}

/// The second pass, Z := Z + V W, on @p tiling.
Index updatePass(const Arrays &x, const UpdateTiles &tiling)
{
    const Index rowTiles = ceilDiv(x.rows, tiling.rows);
    const Index colTiles = ceilDiv(x.cols, tiling.cols);
    const Index tiles = rowTiles * colTiles;
    const int k = static_cast<int>(x.k);
    const int ldv = static_cast<int>(x.ldv);
    const int ldz = static_cast<int>(x.ldz);
    const double one = 1.0;
#pragma omp parallel for schedule(static)
    for (Index t = 0; t < tiles; ++t)
    {
        const Index r0 = (tiling.rowsFastest ? t % rowTiles : t / colTiles) * tiling.rows;
        const Index c0 = (tiling.rowsFastest ? t / rowTiles : t % colTiles) * tiling.cols;
        const int m = static_cast<int>(std::min(tiling.rows, x.rows - r0));
        const int n = static_cast<int>(std::min(tiling.cols, x.cols - c0));
        dgemm_("N", "N", &m, &n, &k, &one, &x.v[r0], &ldv, &x.w[c0 * x.k], &k, &one, &x.z[r0 + c0 * x.ldz], &ldz,
               1, 1);
    }
    return tiles;
}

std::vector<std::string> parseWords(const std::string &text)
{
    std::vector<std::string> words;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ','))
    {
        words.push_back(item);
    }
    return words;
}

std::vector<Index> parseList(const std::string &text)
{
    std::vector<Index> values;
    for (const std::string &word : parseWords(text))
    {
        values.push_back(std::atoll(word.c_str()));
    }
    return values;
}

UpdateTiles parseTiles(const std::string &text)
{
    UpdateTiles tiling;
    const std::size_t times = text.find('x');
    tiling.rows = std::atoll(text.substr(0, times).c_str());
    tiling.cols = times == std::string::npos ? tiling.rows : std::atoll(text.substr(times + 1).c_str());
    tiling.rowsFastest = text.empty() || text.back() != 'c';
    return tiling;
}

/// The largest difference between @p a and @p b over the rows x cols at ld, the largest over the processes.
double maxDifference(const double *a, const double *b, Index rows, Index cols, Index ld)
{
    double difference = 0.0;
    for (Index c = 0; c < cols; ++c)
    {
        for (Index r = 0; r < rows; ++r)
        {
            difference = std::max(difference, std::abs(a[r + c * ld] - b[r + c * ld]));
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &difference, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return difference;
}

/// Seconds per call of @p pass (after one warm-up call), the slowest process's.
template <typename Pass>
double timePerCall(int repeats, Pass pass)
{
    pass();
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    for (int i = 0; i < repeats; ++i)
    {
        pass();
    }
    double seconds = (MPI_Wtime() - start) / repeats;
    MPI_Allreduce(MPI_IN_PLACE, &seconds, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return seconds;
}

void report(int rank, int processes, Index m, Index ldz, const char *pass, const std::string &variant, Index tiles,
            double seconds, double flops, double baseSeconds, double difference)
{
    if (rank != 0)
    {
        return;
    }
    const double total = flops * processes / seconds / 1e9;
    char diff[32] = "-";
    if (difference >= 0.0)
    {
        std::snprintf(diff, sizeof(diff), "%.1e", difference);
    }
    std::printf("%7lld %6lld %-6s %-9s %8lld %10.4f %14.1f %12.1f %9.2f %10s\n", static_cast<long long>(m),
                static_cast<long long>(ldz), pass, variant.c_str(), static_cast<long long>(tiles), seconds, total,
                total / processes, baseSeconds / seconds, diff);
    std::fflush(stdout);
}

int run(int argc, char **argv)
{
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank = 0;
    int processes = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);

    std::vector<Index> sizes = {10000, 12500, 15000};
    Index block = 128;
    int repeats = 4;
    std::vector<std::string> wTiles = {"64", "128", "256", "512", "0"};
    std::vector<std::string> updateTiles = {"128x48",  "128x96",  "128x192", "128x384", "256x96",
                                            "256x192", "128x48c", "128x96c", "256x48c"};
    for (int i = 1; i + 1 < argc; i += 2)
    {
        const std::string option = argv[i];
        const std::string value = argv[i + 1];
        if (option == "--sizes")
        {
            sizes = parseList(value);
        }
        else if (option == "--block")
        {
            block = std::atoll(value.c_str());
        }
        else if (option == "--repeats")
        {
            repeats = std::atoi(value.c_str());
        }
        else if (option == "--w-tiles")
        {
            wTiles = parseWords(value);
        }
        else if (option == "--update-tiles")
        {
            updateTiles = parseWords(value);
        }
    }
    if (rank == 0)
    {
        std::printf("backtransform_probe: %d processes of %d threads, block %lld, %d repeats per variant\n",
                    processes, omp_get_max_threads(), static_cast<long long>(block), repeats);
        std::printf("%7s %6s %-6s %-9s %8s %10s %14s %12s %9s %10s\n", "m", "ld", "pass", "variant", "tiles",
                    "s/block", "GFLOP/s (all)", "per process", "speed-up", "max diff");
    }

    bool firstSize = true;
    for (const Index m : sizes)
    {
        const Index ldz = (m + 7) / 8 * 8 + 8;
        const Index ldv = (ceilDiv(ldz, 32) | 1) * 32;  // an odd multiple of 32
        std::vector<double> z(static_cast<std::size_t>(ldz * m));
        std::vector<double> v(static_cast<std::size_t>(ldv * block));
        std::vector<double> w(static_cast<std::size_t>(block * m));
        // Deterministic contents; V small, so that the repeated updates do not grow Z much.
        for (Index c = 0; c < m; ++c)
        {
            for (Index r = 0; r < m; ++r)
            {
                z[static_cast<std::size_t>(r + c * ldz)] = 1.0 / static_cast<double>(1 + ((r * 7 + c * 13) % 97));
            }
        }
        for (Index j = 0; j < block; ++j)
        {
            for (Index r = 0; r < m; ++r)
            {
                v[static_cast<std::size_t>(r + j * ldv)] =
                    1e-4 * static_cast<double>((r * 31 + j * 17) % 101 - 50) / 50.0;
            }
        }
        Arrays x;
        x.rows = m;
        x.cols = m;
        x.k = block;
        x.ldz = ldz;
        x.ldv = ldv;
        x.z = z.data();
        x.v = v.data();
        x.w = w.data();
        const double flops = 2.0 * static_cast<double>(block) * static_cast<double>(m) * static_cast<double>(m);

        // The library's results of both passes (at the first size only), from the original Z.
        std::vector<double> referenceW;
        std::vector<double> originalZ;
        std::vector<double> referenceZ;
        if (firstSize)
        {
            productPass(x, 64);
            referenceW = w;
            originalZ = z;
            updatePass(x, UpdateTiles{});
            referenceZ = z;
            z = originalZ;
        }

        double baseSeconds = 0.0;
        for (const std::string &variant : wTiles)
        {
            const Index columns = std::atoll(variant.c_str());
            double difference = -1.0;
            if (firstSize)
            {
                productPass(x, columns);
                difference = maxDifference(w.data(), referenceW.data(), block, m, block);
            }
            Index tiles = 0;
            const double seconds = timePerCall(repeats, [&] { tiles = productPass(x, columns); });
            baseSeconds = baseSeconds == 0.0 ? seconds : baseSeconds;
            report(rank, processes, m, ldz, "W", variant, tiles, seconds, flops, baseSeconds, difference);
        }

        // The second pass from the library's W.
        productPass(x, 64);
        baseSeconds = 0.0;
        for (const std::string &variant : updateTiles)
        {
            const UpdateTiles tiling = parseTiles(variant);
            double difference = -1.0;
            if (firstSize)
            {
                std::copy(originalZ.begin(), originalZ.end(), z.begin());
                updatePass(x, tiling);
                difference = maxDifference(z.data(), referenceZ.data(), m, m, ldz);
            }
            Index tiles = 0;
            const double seconds = timePerCall(repeats, [&] { tiles = updatePass(x, tiling); });
            baseSeconds = baseSeconds == 0.0 ? seconds : baseSeconds;
            report(rank, processes, m, ldz, "update", variant, tiles, seconds, flops, baseSeconds, difference);
        }
        firstSize = false;
    }
    MPI_Finalize();
    return 0;
}

}  // namespace BacktransformProbe

int main(int argc, char **argv)
{
    return BacktransformProbe::run(argc, argv);
}
