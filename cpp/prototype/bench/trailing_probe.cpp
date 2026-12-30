// Step N6c4 (optimisation.md, N6c): why the reduction's trailing update (and
// the back-transformation's, built alike) lose their BLAS rate between local
// matrices of 12500 and 15000 (n = 25000 and 30000 on a 2 x 2 grid: 218 ->
// 162 GFLOP/s on Varuna), as a probe. Not part of the library.
//
// The model: every process holds a local upper triangle of size m (column c
// has the rows 0 .. c), leading dimension ld (as the library's: m rounded up
// to 8, plus 8), and the panel's vectors u, v in the row and in the column
// distribution (leading dimension ldv, k = --width columns each, as m_ux,
// m_vx, m_uy, m_vy). One panel's update is A := A - u_x v_y^T - v_x u_y^T on
// the whole triangle. All processes update at the same time, so that they
// share the memory bus as in the solver; the time is the slowest process's.
// The variants (--variants, a list):
//   RxC     the triangle in groups of C columns, each group's rows in blocks
//           of R, the blocks dealt to the threads round-robin; per block two
//           dgemm with k = width. 96x32 is the library's updateTrailingMatrix
//           (kTrailingRowBlock, kTrailingColumnBlock), the first variant the
//           base of the "speed-up" column
//   one     the library's blocks, one dgemm with k = 2 width on [u_x v_x]
//           and [v_y u_y] (copied once per panel, the copy timed): the block
//           read and written once instead of twice
//   column  per group of 32 columns one block over all its rows, two dgemm
// Pages (--pages, a list): "default" (no advice, as the solver's arrays),
// "4k" (madvise(MADV_NOHUGEPAGE)), "huge" (madvise(MADV_HUGEPAGE) on 2
// MiB-aligned mappings); the report gives the huge pages the process holds
// (AnonHugePages of /proc/self/smaps, the smallest over the processes).
// First run (Varuna, 2026-12-30): the pages made no difference, 256x64 tiles
// were 24 to 35 % faster than 96x32 (optimisation.md, N6c4).
// Reported per (m, pages, variant): the blocks per panel, seconds per panel,
// GFLOP/s of all processes (4 width flops per element of the triangle per
// panel) and per process, the speed-up over the first variant, and, at the
// first size, the largest difference to the library's 96x32.
//
// Build (from this directory; BLAS with 32-bit integers, single-threaded
// inside the OpenMP threads, as the library's calls):
//   mpiicpx -std=c++20 -O3 -xHost -qopenmp -qmkl=sequential -o trailing_probe trailing_probe.cpp
//   mpicxx -std=c++20 -O3 -march=native -fopenmp -o trailing_probe trailing_probe.cpp -lopenblas
// Run (pinned as the solver; options: --sizes 10000,12500,15000 --width 48 --panels 8 --pages default
//  --variants 96x32,128x64,256x64,256x128,256x256,512x128,512x256):
//   I_MPI_PIN_CELL=core KMP_AFFINITY=compact,0,1 OMP_NUM_THREADS=2 mpiexec -n 4 ./trailing_probe

#include <mpi.h>
#include <omp.h>
#include <sys/mman.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

extern "C" void dgemm_(const char *transa, const char *transb, const int *m, const int *n, const int *k,
                       const double *alpha, const double *a, const int *lda, const double *b, const int *ldb,
                       const double *beta, double *c, const int *ldc, std::size_t, std::size_t);

namespace TrailingProbe
{

using Index = std::int64_t;

/// Doubles in a mapping of their own, 2 MiB-aligned; with huge pages advised or not. Touched once (zero).
class Mapping
{
private:
    static constexpr std::size_t kHuge = std::size_t{2} << 20;
    void *m_base = nullptr;
    std::size_t m_bytes = 0;
    double *m_data = nullptr;

public:
    /// @p advice: 0 none, 1 no huge pages, 2 huge pages.
    Mapping(Index count, int advice)
    {
        const std::size_t bytes = static_cast<std::size_t>(count) * sizeof(double);
        m_bytes = bytes + kHuge;
        m_base = mmap(nullptr, m_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m_base == MAP_FAILED)
        {
            std::fprintf(stderr, "trailing_probe: mmap of %zu bytes failed\n", m_bytes);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        const auto address = reinterpret_cast<std::uintptr_t>(m_base);
        const std::uintptr_t aligned = (address + kHuge - 1) / kHuge * kHuge;
        m_data = reinterpret_cast<double *>(aligned);
        if (advice != 0)
        {
            madvise(m_data, bytes, advice == 2 ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
        }
        std::memset(m_data, 0, bytes);
    }
    ~Mapping() { munmap(m_base, m_bytes); }
    Mapping(const Mapping &) = delete;
    Mapping &operator=(const Mapping &) = delete;
    double *data() const { return m_data; }
};

/// The kB of anonymous huge pages of this process (AnonHugePages summed over /proc/self/smaps).
Index hugePagesKiB()
{
    std::ifstream smaps("/proc/self/smaps");
    std::string line;
    Index total = 0;
    while (std::getline(smaps, line))
    {
        if (line.rfind("AnonHugePages:", 0) == 0)
        {
            std::istringstream fields(line.substr(14));
            Index kib = 0;
            fields >> kib;
            total += kib;
        }
    }
    return total;
}

/// A block of the triangle: first row, rows, first column, columns.
using Block = std::array<Index, 4>;

/// The triangle (column c has the rows 0 .. c) in groups of groupColumns columns, each group's rows in blocks of
/// blockRows (all of them for blockRows = 0); the blocks' columns start at the group's first column that the
/// block's first row reaches, as the library's.
std::vector<Block> blocksOf(Index m, Index groupColumns, Index blockRows)
{
    std::vector<Block> blocks;
    for (Index c0 = 0; c0 < m; c0 += groupColumns)
    {
        const Index c1 = std::min(c0 + groupColumns, m);
        const Index rowEnd = c1;  // the rows <= the group's last column
        const Index step = blockRows > 0 ? blockRows : rowEnd;
        for (Index r0 = 0; r0 < rowEnd; r0 += step)
        {
            const Index r1 = std::min(r0 + step, rowEnd);
            const Index first = std::max(c0, r0);
            if (first < c1)
            {
                blocks.push_back({r0, r1 - r0, first, c1 - first});
            }
        }
    }
    return blocks;
}

/// The panel's vectors: u_x, v_x (rows), v_y, u_y (columns), k columns each at ldv; and their concatenations.
struct Vectors
{
    Index ldv = 0;
    Index width = 0;
    const double *ux = nullptr;
    const double *vx = nullptr;
    const double *uy = nullptr;
    const double *vy = nullptr;
    double *left = nullptr;   // [u_x v_x], 2 width columns
    double *right = nullptr;  // [v_y u_y]
};

/// One panel's update in @p variant ("lib", "one", "tile", "column") on the triangle at @p a.
void update(const std::string &variant, const std::vector<Block> &blocks, double *a, Index lda, const Vectors &x)
{
    const int k = static_cast<int>(x.width);
    const int k2 = static_cast<int>(2 * x.width);
    const int ldaInt = static_cast<int>(lda);
    const int ldv = static_cast<int>(x.ldv);
    const double one = 1.0;
    const double minusOne = -1.0;
    const bool single = variant == "one";
    if (single)
    {
        const std::size_t columnBytes = static_cast<std::size_t>(x.ldv) * sizeof(double);
        for (Index j = 0; j < x.width; ++j)
        {
            std::memcpy(&x.left[j * x.ldv], &x.ux[j * x.ldv], columnBytes);
            std::memcpy(&x.left[(x.width + j) * x.ldv], &x.vx[j * x.ldv], columnBytes);
            std::memcpy(&x.right[j * x.ldv], &x.vy[j * x.ldv], columnBytes);
            std::memcpy(&x.right[(x.width + j) * x.ldv], &x.uy[j * x.ldv], columnBytes);
        }
    }
    const Index count = static_cast<Index>(blocks.size());
#pragma omp parallel for schedule(static, 1)
    for (Index b = 0; b < count; ++b)
    {
        const auto [r0, rows, c0, cols] = blocks[static_cast<std::size_t>(b)];
        const int m = static_cast<int>(rows);
        const int n = static_cast<int>(cols);
        double *block = &a[r0 + c0 * lda];
        if (single)
        {
            dgemm_("N", "T", &m, &n, &k2, &minusOne, &x.left[r0], &ldv, &x.right[c0], &ldv, &one, block, &ldaInt, 1,
                   1);
        }
        else
        {
            dgemm_("N", "T", &m, &n, &k, &minusOne, &x.ux[r0], &ldv, &x.vy[c0], &ldv, &one, block, &ldaInt, 1, 1);
            dgemm_("N", "T", &m, &n, &k, &minusOne, &x.vx[r0], &ldv, &x.uy[c0], &ldv, &one, block, &ldaInt, 1, 1);
        }
    }
}

std::vector<Index> parseList(const std::string &text)
{
    std::vector<Index> values;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ','))
    {
        values.push_back(std::atoll(item.c_str()));
    }
    return values;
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

int run(int argc, char **argv)
{
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank = 0;
    int processes = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);

    std::vector<Index> sizes = {10000, 12500, 15000};
    Index width = 48;
    int panels = 8;
    std::vector<std::string> pageModes = {"default"};
    std::vector<std::string> variants = {"96x32", "128x64", "256x64", "256x128", "256x256", "512x128", "512x256"};
    for (int i = 1; i + 1 < argc; i += 2)
    {
        const std::string option = argv[i];
        const std::string value = argv[i + 1];
        if (option == "--sizes")
        {
            sizes = parseList(value);
        }
        else if (option == "--width")
        {
            width = std::atoll(value.c_str());
        }
        else if (option == "--panels")
        {
            panels = std::atoi(value.c_str());
        }
        else if (option == "--pages")
        {
            pageModes = parseWords(value);
        }
        else if (option == "--variants")
        {
            variants = parseWords(value);
        }
    }
    if (rank == 0)
    {
        std::printf("trailing_probe: %d processes of %d threads, width %lld, %d panels per variant\n", processes,
                    omp_get_max_threads(), static_cast<long long>(width), panels);
        std::printf("%7s %6s %-7s %-8s %8s %10s %14s %12s %9s %10s %10s\n", "m", "ld", "pages", "variant", "blocks",
                    "s/panel", "GFLOP/s (all)", "per process", "speed-up", "huge MiB", "max diff");
    }

    bool firstSize = true;
    for (const Index m : sizes)
    {
        const Index ld = (m + 7) / 8 * 8 + 8;
        const Index ldv = ld;
        const double elements = static_cast<double>(m) * static_cast<double>(m + 1) / 2.0;
        const double flops = 4.0 * static_cast<double>(width) * elements;
        for (const std::string &pages : pageModes)
        {
            const int advice = pages == "huge" ? 2 : pages == "4k" ? 1 : 0;
            Mapping matrix(ld * m, advice);
            Mapping vectors(4 * ldv * width, advice);
            Mapping joined(4 * ldv * width, advice);
            double *a = matrix.data();
            double *v = vectors.data();
            // Deterministic contents: the triangle and the vectors (small, so that the panels do not grow A).
            for (Index c = 0; c < m; ++c)
            {
                for (Index r = 0; r <= c; ++r)
                {
                    a[r + c * ld] = 1.0 / static_cast<double>(1 + ((r * 7 + c * 13) % 97));
                }
            }
            for (Index i = 0; i < 4 * ldv * width; ++i)
            {
                v[i] = 1e-3 * static_cast<double>((i * 31) % 101 - 50) / 50.0;
            }
            Vectors x;
            x.ldv = ldv;
            x.width = width;
            x.ux = v;
            x.vx = &v[ldv * width];
            x.uy = &v[2 * ldv * width];
            x.vy = &v[3 * ldv * width];
            x.left = joined.data();
            x.right = &joined.data()[2 * ldv * width];

            // The reference result of one panel (at the first size only): the original updated by "lib".
            std::vector<double> original;
            std::vector<double> reference;
            if (firstSize)
            {
                original.assign(a, a + ld * m);
                reference = original;
                update("lib", blocksOf(m, 32, 96), reference.data(), ld, x);
            }

            double baseSeconds = 0.0;
            for (const std::string &variant : variants)
            {
                // RxC tiles, or the library's blocks for "one", whole groups of 32 columns for "column".
                Index tileRows = 96;
                Index tileColumns = 32;
                const std::size_t times = variant.find('x');
                if (times != std::string::npos)
                {
                    tileRows = std::atoll(variant.substr(0, times).c_str());
                    tileColumns = std::atoll(variant.substr(times + 1).c_str());
                }
                else if (variant == "column")
                {
                    tileRows = 0;
                }
                const std::vector<Block> blocks = blocksOf(m, tileColumns, tileRows);
                double difference = -1.0;
                if (firstSize)
                {
                    std::vector<double> copy = original;
                    update(variant, blocks, copy.data(), ld, x);
                    difference = 0.0;
                    for (Index c = 0; c < m; ++c)
                    {
                        for (Index r = 0; r <= c; ++r)
                        {
                            const std::size_t at = static_cast<std::size_t>(r + c * ld);
                            difference = std::max(difference, std::abs(copy[at] - reference[at]));
                        }
                    }
                    MPI_Allreduce(MPI_IN_PLACE, &difference, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
                }
                update(variant, blocks, a, ld, x);  // warm-up
                MPI_Barrier(MPI_COMM_WORLD);
                const double start = MPI_Wtime();
                for (int p = 0; p < panels; ++p)
                {
                    update(variant, blocks, a, ld, x);
                }
                double seconds = (MPI_Wtime() - start) / panels;
                MPI_Allreduce(MPI_IN_PLACE, &seconds, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
                Index hugeKiB = hugePagesKiB();
                MPI_Allreduce(MPI_IN_PLACE, &hugeKiB, 1, MPI_INT64_T, MPI_MIN, MPI_COMM_WORLD);
                if (baseSeconds == 0.0)
                {
                    baseSeconds = seconds;
                }
                if (rank == 0)
                {
                    const double total = flops * processes / seconds / 1e9;
                    char diff[32] = "-";
                    if (difference >= 0.0)
                    {
                        std::snprintf(diff, sizeof(diff), "%.1e", difference);
                    }
                    std::printf("%7lld %6lld %-7s %-8s %8zu %10.4f %14.1f %12.1f %9.2f %10.1f %10s\n",
                                static_cast<long long>(m), static_cast<long long>(ld), pages.c_str(), variant.c_str(),
                                blocks.size(), seconds, total, total / processes, baseSeconds / seconds,
                                static_cast<double>(hugeKiB) / 1024.0, diff);
                    std::fflush(stdout);
                }
            }
        }
        firstSize = false;
    }
    MPI_Finalize();
    return 0;
}

}  // namespace TrailingProbe

int main(int argc, char **argv)
{
    return TrailingProbe::run(argc, argv);
}
