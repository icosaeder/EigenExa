// Step N6a2 (optimisation.md, N6): the reduction's v := A u kernel with H
// vectors per pass over A instead of 2, as a probe: whether its time per
// pass stays that of one read of A, so that the multiply's share of the
// reduction falls as 2 / H. Not part of the library.
//
// The kernel is the library's since C2 (PentadiagonalReduction::
// multiplyPanel; c2_probe's "panel 256"), written for any H and any number
// G of columns per group: the local columns in panels of 256, dealt to the
// threads (dynamic, the last first); in a panel, shares of 16 columns
// streamed down together in chunks of 160 rows, in groups of G columns over
// the rows all of the share's columns have, each column's further rows
// alone; per panel its part of U u by row, summed in panel order. A group
// keeps H x G dot products (U^T u) in registers: 8 for the library's H = 2,
// G = 4, but 32 vectors of 8 lanes at H = 8, G = 4, which is all of
// AVX-512's registers; hence G = 1, 2, 4, and blocks of B vectors (the group's
// rows of A from memory for the first block, from the L1 cache for the
// others; B x G dot products live at a time). The first line is the
// library's own code (H = 2, G = 4: multiplyGroup and multiplyColumn with
// #pragma omp simd); the others use GCC's vector extension (eight doubles),
// as the same loops over arrays did not keep the dot products in registers.
//
// The model, as c2_probe: every process holds a local triangle (column c
// has the rows 0 .. c - 1), and all processes multiply at the same time, so
// that they share the memory bus as in the solver. The multiplies sweep
// C = n, n - step, ... (the remaining matrix shrinking). Reported per
// (H, G): the time of the sweep, the bandwidth (bytes of A read), the ratio
// to a plain read of the same triangles, the multiply's cost per reduction
// against the library's kernel: (time / time_lib) x (2 / H), as a
// reduction makes n / H passes; and the largest relative difference to a
// plain loop at C = n.
//
// Build (from this directory):
//   mpicxx -std=c++20 -O3 -march=native -ffp-contract=fast -fopenmp -o multiply_probe multiply_probe.cpp
//   mpiicpx -std=c++20 -O3 -xHost -ffp-contract=fast -qopenmp -o multiply_probe multiply_probe.cpp
// (contraction on, as the library's builds without the reference)
// Run (as c2_probe; pinned as the solver):
//   OMP_NUM_THREADS=2 mpiexec -n 4 ./multiply_probe [--rows 5000] [--step 10] [--vectors 2,4,8,16,32]
// (H = 2, 3, 4, 6, 8, 12, 16, 24, 32 compiled, all by default; from H = 12 on only blocks of B = 2 or 4 vectors,
// and chunks of fewer rows, so that the chunk's parts of u and of the rows stay in L1)

#include <mpi.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

using Index = long;

static constexpr Index kPanel = 256;
static constexpr Index kShare = 16;
static constexpr Index kChunk = 160;

// Rows per chunk for H vectors: the chunk's H parts of u and of the panel's rows (16 H bytes per row) within about
// 24 KiB of L1, at most kChunk: 160 up to H = 9, 96 at 16, 64 at 24, 48 at 32 (the library's kernel: kChunk).
template <int H>
constexpr Index chunkRows()
{
    const Index rows = 24576 / (16 * H) / 8 * 8;
    return rows < kChunk ? (rows < 32 ? 32 : rows) : kChunk;
}
static constexpr int kLanes = 8;
static constexpr int kMaxH = 32;

struct Problem
{
    Index n = 0;    // local rows = local columns
    Index lda = 0;  // also the leading dimension of the vectors
    std::vector<double> a;
    std::vector<double> u;  // kMaxH row vectors (u_k at the rows), lda apart
    std::vector<double> y;  // kMaxH column vectors (u_k at the columns), lda apart
};

struct Result
{
    std::vector<double> v;  // U u_k at the rows, lda apart
    std::vector<double> w;  // U^T u_k at the columns, lda apart
};

// Eight doubles as one vector (GCC's and Clang's vector extension; icpx is Clang): the H x G dot products stay in
// registers as long as they fit (32 with AVX-512), which a #pragma omp simd loop over arrays did not achieve.
typedef double Lanes __attribute__((vector_size(kLanes * sizeof(double))));

static inline Lanes loadLanes(const double *p)
{
    Lanes v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

static inline void storeLanes(double *p, Lanes v) { std::memcpy(p, &v, sizeof v); }

// The kernel on `count` rows of G columns (at a + j lda): rows_k(r) += sum_j a(r, j) y_k(j) and
// w_k(j) += sum_r a(r, j) u_k(r), for k < H (u, y, rows and w lda apart per vector).
template <int H, int G>
static void group(const double *__restrict a, Index lda, const double *__restrict u, const double *y, Index count,
                  double *__restrict rows, double *w)
{
    const Index ld = lda;
    double yv[H][G];
    for (int k = 0; k < H; ++k)
    {
        for (int j = 0; j < G; ++j)
        {
            yv[k][j] = y[k * ld + j];
        }
    }
    Lanes acc[H][G];
    for (int k = 0; k < H; ++k)
    {
        for (int j = 0; j < G; ++j)
        {
            acc[k][j] = Lanes{} ;
        }
    }
    Index r = 0;
    for (; r + kLanes <= count; r += kLanes)
    {
        Lanes c[G];
        for (int j = 0; j < G; ++j)
        {
            c[j] = loadLanes(&a[j * lda + r]);
        }
        for (int k = 0; k < H; ++k)
        {
            const Lanes x = loadLanes(&u[k * ld + r]);
            Lanes s = c[0] * yv[k][0];
            for (int j = 0; j < G; ++j)
            {
                acc[k][j] += c[j] * x;
            }
            for (int j = 1; j < G; ++j)
            {
                s += c[j] * yv[k][j];
            }
            storeLanes(&rows[k * ld + r], loadLanes(&rows[k * ld + r]) + s);
        }
    }
    double tail[H][G] = {};
    for (; r < count; ++r)
    {
        for (int k = 0; k < H; ++k)
        {
            double s = a[r] * yv[k][0];
            for (int j = 1; j < G; ++j)
            {
                s += a[j * lda + r] * yv[k][j];
            }
            rows[k * ld + r] += s;
            for (int j = 0; j < G; ++j)
            {
                tail[k][j] += a[j * lda + r] * u[k * ld + r];
            }
        }
    }
    for (int k = 0; k < H; ++k)
    {
        for (int j = 0; j < G; ++j)
        {
            double s = tail[k][j];
            for (int l = 0; l < kLanes; ++l)
            {
                s += acc[k][j][l];
            }
            w[k * ld + j] += s;
        }
    }
}

// The same for H vectors in blocks of B: the group's rows of A are read from memory by the first block and from the
// L1 cache by the others, and only B x G dot products are live at a time.
template <int H, int G, int B>
static void groupBlocked(const double *__restrict a, Index lda, const double *__restrict u, const double *y,
                         Index count, double *__restrict rows, double *w)
{
    if constexpr (H <= B)
    {
        group<H, G>(a, lda, u, y, count, rows, w);
    }
    else
    {
        group<B, G>(a, lda, u, y, count, rows, w);
        groupBlocked<H - B, G, B>(a, lda, &u[B * lda], &y[B * lda], count, &rows[B * lda], &w[B * lda]);
    }
}

// The library's kernel for H = 2, G = 4 (PentadiagonalReduction::multiplyGroup, as written there).
static void libraryGroup(const double *__restrict a, Index lda, const double *__restrict u0,
                         const double *__restrict u1, const double *y0, const double *y1, Index count,
                         double *__restrict rows0, double *__restrict rows1, double *w0, double *w1)
{
    const double *__restrict a0 = a;
    const double *__restrict a1 = &a[lda];
    const double *__restrict a2 = &a[2 * lda];
    const double *__restrict a3 = &a[3 * lda];
    const double e0 = y0[0], e1 = y0[1], e2 = y0[2], e3 = y0[3];
    const double f0 = y1[0], f1 = y1[1], f2 = y1[2], f3 = y1[3];
    double d00 = 0.0, d01 = 0.0, d02 = 0.0, d03 = 0.0;
    double d10 = 0.0, d11 = 0.0, d12 = 0.0, d13 = 0.0;
#pragma omp simd reduction(+ : d00, d01, d02, d03, d10, d11, d12, d13)
    for (Index r = 0; r < count; ++r)
    {
        const double x0 = u0[r];
        const double x1 = u1[r];
        const double c0 = a0[r];
        const double c1 = a1[r];
        const double c2 = a2[r];
        const double c3 = a3[r];
        d00 += c0 * x0;
        d01 += c1 * x0;
        d02 += c2 * x0;
        d03 += c3 * x0;
        d10 += c0 * x1;
        d11 += c1 * x1;
        d12 += c2 * x1;
        d13 += c3 * x1;
        rows0[r] += c0 * e0 + c1 * e1 + c2 * e2 + c3 * e3;
        rows1[r] += c0 * f0 + c1 * f1 + c2 * f2 + c3 * f3;
    }
    w0[0] += d00;
    w0[1] += d01;
    w0[2] += d02;
    w0[3] += d03;
    w1[0] += d10;
    w1[1] += d11;
    w1[2] += d12;
    w1[3] += d13;
}

// The library's multiplyColumn.
static void libraryColumn(const double *__restrict a, const double *__restrict u0, const double *__restrict u1,
                          double y0, double y1, Index count, double *__restrict rows0, double *__restrict rows1,
                          double &w0, double &w1)
{
    double d0 = 0.0;
    double d1 = 0.0;
#pragma omp simd reduction(+ : d0, d1)
    for (Index r = 0; r < count; ++r)
    {
        d0 += a[r] * u0[r];
        d1 += a[r] * u1[r];
        rows0[r] += a[r] * y0;
        rows1[r] += a[r] * y1;
    }
    w0 += d0;
    w1 += d1;
}

// The library's multiplyPanel (H = 2, G = 4) on this problem's layout.
static void libraryPanel(const Problem &p, Index first, Index last, double *rows, double *w)
{
    const double *a = p.a.data();
    const Index lda = p.lda;
    const double *u0 = p.u.data();
    const double *u1 = &u0[lda];
    const double *y0 = p.y.data();
    const double *y1 = &y0[lda];
    double *rows0 = rows;
    double *rows1 = &rows[lda];
    double *w0 = w;
    double *w1 = &w[lda];
    Index c = first;
    while (c < last)
    {
        const Index width = std::min(kShare, (last - c) / 4 * 4);
        if (width == 0)
        {
            libraryColumn(&a[c * lda], u0, u1, y0[c], y1[c], c, rows0, rows1, w0[c], w1[c]);
            ++c;
            continue;
        }
        const Index common = c;
        for (Index chunk = 0; chunk < common; chunk += kChunk)
        {
            const Index count = std::min(common, chunk + kChunk) - chunk;
            for (Index g = 0; g < width; g += 4)
            {
                libraryGroup(&a[(c + g) * lda + chunk], lda, &u0[chunk], &u1[chunk], &y0[c + g], &y1[c + g], count,
                             &rows0[chunk], &rows1[chunk], &w0[c + g], &w1[c + g]);
            }
        }
        for (Index k = 1; k < width; ++k)
        {
            libraryColumn(&a[(c + k) * lda + common], &u0[common], &u1[common], y0[c + k], y1[c + k], k,
                          &rows0[common], &rows1[common], w0[c + k], w1[c + k]);
        }
        c += width;
    }
}

// One panel's columns first .. last - 1 into its row vectors and into w (as multiplyPanel).
template <int H, int G, int B>
static void panel(const Problem &p, Index first, Index last, double *rows, double *w)
{
    const double *a = p.a.data();
    const Index lda = p.lda;
    Index c = first;
    while (c < last)
    {
        const Index width = std::min(kShare, (last - c) / G * G);
        if (width == 0)
        {
            groupBlocked<H, 1, B>(&a[c * lda], lda, p.u.data(), &p.y[c], c, rows, &w[c]);
            ++c;
            continue;
        }
        const Index common = c;  // the rows all the share's columns have
        for (Index chunk = 0, step = chunkRows<H>(); chunk < common; chunk += step)
        {
            const Index count = std::min(common, chunk + chunkRows<H>()) - chunk;
            for (Index g = 0; g < width; g += G)
            {
                groupBlocked<H, G, B>(&a[(c + g) * lda + chunk], lda, &p.u[chunk], &p.y[c + g], count, &rows[chunk],
                                      &w[c + g]);
            }
        }
        for (Index k = 1; k < width; ++k)
        {
            groupBlocked<H, 1, B>(&a[(c + k) * lda + common], lda, &p.u[common], &p.y[c + k], k, &rows[common],
                                  &w[c + k]);
        }
        c += width;
    }
}

// The multiply on the first C columns: panels dealt to the threads, the panels' row parts summed in panel order
// (B = 0: the library's kernel, H = 2 only).
template <int H, int G, int B>
static void multiply(const Problem &p, Index C, Result &res, std::vector<double> &scratch)
{
    const Index lda = p.lda;
    const Index panels = (C + kPanel - 1) / kPanel;
    const std::size_t perPanel = static_cast<std::size_t>(H * lda);
    if (scratch.size() < perPanel * static_cast<std::size_t>(std::max<Index>(panels, 1)))
    {
        scratch.resize(perPanel * static_cast<std::size_t>(std::max<Index>(panels, 1)));
    }
#pragma omp parallel
    {
#pragma omp for schedule(dynamic, 1)
        for (Index q = panels - 1; q >= 0; --q)
        {
            const Index first = q * kPanel;
            const Index last = std::min(C, first + kPanel);
            double *rows = &scratch[perPanel * static_cast<std::size_t>(q)];
            for (int k = 0; k < H; ++k)
            {
                std::fill_n(&rows[k * lda], last, 0.0);
                std::fill(&res.w[k * lda + first], &res.w[k * lda + last], 0.0);
            }
            if constexpr (B == 0)
            {
                libraryPanel(p, first, last, rows, res.w.data());
            }
            else
            {
                panel<H, G, B>(p, first, last, rows, res.w.data());
            }
        }
#pragma omp for schedule(static)
        for (Index r = 0; r < C; ++r)
        {
            double s[H] = {};
            for (Index q = r / kPanel; q < panels; ++q)
            {
                if (std::min(C, (q + 1) * kPanel) > r)
                {
                    for (int k = 0; k < H; ++k)
                    {
                        s[k] += scratch[perPanel * static_cast<std::size_t>(q) + static_cast<std::size_t>(k * lda + r)];
                    }
                }
            }
            for (int k = 0; k < H; ++k)
            {
                res.v[k * lda + r] = s[k];
            }
        }
    }
}

// A plain read of the first C columns' triangle (the bound for any kernel that reads A once).
static double readTriangle(const Problem &p, Index C)
{
    const Index panels = (C + kPanel - 1) / kPanel;
    double total = 0.0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : total)
    for (Index q = panels - 1; q >= 0; --q)
    {
        const Index first = q * kPanel;
        const Index last = std::min(C, first + kPanel);
        double acc[kLanes] = {};
        for (Index c = first; c < last; ++c)
        {
            const double *column = &p.a[static_cast<std::size_t>(c * p.lda)];
            Index r = 0;
            for (; r + kLanes <= c; r += kLanes)
            {
#pragma omp simd
                for (int l = 0; l < kLanes; ++l)
                {
                    acc[l] += column[r + l];
                }
            }
            for (; r < c; ++r)
            {
                acc[0] += column[r];
            }
        }
        for (const double x : acc)
        {
            total += x;
        }
    }
    return total;
}

// Plain loops at C = n, for the check.
static void reference(const Problem &p, int H, Result &res)
{
    const Index n = p.n;
    const Index lda = p.lda;
    for (int k = 0; k < H; ++k)
    {
#pragma omp parallel for schedule(static)
        for (Index c = 0; c < n; ++c)
        {
            double s = 0.0;
            for (Index r = 0; r < c; ++r)
            {
                s += p.a[static_cast<std::size_t>(c * lda + r)] * p.u[static_cast<std::size_t>(k * lda + r)];
            }
            res.w[k * lda + c] = s;
        }
#pragma omp parallel for schedule(static)
        for (Index r = 0; r < n; ++r)
        {
            double s = 0.0;
            for (Index c = r + 1; c < n; ++c)
            {
                s += p.a[static_cast<std::size_t>(c * lda + r)] * p.y[static_cast<std::size_t>(k * lda + c)];
            }
            res.v[k * lda + r] = s;
        }
    }
}

struct Variant
{
    int h;
    int g;
    int b;  // 0: the library's kernel
    std::function<void(const Problem &, Index, Result &, std::vector<double> &)> run;
};

template <int H>
static void addVariants(std::vector<Variant> &variants)
{
    if constexpr (H > 8)
    {
        // Blocks of 2 or 4 vectors only: all H x G dot products at once would not fit into registers.
        variants.push_back({H, 2, 4, multiply<H, 2, 4>});
        variants.push_back({H, 4, 4, multiply<H, 4, 4>});
        variants.push_back({H, 4, 2, multiply<H, 4, 2>});
        variants.push_back({H, 8, 2, multiply<H, 8, 2>});
        return;
    }
    variants.push_back({H, 1, H, multiply<H, 1, H>});
    variants.push_back({H, 2, H, multiply<H, 2, H>});
    variants.push_back({H, 4, H, multiply<H, 4, H>});
    if constexpr (H > 4)
    {
        variants.push_back({H, 4, 4, multiply<H, 4, 4>});
    }
    if constexpr (H > 2)
    {
        variants.push_back({H, 4, 2, multiply<H, 4, 2>});
        variants.push_back({H, 8, 2, multiply<H, 8, 2>});
    }
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    Index n = 5000;
    Index step = 10;
    std::vector<int> vectors = {2, 3, 4, 6, 8, 12, 16, 24, 32};
    for (int i = 1; i + 1 < argc; i += 2)
    {
        if (!std::strcmp(argv[i], "--rows"))
        {
            n = std::atol(argv[i + 1]);
        }
        else if (!std::strcmp(argv[i], "--step"))
        {
            step = std::atol(argv[i + 1]);
        }
        else if (!std::strcmp(argv[i], "--vectors"))
        {
            vectors.clear();
            for (const char *s = argv[i + 1]; *s != '\0';)
            {
                vectors.push_back(std::atoi(s));
                while (*s != '\0' && *s != ',')
                {
                    ++s;
                }
                if (*s == ',')
                {
                    ++s;
                }
            }
        }
    }

    Problem p;
    p.n = n;
    p.lda = n + 24;
    p.a.assign(static_cast<std::size_t>(p.lda * n), 0.0);
#pragma omp parallel for schedule(static)
    for (Index c = 0; c < n; ++c)
    {
        std::mt19937_64 g(1000003 * c + rank);
        std::uniform_real_distribution<double> d(-1.0, 1.0);
        for (Index r = 0; r < c; ++r)
        {
            p.a[static_cast<std::size_t>(c * p.lda + r)] = d(g);
        }
    }
    std::mt19937_64 gen(42 + rank);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    for (auto *v : {&p.u, &p.y})
    {
        v->resize(static_cast<std::size_t>(kMaxH * p.lda));
        for (auto &x : *v)
        {
            x = dist(gen);
        }
    }

    std::vector<Variant> all = {{2, 4, 0, multiply<2, 4, 0>}};
    addVariants<2>(all);
    addVariants<3>(all);
    addVariants<4>(all);
    addVariants<6>(all);
    addVariants<8>(all);
    addVariants<12>(all);
    addVariants<16>(all);
    addVariants<24>(all);
    addVariants<32>(all);
    // The library's kernel first: the others are compared with it.
    std::vector<Variant> variants = {all[0]};
    for (std::size_t i = 1, end = all.size(); i < end; ++i)
    {
        if (std::find(vectors.begin(), vectors.end(), all[i].h) != vectors.end())
        {
            variants.push_back(all[i]);
        }
    }

    Result ref, res;
    for (auto *r : {&ref, &res})
    {
        r->v.assign(static_cast<std::size_t>(kMaxH * p.lda), 0.0);
        r->w.assign(static_cast<std::size_t>(kMaxH * p.lda), 0.0);
    }
    reference(p, kMaxH, ref);
    std::vector<double> scratch;

    double bytes = 0;
    for (Index C = n; C > 0; C -= step)
    {
        bytes += 8.0 * double(C) * double(C - 1) / 2.0;
    }
    bytes *= size;

    if (rank == 0)
    {
        std::printf("multiply_probe: %d processes x %d threads, local triangle %ld (lda %ld), every %ld-th multiply\n",
                    size, omp_get_max_threads(), n, p.lda, step);
    }

    // A plain read of the same triangles, twice (the second counts).
    double readTime = 0.0;
    for (int rep = 0; rep < 2; ++rep)
    {
        MPI_Barrier(MPI_COMM_WORLD);
        const double t0 = MPI_Wtime();
        double sink = 0.0;
        for (Index C = n; C > 0; C -= step)
        {
            sink += readTriangle(p, C);
        }
        const double t = MPI_Wtime() - t0;
        MPI_Reduce(&t, &readTime, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (sink == 12345.678)
        {
            std::printf(" ");
        }
    }
    if (rank == 0)
    {
        std::printf("  read A once: %7.3f s  %6.1f GB/s\n", readTime, bytes / readTime * 1e-9);
        std::printf("  %2s %2s %2s %9s %8s %8s %14s %10s\n", "H", "G", "B", "time s", "GB/s", "of read",
                    "per reduction", "rel. diff");
    }

    double libraryTime = 0.0;  // H = 2, G = 4
    for (const Variant &v : variants)
    {
        double tmax = 0.0;
        for (int rep = 0; rep < 2; ++rep)
        {
            MPI_Barrier(MPI_COMM_WORLD);
            const double t0 = MPI_Wtime();
            for (Index C = n; C > 0; C -= step)
            {
                v.run(p, C, res, scratch);
            }
            const double t = MPI_Wtime() - t0;
            MPI_Reduce(&t, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        }
        v.run(p, n, res, scratch);
        double diff = 0.0, scale = 0.0;
        for (int k = 0; k < v.h; ++k)
        {
            for (Index i = 0; i < n; ++i)
            {
                for (const auto &pair : {std::make_pair(&ref.v, &res.v), std::make_pair(&ref.w, &res.w)})
                {
                    const std::size_t at = static_cast<std::size_t>(k * p.lda + i);
                    diff = std::max(diff, std::fabs((*pair.first)[at] - (*pair.second)[at]));
                    scale = std::max(scale, std::fabs((*pair.first)[at]));
                }
            }
        }
        double globalDiff = 0.0;
        const double relative = diff / scale;
        MPI_Reduce(&relative, &globalDiff, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (rank == 0)
        {
            if (v.b == 0)
            {
                libraryTime = tmax;
            }
            const double perReduction = tmax / libraryTime * 2.0 / v.h;
            std::printf("  %2d %2d %2d %9.3f %8.1f %7.0f %% %14.2f %10.1e%s\n", v.h, v.g, v.b, tmax,
                        bytes / tmax * 1e-9, readTime / tmax * 100.0, perReduction, globalDiff,
                        v.b == 0 ? "  (the library's kernel)" : "");
        }
    }
    MPI_Finalize();
    return 0;
}
