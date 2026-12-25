// Step N6b1 (optimisation.md, N6): forms of the batched count for icpx.
// After N6b1, benchmark_count on Varuna (icpx) showed countBatch for W = 4
// 60 % and for W = 8 8 % slower than before (5.55 -> 8.90, 8.62 -> 9.27 ns),
// the plain count 20 % faster; GCC 13 with -march=native shows no
// difference. This probe times the old code and generic forms of the new one
// side by side, all for H = 2 and in double, to find the form icpx compiles
// as well as the old one. Not part of the library.
//
//   original  PentadiagonalKernels::countBatch before N6b1 (two named
//             pointers to the pivotal rows r-2, r-1; the signs as
//             (a < 0) != (b < 0));
//   current   BandKernels<2>::countBatch (src/BandKernels.hpp) up to N6b2c
//             R2: an array of H pointers, the signs as an int parity (^=);
//             since R3 (the library counts by the retraction algorithm) the
//             same code as "held copy";
//   chain     as current, the signs as a chain of != on bools, in the old
//             order (for H = 2 the old expression);
//   inline    as chain, without the pointer array: the pivotal rows indexed
//             by their slot (row mod (H + 1)) at every use.
//   m:...     the old code changed in one aspect at a time: m:old none (the
//             old code as morph writes it, to check that it is as fast);
//             m:rows row r from an array of its entries in a loop (N6b1);
//             m:array the array of pointers; m:inline the slot at every
//             use; m:xor the signs as an int parity; m:all the three of
//             N6b1 together (the same as current);
//   copy      BandKernels' batched branch copied as a free function (with
//             std::abs for magnitude).
// Third round (the variants run now): original, current, m:old, m:rows,
// copy and "held copy" (the copy as a static member of a class template), and
// generic forms (generic3, any H) with the row set up entry by entry, each
// in its own loop over the shifts (e), or as N6b1 (s); the pivotal rows
// inline (i) or through an array of pointers (a); the signs as a chain (c)
// or an int parity (x).
// With -DBATCH_VARIANTS_REPORT only original, current and copy, for the
// compiler's optimisation report and assembly of just these three.
// Every variant's counts are checked against the original's.
//
// Build (from this directory; as the library's build, e.g. with -ffp-contract=fast):
//   icpx -std=c++20 -O3 -xHost -fp-model=precise -I../../src -I../../include -o batch_variants batch_variants.cpp
//   g++ -std=c++20 -O3 -march=native -I../../src -I../../include -o batch_variants batch_variants.cpp
// Run: ./batch_variants [--n 20000] [--shifts 512] [--repeat 5]

#include "BandKernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

using EigenExa::BandKernels;
using EigenExa::Index;
using EigenExa::SymmetricBand;

// ---- original: PentadiagonalKernels::countBatch before N6b1, verbatim but for the band's type ----------

template <int W>
static void original(const SymmetricBand<2> &b, const double *x, const double &pivmin, Index *below)
{
    using Real = double;
    const Index n = b.n;
    const double *e = b.o[0];
    const double *f = b.o[1];
    const Real zero(0.0);
    Real pivotal[3][5][W];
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
        Real (*rowMinus2)[W] = pivotal[(r + 1) % 3];
        Real (*rowMinus1)[W] = pivotal[(r + 2) % 3];
        const Real left2(r >= 2 ? f[r - 2] : 0.0);
        const Real left1(r >= 1 ? e[r - 1] : 0.0);
        const Real diagonal(b.d[r]);
        const Real right1(e[r]);
        const Real right2(f[r]);
        Real row[7][W];
        int negativeRatio[W];
        for (int s = 0; s < W; ++s)
        {
            row[0][s] = left2;
            row[1][s] = left1;
            row[2][s] = diagonal - x[s];
            row[3][s] = right1;
            row[4][s] = right2;
            row[5][s] = zero;
            row[6][s] = zero;
            negativeRatio[s] = (rowMinus1[0][s] < zero) != (rowMinus2[0][s] < zero);
        }
        for (int k = 0; k < 2; ++k)
        {
            if (r < 2 - k)
            {
                continue;
            }
            Real (*pivot)[W] = k == 0 ? rowMinus2 : rowMinus1;
            for (int s = 0; s < W; ++s)
            {
                const bool exchange = std::abs(row[k][s]) > std::abs(pivot[0][s]);
                Real larger[5];
                Real smaller[5];
                for (int c = 0; c < 5; ++c)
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
                for (int c = 1; c < 5; ++c)
                {
                    const Real eliminated = smaller[c] - m * larger[c];
                    row[k + c][s] = nonzero ? eliminated : smaller[c];
                }
                for (int c = 0; c < 5; ++c)
                {
                    pivot[c][s] = larger[c];
                }
            }
        }
        Real (*current)[W] = pivotal[r % 3];
        for (int s = 0; s < W; ++s)
        {
            row[2][s] = row[2][s] == zero ? pivmin : row[2][s];
            const int oldSigns = (rowMinus1[0][s] < zero) != (rowMinus2[0][s] < zero);
            const int newSign = row[2][s] < zero;
            counts[s] += (negativeRatio[s] ^ oldSigns) ^ newSign;
            for (int c = 0; c < 5; ++c)
            {
                current[c][s] = row[2 + c][s];
            }
        }
    }
    for (int s = 0; s < W; ++s)
    {
        below[s] = counts[s];
    }
}

// ---- chain and inline: BandKernels<H>::countBatch's body with the two changes ----------------------------

/// Entry c = 0 .. 2H of row r of T without the shift (as BandKernels::entry).
template <int H>
static double entryOf(const SymmetricBand<H> &band, Index r, int c)
{
    if (c < H)
    {
        const Index column = r - H + c;
        return column >= 0 ? band.o[static_cast<std::size_t>(H - c - 1)][column] : 0.0;
    }
    return c == H ? band.d[r] : band.o[static_cast<std::size_t>(c - H - 1)][r];
}

template <int H, int W, bool kPointers>
static void generic(const SymmetricBand<H> &band, const double *x, const double &pivmin, Index *below)
{
    using Real = double;
    constexpr int kWidth = 2 * H + 1;
    constexpr int kRow = 3 * H + 1;
    constexpr int kSlots = H + 1;
    const Index n = band.n;
    const Real zero(0.0);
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
        Real (*pivots[H])[W];
        if constexpr (kPointers)
        {
            for (int k = 0; k < H; ++k)
            {
                pivots[k] = pivotal[(r + 1 + k) % kSlots];
            }
        }
        const auto pivotRow = [&](int k) -> Real (*)[W] {
            if constexpr (kPointers)
            {
                return pivots[k];
            }
            else
            {
                return pivotal[(r + 1 + k) % kSlots];
            }
        };
        Real entries[kWidth];
        for (int c = 0; c < kWidth; ++c)
        {
            entries[c] = Real(entryOf(band, r, c));
        }
        Real row[kRow][W];
        int negativeRatio[W];
        for (int s = 0; s < W; ++s)
        {
            for (int c = 0; c < kRow; ++c)
            {
                row[c][s] = c < kWidth ? (c == H ? entries[c] - x[s] : entries[c]) : zero;
            }
            // The signs of the old pivots as a chain of != in the old order: row r-1's first.
            bool parity = pivotRow(H - 1)[0][s] < zero;
            for (int k = H - 2; k >= 0; --k)
            {
                parity = parity != (pivotRow(k)[0][s] < zero);
            }
            negativeRatio[s] = parity;
        }
        for (int k = 0; k < H; ++k)
        {
            if (r < H - k)
            {
                continue;
            }
            Real (*pivot)[W] = pivotRow(k);
            for (int s = 0; s < W; ++s)
            {
                const bool exchange = std::abs(row[k][s]) > std::abs(pivot[0][s]);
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
            bool oldParity = pivotRow(H - 1)[0][s] < zero;
            for (int k = H - 2; k >= 0; --k)
            {
                oldParity = oldParity != (pivotRow(k)[0][s] < zero);
            }
            const int oldSigns = oldParity;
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

// ---- morph: the old code changed in one aspect at a time (H = 2), to find what icpx compiles less well ------

enum class Pivots
{
    Named,  ///< two pointers rowMinus2, rowMinus1, as the old code
    Array,  ///< an array of H pointers, as N6b1
    Inline  ///< the slot at every use
};

/// kGenericRows: row r set up from an array of its 2H + 1 entries in a loop (N6b1), else from five named
/// scalars (the old code); kChain: the old pivots' signs as (a < 0) != (b < 0) (the old code), else an int
/// parity changed by ^= (N6b1).
template <int W, bool kGenericRows, Pivots kPivots, bool kChain>
static void morph(const SymmetricBand<2> &band, const double *x, const double &pivmin, Index *below)
{
    using Real = double;
    constexpr int H = 2;
    const Index n = band.n;
    const double *e = band.o[0];
    const double *f = band.o[1];
    const Real zero(0.0);
    Real pivotal[3][5][W];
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
        Real (*rowMinus2)[W] = pivotal[(r + 1) % 3];
        Real (*rowMinus1)[W] = pivotal[(r + 2) % 3];
        Real (*pivots[H])[W];
        if constexpr (kPivots == Pivots::Array)
        {
            for (int k = 0; k < H; ++k)
            {
                pivots[k] = pivotal[(r + 1 + k) % 3];
            }
        }
        const auto pivotRow = [&](int k) -> Real (*)[W] {
            if constexpr (kPivots == Pivots::Named)
            {
                return k == 0 ? rowMinus2 : rowMinus1;
            }
            else if constexpr (kPivots == Pivots::Array)
            {
                return pivots[k];
            }
            else
            {
                return pivotal[(r + 1 + k) % 3];
            }
        };
        const auto oldSignsOf = [&](int s) -> int {
            if constexpr (kChain)
            {
                return (pivotRow(1)[0][s] < zero) != (pivotRow(0)[0][s] < zero);
            }
            else
            {
                int parity = 0;
                for (int k = 0; k < H; ++k)
                {
                    parity ^= static_cast<int>(pivotRow(k)[0][s] < zero);
                }
                return parity;
            }
        };
        Real row[7][W];
        int negativeRatio[W];
        if constexpr (kGenericRows)
        {
            Real entries[5];
            for (int c = 0; c < 5; ++c)
            {
                entries[c] = Real(entryOf(band, r, c));
            }
            for (int s = 0; s < W; ++s)
            {
                for (int c = 0; c < 7; ++c)
                {
                    row[c][s] = c < 5 ? (c == H ? entries[c] - x[s] : entries[c]) : zero;
                }
                negativeRatio[s] = oldSignsOf(s);
            }
        }
        else
        {
            const Real left2(r >= 2 ? f[r - 2] : 0.0);
            const Real left1(r >= 1 ? e[r - 1] : 0.0);
            const Real diagonal(band.d[r]);
            const Real right1(e[r]);
            const Real right2(f[r]);
            for (int s = 0; s < W; ++s)
            {
                row[0][s] = left2;
                row[1][s] = left1;
                row[2][s] = diagonal - x[s];
                row[3][s] = right1;
                row[4][s] = right2;
                row[5][s] = zero;
                row[6][s] = zero;
                negativeRatio[s] = oldSignsOf(s);
            }
        }
        for (int k = 0; k < 2; ++k)
        {
            if (r < 2 - k)
            {
                continue;
            }
            Real (*pivot)[W] = pivotRow(k);
            for (int s = 0; s < W; ++s)
            {
                const bool exchange = std::abs(row[k][s]) > std::abs(pivot[0][s]);
                Real larger[5];
                Real smaller[5];
                for (int c = 0; c < 5; ++c)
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
                for (int c = 1; c < 5; ++c)
                {
                    const Real eliminated = smaller[c] - m * larger[c];
                    row[k + c][s] = nonzero ? eliminated : smaller[c];
                }
                for (int c = 0; c < 5; ++c)
                {
                    pivot[c][s] = larger[c];
                }
            }
        }
        Real (*current)[W] = pivotal[r % 3];
        for (int s = 0; s < W; ++s)
        {
            row[2][s] = row[2][s] == zero ? pivmin : row[2][s];
            const int oldSigns = oldSignsOf(s);
            const int newSign = row[2][s] < zero;
            counts[s] += (negativeRatio[s] ^ oldSigns) ^ newSign;
            for (int c = 0; c < 5; ++c)
            {
                current[c][s] = row[2 + c][s];
            }
        }
    }
    for (int s = 0; s < W; ++s)
    {
        below[s] = counts[s];
    }
}

#define MORPH(rows, pivots, chain) \
    {morph<2, rows, pivots, chain>, morph<4, rows, pivots, chain>, morph<8, rows, pivots, chain>}

// ---- copy: BandKernels<H>::countBatch's batched branch verbatim as a free function (magnitude -> std::abs) --

template <int H, int W>
static void libraryCopy(const SymmetricBand<H> &band, const double *x, const double &pivmin, Index *below)
{
    using Real = double;
    constexpr int kWidth = 2 * H + 1;
    constexpr int kRow = 3 * H + 1;
    constexpr int kSlots = H + 1;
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
                    entries[c] = Real(entryOf(band, r, c));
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
                        const bool exchange = std::abs(row[k][s]) > std::abs(pivot[0][s]);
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

template <int H, int W>
static void libraryCopyMagnitude(const SymmetricBand<H> &band, const double *x, const double &pivmin, Index *below)
{
    using Real = double;
    constexpr int kWidth = 2 * H + 1;
    constexpr int kRow = 3 * H + 1;
    constexpr int kSlots = H + 1;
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
                    entries[c] = Real(entryOf(band, r, c));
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
                        const bool exchange = BandKernels<H>::magnitude(row[k][s]) > BandKernels<H>::magnitude(pivot[0][s]);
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

/// The copy again, as a static member of a class template (as BandKernels' countBatch).
template <int H>
struct CopyHolder
{
    template <int W>
    static void countBatch(const SymmetricBand<H> &band, const double *x, const double &pivmin, Index *below)
    {
        using Real = double;
        constexpr int kWidth = 2 * H + 1;
        constexpr int kRow = 3 * H + 1;
        constexpr int kSlots = H + 1;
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
                        entries[c] = Real(entryOf(band, r, c));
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
                            const bool exchange = std::abs(row[k][s]) > std::abs(pivot[0][s]);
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
};

template <int W>
static void heldCopy(const SymmetricBand<2> &band, const double *x, const double &pivmin, Index *below)
{
    CopyHolder<2>::countBatch<W>(band, x, pivmin, below);
}

// ---- third round: generic forms (any H) of what the second round found -----------------------------------
// icpx (Varuna, second round): building row r from an array of its entries in one loop over the shifts with a
// loop over the entries inside (m:rows) costs most (W = 4: 7.38 against 6.10 ns), the array of pointers costs at
// W = 8 (8.56 against 7.80), the slot at every use and the int parity a little (8.00, 8.19). So here: the row set
// up entry by entry, each entry in its own loop over the shifts (the entry outside, a constant inside), and the
// signs of the old pivots in a loop of their own.

enum class Rows
{
    ShiftsOuter,  ///< one loop over the shifts, the entries inside (N6b1)
    EntriesOuter  ///< one loop over the shifts per entry
};

template <int H, int W, Rows kRows, Pivots kPivots, bool kChain>
static void generic3(const SymmetricBand<H> &band, const double *x, const double &pivmin, Index *below)
{
    static_assert(kPivots != Pivots::Named, "no named pointers for any H");
    using Real = double;
    constexpr int kWidth = 2 * H + 1;
    constexpr int kRow = 3 * H + 1;
    constexpr int kSlots = H + 1;
    const Index n = band.n;
    const Real zero(0.0);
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
        Real (*pivots[H])[W];
        if constexpr (kPivots == Pivots::Array)
        {
            for (int k = 0; k < H; ++k)
            {
                pivots[k] = pivotal[(r + 1 + k) % kSlots];
            }
        }
        const auto pivotRow = [&](int k) -> Real (*)[W] {
            if constexpr (kPivots == Pivots::Array)
            {
                return pivots[k];
            }
            else
            {
                return pivotal[(r + 1 + k) % kSlots];
            }
        };
        // The signs of the old pivots: a chain of != from row r-1 down (for H = 2 the old expression), or an int
        // parity.
        const auto oldSignsOf = [&](int s) -> int {
            if constexpr (kChain)
            {
                bool parity = pivotRow(H - 1)[0][s] < zero;
                for (int k = H - 2; k >= 0; --k)
                {
                    parity = parity != (pivotRow(k)[0][s] < zero);
                }
                return parity;
            }
            else
            {
                int parity = 0;
                for (int k = 0; k < H; ++k)
                {
                    parity ^= static_cast<int>(pivotRow(k)[0][s] < zero);
                }
                return parity;
            }
        };
        Real row[kRow][W];
        int negativeRatio[W];
        if constexpr (kRows == Rows::EntriesOuter)
        {
            for (int c = 0; c < kRow; ++c)
            {
                const Real value = c < kWidth ? Real(entryOf(band, r, c)) : zero;
                if (c == H)
                {
                    for (int s = 0; s < W; ++s)
                    {
                        row[c][s] = value - x[s];
                    }
                }
                else
                {
                    for (int s = 0; s < W; ++s)
                    {
                        row[c][s] = value;
                    }
                }
            }
            for (int s = 0; s < W; ++s)
            {
                negativeRatio[s] = oldSignsOf(s);
            }
        }
        else
        {
            Real entries[kWidth];
            for (int c = 0; c < kWidth; ++c)
            {
                entries[c] = Real(entryOf(band, r, c));
            }
            for (int s = 0; s < W; ++s)
            {
                for (int c = 0; c < kRow; ++c)
                {
                    row[c][s] = c < kWidth ? (c == H ? entries[c] - x[s] : entries[c]) : zero;
                }
                negativeRatio[s] = oldSignsOf(s);
            }
        }
        for (int k = 0; k < H; ++k)
        {
            if (r < H - k)
            {
                continue;
            }
            Real (*pivot)[W] = pivotRow(k);
            for (int s = 0; s < W; ++s)
            {
                const bool exchange = std::abs(row[k][s]) > std::abs(pivot[0][s]);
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
            const int oldSigns = oldSignsOf(s);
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

#define GENERIC3(rows, pivots, chain) \
    {generic3<2, 2, rows, pivots, chain>, generic3<2, 4, rows, pivots, chain>, generic3<2, 8, rows, pivots, chain>}

// ---- timing ----------------------------------------------------------------------------------------------

using Kernel = void (*)(const SymmetricBand<2> &, const double *, const double &, Index *);

template <int W>
static void current(const SymmetricBand<2> &band, const double *x, const double &pivmin, Index *below)
{
    // Since N6b2c R3 BandKernels<2>::countBatch is the retraction count, one shift after the other; "current" is
    // its batched branch up to then, which "held copy" holds verbatim.
    CopyHolder<2>::countBatch<W>(band, x, pivmin, below);
}

struct Variant
{
    const char *name;
    Kernel kernel[3];  // W = 2, 4, 8
};

int main(int argc, char **argv)
{
    Index n = 20000;
    Index shiftCount = 512;
    int repeat = 5;
    for (int k = 1; k + 1 < argc; k += 2)
    {
        const std::string option = argv[k];
        const long value = std::atol(argv[k + 1]);
        if (option == "--n")
        {
            n = value;
        }
        else if (option == "--shifts")
        {
            shiftCount = value;
        }
        else if (option == "--repeat")
        {
            repeat = static_cast<int>(value);
        }
    }
    std::mt19937_64 generator(1);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    std::vector<double> d(static_cast<std::size_t>(n)), e(static_cast<std::size_t>(n), 0.0),
        f(static_cast<std::size_t>(n), 0.0);
    for (Index i = 0; i < n; ++i)
    {
        d[i] = uniform(generator);
        e[i] = i + 1 < n ? uniform(generator) : 0.0;
        f[i] = i + 2 < n ? uniform(generator) : 0.0;
    }
    const SymmetricBand<2> band{n, d.data(), {e.data(), f.data()}};
    std::vector<double> shifts(static_cast<std::size_t>(shiftCount));
    for (double &x : shifts)
    {
        x = 3.0 * uniform(generator);
    }
    // pivmin through a volatile: a constant would let the compiler specialise the variants of internal linkage
    // (static functions, IPA constant propagation), and not the class members (current), as the library's are not.
    volatile double pivminSource = 1e-300;
    const double pivmin = pivminSource;

    const Variant variants[] = {
        {"original", {original<2>, original<4>, original<8>}},
        {"current", {current<2>, current<4>, current<8>}},
#ifndef BATCH_VARIANTS_REPORT
        {"m:old", MORPH(false, Pivots::Named, true)},
        {"m:rows", MORPH(true, Pivots::Named, true)},
#endif
        {"copy", {libraryCopy<2, 2>, libraryCopy<2, 4>, libraryCopy<2, 8>}},
#ifndef BATCH_VARIANTS_REPORT
        {"held copy", {heldCopy<2>, heldCopy<4>, heldCopy<8>}},
        // Third round: generic forms, the row entry by entry (e), the pivotal rows inline (i) or by an array of
        // pointers (a), the signs as a chain (c) or an int parity (x).
        {"g:e,i,c", GENERIC3(Rows::EntriesOuter, Pivots::Inline, true)},
        {"g:e,a,c", GENERIC3(Rows::EntriesOuter, Pivots::Array, true)},
        {"g:e,i,x", GENERIC3(Rows::EntriesOuter, Pivots::Inline, false)},
        {"g:e,a,x", GENERIC3(Rows::EntriesOuter, Pivots::Array, false)},
        {"g:s,i,c", GENERIC3(Rows::ShiftsOuter, Pivots::Inline, true)},
#endif
    };
    constexpr int kWidths[] = {2, 4, 8};
    constexpr std::size_t kVariants = std::size(variants);
    double fastest[kVariants][3];
    for (auto &row : fastest)
    {
        std::fill(std::begin(row), std::end(row), std::numeric_limits<double>::infinity());
    }
    std::vector<Index> reference(shifts.size()), counts(shifts.size());
    long differ = 0;
    for (int round = 0; round < repeat; ++round)
    {
        for (int w = 0; w < 3; ++w)
        {
            for (std::size_t v = 0; v < kVariants; ++v)
            {
                std::vector<Index> &out = v == 0 ? reference : counts;
                const auto start = std::chrono::steady_clock::now();
                for (std::size_t s = 0, end = shifts.size(); s < end; s += static_cast<std::size_t>(kWidths[w]))
                {
                    variants[v].kernel[w](band, &shifts[s], pivmin, &out[s]);
                }
                const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start)
                                      .count() /
                                  (static_cast<double>(n) * static_cast<double>(shifts.size()));
                fastest[v][w] = std::min(fastest[v][w], ns);
                for (std::size_t s = 0, end = shifts.size(); v > 0 && s < end; ++s)
                {
                    differ += counts[s] != reference[s] ? 1 : 0;
                }
            }
        }
    }
    std::printf("n = %ld, %ld shifts, fastest of %d (ns per row and shift); counts differing from the original's: "
                "%ld\n",
                static_cast<long>(n), static_cast<long>(shiftCount), repeat, differ);
    std::printf("  %-10s %8s %8s %8s\n", "variant", "W = 2", "W = 4", "W = 8");
    for (std::size_t v = 0; v < kVariants; ++v)
    {
        std::printf("  %-10s %8.2f %8.2f %8.2f\n", variants[v].name, fastest[v][0], fastest[v][1], fastest[v][2]);
    }
    return differ == 0 ? 0 : 1;
}
