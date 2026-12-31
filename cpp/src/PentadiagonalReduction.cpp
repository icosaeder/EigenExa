/**
 * @file PentadiagonalReduction.cpp
 * @brief Reduction to pentadiagonal form (see PentadiagonalReduction.hpp).
 */
#include "PentadiagonalReduction.hpp"

#include "CachePadding.hpp"
#include "Lapack.hpp"
#include "Log.hpp"
#include "MPI.hpp"
#include "Math.hpp"
#include "ProcessGrid.hpp"

#include <omp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace EigenExa
{

PentadiagonalReduction::PentadiagonalReduction(const ProcessGrid &grid, Index n, Index blockSize,
                                               Index halfBandwidth, bool timed, Index chunkRows, Index trailingRows,
                                               Index trailingColumns) :
    m_grid(grid),
    m_layout(n, grid.rows(), grid.cols(), grid.myRow(), grid.myCol(), blockSize),
    m_n(n),
    m_h(halfBandwidth),
    m_blockSize(panelColumns(n, blockSize, std::max<Index>(halfBandwidth, 1))),
    m_chunkRows(chunkRows > 0 ? chunkRows : PentadiagonalReduction::chunkRows(std::max<Index>(halfBandwidth, 1))),
    m_trailingRows(trailingRows != 0 ? trailingRows : kTrailingRowBlock),
    m_trailingColumns(trailingColumns != 0 ? trailingColumns : kTrailingColumnBlock),
    m_ldPanel(m_layout.ld()),
    m_ldv(vectorLeadingDimension(n, grid.rows())),
    m_panel(static_cast<std::size_t>(m_ldPanel * m_blockSize)),
    m_ux(static_cast<std::size_t>(m_ldv * m_blockSize)),
    m_uy(static_cast<std::size_t>(m_ldv * m_blockSize)),
    m_vx(static_cast<std::size_t>(m_ldv * m_blockSize)),
    m_vy(static_cast<std::size_t>(m_ldv * m_blockSize)),
    m_diagonal(static_cast<std::size_t>(m_ldv)),
    m_c(static_cast<std::size_t>(std::max<Index>(halfBandwidth, 1))),
    m_redistribution(grid, n, std::max<Index>(halfBandwidth, 1)),
    m_packed(static_cast<std::size_t>(std::max<Index>(halfBandwidth, 1) * m_ldv)),
    m_timed(timed)
{
    if (m_chunkRows != kMultiplyChunk && m_chunkRows != kMultiplyChunk / 2 && m_chunkRows != kMultiplyChunk / 4 &&
        m_chunkRows != kMultiplyChunkMin)
    {
        Log::fail("PentadiagonalReduction: " + std::to_string(m_chunkRows) + " rows per chunk, must be " +
                      std::to_string(kMultiplyChunk) + " / 1, 2, 4 or 8",
                  grid.comm(), 1);
    }
    if (m_trailingRows < 1 || m_trailingColumns < 1)
    {
        Log::fail("PentadiagonalReduction: trailing update blocks of " + std::to_string(m_trailingRows) + " x " +
                      std::to_string(m_trailingColumns) + ", must be positive",
                  grid.comm(), 1);
    }
    if (halfBandwidth < 1 || halfBandwidth > kMaxHalfBandwidth)
    {
        Log::fail("PentadiagonalReduction: half-bandwidth " + std::to_string(halfBandwidth) + ", must be 1 .. " +
                      std::to_string(kMaxHalfBandwidth),
                  grid.comm(), 1);
    }
    m_updateProducts.resize(static_cast<std::size_t>(productCapacity(m_h, m_blockSize)));
    m_products.reserve(static_cast<std::size_t>(productCapacity(m_h, m_blockSize)));
    m_productGroups.reserve(static_cast<std::size_t>(productCapacity(m_h, m_blockSize) + 1));
    m_tupleMatrices.resize(static_cast<std::size_t>(4 * m_h * m_h));
}

Index PentadiagonalReduction::vectorLeadingDimension(Index n, int gridRows)
{
    return CachePadding::leadingDimension(Math::ceilDiv(n, gridRows) + 2, 6, 64, 96);
}

std::size_t PentadiagonalReduction::workspaceBytes(const GridPlace &grid, Index n, Index blockSize,
                                                   Index halfBandwidth)
{
    const Index h = std::max<Index>(halfBandwidth, 1);
    const LocalLayout layout(n, grid.rows, grid.cols, grid.myRow, grid.myCol, blockSize);
    const Index width = panelColumns(n, blockSize, h);
    const Index ldv = vectorLeadingDimension(n, grid.rows);
    const Index panels = Math::ceilDiv(layout.localCols(), kMultiplyPanel);
    const Index products = productCapacity(h, width);
    const Index doubles = layout.ld() * width                       // m_panel
                          + 4 * ldv * width                         // m_ux, m_uy, m_vx, m_vy
                          + ldv                                     // m_diagonal
                          + h                                       // m_c
                          + h * ldv                                 // m_packed
                          + products                                // m_updateProducts
                          + 4 * h * h                               // m_tupleMatrices
                          + h * ldv * std::max<Index>(panels, 1)    // m_panelRows
                          + 2 * h + 1                               // computeReflectors' sums
                          + h * (h + 1);                            // finalise's entries (with the vector's growth)
    return sizeof(double) * static_cast<std::size_t>(doubles) + sizeof(Index) * static_cast<std::size_t>(panels) +
           (sizeof(Product) + sizeof(Index)) * static_cast<std::size_t>(products + 1) +
           2 * sizeof(double *) * static_cast<std::size_t>(h) +  // rowsToColumns' pointers to the group
           VectorRedistribution::workspaceBytes(grid, n, h);
}

Index PentadiagonalReduction::panelCount() const
{
    return m_n > firstBase() ? Math::ceilDiv(m_n - firstBase(), m_blockSize) : 0;
}

void PentadiagonalReduction::initialise(double *a, Index lda, double *d, double *e, Index lde) const
{
    std::fill(d, d + m_n, 0.0);
    for (Index k = 0; k < m_h; ++k)
    {
        std::fill(&e[k * lde], &e[k * lde + m_n], 0.0);
    }

    for (Index g = m_layout.firstOwnDiagonal(0), step = m_layout.diagonalPeriod(); g >= 0 && g < m_n; g += step)
    {
        d[g] = a[m_layout.localRow(g) + m_layout.localCol(g) * lda];
    }

    // The strictly lower triangle: in local column j (global g), the local
    // rows of the global rows g + 1, ... (not the padding rows below the
    // local rows, which the reference zeroes too and nothing reads; D31).
    for (Index j = 0, cols = m_layout.localCols(); j < cols; ++j)
    {
        double *column = &a[j * lda];
        std::fill(column + m_layout.localRowCount(m_layout.globalCol(j) + 1), column + m_layout.localRows(), 0.0);
    }
}

void PentadiagonalReduction::loadPanel(double *a, Index lda, Index base, Index width)
{
    const Index rows = m_layout.localRowCount(base + width);
    for (Index j = m_layout.localColCount(base), end = m_layout.localColCount(base + width); j < end; ++j)
    {
        const double *column = &a[j * lda];
        std::copy(column, column + rows,
                  &m_panel[static_cast<std::size_t>((m_layout.globalCol(j) - base) * m_ldPanel)]);
    }

    // The diagonal of the columns left of the panel's last one.
    for (Index g = m_layout.firstOwnDiagonal(0), step = m_layout.diagonalPeriod(); g >= 0 && g < base + width - 1;
         g += step)
    {
        double &element = a[m_layout.localRow(g) + m_layout.localCol(g) * lda];
        m_diagonal[static_cast<std::size_t>(m_layout.localCol(g))] = element;
        element = 0.0;
    }

    const Index rowsX = Math::ceilDiv(base + width, m_grid.rows());
    const Index rowsY = Math::ceilDiv(base + width, m_grid.cols());
    for (Index k = 0; k < width; ++k)
    {
        std::fill_n(&m_ux[static_cast<std::size_t>(k * m_ldv)], rowsX, 0.0);
        std::fill_n(&m_vx[static_cast<std::size_t>(k * m_ldv)], rowsX, 0.0);
        std::fill_n(&m_uy[static_cast<std::size_t>(k * m_ldv)], rowsY, 0.0);
        std::fill_n(&m_vy[static_cast<std::size_t>(k * m_ldv)], rowsY, 0.0);
    }
}

void PentadiagonalReduction::storePanel(double *a, Index lda, Index base, Index width) const
{
    for (Index j = m_layout.localColCount(base), end = m_layout.localColCount(base + width); j < end; ++j)
    {
        const Index g = m_layout.globalCol(j);
        const double *column = &m_panel[static_cast<std::size_t>((g - base) * m_ldPanel)];
        std::copy(column, column + m_layout.localRowCount(g + 1), &a[j * lda]);
    }

    for (Index g = m_layout.firstOwnDiagonal(0), step = m_layout.diagonalPeriod(); g >= 0 && g < base; g += step)
    {
        const Index localCol = m_layout.localCol(g);
        a[m_layout.localRow(g) + localCol * lda] = m_diagonal[static_cast<std::size_t>(localCol)];
    }
}

void PentadiagonalReduction::finalise(double *a, Index lda, double *d, double *e, Index lde)
{
    // The upper parts of the columns left of the first panel (in the band), on the owners of their elements (the
    // other processes take 0), by part, then column (the order of the sum below).
    const auto takeElement = [&](Index row, Index col) {
        if (m_layout.rowOwner(row) != m_layout.myGridRow() || m_layout.colOwner(col) != m_layout.myGridCol())
        {
            return 0.0;
        }
        double &element = a[m_layout.localRow(row) + m_layout.localCol(col) * lda];
        const double value = element;
        element = 0.0;
        return value;
    };
    std::vector<double> values;
    for (Index k = 0, columns = firstBase(); k < m_h; ++k)
    {
        for (Index c = k + 1; c < columns; ++c)
        {
            e[k * lde + c] = takeElement(c - k - 1, c);
            values.push_back(e[k * lde + c]);
        }
    }

    for (Index g = m_layout.firstOwnDiagonal(0), step = m_layout.diagonalPeriod(); g >= 0 && g < m_n; g += step)
    {
        std::swap(d[g], a[m_layout.localRow(g) + m_layout.localCol(g) * lda]);
    }

    m_timer.lap(m_timings.panel);
    MPI::allreduceInPlace(d, m_n, MPI_SUM, m_grid.comm());
    const auto count = static_cast<Index>(values.size());
    if (count == 1)
    {
        // e(1) alone: the owner of A(0, 1) broadcasts along its grid column, then every process of that grid row
        // along its grid row.
        const int ownerRow = m_layout.rowOwner(0);
        const int ownerCol = m_layout.colOwner(1);
        if (m_grid.myCol() == ownerCol)
        {
            MPI::bcast(&e[1], 1, ownerRow, m_grid.colComm());
        }
        MPI::bcast(&e[1], 1, ownerCol, m_grid.rowComm());
    }
    else if (count > 1)
    {
        MPI::allreduceInPlace(values.data(), count, MPI_SUM, m_grid.comm());
        Index next = 0;
        for (Index k = 0, columns = firstBase(); k < m_h; ++k)
        {
            for (Index c = k + 1; c < columns; ++c)
            {
                e[k * lde + c] = values[static_cast<std::size_t>(next)];
                ++next;
            }
        }
    }
    m_timer.lap(m_timings.communication);

    for (Index k = 0; k < m_h; ++k)
    {
        for (Index c = 0, last = std::min(k, m_n - 1); c <= last; ++c)
        {
            e[k * lde + c] = 0.0;
        }
    }
}

void PentadiagonalReduction::computeReflectors(Index base, Index column, double *e, Index lde)
{
    const Index h = m_h;
    const Index L = column - h + 1;  // the tuple's first column; its reflectors have the rows 0 .. L - 1
    const Index slot = L - base;
    // Column L + k of the tuple: x_k (its rows < L, reflected) and u_k at m_ux, w_k (the panel column), u_k's copy
    // in the column distribution at m_uy, each at the slot + k.
    double *panel = &m_panel[static_cast<std::size_t>(slot * m_ldPanel)];
    double *ux = &m_ux[static_cast<std::size_t>(slot * m_ldv)];
    double *uy = &m_uy[static_cast<std::size_t>(slot * m_ldv)];
    const auto w = [&](Index k) { return &panel[k * m_ldPanel]; };
    const auto x = [&](Index k) { return &ux[k * m_ldv]; };

    // Local row of global row g, or -1 if another grid row owns it or g < 0 (eigen_owner_index).
    const auto ownRow = [this](Index g)
    {
        return g >= 0 && m_layout.rowOwner(g) == m_layout.myGridRow() ? m_layout.localRow(g) : Index{-1};
    };
    // The entry of global row g of a local vector on its owner, 0 elsewhere (summed over the grid column: the value).
    const auto entryAt = [&ownRow](const double *vector, Index g)
    {
        const Index local = ownRow(g);
        return local >= 0 ? vector[local] : 0.0;
    };
    // values summed over the grid column by grid column 0 and broadcast along the grid rows, so that every process
    // has the same bits (as the reference's sums of the pair).
    const auto sumOverGridColumn = [this](double *values, Index count)
    {
        m_timer.lap(m_timings.panel);
        if (m_grid.myCol() == 0)
        {
            MPI::allreduceInPlace(values, count, MPI_SUM, m_grid.colComm());
        }
        MPI::bcast(values, count, 0, m_grid.rowComm());
        m_timer.lap(m_timings.communication);
    };
    // The squared norm of the local rows 0 .. count - 1 of v, scaled by their largest magnitude (as the reference's
    // sums of the pair, so that the squares neither overflow nor underflow before the scale is put back).
    const auto squaredNorm = [](const double *v, Index count)
    {
        double scale = 0.0;
        for (Index j = 0; j < count; ++j)
        {
            scale = std::max(scale, std::abs(v[j]));
        }
        if (scale == 0.0)
        {
            return 0.0;
        }
        double sum = 0.0;
        for (Index j = 0; j < count; ++j)
        {
            const double t = v[j] / scale;
            sum = sum + t * t;
        }
        return sum * (scale * scale);
    };

    // 1. The tuple's panel columns to every process of the grid row (bcastw); x_k := their rows < L.
    const Index rowsToSend = Math::ceilDiv(column, m_grid.rows());
    m_timer.lap(m_timings.panel);
    for (Index k = 0; k < h; ++k)
    {
        MPI::bcast(w(k), rowsToSend, m_layout.colOwner(L + k), m_grid.rowComm());
    }
    m_timer.lap(m_timings.communication);

    const Index rows = m_layout.localRowCount(L);
    for (Index k = 0; k < h; ++k)
    {
        std::copy(w(k), w(k) + rows, x(k));
    }

    // 2. The columns from the last: each one's reflector, then the earlier columns reflected by it.
    // values: the squared norm of the part to eliminate, rows 0 .. p - 1, the pivot entry x_k(p), and the entries
    // below the pivot, rows p + 1 .. L + k - 1 (T's).
    std::vector<double> values(static_cast<std::size_t>(h + 1));
    std::vector<double> products(static_cast<std::size_t>(h));
    for (Index k = h - 1; k >= 0; --k)
    {
        const Index col = L + k;
        const Index p = col - h;  // the pivot row (negative: the column is in the band already)
        double *xk = x(k);
        values[0] = squaredNorm(xk, m_layout.localRowCount(p));
        values[1] = entryAt(xk, p);
        for (Index r = p + 1; r < col; ++r)
        {
            values[static_cast<std::size_t>(1 + r - p)] = r < L ? entryAt(xk, r) : entryAt(w(k), r);
        }
        sumOverGridColumn(values.data(), h + 1);

        // C12: a part to eliminate of squared norm at most m_negligible = (eps max |a_ij|)^2 is rounding residue:
        // no reflector (u = 0, beta = 1), the part dropped and the pivot entry kept as T's entry. Reflecting it
        // anyway led, step by step, to vectors so small that the scalars overflowed (the all-ones matrix). NaN
        // compares false: it propagates.
        const bool reflect = p > 0 && !(values[0] <= m_negligible);
        double sigma = values[1];
        double beta = 1.0;
        if (reflect)
        {
            sigma = -std::copysign(std::sqrt(values[0] + values[1] * values[1]), values[1]);
            const double pivot = values[1] - sigma;
            beta = -pivot * sigma;
            const Index pivotRow = ownRow(p);
            if (pivotRow >= 0)
            {
                xk[pivotRow] = pivot;
            }
        }
        else
        {
            std::fill(xk, xk + rows, 0.0);
            m_dependentColumns += values[0] > 0.0 ? 1 : 0;  // a part dropped, not one that was zero
        }
        // u_k below its pivot: T's now.
        for (Index r = std::max<Index>(p + 1, 0); r < L; ++r)
        {
            const Index row = ownRow(r);
            if (row >= 0)
            {
                xk[row] = 0.0;
            }
        }

        // The entries of T, and the scalar.
        if (p >= 0)
        {
            e[(h - 1) * lde + col] = sigma;
        }
        for (Index r = std::max<Index>(p + 1, 0); r < col; ++r)
        {
            e[(col - r - 1) * lde + col] = values[static_cast<std::size_t>(1 + r - p)];
        }
        m_c[static_cast<std::size_t>(k)] = 1.0 / beta;

        // The earlier columns reflected by it: x_j := x_j - u_k (u_k^T x_j) / beta_k, rows < L.
        if (reflect && k > 0)
        {
            for (Index j = 0; j < k; ++j)
            {
                const double *xj = x(j);
                double product = 0.0;
                for (Index r = 0; r < rows; ++r)
                {
                    product = product + xk[r] * xj[r];
                }
                products[static_cast<std::size_t>(j)] = product;
            }
            sumOverGridColumn(products.data(), k);
            for (Index j = 0; j < k; ++j)
            {
                double *xj = x(j);
                const double s = products[static_cast<std::size_t>(j)] / beta;
                for (Index r = 0; r < rows; ++r)
                {
                    xj[r] = xj[r] - s * xk[r];
                }
            }
        }
    }

    // 3. The panel columns' rows L .. L + k - 1 are T's now (and u's are zero there); u into the panel and to the
    // column distribution.
    for (Index k = 0; k < h; ++k)
    {
        for (Index r = L; r < L + k; ++r)
        {
            const Index row = ownRow(r);
            if (row >= 0)
            {
                x(k)[row] = 0.0;
                w(k)[row] = 0.0;
            }
        }
        std::copy(x(k), x(k) + rows, w(k));
    }
    m_timer.lap(m_timings.panel);
    m_redistribution.rowsToColumns(L + 1, h, ux, m_ldv, uy, m_ldv);  // with its packing: communication
    m_timer.lap(m_timings.communication);
    for (Index k = 0; k < h; ++k)
    {
        m_redistribution.padRows(x(k), L + 1);
    }
}

void PentadiagonalReduction::multiplyMatrix(const double *a, Index lda, Index base, Index column)
{
    const Index h = m_h;
    const Index L = column - h + 1;  // v := A(0 .. L - 1, 0 .. L - 1) u
    const Index slot = L - base;
    const Index columnCount = m_layout.localColCount(L);
    const Index rowLength = Math::ceilDiv(L, m_grid.rows());            // common local length of v (x)
    const Index columnLength = Math::ceilDiv(L + 2, m_grid.cols());     // the reference's y_pos (h = 2)

    // The panels of columns, and the rows each one's last column has above its diagonal.
    const Index panels = Math::ceilDiv(columnCount, kMultiplyPanel);
    const auto rowsSize = static_cast<std::size_t>(h * m_ldv * std::max<Index>(panels, 1));
    if (m_panelRows.size() < rowsSize)
    {
        m_panelRows.resize(rowsSize);
    }
    m_panelRowCounts.resize(static_cast<std::size_t>(panels));
    for (Index q = 0; q < panels; ++q)
    {
        const Index last = std::min(columnCount, (q + 1) * kMultiplyPanel) - 1;
        m_panelRowCounts[static_cast<std::size_t>(q)] = m_layout.localRowCount(m_layout.globalCol(last));
    }

    double *vx = &m_vx[static_cast<std::size_t>(slot * m_ldv)];  // v_k at vx + k m_ldv
    double *packed = m_packed.data();

#pragma omp parallel
    {
        // 1. The panels, the largest (last) ones first: U^T u complete at
        //    their columns, U u in parts; U^T u 0 at the columns beyond.
#pragma omp for schedule(dynamic, 1) nowait
        for (Index q = panels - 1; q >= 0; --q)
        {
            switch (m_chunkRows)
            {
                case kMultiplyChunk:
                    multiplyPanel<kMultiplyChunk>(a, lda, slot, columnCount, q, packed, columnLength);
                    break;
                case kMultiplyChunk / 2:
                    multiplyPanel<kMultiplyChunk / 2>(a, lda, slot, columnCount, q, packed, columnLength);
                    break;
                case kMultiplyChunk / 4:
                    multiplyPanel<kMultiplyChunk / 4>(a, lda, slot, columnCount, q, packed, columnLength);
                    break;
                default:
                    multiplyPanel<kMultiplyChunkMin>(a, lda, slot, columnCount, q, packed, columnLength);
                    break;
            }
        }
#pragma omp for schedule(static)
        for (Index c = columnCount; c < columnLength; ++c)
        {
            for (Index k = 0; k < h; ++k)
            {
                packed[k * columnLength + c] = 0.0;
            }
        }

        // 2. U u: the parts of the panels that reach the row, in panel order (the rows below them 0).
#pragma omp for schedule(static)
        for (Index r = 0; r < rowLength; ++r)
        {
            for (Index k = 0; k < h; ++k)
            {
                double sum = 0.0;
                for (Index q = 0; q < panels; ++q)
                {
                    if (r < m_panelRowCounts[static_cast<std::size_t>(q)])
                    {
                        sum = sum + m_panelRows[static_cast<std::size_t>(h * m_ldv * q + k * m_ldv + r)];
                    }
                }
                vx[k * m_ldv + r] = sum;
            }
        }
    }

    // 3. U^T u over the grid column; added, with D u, at my diagonal elements.
    m_timer.lap(m_timings.multiply);
    MPI::allreduceInPlace(packed, h * columnLength, MPI_SUM, m_grid.colComm());
    m_timer.lap(m_timings.communication);
    const double *uy = &m_uy[static_cast<std::size_t>(slot * m_ldv)];
    for (Index g = m_layout.firstOwnDiagonal(0), step = m_layout.diagonalPeriod(); g >= 0 && g < L; g += step)
    {
        const Index row = m_layout.localRow(g);
        const Index col = m_layout.localCol(g);
        const double d = m_diagonal[static_cast<std::size_t>(col)];
        for (Index k = 0; k < h; ++k)
        {
            double &v = vx[k * m_ldv + row];
            v = v + packed[k * columnLength + col] + d * uy[k * m_ldv + col];
        }
    }

    // 4. v over the grid row, all h vectors in one message.
    for (Index k = 0; k < h; ++k)
    {
        std::copy(&vx[k * m_ldv], &vx[k * m_ldv + rowLength], &packed[k * rowLength]);
    }
    m_timer.lap(m_timings.multiply);
    MPI::allreduceInPlace(packed, h * rowLength, MPI_SUM, m_grid.rowComm());
    m_timer.lap(m_timings.communication);
    for (Index k = 0; k < h; ++k)
    {
        std::copy(&packed[k * rowLength], &packed[(k + 1) * rowLength], &vx[k * m_ldv]);
    }
    m_timer.lap(m_timings.multiply);
}

template <Index ChunkRows>
void PentadiagonalReduction::multiplyPanel(const double *a, Index lda, Index slot, Index columnCount, Index panel,
                                           double *packed, Index columnLength)
{
    const Index h = m_h;
    const double *ux = &m_ux[static_cast<std::size_t>(slot * m_ldv)];  // u_k at ux + k m_ldv
    const double *uy = &m_uy[static_cast<std::size_t>(slot * m_ldv)];
    double *panelRows = &m_panelRows[static_cast<std::size_t>(h * m_ldv * panel)];  // the panel's U u_k
    const auto u = [&](Index k) { return &ux[k * m_ldv]; };
    const auto y = [&](Index k) { return &uy[k * m_ldv]; };
    const auto out = [&](Index k) { return &panelRows[k * m_ldv]; };

    const Index first = panel * kMultiplyPanel;
    const Index last = std::min(columnCount, first + kMultiplyPanel);
    const Index rowCount = m_panelRowCounts[static_cast<std::size_t>(panel)];
    for (Index k = 0; k < h; ++k)
    {
        std::fill(out(k), out(k) + rowCount, 0.0);
    }

    // The rows above column c's diagonal: 0 .. rows(c) - 1 (growing with c).
    const auto rows = [&](Index c) { return m_layout.localRowCount(m_layout.globalCol(c)); };
    // One column's rows from @p from on, all vectors (pairs, then one): its dot products added to w[k * stride].
    const auto column = [&](Index c, Index from, double *w, Index stride)
    {
        const Index count = rows(c) - from;
        const double *ac = &a[c * lda + from];
        for (Index k = 0; k < h; k += 2)
        {
            if (k + 1 < h)
            {
                multiplyColumn(ac, &u(k)[from], &u(k + 1)[from], y(k)[c], y(k + 1)[c], count, &out(k)[from],
                               &out(k + 1)[from], w[k * stride], w[(k + 1) * stride]);
            }
            else
            {
                multiplyColumnSingle(ac, &u(k)[from], y(k)[c], count, &out(k)[from], w[k * stride]);
            }
        }
    };

    double w[kMaxHalfBandwidth * kMultiplyShare];  // a share's dot products, vector k's at k kMultiplyShare
    Index c = first;
    while (c < last)
    {
        // A share: kMultiplyShare columns, fewer (whole groups) at the panel's end, or one.
        const Index width = std::min(kMultiplyShare, (last - c) / kMultiplyGroup * kMultiplyGroup);
        if (width == 0)
        {
            std::fill_n(w, h, 0.0);
            column(c, 0, w, 1);
            for (Index k = 0; k < h; ++k)
            {
                packed[k * columnLength + c] = w[k];
            }
            ++c;
            continue;
        }

        // The rows all the share's columns have, chunk by chunk (each chunk passed by every pair of vectors while
        // it is in the cache), then each column's own further rows.
        std::fill_n(w, h * kMultiplyShare, 0.0);
        const Index common = rows(c);
        for (Index chunk = 0; chunk < common; chunk += ChunkRows)
        {
            const Index count = std::min(common, chunk + ChunkRows) - chunk;
            for (Index k = 0; k < h; k += 2)
            {
                for (Index g = 0; g < width; g += kMultiplyGroup)
                {
                    const double *ag = &a[(c + g) * lda + chunk];
                    if (k + 1 < h)
                    {
                        multiplyGroup(ag, lda, &u(k)[chunk], &u(k + 1)[chunk], &y(k)[c + g], &y(k + 1)[c + g],
                                      count, &out(k)[chunk], &out(k + 1)[chunk], &w[k * kMultiplyShare + g],
                                      &w[(k + 1) * kMultiplyShare + g]);
                    }
                    else
                    {
                        multiplyGroupSingle(ag, lda, &u(k)[chunk], &y(k)[c + g], count, &out(k)[chunk],
                                            &w[k * kMultiplyShare + g]);
                    }
                }
            }
        }
        for (Index j = 1; j < width; ++j)
        {
            column(c + j, common, &w[j], kMultiplyShare);
        }
        for (Index j = 0; j < width; ++j)
        {
            for (Index k = 0; k < h; ++k)
            {
                packed[k * columnLength + c + j] = w[k * kMultiplyShare + j];
            }
        }
        c += width;
    }
}

void PentadiagonalReduction::multiplyGroup(const double *__restrict a, Index lda, const double *__restrict u0,
                                           const double *__restrict u1, const double *y0, const double *y1,
                                           Index count, double *__restrict rows0, double *__restrict rows1,
                                           double *w0, double *w1)
{
    static_assert(kMultiplyGroup == 4, "multiplyGroup is written out for groups of 4 columns");
    const double *__restrict a0 = a;
    const double *__restrict a1 = &a[lda];
    const double *__restrict a2 = &a[2 * lda];
    const double *__restrict a3 = &a[3 * lda];
    const double e0 = y0[0], e1 = y0[1], e2 = y0[2], e3 = y0[3];  // u_0 at the four columns
    const double f0 = y1[0], f1 = y1[1], f2 = y1[2], f3 = y1[3];  // u_1's
    double d00 = 0.0, d01 = 0.0, d02 = 0.0, d03 = 0.0;  // u_0's dot products with the four columns
    double d10 = 0.0, d11 = 0.0, d12 = 0.0, d13 = 0.0;  // u_1's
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

void PentadiagonalReduction::multiplyColumn(const double *__restrict a, const double *__restrict u0,
                                            const double *__restrict u1, double y0, double y1, Index count,
                                            double *__restrict rows0, double *__restrict rows1, double &w0, double &w1)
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

void PentadiagonalReduction::multiplyGroupSingle(const double *__restrict a, Index lda, const double *__restrict u,
                                                 const double *y, Index count, double *__restrict rows, double *w)
{
    static_assert(kMultiplyGroup == 4, "multiplyGroupSingle is written out for groups of 4 columns");
    const double *__restrict a0 = a;
    const double *__restrict a1 = &a[lda];
    const double *__restrict a2 = &a[2 * lda];
    const double *__restrict a3 = &a[3 * lda];
    const double e0 = y[0], e1 = y[1], e2 = y[2], e3 = y[3];  // u at the four columns
    double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;          // u's dot products with the four columns
#pragma omp simd reduction(+ : d0, d1, d2, d3)
    for (Index r = 0; r < count; ++r)
    {
        const double x = u[r];
        const double c0 = a0[r];
        const double c1 = a1[r];
        const double c2 = a2[r];
        const double c3 = a3[r];
        d0 += c0 * x;
        d1 += c1 * x;
        d2 += c2 * x;
        d3 += c3 * x;
        rows[r] += c0 * e0 + c1 * e1 + c2 * e2 + c3 * e3;
    }
    w[0] += d0;
    w[1] += d1;
    w[2] += d2;
    w[3] += d3;
}

void PentadiagonalReduction::multiplyColumnSingle(const double *__restrict a, const double *__restrict u, double y,
                                                  Index count, double *__restrict rows, double &w)
{
    double d = 0.0;
#pragma omp simd reduction(+ : d)
    for (Index r = 0; r < count; ++r)
    {
        d += a[r] * u[r];
        rows[r] += a[r] * y;
    }
    w += d;
}

template <int K>
void PentadiagonalReduction::sumProductGroup(const Product *group, Index begin, Index end, double *sums)
{
    const double *x[K];
    const double *y[K];
    double sum[K];
    for (int q = 0; q < K; ++q)
    {
        x[q] = group[q].x;
        y[q] = group[q].y;
        sum[q] = 0.0;
    }
    for (Index r = begin; r < end; ++r)
    {
        for (int q = 0; q < K; ++q)
        {
            sum[q] = sum[q] + x[q][r] * y[q][r];
        }
    }
    for (int q = 0; q < K; ++q)
    {
        sums[group[q].place] = sums[group[q].place] + sum[q];
    }
}

void PentadiagonalReduction::computeUpdateVectors(Index base, Index width, Index column)
{
    const Index h = m_h;
    const Index L = column - h + 1;  // rows 0 .. L - 1
    const Index slot = L - base;
    const Index previous = width - slot - h;  // columns of the panel's previous tuples, slots slot + h ..
    const Index rows = m_layout.localRowCount(L);
    const double *ux = &m_ux[static_cast<std::size_t>(slot * m_ldv)];  // u_k at ux + k m_ldv
    double *vx = &m_vx[static_cast<std::size_t>(slot * m_ldv)];        // v_k likewise
    const auto u = [&](Index k) { return &ux[k * m_ldv]; };
    const auto v = [&](Index k) { return &vx[k * m_ldv]; };
    const auto uPrevious = [&](Index l) { return &m_ux[static_cast<std::size_t>((slot + h + l) * m_ldv)]; };
    const auto vPrevious = [&](Index l) { return &m_vx[static_cast<std::size_t>((slot + h + l) * m_ldv)]; };
    double *products = m_updateProducts.data();  // see m_updateProducts
    const Index head = productHead(h);
    // The products of previous column l with u_k: v_l^T u_k and u_l^T u_k.
    const auto vlu = [&](Index l, Index k) { return products[head + 2 * h * l + 2 * (h - 1 - k)]; };
    const auto ulu = [&](Index l, Index k) { return products[head + 2 * h * l + 2 * (h - 1 - k) + 1]; };

    // 1. v's padding.
    for (Index k = h - 1; k >= 0; --k)
    {
        m_redistribution.padRows(v(k), L);
    }

    // 2. The products, summed over blocks of rows (each block's sum added in order), in groups of up to four: the
    //    tuple's products in their order, then per previous column, for each pair of k, its four.
    m_products.clear();
    m_productGroups.clear();
    const auto closeGroup = [this]() { m_productGroups.push_back(static_cast<Index>(m_products.size())); };
    m_productGroups.push_back(0);
    for (Index i = 0; i < h; ++i)
    {
        for (Index j = 0; j < h; ++j)
        {
            m_products.push_back({u(i), v(j), i * h + j});
            if (static_cast<Index>(m_products.size()) - m_productGroups.back() == kProductGroup)
            {
                closeGroup();
            }
        }
    }
    for (Index j = 1; j < h; ++j)
    {
        for (Index i = 0; i < j; ++i)
        {
            m_products.push_back({u(j), u(i), h * h + j * (j - 1) / 2 + i});
            if (static_cast<Index>(m_products.size()) - m_productGroups.back() == kProductGroup)
            {
                closeGroup();
            }
        }
    }
    if (static_cast<Index>(m_products.size()) > m_productGroups.back())
    {
        closeGroup();
    }
    for (Index l = 0; l < previous; ++l)
    {
        for (Index k = h - 1; k >= 0; k -= 2)
        {
            const Index place = head + 2 * h * l + 2 * (h - 1 - k);
            m_products.push_back({vPrevious(l), u(k), place});
            m_products.push_back({uPrevious(l), u(k), place + 1});
            if (k >= 1)
            {
                m_products.push_back({vPrevious(l), u(k - 1), place + 2});
                m_products.push_back({uPrevious(l), u(k - 1), place + 3});
            }
            closeGroup();
        }
    }
    const Index count = previous > 0 ? head + 2 * h * previous : tupleProducts(h);
    std::fill_n(products, count, 0.0);
    const auto groups = static_cast<Index>(m_productGroups.size()) - 1;
#pragma omp parallel
    {
        for (Index blockStart = 0; blockStart < rows; blockStart += kProductBlock)
        {
            const Index blockEnd = std::min(rows, blockStart + kProductBlock);
#pragma omp for schedule(static)
            for (Index q = 0; q < groups; ++q)
            {
                const Index first = m_productGroups[static_cast<std::size_t>(q)];
                const Index size = m_productGroups[static_cast<std::size_t>(q + 1)] - first;
                const Product *group = &m_products[static_cast<std::size_t>(first)];
                switch (size)
                {
                    case 4:
                        sumProductGroup<4>(group, blockStart, blockEnd, products);
                        break;
                    case 3:
                        sumProductGroup<3>(group, blockStart, blockEnd, products);
                        break;
                    case 2:
                        sumProductGroup<2>(group, blockStart, blockEnd, products);
                        break;
                    default:
                        sumProductGroup<1>(group, blockStart, blockEnd, products);
                        break;
                }
            }
        }
    }
    m_timer.lap(m_timings.panel);
    MPI::allreduceInPlace(products, count, MPI_SUM, m_grid.colComm());
    m_timer.lap(m_timings.communication);

    // 3. G (symmetric, both triangles), and the updates of the previous tuples: in G, and in v.
    double *g = m_tupleMatrices.data();  // G(i, j) at i + j h
    double *c = &g[h * h];               // C, upper triangular
    double *t = &c[h * h];               // G C^T
    double *m = &t[h * h];               // M, lower triangular
    for (Index i = 0; i < h; ++i)
    {
        g[i + i * h] = products[i * h + i];
        for (Index j = i + 1; j < h; ++j)
        {
            const double value = (products[i * h + j] + products[j * h + i]) / 2;
            g[i + j * h] = value;
            g[j + i * h] = value;
        }
    }
    if (previous > 0)
    {
        for (Index i = 0; i < h; ++i)
        {
            double diagonal = 0.0;
            for (Index l = 0; l < previous; ++l)
            {
                diagonal = diagonal + ulu(l, i) * vlu(l, i);
            }
            g[i + i * h] = g[i + i * h] - 2 * diagonal;
            for (Index j = i + 1; j < h; ++j)
            {
                double first = 0.0;   // sum_l u_l^T u_j v_l^T u_i
                double second = 0.0;  // sum_l u_l^T u_i v_l^T u_j
                for (Index l = 0; l < previous; ++l)
                {
                    first = first + ulu(l, j) * vlu(l, i);
                    second = second + ulu(l, i) * vlu(l, j);
                }
                const double value = g[i + j * h] - (first + second);
                g[i + j * h] = value;
                g[j + i * h] = value;
            }
        }

        // v := v - (U V^T + V U^T) u: per element, the previous columns two at a time (then one), each one sum of
        // their terms added to v (the reference's arithmetic at h = 2); in passes over blocks of rows, two v_k at a
        // time.
#pragma omp parallel for schedule(static)
        for (Index block = 0; block < rows; block += kUpdateRowBlock)
        {
            const Index end = std::min(rows, block + kUpdateRowBlock);
            for (Index k = h - 1; k >= 0; k -= 2)
            {
                const bool pair = k >= 1;
                double *__restrict vS = v(k);
                double *__restrict vF = pair ? v(k - 1) : nullptr;
                Index l = 0;
                for (; l + 1 < previous; l += 2)
                {
                    const double *__restrict ul0 = uPrevious(l);
                    const double *__restrict vl0 = vPrevious(l);
                    const double *__restrict ul1 = uPrevious(l + 1);
                    const double *__restrict vl1 = vPrevious(l + 1);
                    const double s0v = vlu(l, k), s0u = ulu(l, k), s1v = vlu(l + 1, k), s1u = ulu(l + 1, k);
                    if (pair)
                    {
                        const double f0v = vlu(l, k - 1), f0u = ulu(l, k - 1);
                        const double f1v = vlu(l + 1, k - 1), f1u = ulu(l + 1, k - 1);
                        for (Index r = block; r < end; ++r)
                        {
                            const double ws = -ul0[r] * s0v - vl0[r] * s0u - ul1[r] * s1v - vl1[r] * s1u;
                            const double wf = -ul0[r] * f0v - vl0[r] * f0u - ul1[r] * f1v - vl1[r] * f1u;
                            vS[r] = vS[r] + ws;
                            vF[r] = vF[r] + wf;
                        }
                    }
                    else
                    {
                        for (Index r = block; r < end; ++r)
                        {
                            const double ws = -ul0[r] * s0v - vl0[r] * s0u - ul1[r] * s1v - vl1[r] * s1u;
                            vS[r] = vS[r] + ws;
                        }
                    }
                }
                if (l < previous)
                {
                    const double *__restrict ul0 = uPrevious(l);
                    const double *__restrict vl0 = vPrevious(l);
                    const double s0v = vlu(l, k), s0u = ulu(l, k);
                    for (Index r = block; r < end; ++r)
                    {
                        const double ws = -ul0[r] * s0v - vl0[r] * s0u;
                        vS[r] = vS[r] + ws;
                    }
                    if (pair)
                    {
                        const double f0v = vlu(l, k - 1), f0u = ulu(l, k - 1);
                        for (Index r = block; r < end; ++r)
                        {
                            const double wf = -ul0[r] * f0v - vl0[r] * f0u;
                            vF[r] = vF[r] + wf;
                        }
                    }
                }
            }
        }
    }

    // 4. C: C(k, k) = c_k, C(i, j) = sum_{m = i .. j - 1} (-c_j C(i, m)) u_m^T u_j; then G C^T, S = C G C^T,
    //    M = the lower triangle of S's symmetric part with its diagonal halved; v := v C^T - U M.
    //    Each sum of products has its first two terms in one expression, and the off-diagonal M with a one-term
    //    lower part adds that product to the upper part, as the reference's expressions at h = 2: so a compiler
    //    that contracts a * b + c into an FMA within an expression (clang's default) fuses the same products.
    const auto uu = [&](Index i, Index j) { return products[h * h + j * (j - 1) / 2 + i]; };  // u_i^T u_j, i < j
    for (Index j = 0; j < h; ++j)
    {
        const double cj = m_c[static_cast<std::size_t>(j)];
        c[j + j * h] = cj;
        for (Index i = 0; i < j; ++i)
        {
            double sum = -cj * c[i + i * h] * uu(i, j);
            for (Index k = i + 1; k < j; ++k)
            {
                sum = sum + -cj * c[i + k * h] * uu(k, j);
            }
            c[i + j * h] = sum;
        }
        for (Index i = j + 1; i < h; ++i)
        {
            c[i + j * h] = 0.0;
        }
    }
    // (G C^T)(i, j) = sum_{k = j .. h - 1} G(i, k) C(j, k).
    for (Index j = 0; j < h; ++j)
    {
        for (Index i = 0; i < h; ++i)
        {
            double sum = 0.0;
            if (j + 1 < h)
            {
                sum = g[i + j * h] * c[j + j * h] + g[i + (j + 1) * h] * c[j + (j + 1) * h];
            }
            else
            {
                sum = g[i + j * h] * c[j + j * h];
            }
            for (Index k = j + 2; k < h; ++k)
            {
                sum = sum + g[i + k * h] * c[j + k * h];
            }
            t[i + j * h] = sum;
        }
    }
    // S(i, j) = sum_{k = i .. h - 1} C(i, k) (G C^T)(k, j).
    const auto entryS = [&](Index i, Index j)
    {
        double sum = 0.0;
        if (i + 1 < h)
        {
            sum = c[i + i * h] * t[i + j * h] + c[i + (i + 1) * h] * t[i + 1 + j * h];
        }
        else
        {
            sum = c[i + i * h] * t[i + j * h];
        }
        for (Index k = i + 2; k < h; ++k)
        {
            sum = sum + c[i + k * h] * t[k + j * h];
        }
        return sum;
    };
    // M(j, j) = S(j, j) / 2, M(i, j) = (S(i, j) + S(j, i)) / 2 for i > j.
    for (Index j = 0; j < h; ++j)
    {
        m[j + j * h] = entryS(j, j) / 2;
        for (Index i = j + 1; i < h; ++i)
        {
            const double upper = entryS(j, i);
            if (i + 1 == h)
            {
                m[i + j * h] = (c[i + i * h] * t[i + j * h] + upper) / 2;  // S(i, j) has one term
            }
            else
            {
                m[i + j * h] = (entryS(i, j) + upper) / 2;
            }
        }
    }
    // v_j := sum_{k = j .. h - 1} v_k C(j, k) - sum_{i = j .. h - 1} u_i M(i, j), in place by ascending j (v_j is
    // not read after it is written); per element one term at a time, in passes over blocks of rows.
#pragma omp parallel for schedule(static)
    for (Index block = 0; block < rows; block += kUpdateRowBlock)
    {
        const Index end = std::min(rows, block + kUpdateRowBlock);
        for (Index j = 0; j < h; ++j)
        {
            double *__restrict vj = v(j);
            const double cjj = c[j + j * h];
            if (j + 1 < h)
            {
                const double *__restrict vNext = v(j + 1);
                const double cNext = c[j + (j + 1) * h];
                for (Index r = block; r < end; ++r)
                {
                    vj[r] = vj[r] * cjj + vNext[r] * cNext;
                }
            }
            else
            {
                for (Index r = block; r < end; ++r)
                {
                    vj[r] = vj[r] * cjj;
                }
            }
            for (Index k = j + 2; k < h; ++k)
            {
                const double *__restrict vk = v(k);
                const double cjk = c[j + k * h];
                for (Index r = block; r < end; ++r)
                {
                    vj[r] = vj[r] + vk[r] * cjk;
                }
            }
            for (Index i = j; i < h; ++i)
            {
                const double *__restrict ui = u(i);
                const double mij = m[i + j * h];
                for (Index r = block; r < end; ++r)
                {
                    vj[r] = vj[r] - ui[r] * mij;
                }
            }
        }
    }

    // 5. v to the column distribution; padding.
    m_redistribution.rowsToColumns(L, h, vx, m_ldv, &m_vy[static_cast<std::size_t>(slot * m_ldv)], m_ldv);
    for (Index k = h - 1; k >= 0; --k)
    {
        m_redistribution.padRows(v(k), L);
    }
}

void PentadiagonalReduction::updatePanel(Index base, Index column)
{
    const Index h = m_h;
    const Index L = column - h + 1;
    const Index slot = L - base;
    const Index rows = m_layout.localRowCount(L);
    const Index firstColumn = m_layout.localColCount(base);
    const Index endColumn = m_layout.localColCount(L);  // global columns base .. L - 1
    const double *ux = &m_ux[static_cast<std::size_t>(slot * m_ldv)];  // u_k, v_k at k m_ldv
    const double *vx = &m_vx[static_cast<std::size_t>(slot * m_ldv)];
    const double *uy = &m_uy[static_cast<std::size_t>(slot * m_ldv)];
    const double *vy = &m_vy[static_cast<std::size_t>(slot * m_ldv)];

#pragma omp parallel for schedule(static)
    for (Index c = firstColumn; c < endColumn; ++c)
    {
        double *__restrict w = &m_panel[static_cast<std::size_t>((m_layout.globalCol(c) - base) * m_ldPanel)];
        // Two reflectors per pass, from the last; then the first alone for odd h.
        Index k = h - 1;
        for (; k >= 1; k -= 2)
        {
            const double *__restrict uxS = &ux[k * m_ldv];
            const double *__restrict vxS = &vx[k * m_ldv];
            const double *__restrict uxF = &ux[(k - 1) * m_ldv];
            const double *__restrict vxF = &vx[(k - 1) * m_ldv];
            const double ySv = vy[k * m_ldv + c];
            const double ySu = uy[k * m_ldv + c];
            const double yFv = vy[(k - 1) * m_ldv + c];
            const double yFu = uy[(k - 1) * m_ldv + c];
            for (Index r = 0; r < rows; ++r)
            {
                w[r] = w[r] - uxS[r] * ySv - vxS[r] * ySu - uxF[r] * yFv - vxF[r] * yFu;
            }
        }
        if (k == 0)
        {
            const double *__restrict uxF = ux;
            const double *__restrict vxF = vx;
            const double yFv = vy[c];
            const double yFu = uy[c];
            for (Index r = 0; r < rows; ++r)
            {
                w[r] = w[r] - uxF[r] * yFv - vxF[r] * yFu;
            }
        }
    }
}

void PentadiagonalReduction::updateTrailingMatrix(double *a, Index lda, Index base, Index width)
{
    // The blocks (first local row, rows, first local column, columns) in
    // the reference's order; the reference's loop bounds translated to
    // 0-based local indices (its loop_end(g) = localCount(g), loop_start(g)
    // = localCount(g - 1)).
    std::vector<std::array<Index, 4>> blocks;
    const Index columnEnd = m_layout.localColCount(base);
    for (Index c0 = 0; c0 < columnEnd; c0 += m_trailingColumns)
    {
        const Index c1 = std::min(c0 + m_trailingColumns, columnEnd);
        const Index rowEnd = m_layout.localRowCount(m_layout.globalCol(c1 - 1) + 1);
        for (Index r0 = 0; r0 < rowEnd; r0 += m_trailingRows)
        {
            const Index r1 = std::min(r0 + m_trailingRows, rowEnd);
            const Index first = std::max(c0, m_layout.localColCount(m_layout.globalRow(r0)));
            if (first < c1)
            {
                blocks.push_back({r0, r1 - r0, first, c1 - first});
            }
        }
    }

    const MPI_Comm comm = m_grid.comm();
    const Lapack::Int blasK = Lapack::toInt(width, "PentadiagonalReduction: panel width", comm);
    const Lapack::Int blasLda = Lapack::toInt(lda, "PentadiagonalReduction: lda", comm);
    const Lapack::Int blasLdv = Lapack::toInt(m_ldv, "PentadiagonalReduction: ldv", comm);
    const double one = 1.0;
    const double minusOne = -1.0;
    const double *ux = m_ux.data();
    const double *uy = m_uy.data();
    const double *vx = m_vx.data();
    const double *vy = m_vy.data();
    const Index count = static_cast<Index>(blocks.size());

#pragma omp parallel for schedule(static, 1)
    for (Index b = 0; b < count; ++b)
    {
        const auto [r0, rows, c0, cols] = blocks[static_cast<std::size_t>(b)];
        const Lapack::Int blasRows = static_cast<Lapack::Int>(rows);
        const Lapack::Int blasCols = static_cast<Lapack::Int>(cols);
        double *block = &a[r0 + c0 * lda];
        dgemm_("N", "T", &blasRows, &blasCols, &blasK, &minusOne, &ux[r0], &blasLdv, &vy[c0], &blasLdv, &one, block,
               &blasLda, 1, 1);
        dgemm_("N", "T", &blasRows, &blasCols, &blasK, &minusOne, &vx[r0], &blasLdv, &uy[c0], &blasLdv, &one, block,
               &blasLda, 1, 1);
    }
}

void PentadiagonalReduction::reduce(double *a, Index lda, double *d, double *e, Index lde)
{
    // The parts' times (m_timings; see m_timer): each lap is the time since the previous one.
    m_timings = PentaSolver::ReductionTimings{};
    m_timer = Timer(m_timed);

    // C12: max |a_ij| over the upper triangle (what the reduction reads), for the threshold below which a
    // vector counts as zero.
    double largest = 0.0;
    for (Index j = 0, cols = m_layout.localCols(); j < cols; ++j)
    {
        const double *column = &a[j * lda];
        const Index rows = m_layout.localRowCount(m_layout.globalCol(j) + 1);
        for (Index i = 0; i < rows; ++i)
        {
            largest = std::max(largest, std::abs(column[i]));
        }
    }
    m_timer.lap(m_timings.panel);
    MPI::allreduceInPlace(&largest, 1, MPI_MAX, m_grid.comm());
    m_timer.lap(m_timings.communication);
    const double scale = std::numeric_limits<double>::epsilon() * largest;
    m_negligible = scale * scale;
    m_dependentColumns = 0;

    initialise(a, lda, d, e, lde);
    for (Index panel = panelCount() - 1; panel >= 0; --panel)
    {
        const Index base = panelBase(panel);
        const Index width = panelWidth(panel);
        loadPanel(a, lda, base, width);
        // The tuples from the right; column is the last column of a tuple.
        for (Index column = base + width - 1, first = base + m_h - 1; column >= first; column -= m_h)
        {
            computeReflectors(base, column, e, lde);
            m_timer.lap(m_timings.panel);
            multiplyMatrix(a, lda, base, column);
            computeUpdateVectors(base, width, column);
            updatePanel(base, column);
        }
        storePanel(a, lda, base, width);
        m_timer.lap(m_timings.panel);
        updateTrailingMatrix(a, lda, base, width);
        m_timer.lap(m_timings.trailing);
    }
    finalise(a, lda, d, e, lde);
    m_timer.lap(m_timings.panel);
    m_timer = Timer(false);
}

}  // namespace EigenExa
