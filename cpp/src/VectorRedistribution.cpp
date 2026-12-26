/**
 * @file VectorRedistribution.cpp
 * @brief Row-to-column redistribution of vectors (see VectorRedistribution.hpp).
 */
#include "VectorRedistribution.hpp"

#include "Log.hpp"
#include "MPI.hpp"
#include "Math.hpp"
#include "ProcessGrid.hpp"
#include "SolverLayout.hpp"

#include <algorithm>
#include <numeric>
#include <string>

namespace EigenExa
{

VectorRedistribution::VectorRedistribution(const ProcessGrid &grid, Index maxLength, Index maxVectors) :
    m_grid(grid),
    m_maxVectors(maxVectors),
    m_period(std::lcm(Index{grid.rows()}, Index{grid.cols()})),
    m_firstShared(static_cast<std::size_t>(grid.rows())),
    m_counts(static_cast<std::size_t>(grid.rows())),
    m_displacements(static_cast<std::size_t>(grid.rows()))
{
    int sources = 0;
    for (std::size_t row = 0, end = m_firstShared.size(); row < end; ++row)
    {
        m_firstShared[row] =
            SolverLayout::firstDiagonal(grid.rows(), grid.cols(), static_cast<int>(row), grid.myCol());
        if (m_firstShared[row] >= 0)
        {
            ++sources;
            m_singleSource = static_cast<int>(row);
        }
    }
    if (sources > 1)
    {
        m_singleSource = -1;
        m_send.resize(static_cast<std::size_t>(maxVectors * Math::ceilDiv(maxLength, m_period)));
    }
    m_receive.resize(static_cast<std::size_t>(maxVectors * Math::ceilDiv(maxLength, grid.cols())));
}

std::size_t VectorRedistribution::workspaceBytes(const GridPlace &grid, Index maxLength, Index maxVectors)
{
    const Index period = std::lcm(Index{grid.rows}, Index{grid.cols});
    const Index doubles =
        maxVectors * Math::ceilDiv(maxLength, period) + maxVectors * Math::ceilDiv(maxLength, grid.cols);
    return sizeof(double) * static_cast<std::size_t>(doubles) + 3 * sizeof(Index) * static_cast<std::size_t>(grid.rows);
}

Index VectorRedistribution::sharedCount(std::size_t row, Index length) const
{
    const Index first = m_firstShared[row];
    return first >= 0 ? Math::cyclicCount(length, m_period, first) : 0;
}

void VectorRedistribution::pack(Index length, Index count, const double *const *x, double *packed) const
{
    const Index rows = m_grid.rows();
    const auto myRow = static_cast<std::size_t>(m_grid.myRow());
    const Index first = m_firstShared[myRow];
    const Index shared = sharedCount(myRow, length);
    for (Index v = 0; v < count; ++v)
    {
        const double *vector = x[v];
        double *target = &packed[v * shared];
        for (Index k = 0; k < shared; ++k)
        {
            target[k] = vector[(first + k * m_period) / rows];
        }
    }
}

void VectorRedistribution::rowsToColumns(Index length, const double *x0, const double *x1, double *y0,
                                         double *y1)
{
    const double *const x[2] = {x0, x1};
    double *const y[2] = {y0, y1};
    redistribute(length, 2, x, y);
}

void VectorRedistribution::rowsToColumns(Index length, Index count, const double *x, Index ldx, double *y,
                                         Index ldy)
{
    std::vector<const double *> xs(static_cast<std::size_t>(count));
    std::vector<double *> ys(static_cast<std::size_t>(count));
    for (Index v = 0; v < count; ++v)
    {
        xs[static_cast<std::size_t>(v)] = &x[v * ldx];
        ys[static_cast<std::size_t>(v)] = &y[v * ldy];
    }
    redistribute(length, count, xs.data(), ys.data());
}

void VectorRedistribution::redistribute(Index length, Index count, const double *const *x, double *const *y)
{
    if (count < 1 || count > m_maxVectors)
    {
        Log::fail("VectorRedistribution: " + std::to_string(count) + " vectors, at most " +
                      std::to_string(m_maxVectors) + " prepared",
                  m_grid.comm(), 1);
    }
    const std::size_t rows = m_firstShared.size();
    const Index cols = m_grid.cols();

    Index displacement = 0;
    for (std::size_t row = 0; row < rows; ++row)
    {
        m_counts[row] = count * sharedCount(row, length);
        m_displacements[row] = displacement;
        displacement += m_counts[row];
    }

    if (m_singleSource >= 0)
    {
        if (m_grid.myRow() == m_singleSource)
        {
            pack(length, count, x, m_receive.data());
        }
        if (rows > 1)
        {
            MPI::bcast(m_receive.data(), m_counts[static_cast<std::size_t>(m_singleSource)], m_singleSource,
                       m_grid.colComm());
        }
    }
    else
    {
        pack(length, count, x, m_send.data());
        MPI::allgatherv(m_send.data(), m_receive.data(), m_counts.data(), m_displacements.data(),
                        m_grid.colComm());
    }

    for (std::size_t row = 0; row < rows; ++row)
    {
        const Index shared = m_counts[row] / count;
        const Index received = m_displacements[row];  // in m_receive; the segment may be empty at its end
        for (Index v = 0; v < count; ++v)
        {
            double *vector = y[v];
            const double *source = &m_receive[static_cast<std::size_t>(received + v * shared)];
            for (Index k = 0; k < shared; ++k)
            {
                vector[(m_firstShared[row] + k * m_period) / cols] = source[k];
            }
        }
    }

    for (Index v = 0; v < count; ++v)
    {
        padColumns(y[v], length);
    }
}

void VectorRedistribution::padRows(double *x, Index length) const
{
    const Index rows = m_grid.rows();
    std::fill(x + Math::cyclicCount(length, rows, m_grid.myRow()), x + Math::ceilDiv(length, rows), 0.0);
}

void VectorRedistribution::padColumns(double *y, Index length) const
{
    const Index cols = m_grid.cols();
    std::fill(y + Math::cyclicCount(length, cols, m_grid.myCol()), y + Math::ceilDiv(length, cols), 0.0);
}

}  // namespace EigenExa
