/**
 * @file PentadiagonalKernels.hpp
 * @brief The kernels of route P on the pentadiagonal T (library-internal;
 *        optimisation.md, 6.4, L4, step S2): since N6b1 the kernels of
 *        BandKernels.hpp for the half-bandwidth 2, under their old names
 *        and with T as the three arrays d, e, f.
 *
 * BandKernels<2> performs the operations of the kernels that were here, in
 * their order (the file comment of BandKernels.hpp has their description:
 * the elimination with partial pivoting, the count by Sturm's theorem,
 * pivmin, the accuracy, the batched count). This header keeps BI2's and the
 * tests' calls as they were until the BI2 stage works on a band of any
 * half-bandwidth (N6b2).
 */
#pragma once

#include "BandKernels.hpp"

#include "EigenExa/Types.hpp"

namespace EigenExa
{

/**
 * @brief The symmetric pentadiagonal T as three arrays (a view; the arrays
 *        are not owned): d[i] = T(i, i), e[i] = T(i, i+1), f[i] = T(i, i+2).
 *
 * The arrays have n elements each and are zero-padded: e[n-1] = 0 and
 * f[n-2] = f[n-1] = 0 (the kernels read them as the entries of row r beyond
 * the matrix, which must be zero). This is the layout of the subdiagonals
 * that PentaSolver hands to its eigensolver (e and e + lde).
 */
struct PentadiagonalBand
{
    Index n = 0;
    const double *d = nullptr;
    const double *e = nullptr;
    const double *f = nullptr;

    /// The same T as a band of half-bandwidth 2.
    SymmetricBand<2> band() const { return {n, d, {e, f}}; }
};

/// The factors of T - x I from PentadiagonalKernels::factorise, for solves.
template <class Real>
using PentadiagonalFactors = BandFactors<Real, 2>;

/// The kernels on the pentadiagonal T: BandKernels<2> (stateless: static members only).
class PentadiagonalKernels
{
private:
    using Kernels = BandKernels<2>;

public:
    PentadiagonalKernels() = delete;

    /// |x| for the number types.
    template <class Real>
    static Real magnitude(const Real &x)
    {
        return Kernels::magnitude(x);
    }

    /// BandKernels<2>::eliminate.
    template <class Real>
    static Index eliminate(const PentadiagonalBand &band, const Real &x, const Real &pivmin,
                           PentadiagonalFactors<Real> *factors)
    {
        return Kernels::eliminate<Real>(band.band(), x, pivmin, factors);
    }

    /// BandKernels<2>::count.
    template <class Real>
    static Index count(const PentadiagonalBand &band, const Real &x, const Real &pivmin)
    {
        return Kernels::count<Real>(band.band(), x, pivmin);
    }

    /// BandKernels<2>::countBatch.
    template <class Real, int W>
    static void countBatch(const PentadiagonalBand &band, const Real *x, const Real &pivmin, Index *below)
    {
        Kernels::countBatch<Real, W>(band.band(), x, pivmin, below);
    }

    /// BandKernels<2>::factorise.
    template <class Real>
    static Index factorise(const PentadiagonalBand &band, const Real &x, const Real &pivmin,
                           PentadiagonalFactors<Real> &factors)
    {
        return Kernels::factorise<Real>(band.band(), x, pivmin, factors);
    }

    /// BandKernels<2>::solve.
    template <class Real>
    static void solve(const PentadiagonalFactors<Real> &factors, Real *b)
    {
        Kernels::solve<Real>(factors, b);
    }

    /// BandKernels<2>::apply.
    template <class Real>
    static void apply(const PentadiagonalBand &band, const Real *z, Real *y)
    {
        Kernels::apply<Real>(band.band(), z, y);
    }

    /// BandKernels<2>::rayleigh.
    template <class Real>
    static void rayleigh(const PentadiagonalBand &band, const Real *z, Real &zTz, Real &zz)
    {
        Kernels::rayleigh<Real>(band.band(), z, zTz, zz);
    }
};

}  // namespace EigenExa
