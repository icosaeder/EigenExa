/**
 * @file TestBands.hpp
 * @brief Test matrices T, symmetric bands of half-bandwidth h (2: the
 *        pentadiagonal T), with reference eigenvalues (optimisation.md, 5.1,
 *        P4; moved here from test_band_eigensolver in step S2, for the tests
 *        of the eigensolvers for T and of their kernels; any h since N6b2c).
 *
 * The matrices, for a size n:
 *  - reduced: A of a known spectrum (KnownSpectrumMatrix, every family of
 *    Spectrum::families(), and MinMatrix), and the random test matrix
 *    (TestMatrix, seed 1), reduced to T by PentadiagonalReduction as in
 *    PentaSolver::solve. Reference eigenvalues: those of A (prescribed, or
 *    LAPACK's DSYEVD of A for the random one), i.e. T's up to the rounding
 *    errors of the reduction;
 *  - direct: T of half-bandwidth h (2 unless given) generated band by band
 *    (random entries from TestMatrix, seed 2: T(i, i+k) = element(i, i+k)):
 *    random; tridiagonal (all but the first off-diagonal 0); split (the
 *    couplings across the D&C's leaves of 64 rows 0: T(i, i+k) where a
 *    leaf ends after one of the rows i .. i+k-1); deflating (diagonal 1,
 *    couplings 1e-15); clustered (diagonal -1, 0 or 1, couplings 1e-10);
 *    glued (blocks of 21 rows with diagonal |10 - position| and couplings 1,
 *    glued by 1e-8, every coupling across a block's end: the glued
 *    Wilkinson-type matrix of the prototype, 6.3); identity; zero diagonal
 *    with couplings 1; sawtooth and dimerised (S8b; optimisation.md, B3.7
 *    1e, prototype/adversary.py: Wilkinson's W+ repeated, built against the
 *    safety net of route P): the diagonal rises and falls between 0 and 30
 *    with couplings 1 (for h = 2 only the first off-diagonal, f = 0: the
 *    tridiagonal W+; for h > 2 all h), each peak holding eigenvectors that
 *    see the next peak only through a valley (for h = 2 about
 *    1 / (30!)^2 = 1e-65, so every level of the peaks is a cluster closer
 *    than any fixed precision; wider bands couple the peaks more strongly);
 *    sawtooth with valleys of half-length 30, dimerised with valleys of
 *    half-length 22 whose bottoms are raised by 10 in every other one (the
 *    peaks pair up, a level splits into two bands), cut off after n rows.
 *    For h = 2 the matrices before N6b2c, bit for bit. Reference
 *    eigenvalues: DSYEVD of the dense T.
 *  - also sawtooth(m, k) and dimerised(peaks), the whole matrices of the
 *    prototype (n = 2 m k + 1; dimerised(24): n = 1073).
 * The reduced matrices need the process grid (the reduction is collective);
 * every process gets the same T.
 */
#pragma once

#include "BandKernels.hpp"
#include "ProcessGrid.hpp"

#include "EigenExa/Types.hpp"

#include <string>
#include <vector>

namespace EigenExa::Testing
{

/// Band test matrices with reference eigenvalues (static members only).
class TestBands
{
public:
    /// One T: d[i] = T(i, i), o[k-1][i] = T(i, i+k) for k = 1 .. h, n each, zero-padded.
    struct Band
    {
        std::string name;
        Index n = 0;
        int h = 2;
        std::vector<double> d;
        std::vector<std::vector<double>> o;  ///< h off-diagonals (for h = 2: e = o[0], f = o[1])
        std::vector<double> lambda;          ///< The reference eigenvalues, ascending

        /// The kernels' view of T.
        EigenExa::Band view() const
        {
            EigenExa::Band band;
            band.n = n;
            band.h = h;
            band.d = d.data();
            for (int k = 0; k < h; ++k)
            {
                band.o[static_cast<std::size_t>(k)] = o[static_cast<std::size_t>(k)].data();
            }
            return band;
        }

        /**
         * The subdiagonals in the layout of DivideAndConquer::solve (h = 2
         * only): 2 lde doubles, e[i] = T(i, i+1) and e[lde + i] = T(i, i+2),
         * zero-padded.
         */
        std::vector<double> subdiagonals(Index lde) const;
    };

    TestBands() = delete;

    /// Block size of the reduction (PentaSolver's default).
    static constexpr Index kReductionBlockSize = 48;

    /// Block size of the back-transformation (PentaSolver's default; enters LocalLayout).
    static constexpr Index kBackTransformBlockSize = 128;

    /// The names of the direct kinds.
    static std::vector<std::string> directKinds();

    /**
     * The direct T of kind @p kind (directKinds()), size n and half-bandwidth
     * @p h, with DSYEVD's eigenvalues; named the kind, followed by ", h = h"
     * for h > 2.
     */
    static Band direct(const std::string &kind, Index n, int h = 2);

    /**
     * @brief T of the symmetric A whose local part @p a (layout of @p grid,
     *        leading dimension @p ld) is overwritten: PentadiagonalReduction,
     *        then the subdiagonals as PentaSolver::solve passes them on.
     *        Collective. The reference eigenvalues are left empty.
     */
    static Band reduce(const ProcessGrid &grid, Index n, std::vector<double> &a, Index ld, const std::string &name);

    /// Every matrix of size n: the reduced ones, then the direct ones. Collective.
    static std::vector<Band> all(const ProcessGrid &grid, Index n);

    /// Wilkinson's W+ repeated: diagonal m - |i mod 2m - m|, i = 0 .. 2 m k, couplings 1 ("sawtooth m x k").
    static Band sawtooth(Index m, Index k);

    /**
     * Peaks of 30 separated by valleys of half-length 22, the bottoms of the
     * 1st, 3rd, ... valley raised by 10, falling to 0 at both ends; couplings
     * 1 ("dimerised <peaks> peaks"; prototype/adversary.py, dimerised).
     */
    static Band dimerised(Index peaks);

    /// The dense n x n T, column-major.
    static std::vector<double> dense(const Band &band);

    /// T's eigenvalues by DSYEVD of the dense T, ascending.
    static std::vector<double> eigenvalues(const Band &band);

private:
    /// The diagonal of dimerised(peaks); without the falling end if not @p fallingEnd.
    static std::vector<double> dimerisedDiagonal(Index peaks, bool fallingEnd);

    /**
     * The band of diagonal @p d and half-bandwidth @p h with couplings 1
     * (zero-padded): for h = 2 only e (f = 0), for h > 2 all h
     * off-diagonals; and its eigenvalues.
     */
    static Band withUnitCouplings(const std::string &name, const std::vector<double> &d, int h = 2);
};

}  // namespace EigenExa::Testing
