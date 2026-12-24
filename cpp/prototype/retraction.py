"""Prototype of step R1 (optimisation.md, N6b2c): the count of eigenvalues
of a symmetric band matrix below a shift by Kaufman's retraction algorithm,
in the explicit form, against the present (Wilkinson's) count.

L. Kaufman, "The retraction algorithm for factoring banded symmetric
matrices", Numer. Linear Algebra Appl. 14 (2007) 237-254.

The algorithm reduces A (half-bandwidth m) by congruences to a block
diagonal D of 1x1 and 2x2 blocks (Bunch-Kaufman's algorithm D):

  1. lambda = max |a_i1| (i = 2 .. m+1), r its (first) row.
  2. |a11| >= alpha lambda: a 1x1 pivot.
  3. sigma = max |a_ir| over the whole column r (its diagonal included).
  4. alpha lambda^2 <= |a11| sigma: a 1x1 pivot.
  5. Otherwise rows and columns 2 and r are interchanged and a 2x2 pivot
     on rows 1, 2 is used. Its determinant is negative: |a11 a_rr| <= |a11|
     sigma < alpha lambda^2, so the block has one negative eigenvalue.
  6. After a 2x2 pivot with rho = r - p >= 3 (p the pivot's first row) the
     Schur complement leaves entries outside the band. In the reduced
     matrix (indices from 0 at p + 2) they lie in the columns j = 0 ..
     rho-3 and the rows m+1 .. rho+m-2 and are y2[i] z2[j] (y2 the pivot's
     second column of Y, z2 the second row of Z = E^-1 Y^T), so of rank 1;
     column rho-2 (where the old row p+1 went) holds y2[i] z2[rho-2] in the
     same rows. The congruences in the planes (j, rho-2), j = 0 .. rho-3,
     col_j -= (z2[j] / z2[rho-2]) col_rho-2 (and the same on the rows),
     after an interchange of j and rho-2 when |z2[j]| > |z2[rho-2]|
     (stabilized elementary transformations), remove them: the band is
     restored. The paper finds them from Z, as here; the fill is formed
     (the explicit form), and what rounding leaves of it is set to zero.

The count: the negative 1x1 pivots plus the 2x2 pivots (Sylvester's law).
Every rounding error of a step is a symmetric perturbation (one triangle is
computed, the other mirrored; the residue of the fill is set to zero), so
the count is the inertia of A + E for a symmetric E; with W the inverse of
the product of the congruences, E = W D W^T - A, measured here.

The same code runs on float64 and, on numpy arrays of Fraction, in exact
rational arithmetic, where every step can be checked exactly.

Usage:  python3 retraction.py exact | random | ones | search | all
"""

import argparse
import multiprocessing
import sys
import time
from fractions import Fraction

import numpy as np

HALF_BANDWIDTHS = (2, 3, 4, 6, 8, 12, 16, 24, 32)
EPS = np.finfo(np.float64).eps / 2          # unit roundoff u = 2^-53
ALPHA = 1.0 / 3.0                           # Kaufman's alpha (section 3)
ALPHA_BUNCH_KAUFMAN = (1.0 + np.sqrt(17.0)) / 8.0   # 0.6404


# --------------------------------------------------------------------------
# Band matrices
# --------------------------------------------------------------------------

def dense_band(d, o):
    """The dense symmetric matrix with diagonal d and o[k-1][i] = T(i, i+k)."""
    n = len(d)
    exact = any(isinstance(v, Fraction) for v in d)
    t = np.zeros((n, n), dtype=object if exact else np.float64)
    if exact:
        t[:, :] = Fraction(0)
    for i in range(n):
        t[i, i] = d[i]
    for k, diagonal in enumerate(o, start=1):
        for i in range(n - k):
            t[i, i + k] = t[i + k, i] = diagonal[i]
    return t


def diagonals(t, m):
    """(d, o) of a dense band matrix t of half-bandwidth m."""
    n = t.shape[0]
    d = [t[i, i] for i in range(n)]
    o = [[t[i, i + k] if i + k < n else 0 * t[0, 0] for i in range(n)]
         for k in range(1, m + 1)]
    return d, o


def shifted(t, x):
    """T - x I (the same type as t)."""
    s = t.copy()
    for i in range(s.shape[0]):
        s[i, i] = s[i, i] - x
    return s


def half_bandwidth(t):
    n = t.shape[0]
    for k in range(n - 1, 0, -1):
        if np.any(np.diagonal(t, k) != 0):
            return k
    return 0


# --------------------------------------------------------------------------
# The retraction algorithm (explicit form)
# --------------------------------------------------------------------------

class Factorisation:
    """The result of retraction(): the counts, D's blocks, the recorded
    congruences (for W) and measures."""

    def __init__(self):
        self.negatives = 0       # negative eigenvalues of D
        self.zeros = 0           # zero 1x1 pivots (exact zero eigenvalues)
        self.twos = 0            # 2x2 pivots
        self.retractions = 0     # congruences of step 6
        self.interchanges = 0    # their interchanges
        self.rho_sum = 0         # sum of r - p over the 2x2 pivots
        self.growth = 1.0        # max |entry| of the reduced matrices / max |A|
        self.residue = 0.0       # largest rounding residue of the fill / max |A|
        self.blocks = []         # (p, value) or (p, a, b, c)
        self.ops = []            # the congruences in order (see inverse())


def _set_symmetric(s, lo, hi, block):
    """s[lo:hi, lo:hi] = the lower triangle of block, mirrored."""
    lower = np.tril(block)
    s[lo:hi, lo:hi] = lower + np.tril(block, -1).T


def _interchange(s, a, b):
    s[[a, b], :] = s[[b, a], :]
    s[:, [a, b]] = s[:, [b, a]]


def _congruence(s, g, b, c):
    """s := T s T^T with T = I - c e_g e_b^T (row g -= c row b, column g -=
    c column b), symmetric by construction."""
    col_g = s[:, g].copy()
    col_b = s[:, b].copy()
    new = col_g - c * col_b
    new[g] = col_g[g] - c * col_b[g] - c * (col_b[g] - c * col_b[b])
    s[:, g] = new
    s[g, :] = new


def _maxabs(a):
    return max((abs(v) for v in a.flat), default=0) if a.dtype == object \
        else (float(np.abs(a).max()) if a.size else 0.0)


def retraction(a, m, alpha=None, record=False, check=False):
    """Factorise the symmetric band matrix a (half-bandwidth m) by the
    retraction algorithm; returns a Factorisation. With check, every step
    is verified (the band, the zero columns; in exact arithmetic the fill's
    residue zero and det < 0 of every 2x2 pivot)."""
    exact = a.dtype == object
    if alpha is None:
        alpha = Fraction(1, 3) if exact else ALPHA
    s = a.copy()
    n = s.shape[0]
    f = Factorisation()
    amax = _maxabs(a)
    if amax == 0:
        amax = 1
    p = 0
    while p < n:
        top = min(n, p + m + 1)
        a11 = s[p, p]
        lam, r = 0, p
        if top > p + 1:
            column = [abs(v) for v in s[p + 1:top, p]]
            i = int(np.argmax(np.array(column, dtype=object if exact else float)))
            lam, r = column[i], p + 1 + i
        two = False
        if lam != 0 and a11 == 0:
            two = True
        elif lam != 0 and abs(a11) < alpha * lam:
            lo, hi = max(p, r - m), min(n, r + m + 1)
            sigma = max(abs(v) for v in s[lo:hi, r])
            # as ratios: alpha lam^2 > |a11| sigma underflows for tiny lam
            two = abs(a11) / lam < alpha * (lam / sigma)
        if not two:
            _pivot1(s, p, top, f, record)
            p += 1
        else:
            _pivot2(s, p, r, m, n, f, record, check, exact, amax)
            p += 2
        window = s[p:min(n, p + 3 * m + 3), p:min(n, p + 3 * m + 3)]
        f.growth = max(f.growth, float(_maxabs(window) / amax))
        if check:
            rest = s[p:, p:]
            assert not np.any(np.triu(rest, m + 1) != 0), "band lost"
    return f


def _pivot1(s, p, top, f, record):
    a11 = s[p, p]
    if a11 < 0:
        f.negatives += 1
    elif a11 == 0:
        f.zeros += 1
    f.blocks.append((p, a11))
    if top <= p + 1:
        return
    column = s[p + 1:top, p].copy()
    if not np.any(column != 0):
        return                                # lambda = 0: nothing to do
    l = column / a11
    _set_symmetric(s, p + 1, top,
                   s[p + 1:top, p + 1:top] - np.outer(l, column))
    s[p + 1:top, p] = 0 * a11
    s[p, p + 1:top] = 0 * a11
    if record:
        f.ops.append(('eliminate1', p, l))


def _pivot2(s, p, r, m, n, f, record, check, exact, amax):
    if r != p + 1:
        _interchange(s, p + 1, r)
        if record:
            f.ops.append(('interchange', p + 1, r))
    a, b, c = s[p, p], s[p + 1, p], s[p + 1, p + 1]
    assert abs(a * c) < b * b, "a 2x2 pivot with det >= 0"
    f.negatives += 1
    f.twos += 1
    f.rho_sum += r - p
    f.blocks.append((p, a, b, c))
    top = min(n, p + 2 * m + 1)
    if top <= p + 2:
        return
    y1 = s[p + 2:top, p].copy()
    y2 = s[p + 2:top, p + 1].copy()
    d11 = c / b
    d22 = a / b
    t = 1 / (d11 * d22 - 1)
    l0 = (t / b) * (d11 * y1 - y2)          # Y E^-1, first column
    l1 = (t / b) * (d22 * y2 - y1)          # second column (= z2)
    # the lower triangle (i >= j) gets y[i] . l[j]: in the fill's rows y1 is
    # zero, so the fill is the single product y2[i] l1[j]
    _set_symmetric(s, p + 2, top, s[p + 2:top, p + 2:top]
                   - (np.outer(y1, l0) + np.outer(y2, l1)))
    s[p + 2:top, p:p + 2] = 0 * a
    s[p:p + 2, p + 2:top] = 0 * a
    if record:
        f.ops.append(('eliminate2', p, l0, l1))
    _retract(s, p, r - p, m, n, l1, f, record, check, exact, amax)


def _retract(s, p, rho, m, n, l1, f, record, check, exact, amax):
    if rho < 3:
        return
    base = p + 2
    b = base + rho - 2                      # = r: the old row p + 1
    v = list(l1[:rho - 1])                  # z2 on the columns 0 .. rho-2
    last = min(n - 1, base + rho + m - 2)   # the fill's last row
    for j in range(rho - 2):
        g = base + j
        first = g + m + 1
        if first > last:
            break                           # no fill in this column or later
        if abs(v[j]) > abs(v[rho - 2]):
            _interchange(s, g, b)
            v[j], v[rho - 2] = v[rho - 2], v[j]
            f.interchanges += 1
            if record:
                f.ops.append(('interchange', g, b))
        if v[rho - 2] == 0:
            continue                        # both zero: no fill here
        c = v[j] / v[rho - 2]
        _congruence(s, g, b, c)
        v[j] = 0 * c
        f.retractions += 1
        if record:
            f.ops.append(('retract', g, b, c))
        residue = _maxabs(s[first:, g])
        if exact and check:
            assert residue == 0, "fill not removed exactly"
        f.residue = max(f.residue, float(residue / amax))
        s[first:, g] = 0 * c
        s[g, first:] = 0 * c


def inverse(f, n, dtype):
    """W = T_1^-1 T_2^-1 ... for the recorded congruences T_k (a = W D W^T
    in exact arithmetic)."""
    w = np.eye(n, dtype=dtype)
    if dtype == object:
        w = np.array([[Fraction(int(i == j)) for j in range(n)]
                      for i in range(n)], dtype=object)
    for op in f.ops:
        if op[0] == 'interchange':
            _, x, y = op
            w[:, [x, y]] = w[:, [y, x]]
        elif op[0] == 'eliminate1':
            _, p, l = op
            w[:, p] = w[:, p] + w[:, p + 1:p + 1 + len(l)] @ l.astype(dtype)
        elif op[0] == 'eliminate2':
            _, p, l0, l1 = op
            k = len(l0)
            w[:, p] = w[:, p] + w[:, p + 2:p + 2 + k] @ l0.astype(dtype)
            w[:, p + 1] = w[:, p + 1] + w[:, p + 2:p + 2 + k] @ l1.astype(dtype)
        else:
            _, g, b, c = op
            w[:, b] = w[:, b] + dtype(c) * w[:, g] if dtype != object \
                else w[:, b] + c * w[:, g]
    return w


def block_diagonal(f, n, dtype):
    d = np.zeros((n, n), dtype=dtype)
    if dtype == object:
        d[:, :] = Fraction(0)
    for block in f.blocks:
        if len(block) == 2:
            p, value = block
            d[p, p] = value
        else:
            p, a, b, c = block
            d[p, p], d[p + 1, p], d[p, p + 1], d[p + 1, p + 1] = a, b, b, c
    return d


def backward_error(a, f):
    """E = W D W^T - a, in long double (float64 input) or exactly."""
    n = a.shape[0]
    dtype = object if a.dtype == object else np.longdouble
    w = inverse(f, n, dtype)
    d = block_diagonal(f, n, dtype)
    return w @ d @ w.T - a.astype(dtype)


# --------------------------------------------------------------------------
# References
# --------------------------------------------------------------------------

def exact_inertia(a):
    """(negative, zero) eigenvalue counts of a matrix of Fractions by an
    exact dense congruence (diagonal pivots, else a 2x2 pivot on a nonzero
    off-diagonal entry with both diagonal entries zero)."""
    s = a.copy()
    n = s.shape[0]
    active = list(range(n))
    negatives = zeros = 0
    while active:
        diag = [i for i in active if s[i, i] != 0]
        if diag:
            i = diag[0]
            if s[i, i] < 0:
                negatives += 1
            active.remove(i)
            for x in active:
                if s[x, i] != 0:
                    q = s[x, i] / s[i, i]
                    for y in active:
                        s[x, y] -= q * s[i, y]
            for x in active:
                s[x, i] = s[i, x] = Fraction(0)
            continue
        pairs = [(i, j) for i in active for j in active if i < j and s[i, j] != 0]
        if not pairs:
            zeros += len(active)
            break
        i, j = pairs[0]
        negatives += 1                      # [[0, b], [b, 0]]: one negative
        active.remove(i)
        active.remove(j)
        b = s[i, j]
        rows = [x for x in active if s[x, i] != 0 or s[x, j] != 0]
        ci = {x: s[x, i] for x in active}
        cj = {x: s[x, j] for x in active}
        # E^-1 = [[0, 1/b], [1/b, 0]]: S -= (c_i c_j^T + c_j c_i^T) / b
        for x in rows:
            for y in active:
                s[x, y] -= (ci[x] * cj[y] + cj[x] * ci[y]) / b
        for x in active:
            s[x, i] = s[i, x] = s[x, j] = s[j, x] = Fraction(0)
    return negatives, zeros


def pivmin_of(norm):
    return max(4.9e-32 * norm, 2.3e-308)


def wilkinson(d, o, h, x, pivmin, growth=None):
    """The library's count (BandKernels<H>::count, double): Martin and
    Wilkinson's elimination row by row with pairwise exchanges and the
    signs of the leading principal minors. A port of the probe of N6b2c,
    which agrees with the library on all its matrices."""
    n = len(d)
    kw, kr, ks = 2 * h + 1, 3 * h + 1, h + 1
    pivotal = [[0.0] * kw for _ in range(ks)]
    big = 0.0

    def entry(r, c):
        j = r - h + c
        if j < 0 or j >= n:
            return 0.0
        if j == r:
            return float(d[r])
        return float(o[abs(j - r) - 1][min(r, j)])

    below = 0
    for r in range(n):
        row = [entry(r, c) if c < kw else 0.0 for c in range(kr)]
        row[h] = float(d[r]) - x
        piv = [pivotal[(r + 1 + k) % ks] for k in range(h)]
        neg = False
        for k in range(h):
            neg ^= piv[k][0] < 0.0
        for k in range(h):
            if r < h - k:
                continue
            p = piv[k]
            ex = abs(row[k]) > abs(p[0])
            for c in range(kw):
                if ex:
                    row[k + c], p[c] = p[c], row[k + c]
            neg ^= ex
            if p[0] != 0.0:
                q = row[k] / p[0]
                for c in range(1, kw):
                    row[k + c] -= q * p[c]
        if growth is not None:
            big = max(big, max(abs(v) for v in row),
                      max(abs(v) for q in piv for v in q))
        ns = False
        for k in range(h):
            ns ^= piv[k][0] < 0.0
        if row[h] == 0.0:
            row[h] = pivmin
        neg = (neg != ns) != (row[h] < 0.0)
        below += neg
        cur = pivotal[r % ks]
        for c in range(kw):
            cur[c] = row[h + c]
    if growth is not None:
        growth.append(big)
    return below


# --------------------------------------------------------------------------
# Test matrices
# --------------------------------------------------------------------------

def integer_band(rng, n, h, values, ones=False, zero_diagonal=False):
    if ones:
        d = [0 if zero_diagonal else 1] * n
        o = [[1] * n for _ in range(h)]
    else:
        d = list(rng.integers(-values, values + 1, n))
        o = [list(rng.integers(-values, values + 1, n)) for _ in range(h)]
    for k in range(1, h + 1):
        for i in range(max(0, n - k), n):
            o[k - 1][i] = 0
    return d, o


def random_band(rng, n, h, kind):
    if kind == 'normal':
        d = rng.standard_normal(n)
        o = [rng.standard_normal(n) for _ in range(h)]
    elif kind == 'outer':                # largest entries on the outer band
        d = rng.standard_normal(n)
        o = [rng.standard_normal(n) * (100.0 if k == h else 1.0)
             for k in range(1, h + 1)]
    elif kind == 'graded':
        g = np.logspace(0, -12, n)
        d = rng.standard_normal(n) * g
        o = [rng.standard_normal(n) * g for _ in range(h)]
    elif kind == 'ones':
        d = np.ones(n)
        o = [np.ones(n) for _ in range(h)]
    elif kind == 'zero diagonal':
        d = np.zeros(n)
        o = [np.ones(n) for _ in range(h)]
    else:
        raise ValueError(kind)
    for k in range(1, h + 1):
        o[k - 1][max(0, n - k):] = 0.0
    return d, o


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------

def check_exact(trials=60, seed=1, alpha=None):
    """Exact rational arithmetic: every step checked, W D W^T = A - x I
    exactly, the count equal to the exact inertia."""
    rng = np.random.default_rng(seed)
    print('exact: integer bands, entries in {-2 .. 2} (or the ones bands),'
          ' integer shifts, Fractions')
    for h in HALF_BANDWIDTHS:
        start = time.time()
        shifts = twos = retractions = 0
        for t in range(trials):
            n = int(rng.integers(1, 3 * h + 6)) if h <= 8 else \
                int(rng.integers(h, 2 * h + 4)) if h <= 16 else \
                int(rng.integers(h, h + 12))
            ones = t % 6 == 0
            d, o = integer_band(rng, n, h, 1 + t % 2, ones=ones,
                                zero_diagonal=ones and t % 12 == 0)
            a = dense_band([Fraction(int(v)) for v in d],
                           [[Fraction(int(v)) for v in row] for row in o])
            for x in range(-3, 4) if not ones else (-1, 0, 1, 2):
                s = shifted(a, Fraction(x))
                f = retraction(s, h, alpha=alpha, record=True, check=True)
                negatives, zeros = exact_inertia(s)
                assert f.negatives == negatives, (h, n, x, f.negatives, negatives)
                assert f.zeros <= zeros
                if n <= 40:
                    e = backward_error(s, f)
                    assert not np.any(e != 0), "W D W^T != A exactly"
                shifts += 1
                twos += f.twos
                retractions += f.retractions
        print(f'  h = {h:2d}: {shifts:4d} shifts exact, {twos:5d} 2x2 pivots,'
              f' {retractions:5d} retractions ({time.time() - start:.0f} s)')


def eigenvalue_counts(lam, x, tol):
    return int(np.sum(lam < x - tol)), int(np.sum(lam < x + tol))


def measure(name, a, h, xs, lam, with_error=True, alpha=None):
    """Counts at the shifts xs: retraction (with E) and Wilkinson's."""
    n = a.shape[0]
    norm2 = float(np.max(np.abs(lam)))
    d, o = diagonals(a, h)
    pivmin = pivmin_of(norm2)
    worst_e = growth = growth_w = 0.0
    weyl_bad = bad = bad_w = 0
    twos = rho = 0
    for x in xs:
        s = shifted(a, x)
        f = retraction(s, h, alpha=alpha, record=with_error, check=True)
        lo, hi = eigenvalue_counts(lam, x, 1e-9 * norm2)
        if f.negatives < lo or f.negatives > hi:
            bad += 1
        gw = []
        cw = wilkinson(d, o, h, x, pivmin, gw)
        if cw < lo or cw > hi:
            bad_w += 1
        growth = max(growth, f.growth)
        smax = float(np.abs(s).max())
        growth_w = max(growth_w, gw[0] / smax)
        twos += f.twos
        rho += f.rho_sum
        if with_error:
            e = backward_error(s, f)
            enorm = float(np.linalg.norm(e.astype(np.float64), 2))
            sn = float(np.linalg.norm(s, 2))
            worst_e = max(worst_e, enorm / (EPS * sn))
            # Weyl: the count is that of s + E, so within the eigenvalues of
            # s in [-||E||, ||E||] (and eigvalsh's own error)
            margin = enorm + 8 * n * EPS * sn
            lo_w, hi_w = eigenvalue_counts(lam - x, 0.0, margin)
            if f.negatives < lo_w or f.negatives > hi_w:
                weyl_bad += 1
    pivots = twos / max(1, len(xs))
    mean_rho = rho / max(1, twos)
    print(f'  {name:<22} h = {h:2d} n = {n:3d}: {len(xs):3d} shifts,'
          f' wrong {bad} (Wilkinson {bad_w}),'
          + (f' |E|/(u|A-xI|) {worst_e:6.1f}, Weyl {weyl_bad},' if with_error else '')
          + f' growth {growth:6.1f} (Wilkinson {growth_w:6.1f}),'
          f' 2x2 {pivots:5.1f}/shift, r-p {mean_rho:4.1f}')
    return bad, weyl_bad


def shifts_for(a, h, lam, rng, count):
    """Random shifts in the spectrum, the eigenvalues themselves and the
    eigenvalues of leading submatrices."""
    n = a.shape[0]
    xs = list(rng.uniform(lam[0], lam[-1], count // 4))
    xs += list(rng.choice(lam, count // 4))
    for _ in range(count - len(xs)):
        k = int(rng.integers(1, n))
        xs.append(float(rng.choice(np.linalg.eigvalsh(a[:k, :k]))))
    return xs


def check_random(sizes=(64, 200), count=24, seed=2, alpha=None):
    """Generated bands in double: counts, ||E||, Weyl, growth."""
    rng = np.random.default_rng(seed)
    print('random: generated bands in double; wrong = outside the eigenvalues'
          ' within 1e-9 ||A||; Weyl = outside the bound from the measured E')
    bad = weyl = 0
    for h in HALF_BANDWIDTHS:
        for n in sizes:
            if n < 2 * h:
                continue
            for kind in ('normal', 'outer', 'graded', 'ones', 'zero diagonal'):
                d, o = random_band(rng, n, h, kind)
                a = dense_band(list(d), [list(v) for v in o])
                lam = np.linalg.eigvalsh(a)
                xs = shifts_for(a, h, lam, rng, count)
                if kind in ('ones', 'zero diagonal'):
                    xs += [-1.0, 0.0, 1.0]
                b, w = measure(kind, a, h, xs, lam, alpha=alpha)
                bad += b
                weyl += w
    print(f'random: {bad} wrong counts, {weyl} outside Weyl\'s bound')
    return bad, weyl


def _search_one(args):
    h, trials, values, seed, alpha = args
    rng = np.random.default_rng(seed)
    tested = bad = bad_w = 0
    for t in range(trials):
        n = int(rng.integers(3, 41))
        ones = t % 10 == 0
        d, o = integer_band(rng, n, h, values, ones=ones, zero_diagonal=ones)
        a = dense_band([float(v) for v in d], [[float(v) for v in r] for r in o])
        lam = np.linalg.eigvalsh(a)
        norm = float(np.max(np.abs(lam)))
        pivmin = pivmin_of(norm)
        dd, oo = diagonals(a, h)
        for xi in range(-2 * values - 2, 2 * values + 3):
            x = float(xi)
            lo, hi = eigenvalue_counts(lam, x, 1e-9 * norm)
            f = retraction(shifted(a, x), h, alpha=alpha)
            cw = wilkinson(dd, oo, h, x, pivmin)
            tested += 1
            bad += not lo <= f.negatives <= hi
            bad_w += not lo <= cw <= hi
    return tested, bad, bad_w


def check_search(scale=1.0, seed=3, alpha=None):
    """The probes' search of N6b2c: integer bands with entries in {-1, 0, 1}
    (every tenth the ones band with zero diagonal), n = 3 .. 40, at the
    integer shifts -4 .. 4."""
    plan = {2: 6000, 3: 3000, 4: 3000, 6: 1500, 8: 1000, 12: 400, 16: 300,
            24: 150, 32: 100}
    print('search: integer bands {-1, 0, 1}, n = 3 .. 40, shifts -4 .. 4')
    total = 0
    with multiprocessing.Pool() as pool:
        for h, trials in plan.items():
            trials = max(2, int(trials * scale))
            parts = [(h, trials // 2, 1, seed * 1000 + 2 * h + i, alpha)
                     for i in range(2)]
            start = time.time()
            res = pool.map(_search_one, parts)
            tested = sum(r[0] for r in res)
            bad = sum(r[1] for r in res)
            bad_w = sum(r[2] for r in res)
            total += bad
            print(f'  h = {h:2d}: {tested:6d} shifts, retraction wrong {bad},'
                  f' Wilkinson wrong {bad_w} ({time.time() - start:.0f} s)')
    return total


def check_ones(alpha=None):
    """The failing case of N6b2c: the zero-diagonal band of ones at x = -1."""
    print('ones: zero diagonal, all couplings 1, x = -1 (the failing case)')
    for h, n in ((2, 64), (6, 64), (6, 200), (8, 200), (16, 200), (32, 200)):
        d, o = random_band(None, n, h, 'zero diagonal')
        a = dense_band(list(d), [list(v) for v in o])
        lam = np.linalg.eigvalsh(a)
        norm = float(np.max(np.abs(lam)))
        lo, hi = eigenvalue_counts(lam, -1.0, 1e-9 * norm)
        f = retraction(shifted(a, -1.0), h, alpha=alpha, record=True, check=True)
        e = backward_error(shifted(a, -1.0), f)
        cw = wilkinson(*diagonals(a, h), h, -1.0, pivmin_of(norm))
        print(f'  h = {h:2d} n = {n:3d}: allowed {lo} .. {hi}, retraction'
              f' {f.negatives} (2x2 {f.twos}, retractions {f.retractions},'
              f' |E|/(u|A|) {float(np.abs(e).max()) / (EPS * norm):.1f}),'
              f' Wilkinson {cw}')


def growth_alpha(seed=4):
    """Growth with Kaufman's alpha = 1/3 against Bunch-Kaufman's 0.6404."""
    rng = np.random.default_rng(seed)
    print('alpha: worst growth over 24 shifts, normal and outer bands, n = 200')
    for h in HALF_BANDWIDTHS:
        line = []
        for kind in ('normal', 'outer'):
            d, o = random_band(rng, 200, h, kind)
            a = dense_band(list(d), [list(v) for v in o])
            lam = np.linalg.eigvalsh(a)
            xs = shifts_for(a, h, lam, rng, 24)
            for alpha in (ALPHA, ALPHA_BUNCH_KAUFMAN):
                g = max(retraction(shifted(a, x), h, alpha=alpha).growth for x in xs)
                line.append(f'{kind} {alpha:.3f}: {g:6.1f}')
        print(f'  h = {h:2d}: ' + ', '.join(line))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('what', nargs='*', default=['all'],
                        choices=['exact', 'ones', 'random', 'search', 'alpha', 'all'])
    parser.add_argument('--scale', type=float, default=1.0,
                        help='scale of the search (trials)')
    parser.add_argument('--alpha', choices=['kaufman', 'bunch-kaufman'],
                        default='kaufman', help='the pivot test\'s alpha:'
                        ' 1/3 (Kaufman) or (1 + sqrt 17) / 8 (Bunch-Kaufman)')
    args = parser.parse_args()
    what = set(args.what)
    if 'all' in what:
        what = {'exact', 'ones', 'random', 'search', 'alpha'}
    alpha = ALPHA if args.alpha == 'kaufman' else ALPHA_BUNCH_KAUFMAN
    exact_alpha = Fraction(1, 3) if args.alpha == 'kaufman' else Fraction(16, 25)
    print(f'alpha = {alpha:.4f}')
    failed = 0
    if 'exact' in what:
        check_exact(alpha=exact_alpha)
    if 'ones' in what:
        check_ones(alpha)
    if 'random' in what:
        bad, weyl = check_random(alpha=alpha)
        failed += weyl
    if 'search' in what:
        failed += check_search(args.scale, alpha=alpha)
    if 'alpha' in what:
        growth_alpha()
    print('FAILED' if failed else 'OK')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
