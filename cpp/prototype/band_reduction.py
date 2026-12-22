"""Step N6a3 (optimisation.md, N6): the reduction of a dense symmetric
matrix to a band of half-bandwidth h instead of 2, as a prototype of its
numerics: the reflectors of an h-tuple of columns, with dependent tuples.

The reduction has the library's shape (PentadiagonalReduction): it works on
the upper triangle from the last column to the first, h columns at a time
(a tuple: columns c - h + 1 .. c), in panels of b columns (b a multiple of
h) whose two-sided updates are deferred (as dlatrd), and updates the
trailing matrix at a panel's end. For the tuple with L = c - h + 1, column
c - k (k = 0 .. h - 1) keeps its rows from p_k = L - 1 - k on (the band) and
loses the rows 0 .. p_k - 1: the tuple's block W = A(0 .. L-1, c .. c-h+1)
(column k is column c - k) gets a QL factorisation, Q_blk^T W zero above
the rows p_k, with Q_blk = I - U T U^T acting on the rows 0 .. L - 1. Then
A := Q_blk^T A Q_blk as A - U X'^T - X' U^T, X = A U T, X' = X - U (T^T U^T X) / 2.

Two ways to the tuple's reflectors:

'householder': column by column (LAPACK's dgeqr2, mirrored to QL): the
  reflector of column k from its rows 0 .. p_k after the previous
  reflectors; T by dlarft's recurrence. Robust by construction (a zero
  column: no reflector), but in the distributed reduction a reduction over
  the grid column per column and per previous reflector: h (h + 1) / 2
  small MPI_Allreduce calls per tuple, where the library has 2.

'gram': the library's way for h = 2 (computeReflectors, C12) generalised:
  twice (CholeskyQR2): the Gram matrix G = W^T W (one allreduce), its LDL^T
  in the order k = 0 .. h - 1, and W := W L^-T (each column orthogonalised
  against the previous ones); C12's rules for dependent columns: only the
  second pass drops a column (zeroed, no reflector) if its squared norm
  fell below kDependence = 0.5 of its norm at that pass's start or below
  the negligible size (eps max |a_ij|)^2; in the first pass a column of
  negligible norm is no pivot (nothing projected on it). Then the
  reflectors from the orthogonal columns q_k at once by Householder
  reconstruction (Ballard, Demmel, Grigori, Jacquelin, Nguyen, Solomonik
  2015): with Q_n the normalised active columns and B their rows p_k
  (h x h, the pivot rows; gathered with the second Gram matrix), the LU
  factorisation B - S = L_1 U without pivoting, S_ii = -sign of the i-th
  pivot as the elimination reaches it (the "modified LU"), gives
  Y = Q_n U^-1 (L_1 on the pivot rows) and T = -U S L_1^-T, with
  (I - Y T Y^T)^T q_k = S_kk ||q_k|| e_{p_k}. Communication as the
  library: two Gram allreduces (with the pivot rows), no more.
  For h = 2 this is not the library's arithmetic (its reflectors are formed
  one after the other with the scalars of its pair), only the same method.

For both, T's entries come from Q_blk^T W as computed; what falls above the
band (rows 0 .. p_k - 1 of column k) is dropped and its size reported (the
reflectors' quality: rounding for orthogonal columns, the dropped remainder
for dependent ones).

Checks, for families of matrices (eigenvalues prescribed as the library's
tests' KnownSpectrum, with a random orthogonal Q; MinMatrix; special inputs:
zero, identity, all ones unscaled and at 1e100 and 1e-100, A already a band
of half-bandwidth 1, h - 1, h and h + 1, tuples of nearly dependent columns,
graded random), sizes n = 1 .. 130, h = 2, 3, 4, 6, 8 (12, 16, 24, 32 with
--h), panels b = h and the first multiple of h from 24, all methods: in units of n eps,
  ||A Q - Q T||_F / ||A||_F,  ||Q^T Q - I||_F,
  max |eig(T) - eig(A)| / ||A||_2,
  the largest entry dropped above the band / max |a_ij|,
and the dependent columns (dropped by 'gram', zero columns of 'householder').

Run: python3 band_reduction.py [--quick] [--n N] [--h H] [--family NAME]
"""

import argparse
import sys

import numpy as np

EPS = np.finfo(float).eps
K_DEPENDENCE = 0.5


# --------------------------------------------------------------------------
# The reflectors of a tuple
# --------------------------------------------------------------------------

class TupleStats:
    def __init__(self):
        self.dependent = 0        # columns dropped ('gram') or zero ('householder')
        self.first_pass_cancelled = 0
        self.dropped_above_band = 0.0   # largest |entry| dropped above the band, absolute


def reflectors_householder(W, pivots, negligible, stats):
    """QL by Householder, column by column: W (L x h_eff), pivots[k] = p_k
    (descending). Returns U (L x m), T (m x m) with Q_blk = I - U T U^T.
    C12's rule 2: a part to eliminate of squared norm <= negligible
    ((eps max |a_ij|)^2) is rounding residue: no reflector, the part is
    dropped (left above the band, where it is cut off)."""
    L, h = W.shape
    W = W.copy()
    U = np.zeros((L, h))
    T = np.zeros((h, h))
    for k in range(h):
        p = pivots[k]
        x = W[: p + 1, k]
        alpha = x[p]
        xnorm = np.linalg.norm(x[:p])
        if xnorm * xnorm <= negligible:
            if xnorm > 0.0 or np.all(W[:, k] == 0.0):
                stats.dependent += 1
            tau = 0.0
            v = np.zeros(L)
            v[p] = 1.0
        else:
            beta = -np.copysign(np.hypot(alpha, xnorm), alpha)
            tau = (beta - alpha) / beta
            v = np.zeros(L)
            v[:p] = x[:p] / (alpha - beta)
            v[p] = 1.0
        # Apply H_k = I - tau v v^T to the columns k .. h-1.
        W[:, k:] -= tau * np.outer(v, v @ W[:, k:])
        U[:, k] = v
        # dlarft, forward: T(0:k, k) = -tau T(0:k, 0:k) U(:, 0:k)^T v
        if k > 0:
            T[:k, k] = -tau * (T[:k, :k] @ (U[:, :k].T @ v))
        T[k, k] = tau
    return U, T


def reflectors_gram(W, pivots, negligible, stats):
    """CholeskyQR2 with C12's dependence rules, then Householder
    reconstruction. W (L x h_eff), pivots[k] = p_k. Returns U, T."""
    L, h = W.shape
    Wk = W.copy()
    active = np.ones(h, dtype=bool)
    sq_norm = np.zeros(h)
    for pass_ in range(2):
        G = Wk.T @ Wk                      # one allreduce in the library
        start = np.diag(G).copy()
        for k in range(h):
            if not active[k]:
                continue
            d = G[k, k]
            if pass_ == 1 and not (d > K_DEPENDENCE * start[k] and d > negligible):
                active[k] = False          # dependent: dropped, no reflector
                Wk[:, k] = 0.0
                G[k, :] = 0.0
                G[:, k] = 0.0
                continue
            if pass_ == 0 and d <= 0.0 and start[k] > 0.0:
                stats.first_pass_cancelled += 1
            if d <= negligible:
                continue                   # first pass: no pivot
            sq_norm[k] = d
            later = [j for j in range(k + 1, h) if active[j]]
            if not later:
                continue
            r = G[k, later] / d
            Wk[:, later] -= np.outer(Wk[:, k], r)
            # Schur complement: the Gram matrix of the projected columns.
            G[np.ix_(later, later)] -= np.outer(G[k, later], r)
            G[k, later] = 0.0
            G[later, k] = 0.0
    stats.dependent += int(np.count_nonzero(~active))
    return reconstruct(Wk, active, sq_norm, pivots)


def reflectors_cgs2(W, pivots, negligible, stats):
    """Column by column, each column orthogonalised twice against the
    previous columns as they are finally (classical Gram-Schmidt, twice:
    Giraud, Langou, Rozloznik), C12's rules on the second projection: the
    column is dependent if it lost more than a factor 1/2 of its squared
    norm there, or is negligible. Then Householder reconstruction. In the
    library one allreduce per column and projection: 2 h per tuple, as
    many as Householder by columns."""
    L, h = W.shape
    Wk = W.copy()
    active = np.zeros(h, dtype=bool)
    sq_norm = np.zeros(h)
    for j in range(h):
        earlier = np.flatnonzero(active[:j])
        d = Wk[:, j] @ Wk[:, j]
        for pass_ in range(2):
            start = d
            if len(earlier):
                r = (Wk[:, earlier].T @ Wk[:, j]) / sq_norm[earlier]
                Wk[:, j] -= Wk[:, earlier] @ r
            d = Wk[:, j] @ Wk[:, j]
            if pass_ == 0 and d <= 0.0 and start > 0.0:
                stats.first_pass_cancelled += 1
        if d > K_DEPENDENCE * start and d > negligible:
            active[j] = True
            sq_norm[j] = d
        else:
            Wk[:, j] = 0.0
            stats.dependent += 1
    return reconstruct(Wk, active, sq_norm, pivots)


def reconstruct(Wk, active, sq_norm, pivots):
    """Householder reconstruction (Ballard et al.) of the active orthogonal
    columns of Wk, with the pivot rows pivots[k]."""
    L = Wk.shape[0]
    idx = np.flatnonzero(active)
    m = len(idx)
    if m == 0:
        return np.zeros((L, 0)), np.zeros((0, 0))
    Qn = Wk[:, idx] / np.sqrt(sq_norm[idx])
    rows = np.array([pivots[k] for k in idx])
    B = Qn[rows, :]                        # the pivot rows: gathered in the library
    # Modified LU of B - S without pivoting: S's sign chosen at each step from the pivot as it is
    # then (as Householder's sign), which keeps the factors bounded (Ballard et al.); from B's
    # diagonal instead, |Y| reached 34 and Q lost orthogonality (1e-12).
    M = B.copy()
    s = np.zeros(m)
    L1 = np.eye(m)
    for i in range(m):
        s[i] = -1.0 if M[i, i] >= 0.0 else 1.0
        M[i, i] -= s[i]
        L1[i + 1:, i] = M[i + 1:, i] / M[i, i]
        M[i + 1:, i + 1:] -= np.outer(L1[i + 1:, i], M[i, i + 1:])
    Uf = np.triu(M)
    Y = np.linalg.solve(Uf.T, Qn.T).T     # Q_n U^-1
    Y[rows, :] = L1
    T = -Uf @ np.diag(s) @ np.linalg.inv(L1).T
    return Y, T


# --------------------------------------------------------------------------
# The reduction
# --------------------------------------------------------------------------

def reduce_to_band(A, h, b=None, method="gram"):
    """A (symmetric, upper triangle read) to a band of half-bandwidth h.
    Returns (Tband, reflectors, stats): Tband (h + 1) x n with Tband[k, j] =
    T(j - k, j); reflectors [(L, U, T)] in the order applied, so that
    T = Q^T A Q with Q = prod (I - U T U^T) in that order."""
    A = np.triu(np.array(A, dtype=float))
    A = A + np.triu(A, 1).T                # symmetric from the upper triangle
    n = A.shape[0]
    b = h if b is None else b
    assert b % h == 0
    negligible = (EPS * np.max(np.abs(A))) ** 2 if n > 0 else 0.0
    band = np.zeros((h + 1, n))
    reflectors = []
    stats = TupleStats()

    def keep_band(column, values, top):
        """Column `column`'s entries from row `top` to its diagonal into band."""
        for i in range(max(top, column - h), column + 1):
            band[column - i, column] = values[i - top]

    c = n - 1
    while c - h + 1 >= 2:
        Up = np.zeros((n, 0))
        Wp = np.zeros((n, 0))
        for _ in range(b // h):
            L = c - h + 1
            if L < 2:
                break
            cols = [c - k for k in range(h)]
            # The tuple's columns, rows 0 .. c, with the panel's deferred updates.
            col = A[: c + 1, cols] - Up[: c + 1] @ Wp[cols].T - Wp[: c + 1] @ Up[cols].T
            W = col[:L]
            h_eff = min(h, L - 1)          # columns with rows to eliminate
            pivots = [L - 1 - k for k in range(h_eff)]
            if method == "householder":
                U, T = reflectors_householder(W[:, :h_eff], pivots, negligible, stats)
            elif method == "cgs2":
                U, T = reflectors_cgs2(W[:, :h_eff], pivots, negligible, stats)
            else:
                U, T = reflectors_gram(W[:, :h_eff], pivots, negligible, stats)
            Wnew = W - U @ (T.T @ (U.T @ W))   # Q_blk^T W
            for k in range(h):
                p = L - 1 - k
                if p > 0:
                    above = np.max(np.abs(Wnew[:p, k]))
                    stats.dropped_above_band = max(stats.dropped_above_band, above)
                values = np.concatenate([Wnew[:, k], col[L:, k]])
                keep_band(cols[k], values[: cols[k] + 1], 0)
            if U.shape[1] > 0:
                Ufull = np.zeros((n, U.shape[1]))
                Ufull[:L] = U
                UT = Ufull @ T
                X = A @ UT - Up @ (Wp.T @ UT) - Wp @ (Up.T @ UT)
                X[L:] = 0.0                # only the trailing block's rows
                Mx = T.T @ (Ufull.T @ X)
                Xp = X - 0.5 * Ufull @ Mx
                Up = np.hstack([Up, Ufull])
                Wp = np.hstack([Wp, Xp])
                reflectors.append((L, U, T))
            c -= h
        m = c + 1                          # the trailing matrix: rows and columns 0 .. c
        A[:m, :m] -= Up[:m] @ Wp[:m].T + Wp[:m] @ Up[:m].T
    for column in range(c + 1):            # what is left is within the band
        keep_band(column, A[: column + 1, column], 0)
    return band, reflectors, stats


def band_to_dense(band):
    h = band.shape[0] - 1
    n = band.shape[1]
    T = np.zeros((n, n))
    for k in range(h + 1):
        for j in range(k, n):
            T[j - k, j] = band[k, j]
            T[j, j - k] = band[k, j]
    return T


def form_q(n, reflectors):
    Q = np.eye(n)
    for L, U, T in reflectors:
        Q[:, :L] -= (Q[:, :L] @ U) @ T @ U.T
    return Q


# --------------------------------------------------------------------------
# Test matrices
# --------------------------------------------------------------------------

def random_orthogonal(n, rng):
    if n == 0:
        return np.zeros((0, 0))
    Z = rng.standard_normal((n, n))
    Q, R = np.linalg.qr(Z)
    return Q * np.sign(np.diag(R))


def spectrum(kind, n, parameter):
    """The library's KnownSpectrum families (tests/support/KnownSpectrum.cpp)."""
    def spaced(i, count, a, b_):
        return 0.5 * (a + b_) if count <= 1 else a + (b_ - a) * i / (count - 1)
    lam = np.zeros(n)
    if kind == "uniform":
        lam = np.array([spaced(i, n, -1.0, 1.0) for i in range(n)])
    elif kind == "geometric":
        for i in range(n):
            e = -i / (n - 1) if n > 1 else 0.0
            lam[i] = (1.0 if i % 2 == 0 else -1.0) * parameter ** e
    elif kind == "cluster":
        m = min(n, max(n // 10, 2))
        for i in range(m):
            lam[i] = 1.0 + parameter * spaced(i, m, -1.0, 1.0)
        for i in range(m, n):
            lam[i] = spaced(i - m, n - m, -1.0, 0.5)
    elif kind in ("pairs", "double"):
        half = n // 2
        gap = parameter if kind == "pairs" else 0.0
        for i in range(half):
            lam[2 * i] = spaced(i, half, -1.0, 1.0)
            lam[2 * i + 1] = lam[2 * i] + gap
        if n % 2 == 1:
            lam[n - 1] = 2.0
    elif kind == "degenerate":
        lam = np.array([float(i % 3) - 1.0 for i in range(n)])
    elif kind == "identity":
        lam = np.ones(n)
    elif kind == "rank":
        r = min(n, int(parameter))
        lam = np.array([spaced(i, r, 1.0, 2.0) if i < r else 0.0 for i in range(n)])
    elif kind == "all scales":
        lam = np.array([(1.0 if i % 2 == 0 else -1.0) * 10.0 ** (-(i % 33)) for i in range(n)])
    return np.sort(lam)


SPECTRA = [("uniform", 0), ("geometric 1e8", 1e8), ("geometric 1e16", 1e16), ("cluster 1e-6", 1e-6),
           ("cluster 1e-10", 1e-10), ("cluster 1e-14", 1e-14), ("pairs 1e-12", 1e-12), ("double", 0),
           ("degenerate", 0), ("identity", 0), ("rank 1", 1), ("rank 5", 5), ("all scales", 0)]


def family_matrix(name, n, h, rng):
    """The matrix of family `name` (size n; some depend on h)."""
    for label, parameter in SPECTRA:
        if name == label:
            kind = label.split(" ")[0] if label not in ("all scales",) else "all scales"
            Q = random_orthogonal(n, rng)
            A = (Q * spectrum(kind, n, parameter)) @ Q.T
            return 0.5 * (A + A.T)
    i = np.arange(n)
    if name == "min(i,j)+1":
        return np.minimum.outer(i, i) + 1.0
    if name == "zero":
        return np.zeros((n, n))
    if name == "ones":
        return np.ones((n, n))
    if name == "ones 1e100":
        return np.full((n, n), 1e100)
    if name == "ones 1e-100":
        return np.full((n, n), 1e-100)
    if name.startswith("band "):
        w = {"band 1": 1, "band h-1": h - 1, "band h": h, "band h+1": h + 1}[name]
        A = rng.standard_normal((n, n))
        A = 0.5 * (A + A.T)
        A[np.abs(np.subtract.outer(i, i)) > w] = 0.0
        return A
    if name.startswith("near-dependent"):
        delta = float(name.split(" ")[1])
        # Random, with each column c - 1 a copy of column c plus delta noise (within each tuple of h).
        A = rng.standard_normal((n, n))
        for c in range(n - 1, 0, -1):
            if (n - 1 - c) % h != h - 1:
                A[:, c - 1] = A[:, c] + delta * rng.standard_normal(n)
        A = np.triu(A)
        A = A + np.triu(A, 1).T
        return A
    if name == "graded":
        A = rng.standard_normal((n, n))
        A = 0.5 * (A + A.T)
        s = 10.0 ** rng.uniform(-6.0, 6.0, n)
        return A * np.outer(s, s)
    raise ValueError(name)


FAMILIES = [label for label, _ in SPECTRA] + [
    "min(i,j)+1", "zero", "ones", "ones 1e100", "ones 1e-100", "band 1", "band h-1", "band h", "band h+1",
    "near-dependent 1e-8", "near-dependent 1e-12", "near-dependent 1e-15", "graded"]


# --------------------------------------------------------------------------
# Measures
# --------------------------------------------------------------------------

def measure(A, h, b, method):
    n = A.shape[0]
    As = np.triu(A) + np.triu(A, 1).T
    band, reflectors, stats = reduce_to_band(As, h, b, method)
    T = band_to_dense(band)
    Q = form_q(n, reflectors)
    unit = max(n, 1) * EPS
    normA = np.linalg.norm(As)
    amax = np.max(np.abs(As)) if n > 0 else 0.0
    if not (np.all(np.isfinite(T)) and np.all(np.isfinite(Q))):
        return dict(res=np.inf, orth=np.inf, eig=np.inf, above=np.inf, dep=stats.dependent,
                    cancelled=stats.first_pass_cancelled)
    res = np.linalg.norm(As @ Q - Q @ T) / normA / unit if normA > 0 else np.linalg.norm(T) / unit
    orth = np.linalg.norm(Q.T @ Q - np.eye(n)) / unit
    if n > 0:
        norm2 = np.max(np.abs(np.linalg.eigvalsh(As))) if normA > 0 else 1.0
        eig = np.max(np.abs(np.linalg.eigvalsh(T) - np.linalg.eigvalsh(As))) / (norm2 if norm2 > 0 else 1.0) / unit
    else:
        eig = 0.0
    above = stats.dropped_above_band / amax / EPS if amax > 0 else stats.dropped_above_band
    return dict(res=res, orth=orth, eig=eig, above=above, dep=stats.dependent, cancelled=stats.first_pass_cancelled)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--n", type=int)
    parser.add_argument("--h", type=int)
    parser.add_argument("--family")
    args = parser.parse_args()
    sizes = [args.n] if args.n else ([1, 2, 3, 5, 9, 17, 40, 65] if args.quick else
                                     [1, 2, 3, 4, 5, 7, 9, 12, 17, 25, 40, 65, 100, 130])
    hs = [args.h] if args.h else [2, 3, 4, 6, 8]
    families = [args.family] if args.family else FAMILIES
    methods = ["gram", "cgs2", "householder"]
    worst = {}          # (method, h) -> measure -> (value, family, n, b)
    per_family = {}     # (family, method) -> measure -> value over all h, n, b
    for h in hs:
        for family in families:
            for n in sizes:
                rng = np.random.default_rng(1000 * n + 7)
                A = family_matrix(family, n, h, rng)
                for b in sorted({h, h * -(-24 // h)}):   # b = h and the first multiple of h from 24
                    for method in methods:
                        m = measure(A, h, b, method)
                        key = (method, h)
                        w = worst.setdefault(key, {})
                        f = per_family.setdefault((family, method), {})
                        for k in ("res", "orth", "eig", "above"):
                            if k not in w or m[k] > w[k][0]:
                                w[k] = (m[k], family, n, b)
                            f[k] = max(f.get(k, 0.0), m[k])
                        f["dep"] = max(f.get("dep", 0), m["dep"])
                        f["cancelled"] = max(f.get("cancelled", 0), m["cancelled"])
        print(f"h = {h} done", file=sys.stderr, flush=True)

    print("Worst over the families, sizes", sizes, "and b in {h, the first multiple of h from 24}, in units of n eps"
          " (dropped above the band: in eps max|a_ij|):")
    print(f"{'method':12s} {'h':>2s}  {'||AQ-QT||':>28s}  {'||QtQ-I||':>28s}  {'eig':>28s}  {'above band':>28s}")
    for (method, h), w in sorted(worst.items()):
        cells = []
        for k in ("res", "orth", "eig", "above"):
            value, family, n, b = w[k]
            cells.append(f"{value:8.2f} ({family[:12]:>12s} {n:3d})")
        print(f"{method:12s} {h:2d}  " + "  ".join(cells))
    print()
    print("Per family, worst over h, sizes and b (units as above; dep: most dependent columns in one reduction):")
    print(f"{'family':22s} {'method':12s} {'res':>8s} {'orth':>8s} {'eig':>8s} {'above':>10s} {'dep':>5s} {'canc':>5s}")
    for family in families:
        for method in methods:
            f = per_family[(family, method)]
            print(f"{family:22s} {method:12s} {f['res']:8.2f} {f['orth']:8.2f} {f['eig']:8.2f} {f['above']:10.2f}"
                  f" {f['dep']:5d} {f['cancelled']:5d}")


if __name__ == "__main__":
    main()
