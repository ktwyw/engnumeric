"""Direct methods for linear systems and least squares: triangular solves, LU factorisation without pivoting,
with partial pivoting (PA = LU) and with complete pivoting (PAQ = LU), the growth factor, Cholesky and LDL^T
for symmetric matrices, the Thomas algorithm and banded elimination, determinants and inverses, condition
numbers exact and estimated (Hager-Higham 1-norm estimator), iterative refinement, and QR factorisation by
classical and modified Gram-Schmidt, Householder reflections and Givens rotations, with least squares by QR.

>>> import numpy as np
>>> from engnumeric import linalg
>>> A = np.array([[2.0, 1.0, 1.0], [4.0, -6.0, 0.0], [-2.0, 7.0, 2.0]])
>>> linalg.solve(A, np.array([5.0, -2.0, 9.0]))
array([1., 1., 2.])
"""

from __future__ import annotations

import numpy as np


# ------------------------------------------------------------------ triangular systems
def forward_substitution(L, b, unit_diagonal: bool = False) -> np.ndarray:
    """Solve L y = b for lower-triangular L, top to bottom: n^2 flops."""
    L, b = np.asarray(L, float), np.asarray(b, float)
    n = len(b)
    x = np.zeros_like(b)
    for i in range(n):
        s = b[i] - L[i, :i] @ x[:i]
        x[i] = s if unit_diagonal else s / L[i, i]
    return x


def back_substitution(U, b) -> np.ndarray:
    """Solve U x = y for upper-triangular U, bottom to top: n^2 flops."""
    U, b = np.asarray(U, float), np.asarray(b, float)
    n = len(b)
    x = np.zeros_like(b)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - U[i, i + 1 :] @ x[i + 1 :]) / U[i, i]
    return x


# ------------------------------------------------------------------ LU
def lu(A, pivoting: str = "partial") -> dict:
    """Gaussian elimination as a factorisation. pivoting: 'none' (A = LU), 'partial' (PA = LU, row swaps choosing
    the largest pivot in the column), 'complete' (PAQ = LU, largest pivot in the remaining submatrix).
    Returns L (unit lower), U, the row permutation p (and column permutation q), the permutation matrices P and
    Q, and the growth factor max|U| / max|A|."""
    if pivoting not in ("none", "partial", "complete"):
        raise ValueError(f"Unknown pivoting strategy {pivoting!r} (expected 'none', 'partial', or 'complete').")
    A = np.array(A, float)
    n = A.shape[0]
    U = A.copy()
    L = np.eye(n)
    p, q = np.arange(n), np.arange(n)
    for k in range(n - 1):
        if pivoting == "partial":
            i = k + int(np.argmax(np.abs(U[k:, k])))
            j = k
        elif pivoting == "complete":
            sub = np.abs(U[k:, k:])
            i, j = np.unravel_index(int(np.argmax(sub)), sub.shape)
            i, j = i + k, j + k
        else:
            i, j = k, k
        if i != k:
            U[[k, i], :] = U[[i, k], :]
            L[[k, i], :k] = L[[i, k], :k]
            p[[k, i]] = p[[i, k]]
        if j != k:
            U[:, [k, j]] = U[:, [j, k]]
            q[[k, j]] = q[[j, k]]
        if U[k, k] == 0:
            if pivoting == "none":
                raise ZeroDivisionError(f"Zero pivot at step {k}: the matrix needs pivoting.")
            continue  # singular column; leave it
        L[k + 1 :, k] = U[k + 1 :, k] / U[k, k]
        U[k + 1 :, k:] -= np.outer(L[k + 1 :, k], U[k, k:])
        U[k + 1 :, k] = 0.0
    growth = float(np.max(np.abs(U)) / np.max(np.abs(A))) if np.max(np.abs(A)) > 0 else 1.0
    P, Q = np.eye(n)[p], np.eye(n)[:, q]
    return {"L": L, "U": U, "p": p, "q": q, "P": P, "Q": Q, "growth": growth, "pivoting": pivoting}


def lu_solve(fact: dict, b) -> np.ndarray:
    """Solve A x = b from a stored LU factorisation: permute, forward- and back-substitute (2 n^2 flops)."""
    b = np.asarray(b, float)
    y = forward_substitution(fact["L"], b[fact["p"]], unit_diagonal=True)
    z = back_substitution(fact["U"], y)
    x = np.empty_like(z)
    x[fact["q"]] = z
    return x


def solve(A, b, pivoting: str = "partial") -> np.ndarray:
    """Solve A x = b by LU factorisation with the chosen pivoting ('partial' by default)."""
    return lu_solve(lu(A, pivoting), b)


def det(A) -> float:
    """Determinant from the LU factors: product of the pivots times the sign of the permutations."""
    f = lu(A, "partial")
    sign = _perm_sign(f["p"])
    return float(sign * np.prod(np.diag(f["U"])))


def _perm_sign(p) -> int:
    p, sign, seen = list(p), 1, set()
    for i in range(len(p)):
        if i in seen:
            continue
        j, length = i, 0
        while j not in seen:
            seen.add(j)
            j = p[j]
            length += 1
        if length % 2 == 0:
            sign = -sign
    return sign


def inverse(A) -> np.ndarray:
    """Inverse by solving A X = I column by column with one LU factorisation (rarely needed: solve instead)."""
    f = lu(A)
    n = np.asarray(A).shape[0]
    return np.column_stack([lu_solve(f, e) for e in np.eye(n)])


# ------------------------------------------------------------------ symmetric matrices
def cholesky(A) -> np.ndarray:
    """A = L L^T for a symmetric positive-definite matrix; raises if a pivot is not positive (the cheapest test of
    positive definiteness). Half the work of LU and needs no pivoting."""
    A = np.asarray(A, float)
    n = A.shape[0]
    L = np.zeros_like(A)
    for j in range(n):
        d = A[j, j] - L[j, :j] @ L[j, :j]
        if d <= 0:
            raise ValueError(f"Matrix is not positive definite (pivot {j} = {d:.3g}).")
        L[j, j] = np.sqrt(d)
        L[j + 1 :, j] = (A[j + 1 :, j] - L[j + 1 :, :j] @ L[j, :j]) / L[j, j]
    return L


def cholesky_solve(L, b) -> np.ndarray:
    """Solve A x = b from the Cholesky factor L (A = L L^T): two triangular solves."""
    return back_substitution(L.T, forward_substitution(L, b))


def ldlt(A) -> tuple:
    """A = L D L^T without square roots (works for symmetric indefinite matrices with nonzero pivots)."""
    A = np.asarray(A, float)
    n = A.shape[0]
    L, d = np.eye(n), np.zeros(n)
    for j in range(n):
        d[j] = A[j, j] - (L[j, :j] ** 2) @ d[:j]
        for i in range(j + 1, n):
            L[i, j] = (A[i, j] - (L[i, :j] * L[j, :j]) @ d[:j]) / d[j]
    return L, d


# ------------------------------------------------------------------ banded systems
def thomas(a, b, c, d) -> np.ndarray:
    """Tridiagonal solve in O(n): sub-diagonal a (a[0] unused), diagonal b, super-diagonal c (c[-1] unused)."""
    a, b, c, d = (np.asarray(v, float).copy() for v in (a, b, c, d))
    n = len(b)
    for i in range(1, n):
        w = a[i] / b[i - 1]
        b[i] -= w * c[i - 1]
        d[i] -= w * d[i - 1]
    x = np.empty(n)
    x[-1] = d[-1] / b[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (d[i] - c[i] * x[i + 1]) / b[i]
    return x


def banded_solve(A, b, lower: int, upper: int) -> np.ndarray:
    """Gaussian elimination without pivoting restricted to the band (work ~ n p q instead of n^3/3); suited to
    diagonally dominant or SPD banded matrices."""
    U = np.array(A, float)
    x = np.array(b, float)
    n = len(x)
    for k in range(n - 1):
        for i in range(k + 1, min(k + lower + 1, n)):
            m = U[i, k] / U[k, k]
            U[i, k : min(k + upper + 1, n)] -= m * U[k, k : min(k + upper + 1, n)]
            x[i] -= m * x[k]
    out = np.empty(n)
    for i in range(n - 1, -1, -1):
        hi = min(i + upper + 1, n)
        out[i] = (x[i] - U[i, i + 1 : hi] @ out[i + 1 : hi]) / U[i, i]
    return out


# ------------------------------------------------------------------ conditioning
def cond(A, p=1) -> float:
    """Condition number ||A|| ||A^-1|| in the 1-, infinity- or Frobenius norm (2-norm: see eigen.svd)."""
    return float(np.linalg.norm(A, p) * np.linalg.norm(inverse(A), p))


def condest(A) -> float:
    """Hager's 1-norm estimator of ||A^-1||_1 (Higham's refinement, a few solves with the LU factors), times
    ||A||_1. Usually exact or within a factor of 3, at O(n^2) cost instead of O(n^3)."""
    A = np.asarray(A, float)
    n = A.shape[0]
    f = lu(A)
    fT = lu(A.T)
    x = np.full(n, 1.0 / n)
    est = 0.0
    for _ in range(5):
        y = lu_solve(f, x)
        est_new = float(np.sum(np.abs(y)))
        xi = np.sign(y)
        xi[xi == 0] = 1.0
        z = lu_solve(fT, xi)
        j = int(np.argmax(np.abs(z)))
        if est_new <= est or np.max(np.abs(z)) <= z @ x:
            est = max(est, est_new)
            break
        est = est_new
        x = np.zeros(n)
        x[j] = 1.0
    # Higham's alternating-sign vector safeguard
    alt = np.array([(-1) ** i * (1 + i / (n - 1)) for i in range(n)]) if n > 1 else np.ones(1)
    est = max(est, 2 * float(np.sum(np.abs(lu_solve(f, alt)))) / (3 * n))
    return est * float(np.linalg.norm(A, 1))


def backward_error(A, x, b) -> float:
    """Normwise relative backward error ||b - A x|| / (||A|| ||x|| + ||b||) (Rigal-Gaches)."""
    r = np.asarray(b) - np.asarray(A) @ np.asarray(x)
    denom = float(np.linalg.norm(A, np.inf) * np.linalg.norm(x, np.inf) + np.linalg.norm(b, np.inf))
    return float(np.linalg.norm(r, np.inf) / denom) if denom > 0 else float(np.linalg.norm(r, np.inf))


def _compensated_residual_1d(A: np.ndarray, x: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Error-free TwoProd + TwoSum residual r = b - A @ x in simulated double-double (106-bit) precision
    (Dekker 1971; Ogita, Rump & Oishi, SIAM J. Sci. Comput. 26(6), 1955-1988, 2005), portable across platforms
    where numpy.longdouble is only 64-bit float64 (Windows MSVC and macOS ARM64)."""
    if (A.size and np.max(np.abs(A)) > 1e299) or (x.size and np.max(np.abs(x)) > 1e299):
        return (b.astype(np.longdouble) - A.astype(np.longdouble) @ x.astype(np.longdouble)).astype(float)
    split = float((1 << 27) + 1)
    c_a = split * A
    a_hi = c_a - (c_a - A)
    a_lo = A - a_hi
    c_x = split * x
    x_hi = c_x - (c_x - x)
    x_lo = x - x_hi
    prod = A * x[None, :]
    err_prod = (
        (a_hi * x_hi[None, :] - prod) + a_hi * x_lo[None, :] + a_lo * x_hi[None, :]
    ) + a_lo * x_lo[None, :]
    s = b.copy()
    comp = np.zeros_like(b)
    for j in range(A.shape[1]):
        y = -prod[:, j]
        t = s + y
        z = t - s
        err_sum = (s - (t - z)) + (y - z)
        comp += err_sum - err_prod[:, j]
        s = t
    return s + comp


def iterative_refinement(A, b, iterations: int = 3, extended: bool = True) -> dict:
    """Solve, then repeatedly correct x with the residual r = b - A x accumulated in simulated double-double
    (106-bit) precision via Dekker/Ogita-Rump-Oishi error-free TwoProd + TwoSum transformations when
    `extended=True` (portable across Linux, Windows, and macOS ARM64), solved with the same LU factors."""
    A = np.asarray(A, float)
    b = np.asarray(b, float)
    f = lu(A)
    x = lu_solve(f, b)
    hist = [x.copy()]
    for _ in range(iterations):
        if extended:
            if x.ndim == 1:
                r = _compensated_residual_1d(A, x, b)
            else:
                r = np.column_stack([_compensated_residual_1d(A, x[:, k], b[:, k]) for k in range(x.shape[1])])
        else:
            r = b - A @ x
        x = x + lu_solve(f, r)
        hist.append(x.copy())
    return {"x": x, "history": hist, "extended_available": bool(extended)}


# ------------------------------------------------------------------ QR
def gram_schmidt(A, modified: bool = True) -> tuple:
    """Thin QR by Gram-Schmidt. Classical GS loses orthogonality like eps kappa^2; modified GS like eps kappa."""
    A = np.asarray(A, float)
    m, n = A.shape
    Q, R = np.zeros((m, n)), np.zeros((n, n))
    V = A.copy()
    for j in range(n):
        v = V[:, j].copy() if modified else A[:, j].copy()
        if not modified:
            for i in range(j):
                R[i, j] = Q[:, i] @ A[:, j]
                v -= R[i, j] * Q[:, i]
        R[j, j] = np.linalg.norm(v)
        Q[:, j] = v / R[j, j]
        if modified:
            for k in range(j + 1, n):
                R[j, k] = Q[:, j] @ V[:, k]
                V[:, k] -= R[j, k] * Q[:, j]
    return Q, R


def householder_qr(A) -> tuple:
    """Full QR by Householder reflections: backward stable, orthogonality of Q to machine precision."""
    A = np.asarray(A, float)
    m, n = A.shape
    R = A.copy()
    Q = np.eye(m)
    steps = min(m - 1, n) if m <= n else min(m, n)
    for k in range(steps):
        x = R[k:, k]
        nx = np.linalg.norm(x)
        if nx == 0:
            continue
        alpha = -np.copysign(nx, x[0]) if x[0] != 0 else -nx
        v = x.copy()
        v[0] -= alpha
        nv = np.linalg.norm(v)
        if nv == 0:
            continue
        v /= nv
        R[k:, :] -= 2 * np.outer(v, v @ R[k:, :])
        Q[:, k:] -= 2 * np.outer(Q[:, k:] @ v, v)
    return Q, np.triu(R)


def givens_qr(A) -> tuple:
    """Full QR by Givens rotations, zeroing one entry at a time (suits sparse and Hessenberg matrices)."""
    A = np.asarray(A, float)
    m, n = A.shape
    R = A.copy()
    Q = np.eye(m)
    for j in range(n):
        for i in range(m - 1, j, -1):
            a, b = R[i - 1, j], R[i, j]
            if b == 0:
                continue
            r = np.hypot(a, b)
            c, s = a / r, b / r
            G = np.array([[c, s], [-s, c]])
            R[[i - 1, i], :] = G @ R[[i - 1, i], :]
            Q[:, [i - 1, i]] = Q[:, [i - 1, i]] @ G.T
    return Q, np.triu(R)


def lstsq_qr(A, b) -> dict:
    """Least squares min ||A x - b|| by Householder QR: R1 x = Q1^T b. Returns x and the residual norm."""
    A, b = np.asarray(A, float), np.asarray(b, float)
    m, n = A.shape
    Q, R = householder_qr(A)
    qtb = Q.T @ b
    x = back_substitution(R[:n, :n], qtb[:n])
    return {"x": x, "residual_norm": float(np.linalg.norm(qtb[n:])) if m > n else 0.0}


def lstsq_normal(A, b) -> np.ndarray:
    """Least squares by the normal equations A^T A x = A^T b with Cholesky: fast, but squares the condition number."""
    A, b = np.asarray(A, float), np.asarray(b, float)
    return cholesky_solve(cholesky(A.T @ A), A.T @ b)


# ------------------------------------------------------------------ test matrices
def hilbert(n: int) -> np.ndarray:
    """The Hilbert matrix H_ij = 1 / (i + j - 1): the classic ill-conditioned test matrix."""
    i = np.arange(n)
    return 1.0 / (i[:, None] + i[None, :] + 1)


def wilkinson_growth_matrix(n: int) -> np.ndarray:
    """Unit diagonal, -1 below, last column of ones: partial pivoting's worst case, growth factor 2^(n-1)."""
    A = np.eye(n) - np.tril(np.ones((n, n)), -1)
    A[:, -1] = 1.0
    return A


def poisson1d(n: int) -> np.ndarray:
    """The tridiagonal (-1, 2, -1) matrix of the 1-D Laplacian."""
    return 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
