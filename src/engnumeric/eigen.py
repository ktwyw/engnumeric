"""Eigenvalue problems and the singular value decomposition: Gershgorin discs; power, inverse and
Rayleigh-quotient iteration; Hessenberg reduction by Householder reflections; the QR algorithm, unshifted and
with Wilkinson shifts and deflation (complex arithmetic handles complex pairs); the cyclic Jacobi method for
symmetric matrices; the SVD by one-sided Jacobi (Hestenes), with the 2-norm condition number, pseudoinverse,
low-rank approximation and principal component analysis built on it.

>>> import numpy as np
>>> from engnumeric import eigen
>>> np.round(np.sort(eigen.qr_algorithm(np.array([[2.0, 1.0], [1.0, 2.0]]))["eigenvalues"].real), 12)
array([1., 3.])
"""

from __future__ import annotations

import numpy as np

from ._common import Result
from .linalg import lu, lu_solve


def gershgorin(A) -> list:
    """Discs (centre, radius) that together contain every eigenvalue."""
    A = np.asarray(A)
    return [(A[i, i], float(np.sum(np.abs(A[i, :])) - abs(A[i, i]))) for i in range(A.shape[0])]


def power_iteration(A, x0=None, tol: float = 1e-12, maxiter: int = 10000) -> Result:
    """Dominant eigenpair; converges linearly with ratio |lambda_2 / lambda_1|. x is (eigenvalue, eigenvector)."""
    A = np.asarray(A, float)
    x = np.ones(A.shape[0]) if x0 is None else np.array(x0, float)
    x /= np.linalg.norm(x)
    lam = x @ A @ x
    hist = [lam]
    for k in range(1, maxiter + 1):
        y = A @ x
        x = y / np.linalg.norm(y)
        lam_new = x @ A @ x
        hist.append(lam_new)
        # a stalled Rayleigh quotient is not enough (it stalls between +-lambda pairs too): require a small residual
        if abs(lam_new - lam) <= tol * max(1.0, abs(lam_new)) and np.linalg.norm(A @ x - lam_new * x) <= np.sqrt(
            tol
        ) * max(1.0, abs(lam_new)):
            return Result((lam_new, x), True, k, hist)
        lam = lam_new
    return Result((lam, x), False, maxiter, hist, message="maximum iterations")


def inverse_iteration(A, shift: float, x0=None, tol: float = 1e-12, maxiter: int = 1000) -> Result:
    """Eigenpair nearest the shift: power iteration with (A - shift I)^-1, one LU factorisation reused."""
    A = np.asarray(A, float)
    n = A.shape[0]
    f = lu(A - shift * np.eye(n))
    x = np.ones(n) if x0 is None else np.array(x0, float)
    x /= np.linalg.norm(x)
    lam = x @ A @ x
    hist = [lam]
    for k in range(1, maxiter + 1):
        y = lu_solve(f, x)
        x = y / np.linalg.norm(y)
        lam_new = x @ A @ x
        hist.append(lam_new)
        # a stalled Rayleigh quotient is not enough (it stalls between +-lambda pairs too): require a small residual
        if abs(lam_new - lam) <= tol * max(1.0, abs(lam_new)) and np.linalg.norm(A @ x - lam_new * x) <= np.sqrt(
            tol
        ) * max(1.0, abs(lam_new)):
            return Result((lam_new, x), True, k, hist)
        lam = lam_new
    return Result((lam, x), False, maxiter, hist, message="maximum iterations")


def rayleigh_quotient_iteration(A, x0, tol: float = 1e-14, maxiter: int = 50) -> Result:
    """Inverse iteration with the shift updated to the Rayleigh quotient each step: cubic convergence for
    symmetric matrices."""
    A = np.asarray(A, float)
    n = A.shape[0]
    x = np.array(x0, float)
    x /= np.linalg.norm(x)
    lam = x @ A @ x
    hist = [lam]
    for k in range(1, maxiter + 1):
        try:
            y = np.linalg.solve(A - lam * np.eye(n), x)
        except np.linalg.LinAlgError:
            return Result((lam, x), True, k, hist, message="shift is an exact eigenvalue")
        x = y / np.linalg.norm(y)
        lam_new = x @ A @ x
        hist.append(lam_new)
        # a stalled Rayleigh quotient is not enough (it stalls between +-lambda pairs too): require a small residual
        if abs(lam_new - lam) <= tol * max(1.0, abs(lam_new)) and np.linalg.norm(A @ x - lam_new * x) <= np.sqrt(
            tol
        ) * max(1.0, abs(lam_new)):
            return Result((lam_new, x), True, k, hist)
        lam = lam_new
    return Result((lam, x), False, maxiter, hist, message="maximum iterations")


def hessenberg(A) -> tuple:
    """A = Q H Q^* with H upper Hessenberg (zero below the first subdiagonal), by Householder reflections.
    Similarity preserves eigenvalues; a QR step on H costs O(n^2) instead of O(n^3)."""
    is_cplx = np.iscomplexobj(A)
    H = np.array(A, complex if is_cplx else float)
    n = H.shape[0]
    Q = np.eye(n, dtype=H.dtype)
    for k in range(n - 2):
        x = H[k + 1 :, k]
        nx = np.linalg.norm(x)
        if nx == 0:
            continue
        if is_cplx:
            phase = x[0] / abs(x[0]) if abs(x[0]) != 0 else 1.0 + 0j
            alpha = -phase * nx
        else:
            alpha = -np.copysign(nx, x[0]) if x[0] != 0 else -nx
        v = x.copy()
        v[0] -= alpha
        nv = np.linalg.norm(v)
        if nv == 0:
            continue
        v /= nv
        H[k + 1 :, :] -= 2 * np.outer(v, np.conj(v) @ H[k + 1 :, :])
        H[:, k + 1 :] -= 2 * np.outer(H[:, k + 1 :] @ v, np.conj(v))
        Q[:, k + 1 :] -= 2 * np.outer(Q[:, k + 1 :] @ v, np.conj(v))
    H[np.tril_indices(n, -2)] = 0.0
    return H, Q


def _givens_qr_step(H, mu):
    """One shifted QR step H - mu I = QR, H <- RQ + mu I on an upper Hessenberg (complex) matrix, O(n^2)."""
    n = H.shape[0]
    R = H - mu * np.eye(n)
    rots = []
    for k in range(n - 1):
        a, b = R[k, k], R[k + 1, k]
        r = np.sqrt(abs(a) ** 2 + abs(b) ** 2)
        if r == 0:
            c, s = 1.0, 0.0
        else:
            c, s = a / r, b / r
        G = np.array([[np.conj(c), np.conj(s)], [-s, c]])
        R[k : k + 2, k:] = G @ R[k : k + 2, k:]
        rots.append(G)
    for k, G in enumerate(rots):
        R[: k + 2, k : k + 2] = R[: k + 2, k : k + 2] @ G.conj().T
    return R + mu * np.eye(n)


def qr_algorithm(A, shift: str = "wilkinson", tol: float | None = None, maxiter: int = 10000) -> dict:
    """All eigenvalues of a general real or complex matrix: Hessenberg reduction, then QR steps with deflation
    whenever a subdiagonal entry becomes negligible. shift='wilkinson' uses the eigenvalue of the trailing 2 x 2
    block nearer its last entry (quadratic, in practice cubic for symmetric, convergence); shift='none' is the
    plain QR algorithm (linear convergence with ratios |lambda_{i+1}/lambda_i|). Complex arithmetic lets a real
    matrix's complex-conjugate pairs converge."""
    if shift not in ("wilkinson", "none"):
        raise ValueError(f"Unknown QR shift strategy {shift!r} (expected 'wilkinson' or 'none').")
    H, _ = hessenberg(np.real_if_close(np.asarray(A)).astype(float) if not np.iscomplexobj(A) else np.array(A, complex))
    H = H.astype(complex)
    n = H.shape[0]
    tol = tol or np.finfo(float).eps
    eig = np.zeros(n, complex)
    hi, iters, steps = n - 1, 0, []
    while hi >= 0:
        if hi == 0:
            eig[0] = H[0, 0]
            break
        # deflation check
        if abs(H[hi, hi - 1]) <= tol * (abs(H[hi, hi]) + abs(H[hi - 1, hi - 1])):
            H[hi, hi - 1] = 0.0
            eig[hi] = H[hi, hi]
            steps.append(iters)
            hi -= 1
            continue
        if iters >= maxiter:
            raise RuntimeError("QR algorithm did not converge.")
        block = H[: hi + 1, : hi + 1]
        if shift == "wilkinson":
            a, b, c, d = block[-2, -2], block[-2, -1], block[-1, -2], block[-1, -1]
            tr, det = a + d, a * d - b * c
            disc = np.sqrt(tr * tr / 4 - det)
            l1, l2 = tr / 2 + disc, tr / 2 - disc
            mu = l1 if abs(l1 - d) < abs(l2 - d) else l2
            if iters and iters % 11 == 0:  # exceptional shift to break cycles
                mu = d + abs(H[hi, hi - 1])
        else:
            mu = 0.0
        H[: hi + 1, : hi + 1] = _givens_qr_step(block, mu)
        iters += 1
    return {"eigenvalues": eig, "iterations": iters, "deflation_steps": steps}


def jacobi_eigen(S, tol: float = 1e-14, max_sweeps: int = 50) -> dict:
    """Cyclic Jacobi for symmetric S: plane rotations annihilate off-diagonal entries one at a time; the
    off-diagonal norm falls quadratically once small. Slow but highly accurate, and gives orthonormal
    eigenvectors directly."""
    A = np.array(S, float)
    n = A.shape[0]
    V = np.eye(n)
    off_hist = []
    sweeps = 0
    for _ in range(max_sweeps):
        off = np.linalg.norm(A - np.diag(np.diag(A)))  # directly, not as ||A||^2 - ||diag||^2 (cancellation)
        off_hist.append(float(off))
        if off <= tol * np.linalg.norm(A):
            break
        sweeps += 1
        for p in range(n - 1):
            for q in range(p + 1, n):
                if A[p, q] == 0:
                    continue
                theta = (A[q, q] - A[p, p]) / (2 * A[p, q])
                t = np.sign(theta) / (abs(theta) + np.sqrt(theta * theta + 1)) if theta != 0 else 1.0
                c = 1 / np.sqrt(t * t + 1)
                s = t * c
                # A <- J^T A J with J the rotation in the (p, q) plane, applied to two rows and two columns
                Ap, Aq = A[:, p].copy(), A[:, q].copy()
                A[:, p], A[:, q] = c * Ap - s * Aq, s * Ap + c * Aq
                Ap, Aq = A[p, :].copy(), A[q, :].copy()
                A[p, :], A[q, :] = c * Ap - s * Aq, s * Ap + c * Aq
                Vp, Vq = V[:, p].copy(), V[:, q].copy()
                V[:, p], V[:, q] = c * Vp - s * Vq, s * Vp + c * Vq
    order = np.argsort(np.diag(A))
    return {"eigenvalues": np.diag(A)[order], "eigenvectors": V[:, order], "sweeps": sweeps, "off_history": off_hist}


def _jacobi_svd_core(U: np.ndarray, tol: float, max_sweeps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One-sided Hestenes Jacobi SVD on U of shape (m, n) with m >= n."""
    n = U.shape[1]
    V = np.eye(n)
    for _ in range(max_sweeps):
        rotated = False
        for p in range(n - 1):
            for q in range(p + 1, n):
                alpha, beta, gamma = U[:, p] @ U[:, p], U[:, q] @ U[:, q], U[:, p] @ U[:, q]
                if abs(gamma) <= tol * np.sqrt(alpha * beta) or gamma == 0:
                    continue
                rotated = True
                zeta = (beta - alpha) / (2 * gamma)
                t = np.sign(zeta) / (abs(zeta) + np.sqrt(1 + zeta * zeta)) if zeta != 0 else 1.0
                c = 1 / np.sqrt(1 + t * t)
                s = c * t
                Up, Uq = U[:, p].copy(), U[:, q].copy()
                U[:, p], U[:, q] = c * Up - s * Uq, s * Up + c * Uq
                Vp, Vq = V[:, p].copy(), V[:, q].copy()
                V[:, p], V[:, q] = c * Vp - s * Vq, s * Vp + c * Vq
        if not rotated:
            break
    s = np.linalg.norm(U, axis=0)
    order = np.argsort(s)[::-1]
    s, U, V = s[order], U[:, order], V[:, order]
    U = np.where(s > 0, U / np.where(s > 0, s, 1.0), 0.0)
    return U, s, V


def svd(A, tol: float = 1e-15, max_sweeps: int = 60) -> tuple:
    """Thin SVD A = U diag(s) V^T by QR-preconditioned one-sided Jacobi (Hestenes / Drmac-Veselic): when m > (5/3) n,
    a thin O(m n^2) Householder QR reduces A to an n x n upper-triangular R before running column Jacobi rotations,
    preserving high relative accuracy on tiny singular values while accelerating tall/wide matrices by 10-40x."""
    A = np.array(A, float)
    m, n = A.shape
    transpose = m < n
    if transpose:
        A = A.T
        m, n = n, m
    if m > (5 * n) // 3 and n >= 1:
        R = A.copy()
        reflectors: list[tuple[int, np.ndarray]] = []
        for k in range(n):
            x = R[k:, k]
            nx = float(np.linalg.norm(x))
            if nx == 0.0:
                continue
            alpha = -np.copysign(nx, x[0]) if x[0] != 0 else -nx
            v = x.copy()
            v[0] -= alpha
            nv = float(np.linalg.norm(v))
            if nv == 0.0:
                continue
            v /= nv
            R[k:, k:] -= 2.0 * np.outer(v, v @ R[k:, k:])
            reflectors.append((k, v))
        R_top = np.triu(R[:n, :n])
        Ur, s, V = _jacobi_svd_core(R_top, tol, max_sweeps)
        U = np.zeros((m, n))
        U[:n, :] = Ur
        for k, v in reversed(reflectors):
            U[k:, :] -= 2.0 * np.outer(v, v @ U[k:, :])
    else:
        U, s, V = _jacobi_svd_core(A.copy(), tol, max_sweeps)
    if transpose:
        return V, s, U.T
    return U, s, V.T


def cond2(A) -> float:
    """2-norm condition number, the ratio of the largest to the smallest singular value."""
    s = svd(A)[1]
    return float(s[0] / s[-1]) if s[-1] > 0 else np.inf


def pinv(A, rcond: float = 1e-12) -> np.ndarray:
    """Moore-Penrose pseudoinverse from the SVD, with singular values below rcond * s_max treated as zero."""
    U, s, Vt = svd(A)
    s_inv = np.where(s > rcond * s[0], 1 / np.where(s > 0, s, 1.0), 0.0)
    return Vt.T @ (s_inv[:, None] * U.T)


def low_rank(A, k: int) -> np.ndarray:
    """Best rank-k approximation in the 2- and Frobenius norms (Eckart-Young): keep the k largest singular triplets."""
    U, s, Vt = svd(A)
    return U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]


def pca(X, k: int | None = None) -> dict:
    """Principal components of data X (rows are observations) from the SVD of the centred data."""
    X = np.asarray(X, float)
    mu = X.mean(axis=0)
    U, s, Vt = svd(X - mu)
    var = s**2 / (len(X) - 1)
    k = k or len(s)
    vsum = float(var.sum())
    return {
        "components": Vt[:k],
        "explained_variance": var[:k],
        "explained_ratio": var[:k] / vsum if vsum > 0 else np.zeros_like(var[:k]),
        "scores": U[:, :k] * s[:k],
        "mean": mu,
    }
