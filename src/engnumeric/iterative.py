"""Iterative methods for large linear systems: the stationary methods (Jacobi, Gauss-Seidel, SOR) with their
iteration matrices, spectral radii and the optimal relaxation factor; the Krylov methods (conjugate gradients,
preconditioned CG with Jacobi or incomplete-Cholesky preconditioners, right-preconditioned restarted GMRES,
and BiCGSTAB); and geometric multigrid V-cycles and Full Multigrid (fmg) for the 1-D and 2-D Poisson equations.
Matrices may be given as arrays or as matrix-vector product functions. Every method returns its residual history.

>>> import numpy as np
>>> from engnumeric import iterative, linalg
>>> A = linalg.poisson1d(50); b = np.ones(50)
>>> r = iterative.conjugate_gradient(A, b, tol=1e-12)
>>> r.converged, r.iterations        # CG solves an n x n SPD system in at most n steps (here 25, by symmetry)
(True, 25)
"""

from __future__ import annotations

import numpy as np

from ._common import Result


def _matvec(A):
    return A if callable(A) else (lambda x: A @ x)


# ------------------------------------------------------------------ stationary methods
def iteration_matrix(A, method: str = "jacobi", omega: float = 1.0) -> np.ndarray:
    """G such that x_{k+1} = G x_k + c for Jacobi, Gauss-Seidel or SOR (splitting A = D - L - U)."""
    key = method.replace("_", "-")
    A = np.asarray(A, float)
    D = np.diag(np.diag(A))
    L = -np.tril(A, -1)
    U = -np.triu(A, 1)
    if key == "jacobi":
        return np.linalg.solve(D, L + U)
    if key == "gauss-seidel":
        return np.linalg.solve(D - L, U)
    if key == "sor":
        return np.linalg.solve(D - omega * L, (1 - omega) * D + omega * U)
    raise ValueError(f"Unknown stationary iteration {method!r}.")


def spectral_radius(G) -> float:
    """Largest |eigenvalue|: the asymptotic error reduction factor of a stationary iteration."""
    return float(np.max(np.abs(np.linalg.eigvals(G))))


def optimal_omega(rho_jacobi: float) -> float:
    """Young's optimal SOR factor for consistently ordered matrices: 2 / (1 + sqrt(1 - rho_J^2))."""
    return 2.0 / (1.0 + np.sqrt(1.0 - rho_jacobi**2))


def _stationary(A, b, x0, tol, maxiter, update):
    A = np.asarray(A, float)
    b = np.asarray(b, float)
    x = np.zeros_like(b) if x0 is None else np.array(x0, float)
    nb = np.linalg.norm(b) or 1.0
    res = [float(np.linalg.norm(b - A @ x) / nb)]
    for k in range(1, maxiter + 1):
        update(A, b, x)
        res.append(float(np.linalg.norm(b - A @ x) / nb))
        if res[-1] < tol:
            return Result(x, True, k, residuals=res)
        if not np.isfinite(res[-1]) or res[-1] > 1e100:
            return Result(x, False, k, residuals=res, message="diverged")
    return Result(x, False, maxiter, residuals=res, message="maximum iterations")


def jacobi(A, b, x0=None, tol: float = 1e-10, maxiter: int = 10000) -> Result:
    """Jacobi iteration x <- D^-1 (b - (L + U) x): every component updated from the previous iterate."""

    def upd(A, b, x):
        x[:] = (b - A @ x + np.diag(A) * x) / np.diag(A)

    return _stationary(A, b, x0, tol, maxiter, upd)


def sor(A, b, omega: float = 1.0, x0=None, tol: float = 1e-10, maxiter: int = 10000) -> Result:
    """Successive over-relaxation; omega = 1 is Gauss-Seidel. Converges for SPD A when 0 < omega < 2."""

    def upd(A, b, x):
        for i in range(len(b)):
            sigma = A[i, :] @ x - A[i, i] * x[i]
            x[i] = (1 - omega) * x[i] + omega * (b[i] - sigma) / A[i, i]

    return _stationary(A, b, x0, tol, maxiter, upd)


def gauss_seidel(A, b, x0=None, tol: float = 1e-10, maxiter: int = 10000) -> Result:
    """Gauss-Seidel iteration: each component updated from the newest values, x <- (D + L)^-1 (b - U x)."""
    return sor(A, b, 1.0, x0, tol, maxiter)


# ------------------------------------------------------------------ Krylov methods
def conjugate_gradient(A, b, x0=None, M=None, tol: float = 1e-10, maxiter: int | None = None) -> Result:
    """(Preconditioned) conjugate gradients for SPD A. M is a function applying the preconditioner's inverse
    (z = M^-1 r) or None. In exact arithmetic CG terminates in at most n steps; its error falls like
    ((sqrt(kappa) - 1)/(sqrt(kappa) + 1))^k."""
    Av = _matvec(A)
    b = np.asarray(b, float)
    x = np.zeros_like(b) if x0 is None else np.array(x0, float)
    maxiter = maxiter or 10 * len(b)
    r = b - Av(x)
    z = M(r) if M else r
    p = z.copy()
    rz = r @ z
    nb = np.linalg.norm(b) or 1.0
    res = [float(np.linalg.norm(r) / nb)]
    for k in range(1, maxiter + 1):
        Ap = Av(p)
        alpha = rz / (p @ Ap)
        x += alpha * p
        r -= alpha * Ap
        res.append(float(np.linalg.norm(r) / nb))
        if res[-1] < tol:
            return Result(x, True, k, residuals=res)
        z = M(r) if M else r
        rz_new = r @ z
        p = z + (rz_new / rz) * p
        rz = rz_new
    return Result(x, False, maxiter, residuals=res, message="maximum iterations")


def jacobi_preconditioner(A):
    """Diagonal (Jacobi) preconditioner: a function applying D^-1."""
    d = np.diag(np.asarray(A, float)).copy()
    return lambda r: r / d


def incomplete_cholesky(A) -> np.ndarray:
    """IC(0): Cholesky restricted to the sparsity pattern of A (no fill-in)."""
    A = np.asarray(A, float)
    n = A.shape[0]
    L = np.tril(A).copy()
    pattern = L != 0
    for k in range(n):
        if L[k, k] <= 0:
            raise ValueError(f"IC(0) breakdown at pivot {k} ({L[k, k]:.3g} <= 0).")
        L[k, k] = np.sqrt(L[k, k])
        for i in range(k + 1, n):
            if pattern[i, k]:
                L[i, k] /= L[k, k]
        for j in range(k + 1, n):
            for i in range(j, n):
                if pattern[i, j]:
                    L[i, j] -= L[i, k] * L[j, k]
    return L


def ic_preconditioner(A):
    """Incomplete Cholesky IC(0) preconditioner: Cholesky with all fill-in dropped, applied as (L L^T)^-1."""
    L = incomplete_cholesky(A)
    from .linalg import back_substitution, forward_substitution

    return lambda r: back_substitution(L.T, forward_substitution(L, r))


def gmres(A, b, x0=None, restart: int = 50, tol: float = 1e-10, maxiter: int = 1000, M=None) -> Result:
    """Restarted GMRES(m) for general nonsingular A (optionally right-preconditioned by callable M applying M^-1):
    Arnoldi builds an orthonormal Krylov basis, Givens rotations keep the small least-squares problem triangular,
    and the true unpreconditioned residual norm ||b - A x|| is known at every step without forming x."""
    Av = _matvec(A)
    Minv = M if M is not None else (lambda v: v)
    b = np.asarray(b, float)
    n = len(b)
    x = np.zeros(n) if x0 is None else np.array(x0, float)
    nb = np.linalg.norm(b) or 1.0
    res = [float(np.linalg.norm(b - Av(x)) / nb)]
    total = 0
    while total < maxiter:
        r = b - Av(x)
        beta = np.linalg.norm(r)
        if beta / nb < tol:
            return Result(x, True, total, residuals=res)
        m = min(restart, maxiter - total)
        V = np.zeros((n, m + 1))
        H = np.zeros((m + 1, m))
        cs, sn = np.zeros(m), np.zeros(m)
        g = np.zeros(m + 1)
        g[0] = beta
        V[:, 0] = r / beta
        j_done = 0
        for j in range(m):
            w = Av(Minv(V[:, j]))
            for i in range(j + 1):  # modified Gram-Schmidt Arnoldi
                H[i, j] = V[:, i] @ w
                w -= H[i, j] * V[:, i]
            H[j + 1, j] = np.linalg.norm(w)
            if H[j + 1, j] > 0:
                V[:, j + 1] = w / H[j + 1, j]
            for i in range(j):  # apply previous rotations
                t = cs[i] * H[i, j] + sn[i] * H[i + 1, j]
                H[i + 1, j] = -sn[i] * H[i, j] + cs[i] * H[i + 1, j]
                H[i, j] = t
            d = np.hypot(H[j, j], H[j + 1, j])
            cs[j], sn[j] = H[j, j] / d, H[j + 1, j] / d
            H[j, j], H[j + 1, j] = d, 0.0
            g[j + 1] = -sn[j] * g[j]
            g[j] = cs[j] * g[j]
            total += 1
            j_done = j + 1
            res.append(float(abs(g[j + 1]) / nb))
            if res[-1] < tol or H[j + 1, j] == 0 and d == 0:
                break
        y = np.zeros(j_done)
        for i in range(j_done - 1, -1, -1):
            y[i] = (g[i] - H[i, i + 1 : j_done] @ y[i + 1 :]) / H[i, i]
        x = x + Minv(V[:, :j_done] @ y)
        if res[-1] < tol:
            return Result(x, True, total, residuals=res)
    return Result(x, False, total, residuals=res, message="maximum iterations")


def bicgstab(A, b, x0=None, tol: float = 1e-10, maxiter: int = 2000, M=None) -> Result:
    """Bi-conjugate gradient stabilised (van der Vorst 1992) for nonsymmetric A, optionally right-preconditioned
    by callable M applying M^-1: short recurrences, no restart."""
    Av = _matvec(A)
    Minv = M if M is not None else (lambda u: u)
    b = np.asarray(b, float)
    x = np.zeros_like(b) if x0 is None else np.array(x0, float)
    r = b - Av(x)
    r_hat = r.copy()
    rho = alpha = omega = 1.0
    v = p = np.zeros_like(b)
    nb = np.linalg.norm(b) or 1.0
    res = [float(np.linalg.norm(r) / nb)]
    for k in range(1, maxiter + 1):
        rho_new = r_hat @ r
        if rho_new == 0:
            return Result(x, False, k, residuals=res, message="breakdown")
        beta = (rho_new / rho) * (alpha / omega)
        p = r + beta * (p - omega * v)
        p_hat = Minv(p)
        v = Av(p_hat)
        denom_alpha = float(r_hat @ v)
        if denom_alpha == 0.0:
            return Result(x, False, k, residuals=res, message="breakdown")
        alpha = rho_new / denom_alpha
        s = r - alpha * v
        if np.linalg.norm(s) / nb < tol:
            x += alpha * p_hat
            res.append(float(np.linalg.norm(s) / nb))
            return Result(x, True, k, residuals=res)
        s_hat = Minv(s)
        t = Av(s_hat)
        tt = float(t @ t)
        if tt == 0.0:
            return Result(x, False, k, residuals=res, message="breakdown")
        omega = (t @ s) / tt
        if omega == 0.0:
            return Result(x, False, k, residuals=res, message="breakdown")
        x += alpha * p_hat + omega * s_hat
        r = s - omega * t
        rho = rho_new
        res.append(float(np.linalg.norm(r) / nb))
        if res[-1] < tol:
            return Result(x, True, k, residuals=res)
    return Result(x, False, maxiter, residuals=res, message="maximum iterations")


# ------------------------------------------------------------------ multigrid
def poisson2d(n: int) -> np.ndarray:
    """Dense matrix of the 5-point Laplacian (-u_xx - u_yy, unit spacing) on an n x n interior grid."""
    T = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    eye = np.eye(n)
    return np.kron(eye, T) + np.kron(T, eye)


def _apply_poisson(u, h):
    """-Laplacian of u on a grid with zero Dirichlet boundary (u holds interior values), 1-D or 2-D."""
    if u.ndim == 1:
        up = np.pad(u, 1)
        return (2 * up[1:-1] - up[:-2] - up[2:]) / h**2
    up = np.pad(u, 1)
    return (4 * up[1:-1, 1:-1] - up[:-2, 1:-1] - up[2:, 1:-1] - up[1:-1, :-2] - up[1:-1, 2:]) / h**2


def _smooth(u, f, h, sweeps, weight):
    diag = (2.0 if u.ndim == 1 else 4.0) / h**2
    for _ in range(sweeps):
        u = u + weight * (f - _apply_poisson(u, h)) / diag
    return u


def _restrict(r):
    """Full weighting from fine (2m + 1 points per side) to coarse (m points per side)."""
    if r.ndim == 1:
        return 0.25 * r[:-2:2] + 0.5 * r[1:-1:2] + 0.25 * r[2::2]
    rx = 0.25 * r[:-2:2, :] + 0.5 * r[1:-1:2, :] + 0.25 * r[2::2, :]
    return 0.25 * rx[:, :-2:2] + 0.5 * rx[:, 1:-1:2] + 0.25 * rx[:, 2::2]


def _prolong(e, n_fine):
    """Linear (bilinear) interpolation from coarse to fine."""
    if e.ndim == 1:
        ep = np.pad(e, 1)
        out = np.zeros(n_fine)
        out[1::2] = e
        out[0::2] = 0.5 * (ep[:-1] + ep[1:])
        return out
    tmp = np.zeros((n_fine, e.shape[1]))
    ep = np.pad(e, ((1, 1), (0, 0)))
    tmp[1::2, :] = e
    tmp[0::2, :] = 0.5 * (ep[:-1, :] + ep[1:, :])
    out = np.zeros((n_fine, n_fine))
    tp = np.pad(tmp, ((0, 0), (1, 1)))
    out[:, 1::2] = tmp
    out[:, 0::2] = 0.5 * (tp[:, :-1] + tp[:, 1:])
    return out


def _check_mg_grid(arr: np.ndarray) -> int:
    if arr.ndim not in (1, 2):
        raise ValueError(f"Multigrid expects a 1-D or 2-D interior array (got ndim={arr.ndim}).")
    n = arr.shape[0]
    if arr.ndim == 2 and arr.shape[1] != n:
        raise ValueError(f"2-D multigrid requires a square n x n interior grid (got {arr.shape}).")
    if n < 1 or ((n + 1) & n) != 0:
        raise ValueError(f"Geometric multigrid requires n = 2^k - 1 interior points per side (got n={n}).")
    return n


def v_cycle(u, f, h, pre: int = 2, post: int = 2, weight: float | None = None):
    """One multigrid V-cycle for -Laplacian u = f with zero Dirichlet boundaries on a grid of 2^k - 1 interior
    points per side: weighted-Jacobi smoothing, full-weighting restriction, recursive coarse solve, linear
    interpolation. Smoothing damps high-frequency error; the coarse grid removes the smooth error."""
    u = np.asarray(u, float)
    f = np.asarray(f, float)
    n = _check_mg_grid(u)
    weight = weight if weight is not None else (2 / 3 if u.ndim == 1 else 0.8)
    if n <= 3:  # coarsest grid: solve exactly
        M = (2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)) / h**2 if u.ndim == 1 else poisson2d(n) / h**2
        return np.linalg.solve(M, f.ravel()).reshape(f.shape)
    u = _smooth(u, f, h, pre, weight)
    r = f - _apply_poisson(u, h)
    rc = _restrict(r)
    ec = v_cycle(np.zeros_like(rc), rc, 2 * h, pre, post, weight)
    u = u + _prolong(ec, n)
    return _smooth(u, f, h, post, weight)


def fmg(f, h: float, cycles: int = 1, pre: int = 2, post: int = 2) -> np.ndarray:
    """Full Multigrid (nested iteration, Briggs et al. 2000): restrict the right-hand side to the coarsest grid,
    solve directly, and prolongate upward with `cycles` V-cycles per level. Reaches discretization-level accuracy
    in O(N) total work."""
    f = np.asarray(f, float)
    n = _check_mg_grid(f)
    if n <= 3:
        M = (2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)) / h**2 if f.ndim == 1 else poisson2d(n) / h**2
        return np.linalg.solve(M, f.ravel()).reshape(f.shape)
    fc = _restrict(f)
    uc = fmg(fc, 2 * h, cycles=cycles, pre=pre, post=post)
    u = _prolong(uc, n)
    for _ in range(cycles):
        u = v_cycle(u, f, h, pre=pre, post=post)
    return u


def multigrid(f, h: float, tol: float = 1e-10, maxiter: int = 50, u0=None) -> Result:
    """Repeated V-cycles; the residual falls by a roughly grid-independent factor per cycle."""
    f = np.asarray(f, float)
    _check_mg_grid(f)
    u = np.zeros_like(f) if u0 is None else np.array(u0, float)
    nf = np.linalg.norm(f) or 1.0
    res = [float(np.linalg.norm(f - _apply_poisson(u, h)) / nf)]
    for k in range(1, maxiter + 1):
        u = v_cycle(u, f, h)
        res.append(float(np.linalg.norm(f - _apply_poisson(u, h)) / nf))
        if res[-1] < tol:
            return Result(u, True, k, residuals=res)
    return Result(u, False, maxiter, residuals=res, message="maximum iterations")
