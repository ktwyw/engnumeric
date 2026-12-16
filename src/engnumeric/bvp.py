"""Boundary-value problems: linear second-order problems by finite differences with Dirichlet or Robin
conditions (ghost points), nonlinear problems by finite differences with Newton's method, the shooting method
built on the adaptive Runge-Kutta solver, Sturm-Liouville eigenvalue problems (vibrating strings and beams,
buckling), and Chebyshev spectral collocation with its differentiation matrix, which converges exponentially
for smooth solutions.

>>> import numpy as np
>>> from engnumeric import bvp
>>> x, y = bvp.linear_fd(lambda x: 0 * x, lambda x: 0 * x, lambda x: -np.ones_like(x), 0.0, 1.0, (0.0, 0.0), 50)
>>> round(float(np.max(np.abs(y - x * (1 - x) / 2))), 14)       # y'' = -1: FD is exact for quadratics
0.0
"""

from __future__ import annotations

import numpy as np

from .linalg import solve, thomas
from .ode import dopri45
from .roots import secant


def linear_fd(p, q, r, a: float, b: float, bc: tuple, n: int, robin: tuple | None = None) -> tuple:
    """y'' = p(x) y' + q(x) y + r(x) on [a, b] with n intervals (n + 1 nodes) and second-order central
    differences. bc = (y(a), y(b)) gives Dirichlet values. robin = (left, right), each None (use the Dirichlet
    value from bc) or (alpha, beta, g) meaning alpha y + beta y' = g at that end, imposed with a ghost point."""
    x = np.linspace(a, b, n + 1)
    h = (b - a) / n
    P, Q, R = p(x), q(x), r(x)
    lower = 1 + h / 2 * P
    diag = -(2 + h * h * Q)
    upper = 1 - h / 2 * P
    rhs = h * h * R
    lo, di, up, rh = lower.copy(), diag.copy(), upper.copy(), rhs.copy()
    left, right = robin if robin is not None else (None, None)
    if left is None:
        di[0], up[0], rh[0] = 1.0, 0.0, bc[0]
    else:  # ghost y_{-1} = y_1 - 2h (g0 - a0 y_0)/b0
        a0, b0, g0 = left
        di[0] = diag[0] + lower[0] * 2 * h * a0 / b0
        up[0] = upper[0] + lower[0]
        rh[0] = rhs[0] + lower[0] * 2 * h * g0 / b0
    if right is None:
        lo[-1], di[-1], rh[-1] = 0.0, 1.0, bc[1]
    else:  # ghost y_{n+1} = y_{n-1} + 2h (g1 - a1 y_n)/b1
        a1, b1, g1 = right
        di[-1] = diag[-1] - upper[-1] * 2 * h * a1 / b1
        lo[-1] = lower[-1] + upper[-1]
        rh[-1] = rhs[-1] - upper[-1] * 2 * h * g1 / b1
    return x, thomas(np.r_[0.0, lo[1:]], di, np.r_[up[:-1], 0.0], rh)


def nonlinear_fd(
    f, a: float, b: float, ya: float, yb: float, n: int, y0=None, tol: float = 1e-12, maxiter: int = 50
) -> dict:
    """y'' = f(x, y, y') with Dirichlet ends: central differences give a nonlinear tridiagonal system solved by
    Newton's method (Jacobian from difference quotients of f in y and y')."""
    x = np.linspace(a, b, n + 1)
    h = (b - a) / n
    y = np.linspace(ya, yb, n + 1) if y0 is None else np.array(y0, float)
    y[0], y[-1] = float(ya), float(yb)
    hist = []
    eps_fd = np.cbrt(np.finfo(float).eps)
    for k in range(1, maxiter + 1):
        yi = y[1:-1]
        yp = (y[2:] - y[:-2]) / (2 * h)
        F = (y[2:] - 2 * yi + y[:-2]) / h**2 - f(x[1:-1], yi, yp)
        ey = eps_fd * np.maximum(1.0, np.abs(yi))
        eyp = eps_fd * np.maximum(1.0, np.abs(yp))
        fy = (f(x[1:-1], yi + ey, yp) - f(x[1:-1], yi - ey, yp)) / (2 * ey)
        fyp = (f(x[1:-1], yi, yp + eyp) - f(x[1:-1], yi, yp - eyp)) / (2 * eyp)
        lower = 1 / h**2 + fyp / (2 * h)
        diag = -2 / h**2 - fy
        upper = 1 / h**2 - fyp / (2 * h)
        dy = thomas(np.r_[0.0, lower[1:]], diag, np.r_[upper[:-1], 0.0], -F)
        y[1:-1] += dy
        hist.append(float(np.max(np.abs(dy))))
        if hist[-1] <= tol * max(1.0, np.max(np.abs(y))):
            return {"x": x, "y": y, "iterations": k, "history": hist, "converged": True}
    return {"x": x, "y": y, "iterations": maxiter, "history": hist, "converged": False}


def shooting(f, a: float, b: float, ya: float, yb: float, s0: float, s1: float, rtol: float = 1e-10) -> dict:
    """Solve y'' = f(x, y, y'), y(a) = ya, y(b) = yb by guessing y'(a) = s and finding the root of
    F(s) = y(b; s) - yb with the secant method; each evaluation integrates the IVP with Dormand-Prince."""

    def endpoint(s):
        sol = dopri45(lambda x, u: np.array([u[1], f(x, u[0], u[1])]), (a, b), [ya, s], rtol=rtol, atol=rtol * 1e-2)
        return sol["y"][-1, 0] - yb

    r = secant(endpoint, s0, s1, tol=1e-12)
    sol = dopri45(lambda x, u: np.array([u[1], f(x, u[0], u[1])]), (a, b), [ya, r.x], rtol=rtol, atol=rtol * 1e-2)
    return {"slope": r.x, "x": sol["t"], "y": sol["y"][:, 0], "iterations": r.iterations}


def sturm_liouville(n: int, L: float = 1.0, k: int | None = None, p=None, q=None, w=None) -> dict:
    """Eigenvalues of -(p y')' + q y = lambda w y, y(0) = y(L) = 0, by second-order finite differences
    (symmetric generalised problem reduced to a standard one). With p = w = 1, q = 0 the exact eigenvalues are
    (m pi / L)^2."""
    x = np.linspace(0, L, n + 1)
    h = L / n
    xm = 0.5 * (x[:-1] + x[1:])
    P = p(xm) if p else np.ones(n)
    Q = q(x[1:-1]) if q else np.zeros(n - 1)
    W = w(x[1:-1]) if w else np.ones(n - 1)
    A = (np.diag(P[:-1] + P[1:]) - np.diag(P[1:-1], 1) - np.diag(P[1:-1], -1)) / h**2 + np.diag(Q)
    Wh = np.diag(1 / np.sqrt(W))
    from .eigen import jacobi_eigen

    e = jacobi_eigen(Wh @ A @ Wh)
    lam = e["eigenvalues"]
    vecs = Wh @ e["eigenvectors"]
    k = k or len(lam)
    return {"eigenvalues": lam[:k], "x": x, "modes": vecs[:, :k]}


def cheb(N: int) -> tuple:
    """Chebyshev differentiation matrix D and points x_j = cos(j pi / N) (Trefethen, Spectral Methods in MATLAB)."""
    if N == 0:
        return np.zeros((1, 1)), np.array([1.0])
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.r_[2.0, np.ones(N - 1), 2.0] * (-1.0) ** np.arange(N + 1)
    X = np.tile(x, (N + 1, 1)).T
    dX = X - X.T
    D = np.outer(c, 1 / c) / (dX + np.eye(N + 1))
    D -= np.diag(np.sum(D, axis=1))
    return D, x


def spectral_bvp(p, q, r, bc: tuple, N: int) -> tuple:
    """y'' = p y' + q y + r on [-1, 1] with y(-1) = bc[0], y(1) = bc[1] by Chebyshev collocation: exponential
    convergence for analytic solutions (a few dozen points reach machine precision)."""
    D, x = cheb(N)
    D2 = D @ D
    A = D2 - np.diag(p(x)) @ D - np.diag(q(x))
    rhs = r(x).astype(float)
    A[0, :], A[-1, :] = 0.0, 0.0
    A[0, 0], A[-1, -1] = 1.0, 1.0
    rhs[0], rhs[-1] = bc[1], bc[0]  # x_0 = 1, x_N = -1
    return x, solve(A, rhs)
