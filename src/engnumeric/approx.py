"""Interpolation and approximation: Newton divided differences, barycentric Lagrange interpolation, Chebyshev
points, Chebyshev series with Clenshaw evaluation, Lebesgue constants, cubic splines with natural, clamped,
not-a-knot and periodic end conditions, B-splines by the Cox-de Boor recursion, cubic Hermite and monotone
(Fritsch-Carlson PCHIP) interpolation, minimax polynomials by the Remez exchange algorithm, and radial basis
function interpolation of scattered data in any dimension.

>>> import numpy as np
>>> from engnumeric import approx
>>> x = approx.chebyshev_points(20); f = lambda t: 1 / (1 + 25 * t**2)
>>> round(float(np.max(np.abs(approx.barycentric(x, f(x))(np.linspace(-1, 1, 1001)) - f(np.linspace(-1, 1, 1001))))), 4)
0.045
"""

from __future__ import annotations

import numpy as np

from .linalg import solve, thomas


# ------------------------------------------------------------------ polynomial interpolation
def divided_differences(x, y) -> np.ndarray:
    """Newton coefficients f[x0], f[x0,x1], ..., f[x0..xn]."""
    x = np.asarray(x, float)
    c = np.array(y, float)
    n = len(x)
    for j in range(1, n):
        c[j:] = (c[j:] - c[j - 1 : -1]) / (x[j:] - x[: n - j])
    return c


def newton_eval(x_nodes, coeffs, t):
    """Evaluate the Newton form by nested multiplication."""
    t = np.asarray(t, float)
    p = np.full_like(t, coeffs[-1], dtype=float)
    for k in range(len(coeffs) - 2, -1, -1):
        p = p * (t - x_nodes[k]) + coeffs[k]
    return p


def barycentric_weights(x) -> np.ndarray:
    """Barycentric weights w_j = 1 / prod_{k != j} (x_j - x_k), scaled to avoid overflow."""
    x = np.asarray(x, float)
    w = np.ones(len(x))
    for j in range(len(x)):
        d = x[j] - np.delete(x, j)
        w[j] = 1.0 / np.prod(d)
    return w / np.max(np.abs(w))


def barycentric(x, y, w=None):
    """Barycentric Lagrange interpolation (second form), O(n) per evaluation and numerically stable
    (Berrut & Trefethen 2004). Returns a callable."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    w = barycentric_weights(x) if w is None else np.asarray(w, float)

    def p(t):
        t = np.atleast_1d(np.asarray(t, float))
        d = t[:, None] - x[None, :]
        exact = d == 0
        d[exact] = 1.0
        q = w / d
        out = (q @ y) / q.sum(axis=1)
        rows, cols = np.nonzero(exact)
        out[rows] = y[cols]
        return out

    return p


def chebyshev_points(n: int, kind: int = 2, a: float = -1.0, b: float = 1.0) -> np.ndarray:
    """n Chebyshev points on [a, b]: kind 2 = extrema (including the endpoints), kind 1 = roots of T_n."""
    if n < 1:
        raise ValueError("n must be at least 1.")
    if n == 1:
        return np.array([0.5 * (a + b)], dtype=float)
    k = np.arange(n)
    t = np.cos(np.pi * k / (n - 1)) if kind == 2 else np.cos(np.pi * (2 * k + 1) / (2 * n))
    return np.sort(0.5 * (a + b) + 0.5 * (b - a) * t)


def chebyshev_weights(n: int) -> np.ndarray:
    """Barycentric weights of the n second-kind Chebyshev points (increasing): (-1)^j, halved at the ends."""
    w = (-1.0) ** np.arange(n)
    w[0] *= 0.5
    w[-1] *= 0.5
    return w


def lebesgue_constant(x, grid: int = 20001) -> float:
    """max over [min x, max x] of sum |l_j(t)|: the factor by which interpolation can exceed the best approximation."""
    x = np.asarray(x, float)
    t = np.linspace(x.min(), x.max(), grid)
    w = barycentric_weights(x)
    d = t[:, None] - x[None, :]
    d[d == 0] = 1e-300
    q = w / d
    return float(np.max(np.sum(np.abs(q), axis=1) / np.abs(q.sum(axis=1))))


def chebyshev_coefficients(f, n: int, a: float = -1.0, b: float = 1.0) -> np.ndarray:
    """Coefficients c_k of the degree n-1 Chebyshev interpolant sum c_k T_k at the n first-kind points."""
    k = np.arange(n)
    theta = np.pi * (k + 0.5) / n
    fx = np.asarray(f(0.5 * (a + b) + 0.5 * (b - a) * np.cos(theta)), float)
    c = np.array([2.0 / n * np.sum(fx * np.cos(j * theta)) for j in range(n)])
    c[0] /= 2
    return c


def clenshaw(c, t, a: float = -1.0, b: float = 1.0):
    """Evaluate sum c_k T_k(s) with s mapped from [a, b] by Clenshaw's recurrence (stable, O(n))."""
    s = (2 * np.asarray(t, float) - a - b) / (b - a)
    b1 = b2 = 0.0 * s
    for ck in c[:0:-1]:
        b1, b2 = 2 * s * b1 - b2 + ck, b1
    return s * b1 - b2 + c[0]


# ------------------------------------------------------------------ splines
class CubicSpline:
    """C2 cubic spline through (x, y). bc: 'natural' (S'' = 0 at the ends), 'clamped' (S' given by `slopes`),
    'not-a-knot' (S''' continuous at the second and second-last knots) or 'periodic'. Solves for the second
    derivatives M_i (tridiagonal, or a small dense system for not-a-knot and periodic)."""

    def __init__(self, x, y, bc: str = "natural", slopes=(0.0, 0.0)):
        x, y = np.asarray(x, float), np.asarray(y, float)
        if np.any(np.diff(x) <= 0):
            raise ValueError("x must be strictly increasing.")
        n = len(x)
        h = np.diff(x)
        d = np.diff(y) / h
        self.x, self.y, self.h = x, y, h
        if bc == "natural":
            M = np.zeros(n)
            if n > 2:
                M[1:-1] = thomas(np.r_[0, h[1:-1]], 2 * (h[:-1] + h[1:]), np.r_[h[1:-1], 0], 6 * np.diff(d))
        else:
            A = np.zeros((n, n))
            r = np.zeros(n)
            for i in range(1, n - 1):
                A[i, i - 1], A[i, i], A[i, i + 1] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
                r[i] = 6 * (d[i] - d[i - 1])
            if bc == "clamped":
                A[0, 0], A[0, 1], r[0] = 2 * h[0], h[0], 6 * (d[0] - slopes[0])
                A[-1, -2], A[-1, -1], r[-1] = h[-1], 2 * h[-1], 6 * (slopes[1] - d[-1])
            elif bc == "not-a-knot":
                if n < 4:
                    raise ValueError("not-a-knot cubic spline requires at least 4 knots.")
                A[0, 0], A[0, 1], A[0, 2] = h[1], -(h[0] + h[1]), h[0]
                A[-1, -3], A[-1, -2], A[-1, -1] = h[-1], -(h[-2] + h[-1]), h[-2]
            elif bc == "periodic":
                if abs(y[0] - y[-1]) > 1e-12 * max(1.0, abs(y[0])):
                    raise ValueError("Periodic spline needs y[0] == y[-1].")
                A[0, 0], A[0, -1] = 1.0, -1.0
                A[-1, 0], A[-1, 1], A[-1, -2], A[-1, -1] = 2 * h[0], h[0], h[-1], 2 * h[-1]
                r[-1] = 6 * (d[0] - d[-1])
            else:
                raise ValueError(bc)
            M = solve(A, r)
        self.M = M

    def _locate(self, t):
        return np.clip(np.searchsorted(self.x, t, side="right") - 1, 0, len(self.x) - 2)

    def __call__(self, t, nu: int = 0):
        t = np.asarray(t, float)
        i = self._locate(t)
        x0, h, M0, M1, y0, y1 = self.x[i], self.h[i], self.M[i], self.M[i + 1], self.y[i], self.y[i + 1]
        a, b = (self.x[i + 1] - t), (t - x0)
        if nu == 0:
            return M0 * a**3 / (6 * h) + M1 * b**3 / (6 * h) + (y0 / h - M0 * h / 6) * a + (y1 / h - M1 * h / 6) * b
        if nu == 1:
            return -M0 * a**2 / (2 * h) + M1 * b**2 / (2 * h) - (y0 / h - M0 * h / 6) + (y1 / h - M1 * h / 6)
        if nu == 2:
            return M0 * a / h + M1 * b / h
        raise ValueError("nu must be 0, 1 or 2")

    def integral(self) -> float:
        """Exact integral of the spline over [x0, xn]."""
        h = self.h
        return float(np.sum(h * (self.y[:-1] + self.y[1:]) / 2 - h**3 * (self.M[:-1] + self.M[1:]) / 24))


def bspline_basis(knots, k: int, i: int, t):
    """B-spline B_{i,k} of degree k on the knot vector, by the Cox-de Boor recursion."""
    t = np.asarray(t, float)
    knots = np.asarray(knots, float)
    if k == 0:
        last = knots[i + 1] == knots[-1] and knots[i] < knots[i + 1]
        return np.where((knots[i] <= t) & ((t < knots[i + 1]) | (last & (t == knots[i + 1]))), 1.0, 0.0)
    out = np.zeros_like(t)
    d1 = knots[i + k] - knots[i]
    d2 = knots[i + k + 1] - knots[i + 1]
    if d1 > 0:
        out += (t - knots[i]) / d1 * bspline_basis(knots, k - 1, i, t)
    if d2 > 0:
        out += (knots[i + k + 1] - t) / d2 * bspline_basis(knots, k - 1, i + 1, t)
    return out


def bspline(knots, coeffs, k: int):
    """Callable spline sum c_i B_{i,k}."""
    knots, coeffs = np.asarray(knots, float), np.asarray(coeffs, float)
    return lambda t: sum(c * bspline_basis(knots, k, i, t) for i, c in enumerate(coeffs))


def clamped_knots(breaks, k: int) -> np.ndarray:
    """Knot vector with k + 1 repeated end knots (the curve interpolates its first and last coefficient)."""
    b = np.asarray(breaks, float)
    return np.r_[np.full(k, b[0]), b, np.full(k, b[-1])]


def bspline_lsq(x, y, knots, k: int = 3) -> np.ndarray:
    """Least-squares B-spline coefficients for data (x, y) on a given knot vector."""
    nb = len(knots) - k - 1
    B = np.column_stack([bspline_basis(knots, k, i, x) for i in range(nb)])
    from .linalg import lstsq_qr

    return lstsq_qr(B, np.asarray(y, float))["x"]


def hermite(x, y, dy):
    """Piecewise cubic Hermite interpolant matching values and slopes (C1)."""
    x, y, dy = (np.asarray(v, float) for v in (x, y, dy))

    def p(t):
        t = np.asarray(t, float)
        i = np.clip(np.searchsorted(x, t, side="right") - 1, 0, len(x) - 2)
        h = x[i + 1] - x[i]
        s = (t - x[i]) / h
        h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
        return h00 * y[i] + h10 * h * dy[i] + h01 * y[i + 1] + h11 * h * dy[i + 1]

    return p


def pchip(x, y):
    """Monotone piecewise cubic interpolation (Fritsch-Carlson): slopes from weighted harmonic means of the
    secants, zero at local extrema, so monotone data give a monotone interpolant with no overshoot."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    h = np.diff(x)
    d = np.diff(y) / h
    m = np.zeros_like(y)
    for i in range(1, len(x) - 1):
        if d[i - 1] * d[i] > 0:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
    m[0] = _pchip_end(h[0], h[1], d[0], d[1]) if len(x) > 2 else d[0]
    m[-1] = _pchip_end(h[-1], h[-2], d[-1], d[-2]) if len(x) > 2 else d[-1]
    return hermite(x, y, m)


def _pchip_end(h0, h1, d0, d1):
    m = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
    if np.sign(m) != np.sign(d0):
        return 0.0
    if np.sign(d0) != np.sign(d1) and abs(m) > abs(3 * d0):
        return 3 * d0
    return m


# ------------------------------------------------------------------ minimax
def remez(
    f, degree: int, a: float = -1.0, b: float = 1.0, grid: int = 20001, tol: float = 1e-12, maxiter: int = 50
) -> dict:
    """Best uniform (minimax) polynomial approximation by the Remez exchange algorithm: solve for the polynomial
    whose error equioscillates on n + 2 reference points, move the references to the extrema of the error,
    repeat. The polynomial is kept in the Chebyshev basis for conditioning. Returns the Chebyshev coefficients,
    the levelled error E and the maximum error (equal to |E| at convergence, by Chebyshev's theorem)."""
    n = degree
    xs = np.linspace(a, b, grid)
    s_grid = (2 * xs - a - b) / (b - a)
    ref = 0.5 * (a + b) + 0.5 * (b - a) * np.cos(np.pi * np.arange(n + 2)[::-1] / (n + 1))
    fx_grid = np.asarray(f(xs), float)
    for it in range(1, maxiter + 1):
        s = (2 * ref - a - b) / (b - a)
        T = np.cos(np.outer(np.arccos(np.clip(s, -1, 1)), np.arange(n + 1)))
        A = np.column_stack([T, (-1.0) ** np.arange(n + 2)])
        sol = solve(A, np.asarray(f(ref), float))
        c, E = sol[:-1], sol[-1]
        err = fx_grid - np.cos(np.outer(np.arccos(np.clip(s_grid, -1, 1)), np.arange(n + 1))) @ c
        # new reference: the extremum of the error on each interval of constant sign
        sign_change = np.nonzero(np.diff(np.sign(err)))[0]
        bounds = np.r_[0, sign_change + 1, len(err)]
        cand = [lo + int(np.argmax(np.abs(err[lo:hi]))) for lo, hi in zip(bounds[:-1], bounds[1:]) if hi > lo]
        while len(cand) > n + 2:  # drop the smallest end extremum until n + 2 remain
            cand.pop(0 if abs(err[cand[0]]) < abs(err[cand[-1]]) else -1)
        max_err = float(np.max(np.abs(err)))
        if len(cand) == n + 2:
            ref = xs[cand]
        if max_err - abs(E) <= tol * max(1.0, max_err) + 1e-15:
            return {
                "coefficients": c,
                "E": float(E),
                "max_error": max_err,
                "iterations": it,
                "reference": ref,
                "interval": (a, b),
            }
    return {
        "coefficients": c,
        "E": float(E),
        "max_error": max_err,
        "iterations": maxiter,
        "reference": ref,
        "interval": (a, b),
    }


# ------------------------------------------------------------------ radial basis functions
RBF_KERNELS = {
    "gaussian": lambda r, eps: np.exp(-((eps * r) ** 2)),
    "multiquadric": lambda r, eps: np.sqrt(1 + (eps * r) ** 2),
    "inverse_multiquadric": lambda r, eps: 1 / np.sqrt(1 + (eps * r) ** 2),
    "thin_plate": lambda r, eps: np.where(r > 0, r**2 * np.log(np.where(r > 0, r, 1.0)), 0.0),
}


def rbf(points, values, kernel: str = "multiquadric", epsilon: float = 1.0):
    """Radial basis function interpolant s(x) = sum w_j phi(||x - x_j||) through scattered data in any dimension
    (thin-plate splines add a linear polynomial term). Returns a callable on arrays of points (m, d)."""
    P = np.atleast_2d(np.asarray(points, float))
    if P.shape[0] == 1 and np.ndim(points) == 1:
        P = P.T
    v = np.asarray(values, float)
    phi = RBF_KERNELS[kernel]
    R = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
    Phi = phi(R, epsilon)
    n, dim = P.shape
    if kernel == "thin_plate":
        Pp = np.column_stack([np.ones(n), P])
        A = np.block([[Phi, Pp], [Pp.T, np.zeros((dim + 1, dim + 1))]])
        sol = solve(A, np.r_[v, np.zeros(dim + 1)])
        w, poly = sol[:n], sol[n:]
    else:
        w, poly = solve(Phi, v), None

    def s(X):
        X = np.atleast_2d(np.asarray(X, float))
        if X.shape[1] != dim:
            X = X.T
        Rx = np.linalg.norm(X[:, None, :] - P[None, :, :], axis=2)
        out = phi(Rx, epsilon) @ w
        if poly is not None:
            out += poly[0] + X @ poly[1:]
        return out

    return s
