"""Numerical integration: composite Newton-Cotes rules and Romberg; Gaussian quadrature for Legendre,
Chebyshev, Laguerre and Hermite weights by the Golub-Welsch eigenvalue method; the Gauss-Kronrod (7, 15) pair
and globally adaptive integration with error estimates; adaptive Simpson; Clenshaw-Curtis; tanh-sinh (double
exponential) quadrature for endpoint singularities; semi-infinite intervals by substitution; product Gauss
rules in 2-D; and Monte Carlo against quasi-Monte Carlo (Halton) in many dimensions.

Integrands are evaluated on arrays of points (use numpy functions), except in adaptive_simpson and tanh_sinh,
which call f one point at a time.

>>> import numpy as np
>>> from engnumeric import quadrature as q
>>> x, w = q.gauss(5, "legendre")
>>> round(float(w @ x**8), 12) == round(2 / 9, 12)      # 5 points integrate degree 9 exactly
True
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from .eigen import jacobi_eigen


# ------------------------------------------------------------------ Newton-Cotes and Romberg
def composite(f, a: float, b: float, n: int, rule: str = "simpson") -> float:
    """Composite midpoint, trapezoid or Simpson rule with n subintervals (n even for Simpson)."""
    if rule not in ("midpoint", "trapezoid", "simpson"):
        raise ValueError(f"Unknown rule {rule!r}.")
    if rule == "simpson" and n % 2:
        raise ValueError("Simpson's rule needs an even number of subintervals.")
    h = (b - a) / n
    if rule == "midpoint":
        return h * float(np.sum(f(a + h * (np.arange(n) + 0.5))))
    y = np.asarray(f(np.linspace(a, b, n + 1)), float)
    if rule == "trapezoid":
        return h * float(y[0] / 2 + y[1:-1].sum() + y[-1] / 2)
    return h / 3 * float(y[0] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum() + y[-1])


def romberg(f, a: float, b: float, levels: int = 10) -> np.ndarray:
    """Romberg table: trapezoid rules with halving steps in column 0, Richardson extrapolation across the rows
    (column k has error O(h^(2k+2)) for smooth f). Returns the lower-triangular table; R[-1, -1] is the estimate."""
    R = np.zeros((levels, levels))
    h = b - a
    R[0, 0] = h / 2 * (f(a) + f(b))
    for i in range(1, levels):
        h /= 2
        R[i, 0] = R[i - 1, 0] / 2 + h * float(np.sum(f(a + h * np.arange(1, 2**i, 2))))
        for k in range(1, i + 1):
            R[i, k] = R[i, k - 1] + (R[i, k - 1] - R[i - 1, k - 1]) / (4**k - 1)
    return R


# ------------------------------------------------------------------ Gaussian quadrature
def golub_welsch(alpha, beta, mu0: float) -> tuple:
    """Nodes and weights of the Gauss rule for the orthogonal polynomials with three-term recurrence coefficients
    alpha_k (diagonal) and beta_k (k = 1..n-1, off-diagonal squared): the nodes are the eigenvalues of the
    symmetric tridiagonal Jacobi matrix, the weights mu0 times the squared first components of its eigenvectors."""
    J = np.diag(np.asarray(alpha, float)) + np.diag(np.sqrt(beta), 1) + np.diag(np.sqrt(beta), -1)
    e = jacobi_eigen(J)
    return e["eigenvalues"], mu0 * e["eigenvectors"][0, :] ** 2


def gauss(n: int, kind: str = "legendre") -> tuple:
    """n-point Gauss rule, exact for polynomials of degree 2n - 1 against the weight:
    legendre 1 on [-1, 1]; chebyshev 1/sqrt(1 - x^2) on [-1, 1]; laguerre e^-x on [0, inf); hermite e^(-x^2) on R."""
    k = np.arange(1, n)
    if kind == "legendre":
        return golub_welsch(np.zeros(n), k**2 / (4.0 * k**2 - 1), 2.0)
    if kind == "chebyshev":
        beta = np.full(n - 1, 0.25)
        if n > 1:
            beta[0] = 0.5
        return golub_welsch(np.zeros(n), beta, math.pi)
    if kind == "laguerre":
        return golub_welsch(2.0 * np.arange(n) + 1, k.astype(float) ** 2, 1.0)
    if kind == "hermite":
        return golub_welsch(np.zeros(n), k / 2.0, math.sqrt(math.pi))
    raise ValueError(kind)


def gauss_legendre(f, a: float, b: float, n: int = 10) -> float:
    """Gauss-Legendre quadrature of f on [a, b] with n points: exact for polynomials of degree 2n - 1."""
    x, w = gauss(n, "legendre")
    return 0.5 * (b - a) * float(w @ np.asarray(f(0.5 * (a + b) + 0.5 * (b - a) * x), float))


# Gauss-Kronrod (7, 15) nodes and weights on [-1, 1] (QUADPACK)
_XGK = np.array(
    [
        0.991455371120812639206854697526329,
        0.949107912342758524526189684047851,
        0.864864423359769072789712788640926,
        0.741531185599394439863864773280788,
        0.586087235467691130294144845693013,
        0.405845151377397166906606412076961,
        0.207784955007898467600689403773245,
        0.0,
    ]
)
_WGK = np.array(
    [
        0.022935322010529224963732008058970,
        0.063092092629978553290700663189204,
        0.104790010322250183839876322541518,
        0.140653259715525918745189590510238,
        0.169004726639267902826583426598550,
        0.190350578064785409913256402421014,
        0.204432940075298892414161999234649,
        0.209482141084727828012999174891714,
    ]
)
_WG = np.array(
    [
        0.129484966168869693270611432679082,
        0.279705391489276667901467771423780,
        0.381830050505118944950369775488975,
        0.417959183673469387755102040816327,
    ]
)


def gauss_kronrod(f, a: float, b: float) -> tuple:
    """The 15-point Kronrod estimate and |K15 - G7| as an error estimate (the 7 Gauss nodes are reused)."""
    c, h = 0.5 * (a + b), 0.5 * (b - a)
    x = np.r_[-_XGK[:-1], _XGK[::-1]]
    fx = np.asarray(f(c + h * x), float)
    wk = np.r_[_WGK[:-1], _WGK[::-1]]
    k15 = h * float(wk @ fx)
    fg = fx[[1, 3, 5, 7, 9, 11, 13]]
    wg = np.r_[_WG[:-1], _WG[::-1]]
    g7 = h * float(wg @ fg)
    return k15, abs(k15 - g7)


def adaptive(f, a: float, b: float, tol: float = 1e-10, max_intervals: int = 2000) -> dict:
    """Globally adaptive Gauss-Kronrod: keep a heap of intervals ordered by error estimate and bisect the worst
    until the total error estimate is below tol (QUADPACK QAG strategy). Returns value, error estimate, number of
    function evaluations and the interval list."""
    val, err = gauss_kronrod(f, a, b)
    heap = [(-err, a, b, val)]
    total_err, evals = err, 15
    while total_err > tol and len(heap) < max_intervals:
        e, lo, hi, v = heapq.heappop(heap)
        mid = 0.5 * (lo + hi)
        v1, e1 = gauss_kronrod(f, lo, mid)
        v2, e2 = gauss_kronrod(f, mid, hi)
        evals += 30
        heapq.heappush(heap, (-e1, lo, mid, v1))
        heapq.heappush(heap, (-e2, mid, hi, v2))
        total_err = math.fsum(-item[0] for item in heap)  # recomputed, not updated: a running total can cancel to 0
    intervals = sorted((lo, hi) for _, lo, hi, _ in heap)
    return {
        "value": float(sum(v for *_, v in heap)),
        "error": float(total_err),
        "evaluations": evals,
        "intervals": intervals,
        "converged": total_err <= tol,
    }


def adaptive_simpson(f, a: float, b: float, tol: float = 1e-10, max_depth: int = 50) -> dict:
    """Recursive adaptive Simpson with the Richardson correction (S2 - S1)/15."""
    evals = [0]

    def S(a_, fa, fm, fb, b_):
        return (b_ - a_) / 6 * (fa + 4 * fm + fb)

    def rec(a_, fa, fm, fb, b_, whole, tol_, depth):
        m = 0.5 * (a_ + b_)
        lm, rm = 0.5 * (a_ + m), 0.5 * (m + b_)
        flm, frm = f(lm), f(rm)
        evals[0] += 2
        left, right = S(a_, fa, flm, fm, m), S(m, fm, frm, fb, b_)
        if depth <= 0 or abs(left + right - whole) <= 15 * tol_:
            return left + right + (left + right - whole) / 15
        return rec(a_, fa, flm, fm, m, left, tol_ / 2, depth - 1) + rec(m, fm, frm, fb, b_, right, tol_ / 2, depth - 1)

    fa, fm, fb = f(a), f(0.5 * (a + b)), f(b)
    evals[0] += 3
    return {"value": float(rec(a, fa, fm, fb, b, S(a, fa, fm, fb, b), tol, max_depth)), "evaluations": evals[0]}


def clenshaw_curtis(f, a: float, b: float, n: int = 32) -> float:
    """Clenshaw-Curtis on n + 1 Chebyshev extrema: as accurate as Gauss for most smooth functions, with nested
    nodes. Weights from the explicit cosine formula (Trefethen, Spectral Methods in MATLAB)."""
    if n < 1:
        raise ValueError("n must be at least 1.")
    if n == 1:
        return 0.5 * (b - a) * float(np.sum(np.asarray(f(np.array([a, b], float)), float)))
    theta = np.pi * np.arange(n + 1) / n
    x = np.cos(theta)
    w = np.zeros(n + 1)
    ii = np.arange(1, n)
    v = np.ones(n - 1)
    if n % 2 == 0:
        w[0] = w[n] = 1.0 / (n**2 - 1)
        for k in range(1, n // 2):
            v -= 2 * np.cos(2 * k * theta[ii]) / (4 * k**2 - 1)
        v -= np.cos(n * theta[ii]) / (n**2 - 1)
    else:
        w[0] = w[n] = 1.0 / n**2
        for k in range(1, (n - 1) // 2 + 1):
            v -= 2 * np.cos(2 * k * theta[ii]) / (4 * k**2 - 1)
    w[ii] = 2 * v / n
    return 0.5 * (b - a) * float(w @ np.asarray(f(0.5 * (a + b) + 0.5 * (b - a) * x), float))


def tanh_sinh(f, a: float, b: float, tol: float = 1e-14, max_levels: int = 12) -> dict:
    """Double-exponential quadrature x = tanh(pi/2 sinh t): the transformed integrand decays doubly
    exponentially, so the trapezoid rule in t converges almost as fast for integrands with endpoint
    singularities (log, 1/sqrt) as for smooth ones. Points near the ends are formed as distances from the end,
    never evaluating f at a or b."""
    c, half = 0.5 * (a + b), 0.5 * (b - a)
    h = 1.0
    t_max = 4.5

    def contrib(t):
        u = 0.5 * math.pi * math.sinh(t)
        cu = math.cosh(u)
        w = 0.5 * math.pi * math.cosh(t) / (cu * cu)
        if t == 0:
            return w * f(c)
        d = half / (math.exp(u) * cu)  # distance from the end: half * (1 - tanh u), no cancellation
        total = 0.0
        if b - d < b:  # skip points that would round onto the endpoint (where f may be singular)
            total += f(b - d)
        if a + d > a:
            total += f(a + d)
        return w * total

    total = contrib(0.0) + sum(contrib(k * h) for k in range(1, int(t_max / h) + 1))
    est = h * total
    evals = 1 + 2 * int(t_max / h)
    for level in range(1, max_levels + 1):
        h /= 2
        new = sum(contrib(k * h) for k in range(1, int(t_max / h) + 1, 2))
        evals += 2 * len(range(1, int(t_max / h) + 1, 2))
        total += new
        new_est = h * total
        if abs(new_est - est) <= tol * max(1.0, abs(new_est)):
            return {"value": half * new_est, "levels": level, "evaluations": evals}
        est = new_est
    return {"value": half * est, "levels": max_levels, "evaluations": evals}


def semi_infinite(f, a: float, tol: float = 1e-10) -> dict:
    """Integral over [a, inf) by x = a + t/(1 - t) on [0, 1) with adaptive Gauss-Kronrod (never evaluates t = 1)."""
    g = lambda t: f(a + t / (1 - t)) / (1 - t) ** 2  # noqa: E731
    return adaptive(g, 0.0, 1.0, tol)


def gauss_2d(f, ax: float, bx: float, ay: float, by: float, n: int = 10) -> float:
    """Tensor-product Gauss-Legendre rule on a rectangle (exact for degree 2n - 1 in each variable)."""
    x, w = gauss(n, "legendre")
    X = 0.5 * (ax + bx) + 0.5 * (bx - ax) * x
    Y = 0.5 * (ay + by) + 0.5 * (by - ay) * x
    XX, YY = np.meshgrid(X, Y, indexing="ij")
    return 0.25 * (bx - ax) * (by - ay) * float(w @ np.asarray(f(XX, YY), float) @ w)


# ------------------------------------------------------------------ Monte Carlo and quasi-Monte Carlo
_PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71]


def van_der_corput(n: int, base: int = 2, start: int = 1) -> np.ndarray:
    """Radical-inverse sequence: reflect the base-b digits of k about the radix point."""
    out = np.zeros(n)
    for i in range(n):
        k, f, x = start + i, 1.0, 0.0
        while k:
            f /= base
            x += f * (k % base)
            k //= base
        out[i] = x
    return out


def halton(n: int, dim: int, start: int = 1) -> np.ndarray:
    """First n points of the Halton sequence in [0, 1)^dim (one prime base per coordinate)."""
    if dim < 1 or dim > len(_PRIMES):
        raise ValueError(f"dim must be between 1 and {len(_PRIMES)}.")
    return np.column_stack([van_der_corput(n, _PRIMES[d], start) for d in range(dim)])


def monte_carlo(f, dim: int, n: int, rng=None) -> dict:
    """Plain Monte Carlo over the unit cube: estimate and standard error (error ~ 1/sqrt(n) in any dimension)."""
    rng = rng or np.random.default_rng(0)
    y = np.asarray(f(rng.random((n, dim))), float)
    return {"value": float(y.mean()), "std_error": float(y.std(ddof=1) / math.sqrt(n))}


def quasi_monte_carlo(f, dim: int, n: int) -> float:
    """Quasi-Monte Carlo with Halton points: error ~ (log n)^d / n for integrands of bounded variation."""
    return float(np.mean(np.asarray(f(halton(n, dim)), float)))
