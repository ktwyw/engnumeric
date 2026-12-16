"""Roots of equations: bracketing methods (bisection, regula falsi with the Illinois fix, Brent-Dekker), open
methods (secant, Newton with a multiplicity correction, Halley, Steffensen, fixed-point iteration with Aitken
acceleration, Mueller for complex roots), polynomial roots (Horner evaluation, deflation, Laguerre with
polishing, Durand-Kerner, the companion matrix), and nonlinear systems (Newton with a finite-difference
Jacobian, Broyden's quasi-Newton update, homotopy continuation). Every method returns a Result with its
iteration history so its convergence can be examined.

Polynomial coefficients are ordered from the highest power down, as in numpy.polyval.

>>> from engnumeric import roots
>>> r = roots.newton(lambda x: x**3 - 2*x - 5, lambda x: 3*x**2 - 2, 2.0)
>>> round(r.x, 12), r.iterations
(2.094551481542, 5)
"""

from __future__ import annotations

import cmath
import math

import numpy as np

from ._common import Result


def _bracket_check(fa, fb):
    if fa * fb > 0:
        raise ValueError("f(a) and f(b) must have opposite signs.")


# ------------------------------------------------------------------ bracketing
def bisection(f, a: float, b: float, tol: float = 1e-12, maxiter: int = 200) -> Result:
    """Halve the bracket until its width is below tol. Linear convergence with ratio 1/2, guaranteed."""
    fa, fb = f(a), f(b)
    if fa == 0:
        return Result(float(a), True, 0, [float(a)])
    if fb == 0:
        return Result(float(b), True, 0, [float(b)])
    _bracket_check(fa, fb)
    hist = []
    for k in range(1, maxiter + 1):
        m = a + (b - a) / 2
        fm = f(m)
        hist.append(m)
        if fm == 0 or abs(b - a) / 2 < tol:
            return Result(m, True, k, hist)
        if fa * fm < 0:
            b, fb = m, fm
        else:
            a, fa = m, fm
    return Result(a + (b - a) / 2, False, maxiter, hist, message="maximum iterations")


def regula_falsi(f, a: float, b: float, tol: float = 1e-12, maxiter: int = 500, illinois: bool = True) -> Result:
    """False position: the secant through the bracket ends. Plain regula falsi can keep one end fixed and converge
    linearly and slowly; the Illinois modification halves the stale end's function value, restoring superlinear
    convergence (order about 1.44)."""
    fa, fb = f(a), f(b)
    if fa == 0:
        return Result(float(a), True, 0, [float(a)])
    if fb == 0:
        return Result(float(b), True, 0, [float(b)])
    _bracket_check(fa, fb)
    hist, side = [], 0
    c = a
    for k in range(1, maxiter + 1):
        c_old = c
        c = (a * fb - b * fa) / (fb - fa)
        fc = f(c)
        hist.append(c)
        if fc == 0 or (k > 1 and abs(c - c_old) < tol * max(1.0, abs(c))):
            return Result(c, True, k, hist)
        if fc * fb < 0:
            a, fa = b, fb
            b, fb = c, fc
            side = 0
        else:
            b, fb = c, fc
            if illinois and side == 1:
                fa /= 2
            side = 1
    return Result(c, False, maxiter, hist, message="maximum iterations")


def brent(f, a: float, b: float, tol: float = 1e-14, maxiter: int = 200) -> Result:
    """Brent-Dekker: inverse quadratic interpolation or secant steps when they behave, bisection otherwise.
    Guaranteed like bisection, superlinear like the open methods."""
    fa, fb = f(a), f(b)
    if fa == 0:
        return Result(float(a), True, 0, [float(a)])
    if fb == 0:
        return Result(float(b), True, 0, [float(b)])
    _bracket_check(fa, fb)
    if abs(fa) < abs(fb):
        a, b, fa, fb = b, a, fb, fa
    c, fc, d = a, fa, b - a
    mflag = True
    hist = []
    for k in range(1, maxiter + 1):
        if fa != fc and fb != fc:  # inverse quadratic interpolation
            s = (
                a * fb * fc / ((fa - fb) * (fa - fc))
                + b * fa * fc / ((fb - fa) * (fb - fc))
                + c * fa * fb / ((fc - fa) * (fc - fb))
            )
        else:  # secant
            s = b - fb * (b - a) / (fb - fa)
        cond1 = not ((3 * a + b) / 4 < s < b or b < s < (3 * a + b) / 4)
        cond2 = mflag and abs(s - b) >= abs(b - c) / 2
        cond3 = (not mflag) and abs(s - b) >= abs(c - d) / 2
        cond4 = mflag and abs(b - c) < tol
        cond5 = (not mflag) and abs(c - d) < tol
        if cond1 or cond2 or cond3 or cond4 or cond5:
            s = (a + b) / 2
            mflag = True
        else:
            mflag = False
        fs = f(s)
        d, c, fc = c, b, fb
        if fa * fs < 0:
            b, fb = s, fs
        else:
            a, fa = s, fs
        if abs(fa) < abs(fb):
            a, b, fa, fb = b, a, fb, fa
        hist.append(b)
        if fb == 0 or abs(b - a) < tol:
            return Result(b, True, k, hist)
    return Result(b, False, maxiter, hist, message="maximum iterations")


# ------------------------------------------------------------------ open methods
def secant(f, x0: float, x1: float, tol: float = 1e-13, maxiter: int = 100) -> Result:
    """Newton with the derivative replaced by a difference quotient; order (1 + sqrt 5)/2 = 1.618."""
    f0, f1 = f(x0), f(x1)
    hist = [x0, x1]
    for k in range(1, maxiter + 1):
        if f1 == f0:
            return Result(x1, abs(f1) < 1e-300 or f1 == 0, k, hist, message="zero slope")
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        hist.append(x2)
        if abs(x2 - x1) <= tol * max(1.0, abs(x2)):
            return Result(x2, True, k, hist)
        x0, f0, x1, f1 = x1, f1, x2, f(x2)
    return Result(x1, False, maxiter, hist, message="maximum iterations")


def newton(f, df, x0, tol: float = 1e-13, maxiter: int = 100, multiplicity: int = 1) -> Result:
    """Newton-Raphson x <- x - m f/f'. Quadratic convergence at a simple root; only linear at a root of
    multiplicity m unless m is supplied, which restores quadratic convergence. Works for complex x0 too."""
    x = x0
    hist = [x]
    for k in range(1, maxiter + 1):
        fx, dfx = f(x), df(x)
        if dfx == 0:
            return Result(x, fx == 0, k, hist, message="zero derivative")
        x_new = x - multiplicity * fx / dfx
        if not np.isfinite(x_new) or abs(x_new) > 1e150:
            return Result(x, False, k, hist, message="diverged")
        hist.append(x_new)
        if abs(x_new - x) <= tol * max(1.0, abs(x_new)):
            return Result(x_new, True, k, hist)
        x = x_new
    return Result(x, False, maxiter, hist, message="maximum iterations")


def halley(f, df, d2f, x0: float, tol: float = 1e-13, maxiter: int = 100) -> Result:
    """Halley's method, cubic convergence: x <- x - 2 f f' / (2 f'^2 - f f'')."""
    x = x0
    hist = [x]
    for k in range(1, maxiter + 1):
        fx, d1, d2 = f(x), df(x), d2f(x)
        denom = 2 * d1 * d1 - fx * d2
        if denom == 0:
            return Result(x, fx == 0, k, hist, message="zero denominator")
        x_new = x - 2 * fx * d1 / denom
        if not np.isfinite(x_new) or abs(x_new) > 1e150:
            return Result(x, False, k, hist, message="diverged")
        hist.append(x_new)
        if abs(x_new - x) <= tol * max(1.0, abs(x_new)):
            return Result(x_new, True, k, hist)
        x = x_new
    return Result(x, False, maxiter, hist, message="maximum iterations")


def steffensen(f, x0: float, tol: float = 1e-13, maxiter: int = 100) -> Result:
    """Derivative-free quadratic convergence: x <- x - f(x)^2 / (f(x + f(x)) - f(x))."""
    x = x0
    hist = [x]
    for k in range(1, maxiter + 1):
        fx = f(x)
        denom = f(x + fx) - fx
        if denom == 0:
            return Result(x, fx == 0, k, hist, message="zero denominator")
        x_new = x - fx * fx / denom
        hist.append(x_new)
        if abs(x_new - x) <= tol * max(1.0, abs(x_new)):
            return Result(x_new, True, k, hist)
        x = x_new
    return Result(x, False, maxiter, hist, message="maximum iterations")


def fixed_point(g, x0: float, tol: float = 1e-13, maxiter: int = 1000, accelerate: bool = False) -> Result:
    """Iterate x <- g(x). Converges linearly with rate |g'(x*)| when it is below 1. With accelerate=True each
    cycle of three iterates is replaced by its Aitken extrapolation (Steffensen's acceleration)."""
    x = x0
    hist = [x]
    for k in range(1, maxiter + 1):
        if accelerate:
            x1 = g(x)
            x2 = g(x1)
            denom = x2 - 2 * x1 + x
            x_new = x2 if denom == 0 else x - (x1 - x) ** 2 / denom
        else:
            x_new = g(x)
        hist.append(x_new)
        if abs(x_new - x) <= tol * max(1.0, abs(x_new)):
            return Result(x_new, True, k, hist)
        x = x_new
    return Result(x, False, maxiter, hist, message="maximum iterations")


def muller(f, x0: complex, x1: complex, x2: complex, tol: float = 1e-13, maxiter: int = 100) -> Result:
    """Mueller's method: a parabola through three points; finds complex roots from real starting values.
    Order about 1.84."""
    hist = [x0, x1, x2]
    for k in range(1, maxiter + 1):
        f0, f1, f2 = f(x0), f(x1), f(x2)
        h1, h2 = x1 - x0, x2 - x1
        d1, d2 = (f1 - f0) / h1, (f2 - f1) / h2
        a = (d2 - d1) / (h2 + h1)
        b = a * h2 + d2
        disc = cmath.sqrt(b * b - 4 * f2 * a)
        den = b + disc if abs(b + disc) > abs(b - disc) else b - disc
        if den == 0:
            return Result(x2, abs(f2) == 0, k, hist, message="zero denominator")
        dx = -2 * f2 / den
        x3 = x2 + dx
        hist.append(x3)
        if abs(dx) <= tol * max(1.0, abs(x3)):
            return Result(x3, True, k, hist)
        x0, x1, x2 = x1, x2, x3
    return Result(x2, False, maxiter, hist, message="maximum iterations")


# ------------------------------------------------------------------ polynomials
def horner(coeffs, x) -> tuple:
    """Value and first derivative of a polynomial by Horner's scheme (n multiplications each)."""
    p, dp = 0.0 * x, 0.0 * x
    for a in coeffs:
        dp = dp * x + p
        p = p * x + a
    return p, dp


def deflate(coeffs, r) -> np.ndarray:
    """Divide the polynomial by (x - r) by synthetic division; returns the quotient's coefficients."""
    c = np.asarray(coeffs, dtype=complex if np.iscomplexobj(coeffs) or isinstance(r, complex) else float)
    q = np.empty(len(c) - 1, dtype=c.dtype)
    q[0] = c[0]
    for i in range(1, len(c) - 1):
        q[i] = c[i] + r * q[i - 1]
    return q


def laguerre(coeffs, x0: complex = 0.0, tol: float = 1e-14, maxiter: int = 100) -> Result:
    """Laguerre's method: cubically convergent at simple roots and almost always convergent from any start."""
    c = np.asarray(coeffs, complex)
    n = len(c) - 1
    x = complex(x0)
    hist = [x]
    for k in range(1, maxiter + 1):
        p, dp, d2p = c[0], 0j, 0j
        for a in c[1:]:
            d2p = d2p * x + 2 * dp
            dp = dp * x + p
            p = p * x + a
        if abs(p) == 0:
            return Result(x, True, k, hist)
        G = dp / p
        H = G * G - d2p / p
        sq = cmath.sqrt((n - 1) * (n * H - G * G))
        den = G + sq if abs(G + sq) > abs(G - sq) else G - sq
        dx = n / den if den != 0 else (1 + abs(x)) * cmath.exp(1j * k)
        x -= dx
        hist.append(x)
        if abs(dx) <= tol * max(1.0, abs(x)):
            return Result(x, True, k, hist)
    return Result(x, False, maxiter, hist, message="maximum iterations")


def polynomial_roots(coeffs, method: str = "laguerre", polish: bool = True, tol: float = 1e-14) -> np.ndarray:
    """All roots of a polynomial. 'laguerre': find a root, deflate, repeat, then polish every root with Newton on
    the original polynomial (deflation accumulates error). 'durand-kerner': simultaneous iteration on all roots.
    Roots whose imaginary part is below 1e3 eps times their size are returned as real."""
    key = method.replace("_", "-")
    if key not in ("laguerre", "durand-kerner"):
        raise ValueError(f"Unknown polynomial root method {method!r} (expected 'laguerre' or 'durand-kerner').")
    c = np.trim_zeros(np.asarray(coeffs, complex), "f")
    if len(c) <= 1:
        return np.array([], dtype=complex)
    c = c / c[0]
    n = len(c) - 1
    if key == "durand-kerner":
        z = (0.4 + 0.9j) ** np.arange(n)
        for _ in range(2000):
            z_old = z.copy()
            for i in range(n):
                others = np.prod([z[i] - z[j] for j in range(n) if j != i])
                z[i] = z[i] - np.polyval(c, z[i]) / others
            if np.max(np.abs(z - z_old)) < tol * max(1.0, float(np.max(np.abs(z)))):
                break
        out = z
    else:
        work, out = c.copy(), []
        for _ in range(n):
            r = laguerre(work, 0.0).x
            out.append(r)
            work = deflate(work, r)
        out = np.array(out)
    if polish:
        for i, r in enumerate(out):
            out[i] = newton(
                lambda x: np.polyval(c, x), lambda x: np.polyval(np.polyder(c), x), r, tol=tol, maxiter=20
            ).x
    out = np.where(np.abs(out.imag) <= 1e3 * np.finfo(float).eps * np.maximum(np.abs(out), 1.0), out.real + 0j, out)
    return out[np.lexsort((out.imag, out.real))]


def companion_matrix(coeffs) -> np.ndarray:
    """The companion matrix of a monic-normalised polynomial; its eigenvalues are the roots."""
    c = np.asarray(coeffs, float)
    c = c / c[0]
    n = len(c) - 1
    C = np.zeros((n, n))
    C[0, :] = -c[1:]
    C[1:, :-1] = np.eye(n - 1)
    return C


def wilkinson_polynomial(n: int = 20) -> np.ndarray:
    """Coefficients of (x - 1)(x - 2)...(x - n), the classic ill-conditioned polynomial."""
    c = np.array([1.0])
    for k in range(1, n + 1):
        c = np.convolve(c, [1.0, -float(k)])
    return c


def root_condition_number(coeffs, root: float) -> float:
    """Relative condition number of a simple root with respect to relative coefficient perturbations:
    sum |a_k| |r|^k / (|r| |p'(r)|)."""
    c = np.asarray(coeffs, float)
    _, dp = horner(c, root)
    return float(np.polyval(np.abs(c), abs(root)) / (abs(root) * abs(dp)))


# ------------------------------------------------------------------ nonlinear systems
def jacobian_fd(F, x, h: float | None = None) -> np.ndarray:
    """Forward-difference Jacobian with step sqrt(eps) scaled to each component."""
    x = np.asarray(x, float)
    f0 = np.asarray(F(x), float)
    J = np.empty((len(f0), len(x)))
    for j in range(len(x)):
        hj = h or math.sqrt(np.finfo(float).eps) * max(1.0, abs(x[j]))
        xp = x.copy()
        xp[j] += hj
        J[:, j] = (np.asarray(F(xp), float) - f0) / hj
    return J


def newton_system(F, x0, J=None, tol: float = 1e-12, maxiter: int = 50, line_search: bool = True) -> Result:
    """Newton's method for F(x) = 0 with an analytic or finite-difference Jacobian and a backtracking line search
    on ||F||^2 (Armijo). Returns the history of ||F||."""
    x = np.asarray(x0, float).copy()
    fx = np.asarray(F(x), float)
    hist, res = [x.copy()], [float(np.linalg.norm(fx))]
    for k in range(1, maxiter + 1):
        Jx = J(x) if J is not None else jacobian_fd(F, x)
        dx = np.linalg.solve(Jx, -fx)
        t, phi0 = 1.0, float(fx @ fx)
        while line_search:
            x_try = x + t * dx
            f_try = np.asarray(F(x_try), float)
            if float(f_try @ f_try) <= (1 - 1e-4 * t) * phi0 or t < 1e-6:
                break
            t /= 2
        x = x + t * dx
        if not np.all(np.isfinite(x)) or np.max(np.abs(x)) > 1e150:
            return Result(x, False, k, hist, res, message="diverged")
        fx = np.asarray(F(x), float)
        hist.append(x.copy())
        res.append(float(np.linalg.norm(fx)))
        if np.linalg.norm(t * dx) <= tol * max(1.0, np.linalg.norm(x)) or res[-1] < 1e-300:
            return Result(x, True, k, hist, res)
    return Result(x, False, maxiter, hist, res, message="maximum iterations")


def broyden(F, x0, J0=None, tol: float = 1e-12, maxiter: int = 200) -> Result:
    """Broyden's 'good' method: one function evaluation per step, with the Jacobian's inverse updated by the
    Sherman-Morrison rank-one formula. Superlinear convergence."""
    x = np.asarray(x0, float).copy()
    fx = np.asarray(F(x), float)
    B = np.linalg.inv(J0 if J0 is not None else jacobian_fd(F, x))
    hist, res = [x.copy()], [float(np.linalg.norm(fx))]
    for k in range(1, maxiter + 1):
        dx = -B @ fx
        x_new = x + dx
        if not np.all(np.isfinite(x_new)) or np.max(np.abs(x_new)) > 1e150:
            return Result(x, False, k, hist, res, message="diverged")
        f_new = np.asarray(F(x_new), float)
        df = f_new - fx
        Bdf = B @ df
        denom = dx @ Bdf
        if denom != 0:
            B += np.outer(dx - Bdf, dx @ B) / denom
        x, fx = x_new, f_new
        hist.append(x.copy())
        res.append(float(np.linalg.norm(fx)))
        if np.linalg.norm(dx) <= tol * max(1.0, np.linalg.norm(x)):
            return Result(x, True, k, hist, res)
    return Result(x, False, maxiter, hist, res, message="maximum iterations")


def homotopy(F, x0, J=None, steps: int = 20, corrector_iter: int = 20) -> Result:
    """Continuation from the trivial problem G(x) = F(x) - F(x0) (solved by x0) to F(x) = 0 through
    H(x, t) = F(x) - (1 - t) F(x0), stepping t from 0 to 1 with Newton as the corrector. Reaches roots that plain
    Newton from x0 misses."""
    x = np.asarray(x0, float).copy()
    f0 = np.asarray(F(x), float)
    path = [x.copy()]
    for t in np.linspace(0, 1, steps + 1)[1:]:
        r = newton_system(lambda z, t=t: np.asarray(F(z), float) - (1 - t) * f0, x, J, maxiter=corrector_iter)
        x = r.x
        path.append(x.copy())
    ok = float(np.linalg.norm(F(x))) < 1e-8
    return Result(x, ok, steps, path, message="" if ok else "continuation did not reach a root")
