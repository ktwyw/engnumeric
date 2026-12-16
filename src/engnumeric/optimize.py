"""Optimisation: one-dimensional minimisation (golden section, Brent's parabolic method); line searches
(backtracking Armijo, strong Wolfe with zoom); unconstrained methods (steepest descent, Newton with a
Hessian modification, a dogleg trust region, nonlinear conjugate gradients Fletcher-Reeves and Polak-Ribiere+,
BFGS, limited-memory L-BFGS, Nelder-Mead); nonlinear least squares (Gauss-Newton, Levenberg-Marquardt);
constrained optimisation (quadratic penalty, augmented Lagrangian for equality and inequality constraints,
SQP for equality constraints, KKT residuals); linear programming by a primal-dual interior-point method
(Mehrotra predictor-corrector); and global stochastic methods (simulated annealing, differential evolution).

>>> import numpy as np
>>> from engnumeric import optimize as opt
>>> r = opt.bfgs(opt.rosenbrock, [-1.2, 1.0], opt.rosenbrock_grad)
>>> bool(np.allclose(r.x, [1.0, 1.0], atol=1e-8)), r.converged
(True, True)
"""

from __future__ import annotations

import math

import numpy as np

from ._common import Result
from .linalg import cholesky, solve


def rosenbrock(x):
    """Rosenbrock's function sum 100 (x_{i+1} - x_i^2)^2 + (1 - x_i)^2: the banana valley, minimum at (1, ..., 1)."""
    x = np.asarray(x, float)
    return float(np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))


def rosenbrock_grad(x):
    """Gradient of Rosenbrock's function."""
    x = np.asarray(x, float)
    g = np.zeros_like(x)
    g[:-1] = -400 * x[:-1] * (x[1:] - x[:-1] ** 2) - 2 * (1 - x[:-1])
    g[1:] += 200 * (x[1:] - x[:-1] ** 2)
    return g


def rosenbrock_hess(x):
    """Hessian of Rosenbrock's function."""
    x = np.asarray(x, float)
    n = len(x)
    H = np.zeros((n, n))
    for i in range(n - 1):
        H[i, i] += 1200 * x[i] ** 2 - 400 * x[i + 1] + 2
        H[i, i + 1] = H[i + 1, i] = -400 * x[i]
        H[i + 1, i + 1] += 200
    return H


def grad_fd(f, x, h: float = 1e-6):
    """Gradient by central differences with step h max(1, |x_i|) per coordinate."""
    x = np.asarray(x, float)
    g = np.zeros_like(x)
    for i in range(len(x)):
        e = np.zeros_like(x)
        e[i] = h * max(1.0, abs(x[i]))
        g[i] = (f(x + e) - f(x - e)) / (2 * e[i])
    return g


def hess_fd(f, x, h: float = 1e-4) -> np.ndarray:
    """Symmetric Hessian approximation by second-order central differences with scale-aware steps."""
    x = np.asarray(x, float)
    n = len(x)
    fx = float(f(x))
    steps = h * np.maximum(1.0, np.abs(x))
    H = np.zeros((n, n))
    for i in range(n):
        ei = np.zeros(n)
        ei[i] = steps[i]
        H[i, i] = (f(x + ei) - 2.0 * fx + f(x - ei)) / (steps[i] ** 2)
        for j in range(i + 1, n):
            ej = np.zeros(n)
            ej[j] = steps[j]
            val = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4.0 * steps[i] * steps[j])
            H[i, j] = H[j, i] = val
    return H


# ------------------------------------------------------------------ one dimension
def golden_section(f, a: float, b: float, tol: float = 1e-10) -> Result:
    """Shrink the bracket by the golden ratio each step, reusing one interior point: linear, factor 0.618."""
    invphi = (math.sqrt(5) - 1) / 2
    c, d = b - invphi * (b - a), a + invphi * (b - a)
    fc, fd = f(c), f(d)
    k = 0
    while b - a > tol:
        k += 1
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - invphi * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + invphi * (b - a)
            fd = f(d)
    return Result((a + b) / 2, True, k)


def brent_minimize(f, a: float, b: float, tol: float = 1e-10, maxiter: int = 500) -> Result:
    """Brent's method: parabolic interpolation through three points when it behaves, golden section otherwise."""
    cgold = 0.3819660112501051
    zeps = np.finfo(float).eps * 1e-3
    x = w = v = a + cgold * (b - a)
    fx = fw = fv = f(x)
    d = e = 0.0
    for k in range(1, maxiter + 1):
        m = 0.5 * (a + b)
        tol1 = tol * abs(x) + max(zeps, 1e-12 * max(abs(b - a), 1.0))
        if abs(x - m) <= 2 * tol1 - 0.5 * (b - a):
            return Result(x, True, k)
        parabolic = False
        if abs(e) > tol1:
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * r
            q = 2 * (q - r)
            if q > 0:
                p = -p
            q = abs(q)
            if abs(p) < abs(0.5 * q * e) and q * (a - x) < p < q * (b - x):  # parabolic step stays inside the bracket
                e, d = d, p / q
                parabolic = True
        if not parabolic:
            e = (b - x) if x < m else (a - x)
            d = cgold * e
        u = x + (d if abs(d) >= tol1 else math.copysign(tol1, d))
        fu = f(u)
        if fu <= fx:
            if u < x:
                b = x
            else:
                a = x
            v, fv, w, fw, x, fx = w, fw, x, fx, u, fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw or w == x:
                v, fv, w, fw = w, fw, u, fu
            elif fu <= fv or v in (x, w):
                v, fv = u, fu
    return Result(x, False, maxiter, message="maximum iterations")


# ------------------------------------------------------------------ line searches
def backtracking(f, x, p, g, alpha: float = 1.0, c1: float = 1e-4, rho: float = 0.5) -> float:
    """Largest alpha in {1, rho, rho^2, ...} satisfying the Armijo sufficient-decrease condition."""
    fx = f(x)
    slope = g @ p
    while f(x + alpha * p) > fx + c1 * alpha * slope and alpha > 1e-16:
        alpha *= rho
    return alpha


def wolfe(f, grad, x, p, c1: float = 1e-4, c2: float = 0.9, alpha_max: float = 50.0) -> float:
    """Step satisfying the strong Wolfe conditions (sufficient decrease and curvature), by bracketing and zoom
    (Nocedal & Wright, Algorithms 3.5 and 3.6). Guarantees a positive-definite BFGS update."""
    f0, g0 = f(x), grad(x) @ p
    a_prev, f_prev, a = 0.0, f0, 1.0

    def zoom(lo, hi, flo):
        for _ in range(60):
            aj = 0.5 * (lo + hi)
            fj = f(x + aj * p)
            if fj > f0 + c1 * aj * g0 or fj >= flo:
                hi = aj
            else:
                gj = grad(x + aj * p) @ p
                if abs(gj) <= -c2 * g0:
                    return aj
                if gj * (hi - lo) >= 0:
                    hi = lo
                lo, flo = aj, fj
        return lo if lo > 0 else aj

    for i in range(50):
        fa = f(x + a * p)
        if fa > f0 + c1 * a * g0 or (i > 0 and fa >= f_prev):
            return zoom(a_prev, a, f_prev)
        ga = grad(x + a * p) @ p
        if abs(ga) <= -c2 * g0:
            return a
        if ga >= 0:
            return zoom(a, a_prev, fa)
        a_prev, f_prev, a = a, fa, min(2 * a, alpha_max)
    return a


# ------------------------------------------------------------------ unconstrained methods
def _done(g, tol):
    return float(np.linalg.norm(g, np.inf)) <= tol


def steepest_descent(f, x0, grad=None, tol: float = 1e-8, maxiter: int = 50000, exact_quadratic_A=None) -> Result:
    """x <- x - alpha g with a Wolfe line search (or the exact step g.g / g.A g for a quadratic with matrix A).
    Linear convergence with ratio ((kappa - 1)/(kappa + 1))^2 on quadratics: the zigzag."""
    grad = grad or (lambda z: grad_fd(f, z))
    x = np.array(x0, float)
    hist, gn = [x.copy()], []
    for k in range(1, maxiter + 1):
        g = grad(x)
        gn.append(float(np.linalg.norm(g)))
        if _done(g, tol):
            return Result(x, True, k - 1, hist, gn)
        if exact_quadratic_A is not None:
            alpha = (g @ g) / (g @ exact_quadratic_A @ g)
        else:
            alpha = wolfe(f, grad, x, -g)
        x = x - alpha * g
        hist.append(x.copy())
    return Result(x, False, maxiter, hist, gn, message="maximum iterations")


def newton(f, x0, grad=None, hess=None, tol: float = 1e-10, maxiter: int = 200) -> Result:
    """Newton's method with a backtracking line search; when the Hessian is not positive definite a multiple of
    the identity is added until Cholesky succeeds (modified Newton). Quadratic convergence near a minimum."""
    grad = grad or (lambda z: grad_fd(f, z))
    hess = hess or (lambda z: hess_fd(f, z))
    x = np.array(x0, float)
    hist, gn = [x.copy()], []
    for k in range(1, maxiter + 1):
        g = grad(x)
        gn.append(float(np.linalg.norm(g)))
        if _done(g, tol):
            return Result(x, True, k - 1, hist, gn)
        H = hess(x)
        tau = 0.0
        while True:
            try:
                L = cholesky(H + tau * np.eye(len(x)))
                break
            except ValueError:
                tau = max(2 * tau, 1e-3 * max(1.0, float(np.max(np.abs(np.diag(H))))))
        p = -solve(L @ L.T, g)
        x = x + backtracking(f, x, p, g) * p
        hist.append(x.copy())
    return Result(x, False, maxiter, hist, gn, message="maximum iterations")


def trust_region(
    f,
    x0,
    grad=None,
    hess=None,
    delta0: float = 1.0,
    delta_max: float = 100.0,
    eta: float = 0.15,
    tol: float = 1e-10,
    maxiter: int = 500,
) -> Result:
    """Trust-region method with the dogleg step: minimise the quadratic model within radius Delta, compare the
    actual and predicted reductions, and grow or shrink Delta (Nocedal & Wright, Algorithm 4.1)."""
    grad = grad or (lambda z: grad_fd(f, z))
    hess = hess or (lambda z: hess_fd(f, z))
    x = np.array(x0, float)
    delta = delta0
    hist, gn = [x.copy()], []
    for k in range(1, maxiter + 1):
        g, B = grad(x), hess(x)
        gn.append(float(np.linalg.norm(g)))
        if _done(g, tol):
            return Result(x, True, k - 1, hist, gn)
        try:
            pB = -solve(B, g)
            pos_def = bool(np.all(np.linalg.eigvalsh(B) > 0))
        except (ZeroDivisionError, np.linalg.LinAlgError):
            pos_def = False
        gBg = g @ B @ g
        pU = -(g @ g) / gBg * g if gBg > 0 else -delta * g / np.linalg.norm(g)
        if pos_def and np.linalg.norm(pB) <= delta:
            p = pB
        elif np.linalg.norm(pU) >= delta or not pos_def:
            p = -delta * g / np.linalg.norm(g)
        else:  # dogleg: pU + tau (pB - pU) with ||p|| = delta
            d = pB - pU
            a, b, c = d @ d, 2 * pU @ d, pU @ pU - delta**2
            tau = (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)
            p = pU + tau * d
        pred = -(g @ p + 0.5 * p @ B @ p)
        rho = (f(x) - f(x + p)) / pred if pred > 0 else -1.0
        if rho < 0.25:
            delta *= 0.25
        elif rho > 0.75 and abs(np.linalg.norm(p) - delta) < 1e-12:
            delta = min(2 * delta, delta_max)
        if rho > eta:
            x = x + p
            hist.append(x.copy())
    return Result(x, False, maxiter, hist, gn, message="maximum iterations")


def nonlinear_cg(f, x0, grad=None, variant: str = "PR+", tol: float = 1e-8, maxiter: int = 20000) -> Result:
    """Nonlinear conjugate gradients, Fletcher-Reeves ('FR') or Polak-Ribiere+ ('PR+', beta clipped at zero, which
    restarts automatically), with a strong Wolfe line search (c2 = 0.1)."""
    if variant not in ("FR", "PR+", "PR"):
        raise ValueError(f"Unknown nonlinear CG variant {variant!r} (expected 'FR', 'PR+', or 'PR').")
    grad = grad or (lambda z: grad_fd(f, z))
    x = np.array(x0, float)
    g = grad(x)
    p = -g
    hist, gn = [x.copy()], [float(np.linalg.norm(g))]
    fx, stall = f(x), 0
    for k in range(1, maxiter + 1):
        if _done(g, tol):
            return Result(x, True, k - 1, hist, gn)
        if g @ p >= 0:
            p = -g
        alpha = wolfe(f, grad, x, p, c2=0.1)
        x = x + alpha * p
        f_new = f(x)
        stall = stall + 1 if f_new >= fx - 1e-14 * abs(fx) else 0
        fx = f_new
        if stall >= 2:  # no decrease twice running: the gradient has reached its noise level
            hist.append(x.copy())
            gn.append(float(np.linalg.norm(grad(x))))
            return Result(x, False, k, hist, gn, message="stalled: no further decrease")
        g_new = grad(x)
        if variant == "FR":
            beta = (g_new @ g_new) / (g @ g)
        elif variant == "PR":
            beta = float(g_new @ (g_new - g) / (g @ g))
        else:
            beta = max(0.0, float(g_new @ (g_new - g) / (g @ g)))
        p = -g_new + beta * p
        g = g_new
        hist.append(x.copy())
        gn.append(float(np.linalg.norm(g)))
    return Result(x, False, maxiter, hist, gn, message="maximum iterations")


def bfgs(f, x0, grad=None, tol: float = 1e-8, maxiter: int = 2000) -> Result:
    """BFGS quasi-Newton: the inverse-Hessian approximation H is updated by the rank-two BFGS formula from each
    step s and gradient change y; with a Wolfe line search y.s > 0 keeps H positive definite. Superlinear."""
    grad = grad or (lambda z: grad_fd(f, z))
    x = np.array(x0, float)
    n = len(x)
    H = np.eye(n)
    g = grad(x)
    hist, gn = [x.copy()], [float(np.linalg.norm(g))]
    fx, stall = f(x), 0
    for k in range(1, maxiter + 1):
        if _done(g, tol):
            return Result(x, True, k - 1, hist, gn)
        p = -H @ g
        alpha = wolfe(f, grad, x, p)
        s = alpha * p
        x = x + s
        f_new = f(x)
        stall = stall + 1 if f_new >= fx - 1e-14 * abs(fx) else 0
        fx = f_new
        if stall >= 2:  # no decrease twice running: the gradient has reached its noise level
            hist.append(x.copy())
            gn.append(float(np.linalg.norm(grad(x))))
            return Result(x, False, k, hist, gn, message="stalled: no further decrease")
        g_new = grad(x)
        y = g_new - g
        sy = s @ y
        sn = float(np.linalg.norm(s))
        yn = float(np.linalg.norm(y))
        if k == 1 and sy > 0 and yn > 0:
            H = (sy / (y @ y)) * np.eye(n)  # scale the initial matrix (Nocedal & Wright eq. 6.20)
        if sy > 1e-14 * sn * yn and sy > 0:
            rho = 1.0 / sy
            V = np.eye(n) - rho * np.outer(s, y)
            H = V @ H @ V.T + rho * np.outer(s, s)
        g = g_new
        hist.append(x.copy())
        gn.append(float(np.linalg.norm(g)))
    return Result(x, False, maxiter, hist, gn, message="maximum iterations")


def lbfgs(f, x0, grad=None, m: int = 7, tol: float = 1e-8, maxiter: int = 5000) -> Result:
    """Limited-memory BFGS: keep only the last m pairs (s, y) and apply the inverse Hessian by the two-loop
    recursion, O(m n) memory and work per step - the method of choice for large smooth problems."""
    grad = grad or (lambda z: grad_fd(f, z))
    x = np.array(x0, float)
    g = grad(x)
    S, Y = [], []
    hist, gn = [x.copy()], [float(np.linalg.norm(g))]
    fx, stall = f(x), 0
    for k in range(1, maxiter + 1):
        if _done(g, tol):
            return Result(x, True, k - 1, hist, gn)
        q = g.copy()
        alphas = []
        for s, y in reversed(list(zip(S, Y))):
            a = (s @ q) / (y @ s)
            alphas.append(a)
            q -= a * y
        gamma = (S[-1] @ Y[-1]) / (Y[-1] @ Y[-1]) if S else 1.0
        r = gamma * q
        for (s, y), a in zip(zip(S, Y), reversed(alphas)):
            b = (y @ r) / (y @ s)
            r += s * (a - b)
        p = -r
        alpha = wolfe(f, grad, x, p)
        s = alpha * p
        x = x + s
        f_new = f(x)
        stall = stall + 1 if f_new >= fx - 1e-14 * abs(fx) else 0
        fx = f_new
        if stall >= 2:  # no decrease twice running: the gradient has reached its noise level
            hist.append(x.copy())
            gn.append(float(np.linalg.norm(grad(x))))
            return Result(x, False, k, hist, gn, message="stalled: no further decrease")
        g_new = grad(x)
        y = g_new - g
        sy = float(s @ y)
        sn = float(np.linalg.norm(s))
        yn = float(np.linalg.norm(y))
        if sy > 1e-14 * sn * yn and sy > 0:
            S.append(s)
            Y.append(y)
            if len(S) > m:
                S.pop(0)
                Y.pop(0)
        g = g_new
        hist.append(x.copy())
        gn.append(float(np.linalg.norm(g)))
    return Result(x, False, maxiter, hist, gn, message="maximum iterations")


def nelder_mead(f, x0, step: float = 0.5, tol: float = 1e-10, maxiter: int = 20000) -> Result:
    """Derivative-free simplex search (reflection, expansion, contraction, shrink)."""
    x0 = np.asarray(x0, float)
    n = len(x0)
    S = np.vstack([x0] + [x0 + step * np.eye(n)[i] for i in range(n)])
    F = np.array([f(s) for s in S])
    for k in range(1, maxiter + 1):
        order = np.argsort(F)
        S, F = S[order], F[order]
        if np.max(np.abs(F - F[0])) <= tol and np.max(np.abs(S - S[0])) <= tol:
            return Result(S[0], True, k)
        c = S[:-1].mean(axis=0)
        xr = c + (c - S[-1])
        fr = f(xr)
        if fr < F[0]:
            xe = c + 2 * (c - S[-1])
            fe = f(xe)
            S[-1], F[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < F[-2]:
            S[-1], F[-1] = xr, fr
        else:
            xc = c + 0.5 * (S[-1] - c) if fr >= F[-1] else c + 0.5 * (xr - c)
            fc = f(xc)
            if fc < min(fr, F[-1]):
                S[-1], F[-1] = xc, fc
            else:
                S[1:] = S[0] + 0.5 * (S[1:] - S[0])
                F[1:] = [f(s) for s in S[1:]]
    return Result(S[np.argmin(F)], False, maxiter, message="maximum iterations")


# ------------------------------------------------------------------ nonlinear least squares
def gauss_newton(residual, x0, jac=None, tol: float = 1e-12, maxiter: int = 100) -> Result:
    """min 1/2 ||r(x)||^2 by solving the linearised least-squares problem J p = -r each step (by QR; finite-difference
    Jacobian when `jac=None`)."""
    from .linalg import lstsq_qr
    from .roots import jacobian_fd

    jac_fn = jac if jac is not None else (lambda z: jacobian_fd(residual, z))
    x = np.array(x0, float)
    hist = [x.copy()]
    for k in range(1, maxiter + 1):
        p = lstsq_qr(jac_fn(x), -residual(x))["x"]
        x = x + p
        hist.append(x.copy())
        if np.linalg.norm(p) <= tol * max(1.0, np.linalg.norm(x)):
            return Result(x, True, k, hist)
    return Result(x, False, maxiter, hist, message="maximum iterations")


def levenberg_marquardt(residual, x0, jac=None, lam: float = 1e-3, tol: float = 1e-12, maxiter: int = 500) -> Result:
    """(J^T J + lambda diag(J^T J)) p = -J^T r with lambda decreased after a successful step and increased after
    a failed one: Gauss-Newton near the solution, steepest descent far away (`jac=None` uses `jacobian_fd`)."""
    from .roots import jacobian_fd

    jac_fn = jac if jac is not None else (lambda z: jacobian_fd(residual, z))
    x = np.array(x0, float)
    r = residual(x)
    cost = r @ r
    hist = [x.copy()]
    for k in range(1, maxiter + 1):
        J = jac_fn(x)
        A, g = J.T @ J, J.T @ r
        diag_A = np.diag(A)
        scale_floor = 1e-12 * max(float(np.max(diag_A)), 1e-30)
        p = solve(A + lam * np.diag(diag_A + scale_floor), -g)
        r_new = residual(x + p)
        c_new = r_new @ r_new
        if c_new < cost:
            x, r, cost, lam = x + p, r_new, c_new, lam / 3
            hist.append(x.copy())
            if np.linalg.norm(p) <= tol * max(1.0, np.linalg.norm(x)):
                return Result(x, True, k, hist)
        else:
            lam *= 4
    return Result(x, False, maxiter, hist, message="maximum iterations")


# ------------------------------------------------------------------ constrained optimisation
def penalty(f, x0, eq=(), ineq=(), mu0: float = 1.0, growth: float = 10.0, outer: int = 12, grad=None) -> dict:
    """Quadratic penalty: minimise f + mu/2 (sum h_i^2 + sum max(0, g_j)^2) for increasing mu (constraints
    h_i = 0, g_j <= 0). Converges only as mu -> infinity, and the subproblems become ill-conditioned."""
    x = np.array(x0, float)
    mu = mu0
    hist = []
    for _ in range(outer):

        def P(z, mu=mu):
            return f(z) + mu / 2 * (sum(h(z) ** 2 for h in eq) + sum(max(0.0, g(z)) ** 2 for g in ineq))

        p_grad = (
            (
                lambda z, mu=mu: np.asarray(grad(z), float)
                + mu
                * (
                    sum(h(z) * grad_fd(h, z) for h in eq)
                    + sum(max(0.0, g(z)) * grad_fd(g, z) for g in ineq)
                )
            )
            if grad is not None
            else None
        )
        x = bfgs(P, x, grad=p_grad, tol=1e-10, maxiter=5000).x
        hist.append((mu, x.copy(), max([abs(h(x)) for h in eq] + [max(0.0, g(x)) for g in ineq] + [0.0])))
        mu *= growth
    return {"x": x, "history": hist}


def augmented_lagrangian(
    f, x0, eq=(), ineq=(), mu: float = 10.0, outer: int = 30, tol: float = 1e-9, grad=None
) -> dict:
    """Augmented Lagrangian (method of multipliers, with the Powell-Hestenes-Rockafellar treatment of
    inequalities): minimise f + sum lambda_i h_i + mu/2 sum h_i^2 (+ the inequality terms), then update the
    multipliers lambda <- lambda + mu h. Converges with mu fixed, so the subproblems stay well conditioned.
    Returns x and the multipliers (the sensitivities of the optimum to the constraints)."""
    x = np.array(x0, float)
    lam = np.zeros(len(eq))
    nu = np.zeros(len(ineq))
    hist = []
    k = 0
    while k < outer:
        k += 1
        lam_c, nu_c = lam.copy(), nu.copy()
        aug_grad = (
            (
                lambda z, lc=lam_c, nc=nu_c: np.asarray(grad(z), float)
                + sum((lc[i] + mu * h(z)) * grad_fd(h, z) for i, h in enumerate(eq))
                + sum(max(0.0, nc[j] + mu * g(z)) * grad_fd(g, z) for j, g in enumerate(ineq))
            )
            if grad is not None
            else None
        )
        x = bfgs(_augmented(f, eq, ineq, lam_c, nu_c, mu), x, grad=aug_grad, tol=1e-11, maxiter=5000).x
        hv = np.array([h(x) for h in eq])
        gv = np.array([g(x) for g in ineq])
        lam = lam + mu * hv
        nu = np.maximum(0.0, nu + mu * gv)
        viol = max(np.max(np.abs(hv)) if len(hv) else 0.0, np.max(np.maximum(gv, 0.0)) if len(gv) else 0.0)
        hist.append(viol)
        if viol < tol:
            break
    return {"x": x, "lambda": lam, "nu": nu, "iterations": k, "violation_history": hist}


def _augmented(f, eq, ineq, lam, nu, mu):
    def L(z):
        val = f(z)
        for i, h in enumerate(eq):
            hv = h(z)
            val += lam[i] * hv + mu / 2 * hv * hv
        for j, g in enumerate(ineq):
            val += (max(0.0, nu[j] + mu * g(z)) ** 2 - nu[j] ** 2) / (2 * mu)
        return val

    return L


def sqp_equality(f, grad, hess_lagrangian, cons, cons_jac, x0, tol: float = 1e-10, maxiter: int = 100) -> dict:
    """Sequential quadratic programming for equality constraints c(x) = 0: each step solves the KKT system
    [[W, A^T], [A, 0]] [p, lambda] = [-g, -c] (Newton's method on the Lagrange conditions), W the Hessian of
    L = f + lambda c. The multipliers start from the least-squares estimate of grad f + A^T lambda = 0 (starting
    from zero can make W singular). Quadratic convergence."""
    from .linalg import lstsq_qr

    x = np.array(x0, float)
    m = len(cons(x))
    lam = lstsq_qr(np.atleast_2d(cons_jac(x)).T, -np.asarray(grad(x), float))["x"]
    hist = []
    for k in range(1, maxiter + 1):
        g, c, A = grad(x), np.asarray(cons(x), float), np.atleast_2d(cons_jac(x))
        W = hess_lagrangian(x, lam)
        n = len(x)
        KKT = np.block([[W, A.T], [A, np.zeros((m, m))]])
        sol = solve(KKT, -np.r_[g, c])
        p, lam = sol[:n], sol[n:]
        x = x + p
        hist.append(float(np.linalg.norm(p)))
        if hist[-1] <= tol:
            return {"x": x, "lambda": lam, "iterations": k, "step_history": hist}
    return {"x": x, "lambda": lam, "iterations": maxiter, "step_history": hist}


def kkt_residual(grad_f, x, eq_grads=(), lam=(), ineq=(), ineq_grads=(), nu=()) -> float:
    """Stationarity ||grad f + sum lambda_i grad h_i + sum nu_j grad g_j|| plus complementarity |nu_j g_j| and
    dual feasibility (nu_j >= 0): zero at a KKT point."""
    r = np.array(grad_f(x), float)
    for li, gh in zip(lam, eq_grads):
        r = r + li * np.asarray(gh(x), float)
    comp = 0.0
    for nj, g, gg in zip(nu, ineq, ineq_grads):
        r = r + nj * np.asarray(gg(x), float)
        comp += abs(nj * g(x)) + max(0.0, -nj)
    return float(np.linalg.norm(r) + comp)


# ------------------------------------------------------------------ linear programming
def linprog_ip(c, A_eq, b_eq, tol: float = 1e-9, maxiter: int = 100) -> dict:
    """min c.x subject to A x = b, x >= 0 by Mehrotra's primal-dual predictor-corrector interior-point method:
    Newton steps on the perturbed KKT conditions X S e = sigma mu e, with the centring parameter chosen from an
    affine-scaling predictor. Iterates stay strictly positive; the duality gap falls superlinearly."""
    A = np.atleast_2d(np.asarray(A_eq, float))
    b, c = np.asarray(b_eq, float), np.asarray(c, float)
    m, n = A.shape
    # starting point (Mehrotra's heuristic)
    AAT = A @ A.T
    x = A.T @ solve(AAT, b)
    y = solve(AAT, A @ c)
    s = c - A.T @ y
    dx, ds = max(-1.5 * np.min(x), 0.0), max(-1.5 * np.min(s), 0.0)
    x, s = x + dx, s + ds
    if np.all(x <= 0):  # degenerate starts (e.g. c in the row space of A makes s = 0): shift off the boundary
        x = x + 1.0
    if np.all(s <= 0):
        s = s + 1.0
    xs = x @ s
    x += 0.5 * xs / np.sum(s)
    s += 0.5 * xs / np.sum(x)
    gaps = []
    for k in range(1, maxiter + 1):
        rb, rc = A @ x - b, A.T @ y + s - c
        mu = x @ s / n
        gaps.append(float(mu))
        if (
            mu < tol
            and np.linalg.norm(rb) < tol * (1 + np.linalg.norm(b))
            and np.linalg.norm(rc) < tol * (1 + np.linalg.norm(c))
        ):
            return {
                "x": x,
                "y": y,
                "s": s,
                "fun": float(c @ x),
                "iterations": k - 1,
                "gap_history": gaps,
                "status": "optimal",
            }
        M = (A * (x / s)) @ A.T
        dxa, _, dsa = _ip_direction(A, M, x, s, rb, rc, x * s)
        ap = min(1.0, float(np.min(-x[dxa < 0] / dxa[dxa < 0]))) if np.any(dxa < 0) else 1.0
        ad = min(1.0, float(np.min(-s[dsa < 0] / dsa[dsa < 0]))) if np.any(dsa < 0) else 1.0
        mu_aff = (x + ap * dxa) @ (s + ad * dsa) / n
        sigma = (mu_aff / mu) ** 3
        dx_, dy_, ds_ = _ip_direction(A, M, x, s, rb, rc, x * s + dxa * dsa - sigma * mu)
        ap = min(1.0, 0.99 * float(np.min(-x[dx_ < 0] / dx_[dx_ < 0]))) if np.any(dx_ < 0) else 1.0
        ad = min(1.0, 0.99 * float(np.min(-s[ds_ < 0] / ds_[ds_ < 0]))) if np.any(ds_ < 0) else 1.0
        x, y, s = x + ap * dx_, y + ad * dy_, s + ad * ds_
    return {
        "x": x,
        "y": y,
        "s": s,
        "fun": float(c @ x),
        "iterations": maxiter,
        "gap_history": gaps,
        "status": "maximum iterations",
    }


def _ip_direction(A, M, x, s, rb, rc, rxs):
    """Newton direction of the primal-dual system reduced to the normal equations A D A^T dy = rhs, D = X S^-1."""
    dy = solve(M, -rb + A @ (rxs / s - (x / s) * rc))  # from S dx + X ds = -rxs and ds = -rc - A^T dy
    ds = -rc - A.T @ dy
    dx = (-rxs - x * ds) / s
    return dx, dy, ds


def linprog_inequality(c, A_ub, b_ub) -> dict:
    """min c.x subject to A x <= b, x >= 0, by adding slack variables and calling the interior-point method."""
    A = np.atleast_2d(np.asarray(A_ub, float))
    m, n = A.shape
    r = linprog_ip(np.r_[c, np.zeros(m)], np.hstack([A, np.eye(m)]), b_ub)
    r["slack"] = r["x"][n:]
    r["x"] = r["x"][:n]
    r["shadow_prices"] = -r["y"]
    return r


# ------------------------------------------------------------------ global methods
def simulated_annealing(f, x0, bounds, T0: float = 1.0, cooling: float = 0.995, steps: int = 20000, rng=None) -> dict:
    """Random moves accepted with probability exp(-df/T) while T falls geometrically: escapes local minima."""
    rng = rng or np.random.default_rng(0)
    lo, hi = np.asarray(bounds, float).T
    x = np.array(x0, float)
    fx = f(x)
    best, fbest = x.copy(), fx
    T = T0
    scale = 0.1 * (hi - lo)
    for _ in range(steps):
        cand = np.clip(x + scale * rng.normal(size=len(x)) * max(T / T0, 0.05), lo, hi)
        fc = f(cand)
        if fc < fx or rng.random() < math.exp(-(fc - fx) / max(T, 1e-300)):
            x, fx = cand, fc
            if fx < fbest:
                best, fbest = x.copy(), fx
        T *= cooling
    return {"x": best, "fun": fbest}


def differential_evolution(
    f, bounds, pop: int = 30, F: float = 0.7, CR: float = 0.9, generations: int = 400, rng=None, tol: float = 1e-10
) -> dict:
    """DE/rand/1/bin (Storn & Price 1997): mutate with scaled differences of population members, cross over,
    keep the trial if better. Robust on multimodal problems without derivatives."""
    rng = rng or np.random.default_rng(0)
    lo, hi = np.asarray(bounds, float).T
    d = len(lo)
    P = lo + rng.random((pop, d)) * (hi - lo)
    fit = np.array([f(p) for p in P])
    gen = 0
    while gen < generations:
        gen += 1
        for i in range(pop):
            a, b, c = P[rng.choice([j for j in range(pop) if j != i], 3, replace=False)]
            mutant = np.clip(a + F * (b - c), lo, hi)
            cross = rng.random(d) < CR
            cross[rng.integers(d)] = True
            trial = np.where(cross, mutant, P[i])
            ft = f(trial)
            if ft <= fit[i]:
                P[i], fit[i] = trial, ft
        if np.max(fit) - np.min(fit) < tol:
            break
    i = int(np.argmin(fit))
    return {"x": P[i], "fun": float(fit[i]), "generations": gen}


def rastrigin(x):
    """Rastrigin's function 10 n + sum (x_i^2 - 10 cos 2 pi x_i): many local minima, global minimum 0 at the origin."""
    x = np.asarray(x, float)
    return float(10 * len(x) + np.sum(x * x - 10 * np.cos(2 * np.pi * x)))
