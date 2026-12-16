"""Initial-value problems: Runge-Kutta methods defined by Butcher tableaux (Euler, Heun, midpoint, Ralston, RK4,
the 3/8 rule, Gauss-Legendre, Radau IIA) with their order conditions and stability functions; explicit
fixed-step integration; the Dormand-Prince 5(4) pair with PI step-size control, dense output and event
location; the Adams-Bashforth-Moulton predictor-corrector; stiff solvers (backward Euler, the trapezoidal rule,
BDF of orders 1-6, fixed-step implicit Runge-Kutta, and adaptive 3-stage order-5 Radau IIA, all with Newton
iterations); stability regions and A-/L-stability; and symplectic integrators (symplectic Euler, Stormer-Verlet)
for Hamiltonian systems.

>>> import numpy as np
>>> from engnumeric import ode
>>> sol = ode.dopri45(lambda t, y: -y, (0.0, 1.0), [1.0], rtol=1e-10, atol=1e-12)
>>> bool(abs(sol["y"][-1, 0] - np.exp(-1)) < 1e-10)
True
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .roots import brent


@dataclass
class Tableau:
    """A Butcher tableau: stage matrix A, weights b, nodes c, and the method's order."""

    A: np.ndarray
    b: np.ndarray
    c: np.ndarray
    order: int
    name: str = ""

    @property
    def explicit(self) -> bool:
        return bool(np.allclose(np.triu(self.A), 0.0))


def _tab(A, b, c, order, name):
    return Tableau(np.array(A, float), np.array(b, float), np.array(c, float), order, name)


s3, s15 = np.sqrt(3.0), np.sqrt(15.0)
TABLEAUX = {
    "euler": _tab([[0]], [1], [0], 1, "forward Euler"),
    "heun": _tab([[0, 0], [1, 0]], [0.5, 0.5], [0, 1], 2, "Heun (explicit trapezoid)"),
    "midpoint": _tab([[0, 0], [0.5, 0]], [0, 1], [0, 0.5], 2, "explicit midpoint"),
    "ralston": _tab([[0, 0], [2 / 3, 0]], [0.25, 0.75], [0, 2 / 3], 2, "Ralston"),
    "rk3": _tab([[0, 0, 0], [0.5, 0, 0], [-1, 2, 0]], [1 / 6, 2 / 3, 1 / 6], [0, 0.5, 1], 3, "Kutta's third order"),
    "rk4": _tab(
        [[0, 0, 0, 0], [0.5, 0, 0, 0], [0, 0.5, 0, 0], [0, 0, 1, 0]],
        [1 / 6, 1 / 3, 1 / 3, 1 / 6],
        [0, 0.5, 0.5, 1],
        4,
        "classical RK4",
    ),
    "rk38": _tab(
        [[0, 0, 0, 0], [1 / 3, 0, 0, 0], [-1 / 3, 1, 0, 0], [1, -1, 1, 0]],
        [1 / 8, 3 / 8, 3 / 8, 1 / 8],
        [0, 1 / 3, 2 / 3, 1],
        4,
        "3/8 rule",
    ),
    "backward_euler": _tab([[1]], [1], [1], 1, "backward Euler"),
    "implicit_midpoint": _tab([[0.5]], [1], [0.5], 2, "implicit midpoint (1-stage Gauss)"),
    "gauss4": _tab(
        [[0.25, 0.25 - s3 / 6], [0.25 + s3 / 6, 0.25]],
        [0.5, 0.5],
        [0.5 - s3 / 6, 0.5 + s3 / 6],
        4,
        "2-stage Gauss-Legendre",
    ),
    "radau5": _tab(
        [
            [(88 - 7 * np.sqrt(6)) / 360, (296 - 169 * np.sqrt(6)) / 1800, (-2 + 3 * np.sqrt(6)) / 225],
            [(296 + 169 * np.sqrt(6)) / 1800, (88 + 7 * np.sqrt(6)) / 360, (-2 - 3 * np.sqrt(6)) / 225],
            [(16 - np.sqrt(6)) / 36, (16 + np.sqrt(6)) / 36, 1 / 9],
        ],
        [(16 - np.sqrt(6)) / 36, (16 + np.sqrt(6)) / 36, 1 / 9],
        [(4 - np.sqrt(6)) / 10, (4 + np.sqrt(6)) / 10, 1],
        5,
        "3-stage Radau IIA",
    ),
}
del s3, s15


def order_conditions(tab: Tableau) -> dict:
    """Residuals of the Butcher order conditions up to order 4 (all zero up to the method's order)."""
    A, b, c = tab.A, tab.b, tab.c
    e = np.ones(len(b))
    return {
        "1: sum b = 1": b @ e - 1,
        "2: b.c = 1/2": b @ c - 1 / 2,
        "3a: b.c^2 = 1/3": b @ c**2 - 1 / 3,
        "3b: b.A c = 1/6": b @ A @ c - 1 / 6,
        "4a: b.c^3 = 1/4": b @ c**3 - 1 / 4,
        "4b: b.(c * A c) = 1/8": b @ (c * (A @ c)) - 1 / 8,
        "4c: b.A c^2 = 1/12": b @ A @ c**2 - 1 / 12,
        "4d: b.A A c = 1/24": b @ A @ A @ c - 1 / 24,
        "row sums c = A 1": float(np.max(np.abs(A @ e - c))),
    }


def stability_function(tab: Tableau, z):
    """R(z) = 1 + z b^T (I - z A)^-1 1: the growth factor of y' = lambda y per step with z = h lambda."""
    z = np.asarray(z, complex)
    s = len(tab.b)
    e = np.ones(s)
    out = np.empty(z.shape, complex)
    for idx, zz in np.ndenumerate(z):
        out[idx] = 1 + zz * tab.b @ np.linalg.solve(np.eye(s) - zz * tab.A, e)
    return out


def is_a_stable(tab: Tableau, samples: int = 2001) -> bool:
    """A-stable if |R| <= 1 on the imaginary axis and R has no poles in the left half-plane (implicit methods
    only; checked numerically)."""
    if tab.explicit:
        return False
    y = np.linspace(-1e3, 1e3, samples)
    on_axis = np.max(np.abs(stability_function(tab, 1j * y))) <= 1 + 1e-12
    eigs = np.linalg.eigvals(tab.A)
    nonzero = np.abs(eigs) > 1e-15
    poles = 1 / eigs[nonzero]
    return bool(on_axis and np.all(poles.real > 0))


def stiff_decay(tab: Tableau) -> float:
    """|R(z)| as z -> -infinity: zero for L-stable methods (Radau IIA, backward Euler), one for the trapezoid rule."""
    return float(abs(stability_function(tab, -1e12)))


# ------------------------------------------------------------------ explicit fixed step
def rk_step(tab: Tableau, f, t, y, h):
    """One step of an explicit Runge-Kutta method given by its tableau."""
    s = len(tab.b)
    K = np.zeros((s, len(y)))
    for i in range(s):
        K[i] = f(t + tab.c[i] * h, y + h * tab.A[i, :i] @ K[:i])
    return y + h * tab.b @ K


def solve_fixed(f, t_span, y0, h: float, method: str = "rk4") -> dict:
    """Fixed-step integration with any tableau (explicit or implicit; implicit ones solve the stage equations
    with Newton)."""
    tab = TABLEAUX[method] if isinstance(method, str) else method
    t0, t1 = t_span
    n = max(1, int(round((t1 - t0) / h)))
    h = (t1 - t0) / n
    y = np.array(y0, float)
    ts, ys = [t0], [y.copy()]
    step = rk_step if tab.explicit else _implicit_rk_step
    for k in range(n):
        y = step(tab, f, t0 + k * h, y, h)
        ts.append(t0 + (k + 1) * h)
        ys.append(y.copy())
    return {"t": np.array(ts), "y": np.array(ys), "evaluations": n * len(tab.b)}


def _jac_fd(f, t, y):
    f0 = np.asarray(f(t, y), float)
    J = np.empty((len(f0), len(y)))
    for j in range(len(y)):
        hj = 1e-8 * max(1.0, abs(y[j]))
        yp = y.copy()
        yp[j] += hj
        J[:, j] = (np.asarray(f(t, yp), float) - f0) / hj
    return J


def _implicit_rk_step(tab, f, t, y, h, jac=None, tol=1e-12, maxiter=50):
    """Solve the stages K_i = f(t + c_i h, y + h sum_j a_ij K_j) by full Newton: block (i, j) of the Jacobian is
    delta_ij I - h a_ij J(Y_i), with J re-evaluated at every stage value (a Jacobian frozen at the start of the
    step fails on problems like Robertson's, whose fast dynamics are invisible at y0)."""
    s, n = len(tab.b), len(y)
    jf = jac or (lambda tt, yy: _jac_fd(f, tt, yy))
    K = np.tile(np.asarray(f(t, y), float), (s, 1))
    for _ in range(maxiter):
        Y = y + h * tab.A @ K
        G = K - np.array([f(t + tab.c[i] * h, Y[i]) for i in range(s)])
        Js = [jf(t + tab.c[i] * h, Y[i]) for i in range(s)]
        M = np.eye(s * n)
        for i in range(s):
            for j in range(s):
                M[i * n : (i + 1) * n, j * n : (j + 1) * n] -= h * tab.A[i, j] * Js[i]
        dK = np.linalg.solve(M, -G.ravel()).reshape(s, n)
        K += dK
        if np.max(np.abs(dK)) <= tol * max(1.0, np.max(np.abs(K))):
            break
    return y + h * tab.b @ K


def implicit_rk(f, t_span, y0, h: float, method: str = "radau5", jac=None) -> dict:
    """Fixed-step integration with an implicit Runge-Kutta tableau ('radau5', 'gauss4', ...), each step by Newton."""
    tab = TABLEAUX[method]
    t0, t1 = t_span
    n = max(1, int(round((t1 - t0) / h)))
    h = (t1 - t0) / n
    y = np.array(y0, float)
    ts, ys = [t0], [y.copy()]
    for k in range(n):
        y = _implicit_rk_step(tab, f, t0 + k * h, y, h, jac)
        ts.append(t0 + (k + 1) * h)
        ys.append(y.copy())
    return {"t": np.array(ts), "y": np.array(ys)}


def radau_adaptive(
    f,
    t_span,
    y0,
    rtol: float = 1e-6,
    atol: float = 1e-9,
    h0: float | None = None,
    jac=None,
    max_steps: int = 20000,
) -> dict:
    """Adaptive L-stable 3-stage order-5 Radau IIA integrator for stiff initial-value problems (Hairer & Wanner 1996,
    Solving ODEs II, Ch. IV.8). Uses an embedded stabilized companion error estimator filtered by (I - h gamma_0 J)^-1
    so ultra-stiff modes damped by Radau IIA do not trigger spurious step rejections."""
    from .linalg import lu, lu_solve

    tab = TABLEAUX["radau5"]
    s = 3
    t0, t1 = float(t_span[0]), float(t_span[1])
    y = np.array(y0, float)
    n = len(y)
    t = t0
    jf = jac or (lambda tt, yy: _jac_fd(f, tt, yy))

    # Hairer-Wanner stabilized embedded error weights: sum_{i=0}^3 e_i c_i^q = 0 for q = 0, 1, 2 with c_0 = 0
    eigs_A = np.linalg.eigvals(tab.A)
    gamma0 = float(np.real(eigs_A[np.argmin(np.abs(eigs_A.imag))]))
    V_err = np.vstack([np.ones(s), tab.c, tab.c**2])
    e_stages = np.linalg.solve(V_err, np.array([-gamma0, 0.0, 0.0]))

    f0 = np.asarray(f(t, y), float)
    evals = 1
    jac_evals = 0
    if h0 is None:
        sc0 = atol + rtol * np.maximum(1.0, np.abs(y))
        nrm = float(np.sqrt(np.mean((f0 / sc0) ** 2)))
        h = min(abs(t1 - t0), max(1e-6, 0.01 / max(nrm, 1e-4)))
    else:
        h = min(float(h0), t1 - t0)

    ts, ys = [t], [y.copy()]
    accepted = rejected = 0
    err_prev = 1e-2

    while t < t1 and accepted + rejected < max_steps:
        if t + h > t1:
            h = t1 - t
        J0 = jf(t, y)
        jac_evals += 1
        # Solve 3-stage implicit Radau IIA equations by Newton
        K = np.tile(f0, (s, 1))
        converged_newton = False
        newton_tol = 0.05 * min(rtol, 1e-3)
        for it_n in range(12):
            Y = y + h * (tab.A @ K)
            F_st = np.array([f(t + tab.c[i] * h, Y[i]) for i in range(s)], dtype=float)
            evals += s
            G = K - F_st
            Js = [J0 if it_n == 0 else jf(t + tab.c[i] * h, Y[i]) for i in range(s)]
            if it_n > 0:
                jac_evals += s
            M = np.eye(s * n)
            for i in range(s):
                for j in range(s):
                    M[i * n : (i + 1) * n, j * n : (j + 1) * n] -= h * tab.A[i, j] * Js[i]
            try:
                dK = np.linalg.solve(M, -G.ravel()).reshape(s, n)
            except np.linalg.LinAlgError:
                break
            K += dK
            sc_k = atol / max(h, 1e-30) + rtol * np.maximum(1.0, np.max(np.abs(K), axis=0))
            if float(np.sqrt(np.mean((dK / sc_k) ** 2))) <= newton_tol:
                converged_newton = True
                break

        if not converged_newton:
            rejected += 1
            h *= 0.5
            if h < 1e-15 * max(1.0, abs(t)):
                raise RuntimeError("radau_adaptive step size underflow during Newton solve.")
            continue

        y_new = y + h * (tab.b @ K)  # stiffly accurate: equals Y[-1]
        f_new = F_st[-1]
        # Stabilized companion error estimate: (I - h gamma0 J0) err_vec = h (gamma0 f0 + e_stages @ K)
        lu_filt = lu(np.eye(n) - h * gamma0 * J0)
        rhs_err = h * (gamma0 * f0 + e_stages @ K)
        err_vec = lu_solve(lu_filt, rhs_err)
        sc = atol + rtol * np.maximum(np.abs(y), np.abs(y_new))
        err = float(np.sqrt(np.mean((err_vec / sc) ** 2)))
        if err > 1.0:
            # Hairer-Wanner second-pass stabilized filter to distinguish genuine error from initial stiff transient
            f_pert = np.asarray(f(t, y + err_vec), float)
            evals += 1
            err_vec = lu_solve(lu_filt, h * (gamma0 * f_pert + e_stages @ K))
            err = float(np.sqrt(np.mean((err_vec / sc) ** 2)))

        if err <= 1.0:
            t = t + h
            y = y_new
            f0 = np.asarray(f(t, y), float) if accepted == 0 else f_new
            if accepted == 0:
                evals += 1
            ts.append(t)
            ys.append(y.copy())
            accepted += 1
            fac = 0.9 * (err ** (-0.25)) * ((max(err_prev, 1e-4) / max(err, 1e-12)) ** 0.08) if err > 1e-14 else 5.0
            h *= min(8.0, max(0.2, fac))
            err_prev = max(err, 1e-4)
        else:
            rejected += 1
            h *= max(0.2, 0.9 * (err ** (-0.25)))

    return {
        "t": np.array(ts),
        "y": np.array(ys),
        "accepted": accepted,
        "rejected": rejected,
        "evaluations": evals,
        "jacobian_evaluations": jac_evals,
    }


# ------------------------------------------------------------------ Dormand-Prince 5(4)
_DP_C = np.array([0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1, 1])
_DP_A = np.array(
    [
        [0, 0, 0, 0, 0, 0],
        [1 / 5, 0, 0, 0, 0, 0],
        [3 / 40, 9 / 40, 0, 0, 0, 0],
        [44 / 45, -56 / 15, 32 / 9, 0, 0, 0],
        [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729, 0, 0],
        [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656, 0],
        [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84],
    ]
)
_DP_B5 = np.array([35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0])
_DP_B4 = np.array([5179 / 57600, 0, 7571 / 16695, 393 / 640, -92097 / 339200, 187 / 2100, 1 / 40])


def dopri45(
    f, t_span, y0, rtol: float = 1e-6, atol: float = 1e-9, h0: float | None = None, events=None, max_steps: int = 100000
) -> dict:
    """Dormand-Prince 5(4): seven stages (first same as last), local extrapolation with the 5th-order solution,
    error from the embedded 4th-order one, PI step-size control, and a cubic Hermite dense output between steps.
    events: list of functions g(t, y); integration stops at the first sign change, located by Brent's method on
    the dense output. Returns t, y, accepted and rejected step counts, function evaluations, event time/state."""
    t0, t1 = t_span
    y = np.array(y0, float)
    t = t0
    fy = np.asarray(f(t, y), float)
    evals = 1
    if h0 is None:  # starting step (Hairer, Norsett & Wanner, Solving ODEs I, II.4)
        sc = atol + rtol * np.abs(y)
        rms = lambda v: float(np.sqrt(np.mean((v / sc) ** 2)))  # noqa: E731
        d0, d1 = rms(y), rms(fy)
        h_try = 0.01 * d0 / d1 if d0 > 1e-5 and d1 > 1e-5 else 1e-6
        f_try = np.asarray(f(t + h_try, y + h_try * fy), float)
        evals += 1
        d2 = rms(f_try - fy) / h_try
        h_second = (0.01 / max(d1, d2)) ** (1 / 5) if max(d1, d2) > 1e-15 else max(1e-6, 1e-3 * h_try)
        h0 = min(100 * h_try, h_second)
    h = min(h0, t1 - t0)
    ts, ys = [t], [y.copy()]
    accepted = rejected = 0
    err_prev = 1e-4
    event_out = None
    g_prev = [g(t, y) for g in (events or [])]
    while t < t1 and accepted + rejected < max_steps:
        h = min(h, t1 - t)
        K = np.zeros((7, len(y)))
        K[0] = fy
        for i in range(1, 7):
            K[i] = f(t + _DP_C[i] * h, y + h * _DP_A[i, :i] @ K[:i])
        evals += 6
        y5 = y + h * _DP_B5 @ K
        y4 = y + h * _DP_B4 @ K
        sc = atol + rtol * np.maximum(np.abs(y), np.abs(y5))
        err = float(np.sqrt(np.mean(((y5 - y4) / sc) ** 2)))
        if err <= 1.0:
            t_new, f_new = t + h, K[6]
            if events:
                g_new = [g(t_new, y5) for g in events]
                hit = [i for i, (a, b_) in enumerate(zip(g_prev, g_new)) if a * b_ < 0]
                if hit:
                    i = hit[0]
                    dense = _hermite(t, y, fy, t_new, y5, f_new)
                    te = brent(lambda tt, g=events[i], p=dense: g(tt, p(tt)), t, t_new, tol=1e-12).x
                    ye = dense(te)
                    ts.append(te)
                    ys.append(ye)
                    event_out = {"t": te, "y": ye, "index": i}
                    accepted += 1
                    break
                g_prev = g_new
            t, y, fy = t_new, y5, f_new
            ts.append(t)
            ys.append(y.copy())
            accepted += 1
            fac = 0.9 * err ** (-0.7 / 5) * err_prev ** (0.4 / 5) if err > 0 else 5.0  # PI controller
            h *= min(5.0, max(0.2, fac))
            err_prev = max(err, 1e-4)
        else:
            rejected += 1
            h *= max(0.2, 0.9 * err ** (-1 / 5))
    return {
        "t": np.array(ts),
        "y": np.array(ys),
        "accepted": accepted,
        "rejected": rejected,
        "evaluations": evals,
        "event": event_out,
    }


def _hermite(t0, y0, f0, t1, y1, f1):
    """Cubic Hermite interpolant of the step (4th-order accurate dense output)."""
    h = t1 - t0

    def p(t):
        s = (t - t0) / h
        return (
            (2 * s**3 - 3 * s**2 + 1) * y0
            + (s**3 - 2 * s**2 + s) * h * f0
            + (-2 * s**3 + 3 * s**2) * y1
            + (s**3 - s**2) * h * f1
        )

    return p


# ------------------------------------------------------------------ multistep
def adams_pc(f, t_span, y0, h: float) -> dict:
    """4th-order Adams-Bashforth predictor with Adams-Moulton corrector (PECE), started with RK4."""
    t0, t1 = t_span
    n = max(1, int(round((t1 - t0) / h)))
    h = (t1 - t0) / n
    ys = [np.array(y0, float)]
    ts = [t0]
    for k in range(min(3, n)):
        ys.append(rk_step(TABLEAUX["rk4"], f, ts[-1], ys[-1], h))
        ts.append(t0 + (k + 1) * h)
    F = [np.asarray(f(t, y), float) for t, y in zip(ts, ys)]
    for k in range(3, n):
        yp = ys[-1] + h / 24 * (55 * F[-1] - 59 * F[-2] + 37 * F[-3] - 9 * F[-4])
        t = t0 + (k + 1) * h
        fp = np.asarray(f(t, yp), float)
        yc = ys[-1] + h / 24 * (9 * fp + 19 * F[-1] - 5 * F[-2] + F[-3])
        ys.append(yc)
        ts.append(t)
        F.append(np.asarray(f(t, yc), float))
    return {"t": np.array(ts), "y": np.array(ys)}


_BDF = {
    1: ([1.0], 1.0),
    2: ([4 / 3, -1 / 3], 2 / 3),
    3: ([18 / 11, -9 / 11, 2 / 11], 6 / 11),
    4: ([48 / 25, -36 / 25, 16 / 25, -3 / 25], 12 / 25),
    5: ([300 / 137, -300 / 137, 200 / 137, -75 / 137, 12 / 137], 60 / 137),
    6: ([360 / 147, -450 / 147, 400 / 147, -225 / 147, 72 / 147, -10 / 147], 60 / 147),
}


def bdf(f, t_span, y0, h: float, order: int = 2, jac=None, tol: float = 1e-10) -> dict:
    """Backward differentiation formulas y_{n+1} = sum a_j y_{n-j} + h beta f(t_{n+1}, y_{n+1}), orders 1-6
    (BDF1 = backward Euler), each step solved by Newton's method. The first order - 1 values come from the
    5th-order, L-stable Radau IIA method (starting with lower-order BDF steps would leave an O(h^2) error in the
    history and cap the global order at 2). A-stable for orders 1 and 2, A(alpha)-stable up to 6 (orders >= 7 are
    zero-unstable): the workhorse for stiff problems."""
    if order not in _BDF:
        raise ValueError(f"BDF order must be in 1..6 (got {order}); orders >= 7 are zero-unstable.")
    t0, t1 = t_span
    n = max(1, int(round((t1 - t0) / h)))
    h = (t1 - t0) / n
    ys = [np.array(y0, float)]
    ts = [t0]
    newton_its = 0
    for k in range(n):
        t = t0 + (k + 1) * h
        if k + 1 < order:  # starting values
            ys.append(_implicit_rk_step(TABLEAUX["radau5"], f, ts[-1], ys[-1], h, jac))
            ts.append(t)
            continue
        a, beta = _BDF[order]
        rhs = sum(aj * ys[-1 - j] for j, aj in enumerate(a))
        y = ys[-1].copy()
        for _ in range(50):
            G = y - rhs - h * beta * np.asarray(f(t, y), float)
            J = np.eye(len(y)) - h * beta * (jac(t, y) if jac else _jac_fd(f, t, y))
            dy = np.linalg.solve(J, -G)
            y += dy
            newton_its += 1
            if np.max(np.abs(dy)) <= tol * max(1.0, np.max(np.abs(y))):
                break
        ys.append(y.copy())
        ts.append(t)
    return {"t": np.array(ts), "y": np.array(ys), "newton_iterations": newton_its}


def trapezoidal(f, t_span, y0, h: float, jac=None) -> dict:
    """Implicit trapezoidal rule (Crank-Nicolson for ODEs): A-stable, second order, but not L-stable."""
    t0, t1 = t_span
    n = max(1, int(round((t1 - t0) / h)))
    h = (t1 - t0) / n
    ys, ts = [np.array(y0, float)], [t0]
    for k in range(n):
        t, y = t0 + k * h, ys[-1]
        fy = np.asarray(f(t, y), float)
        z = y + h * fy
        for _ in range(50):
            G = z - y - 0.5 * h * (fy + np.asarray(f(t + h, z), float))
            J = np.eye(len(y)) - 0.5 * h * (jac(t + h, z) if jac else _jac_fd(f, t + h, z))
            dz = np.linalg.solve(J, -G)
            z += dz
            if np.max(np.abs(dz)) <= 1e-12 * max(1.0, np.max(np.abs(z))):
                break
        ys.append(z.copy())
        ts.append(t + h)
    return {"t": np.array(ts), "y": np.array(ys)}


def multistep_stability_boundary(alpha, beta, points: int = 400) -> np.ndarray:
    """Boundary locus of a linear multistep method sum alpha_j y_{n+j} = h sum beta_j f_{n+j} (coefficients from
    j = 0 up to k): z(theta) = rho(e^{i theta}) / sigma(e^{i theta})."""
    w = np.exp(1j * np.linspace(0, 2 * np.pi, points))
    return np.polyval(alpha[::-1], w) / np.polyval(beta[::-1], w)


# ------------------------------------------------------------------ symplectic integrators
def symplectic_euler(force, q0, p0, h: float, n: int, mass: float = 1.0) -> dict:
    """Symplectic Euler for a separable Hamiltonian: kick p, then drift q. First order, area preserving."""
    q, p = np.array(q0, float), np.array(p0, float)
    Q, P = [q.copy()], [p.copy()]
    for _ in range(n):
        p = p + h * force(q)
        q = q + h * p / mass
        Q.append(q.copy())
        P.append(p.copy())
    return {"q": np.array(Q), "p": np.array(P)}


def stormer_verlet(force, q0, p0, h: float, n: int, mass: float = 1.0) -> dict:
    """Velocity Verlet / leapfrog: second order, symplectic and time-reversible; the energy error stays bounded
    over exponentially long times instead of drifting."""
    q, p = np.array(q0, float), np.array(p0, float)
    Q, P = [q.copy()], [p.copy()]
    fq = force(q)
    for _ in range(n):
        p_half = p + 0.5 * h * fq
        q = q + h * p_half / mass
        fq = force(q)
        p = p_half + 0.5 * h * fq
        Q.append(q.copy())
        P.append(p.copy())
    return {"q": np.array(Q), "p": np.array(P)}
