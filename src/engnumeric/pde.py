"""Finite-difference and finite-volume methods for PDEs: the heat equation by the theta method (explicit FTCS,
implicit, Crank-Nicolson) with von Neumann amplification factors; linear advection by upwind, Lax-Friedrichs,
Lax-Wendroff and flux-limited high-resolution schemes (minmod, superbee, van Leer, MC); the wave equation by the
leapfrog scheme and its CFL condition; the 2-D heat equation by Peaceman-Rachford ADI; Laplace's equation with
Dirichlet data by SOR or multigrid; and the inviscid Burgers equation by Godunov's method with shocks and
rarefactions.

>>> import numpy as np
>>> from engnumeric import pde
>>> bool(abs(pde.amplification("ftcs", r=0.6, theta=np.pi)) > 1)          # FTCS is unstable for r > 1/2
True
"""

from __future__ import annotations

import numpy as np

from .iterative import multigrid
from .linalg import thomas


# ------------------------------------------------------------------ heat equation
def heat_1d(
    u0,
    kappa: float,
    L: float,
    T: float,
    nx: int,
    nt: int,
    theta: float = 0.5,
    bc=(0.0, 0.0),
    source=None,
    snapshots: int = 5,
    rannacher: bool = False,
) -> dict:
    """u_t = kappa u_xx on [0, L] with Dirichlet values bc, nx intervals, nt steps: theta = 0 explicit (FTCS,
    stable only for r = kappa dt/dx^2 <= 1/2), 1 fully implicit, 1/2 Crank-Nicolson (second order in time,
    unconditionally stable but oscillatory for rough initial/boundary data at large r unless rannacher=True
    replaces step 1 with two Backward-Euler half-steps of size dt/2). Each implicit step is one Thomas solve."""
    x = np.linspace(0, L, nx + 1)
    dx, dt = L / nx, T / nt
    r = kappa * dt / dx**2
    u = np.asarray(u0(x) if callable(u0) else u0, float).copy()
    u[0], u[-1] = bc
    m = nx - 1
    lower = np.full(m, -theta * r)
    diag = np.full(m, 1 + 2 * theta * r)
    upper = np.full(m, -theta * r)
    lower[0] = upper[-1] = 0.0
    keep = set(np.linspace(0, nt, snapshots).astype(int))
    snaps = {0: u.copy()}
    start_step = 1
    if rannacher and nt >= 1:
        r_half = 0.5 * r
        lo_be = np.full(m, -r_half)
        di_be = np.full(m, 1.0 + 2.0 * r_half)
        up_be = np.full(m, -r_half)
        lo_be[0] = up_be[-1] = 0.0
        for sub in range(2):
            rhs_be = u[1:-1].copy()
            if source is not None:
                rhs_be = rhs_be + 0.5 * dt * source(x[1:-1], (0.5 * (sub + 1)) * dt)
            rhs_be[0] += r_half * bc[0]
            rhs_be[-1] += r_half * bc[1]
            u[1:-1] = thomas(lo_be, di_be, up_be, rhs_be)
        if 1 in keep:
            snaps[1] = u.copy()
        start_step = 2
    for n in range(start_step, nt + 1):
        ui = u[1:-1]
        explicit = ui + (1 - theta) * r * (u[2:] - 2 * ui + u[:-2])
        if source is not None:
            explicit = explicit + dt * source(x[1:-1], (n - 0.5) * dt)
        rhs = explicit.copy()
        rhs[0] += theta * r * bc[0]
        rhs[-1] += theta * r * bc[1]
        u[1:-1] = rhs if theta == 0 else thomas(lower, diag, upper, rhs)
        if n in keep:
            snaps[n] = u.copy()
    return {"x": x, "u": u, "r": r, "snapshots": {k * dt: v for k, v in snaps.items()}}


def amplification(scheme: str, r: float = 0.0, nu: float = 0.0, theta=0.0):
    """von Neumann amplification factor g(theta) for the Fourier mode e^{i j theta}: heat equation schemes use
    r = kappa dt/dx^2, advection schemes the Courant number nu = a dt/dx. Stable iff |g| <= 1 for all theta."""
    key = scheme.replace("_", "-")
    th = np.asarray(theta, float)
    s = np.sin(th / 2) ** 2
    if key == "ftcs":
        return 1 - 4 * r * s
    if key == "implicit":
        return 1 / (1 + 4 * r * s)
    if key == "crank-nicolson":
        return (1 - 2 * r * s) / (1 + 2 * r * s)
    if key == "upwind":
        return 1 - nu * (1 - np.exp(-1j * th))
    if key == "lax-friedrichs":
        return np.cos(th) - 1j * nu * np.sin(th)
    if key == "lax-wendroff":
        return 1 - 1j * nu * np.sin(th) - 2 * nu**2 * s
    if key == "ftcs-advection":
        return 1 - 1j * nu * np.sin(th)
    raise ValueError(f"Unknown amplification scheme {scheme!r}.")


# ------------------------------------------------------------------ advection
LIMITERS = {
    "minmod": lambda r: np.maximum(0, np.minimum(1, r)),
    "superbee": lambda r: np.maximum.reduce([np.zeros_like(r), np.minimum(2 * r, 1), np.minimum(r, 2)]),
    "van-leer": lambda r: (r + np.abs(r)) / (1 + np.abs(r)),
    "mc": lambda r: np.maximum(0, np.minimum.reduce([2 * r, 0.5 * (1 + r), 2 * np.ones_like(r)])),
    "lax-wendroff": lambda r: np.ones_like(r),
    "upwind": lambda r: np.zeros_like(r),
}


def advect(u0, a: float, dx: float, dt: float, nt: int, scheme: str = "upwind") -> np.ndarray:
    """u_t + a u_x = 0 with periodic boundaries (any signed wave speed a). 'upwind', 'lax-friedrichs', 'lax-wendroff'
    or a flux-limited finite-volume scheme ('minmod', 'superbee', 'van-leer', 'mc'): the limiter blends upwind (no
    oscillations, first order) with Lax-Wendroff (second order) according to the local smoothness, giving a TVD
    scheme that is second order in smooth regions and oscillation-free at discontinuities."""
    key = scheme.replace("_", "-")
    if key != "lax-friedrichs" and key not in LIMITERS:
        raise ValueError(f"Unknown advection scheme {scheme!r}.")
    if a == 0.0:
        return np.asarray(u0, float).copy()
    if a < 0:
        return advect(np.asarray(u0)[::-1], -a, dx, dt, nt, key)[::-1]
    nu = a * dt / dx
    u = np.asarray(u0, float).copy()
    for _ in range(nt):
        up, um = np.roll(u, -1), np.roll(u, 1)
        if key == "lax-friedrichs":
            u = 0.5 * (up + um) - 0.5 * nu * (up - um)
            continue
        du = up - u  # u_{i+1} - u_i
        dum = u - um
        with np.errstate(divide="ignore", invalid="ignore"):
            rr = np.where(du != 0, dum / np.where(du != 0, du, 1.0), 0.0)
        phi = LIMITERS[key](rr)
        flux = a * u + 0.5 * a * (1 - nu) * phi * du  # numerical flux at i + 1/2
        u = u - dt / dx * (flux - np.roll(flux, 1))
    return u


def total_variation(u) -> float:
    """Total variation sum |u_{i+1} - u_i| (periodic): non-increasing for TVD schemes."""
    return float(np.sum(np.abs(np.diff(np.r_[u, u[0]]))))


# ------------------------------------------------------------------ wave equation
def wave_1d(u0, v0, c: float, L: float, T: float, nx: int, nt: int) -> dict:
    """u_tt = c^2 u_xx, u = 0 at both ends, leapfrog in time and centred in space; stable iff the Courant number
    c dt/dx <= 1 (at exactly 1 the scheme is exact on the grid)."""
    x = np.linspace(0, L, nx + 1)
    dx, dt = L / nx, T / nt
    s2 = (c * dt / dx) ** 2
    u_prev = np.asarray(u0(x), float)
    u = u_prev.copy()
    u[1:-1] = u_prev[1:-1] + dt * v0(x[1:-1]) + 0.5 * s2 * (u_prev[2:] - 2 * u_prev[1:-1] + u_prev[:-2])
    u[0] = u[-1] = 0.0
    energy = []
    for _ in range(nt - 1):
        u_next = np.zeros_like(u)
        u_next[1:-1] = 2 * u[1:-1] - u_prev[1:-1] + s2 * (u[2:] - 2 * u[1:-1] + u[:-2])
        u_prev, u = u, u_next
        energy.append(float(np.max(np.abs(u))))
    return {"x": x, "u": u, "courant": c * dt / dx, "max_amplitude": energy}


# ------------------------------------------------------------------ 2-D heat by ADI
def adi_heat_2d(u0, kappa: float, T: float, n: int, nt: int) -> dict:
    """u_t = kappa (u_xx + u_yy) on the unit square, u = 0 on the boundary, n interior points per side:
    Peaceman-Rachford ADI alternates half steps implicit in x and in y, so each half step is a set of
    tridiagonal solves; unconditionally stable and second order."""
    h = 1.0 / (n + 1)
    dt = T / nt
    r = kappa * dt / (2 * h * h)
    g = np.arange(1, n + 1) * h
    X, Y = np.meshgrid(g, g, indexing="ij")
    u = np.asarray(u0(X, Y), float)
    lo, di, up = np.r_[0.0, np.full(n - 1, -r)], np.full(n, 1 + 2 * r), np.r_[np.full(n - 1, -r), 0.0]

    def d2(v, axis):
        vp = np.pad(v, 1)
        if axis == 0:
            return vp[2:, 1:-1] - 2 * v + vp[:-2, 1:-1]
        return vp[1:-1, 2:] - 2 * v + vp[1:-1, :-2]

    for _ in range(nt):
        rhs = u + r * d2(u, 1)
        half = np.column_stack([thomas(lo, di, up, rhs[:, j]) for j in range(n)])
        rhs = half + r * d2(half, 0)
        u = np.vstack([thomas(lo, di, up, rhs[i, :]) for i in range(n)])
    return {"x": g, "u": u}


# ------------------------------------------------------------------ Laplace / Poisson with Dirichlet data
def laplace_2d(
    boundary, n: int, method: str = "multigrid", f=None, omega: float | None = None, tol: float = 1e-10
) -> dict:
    """-Laplacian u = f on the unit square with u = boundary(x, y) on the edges, n interior points per side
    (n = 2^k - 1 for multigrid). The boundary values move to the right-hand side; the interior is solved by
    'multigrid', 'sor' (Young's optimal omega by default), 'gauss-seidel' (omega = 1), or 'jacobi'."""
    key = method.replace("_", "-")
    if key not in ("multigrid", "sor", "gauss-seidel", "jacobi"):
        raise ValueError(f"Unknown 2-D elliptic solver method {method!r}.")
    h = 1.0 / (n + 1)
    g = np.linspace(0, 1, n + 2)
    Xf, Yf = np.meshgrid(g, g, indexing="ij")
    U = np.zeros((n + 2, n + 2))
    edge = np.ones_like(U, bool)
    edge[1:-1, 1:-1] = False
    U[edge] = boundary(Xf[edge], Yf[edge])
    f_int = (f(Xf[1:-1, 1:-1], Yf[1:-1, 1:-1]) if f else np.zeros((n, n))).astype(float)
    rhs = f_int.copy()
    rhs[0, :] += U[0, 1:-1] / h**2
    rhs[-1, :] += U[-1, 1:-1] / h**2
    rhs[:, 0] += U[1:-1, 0] / h**2
    rhs[:, -1] += U[1:-1, -1] / h**2
    if key == "multigrid":
        r = multigrid(rhs, h, tol=tol)
        U[1:-1, 1:-1] = r.x
        its = r.iterations
    elif key == "jacobi":
        h2_f = h * h * f_int
        norm_rhs = float(np.linalg.norm(rhs)) or 1.0
        its = 0
        while its < 50000:
            its += 1
            U[1:-1, 1:-1] = 0.25 * (U[:-2, 1:-1] + U[2:, 1:-1] + U[1:-1, :-2] + U[1:-1, 2:] + h2_f)
            lap = (4.0 * U[1:-1, 1:-1] - U[:-2, 1:-1] - U[2:, 1:-1] - U[1:-1, :-2] - U[1:-1, 2:]) / (h * h)
            if float(np.linalg.norm(f_int - lap)) / norm_rhs < tol:
                break
    else:
        w = 1.0 if key == "gauss-seidel" else (omega if omega is not None else 2 / (1 + np.sin(np.pi * h)))
        h2_f = h * h * f_int
        norm_rhs = float(np.linalg.norm(rhs)) or 1.0
        its = 0
        while its < 20000:
            its += 1
            for i in range(1, n + 1):
                for j in range(1, n + 1):
                    new = 0.25 * (U[i - 1, j] + U[i + 1, j] + U[i, j - 1] + U[i, j + 1] + h2_f[i - 1, j - 1])
                    U[i, j] += w * (new - U[i, j])
            lap = (4.0 * U[1:-1, 1:-1] - U[:-2, 1:-1] - U[2:, 1:-1] - U[1:-1, :-2] - U[1:-1, 2:]) / (h * h)
            if float(np.linalg.norm(f_int - lap)) / norm_rhs < tol:
                break
    return {"x": g, "u": U, "iterations": its}


# ------------------------------------------------------------------ Burgers' equation by Godunov
def godunov_flux(ul, ur):
    """Exact Riemann-problem flux for Burgers' equation f(u) = u^2/2 (convex flux)."""
    f = lambda u: 0.5 * u * u  # noqa: E731
    shock = ul > ur
    s = 0.5 * (ul + ur)
    flux_shock = np.where(s > 0, f(ul), f(ur))
    flux_rare = np.where(ul > 0, f(ul), np.where(ur < 0, f(ur), 0.0))
    return np.where(shock, flux_shock, flux_rare)


def burgers(u0, dx: float, dt: float, nt: int, boundary: str = "periodic") -> np.ndarray:
    """u_t + (u^2/2)_x = 0 by Godunov's first-order finite-volume method: shocks move at the Rankine-Hugoniot
    speed, rarefactions fan out, and the solution stays monotone (conservative, entropy-satisfying)."""
    if boundary not in ("periodic", "transmissive", "outflow"):
        raise ValueError(f"Unknown Burgers boundary condition {boundary!r}.")
    u = np.asarray(u0, float).copy()
    for _ in range(nt):
        if boundary == "periodic":
            ul, ur = u, np.roll(u, -1)
            F = godunov_flux(ul, ur)
            u = u - dt / dx * (F - np.roll(F, 1))
        else:  # transmissive ends
            ue = np.r_[u[0], u, u[-1]]
            F = godunov_flux(ue[:-1], ue[1:])
            u = u - dt / dx * (F[1:] - F[:-1])
    return u
