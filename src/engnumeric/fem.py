"""Finite elements: 1-D linear and quadratic Lagrange elements for -(k u')' + c u = f with Dirichlet, Neumann and
Robin conditions and L2/H1 error measures; Euler-Bernoulli beam elements (Hermite cubics) for deflection and
rotation; plane trusses (the direct stiffness method); and 2-D linear triangles for Poisson's equation on a
structured mesh of the unit square, assembled element by element.

>>> import numpy as np
>>> from engnumeric import fem
>>> x, u = fem.solve_1d(np.linspace(0, 1, 11), f=lambda x: np.ones_like(x))     # -u'' = 1, u(0) = u(1) = 0
>>> round(float(np.max(np.abs(u - x * (1 - x) / 2))), 14)       # linear elements are exact at the nodes in 1-D
0.0
"""

from __future__ import annotations

import numpy as np

from .linalg import solve

_G2 = (np.array([-1 / np.sqrt(3), 1 / np.sqrt(3)]), np.array([1.0, 1.0]))
_G3 = (np.array([-np.sqrt(0.6), 0.0, np.sqrt(0.6)]), np.array([5 / 9, 8 / 9, 5 / 9]))


# ------------------------------------------------------------------ 1-D Lagrange elements
def _shape(order, xi):
    if order not in (1, 2):
        raise ValueError(f"1-D Lagrange FEM order must be 1 or 2 (got {order}).")
    if order == 1:
        N = np.array([(1 - xi) / 2, (1 + xi) / 2])
        dN = np.array([-0.5 + 0 * xi, 0.5 + 0 * xi])
    else:
        N = np.array([xi * (xi - 1) / 2, 1 - xi**2, xi * (xi + 1) / 2])
        dN = np.array([xi - 0.5, -2 * xi, xi + 0.5])
    return N, dN


def solve_1d(
    nodes, f, k=None, c=None, bc_left=("dirichlet", 0.0), bc_right=("dirichlet", 0.0), order: int = 1
) -> tuple:
    """-(k u')' + c u = f on the mesh `nodes` (element vertices). Boundary conditions: ('dirichlet', value),
    ('neumann', flux) meaning k u' = flux at that end (outward sign handled), or ('robin', alpha, g) meaning
    k u' + alpha u = g on the right / -k u' + alpha u = g on the left. order 2 adds a midpoint node per element.
    Returns (all node coordinates, nodal values)."""
    k = k or (lambda x: np.ones_like(x))
    c = c or (lambda x: np.zeros_like(x))
    v = np.asarray(nodes, float)
    ne = len(v) - 1
    if order == 1:
        X = v
        conn = [(e, e + 1) for e in range(ne)]
    else:
        X = np.empty(2 * ne + 1)
        X[0::2] = v
        X[1::2] = 0.5 * (v[:-1] + v[1:])
        conn = [(2 * e, 2 * e + 1, 2 * e + 2) for e in range(ne)]
    n = len(X)
    K = np.zeros((n, n))
    F = np.zeros(n)
    xi_q, w_q = _G3
    for e, dofs in enumerate(conn):
        a, b = v[e], v[e + 1]
        J = (b - a) / 2
        xq = (a + b) / 2 + J * xi_q
        N, dN = _shape(order, xi_q)
        dNx = dN / J
        kq, cq, fq = k(xq), c(xq), f(xq)
        Ke = (dNx * kq * w_q) @ dNx.T * J + (N * cq * w_q) @ N.T * J
        Fe = (N * fq * w_q).sum(axis=1) * J
        idx = np.array(dofs)
        K[np.ix_(idx, idx)] += Ke
        F[idx] += Fe
    for end, bc in ((0, bc_left), (n - 1, bc_right)):
        if bc[0] not in ("dirichlet", "neumann", "robin"):
            raise ValueError(f"Unknown 1-D FEM boundary condition {bc[0]!r}.")
        if bc[0] == "neumann":  # natural condition: the boundary term k u' n contributes the given flux
            F[end] += bc[1]
        elif bc[0] == "robin":  # k u' n + alpha u = g
            K[end, end] += bc[1]
            F[end] += bc[2]
    for end, bc in ((0, bc_left), (n - 1, bc_right)):
        if bc[0] == "dirichlet":
            F -= K[:, end] * bc[1]
            K[end, :] = 0.0
            K[:, end] = 0.0
            K[end, end] = 1.0
            F[end] = bc[1]
    return X, solve(K, F)


def errors_1d(nodes, X, U, exact, dexact, order: int = 1) -> dict:
    """L2 and H1-seminorm errors of the finite-element solution, by 5-point Gauss quadrature on each element."""
    xq5 = np.array([-0.9061798459386640, -0.5384693101056831, 0.0, 0.5384693101056831, 0.9061798459386640])
    wq5 = np.array([0.2369268850561891, 0.4786286704993665, 0.5688888888888889, 0.4786286704993665, 0.2369268850561891])
    v = np.asarray(nodes, float)
    l2 = h1 = 0.0
    for e in range(len(v) - 1):
        a, b = v[e], v[e + 1]
        J = (b - a) / 2
        xq = (a + b) / 2 + J * xq5
        N, dN = _shape(order, xq5)
        idx = [e, e + 1] if order == 1 else [2 * e, 2 * e + 1, 2 * e + 2]
        uh = N.T @ U[idx]
        duh = (dN / J).T @ U[idx]
        l2 += float(np.sum(wq5 * (uh - exact(xq)) ** 2) * J)
        h1 += float(np.sum(wq5 * (duh - dexact(xq)) ** 2) * J)
    return {"L2": np.sqrt(l2), "H1": np.sqrt(h1)}


# ------------------------------------------------------------------ beams
def beam(nodes, EI: float, q=None, point_loads=None, supports=None) -> dict:
    """Euler-Bernoulli beam: Hermite cubic elements with deflection w and rotation theta at each node, element
    stiffness EI/L^3 [[12, 6L, -12, 6L], ...], consistent loads for a distributed load q(x) (3-point Gauss), point
    loads {node: (force, moment)} and supports {node: 'clamped' | 'pinned'}. Nodal values are exact for polynomial
    loads."""
    x = np.asarray(nodes, float)
    n = len(x)
    K = np.zeros((2 * n, 2 * n))
    F = np.zeros(2 * n)
    xi_q, w_q = _G3
    for e in range(n - 1):
        L = x[e + 1] - x[e]
        ke = (
            EI
            / L**3
            * np.array(
                [
                    [12, 6 * L, -12, 6 * L],
                    [6 * L, 4 * L * L, -6 * L, 2 * L * L],
                    [-12, -6 * L, 12, -6 * L],
                    [6 * L, 2 * L * L, -6 * L, 4 * L * L],
                ]
            )
        )
        idx = [2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3]
        K[np.ix_(idx, idx)] += ke
        if q is not None:
            s = (xi_q + 1) / 2
            H = np.array(
                [1 - 3 * s**2 + 2 * s**3, L * (s - 2 * s**2 + s**3), 3 * s**2 - 2 * s**3, L * (-(s**2) + s**3)]
            )
            F[idx] += (H * q(x[e] + s * L) * w_q).sum(axis=1) * L / 2
    for node, (P, M) in (point_loads or {}).items():
        F[2 * node] += P
        F[2 * node + 1] += M
    fixed = []
    for node, kind in (supports or {}).items():
        fixed += [2 * node, 2 * node + 1] if kind == "clamped" else [2 * node]
    free = [i for i in range(2 * n) if i not in fixed]
    d = np.zeros(2 * n)
    d[free] = solve(K[np.ix_(free, free)], F[free])
    reactions = K @ d - F
    return {"x": x, "w": d[0::2], "theta": d[1::2], "reactions": {i: reactions[i] for i in fixed}}


def beam_modes(nodes, EI: float, rhoA: float, supports, n_modes: int = 3) -> dict:
    """Natural frequencies (rad/s) and mode shapes of an Euler-Bernoulli beam: Hermite cubic stiffness and
    consistent mass matrices (rhoA L/420 [[156, 22L, 54, -13L], ...]), constrained, then the generalised
    eigenproblem K v = omega^2 M v reduced with the Cholesky factor of M and solved by Jacobi's method."""
    from .eigen import jacobi_eigen
    from .linalg import back_substitution, cholesky, forward_substitution

    x = np.asarray(nodes, float)
    n = len(x)
    K = np.zeros((2 * n, 2 * n))
    M = np.zeros((2 * n, 2 * n))
    for e in range(n - 1):
        L = x[e + 1] - x[e]
        ke = (
            EI
            / L**3
            * np.array(
                [
                    [12, 6 * L, -12, 6 * L],
                    [6 * L, 4 * L * L, -6 * L, 2 * L * L],
                    [-12, -6 * L, 12, -6 * L],
                    [6 * L, 2 * L * L, -6 * L, 4 * L * L],
                ]
            )
        )
        me = (
            rhoA
            * L
            / 420
            * np.array(
                [
                    [156, 22 * L, 54, -13 * L],
                    [22 * L, 4 * L * L, 13 * L, -3 * L * L],
                    [54, 13 * L, 156, -22 * L],
                    [-13 * L, -3 * L * L, -22 * L, 4 * L * L],
                ]
            )
        )
        idx = [2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3]
        K[np.ix_(idx, idx)] += ke
        M[np.ix_(idx, idx)] += me
    fixed = []
    for node, kind in supports.items():
        fixed += [2 * node, 2 * node + 1] if kind == "clamped" else [2 * node]
    free = [i for i in range(2 * n) if i not in fixed]
    Kf, Mf = K[np.ix_(free, free)], M[np.ix_(free, free)]
    Lm = cholesky(Mf)
    Linv = np.column_stack([forward_substitution(Lm, e) for e in np.eye(len(free))])
    C = Linv @ Kf @ Linv.T
    e = jacobi_eigen(0.5 * (C + C.T))
    omega = np.sqrt(np.maximum(e["eigenvalues"][:n_modes], 0.0))
    shapes = np.zeros((2 * n, n_modes))
    for j in range(n_modes):
        shapes[free, j] = back_substitution(Lm.T, e["eigenvectors"][:, j])
    return {"omega": omega, "frequency_hz": omega / (2 * np.pi), "w_modes": shapes[0::2], "x": x}


# ------------------------------------------------------------------ trusses
def truss(nodes, bars, EA, supports, loads) -> dict:
    """Plane truss by the direct stiffness method: nodes (m, 2), bars as (i, j) pairs, axial stiffness EA (scalar
    or per bar), supports {node: (fix_x, fix_y)}, loads {node: (Fx, Fy)}. Returns displacements, bar forces
    (tension positive) and reactions."""
    P = np.asarray(nodes, float)
    m = len(P)
    EA = np.broadcast_to(np.asarray(EA, float), (len(bars),))
    K = np.zeros((2 * m, 2 * m))
    geo = []
    for (i, j), ea in zip(bars, EA):
        d = P[j] - P[i]
        L = np.hypot(*d)
        cth, sth = d / L
        tvec = np.array([-cth, -sth, cth, sth])
        idx = [2 * i, 2 * i + 1, 2 * j, 2 * j + 1]
        K[np.ix_(idx, idx)] += ea / L * np.outer(tvec, tvec)
        geo.append((idx, tvec, ea / L))
    F = np.zeros(2 * m)
    for node, (fx, fy) in loads.items():
        F[2 * node] += fx
        F[2 * node + 1] += fy
    fixed = [2 * node + k for node, fl in supports.items() for k in (0, 1) if fl[k]]
    free = [i for i in range(2 * m) if i not in fixed]
    u = np.zeros(2 * m)
    u[free] = solve(K[np.ix_(free, free)], F[free])
    forces = np.array([kk * tvec @ u[idx] for idx, tvec, kk in geo])
    R = K @ u - F
    return {"u": u.reshape(m, 2), "forces": forces, "reactions": {i: R[i] for i in fixed}}


# ------------------------------------------------------------------ 2-D linear triangles
def unit_square_mesh(n: int) -> tuple:
    """(n + 1)^2 nodes and 2 n^2 right-angled triangles on the unit square."""
    g = np.linspace(0, 1, n + 1)
    X, Y = np.meshgrid(g, g, indexing="ij")
    pts = np.column_stack([X.ravel(), Y.ravel()])
    tris = []
    for i in range(n):
        for j in range(n):
            a, b, c, d = i * (n + 1) + j, (i + 1) * (n + 1) + j, (i + 1) * (n + 1) + j + 1, i * (n + 1) + j + 1
            tris += [(a, b, c), (a, c, d)]
    return pts, np.array(tris)


def poisson_p1(points, triangles, f, g_boundary, boundary_nodes, kappa: float | object = 1.0) -> dict:
    """-div(kappa grad u) = f with u = g on the boundary nodes, linear triangles: element stiffness
    area * kappa_eff * B^T B with constant gradients (`kappa` may be a float or a spatial callable `kappa(x, y)`
    integrated by the 3-point edge-midpoint rule), load by the 3-point edge-midpoint rule (exact for quadratics),
    Dirichlet conditions by elimination, solved by (Jacobi-preconditioned) conjugate gradients."""
    P = np.asarray(points, float)
    n = len(P)
    K = np.zeros((n, n))
    F = np.zeros(n)
    kappa_fn = kappa if callable(kappa) else None
    for tri in triangles:
        xy = P[list(tri)]
        M = np.column_stack([np.ones(3), xy])
        area = 0.5 * abs(np.linalg.det(M))
        C = np.linalg.inv(M)  # columns: coefficients of the three barycentric shape functions
        B = C[1:, :]  # gradients (2 x 3)
        mids = 0.5 * (xy + np.roll(xy, -1, axis=0))
        if kappa_fn is not None:
            keff = float(np.mean(np.asarray(kappa_fn(mids[:, 0], mids[:, 1]), float)))
        else:
            keff = float(kappa)
        K[np.ix_(tri, tri)] += keff * area * B.T @ B
        fm = f(mids[:, 0], mids[:, 1])
        Nm = np.array([[0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5]])  # shape values at the edge midpoints
        F[list(tri)] += area / 3 * Nm.T @ fm
    bnd = np.asarray(boundary_nodes)
    ub = g_boundary(P[bnd, 0], P[bnd, 1])
    interior = np.setdiff1d(np.arange(n), bnd)
    U = np.zeros(n)
    U[bnd] = ub
    rhs = F[interior] - K[np.ix_(interior, bnd)] @ ub
    from .iterative import conjugate_gradient, jacobi_preconditioner

    Kii = K[np.ix_(interior, interior)]
    U[interior] = conjugate_gradient(Kii, rhs, M=jacobi_preconditioner(Kii), tol=1e-13).x
    return {"points": P, "u": U, "stiffness": K}


def errors_2d(points, triangles, U, exact, grad_exact=None) -> dict:
    """L2 error (and H1-seminorm error when `grad_exact(x, y) -> (ux, uy)` is supplied) of a P1 triangular FEM
    solution, integrated element-by-element with the 7-point degree-5 positive-weight Dunavant/Radon Gauss rule."""
    P = np.asarray(points, float)
    U = np.asarray(U, float)
    s15 = np.sqrt(15.0)
    b1, b2 = (6.0 - s15) / 21.0, (6.0 + s15) / 21.0
    a1, a2 = 1.0 - 2.0 * b1, 1.0 - 2.0 * b2
    w1, w2 = (155.0 - s15) / 1200.0, (155.0 + s15) / 1200.0
    bary = np.array(
        [
            [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            [a1, b1, b1],
            [b1, a1, b1],
            [b1, b1, a1],
            [a2, b2, b2],
            [b2, a2, b2],
            [b2, b2, a2],
        ]
    )
    weights = np.array([9.0 / 40.0, w1, w1, w1, w2, w2, w2])
    l2_sq = 0.0
    h1_sq = 0.0
    for tri in triangles:
        idx = list(tri)
        xy = P[idx]
        M = np.column_stack([np.ones(3), xy])
        area = 0.5 * abs(np.linalg.det(M))
        xq = bary @ xy[:, 0]
        yq = bary @ xy[:, 1]
        uh_q = bary @ U[idx]
        diff_u = uh_q - np.asarray(exact(xq, yq), float)
        l2_sq += area * float(weights @ (diff_u**2))
        if grad_exact is not None:
            B = np.linalg.inv(M)[1:, :]
            guh = B @ U[idx]
            gx_ex, gy_ex = grad_exact(xq, yq)
            err_g2 = (guh[0] - np.asarray(gx_ex, float)) ** 2 + (guh[1] - np.asarray(gy_ex, float)) ** 2
            h1_sq += area * float(weights @ err_g2)
    out = {"L2": float(np.sqrt(l2_sq))}
    if grad_exact is not None:
        out["H1"] = float(np.sqrt(h1_sq))
    return out
