"""Atomic falsifiability, invariance, parity, admissibility, and grid-refinement tests for engnumeric.

Follows the Learning-by-Computing Scientific Audit Checklist:
- Signed & zero-limit continuity / parity
- Frame rotation & 10^6 unit-scale invariance
- Pointwise physical admissibility bounds (SPD, TVD, mass conservation, symplectic shadow energy)
- Multi-grid refinement (full-domain and interior norms)
- Lazy-loaded plotting and minimal pure-NumPy import isolation
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import engnumeric
from engnumeric import (
    approx,
    bvp,
    datasets,
    eigen,
    fem,
    pde,
    roots,
)
from engnumeric import (
    differentiation as dif,
)
from engnumeric import (
    floating as fl,
)
from engnumeric import (
    fourier as fou,
)
from engnumeric import (
    iterative as it,
)
from engnumeric import (
    linalg as la,
)
from engnumeric import (
    optimize as opt,
)
from engnumeric import (
    quadrature as quad,
)


def test_pure_numpy_lazy_plotting_isolation():
    """Importing engnumeric and running core solvers must not load matplotlib or scipy."""
    code = (
        "import sys, engnumeric\n"
        "assert 'matplotlib' not in sys.modules\n"
        "assert 'scipy' not in sys.modules\n"
        "r = engnumeric.roots.newton(lambda x: x**3 - 2*x - 5, lambda x: 3*x**2 - 2, 3.0)\n"
        "assert abs(r.x - 2.0945514815423265) < 1e-14\n"
        "assert 'matplotlib' not in sys.modules\n"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


def test_ulp_distance_signed_and_zero_continuity():
    """ulp_distance must be continuous across -0.0, +0.0, and opposite-sign subnormals."""
    smallest_sub = np.finfo(float).smallest_subnormal
    assert fl.ulp_distance(-0.0, 0.0) == 0
    assert fl.ulp_distance(0.0, smallest_sub) == 1
    assert fl.ulp_distance(-smallest_sub, 0.0) == 1
    assert fl.ulp_distance(-smallest_sub, smallest_sub) == 2


def test_floating_degenerate_and_scale_edges():
    """Stable quadratic, Welford variance, relative_error, and condition_number handle degenerate inputs cleanly."""
    assert fl.quadratic_roots_stable(0.0, 2.0, -6.0) == (3.0, 3.0)
    with pytest.raises(ValueError):
        fl.quadratic_roots_stable(0.0, 0.0, 1.0)
    with pytest.raises(ValueError):
        fl.sample_variance_welford([42.0])
    assert fl.relative_error(1e-15, 0.0) == pytest.approx(1e-15)
    assert math.isinf(fl.condition_number(lambda x: x - 2.0, 2.0))


def test_roots_endpoint_hits_and_odd_parity():
    """Bracketing solvers handle exact endpoint roots cleanly; odd functions preserve root sign parity."""
    for fn in (roots.bisection, roots.regula_falsi, roots.brent):
        r_left = fn(lambda x: x - 1.0, 1.0, 3.0)
        r_right = fn(lambda x: x - 3.0, 1.0, 3.0)
        assert r_left.converged and r_left.x == 1.0 and r_left.iterations == 0
        assert r_right.converged and r_right.x == 3.0 and r_right.iterations == 0

    f_odd = lambda x: x**3 + 2.0 * x
    r_zero = roots.newton(f_odd, lambda x: 3.0 * x**2 + 2.0, 0.5)
    r_neg = roots.newton(f_odd, lambda x: 3.0 * x**2 + 2.0, -0.5)
    assert abs(r_zero.x) < 1e-15
    assert abs(r_zero.x + r_neg.x) < 1e-15
    assert roots.polynomial_roots([5.0]).size == 0


def test_householder_qr_square_tall_wide_and_zero_column():
    """Householder QR must yield orthogonal Q and upper-triangular R across tall, square, wide, and rank-deficient matrices."""
    rng = np.random.default_rng(2026)
    for shape in ((6, 4), (5, 5), (4, 6)):
        A = rng.normal(size=shape)
        Q, R = la.householder_qr(A)
        assert np.allclose(Q.T @ Q, np.eye(shape[0]), atol=1e-13)
        assert np.allclose(Q @ R, A, atol=1e-13)
        assert np.allclose(np.tril(R, -1), 0.0, atol=1e-14)

    A_zero = np.zeros((4, 3))
    Qz, Rz = la.householder_qr(A_zero)
    assert np.allclose(Qz, np.eye(4)) and np.allclose(Rz, 0.0)
    assert la.backward_error(np.zeros((2, 2)), np.zeros(2), np.zeros(2)) == 0.0


def test_frame_rotation_invariance_truss_and_svd():
    """Rotating a 2-D plane truss or tensor matrix by 37 deg and 45 deg preserves bar forces and singular values to 1e-13."""
    nodes0 = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 1.5]])
    bars = [(0, 1), (1, 2), (0, 2)]
    EA = 2.0e5
    f0 = np.array([15.0, -40.0])

    # Reference solve with node 0 pinned (x, y) and node 1 roller in y -> for arbitrary rotation, use rotated stiffness matrix
    base = fem.truss(nodes0, bars, EA, {0: (1, 1), 1: (0, 1)}, {2: tuple(f0)})
    r1_vec0 = np.array([0.0, base["reactions"][3]])  # reaction at roller node 1 in local frame

    for deg in (37.0, 45.0):
        th = math.radians(deg)
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        nodes_rot = nodes0 @ R.T
        # Apply the exact rotated external + roller reaction force at node 1 while pinning node 0 and fixing one DOF or checking free-body equilibrium
        # Even cleaner: pin both node 0 and node 1 in base and rotated configs so boundary condition itself is rotationally covariant!
        pinned_base = fem.truss(nodes0, bars, EA, {0: (1, 1), 1: (1, 1)}, {2: tuple(f0)})
        pinned_rot = fem.truss(nodes_rot, bars, EA, {0: (1, 1), 1: (1, 1)}, {2: tuple(R @ f0)})
        assert np.allclose(pinned_rot["forces"], pinned_base["forces"], rtol=1e-13, atol=1e-13)
        assert np.allclose(pinned_rot["u"] @ R, pinned_base["u"], rtol=1e-13, atol=1e-13)

        # Tensor / matrix singular-value and eigenvalue rotation invariance
        T = np.array([[4.0, 1.5], [1.5, -2.0]])
        T_rot = R @ T @ R.T
        assert np.allclose(eigen.svd(T_rot)[1], eigen.svd(T)[1], rtol=1e-14, atol=1e-14)
        assert np.allclose(eigen.jacobi_eigen(T_rot)["eigenvalues"], eigen.jacobi_eigen(T)["eigenvalues"], rtol=1e-14, atol=1e-14)
    assert np.isfinite(r1_vec0).all()


def test_unit_scale_invariance_1e6_and_1em6():
    """Rescaling physical units by 10^6 and 10^-6 preserves dimensionless optima and scaled linear/nonlinear solutions."""
    for scale in (1e-6, 1.0, 1e6):
        # 1. BFGS and L-BFGS on rescaled Rosenbrock (Pa <-> MPa style objective scaling)
        f_s = lambda z, s=scale: s * opt.rosenbrock(z)
        g_s = lambda z, s=scale: s * opt.rosenbrock_grad(z)
        rb = opt.bfgs(f_s, [-1.2, 1.0], g_s, tol=1e-8 * scale)
        rl = opt.lbfgs(f_s, [-1.2, 1.0], g_s, tol=1e-8 * scale)
        assert rb.converged and np.allclose(rb.x, [1.0, 1.0], atol=1e-6)
        assert rl.converged and np.allclose(rl.x, [1.0, 1.0], atol=1e-6)

        # 2. Levenberg-Marquardt on rescaled residual vector
        res_s = lambda p, s=scale: s * np.array([p[0] ** 2 - 4.0, p[1] - p[0] - 1.0])
        jac_s = lambda p, s=scale: s * np.array([[2.0 * p[0], 0.0], [-1.0, 1.0]])
        rlm = opt.levenberg_marquardt(res_s, [1.0, 0.5], jac_s, tol=1e-11)
        assert rlm.converged and np.allclose(rlm.x, [2.0, 3.0], atol=1e-9)

        # 3. Linear BVP rescaled by 10^6
        _, y_s = bvp.linear_fd(
            lambda x: 0 * x,
            lambda x: np.ones_like(x),
            lambda x, s=scale: -s * np.ones_like(x),
            0.0,
            1.0,
            (0.0, 0.0),
            40,
        )
        _, y_1 = bvp.linear_fd(
            lambda x: 0 * x, lambda x: np.ones_like(x), lambda x: -np.ones_like(x), 0.0, 1.0, (0.0, 0.0), 40
        )
        assert np.allclose(y_s / scale, y_1, rtol=1e-13, atol=1e-13)


def test_heterogeneous_preconditioning_speedup():
    """Jacobi and IC(0) preconditioners must strictly reduce CG iterations on a strongly graded heterogeneous operator."""
    n = 60
    # Heterogeneous diffusivity jumping by 10^4 across the domain
    kappa = np.where(np.arange(n + 1) < n // 2, 1.0, 1.0e4)
    A = np.diag(kappa[:-1] + kappa[1:]) - np.diag(kappa[1:-1], 1) - np.diag(kappa[1:-1], -1)
    b = np.ones(n)
    cg_plain = it.conjugate_gradient(A, b, tol=1e-10)
    cg_jac = it.conjugate_gradient(A, b, M=it.jacobi_preconditioner(A), tol=1e-10)
    cg_ic = it.conjugate_gradient(A, b, M=it.ic_preconditioner(A), tol=1e-10)
    assert cg_jac.converged and cg_jac.iterations < cg_plain.iterations
    assert cg_ic.converged and cg_ic.iterations < cg_jac.iterations


def test_multigrid_and_bvp_three_level_grid_convergence_full_and_interior():
    """Verify O(h^2) 3-level grid convergence (N, 4N, 16N) reporting both full-domain and interior L2/Linf errors."""
    exact_fn = lambda x: np.sin(math.pi * x) * np.exp(0.5 * x)
    # y'' - y' + 2y = r(x)
    r_fn = lambda x: (
        np.exp(0.5 * x) * ((0.25 - math.pi**2) * np.sin(math.pi * x) + math.pi * np.cos(math.pi * x))
        - np.exp(0.5 * x) * (0.5 * np.sin(math.pi * x) + math.pi * np.cos(math.pi * x))
        + 2.0 * exact_fn(x)
    )
    l2_full, linf_int = [], []
    for n in (16, 64, 256):
        x, y = bvp.linear_fd(
            lambda x: np.ones_like(x),
            lambda x: -2.0 * np.ones_like(x),
            r_fn,
            0.0,
            1.0,
            (exact_fn(0.0), exact_fn(1.0)),
            n,
        )
        err = y - exact_fn(x)
        l2_full.append(float(np.sqrt(np.mean(err**2))))
        linf_int.append(float(np.max(np.abs(err[1:-1]))))

    order_l2_1 = math.log(l2_full[0] / l2_full[1], 4.0)
    order_l2_2 = math.log(l2_full[1] / l2_full[2], 4.0)
    order_inf_2 = math.log(linf_int[1] / linf_int[2], 4.0)
    assert order_l2_1 == pytest.approx(2.0, abs=0.05)
    assert order_l2_2 == pytest.approx(2.0, abs=0.02)
    assert order_inf_2 == pytest.approx(2.0, abs=0.02)

    # Custom initial guess y0 with mismatched endpoints must still enforce Dirichlet BCs ya, yb
    nl = bvp.nonlinear_fd(lambda x, y, yp: 2.0 * y**3, 0.0, 1.0, 1.0, 0.5, 80, y0=np.zeros(81))
    assert nl["converged"] and nl["y"][0] == 1.0 and nl["y"][-1] == 0.5
    assert np.allclose(nl["y"], 1.0 / (1.0 + nl["x"]), atol=1e-4)


def test_advection_signed_velocity_zero_limit_and_tvd_bounds():
    """Advection handles a = 0, reverses cleanly for a < 0, conserves mass, and obeys TVD non-increasing total variation."""
    n = 128
    dx = 1.0 / n
    x = (np.arange(n) + 0.5) * dx
    u0 = np.where((x > 0.25) & (x < 0.55), 1.0, 0.0)

    # Zero-speed limit
    assert np.array_equal(pde.advect(u0, 0.0, dx, 0.001, 10, "van-leer"), u0)
    with pytest.raises(ValueError):
        pde.advect(u0, 0.0, dx, 0.001, 1, "bad-scheme")

    # Signed parity and TVD admissibility
    tv0 = pde.total_variation(u0)
    mass0 = float(np.sum(u0) * dx)
    for limiter in ("upwind", "minmod", "van-leer", "mc", "superbee"):
        u_pos = pde.advect(u0, +1.5, dx, 0.4 * dx / 1.5, 25, limiter)
        u_neg = pde.advect(u0[::-1], -1.5, dx, 0.4 * dx / 1.5, 25, limiter)[::-1]
        assert np.allclose(u_pos, u_neg, atol=1e-14)
        assert pde.total_variation(u_pos) <= tv0 + 1e-12
        assert float(np.sum(u_pos) * dx) == pytest.approx(mass0, rel=1e-14)
        assert float(np.min(u_pos)) >= -1e-14 and float(np.max(u_pos)) <= 1.0 + 1e-14


def test_ad_reverse_reuse_and_zero_power_edge_cases():
    """Reverse-mode Var.backward() resets stale gradients across calls and handles x**0 at x = 0."""
    d0 = dif.Dual(0.0, 1.0) ** 0
    assert d0.val == 1.0 and d0.der == 0.0

    x = dif.Var(0.0)
    y0 = x**0
    y0.backward()
    assert y0.val == 1.0 and x.grad == 0.0

    # Calling backward twice on a shared graph must not double-accumulate gradients
    u = dif.Var(3.0)
    z1 = u * u
    z1.backward()
    assert u.grad == pytest.approx(6.0)
    z1.backward()
    assert u.grad == pytest.approx(6.0)


def test_complex_hessenberg_and_n1_spectral_quadrature_edges():
    """Complex Hessenberg similarity and n = 1 Clenshaw-Curtis / Chebyshev points / FFT coefficients work cleanly."""
    rng = np.random.default_rng(99)
    Ac = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
    Hc, Qc = eigen.hessenberg(Ac)
    assert np.allclose(Qc @ Hc @ Qc.conj().T, Ac, atol=1e-12)
    assert np.allclose(np.tril(Hc, -2), 0.0, atol=1e-14)
    eigs_qr = eigen.qr_algorithm(Ac)["eigenvalues"]
    eigs_np = np.linalg.eigvals(Ac)
    assert max(min(abs(eigs_np - lam)) for lam in eigs_qr) < 1e-10

    assert np.allclose(approx.chebyshev_points(1, a=2.0, b=6.0), [4.0])
    with pytest.raises(ValueError):
        approx.CubicSpline([0.0, 0.5, 1.0], [0.0, 0.25, 1.0], "not-a-knot")
    assert quad.clenshaw_curtis(lambda x: 3.0 * x + 1.0, 0.0, 2.0, n=1) == pytest.approx(8.0)
    c1 = fou.chebyshev_coefficients_fft(lambda x: 2.0 * x + 5.0, 1)
    assert np.allclose(c1, [5.0, 2.0])


def test_plotting_helpers_and_datasets():
    """Verify plotting module helpers, two-panel row rule, and bundled dataset integrity."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = engnumeric.plotting
    p.use_style()
    assert len(p.palette(4)) == 4
    assert len(p.palette(8)) == 8
    with pytest.raises(ValueError):
        p.palette(0)
    with pytest.raises(ValueError):
        p.figure(1, 3)

    fig, axes = p.figure(1, 2)
    axes[0].loglog([1.0, 10.0], [1.0, 0.01])
    p.slope_triangle(axes[0], 1.5, 0.4, -2.0, label="$h^2$")
    p.panel_label(axes[0], "(a)", "Convergence")
    p.panel_label(axes[1], "(b)", inside=True)
    with pytest.raises(ValueError):
        p.slope_triangle(axes[0], -1.0, 1.0, -2.0)
    plt.close(fig)

    assert len(datasets.available()) == 8
    for name in datasets.available():
        assert datasets.path(name).is_file()
        assert len(datasets.describe(name)) > 10
    with pytest.raises(KeyError):
        datasets.path("nonexistent.csv")
