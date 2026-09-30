import math

import numpy as np
import pytest

from engnumeric import approx, eigen, iterative, linalg, quadrature
from engnumeric import differentiation as d


def test_iterative():
    A = linalg.poisson1d(8)
    b = np.ones(8)
    with pytest.raises(ValueError):
        iterative.iteration_matrix(A, "chebyshev")
    assert iterative.jacobi(A, b, maxiter=3).message == "maximum iterations"
    bad = np.array([[1.0, 3.0], [3.0, 1.0]])
    assert iterative.jacobi(bad, np.ones(2), maxiter=5000).message == "diverged"
    assert not iterative.conjugate_gradient(A, b, maxiter=2).converged
    assert iterative.conjugate_gradient(lambda v: A @ v, b).converged  # matrix-free
    assert iterative.conjugate_gradient(A, b, M=iterative.jacobi_preconditioner(A)).converged
    assert iterative.gmres(A, np.zeros(8)).iterations == 0
    assert not iterative.gmres(A, b, restart=2, maxiter=3).converged
    assert not iterative.bicgstab(A, b, maxiter=1).converged
    assert iterative.bicgstab(np.eye(3), np.zeros(3)).message == "breakdown"
    assert not iterative.multigrid(np.ones(7), 1 / 8, maxiter=1, tol=1e-30).converged


def test_eigen():
    A = np.diag([3.0, 1.0])
    assert not eigen.power_iteration(np.array([[0.0, 1.0], [1.0, 0.0]]), [1.0, 0.0], maxiter=5).converged
    assert not eigen.inverse_iteration(np.diag([1.0, 1.0001]), 0.0, [1.0, 1.0], maxiter=2).converged
    assert eigen.rayleigh_quotient_iteration(A, [1.0, 0.0]).message == "shift is an exact eigenvalue"
    assert not eigen.rayleigh_quotient_iteration(np.diag([1.0, 2.0, 3.0]), [1.0, 1.0, 1.0], maxiter=1, tol=0).converged
    assert np.allclose(
        sorted(eigen.qr_algorithm(np.array([[1.0, 2.0], [0.0, 3.0]], complex))["eigenvalues"].real), [1, 3]
    )
    with pytest.raises(RuntimeError):
        eigen.qr_algorithm(np.array([[0.0, 1.0], [-1.0, 0.0]]), shift="none", maxiter=3)
    assert eigen.cond2(np.array([[1.0, 0.0], [0.0, 0.0]])) == np.inf
    H, Q = eigen.hessenberg(np.eye(3))
    assert np.allclose(H, np.eye(3))


def test_approx():
    with pytest.raises(ValueError):
        approx.CubicSpline([0.0, 0.0, 1.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        approx.CubicSpline([0.0, 1.0, 2.0], [0.0, 1.0, 2.0], "periodic")
    with pytest.raises(ValueError):
        approx.CubicSpline([0.0, 1.0, 2.0], [0.0, 1.0, 0.0], "quintic")
    s = approx.CubicSpline([0.0, 1.0], [0.0, 1.0])
    assert s(0.5) == pytest.approx(0.5) and s(0.5, 2) == 0.0
    with pytest.raises(ValueError):
        s(0.5, 3)
    assert approx.chebyshev_points(3, kind=1)[1] == pytest.approx(0.0, abs=1e-15)
    kn = approx.clamped_knots([0.0, 0.5, 1.0], 3)
    c = approx.bspline_lsq(np.linspace(0, 1, 30), np.linspace(0, 1, 30), kn)
    assert np.allclose(approx.bspline(kn, c, 3)(np.array([0.3])), 0.3)
    assert approx.pchip([0.0, 1.0], [0.0, 2.0])(0.5) == pytest.approx(1.0)
    assert approx.pchip([0.0, 1.0, 2.0], [0.0, 1.0, 0.0])(1.0) == pytest.approx(1.0)
    r = approx.remez(np.abs, 2, maxiter=2)
    assert r["iterations"] <= 2
    f1 = approx.rbf(np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 4.0]), "gaussian")
    assert f1(np.array([[1.0]]))[0] == pytest.approx(1.0)


def test_quadrature_and_differentiation():
    with pytest.raises(ValueError):
        quadrature.composite(math.sin, 0, 1, 3)
    with pytest.raises(ValueError):
        quadrature.composite(math.sin, 0, 1, 4, "boole")
    with pytest.raises(ValueError):
        quadrature.gauss(3, "jacobi")
    assert quadrature.composite(lambda x: 2 * x, 0, 1, 4, "midpoint") == pytest.approx(1.0)
    assert quadrature.gauss(1, "chebyshev")[1][0] == pytest.approx(math.pi)
    assert quadrature.adaptive(np.sqrt, 0, 1, tol=1e-14, max_intervals=4)["converged"] is False  # endpoint singularity
    assert quadrature.tanh_sinh(lambda x: 1.0, 0, 1, max_levels=1)["levels"] == 1
    with pytest.raises(ValueError):
        d.finite_difference(math.sin, 0.0, 0.1, "sideways")
    assert d.finite_difference(math.exp, 0.0, 1e-4, "backward") == pytest.approx(1.0, rel=1e-3)
    assert d.finite_difference(math.exp, 0.0, 1e-3, m=2) == pytest.approx(1.0, rel=1e-4)
    x = d.Dual(2.0, 1.0)
    for expr, val, der in (
        (1 - x, -1.0, -1.0),
        (1 / x, 0.5, -0.25),
        (-x, -2.0, -1.0),
        (x**x, 4.0, 4 * (math.log(2) + 1)),
        (2**x, 4.0, 4 * math.log(2)),
    ):
        assert expr.val == pytest.approx(val) and expr.der == pytest.approx(der)
    assert "Dual" in repr(x)
    assert d.derivative(lambda t: d.tan(t) + d.tanh(t) + d.arctan(t) + d.log(t), 1.0) == pytest.approx(
        1 / math.cos(1) ** 2 + 1 - math.tanh(1) ** 2 + 0.5 + 1
    )
    v, g = d.gradient_reverse(
        lambda v: v[0] / v[1] - 3 * v[0] + (1 - v[1]) + v[0] ** v[1] + 2 / v[0] + d.sqrt(v[1]) + (-v[0]), [2.0, 3.0]
    )
    assert g[0] == pytest.approx(1 / 3 - 3 + 3 * 4 - 0.5 - 1) and g[1] == pytest.approx(
        -2 / 9 - 1 + 8 * math.log(2) + 0.5 / math.sqrt(3)
    )
    assert np.allclose(d.exp(np.array([0.0, 1.0])), [1.0, math.e])
    assert math.isnan(d.richardson_derivative(math.sin, 0.0, levels=1)["error_estimate"])
