import math

import numpy as np
import pytest

from engnumeric import floating as fl
from engnumeric import linalg as la
from engnumeric import roots


def test_floating():
    assert fl.decompose(0.0)["kind"] == "zero" and fl.decompose(float("inf"))["kind"] == "inf"
    assert fl.decompose(float("nan"))["kind"] == "nan" and math.isnan(fl.ulp(float("inf")))
    assert fl.ulp_distance(-1.0, -1.0) == 0 and fl.ulp_distance(1.0, 1.0 + 4 * np.finfo(float).eps) == 4
    assert fl.exact_value(0.5) == 0.5
    with pytest.raises(ValueError):
        fl.quadratic_roots_stable(1.0, 0.0, 1.0)
    assert fl.quadratic_roots_stable(1.0, 0.0, 0.0) == (0.0, 0.0)
    assert fl.log_sum_exp([-np.inf, -np.inf]) == -np.inf
    assert fl.significant_digits(1.0, 1.0) == math.inf and fl.significant_digits(1.001, 1.0) == pytest.approx(
        3.0, abs=0.01
    )
    assert fl.observed_order([1.0, 0.1]).size == 0
    assert fl.condition_number(lambda x: x**3, 2.0) == pytest.approx(3.0, rel=1e-6)


def test_roots_edge_cases():
    with pytest.raises(ValueError):
        roots.bisection(lambda x: x * x + 1, -1.0, 1.0)
    assert not roots.bisection(lambda x: x - 0.3, 0.0, 1.0, tol=1e-30, maxiter=5).converged
    assert roots.newton(lambda x: x * x, lambda x: 0.0, 0.0).message == "zero derivative"
    assert roots.secant(lambda x: 1.0, 0.0, 1.0).message == "zero slope"
    assert roots.steffensen(lambda x: x - 2.0, 2.0).x == 2.0
    assert not roots.fixed_point(lambda x: 2 * x + 1, 1.0, maxiter=10).converged
    z = roots.newton(lambda z: z * z + 1, lambda z: 2 * z, 1 + 1j).x
    assert abs(z - 1j) < 1e-12
    assert np.allclose(sorted(roots.polynomial_roots([1, -3, 2]).real), [1, 2])
    assert roots.laguerre([1.0, -2.0], 0.0).x == pytest.approx(2.0)
    assert roots.regula_falsi(lambda x: x - 0.5, 0.0, 1.0).x == 0.5
    assert "converged" in repr(roots.brent(lambda x: x - 0.25, 0.0, 1.0))
    r = roots.homotopy(lambda x: np.array([x[0] ** 2 + 1]), [1.0], steps=4)
    assert not r.converged and "did not" in r.message


def test_linalg_edge_cases():
    A = np.array([[4.0, 3.0], [6.0, 3.0]])
    assert la.det(A) == pytest.approx(-6.0)
    assert la.det(np.array([[0.0, 1.0], [1.0, 0.0]])) == pytest.approx(-1.0)
    assert la.lu(np.zeros((2, 2)))["growth"] == 1.0
    sing = la.lu(np.array([[1.0, 2.0], [2.0, 4.0]]))
    assert sing["U"][1, 1] == 0.0
    assert la.cond(A, np.inf) == pytest.approx(np.linalg.cond(A, np.inf))
    assert la.condest(np.array([[2.0]])) == pytest.approx(1.0)
    r = la.iterative_refinement(A, np.array([1.0, 2.0]), iterations=1, extended=False)
    assert np.allclose(A @ r["x"], [1.0, 2.0])
    assert la.lstsq_qr(A, np.array([1.0, 2.0]))["residual_norm"] == 0.0
    Q, R = la.householder_qr(np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]))
    assert np.allclose(Q @ R, [[1, 0], [0, 1], [0, 0]])
    Qg, Rg = la.givens_qr(np.eye(3))
    assert np.allclose(Qg @ Rg, np.eye(3))


def test_package_exposes_every_module():
    import pkgutil

    import engnumeric

    modules = sorted(
        m.name for m in pkgutil.iter_modules(engnumeric.__path__) if not m.name.startswith("_") and m.name != "data"
    )
    assert all(hasattr(engnumeric, m) for m in modules), [m for m in modules if not hasattr(engnumeric, m)]
    assert set(modules) <= set(engnumeric.__all__)
