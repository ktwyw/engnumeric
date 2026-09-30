import math

import numpy as np
import pytest

from engnumeric import bvp, fem, ode, pde
from engnumeric import optimize as opt


def test_ode_misc():
    assert ode.TABLEAUX["rk4"].explicit and not ode.TABLEAUX["radau5"].explicit
    r = ode.dopri45(lambda t, y: -y, (0, 1), [1.0], h0=0.1)
    assert r["event"] is None and r["accepted"] > 0
    r2 = ode.dopri45(lambda t, y: np.array([1.0]), (0, 1), [0.0], max_steps=1)
    assert r2["t"][-1] < 1.0
    s = ode.solve_fixed(lambda t, y: -y, (0, 1), [1.0], 0.1, ode.TABLEAUX["heun"])
    assert s["y"][-1, 0] == pytest.approx(math.exp(-1), rel=1e-2)
    s2 = ode.solve_fixed(lambda t, y: -y, (0, 1), [1.0], 0.1, "backward_euler")
    assert s2["y"][-1, 0] == pytest.approx(1 / 1.1**10)
    jac = lambda t, y: np.array([[-1.0]])  # noqa: E731
    assert ode.bdf(lambda t, y: -y, (0, 1), [1.0], 0.1, 2, jac=jac)["y"][-1, 0] == pytest.approx(math.exp(-1), rel=1e-2)
    assert ode.trapezoidal(lambda t, y: -y, (0, 1), [1.0], 0.1, jac=jac)["y"][-1, 0] == pytest.approx(
        math.exp(-1), rel=1e-3
    )
    assert ode.implicit_rk(lambda t, y: -y, (0, 1), [1.0], 0.5, "gauss4", jac=jac)["y"][-1, 0] == pytest.approx(
        math.exp(-1), rel=1e-3
    )
    assert ode.adams_pc(lambda t, y: -y, (0, 0.2), [1.0], 0.1)["y"].shape == (3, 1)
    v = ode.symplectic_euler(lambda q: -q, [1.0], [0.0], 0.01, 10)
    assert v["q"].shape == (11, 1)


def test_bvp_misc():
    D, x = bvp.cheb(0)
    assert D.shape == (1, 1) and x[0] == 1.0
    r = bvp.nonlinear_fd(lambda x, y, yp: 0 * y, 0.0, 1.0, 0.0, 1.0, 10, maxiter=1, tol=0.0)
    assert not r["converged"]
    sl = bvp.sturm_liouville(20, p=lambda x: np.ones_like(x), q=lambda x: np.zeros_like(x), w=lambda x: np.ones_like(x))
    assert sl["eigenvalues"][0] == pytest.approx(math.pi**2, rel=1e-2)


def test_pde_and_fem_misc():
    with pytest.raises(ValueError):
        pde.amplification("unknown")
    for s in ("lax-friedrichs", "ftcs-advection"):
        assert np.all(np.isfinite(pde.amplification(s, nu=0.5, theta=np.linspace(0, 3, 5))))
    u = np.sin(np.linspace(0, 2 * np.pi, 20, endpoint=False))
    assert np.allclose(pde.advect(u, -1.0, 1.0, 1.0, 1, "upwind"), np.roll(u, -1))
    assert pde.advect(u, 1.0, 1.0, 0.5, 2, "lax-friedrichs").shape == u.shape
    h = pde.heat_1d(np.zeros(11), 1.0, 1.0, 0.01, 10, 5, source=lambda x, t: np.ones_like(x))
    assert np.all(h["u"][1:-1] > 0)
    X, U = fem.solve_1d(
        np.linspace(0, 1, 5),
        f=lambda x: np.ones_like(x),
        c=lambda x: np.ones_like(x),
        bc_left=("neumann", 0.0),
        bc_right=("dirichlet", 0.0),
    )
    assert U[0] > 0
    b = fem.beam(np.linspace(0, 1, 3), 1.0, point_loads={1: (0.0, 1.0)}, supports={0: "pinned", 2: "pinned"})
    assert abs(b["w"][1]) < 1e-12


def test_optimize_misc():
    assert not opt.newton(opt.rosenbrock, [-1.2, 1.0], opt.rosenbrock_grad, opt.rosenbrock_hess, maxiter=2).converged
    assert opt.newton(
        lambda x: -(x[0] ** 2) + x[0] ** 4,
        [0.1],
        lambda x: np.array([-2 * x[0] + 4 * x[0] ** 3]),
        lambda x: np.array([[-2 + 12 * x[0] ** 2]]),
    ).converged
    assert not opt.trust_region(
        opt.rosenbrock, [-1.2, 1.0], opt.rosenbrock_grad, opt.rosenbrock_hess, maxiter=2
    ).converged
    tr = opt.trust_region(
        lambda x: -(x[0] ** 2) + x[0] ** 4 + x[1] ** 2,
        [0.1, 1.0],
        lambda x: np.array([-2 * x[0] + 4 * x[0] ** 3, 2 * x[1]]),
        lambda x: np.diag([-2 + 12 * x[0] ** 2, 2.0]),
    )
    assert tr.converged and abs(abs(tr.x[0]) - 1 / math.sqrt(2)) < 1e-6
    for fn in (opt.bfgs, opt.lbfgs, opt.nonlinear_cg):
        assert not fn(opt.rosenbrock, [-1.2, 1.0], opt.rosenbrock_grad, maxiter=2).converged
    assert not opt.steepest_descent(opt.rosenbrock, [-1.2, 1.0], maxiter=2).converged
    assert not opt.nelder_mead(opt.rosenbrock, [-1.2, 1.0], maxiter=3).converged
    assert opt.bfgs(lambda x: (x[0] - 3) ** 2, [0.0]).x[0] == pytest.approx(3.0, abs=1e-6)
    assert np.allclose(opt.grad_fd(opt.rosenbrock, [0.5, 0.5]), opt.rosenbrock_grad([0.5, 0.5]), atol=1e-5)
    res = lambda p: np.array([p[0] - 1.0, p[1] - 2.0])  # noqa: E731
    J = lambda p: np.eye(2)  # noqa: E731
    assert not opt.gauss_newton(res, [0.0, 0.0], J, maxiter=0).converged
    assert not opt.levenberg_marquardt(res, [0.0, 0.0], J, maxiter=1, tol=0).converged
    assert not opt.brent_minimize(lambda x: (x - 1) ** 2, 0, 3, maxiter=1).converged
    r = opt.linprog_ip([1.0, 1.0], [[1.0, 1.0]], [1.0], maxiter=1)
    assert r["status"] == "maximum iterations"
    sq = opt.sqp_equality(
        lambda x: x[0] ** 2,
        lambda x: 2 * x,
        lambda x, lam: 2 * np.eye(1),
        lambda x: np.array([x[0] - 1]),
        lambda x: np.array([[1.0]]),
        [0.0],
        maxiter=1,
        tol=0,
    )
    assert sq["iterations"] == 1
    assert (
        opt.kkt_residual(
            lambda x: np.array([0.0]), [0.0], ineq=[lambda x: -1.0], ineq_grads=[lambda x: np.array([0.0])], nu=[0.0]
        )
        == 0.0
    )
