"""Verification of the 400 checks in docs/validate.py, the 24-entry methods atlas, and API validation guards."""

from __future__ import annotations

import runpy
from pathlib import Path

import numpy as np
import pytest

import engnumeric
from engnumeric import datasets, eigen, fem, iterative, linalg, pde, roots
from engnumeric import optimize as opt

ROOT = Path(__file__).resolve().parents[1]


def test_version_and_methods_atlas_integrity() -> None:
    assert engnumeric.__version__ == "1.2.0"
    entries = datasets.atlas()
    assert len(entries) == 24
    assert [item["id"] for item in entries] == list(range(1, 25))
    assert {item["part"] for item in entries} == {"I", "II", "III", "IV", "V", "VI"}
    for item in entries:
        mod_name, fn_name = item["module_fn"].split(".")
        mod = getattr(engnumeric, mod_name)
        assert callable(getattr(mod, fn_name)), f"Missing callable {item['module_fn']}"
        assert 0 <= int(item["chapter"]) <= 17


def test_option_validation_guards() -> None:
    with pytest.raises(ValueError, match="pivoting"):
        linalg.lu(np.eye(3), pivoting="rook")
    with pytest.raises(ValueError, match="QR shift"):
        eigen.qr_algorithm(np.eye(3), shift="rayleigh")
    with pytest.raises(ValueError, match="polynomial root"):
        roots.polynomial_roots([1.0, 0.0, -1.0], method="aberth")
    with pytest.raises(ValueError, match="FEM order"):
        fem.solve_1d(np.linspace(0.0, 1.0, 5), f=lambda x: x, order=3)
    with pytest.raises(ValueError, match="boundary condition"):
        fem.solve_1d(np.linspace(0.0, 1.0, 5), f=lambda x: x, bc_left=("periodic", 0.0))
    with pytest.raises(ValueError, match="advection scheme"):
        pde.advect(np.ones(8), 1.0, 0.1, 0.05, 2, scheme="weno5")
    with pytest.raises(ValueError, match="elliptic solver"):
        pde.laplace_2d(lambda x, y: 0.0 * x, 7, method="adi")
    with pytest.raises(ValueError, match="Burgers boundary"):
        pde.burgers(np.ones(8), 0.1, 0.02, 2, boundary="reflecting")
    with pytest.raises(ValueError, match="nonlinear CG"):
        opt.nonlinear_cg(lambda z: float(z @ z), [1.0, 2.0], variant="HZ")
    assert np.allclose(
        iterative.iteration_matrix(linalg.poisson1d(5), "gauss_seidel"),
        iterative.iteration_matrix(linalg.poisson1d(5), "gauss-seidel"),
    )


def test_all_400_stratified_validation_checks_pass() -> None:
    ns = runpy.run_path(str(ROOT / "docs" / "validate.py"))
    results = ns["RESULTS"]
    assert len(results) == 400
    failed = [(r[0], r[1], r[3], r[4]) for r in results if not r[5]]
    assert not failed, f"Failed validation checks: {failed}"
    val_md = (ROOT / "docs" / "VALIDATION.md").read_text(encoding="utf-8")
    assert "**400 / 400 automated verification checks pass across 15 domains.**" in val_md
