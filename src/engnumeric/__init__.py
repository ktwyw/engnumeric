"""engnumeric: Numerical Methods in Engineering from Scratch in Pure NumPy.

Modules
-------
floating         IEEE 754 doubles, machine epsilon, ULPs, compensated summation, stable formulas, convergence order
roots            bracketing and open methods, acceleration, polynomial roots, Newton/Broyden/homotopy for systems
linalg           triangular solves, LU pivoting, Cholesky, LDL^T, banded, conditioning, iterative refinement, QR
iterative        Jacobi, Gauss-Seidel, SOR, preconditioned CG, right-preconditioned GMRES/BiCGSTAB, multigrid & FMG
eigen            power/inverse/Rayleigh iteration, Hessenberg, shifted QR algorithm, Jacobi, SVD, pseudoinverse, PCA
approx           divided differences, barycentric and Chebyshev interpolation, splines, B-splines, PCHIP, Remez, RBF
quadrature       Newton-Cotes, Romberg, Golub-Welsch Gauss, Gauss-Kronrod adaptive, Clenshaw-Curtis, tanh-sinh, QMC
differentiation  finite-difference weights, optimal steps, Richardson, complex step, forward and reverse-mode AD
fourier          DFT, radix-2 and Bluestein FFTs, windows and leakage, aliasing, fast convolution, spectral derivatives
ode              Butcher tableaux, Dormand-Prince with events, Adams, BDF1-6, adaptive Radau IIA, symplectic Verlet
bvp              finite differences (linear, Robin, nonlinear), shooting, Sturm-Liouville, Chebyshev collocation
pde              heat (theta method), von Neumann analysis, flux-limited advection, wave, ADI, Laplace, Burgers
fem              1-D linear/quadratic elements, beams and beam modes, trusses, 2-D linear triangles for Poisson
optimize         line searches, Newton, trust region, CG, BFGS, L-BFGS, least squares, augmented Lagrangian, SQP, LP, DE
datasets         bundled synthetic course CSV logs with stated generating models, noise, and documented faults
plotting         optional Matplotlib publication styling (Josey et al. 2024 Nature palette; lazy-loaded)
"""

from __future__ import annotations

import importlib

from . import (
    approx,
    bvp,
    datasets,
    differentiation,
    eigen,
    fem,
    floating,
    fourier,
    iterative,
    linalg,
    ode,
    optimize,
    pde,
    quadrature,
    roots,
)
from ._common import Result

__version__ = "1.2.1"

__all__ = [
    "Result",
    "__version__",
    "approx",
    "bvp",
    "datasets",
    "differentiation",
    "eigen",
    "fem",
    "floating",
    "fourier",
    "iterative",
    "linalg",
    "ode",
    "optimize",
    "pde",
    "plotting",
    "quadrature",
    "roots",
]


def __getattr__(name: str):
    if name == "plotting":
        mod = importlib.import_module(".plotting", __name__)
        globals()["plotting"] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
