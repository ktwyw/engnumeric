"""engnumeric - numerical methods in engineering: from-scratch, validated algorithms with a notebook course.

Modules
-------
floating    IEEE 754 doubles, machine epsilon, ULPs, compensated summation, stable formulas, convergence order
roots       bracketing and open methods, acceleration, polynomial roots, Newton/Broyden/homotopy for systems
linalg      triangular solves, LU with partial/complete pivoting, Cholesky, LDL^T, banded, conditioning, refinement, QR
iterative   Jacobi, Gauss-Seidel, SOR, preconditioned CG, GMRES, BiCGSTAB, multigrid V-cycles
eigen       power/inverse/Rayleigh iteration, Hessenberg, shifted QR algorithm, Jacobi, SVD, pseudoinverse, PCA
approx      divided differences, barycentric and Chebyshev interpolation, splines, B-splines, PCHIP, Remez, RBF
quadrature  Newton-Cotes, Romberg, Golub-Welsch Gauss rules, Gauss-Kronrod adaptive, Clenshaw-Curtis, tanh-sinh, QMC
differentiation  finite-difference weights, optimal steps, Richardson, complex step, forward and reverse-mode AD
fourier     DFT, radix-2 and Bluestein FFTs, windows and leakage, aliasing, fast convolution, spectral derivatives
ode         Butcher tableaux, Dormand-Prince with events, Adams, BDF, implicit RK, stability, symplectic integrators
bvp         finite differences (linear, Robin, nonlinear), shooting, Sturm-Liouville, Chebyshev spectral collocation
pde         heat (theta method), von Neumann analysis, advection with limiters, wave, ADI, Laplace, Burgers (Godunov)
fem         1-D linear/quadratic elements, beams and beam modes, trusses, 2-D linear triangles for Poisson
datasets    bundled course data files with stated models, noise and faults
optimize    line searches, Newton, trust region, CG, BFGS, L-BFGS, least squares, augmented Lagrangian, SQP, LP, DE
"""

__version__ = "0.1.0"

from . import (
    approx,
    bvp,
    differentiation,
    eigen,
    fem,
    floating,
    iterative,
    linalg,
    ode,
    optimize,
    pde,
    quadrature,
    roots,
)
from ._common import Result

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
    "quadrature",
    "roots",
]
