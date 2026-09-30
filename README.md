<div align="center">

# engnumeric

**Numerical methods in engineering - from-scratch, validated algorithms, with an 18-notebook course.**

[![tests](https://github.com/ktwyw/engnumeric/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/engnumeric/actions/workflows/tests.yml)
[![validation](https://img.shields.io/badge/validation-364%2F364%20checks-brightgreen)](docs/VALIDATION.md)
[![notebooks](https://img.shields.io/badge/notebooks-18%20%2B%2018%20solutions-orange)](notebooks)
[![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](pyproject.toml)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--8488--9833-a6ce39)](https://orcid.org/0000-0002-8488-9833)

<img src="docs/images/hero.gif" width="640" alt="The heat equation from smooth data with a trace of noise: explicit FTCS just past its stability limit looks fine for a hundred steps, then the noise grows into a sawtooth and explodes, while Crank-Nicolson keeps decaying">

</div>

`engnumeric` implements the algorithms of a graduate-level numerical methods course from scratch - at the depth
of Heath's *Scientific Computing*, Burden & Faires's *Numerical Analysis* and Chapra & Canale's *Numerical Methods
for Engineers*, with Higham, Trefethen, Hairer & Wanner, LeVeque and Nocedal & Wright behind the harder
chapters. Floating point and error analysis, roots and nonlinear systems, direct and iterative linear algebra
with multigrid, eigenvalues and the SVD, interpolation and approximation, least squares, the FFT,
differentiation and quadrature, optimisation, initial- and boundary-value problems, finite differences and
volumes for PDEs, and finite elements. The core depends on NumPy alone; SciPy is used only to check it. Every
algorithm is held to three standards - agreement with SciPy or a published reference, agreement with exact
results, and a measured order of convergence that matches the theory - and an executed course with worked
solutions teaches how to use, test and distrust numerical methods.

```python
import numpy as np
from engnumeric import fem, ode, optimize as opt, roots

roots.newton(lambda x: x**3 - 2*x - 5, lambda x: 3*x**2 - 2, 3.0).x            # 2.0945514815423265, 6 iterations
sol = ode.dopri45(lambda t, y: -y, (0, 1), [1.0], rtol=1e-10, atol=1e-12)     # adaptive RK 5(4), dense output, events
ode.bdf(lambda t, y: -1000 * (y - np.cos(t)) - np.sin(t), (0, 1), [1.0], 0.05, order=2)   # stiff: 25x the explicit step limit
opt.bfgs(opt.rosenbrock, [-1.2, 1.0], opt.rosenbrock_grad).x                   # [1, 1]
opt.linprog_inequality([-3, -5], [[1, 0], [0, 2], [3, 2]], [4, 12, 18])        # interior point: x = (2, 6), shadow prices
fem.beam_modes(np.linspace(0, 1, 21), 1.0, 1.0, {0: "clamped"})["omega"]      # 3.516, 22.03, 61.70 = (beta_n L)^2
```

## Why engnumeric?

- **Algorithms you can read.** Every method is written out - LU with three pivoting strategies, Householder
  and Givens QR, the shifted QR algorithm with Hessenberg reduction and deflation, one-sided Jacobi SVD,
  preconditioned CG, GMRES, geometric multigrid, Golub-Welsch Gauss rules, adaptive Gauss-Kronrod, tanh-sinh,
  radix-2 and Bluestein FFTs, Dormand-Prince with dense output and events, BDF and Radau IIA with Newton,
  flux limiters, Godunov's method, Hermite beam elements, BFGS and L-BFGS, a Mehrotra interior-point LP - in
  NumPy, with iteration histories returned for study.
- **Validated, not just tested.** 364 checks in [`docs/VALIDATION.md`](docs/VALIDATION.md), rerun in CI and with
  warnings as errors: results against SciPy/LAPACK/HiGHS and closed forms, and *measured* convergence orders
  against theory - the observed order of 17 ODE integrators, h² and h⁴ for splines, h and h² for linear
  elements in H1 and L2, the √κ law for CG, grid-independent multigrid rates, Crank-Nicolson's second order,
  the Rankine-Hugoniot speed of a shock.
- **Honest about failure.** Divergent Newton iterations, stalled quasi-Newton methods, singular pivots,
  non-positive-definite matrices, unstable time steps and degenerate LP starts are detected and reported, not hidden - and
  the notebooks show where each method breaks: Runge's phenomenon, Wilkinson's polynomial, FTCS past r = ½,
  Crank-Nicolson's ringing, Lax-Wendroff's oscillations, stiffness, identifiability.
- **Course data with stated faults.** Data files generated from stated models with documented noise and
  deliberate faults - a thermocouple logged in kelvin, a dead sensor, a gearbox bearing tone aliased right next
  to a fault sideband - ending in a project that fits, validates and optimises a cooling fin from test data.

## What's inside

| Module | Methods |
|---|---|
| `floating` | IEEE 754 decomposition, ulps, machine epsilon, naive/pairwise/Kahan/Neumaier/exact summation, stable quadratics, log-sum-exp, Welford variance, condition numbers, backward error, observed order, Aitken and Richardson |
| `roots` | bisection, regula falsi with Illinois, Brent, secant, Newton (with multiplicity), Halley, Steffensen, fixed point with acceleration, Muller, Horner and deflation, Laguerre, Durand-Kerner, companion matrices, Newton for systems with line search, Broyden, homotopy continuation |
| `linalg` | triangular solves, LU (none/partial/complete pivoting) with growth factors, Cholesky, LDLᵀ, Thomas and banded solvers, condition numbers and Hager's estimator, backward error, iterative refinement, Gram-Schmidt, Householder and Givens QR, least squares |
| `iterative` | Jacobi, Gauss-Seidel, SOR with the optimal factor, iteration matrices and spectral radii, CG with Jacobi and incomplete-Cholesky preconditioning, GMRES(m), BiCGSTAB, geometric multigrid V-cycles |
| `eigen` | Gershgorin discs, power, inverse and Rayleigh-quotient iteration, Hessenberg reduction, shifted QR with deflation, Jacobi's method, one-sided Jacobi SVD, pseudoinverse, low-rank approximation, PCA |
| `approx` | divided differences, barycentric interpolation, Chebyshev points, Lebesgue constants, Chebyshev series and Clenshaw, cubic splines (four end conditions), B-splines and least-squares B-splines, Hermite and PCHIP, Remez minimax, radial basis functions |
| `fourier` | DFT, radix-2 FFT, Bluestein's algorithm for any length, windows and amplitude spectra, aliasing, fast convolution, spectral derivatives, periodic heat equation, Chebyshev coefficients by FFT |
| `differentiation` | Fornberg weights, finite differences and the optimal step, Richardson extrapolation, complex step, forward-mode (dual numbers) and reverse-mode automatic differentiation |
| `quadrature` | Newton-Cotes composites, Romberg, Golub-Welsch Gauss rules (Legendre, Chebyshev, Laguerre, Hermite), Gauss-Kronrod, adaptive quadrature, adaptive Simpson, Clenshaw-Curtis, tanh-sinh, semi-infinite ranges, 2-D Gauss, Monte Carlo and Halton quasi-Monte Carlo |
| `ode` | Butcher tableaux with order conditions and stability functions, explicit and implicit Runge-Kutta (Gauss, Radau IIA), Dormand-Prince 5(4) with PI control, dense output and events, Adams-Bashforth-Moulton, BDF1-4, trapezoidal rule, stability boundary loci, symplectic Euler and Störmer-Verlet |
| `bvp` | finite differences with Dirichlet, Robin and mixed conditions, nonlinear finite differences with Newton, shooting, Sturm-Liouville eigenproblems, Chebyshev differentiation matrices and spectral collocation |
| `pde` | heat equation by the θ-method, von Neumann amplification factors, advection by upwind, Lax-Friedrichs, Lax-Wendroff and flux limiters (minmod, superbee, van Leer, MC), wave equation, Peaceman-Rachford ADI, Laplace by SOR or multigrid, Burgers by Godunov |
| `fem` | 1-D linear and quadratic elements with L2/H1 errors, Euler-Bernoulli beam elements and vibration modes, plane trusses, 2-D linear triangles for Poisson's equation |
| `optimize` | golden section and Brent, Armijo and strong-Wolfe line searches, steepest descent, modified Newton, dogleg trust region, nonlinear CG, BFGS, L-BFGS, Nelder-Mead, Gauss-Newton, Levenberg-Marquardt, penalty and augmented Lagrangian methods, SQP, KKT residuals, primal-dual interior-point LP, simulated annealing, differential evolution |
| `datasets` | the course data files with their generating models, noise and faults |

## Learn: the course

Eighteen executed notebooks, each with learning objectives, an "Inside the algorithm" section that rebuilds a
method by hand and checks it against the library, and exercises including an "Implement it yourself" task;
every exercise has a worked solution in [`solutions/`](solutions). They open in Google Colab and install
`engnumeric` automatically.

| # | Notebook | Applications |
|---|---|---|
| 00 | [Python for numerical computing](notebooks/00_python_for_numerical_computing.ipynb) | histories, convergence plots, observed orders, reproducibility |
| 01 | [Floating point and error analysis](notebooks/01_floating_point_and_error_analysis.ipynb) | cancellation, summation, conditioning versus stability |
| 02 | [Roots of equations](notebooks/02_roots_of_equations.ipynb) | Kepler's equation, a van der Waals gas, Newton's basins |
| 03 | [Nonlinear systems](notebooks/03_nonlinear_systems.ipynb) | a four-bar linkage, homotopy continuation |
| 04 | [Linear systems: direct methods](notebooks/04_linear_systems_direct_methods.ipynb) | a Pratt truss bridge, pivoting, Hilbert matrices |
| 05 | [Iterative methods and multigrid](notebooks/05_iterative_methods_and_multigrid.ipynb) | a heated plate, preconditioning, O(n) multigrid |
| 06 | [Eigenvalues and the SVD](notebooks/06_eigenvalues_and_the_svd.ipynb) | building modes, low-rank fields, PCA of sensors |
| 07 | [Interpolation and approximation](notebooks/07_interpolation_and_approximation.ipynb) | a wind-turbine power curve, minimax, scattered data |
| 08 | [Least squares and data fitting](notebooks/08_least_squares_and_data_fitting.ipynb) | Ramberg-Osgood, rate constants with an ODE in the fit |
| 09 | [Fourier analysis and the FFT](notebooks/09_fourier_analysis_and_the_fft.ipynb) | a gearbox fault and an aliased bearing tone |
| 10 | [Numerical differentiation and integration](notebooks/10_numerical_differentiation_and_integration.ipynb) | pipe flow from a velocity profile, quasi-Monte Carlo |
| 11 | [Optimisation](notebooks/11_optimisation.ipynb) | a minimum-weight column, an LP with shadow prices |
| 12 | [Initial-value problems](notebooks/12_initial_value_problems.ipynb) | orbits, a projectile with drag, symplectic integration |
| 13 | [Stiffness and stability](notebooks/13_stiffness_and_stability.ipynb) | Robertson's kinetics, the method of lines |
| 14 | [Boundary-value problems and spectral methods](notebooks/14_boundary_value_problems_and_spectral_methods.ipynb) | fins, Bratu's ignition problem, buckling |
| 15 | [Parabolic and hyperbolic PDEs](notebooks/15_parabolic_and_hyperbolic_pdes.ipynb) | a pollutant pulse in a river, shocks |
| 16 | [Elliptic PDEs and finite elements](notebooks/16_elliptic_pdes_and_finite_elements.ipynb) | beam vibration, torsion of a square shaft |
| 17 | [Project: designing a cooling fin](notebooks/17_project_designing_a_cooling_fin.ipynb) | test data to a fitted, validated, optimised and vibration-checked design |

For the ideas behind the methods and where to read more, see [`docs/THEORY.md`](docs/THEORY.md). A broader,
gentler introduction to the same topics is [engmath](https://github.com/ktwyw/engmath); `engnumeric` goes deeper
into the algorithms.

## Gallery

Every image is computed by the library; `python tools/make_images.py` regenerates them.

| | |
|:-:|:-:|
| <img src="docs/images/newton_basins.png" width="300"><br>Newton's basins of attraction for z³ = 1 | <img src="docs/images/runge.png" width="400"><br>Runge's phenomenon and the Chebyshev cure |
| <img src="docs/images/convergence_orders.png" width="400"><br>Trapezoid h², Simpson h⁴, Gauss spectral | <img src="docs/images/stability_regions.png" width="340"><br>Stability regions of explicit Runge-Kutta methods |
| <img src="docs/images/svd_low_rank.png" width="400"><br>Low-rank approximation of a field by the SVD | <img src="docs/images/multigrid.png" width="400"><br>A heated plate, and multigrid's grid-independent convergence |

## Install

```bash
pip install "engnumeric @ git+https://github.com/ktwyw/engnumeric"
# with the notebook dependencies (SciPy, Matplotlib, pandas, JupyterLab):
pip install "engnumeric[notebooks] @ git+https://github.com/ktwyw/engnumeric"
# or, for development (adds pytest, ruff and the notebook tooling used by the validation suite):
git clone https://github.com/ktwyw/engnumeric && cd engnumeric && pip install -e ".[dev]"
```

## Validation at a glance

| Reference | What is checked | Agreement |
|---|---|---|
| SciPy, LAPACK, HiGHS, NumPy | roots, LU/Cholesky/QR, eigenvalues and SVD, CG/GMRES, splines and PCHIP, FFTs, quadrature, ODE solutions (RK45, Radau), L-BFGS-B, curve fits, LP optima and duals | 1e-15 to 1e-8 |
| Closed forms | Wilkinson's growth factor 2ⁿ⁻¹, Gauss nodes and weights, Bratu's solution, discrete Sturm-Liouville spectra, cantilever and simply supported beam deflections and frequencies, truss forces, Kepler and projectile events, torsion and fin solutions | exact to 1e-12 |
| Convergence theory | observed orders of 17 integrators, Newton's quadratic and secant's golden-ratio orders, spline h⁴, FEM h/h²/h³, CN h², upwind h, Lax-Wendroff h², Kantorovich's steepest-descent rate, Jacobi/Gauss-Seidel/SOR spectral radii | within 0.05-0.2 of theory |
| Stability theory | RK4's stability interval −2.785, A- and L-stability of Gauss and Radau IIA, Dahlquist's barrier for BDF3, von Neumann factors (FTCS, CN, upwind exact to 1e-12), CFL limits, TVD property of limiters | exact to 1e-12 |
| Conservation and structure | mass in finite volumes and Robertson's kinetics, Parseval, patch test, stiffness symmetry and null space, symplectic area and bounded energy | 1e-12 |

## Citing

If `engnumeric` helps your work, please cite it using [`CITATION.cff`](CITATION.cff).

## Author

**Yanwei Wang** - personal open-source project.
[GitHub @ktwyw](https://github.com/ktwyw) · [ORCID 0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833) ·
wangyanwei@gmail.com

Also by the author: [engmath](https://github.com/ktwyw/engmath), [engstat](https://github.com/ktwyw/engstat),
[fluidmech](https://github.com/ktwyw/fluidmech), [engrheo](https://github.com/ktwyw/engrheo),
[engthermo](https://github.com/ktwyw/engthermo), [engcolloid](https://github.com/ktwyw/engcolloid),
[engdiscrete](https://github.com/ktwyw/engdiscrete), [engreact](https://github.com/ktwyw/engreact),
[engsep](https://github.com/ktwyw/engsep) and [engbalance](https://github.com/ktwyw/engbalance).

## License

MIT - see [LICENSE](LICENSE). Contributions welcome: see [CONTRIBUTING.md](CONTRIBUTING.md).
