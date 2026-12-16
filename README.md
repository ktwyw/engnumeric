<div align="center">

# Numerical Methods in Engineering from Scratch in Python

**Learning by Computing — A Pure-NumPy Scientific Computing Library, 18 Executed Chapters, and 18 Worked-Solution Notebooks**

[![book](https://github.com/ktwyw/engnumeric/actions/workflows/book.yml/badge.svg)](https://ktwyw.github.io/engnumeric/)
[![tests](https://github.com/ktwyw/engnumeric/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/engnumeric/actions/workflows/tests.yml)
[![validation](https://img.shields.io/badge/validation-390%2F390%20checks-brightgreen)](docs/VALIDATION.md)
[![notebooks](https://img.shields.io/badge/notebooks-18%20chapters%20%2B%2018%20solutions-007ec6)](https://ktwyw.github.io/engnumeric/)
[![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](pyproject.toml)
[![code license](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![content license](https://img.shields.io/badge/text%20%26%20figures-CC%20BY%204.0-lightgrey)](DATA_LICENSE.md)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--8488--9833-a6ce39)](https://orcid.org/0000-0002-8488-9833)

<a href="https://ktwyw.github.io/engnumeric/">
  <img src="docs/images/hero.gif" width="650" alt="Explicit FTCS heat solver blowing up at Fourier number r = 0.52 just past the von Neumann limit r = 0.5, side by side with unconditionally stable Crank-Nicolson">
</a>

**Read the interactive book:** [**https://ktwyw.github.io/engnumeric/**](https://ktwyw.github.io/engnumeric/)

</div>

`engnumeric` implements **Numerical Methods in Engineering** from first principles in dependency-free NumPy (`dependencies = ["numpy>=1.24"]`) and develops every derivation, stability barrier, and error bound by building and testing it in executable code:

- **IEEE 754 floating-point arithmetic, roots & nonlinear systems**: 64-bit sign/exponent/fraction decomposition, signed ULP distance, subtractive-cancellation diagnostics, Kahan/Neumaier/pairwise summation, Welford's one-pass variance, Illinois Regula Falsi, Brent's method, Halley's method, Laguerre polynomial deflation with Newton polishing, Armijo line-search Newton systems, Broyden's rank-one update, and homotopy continuation.
- **Direct, Krylov, multigrid & spectral linear algebra**: Partial-pivoting LU with iterative refinement and Hager's 1-norm condition estimator, Cholesky, $\mathcal{O}(n)$ Thomas tridiagonal solver, Householder QR, Jacobi/Gauss–Seidel/Young-SOR splittings, Incomplete-Cholesky preconditioned Conjugate Gradients, right-preconditioned GMRES and BiCGSTAB, geometric multigrid V-cycles and Full Multigrid (`fmg`), Wilkinson-shifted Hessenberg QR eigenvalues, and QR-preconditioned Jacobi SVD/PCA.
- **Approximation, FFTs, automatic differentiation, quadrature & optimization**: Barycentric Chebyshev interpolation, Lebesgue constants, $C^2$ cubic splines, monotone Fritsch–Carlson PCHIP, Remez minimax exchange, radix-2 Cooley–Tukey and arbitrary-length Bluestein chirp-$z$ FFTs, Fornberg difference weights, subtraction-free complex-step derivatives, forward/reverse automatic differentiation, Golub–Welsch Gauss rules, adaptive Gauss–Kronrod $G_7\text{–}K_{15}$, double-exponential $\tanh\text{–}\sinh$, Halton quasi-Monte Carlo, trust-region dogleg Newton, BFGS/L-BFGS, augmented Lagrangian, SQP, and primal–dual interior-point LP.
- **ODEs, stiff kinetics, spectral BVPs, flux-limited PDEs & finite elements**: Embedded Dormand–Prince $\operatorname{RK}4(5)$, symplectic Velocity-Verlet, Gear $\operatorname{BDF}1\text{–}6$, L-stable 3-stage order-5 implicit Radau IIA (fixed-step and stabilized embedded `radau_adaptive`), ghost-point Robin finite differences, Sturm–Liouville eigenmodes, Chebyshev spectral collocation, Rannacher-damped Crank–Nicolson and Peaceman–Rachford 2D ADI diffusion, Sweby TVD flux-limited finite-volume advection, and 2D triangular $P_1$ Galerkin finite elements with Dunavant quadrature error norms.

## Quick Start

```python
import numpy as np
from engnumeric import bvp, iterative, roots

# 1. Turbulent Colebrook friction factor at Re = 10^5, eps/D = 10^-4 via safeguarded Brent
colebrook = lambda f: 1 / np.sqrt(f) + 2 * np.log10(1e-4 / 3.7 + 2.51 / (1e5 * np.sqrt(f)))
r = roots.brent(colebrook, 0.005, 0.08)
# round(r.x, 6) == 0.018514 in r.iterations == 9 steps

# 2. Geometric multigrid V-cycles on a 63x63 (3,969-unknown) 2D Poisson problem
mg = iterative.multigrid(np.ones((63, 63)), 1 / 64, tol=1e-10)
# mg.iterations == 13 grid-independent V-cycles (final relative residual 8.56e-11)

# 3. Chebyshev spectral collocation on u'' = -pi^2 sin(pi x), u(-1) = u(1) = 0 with N = 16
zero = lambda x: np.zeros_like(x)
xb, ub = bvp.spectral_bvp(zero, zero, lambda x: -np.pi**2 * np.sin(np.pi * x), (0.0, 0.0), 16)
# max |ub - sin(pi * xb)| == 2.70e-12 on 17 Chebyshev nodes
```

## Stratified Verification at a Glance

<div align="center">
<a href="docs/VALIDATION.md">
  <img src="docs/images/checks_overview.png" width="690" alt="Stratified 390-check verification pass counts across 15 numerical domains alongside spectral vs algebraic convergence rates">
</a>
</div>

Every push runs **390 automated checks** across 15 domains in [`docs/VALIDATION.md`](docs/VALIDATION.md):

| Verification Tier | Scope | Checks | Tolerance / Criterion |
|---|---|---:|---|
| **Exact Identities & Bit Layout** | IEEE 754 binary64 sign/exponent/mantissa & subnormal ULP spacing; Kahan compensated summation; Householder $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$; Parseval DFT energy & Bluestein prime-$N$ identity; Golub–Welsch degree $2n-1$ exactness; forward vs. reverse AD exact gradients; Iron's $P_1$ FEM linear patch test (constant & spatially varying $\kappa(x,y)$) | `138/138` | Exact ULP or $10^{-12}$ to $10^{-16}$ |
| **Reference Solver & Analytical Benchmarks** | Closed-form PDE/BVP/ODE benchmarks (Colebrook, Wilkinson polynomial, Robertson stiff kinetics to $t = 10^5$, Kepler two-body invariants, Fourier heat/wave series); `scipy.linalg`, `scipy.sparse.linalg`, `scipy.integrate` (`quad` / `Radau`), `scipy.optimize` (`minimize` / `linprog` HiGHS), and `numpy.fft` | `181/181` | $10^{-5}$ to $10^{-14}$ |
| **Convergence Orders & Physical Invariants** | Empirical log-log slopes ($\mathcal{O}(h^2)$ central FD/trapezoid/Rannacher/2D-FEM-$L^2$, $\mathcal{O}(h^4)$ Simpson/spline/RK4, $\mathcal{O}(h^5)$ BDF5, exponential Chebyshev/Gauss); von Neumann $r = \frac{1}{2}$ and CFL $\lvert\nu\rvert \le 1$ thresholds; Rannacher M-matrix positivity & TVD total variation; $37^\circ$ frame-rotation, $10^{\pm 6}$ unit-scaling, signed-velocity parity, and $\operatorname{IC}(0)$/Jacobi preconditioning | `71/71` | Theoretical slopes & strict invariants |

## Gallery

Click any figure to open the corresponding chapter notebook:

| | |
|:-:|:-:|
| [<img src="docs/images/newton_basins.png" width="430" alt="Newton complex fractal basins for z^3 - 1 = 0 and scalar convergence order trajectories">](notebooks/02_roots_of_equations.ipynb)<br>**Ch 02–03 · Roots & Nonlinear Systems**: Complex Newton fractal basins for $z^3 - 1 = 0$ and linear/superlinear/quadratic/cubic convergence orders | [<img src="docs/images/multigrid.png" width="430" alt="2D Poisson heated plate and grid-independent geometric multigrid V-cycle convergence">](notebooks/05_iterative_methods_and_multigrid.ipynb)<br>**Ch 05 · Iterative Methods & Multigrid**: 2D Poisson temperature field and $h$-independent V-cycle residual contraction across $225$–$16{,}129$ unknowns |
| [<img src="docs/images/svd_low_rank.png" width="430" alt="Eckart-Young low-rank SVD field approximations and singular value decay">](notebooks/06_eigenvalues_and_the_svd.ipynb)<br>**Ch 06 · Eigenvalues & SVD**: Rank-1 and Rank-6 Eckart–Young reconstructions alongside singular spectrum and exact Frobenius tail error | [<img src="docs/images/runge.png" width="430" alt="Runge phenomenon on 15 equispaced vs Chebyshev nodes and supremum error scaling">](notebooks/07_interpolation_and_approximation.ipynb)<br>**Ch 07 · Interpolation & Approximation**: Runge boundary oscillation on equispaced nodes vs. geometric convergence on Chebyshev nodes |
| [<img src="docs/images/convergence_orders.png" width="430" alt="Finite-difference truncation vs round-off V-curve, complex-step differentiation, and quadrature convergence">](notebooks/10_numerical_differentiation_and_integration.ipynb)<br>**Ch 10 · Differentiation & Quadrature**: Finite-difference V-curve vs. subtraction-free complex step and $\mathcal{O}(N^{-2})/\mathcal{O}(N^{-4})/\text{spectral}$ quadrature | [<img src="docs/images/stability_regions.png" width="430" alt="Explicit Runge-Kutta stability regions and radiative-convective cooling fin temperature profile">](notebooks/17_project_designing_a_cooling_fin.ipynb)<br>**Ch 13–17 · Stiff Stability & Cooling-Fin Capstone**: Explicit RK1–RK4 absolute stability domains and nonlinear radiative-convective fin BVP |

## Course Curriculum (18 Chapters + 18 Worked Solutions)

Every chapter follows a six-part *Learning by Computing* blueprint (*Learning Objectives*, *Physical Principles and Mathematical Formulation*, *Inside the Algorithm*, *Library Workflow and Publication Visuals*, *Summary and `<details>` Self-Check Questions*, and `[Verify]` / `[Diagnose]` / `[Extend]` *Exercises*) and runs standalone locally or in Google Colab via [`notebooks/README.md`](notebooks/README.md) and [`solutions/README.md`](solutions/README.md).

| Ch | Chapter Notebook | Worked Solutions | Core Concepts & Engineering Case Study |
|:-:|---|:-:|---|
| **Part&nbsp;I** | **Floating-Point Arithmetic, Roots & Nonlinear Systems** | | |
| 00 | [Python for Numerical Computing](notebooks/00_python_for_numerical_computing.ipynb) | [Solutions&nbsp;00](solutions/00_solutions.ipynb) | Strided memory views, broadcasting, BLAS vectorization vs. Python loops, and empirical $\mathcal{O}(N^\alpha)$ scaling |
| 01 | [Floating-Point Arithmetic and Error Analysis](notebooks/01_floating_point_and_error_analysis.ipynb) | [Solutions&nbsp;01](solutions/01_solutions.ipynb) | IEEE 754 binary64 layout, signed ULP distance, subtractive cancellation, conditioning $\kappa$, Kahan summation, and Welford variance |
| 02 | [Roots of Equations](notebooks/02_roots_of_equations.ipynb) | [Solutions&nbsp;02](solutions/02_solutions.ipynb) | Bisection, Illinois Regula Falsi, safeguarded Brent, Newton/Secant/Steffensen/Halley orders, multiple roots, and Colebrook pipe friction |
| 03 | [Systems of Nonlinear Equations](notebooks/03_nonlinear_systems.ipynb) | [Solutions&nbsp;03](solutions/03_solutions.ipynb) | Fixed-point contraction, Newton–Armijo backtracking, Broyden rank-one updates, homotopy continuation, and Hardy–Cross pipe networks |
| **Part&nbsp;II** | **Direct, Iterative & Spectral Linear Algebra** | | |
| 04 | [Linear Systems: Direct Methods](notebooks/04_linear_systems_direct_methods.ipynb) | [Solutions&nbsp;04](solutions/04_solutions.ipynb) | $\mathbf{P}\mathbf{A} = \mathbf{L}\mathbf{U}$ pivoting, Cholesky, $\mathcal{O}(n)$ Thomas solver, Hager 1-norm $\kappa_1$, Rigal–Gaches backward error, and planar truss statics |
| 05 | [Iterative Methods and Multigrid](notebooks/05_iterative_methods_and_multigrid.ipynb) | [Solutions&nbsp;05](solutions/05_solutions.ipynb) | Jacobi/GS/Young-SOR spectral radii, $\operatorname{IC}(0)$-preconditioned CG, GMRES, BiCGSTAB, and $\mathcal{O}(N)$ geometric multigrid V-cycles |
| 06 | [Eigenvalues and the SVD](notebooks/06_eigenvalues_and_the_svd.ipynb) | [Solutions&nbsp;06](solutions/06_solutions.ipynb) | Power/inverse/Rayleigh-quotient iteration, Wilkinson-shifted Hessenberg QR, Jacobi SVD, Eckart–Young low-rank compression, and structural vibration modes |
| **Part&nbsp;III** | **Approximation, Data Fitting & Fast Fourier Transforms** | | |
| 07 | [Interpolation and Approximation](notebooks/07_interpolation_and_approximation.ipynb) | [Solutions&nbsp;07](solutions/07_solutions.ipynb) | Barycentric Lagrange weights, Lebesgue constants, Runge's phenomenon, Chebyshev nodes, $C^2$ cubic splines, monotone PCHIP, and Remez minimax |
| 08 | [Least Squares and Data Fitting](notebooks/08_least_squares_and_data_fitting.ipynb) | [Solutions&nbsp;08](solutions/08_solutions.ipynb) | Normal-equation $\kappa^2$ trap vs. Householder QR and SVD pseudoinverse, Tikhonov L-curve regularization, and Levenberg–Marquardt kinetics |
| 09 | [Fourier Analysis and the FFT](notebooks/09_fourier_analysis_and_the_fft.ipynb) | [Solutions&nbsp;09](solutions/09_solutions.ipynb) | Cooley–Tukey radix-2 and Bluestein prime-length FFTs, Parseval energy, Nyquist aliasing, Hann/Blackman windowing, and FFT Chebyshev derivatives |
| **Part&nbsp;IV** | **Numerical Calculus, Automatic Differentiation & Optimization** | | |
| 10 | [Numerical Differentiation and Integration](notebooks/10_numerical_differentiation_and_integration.ipynb) | [Solutions&nbsp;10](solutions/10_solutions.ipynb) | Fornberg weights, Richardson/Romberg extrapolation, complex-step & forward/reverse AD, Golub–Welsch Gauss, Gauss–Kronrod, $\tanh\text{–}\sinh$, and Halton QMC |
| 11 | [Numerical Optimisation](notebooks/11_optimisation.ipynb) | [Solutions&nbsp;11](solutions/11_solutions.ipynb) | Golden-section/Brent 1D, trust-region dogleg Newton, Wolfe BFGS/L-BFGS, KKT conditions, augmented Lagrangian, SQP, and primal–dual interior-point LP |
| **Part&nbsp;V** | **Initial-Value, Stiff & Boundary-Value Differential Equations** | | |
| 12 | [Initial-Value Problems](notebooks/12_initial_value_problems.ipynb) | [Solutions&nbsp;12](solutions/12_solutions.ipynb) | Butcher order conditions, embedded Dormand–Prince $\operatorname{RK}4(5)$ adaptive control, Adams–Bashforth–Moulton, and symplectic Velocity-Verlet |
| 13 | [Stiffness and Stability](notebooks/13_stiffness_and_stability.ipynb) | [Solutions&nbsp;13](solutions/13_solutions.ipynb) | Absolute stability regions $R(h\lambda)$, Dahlquist's A-stability barrier, trapezoidal ringing vs. L-stable $\operatorname{BDF}1\text{–}5$ and Radau IIA on Robertson kinetics |
| 14 | [Boundary-Value Problems and Spectral Methods](notebooks/14_boundary_value_problems_and_spectral_methods.ipynb) | [Solutions&nbsp;14](solutions/14_solutions.ipynb) | Ghost-point Robin finite differences, Newton–Thomas nonlinear BVPs, secant shooting, Sturm–Liouville buckling modes, and Chebyshev spectral collocation |
| **Part&nbsp;VI** | **Partial Differential Equations, Finite Elements & Capstone** | | |
| 15 | [Parabolic and Hyperbolic PDEs](notebooks/15_parabolic_and_hyperbolic_pdes.ipynb) | [Solutions&nbsp;15](solutions/15_solutions.ipynb) | Von Neumann amplification, FTCS/Crank–Nicolson/Rannacher/2D ADI diffusion, CFL wave condition, Godunov's barrier, and Sweby TVD flux limiters |
| 16 | [Elliptic PDEs and the Finite Element Method](notebooks/16_elliptic_pdes_and_finite_elements.ipynb) | [Solutions&nbsp;16](solutions/16_solutions.ipynb) | Weak Galerkin formulation, unstructured $P_1$ triangular assembly, Dirichlet/Neumann/Robin boundaries, Iron's patch test, and $\mathcal{O}(h)$ energy / $\mathcal{O}(h^2)$ $L^2$ convergence |
| 17 | [Capstone: Designing a Radiative-Convective Cooling Fin](notebooks/17_project_designing_a_cooling_fin.ipynb) | [Solutions&nbsp;17](solutions/17_solutions.ipynb) | Coupled nonlinear tapered-fin BVP + quadrature heat-dissipation integral + mass-constrained SQP/augmented-Lagrangian shape optimization + 2D FEM verification |

Mathematical derivations, notation tables, and primary references are collected in [`docs/THEORY.md`](docs/THEORY.md), [`docs/notation.md`](docs/notation.md), and [`docs/references.md`](docs/references.md).

## Package Architecture (`src/engnumeric/`)

| Module | Responsibility |
|---|---|
| `floating` | IEEE 754 binary64 bit decomposition, machine epsilon, unit roundoff, signed ULP distance, relative condition number, Kahan/Neumaier/pairwise summation, Welford online variance, cancellation-free quadratic roots |
| `roots` | Bisection, Regula Falsi & Illinois modification, Brent, fixed-point & Aitken $\Delta^2$, Newton, secant, Steffensen, Halley, Muller, Laguerre deflation & polishing, companion-matrix roots, Armijo Newton systems, Broyden, homotopy continuation |
| `linalg` | Partial-pivoting $\mathbf{P}\mathbf{A}=\mathbf{L}\mathbf{U}$, iterative refinement, Hager 1-norm $\kappa_1$, Rigal–Gaches backward error, Cholesky, $\mathcal{O}(n)$ Thomas solver, Householder QR, SVD pseudoinverse, Tikhonov ridge regression |
| `iterative` | Jacobi, Gauss–Seidel, SOR & Young's optimal $\omega^{\ast}$, Conjugate Gradients, Jacobi & Incomplete-Cholesky $\operatorname{IC}(0)$ PCG, right-preconditioned GMRES & BiCGSTAB, 1D/2D Poisson V-cycles & Full Multigrid (`fmg`) |
| `eigen` | Power, inverse, and Rayleigh-quotient iteration, Householder Hessenberg reduction (real & complex), Wilkinson-shifted QR algorithm, cyclic Jacobi symmetric eigensolver, QR-preconditioned one-sided Jacobi SVD, Eckart–Young low-rank approximation, PCA |
| `approx` | Vandermonde, Newton divided differences, second barycentric formula, Chebyshev nodes & Lebesgue constants, natural/clamped/not-a-knot $C^2$ cubic splines, monotone PCHIP, Remez minimax polynomial exchange |
| `fourier` | Direct DFT, radix-2 Cooley–Tukey FFT, arbitrary-length Bluestein chirp-$z$ FFT, Hann/Hamming/Blackman windows, power spectral density, FFT convolution, FFT Chebyshev expansion & spectral differentiation |
| `differentiation` | Forward/backward/central differences, Fornberg arbitrary-stencil weights, Richardson extrapolation, complex-step differentiation, forward-mode `Dual` numbers, reverse-mode `Var` computation graph, FD/complex-step Jacobians & Hessians |
| `quadrature` | Composite midpoint/trapezoid/Simpson/3/8 rules, Romberg table, Golub–Welsch Gauss–Legendre/Laguerre/Hermite/Chebyshev, FFT Clenshaw–Curtis, adaptive Simpson & Gauss–Kronrod $G_7\text{–}K_{15}$, $\tanh\text{–}\sinh$, 2D tensor Gauss, Monte Carlo & Halton QMC |
| `optimize` | Golden-section, parabolic & Brent 1D minimization, steepest descent, damped & dogleg trust-region Newton, Wolfe BFGS & L-BFGS, Nelder–Mead, Levenberg–Marquardt, penalty, augmented Lagrangian, active-set SQP, differential evolution, Mehrotra interior-point LP (`grad_fd`/`hess_fd` fallbacks) |
| `ode` | Explicit RK1–RK4, embedded Dormand–Prince $\operatorname{RK}4(5)$ FSAL, stability functions & A-stability checks, implicit Gauss–Legendre & order-5 Radau IIA (`implicit_rk` & adaptive `radau_adaptive`), Adams–Bashforth–Moulton, $\operatorname{BDF}1\text{–}6$, trapezoidal, symplectic Störmer–Verlet |
| `bvp` | Second-order central FD with ghost-point Robin conditions, Newton–Thomas nonlinear FD, Dormand–Prince secant shooting, Sturm–Liouville generalized eigenmodes, Chebyshev differentiation matrix & spectral collocation |
| `pde` | 1D $\theta$-method heat solver (FTCS, Crank–Nicolson, Rannacher `rannacher=True` startup, Backward Euler), 2D Peaceman–Rachford ADI diffusion, residual-checked 2D Laplace/Poisson, 1D leapfrog wave solver, 1D Sweby TVD flux-limited advection & Godunov Burgers |
| `fem` | Structured & graded 1D/2D triangular mesh generation, $P_1$/$P_2$/Hermite Galerkin assembly (constant or spatial $\kappa(x,y)$), Dirichlet/Neumann/Robin boundaries, 1D Gauss & 2D Dunavant $L^2$/$H^1$ error quadrature (`errors_1d`, `errors_2d`) |
| `datasets` | Pure-NumPy loader (`datasets.load`) and `[SYNTHETIC TEACHING DATASET]` CSV logs (pin-fin steady & transient temperatures, gearbox vibration, batch kinetics, Ramberg–Osgood tensile test, turbine power curve, Pratt truss) |
| `plotting` | Lazy-loaded Matplotlib publication styling (`josey2024` 14-stop *Nature* diverging palette, 4-spine boxed axes, 4-side inward ticks, `panel_label`, `slope_triangle`) |

## Installation

```bash
# Core pure-NumPy package only
pip install "engnumeric @ git+https://github.com/ktwyw/engnumeric.git"

# With Matplotlib, SciPy, and JupyterLab for running the 36 notebooks
pip install "engnumeric[notebooks] @ git+https://github.com/ktwyw/engnumeric.git"

# Editable development install + full verification suite
git clone https://github.com/ktwyw/engnumeric.git
cd engnumeric
pip install -e ".[dev,book]"
ruff check .
pytest -q
python docs/validate.py --strict
python tools/build_notebooks.py --check
```

## Companion Open Textbooks

- [`engregress`](https://github.com/ktwyw/engregress) and [`error-analysis`](https://github.com/ktwyw/error-analysis) — Regression Analysis, GUM Uncertainty Propagation, Nonlinear Least Squares, and Experimental Calibration.
- [`engdoe`](https://github.com/ktwyw/engdoe) and [`engbayesopt`](https://github.com/ktwyw/engbayesopt) — Design of Experiments, Response Surface Methodology, and Bayesian Optimization from Scratch in Python.
- [`engstoch`](https://github.com/ktwyw/engstoch) — Stochastic Processes, Markov Chains, SDEs, and Monte Carlo Simulation in Python.
- [`engrheo`](https://github.com/ktwyw/engrheo), [`computational-rheology-fundamentals`](https://github.com/ktwyw/computational-rheology-fundamentals), [`computational-rheology-applied`](https://github.com/ktwyw/computational-rheology-applied), and [`computational-rheology-advanced`](https://github.com/ktwyw/computational-rheology-advanced) — Industrial and Computational Rheology Series.
- [`polyphys`](https://github.com/ktwyw/polyphys), [`molecular-simulations-1-foundations`](https://github.com/ktwyw/molecular-simulations-1-foundations), and [`computational-materials-science`](https://github.com/ktwyw/computational-materials-science) — Polymer Physics, Molecular Simulations, and Materials Modeling.

## Author

Yanwei Wang · School of Engineering, Nazarbayev University, Astana, Kazakhstan · [NU Researcher Profile](https://research.nu.edu.kz/en/persons/yanwei-wang/) · [wangyanwei@gmail.com](mailto:wangyanwei@gmail.com) · ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833) · [GitHub @ktwyw](https://github.com/ktwyw)

## Citing

If you use this book or its code in teaching or research, please cite it via [`CITATION.cff`](CITATION.cff) or:

```bibtex
@software{Wang2026engnumeric,
  author  = {Wang, Yanwei},
  title   = {Numerical Methods in Engineering from Scratch in Python --- Learning by Computing},
  year    = {2026},
  version = {1.1.0},
  url     = {https://github.com/ktwyw/engnumeric}
}
```

## License

- **Code** (`src/engnumeric/`, `tests/`, `tools/`, `lessons/`, `solution_lessons/`): MIT ([`LICENSE`](LICENSE))
- **Text, figures, notebook outputs, and synthetic teaching datasets** (`docs/`, `notebooks/`, `solutions/`): CC BY 4.0 ([`DATA_LICENSE.md`](DATA_LICENSE.md))
