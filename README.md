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

- **IEEE 754 floating-point arithmetic, roots & nonlinear systems**: 64-bit sign/exponent/fraction decomposition, signed ULP distance, subtractive-cancellation diagnostics, Kahan/Neumaier/pairwise summation, Welford's one-pass variance, Illinois Regula Falsi, Brent's method, Steffensen and Halley iterations, Laguerre polynomial deflation with Newton polishing, Armijo line-search Newton systems, Broyden's rank-one update, and homotopy continuation.
- **Direct, Krylov, multigrid & spectral linear algebra**: Partial- and complete-pivoting LU with extended-precision iterative refinement and Hager–Higham 1-norm condition estimation, Cholesky and $\mathbf{L}\mathbf{D}\mathbf{L}^\top$, $\mathcal{O}(n)$ Thomas and banded solvers, Householder and Givens QR, Jacobi/Gauss–Seidel/Young-SOR splittings, Incomplete-Cholesky preconditioned Conjugate Gradients, right-preconditioned GMRES and BiCGSTAB, geometric multigrid V-cycles and Full Multigrid (`fmg`), Wilkinson-shifted Hessenberg QR eigenvalues, and thin-QR-preconditioned Jacobi SVD/PCA.
- **Approximation, FFTs, automatic differentiation, quadrature & optimization**: Barycentric Chebyshev interpolation, Lebesgue constants, $C^2$ cubic splines, Cox–de Boor B-splines, monotone Fritsch–Carlson PCHIP, Remez minimax exchange, scattered-data RBFs, radix-2 Cooley–Tukey and arbitrary-length Bluestein chirp-z FFTs, Fornberg difference weights, subtraction-free complex-step derivatives, forward/reverse automatic differentiation, Golub–Welsch Gauss rules, adaptive Gauss–Kronrod `G7`–`K15`, double-exponential tanh–sinh, Halton quasi-Monte Carlo, trust-region dogleg Newton, Wolfe BFGS/L-BFGS, Levenberg–Marquardt, augmented Lagrangian, equality SQP, and Mehrotra primal–dual interior-point LP.
- **ODEs, stiff kinetics, spectral BVPs, flux-limited PDEs & finite elements**: Embedded Dormand–Prince 5(4) (`dopri45`) with Hermite dense output and event location, symplectic Störmer–Verlet, Gear `BDF1`–`BDF6`, L-stable 3-stage order-5 implicit Radau IIA (`implicit_rk` and stabilized embedded `radau_adaptive`), ghost-point Robin finite differences, Sturm–Liouville eigenmodes, Chebyshev spectral collocation, Rannacher-damped Crank–Nicolson and Peaceman–Rachford 2D ADI diffusion, Sweby TVD flux-limited advection and Godunov Burgers shocks, Hermite Euler–Bernoulli beams, and 2D triangular $P_1$ Galerkin finite elements with Dunavant quadrature error norms.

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
# mg.iterations == 13 grid-independent V-cycles (mg.residuals[-1] == 8.56e-11)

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

Every push runs **390 automated checks** across 15 domains in [`docs/VALIDATION.md`](docs/VALIDATION.md), testing exact bit/algebraic identities, closed-form analytical solutions, `scipy` / LAPACK / QUADPACK / HiGHS reference solvers, asymptotic convergence slopes, and physical/geometric invariants:

| Domain Group | Domains in [`docs/VALIDATION.md`](docs/VALIDATION.md) | Checks | Representative Invariants & Benchmarks |
|---|---|---:|---|
| **Floating-Point, Roots & Linear Algebra** | Floating point (`26`), Roots of equations (`35`), Direct linear systems (`33`), Iterative methods (`25`), Eigenvalues & SVD (`27`) | `146 / 146` | IEEE 754 `binary64` bit layout & subnormal ULP spacing; Kahan summation; Colebrook & Wilkinson polynomial roots; exact rational solves, Householder $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$ & Rigal–Gaches backward error; `IC(0)`-PCG, GMRES, BiCGSTAB & `fmg`; Hessenberg QR & QR-preconditioned Jacobi SVD |
| **Approximation, FFT, Calculus & Optimisation** | Interpolation & approximation (`29`), Fourier analysis (`20`), Differentiation (`16`), Quadrature (`28`), Optimisation (`39`) | `132 / 132` | Barycentric Chebyshev, $C^2$ & periodic splines, B-splines, PCHIP, Remez minimax & RBFs; Parseval energy & Bluestein prime-length FFT; complex-step & forward/reverse AD; Golub–Welsch degree $2n - 1$ exactness, `G7`–`K15`, tanh–sinh & Halton QMC; dogleg Newton, L-BFGS, SQP & Mehrotra LP vs. `scipy.optimize` |
| **ODEs, BVPs, PDEs, FEM & Invariance** | Initial-value problems (`42`), Boundary-value problems (`12`), Partial differential equations (`27`), Finite elements (`25`), Invariance & parity (`6`) | `112 / 112` | Dormand–Prince 5(4), symplectic Kepler invariants, `BDF1`–`BDF6` & adaptive Radau IIA on Robertson kinetics to $t = 10^5$; Chebyshev spectral BVPs; von Neumann $r = \frac{1}{2}$ & CFL $\lvert\nu\rvert \le 1$ thresholds, Rannacher positivity & Sweby TVD bounds; Iron's $P_1$ patch test for constant and spatial $\kappa(x, y)$, Dunavant $L^2$ / $H^1$ rates & $37^\circ$ rotation invariance |
| **Total** | **All 15 verification domains (`seed = 2026`)** | **`390 / 390`** | **Zero tolerances loosened; verified in CI via `python docs/validate.py --check`** |

## Gallery

Click any figure to open the corresponding chapter notebook:

| | |
|:-:|:-:|
| [<img src="docs/images/newton_basins.png" width="430" alt="Newton complex fractal basins for z^3 - 1 = 0 and scalar convergence order trajectories">](notebooks/02_roots_of_equations.ipynb)<br>**Ch 02 · Roots of Equations**: Complex Newton fractal basins for $z^3 - 1 = 0$ and linear, superlinear, quadratic, and cubic convergence orders | [<img src="docs/images/multigrid.png" width="430" alt="2D Poisson heated plate and grid-independent geometric multigrid V-cycle convergence">](notebooks/05_iterative_methods_and_multigrid.ipynb)<br>**Ch 05 · Iterative Methods & Multigrid**: 2D Poisson temperature field and grid-independent V-cycle contraction across `225`–`16,129` unknowns |
| [<img src="docs/images/svd_low_rank.png" width="430" alt="Eckart-Young low-rank SVD field approximations and singular value decay">](notebooks/06_eigenvalues_and_the_svd.ipynb)<br>**Ch 06 · Eigenvalues & SVD**: Rank-1 and Rank-6 Eckart–Young reconstructions alongside singular spectrum and exact Frobenius tail error | [<img src="docs/images/runge.png" width="430" alt="Runge phenomenon on 15 equispaced vs Chebyshev nodes and supremum error scaling">](notebooks/07_interpolation_and_approximation.ipynb)<br>**Ch 07 · Interpolation & Approximation**: Runge boundary oscillation on equispaced nodes vs. geometric convergence on Chebyshev nodes |
| [<img src="docs/images/convergence_orders.png" width="430" alt="Finite-difference truncation vs round-off V-curve, complex-step differentiation, and quadrature convergence">](notebooks/10_numerical_differentiation_and_integration.ipynb)<br>**Ch 10 · Differentiation & Quadrature**: Finite-difference V-curve vs. subtraction-free complex step and $\mathcal{O}(N^{-2})$, $\mathcal{O}(N^{-4})$, and spectral quadrature | [<img src="docs/images/stability_regions.png" width="430" alt="Explicit Runge-Kutta stability regions and radiative-convective cooling fin temperature profile">](notebooks/13_stiffness_and_stability.ipynb)<br>**Ch 13–14 · Stiff Stability & Radiating-Fin BVP**: Explicit RK1–RK4 stability domains and [Ch 14](notebooks/14_boundary_value_problems_and_spectral_methods.ipynb) nonlinear $T^4$ radiative-convective fin BVP |

## Course Curriculum (18 Chapters + 18 Worked Solutions)

Every chapter follows a six-part *Learning by Computing* blueprint (*Learning Objectives*, *Physical Principles and Mathematical Formulation*, *Inside the Algorithm*, *Library Workflow and Publication Visuals*, *Summary and `<details>` Self-Check Questions*, and `[Verify]` / `[Diagnose]` / `[Extend]` *Exercises*) and runs standalone locally or in Google Colab via [`notebooks/README.md`](notebooks/README.md) and [`solutions/README.md`](solutions/README.md).

| Ch | Chapter Notebook | Worked Solutions | Core Concepts & Engineering Case Study |
|:-:|---|:-:|---|
| **Part&nbsp;I** | **Floating-Point Arithmetic, Roots & Nonlinear Systems** | | |
| 00 | [Python for Numerical Computing](notebooks/00_python_for_numerical_computing.ipynb) | [Solutions&nbsp;00](solutions/00_solutions.ipynb) | Vectorised NumPy array operations, $\frac{2}{3}n^3$ vs. $2n^2$ flop scaling, convergence histories & `observed_order`, composite quadrature refinement, and sensor fault auditing on `fin_temperatures.csv` |
| 01 | [Floating-Point Arithmetic and Error Analysis](notebooks/01_floating_point_and_error_analysis.ipynb) | [Solutions&nbsp;01](solutions/01_solutions.ipynb) | IEEE 754 `binary64` bit layout, signed ULP distance, subtractive cancellation, problem conditioning $\kappa$, Kahan/Neumaier/pairwise summation, Welford variance, and Wilkinson's polynomial |
| 02 | [Roots of Equations](notebooks/02_roots_of_equations.ipynb) | [Solutions&nbsp;02](solutions/02_solutions.ipynb) | Bisection, Illinois Regula Falsi, Brent–Dekker, Newton/secant/Steffensen/Halley orders, multiple roots, Laguerre polynomial roots, Kepler's orbit, Van der Waals $\mathrm{CO}_2$, and Colebrook pipe friction |
| 03 | [Systems of Nonlinear Equations](notebooks/03_nonlinear_systems.ipynb) | [Solutions&nbsp;03](solutions/03_solutions.ipynb) | Multivariate Newton & finite-difference Jacobians, Armijo backtracking line search, Broyden's rank-one update, natural-parameter & homotopy continuation, and Grashof four-bar linkage kinematics |
| **Part&nbsp;II** | **Direct, Iterative & Spectral Linear Algebra** | | |
| 04 | [Linear Systems: Direct Methods, Structure, and Conditioning](notebooks/04_linear_systems_direct_methods.ipynb) | [Solutions&nbsp;04](solutions/04_solutions.ipynb) | Doolittle $\mathbf{P}\mathbf{A} = \mathbf{L}\mathbf{U}$ pivoting & growth factor, Cholesky, $\mathbf{L}\mathbf{D}\mathbf{L}^\top$, $\mathcal{O}(n)$ Thomas solver, Hager–Higham $\kappa_1$, Rigal–Gaches backward error, iterative refinement, and six-bay Pratt truss bridge (`truss_nodes.csv`, `truss_members.csv`) |
| 05 | [Iterative Methods, Krylov Subspaces, and Geometric Multigrid](notebooks/05_iterative_methods_and_multigrid.ipynb) | [Solutions&nbsp;05](solutions/05_solutions.ipynb) | Jacobi, Gauss–Seidel, and Young's optimal SOR spectral radii, `IC(0)`-preconditioned CG, restarted GMRES, BiCGSTAB, and $\mathcal{O}(N)$ 2D heated-plate geometric multigrid V-cycles |
| 06 | [Eigenvalue Problems and the Singular Value Decomposition](notebooks/06_eigenvalues_and_the_svd.ipynb) | [Solutions&nbsp;06](solutions/06_solutions.ipynb) | Gershgorin discs, power/inverse/Rayleigh-quotient iteration, Hessenberg reduction & Wilkinson-shifted QR, cyclic Jacobi, SVD, Eckart–Young field compression, four-storey shear-building modes, and multi-sensor PCA |
| **Part&nbsp;III** | **Approximation, Data Fitting & Fast Fourier Transforms** | | |
| 07 | [Interpolation, Splines, and Uniform Approximation](notebooks/07_interpolation_and_approximation.ipynb) | [Solutions&nbsp;07](solutions/07_solutions.ipynb) | Barycentric Lagrange & Chebyshev nodes, Lebesgue constants & Runge's phenomenon, Clenshaw recurrence, $C^2$ cubic splines, 2 MW wind-turbine power curve (`power_curve.csv`) via monotone PCHIP, B-splines, Remez minimax, and 2D RBFs |
| 08 | [Least Squares, Parameter Estimation, and Uncertainty Quantification](notebooks/08_least_squares_and_data_fitting.ipynb) | [Solutions&nbsp;08](solutions/08_solutions.ipynb) | Vandermonde $\kappa^2$ instability vs. Householder QR and SVD, heteroscedastic WLS & Gauss–Markov covariance, Ramberg–Osgood tensile fitting (`stress_strain.csv`), and ODE-embedded batch kinetics (`reaction_kinetics.csv`) via Levenberg–Marquardt |
| 09 | [Fourier Analysis and the Fast Fourier Transform](notebooks/09_fourier_analysis_and_the_fft.ipynb) | [Solutions&nbsp;09](solutions/09_solutions.ipynb) | DFT, Cooley–Tukey radix-2 and Bluestein chirp-z FFTs, rectangular/Hann/Hamming/flat-top windows, Nyquist aliasing, gearbox tooth-fault & aliased bearing diagnosis (`gearbox_vibration.csv`), and periodic spectral differentiation |
| **Part&nbsp;IV** | **Numerical Calculus, Automatic Differentiation & Optimization** | | |
| 10 | [Numerical Differentiation and Integration](notebooks/10_numerical_differentiation_and_integration.ipynb) | [Solutions&nbsp;10](solutions/10_solutions.ipynb) | Fornberg weights & truncation/round-off V-curve, complex-step & forward/reverse AD, Golub–Welsch Gauss, adaptive Gauss–Kronrod, tanh–sinh wall-singular turbulent pipe flow, and 8D Halton QMC truss reliability |
| 11 | [Optimisation](notebooks/11_optimisation.ipynb) | [Solutions&nbsp;11](solutions/11_solutions.ipynb) | Wolfe line search, steepest-descent zigzag, modified & dogleg trust-region Newton, BFGS/L-BFGS, KKT conditions, augmented Lagrangian & equality SQP on minimum-weight tubular steel column design, and Mehrotra interior-point LP |
| **Part&nbsp;V** | **Initial-Value, Stiff & Boundary-Value Differential Equations** | | |
| 12 | [Initial-Value Problems](notebooks/12_initial_value_problems.ipynb) | [Solutions&nbsp;12](solutions/12_solutions.ipynb) | Butcher order conditions, embedded Dormand–Prince 5(4) PI step control & cubic Hermite dense output, adaptive Kepler orbits, drag-projectile event location, Adams PECE, and 200-orbit symplectic Störmer–Verlet energy conservation |
| 13 | [Stiff Systems and Numerical Stability](notebooks/13_stiffness_and_stability.ipynb) | [Solutions&nbsp;13](solutions/13_solutions.ipynb) | Dahlquist test equation & stability functions $R(h\lambda)$, multistep boundary locus, `BDF1`–`BDF6`, trapezoidal stiff ringing vs. L-stable adaptive Radau IIA on nine-decade Robertson chemical kinetics and method-of-lines heat stiffness |
| 14 | [Boundary-Value Problems and Spectral Collocation](notebooks/14_boundary_value_problems_and_spectral_methods.ipynb) | [Solutions&nbsp;14](solutions/14_solutions.ipynb) | Ghost-point Robin finite differences, 600 K convective-radiative cooling fin & Bratu thermal ignition bifurcation (Newton–Thomas vs. secant shooting), variable-rigidity Sturm–Liouville buckling, and Chebyshev spectral collocation |
| **Part&nbsp;VI** | **Partial Differential Equations, Finite Elements & Capstone** | | |
| 15 | [Parabolic and Hyperbolic PDEs: Diffusion, Waves, and Shocks](notebooks/15_parabolic_and_hyperbolic_pdes.ipynb) | [Solutions&nbsp;15](solutions/15_solutions.ipynb) | Parabolic $\theta$ scheme & von Neumann amplification, Rannacher damping & 2D ADI, 10 km river pollutant-spill advection with Sweby TVD flux limiters, 1D wave CFL limit, and conservative Godunov Riemann flux for Burgers shocks |
| 16 | [Elliptic PDEs and the Finite Element Method](notebooks/16_elliptic_pdes_and_finite_elements.ipynb) | [Solutions&nbsp;16](solutions/16_solutions.ipynb) | 2D structured Laplace/Poisson scaling, 1D linear/quadratic Lagrange weak form, Hermite cubic Euler–Bernoulli beams, and 2D $P_1$ triangular Galerkin FEM for Saint-Venant torsion of a square steel shaft |
| 17 | [Capstone Project: Data-Driven Design and Validation of a Cooling Fin](notebooks/17_project_designing_a_cooling_fin.ipynb) | [Solutions&nbsp;17](solutions/17_solutions.ipynb) | Outlier auditing `fin_temperatures.csv` & nonlinear least-squares convective calibration, stiff `BDF2` transient validation against `fin_transient.csv`, augmented-Lagrangian minimum-mass 5 W fin design, and Hermite FEM cantilever resonance clearance |

Mathematical derivations, notation tables, and primary references are collected in [`docs/THEORY.md`](docs/THEORY.md), [`docs/notation.md`](docs/notation.md), and [`docs/references.md`](docs/references.md).

## Package Architecture (`src/engnumeric/`)

| Module | Responsibility |
|---|---|
| `floating` | IEEE 754 `binary64` bit decomposition/composition, machine epsilon, unit roundoff, ULP spacing & signed ULP distance, Kahan/Neumaier/pairwise/exact summation, cancellation-free quadratic roots, `log_sum_exp` & `softmax`, Welford online variance, relative condition number, `observed_order`, Aitken $\Delta^2$, Richardson extrapolation |
| `roots` | Bisection, Regula Falsi & Illinois modification, Brent, secant, Newton (with multiplicity), Steffensen, Halley, fixed-point, Muller, Horner evaluation & deflation, Laguerre & companion-matrix polynomial roots, Wilkinson polynomial & root conditioning, FD Jacobians, Armijo line-search Newton systems, Broyden, homotopy continuation |
| `linalg` | Doolittle `LU` (`none`, `partial`, and `complete` pivoting + growth factor), Cholesky, symmetric indefinite $\mathbf{L}\mathbf{D}\mathbf{L}^\top$, $\mathcal{O}(n)$ Thomas & general banded solvers, exact & Hager–Higham 1-norm condition estimation (`cond`, `condest`), Rigal–Gaches backward error, extended-precision iterative refinement, classical/modified Gram–Schmidt, Householder & Givens QR, linear least squares (`lstsq_qr`, `lstsq_normal`) |
| `iterative` | Jacobi, Gauss–Seidel, SOR & Young's optimal $\omega^{\ast}$, iteration matrices & spectral radii, Conjugate Gradients with Jacobi & Incomplete-Cholesky `IC(0)` preconditioning, right-preconditioned restarted GMRES & BiCGSTAB, 2D Poisson geometric multigrid V-cycles (`multigrid`) & Full Multigrid (`fmg`) |
| `eigen` | Gershgorin discs, power, inverse, and Rayleigh-quotient iteration, Householder Hessenberg reduction (real & complex), Wilkinson-shifted QR algorithm, cyclic Jacobi symmetric eigensolver, thin-QR-preconditioned one-sided Jacobi SVD, 2-norm condition number, Moore–Penrose `pinv`, Eckart–Young `low_rank`, `pca` |
| `approx` | Newton divided differences, second barycentric Lagrange formula, Chebyshev nodes/weights/series & Clenshaw evaluation, Lebesgue constants, natural/clamped/not-a-knot/periodic $C^2$ cubic splines, Cox–de Boor B-splines & least-squares B-spline fitting, cubic Hermite & monotone PCHIP, Remez minimax polynomial exchange, scattered-data radial basis functions (`rbf`) |
| `fourier` | Direct DFT, radix-2 Cooley–Tukey FFT/IFFT, arbitrary-length Bluestein chirp-z FFT/IFFT, rectangular/Hann/Hamming/flat-top windows, coherent-gain-corrected one-sided `amplitude_spectrum`, Nyquist `alias_frequency`, FFT linear/circular convolution, periodic spectral differentiation & exact Fourier heat propagation, FFT Chebyshev coefficients |
| `differentiation` | Arbitrary-stencil Fornberg weights (`fd_weights`), forward/backward/central differences, truncation-vs-roundoff `optimal_step`, Richardson derivative extrapolation, subtraction-free `complex_step`, forward-mode `Dual` numbers (`derivative`, `jacobian_forward`, `gradient_forward`), reverse-mode `Var` computation graph (`gradient_reverse`) |
| `quadrature` | Composite midpoint/trapezoid/Simpson rules, Romberg table, Golub–Welsch Gauss–Legendre/Chebyshev/Laguerre/Hermite rules, adaptive Simpson & QUADPACK Gauss–Kronrod `G7`–`K15`, Clenshaw–Curtis, double-exponential `tanh_sinh`, algebraic `semi_infinite` mapping, 2D tensor Gauss, Monte Carlo, van der Corput / Halton quasi-Monte Carlo |
| `optimize` | Golden-section & Brent 1D minimization, Armijo backtracking & strong Wolfe zoom line searches, steepest descent, modified & dogleg trust-region Newton, Fletcher–Reeves / Polak–Ribière+ nonlinear CG, BFGS & L-BFGS, Nelder–Mead, Gauss–Newton & Levenberg–Marquardt, quadratic penalty, augmented Lagrangian, equality SQP & KKT residuals, Mehrotra primal–dual interior-point LP (standard & inequality forms), simulated annealing, differential evolution (`grad_fd` / `hess_fd` fallbacks) |
| `ode` | Explicit `RK1`–`RK4` & 3/8-rule tableaux, algebraic order conditions, stability functions & A-stability/stiff-decay checks, embedded Dormand–Prince 5(4) (`dopri45`) with PI control, Hermite dense output & event location, implicit Backward Euler / midpoint / Gauss–Legendre 4 / order-5 Radau IIA (`implicit_rk` & adaptive `radau_adaptive`), Adams PECE, Gear `BDF1`–`BDF6`, trapezoidal rule, multistep boundary locus, symplectic Euler & Störmer–Verlet |
| `bvp` | Second-order central FD with ghost-point Robin conditions (`linear_fd`), damped Newton–Thomas nonlinear FD (`nonlinear_fd`), Dormand–Prince secant `shooting`, symmetric tridiagonal Sturm–Liouville eigenmodes, Chebyshev differentiation matrix (`cheb`) & spectral collocation (`spectral_bvp`) |
| `pde` | 1D parabolic $\theta$ heat solver (FTCS, Crank–Nicolson, Rannacher `rannacher=True` startup, Backward Euler) & von Neumann `amplification`, 2D Peaceman–Rachford ADI diffusion, residual-checked 2D Laplace/Poisson (`jacobi`, `gauss_seidel`, `sor`), 1D leapfrog wave solver, 1D Sweby TVD flux-limited advection (`upwind`, `lax_wendroff`, `minmod`, `superbee`, `van_leer`, `mc`) & conservative Godunov Burgers solver |
| `fem` | 1D linear & quadratic Lagrange Galerkin `solve_1d` (Dirichlet/Neumann/Robin BCs) & 3-point Gauss `errors_1d`, Hermite cubic Euler–Bernoulli `beam` & generalized `beam_modes`, 2D direct-stiffness planar `truss`, structured `unit_square_mesh`, 2D linear triangular `poisson_p1` (constant or spatial `kappa(x, y)`), 7-point degree-5 Dunavant `errors_2d` for $L^2$ and $H^1$ error norms |
| `datasets` | Pure-NumPy CSV loader (`datasets.load`), catalog helpers (`path`, `available`, `describe`), and 8 `[SYNTHETIC TEACHING DATASET]` CSV logs (`fin_temperatures.csv`, `fin_transient.csv`, `gearbox_vibration.csv`, `power_curve.csv`, `reaction_kinetics.csv`, `stress_strain.csv`, `truss_nodes.csv`, `truss_members.csv`) |
| `plotting` | Lazy-loaded Matplotlib publication styling (`josey2024` 14-stop *Nature* diverging palette, 4-spine boxed axes, 4-side inward ticks, `figure`, `panel_label`, `slope_triangle`) |

## Installation

```bash
# Core pure-NumPy package only
pip install "engnumeric @ git+https://github.com/ktwyw/engnumeric.git"

# With Matplotlib, SciPy, pandas, and JupyterLab for running the 36 notebooks
pip install "engnumeric[notebooks] @ git+https://github.com/ktwyw/engnumeric.git"

# Editable development install + full verification suite
git clone https://github.com/ktwyw/engnumeric.git
cd engnumeric
pip install -e ".[dev,book]"
ruff check .
pytest -q
python docs/validate.py --strict
python tools/build_notebooks.py --check
python tools/check_notebooks.py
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

- **Code** (`src/engnumeric/*.py`, `tests/`, `tools/`, `lessons/`, `solution_lessons/`): MIT ([`LICENSE`](LICENSE))
- **Text, figures, notebook outputs, and synthetic teaching datasets** (`docs/`, `notebooks/`, `solutions/`, `src/engnumeric/data/*.csv`): CC BY 4.0 ([`DATA_LICENSE.md`](DATA_LICENSE.md))
