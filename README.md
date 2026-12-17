<div align="center">

# Numerical Methods in Engineering from Scratch in Python

## Floating-point arithmetic, linear and spectral algebra, approximation, optimization, differential equations and finite elements, built in pure NumPy

**An open textbook of 36 executed notebooks — 18 chapters and 18 worked-solution tutorials — where every solver is written out in dependency-free NumPy and verified against analytical solutions, exact invariants, or independent reference algorithms.**

[![book](https://github.com/ktwyw/engnumeric/actions/workflows/book.yml/badge.svg)](https://ktwyw.github.io/engnumeric/)
[![tests](https://github.com/ktwyw/engnumeric/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/engnumeric/actions/workflows/tests.yml)
[![validation](https://img.shields.io/badge/validation-400%2F400%20checks-brightgreen)](docs/VALIDATION.md)
[![notebooks](https://img.shields.io/badge/notebooks-18%20chapters%20%2B%2018%20solutions-007ec6)](#whats-inside)
[![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](pyproject.toml)
[![code license](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![content license](https://img.shields.io/badge/text%20%26%20figures-CC%20BY%204.0-lightgrey)](DATA_LICENSE.md)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--8488--9833-a6ce39)](https://orcid.org/0000-0002-8488-9833)

<a href="https://ktwyw.github.io/engnumeric/">
  <img src="docs/images/hero.gif" width="680" alt="Explicit FTCS heat solver blowing up at Fourier number r = 0.52 just past the von Neumann limit r = 0.5, side by side with unconditionally stable Crank-Nicolson">
</a>

<sub>Left: explicit FTCS diffusion at Fourier number $r = \alpha\Delta t / \Delta x^2 = 0.52$, just $4\%$ past the von Neumann barrier $r = 1/2$; the Nyquist grid mode has amplification factor $\lvert 1 - 4r\rvert = 1.08 > 1$ and blows up from $10^{-6}$ initial perturbations within $240$ steps. Right: Crank–Nicolson at the same step size $r = 0.52$ with $\lvert g\rvert \le 1$, remaining smooth and damped ([Chapter 15](notebooks/15_parabolic_and_hyperbolic_pdes.ipynb), <code>tools/make_images.py</code>).</sub>

**Read the interactive book:** [**https://ktwyw.github.io/engnumeric/**](https://ktwyw.github.io/engnumeric/)

</div>

Engineering computation turns physical conservation laws, constitutive equations, and design constraints into finite-precision arithmetic. Black-box routines are reliable until ill-conditioning erases all $53$ significand bits without raising an exception, subtractive cancellation causes smaller step sizes to lose accuracy, or a $4\%$ step increase crosses a spectral stability boundary. This book develops numerical methods from first principles across **18 chapters in six parts**, each stored as an executed notebook with **numbered figure captions and three graded exercises**, paired with **18 executed worked-solution tutorials** in [`solutions/`](solutions/), a self-contained pure-NumPy library (**`engnumeric`**, `dependencies = ["numpy>=1.24"]`), an [atlas of 24 core numerical methods](docs/atlas.md), an [18-week semester syllabus](docs/syllabus.md), and **[118 primary references](docs/references.md)**.

> **Start in 60 seconds:** open [Chapter 01](notebooks/01_floating_point_and_error_analysis.ipynb) directly on GitHub (all 36 notebooks are stored executed with outputs) to inspect raw IEEE 754 `binary64` sign, exponent, and mantissa bits and watch naive one-pass sample variance return a negative variance on shifted sensor data while Welford's recurrence stays exact.

> **Status:** version `1.2.1`. All 18 chapters and 18 worked-solution notebooks are complete, executed, and checked against 400 automated verification tests.

> **Looking for a single-method, plain-loop introduction first?** Start with [**`numerical-methods-101`**](https://github.com/ktwyw/numerical-methods-101) ([interactive book](https://ktwyw.github.io/numerical-methods-101/)): 15 focused lessons teaching one method per notebook with explicit `for`/`while` loops and side-by-side `SciPy` calls before moving to the matrix factorizations, stiff integrators, and spectral/FEM solvers in `engnumeric`.

## Why this book?

- **No black boxes.** Every solver in `src/engnumeric/` — IEEE 754 bit decomposition, safeguarded Brent root-finding, Doolittle LU with complete pivoting and Hager–Higham condition estimation, Incomplete-Cholesky preconditioned CG, right-preconditioned GMRES and BiCGSTAB, geometric multigrid V-cycles and Full Multigrid, Wilkinson-shifted Hessenberg QR, QR-preconditioned Jacobi SVD, barycentric Chebyshev and Remez minimax approximation, Cooley–Tukey and Bluestein chirp-z FFTs, complex-step and forward/reverse automatic differentiation, Golub–Welsch and double-exponential tanh–sinh quadrature, BFGS/L-BFGS, SQP and Mehrotra interior-point LP, Dormand–Prince 5(4), `BDF1`–`BDF6`, adaptive L-stable Radau IIA, Sweby TVD flux limiters, and 1D/2D Galerkin finite elements — is written in readable NumPy, and every chapter first builds a 15–40 line minimal prototype before calling the library.
- **Every result is checked independently.** Computed numbers are tested against exact bit or rational identities, analytical solutions, asymptotic convergence rates, conservation invariants, coordinate-rotation and unit-scaling symmetries, and `scipy` / LAPACK / QUADPACK / HiGHS reference routines in [`docs/VALIDATION.md`](docs/VALIDATION.md).
- **Each chapter diagnoses a failure mode.** Every chapter's `[Diagnose]` exercise constructs a concrete breakdown of a common shortcut: Regula Falsi stalling on one bracket endpoint, unpivoted LU failing on a $10^{-20}$ pivot, Vandermonde normal equations squaring $\kappa(\mathbf{A})$ past $1/\varepsilon_{\text{mach}}$, equispaced polynomial interpolation diverging via Runge's phenomenon, finite differences hitting the round-off V-curve, trapezoidal stiff ringing, or second-order Lax–Wendroff generating Gibbs oscillations at a step front.
- **Engineering case studies end to end.** Methods are motivated and tested on physical problems with SI units: Colebrook turbulent pipe friction, four-bar linkage kinematics, a six-bay Pratt truss bridge, a 2 MW wind-turbine power curve, ODE-embedded batch chemical kinetics, gearbox tooth-fault vibration aliasing, nine-decade Robertson stiff kinetics, radiative-convective cooling fins, Saint-Venant shaft torsion, and a multi-physics cooling-fin design capstone.
- **Transparent data provenance.** The eight CSV tables in `src/engnumeric/data/` are deterministic synthetic teaching datasets generated by [`tools/make_course_data.py`](tools/make_course_data.py) and explicitly tagged `[SYNTHETIC TEACHING DATASET]` in every header so synthetic measurements are never confused with archival laboratory logs.

## What the checks show

<div align="center">
<a href="docs/VALIDATION.md">
  <img src="docs/images/checks_overview.png" width="720" alt="Stratified 400-check verification pass counts across 15 numerical domains alongside spectral vs algebraic convergence rates">
</a>
</div>

Representative benchmarks drawn from the chapters, worked solutions, and [`docs/VALIDATION.md`](docs/VALIDATION.md):

| Check | Computed | Reference | Agreement |
|---|---|---|---|
| Shifted sample variance on $10^9 + [4, 7, 13, 16]$ ([Ch 01](notebooks/01_floating_point_and_error_analysis.ipynb)) | Welford `30.0` (naive `-170.67`) | `30` | exact (`0` error; naive negative) |
| Sum of $10^6$ copies of `0.1` ([Ch 01](notebooks/01_floating_point_and_error_analysis.ipynb)) | Kahan `100000.0` (naive `100000.0000013329`) | `100000` | `0` ULPs vs. $1.33 \times 10^{-6}$ drift |
| Colebrook Darcy factor at $\mathrm{Re} = 10^5$, $\varepsilon/D = 10^{-4}$ ([Ch 02](notebooks/02_roots_of_equations.ipynb)) | `0.0185138661` in `9` Brent steps | residual $\lvert f\rvert = 2.66 \times 10^{-15}$ | 15 digits |
| Wilkinson $n = 20$ pivot growth factor ([Ch 04](notebooks/04_linear_systems_direct_methods.ipynb)) | complete `2.0000` (partial `524288`) | $2$ vs. $2^{19}$ | exact |
| 2D Poisson V-cycles from $15^2$ to $127^2$ unknowns, `tol = 1e-10` ([Ch 05](notebooks/05_iterative_methods_and_multigrid.ipynb)) | `13, 13, 13, 14` cycles | $\mathcal{O}(1)$ grid-independent count | $\le 14$ V-cycles across $72\times$ DOF growth |
| Thin-QR-preconditioned tall SVD on $120 \times 8$ matrix ([Ch 06](notebooks/06_eigenvalues_and_the_svd.ipynb)) | $\lVert\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top - \mathbf{A}\rVert_2$ | `0` | $5.52 \times 10^{-14}$ |
| Remez degree-4 minimax polynomial on $e^x$, $[-1, 1]$ ([Ch 07](notebooks/07_interpolation_and_approximation.ipynb)) | $\lVert p_4 - e^x\rVert_\infty = 5.466676 \times 10^{-4}$ | levelled $\lvert E\rvert = 5.466676 \times 10^{-4}$ | equioscillation to 7 digits |
| Bluestein chirp-z FFT at prime length $N = 97$ ([Ch 09](notebooks/09_fourier_analysis_and_the_fft.ipynb)) | $\max\lvert\text{FFT} - \text{DFT}\rvert$ | `0` | $4.57 \times 10^{-13}$ |
| Complex-step derivative at $h = 10^{-100}$ vs. `Dual` AD at $x = 0.7$ ([Ch 10](notebooks/10_numerical_differentiation_and_integration.ipynb)) | `3.520083292984753` | `3.520083292984753` | `0.0` difference |
| Double-exponential `tanh_sinh` on $\int_0^1 (\ln x / \sqrt{x})\ \mathrm{d}x$ ([Ch 10](notebooks/10_numerical_differentiation_and_integration.ipynb)) | `-4.000000000000000` (`73` evals) | `-4` | `0.0` error |
| BFGS minimization on Rosenbrock from `[-1.2, 1.0]` ([Ch 11](notebooks/11_optimisation.ipynb)) | `[1.0, 1.0]` in `36` iterations | `[1, 1]` | $4.97 \times 10^{-16}$ |
| Symplectic Störmer–Verlet over `200` Kepler orbits, $e = 0.6$ ([Ch 12](notebooks/12_initial_value_problems.ipynb)) | $\lvert\Delta E\rvert_{\max} = 1.49 \times 10^{-3}$ | bounded Hamiltonian oscillation | zero secular drift |
| Stiff Robertson kinetics $t \in [0, 10^5]\ \text{s}$ via `ode.radau_adaptive` ([Ch 13](notebooks/13_stiffness_and_stability.ipynb)) | `166` steps, $\lvert\sum y_i - 1\rvert$ | mass conservation `0` | $4.44 \times 10^{-16}$ |
| Chebyshev spectral collocation at $N = 16$ on $u'' = -\pi^2\sin(\pi x)$ ([Ch 14](notebooks/14_boundary_value_problems_and_spectral_methods.ipynb)) | $\max\lvert u_N - \sin(\pi x)\rvert$ | `0` | $2.70 \times 10^{-12}$ |
| Square-pulse advection over 1 period via `van-leer` TVD ([Ch 15](notebooks/15_parabolic_and_hyperbolic_pdes.ipynb)) | $\mathrm{TV} = 2.0000$ (Lax–Wendroff `3.6256`) | initial $\mathrm{TV} = 2.0000$ | monotone TVD bound satisfied |
| Cantilever Hermite beam fundamental $\omega_1\sqrt{\rho A L^4 / (EI)}$, `20` elements ([Ch 16](notebooks/16_elliptic_pdes_and_finite_elements.ipynb)) | `3.51601546` | $(1.87510407)^2 = 3.51601527$ | $5.3 \times 10^{-8}$ relative |

Every push runs **400 automated checks** across 15 domains in [`docs/VALIDATION.md`](docs/VALIDATION.md), generated by `python docs/validate.py --strict` and repeated inside `pytest`:

| Domain Group | Domains in [`docs/VALIDATION.md`](docs/VALIDATION.md) | Checks | Representative Invariants & Benchmarks |
|---|---|---:|---|
| **Floating-Point, Roots & Linear Algebra** | Floating point (`26`), Roots of equations (`36`), Direct linear systems (`33`), Iterative methods (`26`), Eigenvalues & SVD (`27`) | `148 / 148` | IEEE 754 `binary64` bit layout & subnormal ULP spacing; Kahan summation; Colebrook, Laguerre & Durand–Kerner polynomial roots; exact rational solves, Householder $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$ & Rigal–Gaches backward error; `IC(0)`-PCG, GMRES, BiCGSTAB & `fmg`; Hessenberg QR & QR-preconditioned Jacobi SVD |
| **Approximation, FFT, Calculus & Optimisation** | Interpolation & approximation (`29`), Fourier analysis (`20`), Differentiation (`16`), Quadrature (`28`), Optimisation (`43`) | `136 / 136` | Barycentric Chebyshev, $C^2$ & periodic splines, B-splines, PCHIP, Remez minimax & RBFs; Parseval energy & Bluestein prime-length FFT; complex-step & forward/reverse AD; Golub–Welsch degree $2n - 1$ exactness, `G7`–`K15`, tanh–sinh & Halton QMC; dogleg Newton, L-BFGS, FD-Jacobian Gauss–Newton/LM, SQP & Mehrotra LP vs. `scipy.optimize` |
| **ODEs, BVPs, PDEs, FEM & Invariance** | Initial-value problems (`42`), Boundary-value problems (`12`), Partial differential equations (`30`), Finite elements (`25`), Invariance & parity (`7`) | `116 / 116` | Dormand–Prince 5(4), symplectic Kepler invariants, `BDF1`–`BDF6` & adaptive Radau IIA on Robertson kinetics to $t = 10^5$; Chebyshev spectral BVPs; von Neumann $r = \frac{1}{2}$ & CFL $\lvert\nu\rvert \le 1$ thresholds, Rannacher positivity, 2D multigrid Laplace & Sweby TVD bounds; Iron's $P_1$ patch test for constant and spatial $\kappa(x, y)$, Dunavant $L^2$ / $H^1$ rates & $37^\circ$ rotation invariance |
| **Total** | **All 15 verification domains (`seed = 2026`)** | **`400 / 400`** | **Zero tolerances loosened; verified in CI via `python docs/validate.py --check` and `pytest`** |

## Gallery

One figure extracted directly from each of the 18 executed chapters (`tools/make_readme_gallery.py`). Click any panel to open its chapter notebook:

| | |
|---|---|
| [<img src="docs/images/gallery_00.png" width="420" alt="Chapter 00: Vectorised NumPy flop scaling and composite trapezoid convergence on cooling-fin data">](notebooks/00_python_for_numerical_computing.ipynb)<br>**Ch 00 · Python for Numerical Computing**: Empirical $\frac{2}{3}n^3$ vs. $2n^2$ matrix scaling and $\mathcal{O}(h^2)$ trapezoid refinement | [<img src="docs/images/gallery_01.png" width="420" alt="Chapter 01: Catastrophic cancellation near x = 0 and Kahan vs naive summation drift">](notebooks/01_floating_point_and_error_analysis.ipynb)<br>**Ch 01 · Floating-Point & Error Analysis**: Subtractive cancellation in $(1 - \cos x)/x^2$ and Kahan vs. naive summation ULP growth |
| [<img src="docs/images/gallery_02.png" width="420" alt="Chapter 02: Scalar root-finding convergence orders and complex Newton basins">](notebooks/02_roots_of_equations.ipynb)<br>**Ch 02 · Roots of Equations**: Linear, superlinear, quadratic, and cubic convergence orders alongside complex Newton fractal basins | [<img src="docs/images/gallery_03.png" width="420" alt="Chapter 03: Globalised Newton vs Broyden convergence and four-bar linkage homotopy branches">](notebooks/03_nonlinear_systems.ipynb)<br>**Ch 03 · Systems of Nonlinear Equations**: Armijo line-search Newton vs. Broyden and Grashof four-bar linkage continuation |
| [<img src="docs/images/gallery_04.png" width="420" alt="Chapter 04: Six-bay Pratt truss deformed equilibrium and Hilbert matrix conditioning loss">](notebooks/04_linear_systems_direct_methods.ipynb)<br>**Ch 04 · Direct Linear Systems**: Six-bay Pratt truss axial forces and digit loss $\log_{10}\kappa(\mathbf{H} _ n)$ with iterative refinement | [<img src="docs/images/gallery_05.png" width="420" alt="Chapter 05: Stationary vs Krylov vs geometric multigrid convergence and 2D heated plate">](notebooks/05_iterative_methods_and_multigrid.ipynb)<br>**Ch 05 · Iterative Methods & Multigrid**: Jacobi, SOR, `IC(0)`-PCG, and grid-independent geometric multigrid V-cycles |
| [<img src="docs/images/gallery_06.png" width="420" alt="Chapter 06: Four-storey shear-building eigenmodes and Eckart-Young low-rank SVD decay">](notebooks/06_eigenvalues_and_the_svd.ipynb)<br>**Ch 06 · Eigenvalues & the SVD**: Shear-building vibrational mode shapes and Eckart–Young low-rank singular-value decay | [<img src="docs/images/gallery_07.png" width="420" alt="Chapter 07: Runge boundary oscillation vs Chebyshev interpolation and monotone PCHIP power curve">](notebooks/07_interpolation_and_approximation.ipynb)<br>**Ch 07 · Interpolation & Approximation**: Runge oscillation vs. Chebyshev nodes and monotone PCHIP on a 2 MW turbine power curve |
| [<img src="docs/images/gallery_08.png" width="420" alt="Chapter 08: Normal-equation conditioning breakdown vs Householder QR and ODE-embedded kinetics">](notebooks/08_least_squares_and_data_fitting.ipynb)<br>**Ch 08 · Least Squares & Data Fitting**: Normal-equation $\kappa^2$ breakdown vs. QR/SVD and Levenberg–Marquardt batch kinetics | [<img src="docs/images/gallery_09.png" width="420" alt="Chapter 09: Hann vs rectangular spectral leakage and gearbox fault vibration diagnostics">](notebooks/09_fourier_analysis_and_the_fft.ipynb)<br>**Ch 09 · Fourier Analysis & the FFT**: Windowed spectral-leakage suppression and gearbox tooth-fault aliasing diagnostics |
| [<img src="docs/images/gallery_10.png" width="420" alt="Chapter 10: Finite-difference V-curve vs complex-step AD and spectral Gauss/tanh-sinh quadrature">](notebooks/10_numerical_differentiation_and_integration.ipynb)<br>**Ch 10 · Differentiation & Quadrature**: Truncation/round-off V-curve vs. complex-step AD and Gauss / tanh–sinh convergence | [<img src="docs/images/gallery_11.png" width="420" alt="Chapter 11: Steepest-descent zigzag vs BFGS on Rosenbrock and minimum-mass column design space">](notebooks/11_optimisation.ipynb)<br>**Ch 11 · Optimisation**: Steepest-descent zigzag vs. BFGS curvature tracking and KKT-constrained tubular column design |
| [<img src="docs/images/gallery_12.png" width="420" alt="Chapter 12: Adaptive Dormand-Prince Kepler orbit step sizing and symplectic Verlet energy conservation">](notebooks/12_initial_value_problems.ipynb)<br>**Ch 12 · Initial-Value Problems**: Adaptive Dormand–Prince 5(4) Kepler orbit steps and 200-orbit symplectic Störmer–Verlet energy bounds | [<img src="docs/images/gallery_13.png" width="420" alt="Chapter 13: Explicit RK stability domains and nine-decade stiff Robertson chemical kinetics">](notebooks/13_stiffness_and_stability.ipynb)<br>**Ch 13 · Stiff Systems & Stability**: Explicit RK1–RK4 stability regions and nine-decade Robertson kinetics via L-stable Radau IIA |
| [<img src="docs/images/gallery_14.png" width="420" alt="Chapter 14: Nonlinear radiative-convective cooling fin BVP and Chebyshev spectral convergence">](notebooks/14_boundary_value_problems_and_spectral_methods.ipynb)<br>**Ch 14 · BVPs & Spectral Collocation**: 600 K radiative-convective fin profile, Bratu bifurcation, and Chebyshev spectral convergence | [<img src="docs/images/gallery_15.png" width="420" alt="Chapter 15: Sweby TVD flux-limited river pollutant advection and Godunov Burgers shock formation">](notebooks/15_parabolic_and_hyperbolic_pdes.ipynb)<br>**Ch 15 · Parabolic & Hyperbolic PDEs**: Sweby TVD flux-limited river-spill advection and conservative Godunov Burgers shock steepening |
| [<img src="docs/images/gallery_16.png" width="420" alt="Chapter 16: 2D P1 triangular finite-element Saint-Venant shaft torsion and L2/H1 convergence slopes">](notebooks/16_elliptic_pdes_and_finite_elements.ipynb)<br>**Ch 16 · Elliptic PDEs & Finite Elements**: 2D $P_1$ Galerkin Saint-Venant shaft torsion and $\mathcal{O}(h^2)$ $L^2$ / $\mathcal{O}(h)$ $H^1$ rates | [<img src="docs/images/gallery_17.png" width="420" alt="Chapter 17: Cooling-fin thermocouple calibration, transient BDF2 validation, and modal resonance check">](notebooks/17_project_designing_a_cooling_fin.ipynb)<br>**Ch 17 · Capstone Cooling-Fin Design**: Outlier-audited thermocouple calibration, stiff `BDF2` transient validation, and FEM modal clearance |

## Installation

```bash
# Core pure-NumPy package only
pip install "engnumeric @ git+https://github.com/ktwyw/engnumeric.git"

# With Matplotlib, SciPy, pandas, and JupyterLab for running all 36 notebooks
pip install "engnumeric[notebooks] @ git+https://github.com/ktwyw/engnumeric.git"

# Editable development install + full verification suite
git clone https://github.com/ktwyw/engnumeric.git
cd engnumeric
pip install -e ".[dev,book]"
pytest -q
```

Every notebook also runs without prior installation: its setup cell adds `src/` when run inside a repository clone, or installs `engnumeric` automatically when opened in Google Colab (see [`notebooks/README.md`](notebooks/README.md) and [`solutions/README.md`](solutions/README.md)).

## Quick start

```python
import numpy as np
from engnumeric import bvp, differentiation, iterative, ode, quadrature, roots

# 1. Turbulent Colebrook friction factor at Re = 10^5, eps/D = 10^-4 via safeguarded Brent (Ch 02)
colebrook = lambda f: 1 / np.sqrt(f) + 2 * np.log10(1e-4 / 3.7 + 2.51 / (1e5 * np.sqrt(f)))
r = roots.brent(colebrook, 0.005, 0.08)
# round(r.x, 6) == 0.018514 in r.iterations == 9 steps

# 2. Geometric multigrid V-cycles on a 63x63 (3,969-unknown) 2D Poisson problem (Ch 05)
mg = iterative.multigrid(np.ones((63, 63)), 1 / 64, tol=1e-10)
# mg.iterations == 13 grid-independent V-cycles (mg.residuals[-1] == 8.56e-11)

# 3. Complex-step derivative & double-exponential tanh-sinh singular integral (Ch 10)
df = differentiation.complex_step(lambda z: np.exp(z) / (np.cos(z)**3 + np.sin(z)**3), 0.7)
q = quadrature.tanh_sinh(lambda x: np.log(x) / np.sqrt(x), 0.0, 1.0)
# round(df, 12) == 3.520083292985, q.value == -4.0 in q.evaluations == 73 points

# 4. Stiff nine-decade Robertson chemical kinetics via L-stable adaptive Radau IIA (Ch 13)
rob = lambda t, y: np.array([
    -0.04 * y[0] + 1e4 * y[1] * y[2],
    0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1]**2,
    3e7 * y[1]**2,
])
sol = ode.radau_adaptive(rob, (0.0, 1e5), np.array([1.0, 0.0, 0.0]), rtol=1e-6, atol=1e-10)
# sol.n_steps == 166 accepted steps; abs(sol.y[:, -1].sum() - 1.0) == 4.44e-16

# 5. Chebyshev spectral collocation on u'' = -pi^2 sin(pi x), u(-1) = u(1) = 0 with N = 16 (Ch 14)
zero = lambda x: np.zeros_like(x)
xb, ub = bvp.spectral_bvp(zero, zero, lambda x: -np.pi**2 * np.sin(np.pi * x), (0.0, 0.0), 16)
# max |ub - sin(pi * xb)| == 2.70e-12 on 17 Chebyshev nodes
```

## What's inside

Every chapter follows a six-part *Learning by Computing* blueprint (*Learning Objectives*, *Physical Principles and Mathematical Formulation*, *Inside the Algorithm*, *Library Workflow and Publication Visuals*, *Summary and `<details>` Self-Check Questions*, and `[Verify]` / `[Diagnose]` / `[Extend]` *Exercises*).

**Part I. Floating-Point Arithmetic, Roots and Nonlinear Systems**

| Chapter | Solutions | Topics & Case Study | Checked against |
|---|:-:|---|---|
| [00. Python for Numerical Computing](notebooks/00_python_for_numerical_computing.ipynb) | [Sol&nbsp;00](solutions/00_solutions.ipynb) | Vectorised NumPy arrays, $\frac{2}{3}n^3$ vs. $2n^2$ flop scaling, `observed_order`, composite quadrature, sensor auditing on `fin_temperatures.csv` | theoretical flop slopes; exact $\mathcal{O}(h^2)$ trapezoid ratio `4.0` |
| [01. Floating-Point Arithmetic and Error Analysis](notebooks/01_floating_point_and_error_analysis.ipynb) | [Sol&nbsp;01](solutions/01_solutions.ipynb) | IEEE 754 `binary64` bit layout, signed ULP distance, subtractive cancellation, conditioning $\kappa$, Kahan/Neumaier summation, Welford variance, Wilkinson's polynomial | exact `struct` bit patterns; `math.fsum`; analytical condition numbers |
| [02. Roots of Equations](notebooks/02_roots_of_equations.ipynb) | [Sol&nbsp;02](solutions/02_solutions.ipynb) | Bisection, Illinois Regula Falsi, Brent–Dekker, Newton/secant/Steffensen/Halley orders, Laguerre & Durand–Kerner roots, Kepler's orbit, Van der Waals $\mathrm{CO} _ 2$, Colebrook pipe friction | theoretical orders $1, \varphi, 2, 3$; `scipy.optimize.brentq`; exact polynomial roots |
| [03. Systems of Nonlinear Equations](notebooks/03_nonlinear_systems.ipynb) | [Sol&nbsp;03](solutions/03_solutions.ipynb) | Multivariate Newton & FD Jacobians, Armijo backtracking line search, Broyden's rank-one update, natural-parameter & homotopy continuation, Grashof four-bar linkage kinematics | geometric link-length closure $\lVert\mathbf{F}(\mathbf{x})\rVert_\infty < 10^{-12}$; two-branch assembly parity |

**Part II. Direct, Iterative and Spectral Linear Algebra**

| Chapter | Solutions | Topics & Case Study | Checked against |
|---|:-:|---|---|
| [04. Linear Systems: Direct Methods, Structure, and Conditioning](notebooks/04_linear_systems_direct_methods.ipynb) | [Sol&nbsp;04](solutions/04_solutions.ipynb) | Doolittle $\mathbf{P}\mathbf{A} = \mathbf{L}\mathbf{U}$ pivoting & growth factor, Cholesky, $\mathbf{L}\mathbf{D}\mathbf{L}^\top$, $\mathcal{O}(n)$ Thomas solver, Hager–Higham $\kappa_1$, Rigal–Gaches backward error, iterative refinement, six-bay Pratt truss (`truss_nodes.csv`, `truss_members.csv`) | global force/moment equilibrium; exact Hilbert inverse; Wilkinson $2^{n-1}$ vs. $2$ growth |
| [05. Iterative Methods, Krylov Subspaces, and Geometric Multigrid](notebooks/05_iterative_methods_and_multigrid.ipynb) | [Sol&nbsp;05](solutions/05_solutions.ipynb) | Jacobi, Gauss–Seidel, Young's optimal SOR, `IC(0)`-preconditioned CG, right-preconditioned GMRES & BiCGSTAB, 2D Poisson geometric multigrid V-cycles & Full Multigrid (`fmg`) | analytical $\rho(\mathbf{G} _ {\text{SOR}}) = \omega^{\ast} - 1$; direct sparse solve; grid-independent V-cycle counts |
| [06. Eigenvalue Problems and the Singular Value Decomposition](notebooks/06_eigenvalues_and_the_svd.ipynb) | [Sol&nbsp;06](solutions/06_solutions.ipynb) | Gershgorin discs, power/inverse/Rayleigh-quotient iteration, Hessenberg reduction & Wilkinson-shifted QR, cyclic Jacobi, QR-preconditioned SVD, Eckart–Young compression, four-storey shear-building modes, multi-sensor PCA | `numpy.linalg.eig` / `svd`; $\mathbf{M}$ orthogonality $\boldsymbol{\Phi}^\top\mathbf{M}\boldsymbol{\Phi} = \mathbf{I}$; Frobenius tail theorem |

**Part III. Approximation, Data Fitting and Fast Fourier Transforms**

| Chapter | Solutions | Topics & Case Study | Checked against |
|---|:-:|---|---|
| [07. Interpolation, Splines, and Uniform Approximation](notebooks/07_interpolation_and_approximation.ipynb) | [Sol&nbsp;07](solutions/07_solutions.ipynb) | Barycentric Lagrange & Chebyshev nodes, Lebesgue constants & Runge's phenomenon, Clenshaw recurrence, $C^2$ cubic splines, 2 MW turbine power curve (`power_curve.csv`) via monotone PCHIP, B-splines, Remez minimax, 2D RBFs | Chebyshev equioscillation alternation theorem; partition of unity $\sum B_{i,k}(x) = 1$; monotonicity preservation |
| [08. Least Squares, Parameter Estimation, and Uncertainty Quantification](notebooks/08_least_squares_and_data_fitting.ipynb) | [Sol&nbsp;08](solutions/08_solutions.ipynb) | Vandermonde $\kappa^2$ instability vs. Householder QR and SVD, heteroscedastic WLS & Gauss–Markov covariance, Ramberg–Osgood tensile fitting (`stress_strain.csv`), ODE-embedded batch kinetics (`reaction_kinetics.csv`) via Levenberg–Marquardt | `scipy.linalg.lstsq`; analytical Gauss–Markov covariance $(\mathbf{X}^\top\mathbf{W}\mathbf{X})^{-1}$; true kinetic rates |
| [09. Fourier Analysis and the Fast Fourier Transform](notebooks/09_fourier_analysis_and_the_fft.ipynb) | [Sol&nbsp;09](solutions/09_solutions.ipynb) | DFT, Cooley–Tukey radix-2 and Bluestein chirp-z FFTs, rectangular/Hann/Hamming/flat-top windows, Nyquist aliasing, gearbox tooth-fault diagnosis (`gearbox_vibration.csv`), periodic spectral differentiation | Parseval's energy identity; `numpy.fft.fft` on prime $N$; exact Nyquist folded alias frequency |

**Part IV. Numerical Calculus, Automatic Differentiation and Optimization**

| Chapter | Solutions | Topics & Case Study | Checked against |
|---|:-:|---|---|
| [10. Numerical Differentiation and Integration](notebooks/10_numerical_differentiation_and_integration.ipynb) | [Sol&nbsp;10](solutions/10_solutions.ipynb) | Fornberg weights & truncation/round-off V-curve, complex-step & forward/reverse AD, Golub–Welsch Gauss, adaptive Gauss–Kronrod `G7`–`K15`, tanh–sinh wall-singular pipe flow, 8D Halton QMC truss reliability | exact polynomial degree $2n - 1$; forward vs. reverse AD parity to $10^{-15}$; closed-form singular integrals |
| [11. Optimisation](notebooks/11_optimisation.ipynb) | [Sol&nbsp;11](solutions/11_solutions.ipynb) | Wolfe line search, steepest-descent zigzag, modified & dogleg trust-region Newton, BFGS/L-BFGS, KKT conditions, augmented Lagrangian & equality SQP on minimum-weight tubular steel column design, Mehrotra interior-point LP | first-order KKT stationarity & complementarity; analytical Euler/yield intersection; `scipy.optimize.linprog` |

**Part V. Initial-Value, Stiff and Boundary-Value Differential Equations**

| Chapter | Solutions | Topics & Case Study | Checked against |
|---|:-:|---|---|
| [12. Initial-Value Problems](notebooks/12_initial_value_problems.ipynb) | [Sol&nbsp;12](solutions/12_solutions.ipynb) | Butcher order conditions, embedded Dormand–Prince 5(4) PI step control & cubic Hermite dense output, adaptive Kepler orbits, drag-projectile event location, Adams PECE, 200-orbit symplectic Störmer–Verlet | exact Kepler period $2\pi a^{3/2}$ & angular momentum; Butcher algebraic trees; zero secular Hamiltonian drift |
| [13. Stiff Systems and Numerical Stability](notebooks/13_stiffness_and_stability.ipynb) | [Sol&nbsp;13](solutions/13_solutions.ipynb) | Dahlquist test equation & stability functions $R(h\lambda)$, multistep boundary locus, `BDF1`–`BDF6`, trapezoidal stiff ringing vs. L-stable adaptive Radau IIA on nine-decade Robertson kinetics and method-of-lines diffusion | Dahlquist A-stability barrier; `scipy.integrate.solve_ivp(..., method="Radau")`; exact atomic conservation $\sum y_i = 1$ |
| [14. Boundary-Value Problems and Spectral Collocation](notebooks/14_boundary_value_problems_and_spectral_methods.ipynb) | [Sol&nbsp;14](solutions/14_solutions.ipynb) | Ghost-point Robin finite differences, 600 K convective-radiative cooling fin & Bratu thermal ignition bifurcation (Newton–Thomas vs. secant shooting), Sturm–Liouville buckling, Chebyshev spectral collocation | closed-form $\cosh m(L - x)/\cosh(mL)$ fin efficiency; critical Bratu $\lambda_c \approx 3.51383$; exponential spectral decay |

**Part VI. Partial Differential Equations, Finite Elements and Capstone**

| Chapter | Solutions | Topics & Case Study | Checked against |
|---|:-:|---|---|
| [15. Parabolic and Hyperbolic PDEs: Diffusion, Waves, and Shocks](notebooks/15_parabolic_and_hyperbolic_pdes.ipynb) | [Sol&nbsp;15](solutions/15_solutions.ipynb) | Parabolic $\theta$ scheme & von Neumann amplification, Rannacher damping & 2D ADI, 10 km river pollutant-spill advection with Sweby TVD flux limiters, 1D wave CFL limit, conservative Godunov Burgers shocks | Fourier series heat decay; Rankine–Hugoniot shock speed $\frac{1}{2}(u_L + u_R)$; discrete mass conservation & $\mathrm{TV}(u^{n+1}) \le \mathrm{TV}(u^n)$ |
| [16. Elliptic PDEs and the Finite Element Method](notebooks/16_elliptic_pdes_and_finite_elements.ipynb) | [Sol&nbsp;16](solutions/16_solutions.ipynb) | 2D structured Laplace/Poisson scaling, 1D linear/quadratic Lagrange weak form, Hermite cubic Euler–Bernoulli beams, 2D $P_1$ triangular Galerkin FEM for Saint-Venant torsion of a square steel shaft | Iron's linear patch test; Saint-Venant series $J_T \approx 0.140577 a^4$; $\mathcal{O}(h^2)$ $L^2$ and $\mathcal{O}(h)$ $H^1$ Dunavant rates |
| [17. Capstone Project: Data-Driven Design and Validation of a Cooling Fin](notebooks/17_project_designing_a_cooling_fin.ipynb) | [Sol&nbsp;17](solutions/17_solutions.ipynb) | Outlier auditing `fin_temperatures.csv` & nonlinear least-squares convective calibration, stiff `BDF2` transient validation against `fin_transient.csv`, augmented-Lagrangian minimum-mass 5 W fin design, Hermite FEM resonance clearance | global energy balance $Q_{\text{base}} = Q_{\text{conv}} + Q_{\text{rad}}$; independent transient dataset blind RMSE; $> 3\times$ fan blade-pass margin |

Worked solutions to all 54 exercises live in [`solutions/`](solutions/), one tutorial notebook per chapter. The 24 core methods are mapped in [`docs/atlas.md`](docs/atlas.md), a 15-lecture + 3-project semester schedule is in [`docs/syllabus.md`](docs/syllabus.md), and mathematical derivations and notation are in [`docs/THEORY.md`](docs/THEORY.md) and [`docs/notation.md`](docs/notation.md).

<div align="center">
<a href="docs/atlas.md">
  <img src="docs/images/methods_atlas.png" width="860" alt="The 24 core numerical methods as tiles coloured by the six parts of the book, each showing its number, name, chapter, and engnumeric implementation">
</a>
<br>
<sub>The 24 core numerical methods across Parts I–VI, showing the chapter that derives each method and the <code>engnumeric</code> function that implements it (<a href="docs/atlas.md"><code>docs/atlas.md</code></a>, <code>tools/make_readme_map.py</code>).</sub>
</div>

## Package Architecture (`src/engnumeric/`)

| Module | Responsibility |
|---|---|
| `floating` | IEEE 754 `binary64` bit decomposition/composition, machine epsilon, unit roundoff, ULP spacing & signed ULP distance, Kahan/Neumaier/pairwise/exact summation, cancellation-free quadratic roots, `log_sum_exp` & `softmax`, Welford online variance, relative condition number, `observed_order`, Aitken $\Delta^2$, Richardson extrapolation |
| `roots` | Bisection, Regula Falsi & Illinois modification, Brent, secant, Newton (with multiplicity), Steffensen, Halley, fixed-point, Muller, Horner evaluation & deflation, Laguerre, Durand–Kerner (`durand-kerner`) & companion-matrix polynomial roots, Wilkinson polynomial & root conditioning, FD Jacobians, Armijo line-search Newton systems, Broyden, homotopy continuation |
| `linalg` | Doolittle `LU` (`none`, `partial`, and `complete` pivoting + growth factor), Cholesky, symmetric indefinite $\mathbf{L}\mathbf{D}\mathbf{L}^\top$, $\mathcal{O}(n)$ Thomas & general banded solvers, exact & Hager–Higham 1-norm condition estimation (`cond`, `condest`), Rigal–Gaches backward error, extended-precision iterative refinement, classical/modified Gram–Schmidt, Householder & Givens QR, linear least squares (`lstsq_qr`, `lstsq_normal`) |
| `iterative` | Jacobi, Gauss–Seidel, SOR & Young's optimal $\omega^{\ast}$, iteration matrices & spectral radii, Conjugate Gradients with Jacobi & Incomplete-Cholesky `IC(0)` preconditioning, right-preconditioned restarted GMRES & BiCGSTAB, 2D Poisson geometric multigrid V-cycles (`multigrid`) & Full Multigrid (`fmg`) |
| `eigen` | Gershgorin discs, power, inverse, and Rayleigh-quotient iteration, Householder Hessenberg reduction (real & complex), Wilkinson-shifted QR algorithm, cyclic Jacobi symmetric eigensolver, thin-QR-preconditioned one-sided Jacobi SVD, 2-norm condition number, Moore–Penrose `pinv`, Eckart–Young `low_rank`, `pca` |
| `approx` | Newton divided differences, second barycentric Lagrange formula, Chebyshev nodes/weights/series & Clenshaw evaluation, Lebesgue constants, natural/clamped/not-a-knot/periodic $C^2$ cubic splines, Cox–de Boor B-splines & least-squares B-spline fitting, cubic Hermite & monotone PCHIP, Remez minimax polynomial exchange, scattered-data radial basis functions (`rbf`) |
| `fourier` | Direct DFT, radix-2 Cooley–Tukey FFT/IFFT, arbitrary-length Bluestein chirp-z FFT/IFFT, rectangular/Hann/Hamming/flat-top windows, coherent-gain-corrected one-sided `amplitude_spectrum`, Nyquist `alias_frequency`, FFT linear/circular convolution, periodic spectral differentiation & exact Fourier heat propagation, FFT Chebyshev coefficients |
| `differentiation` | Arbitrary-stencil Fornberg weights (`fd_weights`), forward/backward/central differences, truncation-vs-roundoff `optimal_step`, Richardson derivative extrapolation, subtraction-free `complex_step`, forward-mode `Dual` numbers (`derivative`, `jacobian_forward`, `gradient_forward`), reverse-mode `Var` computation graph (`gradient_reverse`) |
| `quadrature` | Composite midpoint/trapezoid/Simpson rules, Romberg table, Golub–Welsch Gauss–Legendre/Chebyshev/Laguerre/Hermite rules, adaptive Simpson & QUADPACK Gauss–Kronrod `G7`–`K15`, Clenshaw–Curtis, double-exponential `tanh_sinh`, algebraic `semi_infinite` mapping, 2D tensor Gauss, Monte Carlo, van der Corput / Halton quasi-Monte Carlo |
| `optimize` | Golden-section & Brent 1D minimization, Armijo backtracking & strong Wolfe zoom line searches, steepest descent, modified & dogleg trust-region Newton, Fletcher–Reeves / Polak–Ribière / Polak–Ribière+ nonlinear CG, BFGS & L-BFGS, Nelder–Mead, Gauss–Newton & Levenberg–Marquardt (analytic or FD Jacobian), quadratic penalty, augmented Lagrangian, equality SQP & KKT residuals, Mehrotra primal–dual interior-point LP (standard & inequality forms), simulated annealing, differential evolution |
| `ode` | Explicit `RK1`–`RK4` & 3/8-rule tableaux, algebraic order conditions, stability functions & A-stability/stiff-decay checks, embedded Dormand–Prince 5(4) (`dopri45`) with PI control, Hermite dense output & event location, implicit Backward Euler / midpoint / Gauss–Legendre 4 / order-5 Radau IIA (`implicit_rk` & adaptive `radau_adaptive`), Adams PECE, Gear `BDF1`–`BDF6`, trapezoidal rule, multistep boundary locus, symplectic Euler & Störmer–Verlet |
| `bvp` | Second-order central FD with ghost-point Robin conditions (`linear_fd`), damped Newton–Thomas nonlinear FD (`nonlinear_fd`), Dormand–Prince secant `shooting`, symmetric tridiagonal Sturm–Liouville eigenmodes, Chebyshev differentiation matrix (`cheb`) & spectral collocation (`spectral_bvp`) |
| `pde` | 1D parabolic $\theta$ heat solver (FTCS, Crank–Nicolson, Rannacher `rannacher=True` startup, Backward Euler) & von Neumann `amplification`, 2D Peaceman–Rachford ADI diffusion, residual-checked 2D Laplace/Poisson (`multigrid`, `sor`, `gauss-seidel`, `jacobi`), 1D leapfrog wave solver, 1D Sweby TVD flux-limited advection (`upwind`, `lax-wendroff`, `minmod`, `superbee`, `van-leer`, `mc`) & conservative Godunov Burgers solver (`periodic`, `transmissive`, `outflow`) |
| `fem` | 1D linear & quadratic Lagrange Galerkin `solve_1d` (Dirichlet/Neumann/Robin BCs) & 5-point Gauss `errors_1d`, Hermite cubic Euler–Bernoulli `beam` & generalized `beam_modes`, 2D direct-stiffness planar `truss`, structured `unit_square_mesh`, 2D linear triangular `poisson_p1` (constant or spatial `kappa(x, y)`), 7-point degree-5 Dunavant `errors_2d` for $L^2$ and $H^1$ error norms |
| `datasets` | Pure-NumPy CSV loader (`datasets.load`), 24-method curriculum catalog (`datasets.atlas`, `METHODS_ATLAS`), path helpers (`path`, `available`, `describe`), and 8 `[SYNTHETIC TEACHING DATASET]` CSV logs (`fin_temperatures.csv`, `fin_transient.csv`, `gearbox_vibration.csv`, `power_curve.csv`, `reaction_kinetics.csv`, `stress_strain.csv`, `truss_nodes.csv`, `truss_members.csv`) |
| `plotting` | Lazy-loaded Matplotlib publication styling (`josey2024` 14-stop *Nature* diverging palette, 4-spine boxed axes, 4-side inward ticks, `figure`, `panel_label`, `slope_triangle`) |

Run `pytest -q` to execute unit tests across all 16 modules, falsifiability and invariance suites, all 400 checks of `docs/validate.py`, and structural/output checks across all 36 stored notebooks.

## Repository layout

```text
src/engnumeric/      pure-NumPy scientific computing library (16 modules) and 8 synthetic CSV datasets
lessons/             percent-format Python sources for Chapters 00-17
solution_lessons/    percent-format Python sources for Worked Solutions 00-17
notebooks/           18 executed chapter notebooks (.ipynb) with stored outputs and figures
solutions/           18 executed worked-solution notebooks (.ipynb) covering all 54 exercises
docs/                intro, 24-method atlas, 18-week syllabus, notation, theory, 400-check report,
                     118-entry bibliography, and gallery/overview images
tests/               algebra/roots, approx/calculus, diffeq/optimize, falsifiability, validation,
                     and stored-notebook test suites
tools/               deterministic notebook builder, validator/hygiene checker, MyST preprocessor,
                     dataset generator, and README gallery/atlas generators
myst.yml             Jupyter Book 2 (MyST) online textbook configuration
```

Notebooks are built deterministically from plain-text Python sources in `lessons/` and `solution_lessons/` via `python tools/build_notebooks.py`. See [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Suggested references

The chapters are self-contained and cite original algorithms where each method is derived — from Cooley and Tukey (*Math. Comp.* **19**, 297, 1965), Brent (*Algorithms for Minimization without Derivatives*, 1973), and Golub and Welsch (*Math. Comp.* **23**, 221, 1969) to Dormand and Prince (*J. Comput. Appl. Math.* **6**, 19, 1980), Sweby (*SIAM J. Numer. Anal.* **21**, 995, 1984), Squire and Trapp (*SIAM Rev.* **40**, 110, 1998), Higham (*Accuracy and Stability of Numerical Algorithms*, 2nd ed., 2002), and Drmač and Veselić (*SIAM J. Matrix Anal. Appl.* **29**, 1322, 2008). All 118 primary papers and monographs are listed with DOIs or ISBNs in [`docs/references.md`](docs/references.md).

## Companion books

- [`numerical-methods-101`](https://github.com/ktwyw/numerical-methods-101), [`engthink`](https://github.com/ktwyw/engthink), [`from-formulas-to-programs`](https://github.com/ktwyw/from-formulas-to-programs), and [`sympy-for-engineers`](https://github.com/ktwyw/sympy-for-engineers) — Gentle Year-2 numerical methods prequel (one method per short loop + `SciPy` notebook), computational thinking, introductory Python, and symbolic-to-numerical derivations.
- [`engcfd`](https://github.com/ktwyw/engcfd) and [`engtransport`](https://github.com/ktwyw/engtransport) — Computational fluid dynamics, finite-volume transport solvers, and heat and mass transfer.
- [`engregress`](https://github.com/ktwyw/engregress), [`error-analysis`](https://github.com/ktwyw/error-analysis), [`engdoe`](https://github.com/ktwyw/engdoe), [`engbayesopt`](https://github.com/ktwyw/engbayesopt), and [`engstoch`](https://github.com/ktwyw/engstoch) — Regression analysis, GUM uncertainty propagation, design of experiments, Bayesian optimization, and stochastic simulation.
- [`engml-1-foundations`](https://github.com/ktwyw/engml-1-foundations), [`engml-2-applied`](https://github.com/ktwyw/engml-2-applied), and [`engml-3-frontier`](https://github.com/ktwyw/engml-3-frontier) — Machine learning and physics-informed modeling for engineers in three volumes.
- [`engrheo`](https://github.com/ktwyw/engrheo), [`engcomprheo`](https://github.com/ktwyw/engcomprheo), [`computational-rheology-fundamentals`](https://github.com/ktwyw/computational-rheology-fundamentals), [`computational-rheology-applied`](https://github.com/ktwyw/computational-rheology-applied), [`computational-rheology-advanced`](https://github.com/ktwyw/computational-rheology-advanced), and [`hb1926`](https://github.com/ktwyw/hb1926) — Rheology, non-Newtonian constitutive modeling, and yield-stress pipe and duct hydraulics.
- [`polyphys`](https://github.com/ktwyw/polyphys), [`molecular-simulations-1-foundations`](https://github.com/ktwyw/molecular-simulations-1-foundations), [`computational-materials-science`](https://github.com/ktwyw/computational-materials-science), and [`onsager-variational-methods`](https://github.com/ktwyw/onsager-variational-methods) — Polymer physics, molecular dynamics/Monte Carlo, materials modeling, and variational methods.

## Scope and limitations

- **Readable reference implementations, not compiled HPC kernels.** `engnumeric` is written in pure NumPy so every pivot swap, Krylov projection, Butcher tableau stage, and element stiffness assembly can be read line by line. Dense factorizations scale to $n \sim 10^3$ rather than compiled BLAS/LAPACK or distributed sparse solvers (`scipy.sparse.linalg`, PETSc, MUMPS).
- **Structured 2D multigrid and 2D linear triangular finite elements.** Geometric multigrid (`iterative.multigrid`, `iterative.fmg`) targets the five-point 2D Poisson stencil on dyadic grids $n = 2^k - 1$; finite-element PDE assembly (`fem.poisson_p1`) covers 1D linear/quadratic Lagrange, 1D Hermite beams, 2D planar trusses, and 2D linear triangular $P_1$ meshes rather than 3D isoparametric hexahedra or `hp`-adaptive unstructured mesh generation.
- **Reverse-mode AD on scalar computation graphs.** `differentiation.Var` builds an explicit scalar DAG to make reverse-mode backpropagation transparent; array-level reverse-mode autodiff belongs to `jax` or `torch`.
- **Scalar 1D conservation laws.** Hyperbolic solvers in `pde.py` (`wave_1d`, `advect`, `burgers`) cover 1D wave propagation, Sweby TVD linear advection, and 1D inviscid Burgers shocks rather than multidimensional Euler or Navier–Stokes systems (covered in [`engcfd`](https://github.com/ktwyw/engcfd)).
- **Synthetic teaching measurements.** All eight CSV files in `src/engnumeric/data/` are deterministic synthetic benchmarks generated with known ground-truth parameters and injected measurement noise/outliers for pedagogical verification.

## Roadmap

Planned extensions include compressed-sparse-row (`CSR`) storage for unstructured Krylov preconditioning, active-set inequality SQP, 2D bilinear quadrilateral $Q_1$ finite elements with isoparametric Gauss integration, and archival experimental benchmark datasets alongside the synthetic teaching logs. Bug reports and suggestions are welcome via the [issue tracker](https://github.com/ktwyw/engnumeric/issues).

## Author

Yanwei Wang · School of Engineering, Nazarbayev University, Astana, Kazakhstan · [NU Researcher Profile](https://research.nu.edu.kz/en/persons/yanwei-wang/) · [wangyanwei@gmail.com](mailto:wangyanwei@gmail.com) · ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833) · [GitHub @ktwyw](https://github.com/ktwyw)

## Citing

If you use this book or its code in teaching or research, please cite it via [`CITATION.cff`](CITATION.cff) or:

```bibtex
@software{Wang2026engnumeric,
  author  = {Wang, Yanwei},
  title   = {Numerical Methods in Engineering from Scratch in Python --- Learning by Computing},
  year    = {2026},
  version = {1.2.1},
  url     = {https://github.com/ktwyw/engnumeric}
}
```

## License

- **Code** (`src/engnumeric/*.py`, `tests/`, `tools/`, `lessons/`, `solution_lessons/`): MIT ([`LICENSE`](LICENSE))
- **Text, figures, notebook outputs, and synthetic teaching datasets** (`docs/`, `notebooks/`, `solutions/`, `src/engnumeric/data/*.csv`): CC BY 4.0 ([`DATA_LICENSE.md`](DATA_LICENSE.md))
