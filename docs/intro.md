# Numerical Methods in Engineering from Scratch in Python

**Learning by Computing — A Self-Study Open Textbook of 18 Executed Chapters, 18 Worked-Solution Tutorials, and a Pure-NumPy Scientific Computing Library**

```{image} images/hero.gif
:alt: Explicit FTCS heat solver blowing up at Fourier number r = 0.52 just past the von Neumann limit r = 0.5, side by side with unconditionally stable Crank-Nicolson
:width: 650px
:align: center
```

## Welcome: Why Build Numerical Methods from Scratch When Libraries Already Exist?

Every engineering simulation — pipe-flow hydraulics, truss and finite-element stress analysis, vibration modal testing, chemical-reactor kinetics, heat-fin optimization, or spectral signal analysis — reduces a continuous physical law to floating-point arithmetic. Calling a black-box solver works smoothly until one of three failure modes strikes without throwing an exception:

1. **Ill-conditioning silently erases every significant digit.** Squaring a design matrix to form normal equations $\mathbf{A}^\top\mathbf{A}\mathbf{x} = \mathbf{A}^\top\mathbf{b}$ squares its condition number from $\kappa(\mathbf{A}) = 10^8$ to $10^{16}$, destroying all $53$ bits — $15.95$ decimal digits — of IEEE 754 `float64` precision while returning a plausible-looking vector.
2. **Shrinking a step size eventually makes answers worse, not better.** Halving a finite-difference step $h$ reduces Taylor truncation error as $\mathcal{O}(h^2)$, until subtractive cancellation $f(x + h) - f(x - h)$ amplifies round-off as $\mathcal{O}(\varepsilon_{\text{mach}} / h)$ below $h_{\text{opt}} \sim \varepsilon_{\text{mach}}^{1/3} \approx 6 \times 10^{-6}$.
3. **Nudge a time step 4% past a stability boundary and a smooth temperature profile explodes.** In the animation above, pushing the parabolic Fourier number from $r = 0.50$ to $r = 0.52$ gives the highest spatial grid mode an amplification factor $\lvert g\rvert = \lvert 1 - 4r\rvert = 1.08 > 1$, turning $10^{-6}$ initial noise into macroscopic sawtooth oscillations within $240$ steps while Crank–Nicolson at $\lvert g\rvert = 0.02$ remains smooth.

**Numerical analysis** is the engineering discipline of separating **properties of the physical problem** (conditioning, stiffness, regularity, conservation laws) from **properties of the algorithm** (backward stability, convergence order, spectral amplification, complexity) — and verifying every computed number against an independent mathematical invariant.

---

## Before You Start Chapter 00: Counting Accurate Digits in `float64`

IEEE 754 double precision (`float64`) stores $53$ binary significand bits, providing unit roundoff $u = 2^{-53} \approx 1.11 \times 10^{-16}$ (almost $16$ decimal digits). Whenever a **backward-stable** algorithm solves a problem of condition number $\kappa$, the relative forward error obeys:

$$
\frac{\lVert\hat{\mathbf{x}} - \mathbf{x}\rVert}{\lVert\mathbf{x}\rVert} \lesssim \kappa \cdot u, \qquad \text{accurate decimal digits} \approx \max\bigl(0,\ 15.95 - \log_{10}\kappa\bigr).
$$

| Physical / Mathematical Task | Typical $\kappa$ or Step Scale | Naive Formula Outcome | Stable Reformulation in This Book |
|---|---:|---|---|
| Turbulent pipe Darcy factor ([Ch 02](../notebooks/02_roots_of_equations.ipynb)) | $\kappa \approx 0.2$ | Unsafeguarded secant can leave $[0.005, 0.08]$ | `roots.brent` guarantees bracket & $16$ digits in $9$ steps |
| Degree-8 polynomial curve fit ([Ch 08](../notebooks/08_least_squares_and_data_fitting.ipynb)) | $\kappa(\mathbf{V}) \approx 10^8$ | Normal equations $\kappa(\mathbf{V}^\top\mathbf{V}) \approx 10^{16} \to 0$ digits | Chebyshev basis + Householder QR (`linalg.lstsq_qr`) $\to 8$ digits |
| Numerical derivative $f'(x)$ ([Ch 10](../notebooks/10_numerical_differentiation_and_integration.ipynb)) | $h \in [10^{-15}, 10^{-1}]$ | Central difference bottoms out at $\sim 10^{-11}$ | Complex step $\operatorname{Im} f(x + ih)/h$ at $h = 10^{-100} \to 16$ digits |
| Stiff Robertson kinetics $t \in [0, 10^5] \text{ s}$ ([Ch 13](../notebooks/13_stiffness_and_stability.ipynb)) | $\lvert\lambda_{\max}/\lambda_{\min}\rvert \approx 10^9$ | Explicit RK4 needs $\Delta t < 2.8 \times 10^{-4} \text{ s}$, over $10^8$ steps | L-stable adaptive Radau IIA (`ode.radau_adaptive`) $\to 166$ steps |

---

## Seven Core Concepts in Plain English

```{tip}
Keep this diagnostic glossary handy as you read; every theorem and solver in the book operationalizes one of these seven ideas.
```

| Concept | Plain-English Engineering Meaning | Where You Master It |
|---|---|---|
| **Conditioning vs. Backward Stability** | **Conditioning** $\kappa$ measures how sensitive the exact physics is to tiny input perturbations; **backward stability** asks whether your algorithm returns the exact answer to a problem perturbed only at machine roundoff $\mathcal{O}(u)$. | [Ch 01](../notebooks/01_floating_point_and_error_analysis.ipynb), [Ch 04](../notebooks/04_linear_systems_direct_methods.ipynb), [Notation](notation.md) |
| **Subtractive Cancellation** | Subtracting two nearly equal rounded numbers annihilates leading shared bits, leaving mostly amplified rounding noise — for example $-b + \sqrt{b^2 - 4ac}$ when $b^2 \gg 4ac$, or $\sum x_i^2 - n\bar{x}^2$ when the mean far exceeds the spread. | [Ch 01](../notebooks/01_floating_point_and_error_analysis.ipynb), [Ch 10](../notebooks/10_numerical_differentiation_and_integration.ipynb) |
| **Convergence Order vs. Spectral Rate** | Algebraic order $p$ with error $\mathcal{O}(h^p)$ multiplies accuracy by $2^p$ each time the grid doubles; **spectral** methods on analytic functions converge as $\mathcal{O}(C^{-N})$, adding a fixed number of accurate digits with every few extra Chebyshev or Gauss nodes. | [Ch 02](../notebooks/02_roots_of_equations.ipynb), [Ch 07](../notebooks/07_interpolation_and_approximation.ipynb), [Ch 10](../notebooks/10_numerical_differentiation_and_integration.ipynb), [Ch 14](../notebooks/14_boundary_value_problems_and_spectral_methods.ipynb) |
| **Krylov Subspaces & Multigrid Complementary Smoothing** | Classical relaxations (Jacobi, Gauss–Seidel) damp rough grid-scale errors rapidly but stall on smooth long-wavelength errors. **Multigrid** restricts smooth residuals to coarser grids where they look rough again, achieving $\mathcal{O}(N)$ total work. | [Ch 05](../notebooks/05_iterative_methods_and_multigrid.ipynb), [Ch 16](../notebooks/16_elliptic_pdes_and_finite_elements.ipynb) |
| **Lebesgue Constant & Chebyshev Clustering** | High-degree polynomials do not inherently wiggle — *equispaced nodes* make them wiggle with $\Lambda_n \sim 2^n$. Clustering nodes near endpoints via $x_j = \cos(j\pi/n)$ bounds $\Lambda_n \sim \frac{2}{\pi}\ln n$. | [Ch 07](../notebooks/07_interpolation_and_approximation.ipynb), [Ch 14](../notebooks/14_boundary_value_problems_and_spectral_methods.ipynb) |
| **Stiffness, A-Stability & L-Stability** | A system is **stiff** when fast decaying modes force an explicit integrator to take tiny steps long after those modes have vanished. **A-stable** implicit integrators stay stable across the entire left half-plane $\operatorname{Re}(h\lambda) \le 0$; **L-stable** methods also damp $\lvert h\lambda\rvert \to \infty$ transients in a single step. | [Ch 12](../notebooks/12_initial_value_problems.ipynb)–[Ch 13](../notebooks/13_stiffness_and_stability.ipynb), [Ch 15](../notebooks/15_parabolic_and_hyperbolic_pdes.ipynb) |
| **Weak Formulation, CFL & Flux Limiters** | Hyperbolic waves cannot outrun their numerical stencil under the CFL bound $\lvert a\Delta t/\Delta x\rvert \le 1$, and linear second-order schemes oscillate at shocks (Godunov's theorem) unless nonlinear **TVD flux limiters** intervene; elliptic PDEs on irregular geometries integrate by parts into symmetric positive-definite **Galerkin finite elements**. | [Ch 15](../notebooks/15_parabolic_and_hyperbolic_pdes.ipynb)–[Ch 17](../notebooks/17_project_designing_a_cooling_fin.ipynb) |

---

## Which Chapter Solves My Engineering Problem?

```mermaid
flowchart TD
    Start["What mathematical structure describes your engineering model?"] --> Kind{"Algebraic equations, data/signals,<br/>optimization, or differential equations?"}
    Kind -->|"Floating-point accuracy &<br/>nonlinear algebraic equations"| Alg["Foundations & Root-Finding:<br/>Vectorized NumPy & complexity (Ch 00)<br/>IEEE 754, ULP, conditioning & Kahan/Welford (Ch 01)<br/>Scalar roots: Brent, Newton, Halley & Laguerre (Ch 02)<br/>Systems: Newton line-search, Broyden & homotopy (Ch 03)"]
    Kind -->|"Linear systems Ax = b,<br/>eigenmodes, or low-rank SVD"| Lin["Linear & Spectral Algebra:<br/>LU, Cholesky, LDLT, Thomas & Householder QR (Ch 04)<br/>CG, preconditioned Krylov, GMRES & Multigrid (Ch 05)<br/>Shifted Hessenberg QR, Jacobi SVD & PCA (Ch 06)"]
    Kind -->|"Tabulated curves, noisy data,<br/>frequency spectra, or integrals"| Data["Approximation, FFT & Calculus:<br/>Barycentric Chebyshev, splines, B-splines, PCHIP & Remez (Ch 07)<br/>QR/SVD/WLS least squares & Levenberg-Marquardt kinetics (Ch 08)<br/>Cooley-Tukey/Bluestein FFT, windows & aliasing (Ch 09)<br/>Complex-step, AD, Gauss-Kronrod & tanh-sinh (Ch 10)"]
    Kind -->|"Minimizing cost / mass<br/>subject to design constraints"| Opt["Numerical Optimization:<br/>Golden/Brent 1D, Newton trust-region & BFGS/L-BFGS<br/>KKT, Augmented Lagrangian, Equality SQP & Interior-Point LP (Ch 11)<br/>Data-driven cooling-fin design & validation (Ch 17)"]
    Kind -->|"Time-dependent ODEs,<br/>BVPs, or 1D/2D PDEs"| Diff{"Initial-value time evolution<br/>or spatial boundary conditions?"}
    Diff -->|"Time-marching ODEs"| ODE["Ordinary Differential Equations:<br/>Explicit RK, Dormand-Prince 5(4) & symplectic Verlet (Ch 12)<br/>Stiffness, stability regions, BDF1-6 & Radau IIA (Ch 13)"]
    Diff -->|"Spatial BVPs & PDEs"| PDE["BVPs, PDEs & Finite Elements:<br/>FD ghost points, shooting, Sturm-Liouville & Chebyshev spectral (Ch 14)<br/>Heat FTCS/Crank-Nicolson/Rannacher/ADI, wave & TVD advection (Ch 15)<br/>1D Lagrange/Hermite beams & 2D P1 triangular Galerkin FEM (Ch 16)"]
```

---

## Four Guided Self-Study Pathways

```{note}
**First encounter with numerical methods?** `engnumeric` is written at an upper-undergraduate and first-year graduate level. If you prefer a gentler second-year entry point — one method per short lesson, plain `for` loops first, pocket-calculator walkthroughs, and side-by-side `SciPy` calls — start with the companion prequel [**Numerical Methods 101 in Python (`numerical-methods-101`)**](https://ktwyw.github.io/numerical-methods-101/).
```

Only first-year calculus, introductory matrix algebra, and basic Python syntax are assumed. Every chapter builds its core algorithm from scratch in 15 to 40 lines of transparent NumPy before calling `engnumeric`.

1. **Pathway A — Undergraduate Engineering Numerical Methods Core (~14 hours)**:
   Read [Ch 00 (Vectorized NumPy)](../notebooks/00_python_for_numerical_computing.ipynb), [Ch 01 (IEEE 754 & Conditioning)](../notebooks/01_floating_point_and_error_analysis.ipynb), [Ch 02 (Scalar Roots)](../notebooks/02_roots_of_equations.ipynb), [Ch 04 (Direct Linear Solvers)](../notebooks/04_linear_systems_direct_methods.ipynb), [Ch 07 (Interpolation & Splines)](../notebooks/07_interpolation_and_approximation.ipynb), [Ch 08 (Least Squares)](../notebooks/08_least_squares_and_data_fitting.ipynb), [Ch 10 (Differentiation & Quadrature)](../notebooks/10_numerical_differentiation_and_integration.ipynb), [Ch 12 (Initial-Value ODEs)](../notebooks/12_initial_value_problems.ipynb), and [Ch 14 (Boundary-Value Problems)](../notebooks/14_boundary_value_problems_and_spectral_methods.ipynb).
2. **Pathway B — Computational Mechanics, Transport Phenomena & PDEs (~15 hours)**:
   Start with [Ch 04 (LU/Cholesky/Thomas)](../notebooks/04_linear_systems_direct_methods.ipynb) and [Ch 05 (Preconditioned CG, GMRES & Multigrid)](../notebooks/05_iterative_methods_and_multigrid.ipynb), then study [Ch 13 (Stiff ODEs & Stability)](../notebooks/13_stiffness_and_stability.ipynb), [Ch 14 (Spectral & Sturm–Liouville BVPs)](../notebooks/14_boundary_value_problems_and_spectral_methods.ipynb), [Ch 15 (Parabolic & Hyperbolic PDEs)](../notebooks/15_parabolic_and_hyperbolic_pdes.ipynb), [Ch 16 (Elliptic PDEs & Finite Elements)](../notebooks/16_elliptic_pdes_and_finite_elements.ipynb), and culminate in [Ch 17 (Capstone: Cooling-Fin Design)](../notebooks/17_project_designing_a_cooling_fin.ipynb).
3. **Pathway C — Data Modeling, Signal Processing, AD & Optimization (~12 hours)**:
   Read [Ch 01 (Floating-Point Cancellation & Welford)](../notebooks/01_floating_point_and_error_analysis.ipynb), [Ch 06 (Eigenvalues, SVD & PCA)](../notebooks/06_eigenvalues_and_the_svd.ipynb), [Ch 07 (Chebyshev, Splines & PCHIP)](../notebooks/07_interpolation_and_approximation.ipynb), [Ch 08 (QR/SVD/WLS Regression & Levenberg–Marquardt)](../notebooks/08_least_squares_and_data_fitting.ipynb), [Ch 09 (FFT, Windowing & Spectral Leakage)](../notebooks/09_fourier_analysis_and_the_fft.ipynb), [Ch 10 (Complex-Step & Forward/Reverse AD)](../notebooks/10_numerical_differentiation_and_integration.ipynb), and [Ch 11 (BFGS, SQP & Interior-Point Optimization)](../notebooks/11_optimisation.ipynb), then continue into [**Regression Analysis (`engregress`)**](https://ktwyw.github.io/engregress/) and [**Bayesian Optimization (`engbayesopt`)**](https://ktwyw.github.io/engbayesopt/).
4. **Pathway D — Scientific Software & Solver Verification (~11 hours)**:
   Focus on [Ch 01 (IEEE 754 Bit Layout & Backward Error)](../notebooks/01_floating_point_and_error_analysis.ipynb), [Ch 03 (Globalized Newton, Broyden & Homotopy)](../notebooks/03_nonlinear_systems.ipynb), [Ch 05 (Krylov & Geometric Multigrid)](../notebooks/05_iterative_methods_and_multigrid.ipynb), [Ch 06 (Wilkinson-Shifted Hessenberg QR & One-Sided Jacobi SVD)](../notebooks/06_eigenvalues_and_the_svd.ipynb), [Ch 10 (Golub–Welsch & Double-Exponential Tanh–Sinh)](../notebooks/10_numerical_differentiation_and_integration.ipynb), and [Ch 13 (Radau IIA & `BDF1`–`BDF6`)](../notebooks/13_stiffness_and_stability.ipynb) alongside the [24 Core Methods Atlas](atlas.md), the [18-Week Semester Syllabus](syllabus.md), and the [Stratified Validation Suite](VALIDATION.md).

---

## How Each Self-Study Chapter Is Organized

Every chapter follows a uniform six-part pedagogical architecture:

1. **Learning Objectives and Engineering Context**: Concrete physical system, governing equations with natural SI units, and engineering tolerances.
2. **Physical Principles and Mathematical Formulation**: Plain-language intuition first, followed by numbered equations, symbol/unit tables, and a **Worked Arithmetic Example** checkable by hand.
3. **Inside the Algorithm**: Minimal pure-NumPy implementation verified with `assert` invariants *before* calling `engnumeric`, paired with **Numerical Watch-Outs**.
4. **Library Workflow and Publication Visuals**: Idiomatic `engnumeric` workflows, diagnostic tables, and two-panel publication figures styled with the `josey2024` diverging palette.
5. **Summary, Failure Modes & Self-Check**: Diagnostic failure-mode checklist and three collapsible `<details>` self-check Q&A cards (rendered as interactive dropdowns in the HTML book).
6. **Exercises & Step-by-Step Worked Solutions**: Three graded exercises (`[Verify]`, `[Diagnose]`, `[Extend]`) per chapter (`54` total), paired with complete tutorial derivations in **Worked Solutions** (`solutions/00_solutions.ipynb`–`17_solutions.ipynb`).

### Running the Code Locally or in Google Colab

Every notebook runs standalone in **Google Colab** (its setup cell installs `engnumeric` automatically if needed) or locally on Python 3.10–3.13:

```bash
pip install "engnumeric[notebooks] @ git+https://github.com/ktwyw/engnumeric.git"
```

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

---

## Verification and Reproducibility

```{image} images/checks_overview.png
:alt: Stratified 400-check verification pass counts across 15 numerical domains alongside spectral vs algebraic convergence rates
:width: 680px
:align: center
```

The core `engnumeric` runtime depends on **NumPy only** (`dependencies = ["numpy>=1.24"]`). In the [Stratified Validation Report](VALIDATION.md), **400 automated checks** across 15 domains verify every solver against IEEE 754 bit identities, closed-form analytical solutions, `scipy` / LAPACK / QUADPACK / HiGHS reference solvers, asymptotic convergence slopes, and coordinate-rotation / unit-scaling / parity invariants. The 24 core methods, semester teaching plan, mathematical derivations, and 118 primary sources are collected in [24 Core Methods Atlas](atlas.md), [18-Week Syllabus](syllabus.md), [Notation](notation.md), [Mathematical Theory](THEORY.md), and [Bibliography](references.md).

## Companion Open Textbooks

- [**Numerical Methods 101 (`numerical-methods-101`)**](https://ktwyw.github.io/numerical-methods-101/), [**Computational Thinking (`engthink`)**](https://github.com/ktwyw/engthink), [**From Formulas to Programs (`from-formulas-to-programs`)**](https://github.com/ktwyw/from-formulas-to-programs), and [**SymPy for Engineers (`sympy-for-engineers`)**](https://github.com/ktwyw/sympy-for-engineers) — Gentle second-year numerical methods prequel, problem decomposition, scientific Python foundations, and symbolic-to-numerical derivations.
- [**Computational Fluid Dynamics (`engcfd`)**](https://github.com/ktwyw/engcfd) and [**Transport Phenomena (`engtransport`)**](https://github.com/ktwyw/engtransport) — Finite-volume flow solvers, convection-diffusion discretization, and heat and mass transfer.
- [**Regression Analysis & Calibration (`engregress`)**](https://ktwyw.github.io/engregress/) and [**Experimental Error Analysis (`error-analysis`)**](https://ktwyw.github.io/error-analysis/) — Linear/nonlinear least squares, GUM uncertainty propagation, bootstrap, and Bayesian calibration.
- [**Design of Experiments (`engdoe`)**](https://ktwyw.github.io/engdoe/), [**Bayesian Optimization (`engbayesopt`)**](https://ktwyw.github.io/engbayesopt/), and [**Stochastic Processes & Monte Carlo (`engstoch`)**](https://ktwyw.github.io/engstoch/) — Factorial/fractional designs, Gaussian-process surrogates, Markov chains, SDEs, and variance-reduced Monte Carlo.
- [**Engineering Machine Learning (`engml-1-foundations`, `engml-2-applied`, `engml-3-frontier`)**](https://github.com/ktwyw/engml-1-foundations) — Statistical learning, deep neural networks, and physics-informed operators in three volumes.
- [**Rheology for Engineers (`engrheo`)**](https://ktwyw.github.io/engrheo/), [**Computational Rheology (`engcomprheo`)**](https://ktwyw.github.io/engcomprheo/), and [**Herschel–Bulkley 1926 (`hb1926`)**](https://github.com/ktwyw/hb1926) — Constitutive modeling, viscometry, log-conformation flow solvers, and yield-stress pipe hydraulics.
