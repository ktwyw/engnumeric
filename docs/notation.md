# Notation and Mathematical Conventions

Throughout the 18 chapters, worked-solution tutorials, and `engnumeric` modules:

- **Matrices** are written in bold uppercase such as $\mathbf{A}, \mathbf{L}, \mathbf{U}, \mathbf{Q}, \mathbf{R}, \mathbf{K}$; **column vectors** in bold lowercase such as $\mathbf{x}, \mathbf{b}, \mathbf{r}, \mathbf{u}$; and **scalars** in italic such as $x, h, \Delta t, \lambda, \sigma$.
- **Exact mathematical quantities** are unhatted such as $\mathbf{x}, I, y(t)$, while **computed floating-point or discretized approximations** carry hats or subscripts such as $\hat{\mathbf{x}}, I_h, y_n$.

> [!IMPORTANT]
> **Key Numerical Distinctions: Machine Epsilon vs. Unit Roundoff, and Conditioning vs. Backward Stability**
>
> 1. **Machine Epsilon vs. Unit Roundoff:** In IEEE 754 `binary64` (`float64`), the significand holds $p = 53$ bits (1 hidden leading bit plus 52 stored fraction bits):
>    - **Machine epsilon** $\varepsilon_{\text{mach}} = 2^{-(p-1)} = 2^{-52} \approx 2.2204 \times 10^{-16}$ is the gap between $1.0$ and the next larger representable float (`np.finfo(float).eps`).
>    - **Unit roundoff** $u = \frac{1}{2}\varepsilon_{\text{mach}} = 2^{-53} \approx 1.1102 \times 10^{-16}$ is the maximum relative error of round-to-nearest-even arithmetic: $\operatorname{fl}(x \circ y) = (x \circ y)(1 + \delta)$ with $\lvert\delta\rvert \le u$.
> 2. **Conditioning of the Problem vs. Stability of the Algorithm:**
>    - The **condition number** $\kappa$ belongs purely to the *mathematical problem* (input-to-output sensitivity in exact arithmetic). Changing algorithms cannot reduce $\kappa$; only reformulating or rescaling the physical model can.
>    - **Backward stability** belongs to the *numerical algorithm* — computing the exact answer to a slightly perturbed problem $\mathbf{A} + \Delta\mathbf{A}$ with $\lVert\Delta\mathbf{A}\rVert / \lVert\mathbf{A}\rVert = \mathcal{O}(u)$.
>    - Their forward-error bound is $\lVert\hat{\mathbf{x}} - \mathbf{x}\rVert / \lVert\mathbf{x}\rVert \lesssim \kappa(\mathbf{A}) \times (\text{backward error})$. In `float64`, a problem with $\kappa \approx 10^{10}$ solved by a backward-stable algorithm loses roughly $10$ of its $16$ decimal digits, leaving $\approx 6$ accurate digits; solved via normal equations where $\kappa(\mathbf{A}^\top\mathbf{A}) = \kappa(\mathbf{A})^2 \approx 10^{20}$, all $16$ digits are lost.

---

## 1. IEEE 754 Floating-Point Arithmetic & Error Analysis (`floating`)

| Symbol | Definition / Value | Plain-English Numerical Meaning |
|---|---|---|
| $\varepsilon_{\text{mach}} = 2^{-52}$ | $2.220446049250313 \times 10^{-16}$ (`float64`) | Gap between $1$ and the next representable IEEE 754 double (`floating.machine_epsilon`) |
| $u = \frac{1}{2}\varepsilon_{\text{mach}} = 2^{-53}$ | $1.1102230246251565 \times 10^{-16}$ | Unit roundoff: worst-case relative rounding error in round-to-nearest-even (`floating.unit_roundoff`) |
| $\operatorname{ulp}(x)$ | $2^{e - 52}$ for normal $x = (-1)^s (1.f) _ 2 2^e$ | **Unit in the last place**: physical spacing between adjacent floats near $x$ (`floating.ulp`) |
| $e_{\text{abs}}, e_{\text{rel}}$ | $\lvert\hat{x} - x\rvert$, $\lvert\hat{x} - x\rvert / \lvert x\rvert$ | Absolute error (carries physical units) and relative error (dimensionless; $-\log_{10} e_{\text{rel}}$ counts accurate significant digits) |
| $\kappa_f(x)$ | $\lvert x f'(x) / f(x)\rvert$ | Relative condition number of scalar evaluation $y = f(x)$ (`floating.condition_number`) |
| $\eta(\hat{\mathbf{x}})$ | $\lVert\mathbf{b} - \mathbf{A}\hat{\mathbf{x}}\rVert / (\lVert\mathbf{A}\rVert \lVert\hat{\mathbf{x}}\rVert + \lVert\mathbf{b}\rVert)$ | Normwise Rigal–Gaches backward error of an approximate linear solution $\hat{\mathbf{x}}$ (`linalg.backward_error`) |

---

## 2. Roots, Nonlinear Systems, and Asymptotic Convergence (`roots`)

| Symbol | Definition | Plain-English Numerical Meaning |
|---|---|---|
| $e_k = x_k - x^{\ast}$ | Error at iteration $k$ | Distance from current iterate $x_k$ to true root $x^{\ast}$ where $f(x^{\ast}) = 0$ |
| $p, C$ | $\lim_{k \to \infty} \lvert e_{k+1}\rvert / \lvert e_k\rvert^p = C$ | **Order of convergence** $p$: linear for $p = 1$ with $0 < C < 1$; secant $p = \frac{1+\sqrt{5}}{2} \approx 1.618$; Newton/Steffensen $p = 2$; Halley $p = 3$ |
| $m$ | $f(x^{\ast}) = \dots = f^{(m-1)}(x^{\ast}) = 0 \ne f^{(m)}(x^{\ast})$ | **Root multiplicity**: standard Newton slows to linear rate $C = 1 - 1/m$ unless modified by step factor $m$ |
| $\mathbf{J}(\mathbf{x}) \in \mathbb{R}^{n \times n}$ | $J_{ij}(\mathbf{x}) = \partial F_i(\mathbf{x}) / \partial x_j$ | Jacobian matrix of nonlinear residual vector $\mathbf{F}(\mathbf{x}) = \mathbf{0}$; Newton step solves $\mathbf{J}(\mathbf{x} _ k)\Delta\mathbf{x} _ k = -\mathbf{F}(\mathbf{x} _ k)$ |
| $\mathbf{B} _ {k+1}$ | $\mathbf{B} _ k + \frac{(\mathbf{y} _ k - \mathbf{B} _ k\mathbf{s} _ k)\mathbf{s} _ k^\top}{\mathbf{s} _ k^\top\mathbf{s} _ k}$ | **Broyden's good rank-1 secant update** satisfying $\mathbf{B} _ {k+1}\mathbf{s} _ k = \mathbf{y} _ k$ without re-evaluating $\mathbf{J}$ |
| $\mathbf{H}(\mathbf{x}, \lambda)$ | $(1 - \lambda)\mathbf{G}(\mathbf{x}) + \lambda\mathbf{F}(\mathbf{x}) = \mathbf{0},\ \lambda \in [0, 1]$ | **Homotopy continuation** path deforming an easy starter system $\mathbf{G}$ at $\lambda = 0$ into target $\mathbf{F}$ at $\lambda = 1$ |

---

## 3. Direct, Iterative, and Spectral Linear Algebra (`linalg`, `iterative`, `eigen`)

| Symbol | Definition | Plain-English Numerical Meaning |
|---|---|---|
| $\lVert\mathbf{x}\rVert_1, \lVert\mathbf{x}\rVert_2, \lVert\mathbf{x}\rVert_\infty$ | $\sum \lvert x_i\rvert$, $(\sum \lvert x_i\rvert^2)^{1/2}$, $\max \lvert x_i\rvert$ | Vector norms measuring total magnitude, Euclidean length, and peak component |
| $\lVert\mathbf{A}\rVert_2, \lVert\mathbf{A}\rVert_F$ | $\sigma_1(\mathbf{A})$, $(\sum_{i,j} \lvert a_{ij}\rvert^2)^{1/2} = (\sum_k \sigma_k^2)^{1/2}$ | Spectral norm (largest singular value) and Frobenius norm |
| $\kappa_p(\mathbf{A})$ | $\lVert\mathbf{A}\rVert_p \lVert\mathbf{A}^{-1}\rVert_p$, with $\kappa_2 = \sigma_1 / \sigma_n$ | Matrix condition number governing worst-case relative error amplification in $\mathbf{A}\mathbf{x} = \mathbf{b}$ |
| $\mathbf{P}\mathbf{A} = \mathbf{L}\mathbf{U}$ | $\mathbf{L}$ unit lower triangular with $\lvert\ell_{ij}\rvert \le 1$, $\mathbf{U}$ upper | Gaussian elimination with partial pivoting (`linalg.lu`, $\frac{2}{3}n^3$ flops) |
| $\mathbf{A} = \mathbf{L}\mathbf{L}^\top$ | $\mathbf{A} = \mathbf{A}^\top \succ \mathbf{0}$ | Cholesky factorization of a symmetric positive-definite matrix (`linalg.cholesky`, $\frac{1}{3}n^3$ flops, no pivoting needed) |
| $\mathbf{A} = \mathbf{Q}\mathbf{R}$ | $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$, $\mathbf{R}$ upper triangular | Orthogonal Householder QR factorization solving full-rank least squares without squaring $\kappa(\mathbf{A})$ (`linalg.householder_qr`) |
| $\rho(\mathbf{G})$ | $\max_i \lvert\lambda_i(\mathbf{G})\rvert$ | **Spectral radius** of iteration matrix $\mathbf{G}$; stationary splittings converge for all $\mathbf{x} _ 0$ iff $\rho(\mathbf{G}) < 1$ |
| $\mathcal{K} _ k(\mathbf{A}, \mathbf{r} _ 0)$ | $\operatorname{span}\{\mathbf{r} _ 0, \mathbf{A}\mathbf{r} _ 0, \dots, \mathbf{A}^{k-1}\mathbf{r} _ 0\}$ | **Krylov subspace** over which CG minimizes energy error $\lVert\mathbf{e} _ k\rVert _ {\mathbf{A}}$ and GMRES minimizes residual $\lVert\mathbf{r} _ k\rVert_2$ |
| $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ | $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r > 0$ | **Singular Value Decomposition**; truncating at rank $k$ gives the Eckart–Young best low-rank approximation with error $\sigma_{k+1}$ in 2-norm |

---

## 4. Approximation, Fourier Transforms, Calculus, and Optimization (`approx`, `fourier`, `differentiation`, `quadrature`, `optimize`)

| Symbol | Definition | Plain-English Numerical Meaning |
|---|---|---|
| $x_j = \cos(j\pi / n)$ | $j = 0, 1, \dots, n$ on $[-1, 1]$ | **Chebyshev nodes of the second kind**, extrema of $T_n$ on $[-1, 1]$, clustering quadratically near $\pm 1$ to eliminate Runge's phenomenon (`approx.chebyshev_points`) |
| $p(x)$ (barycentric) | $\dfrac{\sum_{j=0}^n \frac{w_j}{x - x_j} f_j}{\sum_{j=0}^n \frac{w_j}{x - x_j}}$ | **Second barycentric interpolation formula**: $\mathcal{O}(n)$ evaluation that is forward-stable for Chebyshev weights $w_j = (-1)^j \delta_j$ (`approx.barycentric`) |
| $\Lambda_n$ | $\max_{x \in [-1, 1]} \sum_{j=0}^n \lvert\ell_j(x)\rvert$ | **Lebesgue constant**: grows as $\mathcal{O}(2^n / (n\ln n))$ on equispaced grids vs. $\frac{2}{\pi}\ln(n+1) + 1$ on Chebyshev grids |
| $X_k = \sum_{j=0}^{N-1} x_j e^{-2\pi i j k / N}$ | $k = 0, \dots, N-1$; $f_{\text{Nyq}} = f_s / 2$ | **Discrete Fourier Transform** computed in $\mathcal{O}(N\log N)$ via radix-2 Cooley–Tukey or Bluestein chirp-z (`fourier.fft`), with Nyquist folding frequency $f_s / 2$ |
| $\operatorname{Im}[f(x + i h)] / h$ | $f'(x) + \mathcal{O}(h^2)$ with zero subtraction | **Complex-step derivative**: achieves full machine precision at $h = 10^{-100}$ without subtractive cancellation (`differentiation.complex_step`) |
| $x + \varepsilon\dot{x}$, $\varepsilon^2 = 0$ | $g(x + \varepsilon\dot{x}) = g(x) + \varepsilon g'(x)\dot{x}$ | **Dual number** for exact forward-mode automatic differentiation (`differentiation.Dual`); reverse-mode backpropagates adjoints $\bar{v} = \partial L / \partial v$ (`differentiation.Var`) |
| $\sum_{i=1}^n w_i f(x_i)$ | Golub–Welsch Jacobi eigenproblem | **Gaussian quadrature** on $n$ nodes, exact for all polynomials up to degree $2n - 1$ (`quadrature.gauss_legendre`) |
| $\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\mu})$ | $f(\mathbf{x}) + \boldsymbol{\lambda}^\top\mathbf{h}(\mathbf{x}) + \boldsymbol{\mu}^\top\mathbf{g}(\mathbf{x})$ | **Lagrangian** for equality $\mathbf{h}(\mathbf{x}) = \mathbf{0}$ and inequality $\mathbf{g}(\mathbf{x}) \le \mathbf{0}$ constraints; KKT optimality adds primal feasibility, $\boldsymbol{\mu} \ge \mathbf{0}$, and complementarity $\mu_i g_i(\mathbf{x}) = 0$ |

---

## 5. ODEs, BVPs, PDEs, and Finite Elements (`ode`, `bvp`, `pde`, `fem`)

| Symbol | Definition | Plain-English Numerical Meaning |
|---|---|---|
| $(\mathbf{A}, \mathbf{b}, \mathbf{c})$ | Butcher tableau of $s$ stages with $c_i = \sum_j a_{ij}$ | Coefficients defining an explicit — strictly lower triangular, $a_{ij} = 0$ for $j \ge i$ — or implicit Runge–Kutta integrator |
| $R(z)$ | $1 + z\mathbf{b}^\top(\mathbf{I} - z\mathbf{A})^{-1}\mathbf{1}$, $z = h\lambda \in \mathbb{C}$ | **Linear stability function** on Dahlquist's test equation $y' = \lambda y$; method is stable at step $h$ when $\lvert R(h\lambda)\rvert \le 1$, **A-stable** if $\mathbb{C}^{-} \subseteq \{\lvert R(z)\rvert \le 1\}$, and **L-stable** if also $\lim_{\lvert z\rvert \to \infty} R(z) = 0$ |
| $\mathbf{D} _ N \in \mathbb{R}^{(N+1)\times(N+1)}$ | Chebyshev differentiation matrix on $[-1, 1]$ | Spectral collocation operator achieving exponential $\mathcal{O}(C^{-N})$ accuracy on analytic boundary-value problems (`bvp.cheb`) |
| $r = \dfrac{\kappa \Delta t}{\Delta x^2}$, $\nu = \dfrac{a \Delta t}{\Delta x}$ | Parabolic Fourier number $r$; hyperbolic Courant number $\nu$ | Dimensionless time-step ratios: explicit 1D heat FTCS requires $r \le \frac{1}{2}$ (and $r \le \frac{1}{4}$ in 2D); explicit upwind/Lax–Wendroff advection requires CFL condition $\lvert\nu\rvert \le 1$ |
| $\phi(\theta)$ | Sweby TVD flux limiter (`minmod`, `superbee`, `van_leer`, `mc`) | Blends first-order upwind near shocks where $\phi = 0$ with second-order Lax–Wendroff on smooth waves where $\phi \approx 1$ to circumvent Godunov's linear monotonicity barrier (`pde.advect`) |
| $a(u, v) = \ell(v)$ | $\int_\Omega \kappa\nabla u \cdot \nabla v \mathrm{d}\Omega = \int_\Omega f v \mathrm{d}\Omega + \int_{\Gamma_N} g_N v \mathrm{d}\Gamma$ | **Galerkin weak form**: assembled over $P_1$ triangles into $\mathbf{K}\mathbf{u} = \mathbf{f}$, converging as $\mathcal{O}(h)$ in the $H^1$ energy norm and $\mathcal{O}(h^2)$ in the $L^2$ norm (`fem.poisson_p1`, `fem.errors_2d`) |
