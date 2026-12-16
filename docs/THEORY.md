# Mathematical Theory and Derivation Guide

This companion guide summarizes the governing mathematical theorems, error bounds, stability conditions, and algorithmic structures implemented across `src/engnumeric/` and verified by the 390 automated checks in [`VALIDATION.md`](VALIDATION.md). Full physical context, worked hand calculations, and diagnostic experiments are developed in Chapters 00–17.

---

## Part I — Floating-Point Arithmetic, Roots, and Nonlinear Systems

### 1. IEEE 754 Arithmetic, Conditioning, and Backward Error (`floating`)

An IEEE 754 binary64 floating-point number represents real values in normalized scientific form $x = (-1)^s (1.f)_2 \, 2^{e}$ with $p = 53$ significand bits ($1$ implicit leading bit plus $52$ fraction bits) and exponent $e \in [-1022, 1023]$ (plus subnormals at $e = -1022$ down to $2^{-1074}$). Under round-to-nearest-even, every elementary operation $\circ \in \{+, -, \times, /\}$ satisfies the fundamental model

$$
\operatorname{fl}(x \circ y) = (x \circ y)(1 + \delta), \qquad \lvert\delta\rvert \le u = 2^{-53} = \frac{1}{2}\varepsilon_{\text{mach}}.
$$

Accuracy decomposes into two orthogonal concepts:
- **Conditioning (problem sensitivity):** For a differentiable map $y = f(x)$, a small relative input perturbation $\delta_x = \Delta x / x$ induces a relative output perturbation $\delta_y \approx \bigl[x f'(x) / f(x)\bigr]\delta_x$, giving the relative condition number

  $$
  \kappa_f(x) = \left\lvert\frac{x f'(x)}{f(x)}\right\rvert.
  $$

- **Backward stability (algorithm quality):** An algorithm $\hat{f}$ is backward stable if $\hat{f}(x) = f(x + \Delta x)$ for some $\lvert\Delta x\rvert / \lvert x\rvert = \mathcal{O}(u)$. Combining both yields the forward error bound

  $$
  \frac{\lvert\hat{f}(x) - f(x)\rvert}{\lvert f(x)\rvert} \le \kappa_f(x)\,\frac{\lvert\Delta x\rvert}{\lvert x\rvert} + \mathcal{O}(\Delta x^2) = \mathcal{O}\bigl(\kappa_f(x)\,u\bigr).
  $$

Classic instabilities arise when an algorithm decomposes a well-conditioned map into ill-conditioned intermediate subtractions:
- **Quadratic roots ($b^2 \gg 4ac$):** Evaluating $(-b + \sqrt{b^2 - 4ac})/(2a)$ cancels leading digits when $b > 0$; computing the non-canceling root $r_1 = -\bigl(b + \operatorname{sign}(b)\sqrt{b^2 - 4ac}\bigr)/(2a)$ and recovering $r_2 = c / (a r_1)$ via Vieta's product formula restores $\mathcal{O}(u)$ accuracy.
- **Summation of $n$ terms:** Naive left-to-right accumulation suffers worst-case error $(n - 1) u \sum \lvert x_i\rvert$; recursive pairwise summation reduces the factor to $\lceil\log_2 n\rceil u$; **Kahan compensated summation** tracks the low-order rounding residual $c$ at each addition to achieve $\lvert\hat{S} - S\rvert \le \bigl(2u + \mathcal{O}(n u^2)\bigr)\sum \lvert x_i\rvert$.
- **Sample variance:** The two-term textbook identity $\sum x_i^2 - n\bar{x}^2$ has condition number $1 + \bar{x}^2 / s^2$, failing catastrophically when mean $\lvert\bar{x}\rvert \gg s$; **Welford's online recurrence** $M_{2,k} = M_{2,k-1} + (x_k - \bar{x}_{k-1})(x_k - \bar{x}_k)$ maintains non-negativity and stability in a single pass.

*Primary references:* Higham (2002); Overton (2001); Kahan (1965); Welford (1962).

### 2. Scalar Root-Finding and Polynomial Deflation (`roots`)

Given a continuous scalar residual $f : [a, b] \to \mathbb{R}$ with $f(a)f(b) \le 0$:
- **Bisection** halves the bracket each step, $\lvert x_k - x^{\ast}\rvert \le 2^{-(k+1)}\lvert b - a\rvert$, gaining exactly $1$ bit per evaluation unconditionally.
- **Illinois Regula Falsi** (Dowell & Jarratt, 1971) halves the retained endpoint's ordinate whenever a bracket side stagnates twice in succession, upgrading linear Regula Falsi to superlinear efficiency while keeping a strict bracket.
- **Brent's method** (Brent, 1973) blends inverse quadratic interpolation (or secant steps) with an explicit acceptance test forcing occasional bisection steps whenever progress stalls, guaranteeing convergence within at most $\mathcal{O}\bigl((\log_2(\lvert b - a\rvert/\text{tol}))^2\bigr)$ evaluations and superlinear order $p \approx 1.618\text{–}1.839$ near simple roots.

For smooth open iterations near a simple root $f(x^{\ast}) = 0 \ne f'(x^{\ast})$:
- **Newton–Raphson** $x_{k+1} = x_k - f(x_k)/f'(x_k)$ satisfies $e_{k+1} = \frac{f''(x^{\ast})}{2 f'(x^{\ast})} e_k^2 + \mathcal{O}(e_k^3)$ ($p = 2$). At a root of multiplicity $m > 1$, $f(x)/f'(x) \approx (x - x^{\ast})/m$, degrading standard Newton to linear convergence $e_{k+1} \approx (1 - 1/m)e_k$; multiplying the step by $m$ (or applying Newton to $u(x) = f(x)/f'(x)$) restores $p = 2$.
- **Secant** replaces $f'(x_k)$ by the chord slope, yielding $e_{k+1} \propto e_k e_{k-1}$ and golden-ratio order $p = (1 + \sqrt{5})/2 \approx 1.618$.
- **Steffensen's method** applies Aitken $\Delta^2$ acceleration to $g(x) = x + f(x)$, achieving derivative-free quadratic order $p = 2$.
- **Halley's irrational/rational method** incorporates $f''(x_k)$ via $x_{k+1} = x_k - \frac{2 f f'}{2(f')^2 - f f''}$ for cubic convergence $p = 3$.

For degree-$n$ polynomials $p(z) = \sum_{k=0}^n a_k z^{n-k}$, Wilkinson's polynomial $\prod_{k=1}^{20}(x - k)$ shows that root locations can exhibit extreme condition numbers with respect to monomial coefficients ($> 10^{13}$ near $x = 15$). `roots.laguerre` combines Laguerre's cubic global polynomial iteration with Horner forward deflation and full-degree Newton polishing, while `roots.polynomial_roots` computes eigenvalues of the Frobenius companion matrix via shifted Hessenberg QR.

### 3. Nonlinear Algebraic Systems (`roots`)

For $\mathbf{F} : \mathbb{R}^n \to \mathbb{R}^n$, linearizing $\mathbf{F}(\mathbf{x}_k + \Delta\mathbf{x}_k) \approx \mathbf{F}(\mathbf{x}_k) + \mathbf{J}(\mathbf{x}_k)\Delta\mathbf{x}_k = \mathbf{0}$ yields the Newton system $\mathbf{J}(\mathbf{x}_k)\Delta\mathbf{x}_k = -\mathbf{F}(\mathbf{x}_k)$.
- **Armijo line-search globalization:** Because $\Delta\mathbf{x}_k$ is always a descent direction for the merit function $\phi(\mathbf{x}) = \frac{1}{2}\lVert\mathbf{F}(\mathbf{x})\rVert_2^2$ ($\nabla\phi(\mathbf{x}_k)^\top\Delta\mathbf{x}_k = -\lVert\mathbf{F}(\mathbf{x}_k)\rVert_2^2 < 0$), backtracking $\alpha \in \{1, \frac{1}{2}, \frac{1}{4}, \dots\}$ until $\phi(\mathbf{x}_k + \alpha\Delta\mathbf{x}_k) \le (1 - 2 c_1 \alpha)\phi(\mathbf{x}_k)$ stabilizes poor initial guesses while accepting $\alpha = 1$ (quadratic convergence) close to $\mathbf{x}^{\ast}$.
- **Broyden's quasi-Newton method** updates an approximate Jacobian $\mathbf{B}_k$ via the minimum-Frobenius-change rank-one secant formula $\mathbf{B}_{k+1} = \mathbf{B}_k + (\mathbf{y}_k - \mathbf{B}_k\mathbf{s}_k)\mathbf{s}_k^\top / (\mathbf{s}_k^\top\mathbf{s}_k)$, achieving Dennis–Moré superlinear convergence at $\mathcal{O}(n^2)$ linear-algebra work per step after the initial factorization.
- **Homotopy continuation** embeds hard multi-branch problems into $\mathbf{H}(\mathbf{x}, \lambda) = (1 - \lambda)\mathbf{G}(\mathbf{x}) + \lambda\mathbf{F}(\mathbf{x}) = \mathbf{0}$ and marches $\lambda : 0 \to 1$ via Euler predictor and Newton corrector steps.

*Primary references:* Brent (1973); Kelley (2003); Dennis & Moré (1974); Wilkinson (1963).

---

## Part II — Direct, Iterative, and Spectral Linear Algebra

### 4. Direct Matrix Factorizations and Sensitivity (`linalg`)

Perturbing $\mathbf{A}\mathbf{x} = \mathbf{b}$ to $(\mathbf{A} + \Delta\mathbf{A})(\mathbf{x} + \Delta\mathbf{x}) = \mathbf{b} + \Delta\mathbf{b}$ with $\varepsilon_A = \lVert\Delta\mathbf{A}\rVert/\lVert\mathbf{A}\rVert$ and $\varepsilon_b = \lVert\Delta\mathbf{b}\rVert/\lVert\mathbf{b}\rVert$ satisfies, whenever $\kappa(\mathbf{A})\varepsilon_A < 1$,

$$
\frac{\lVert\Delta\mathbf{x}\rVert}{\lVert\mathbf{x}\rVert} \le \frac{\kappa(\mathbf{A})}{1 - \kappa(\mathbf{A})\varepsilon_A}(\varepsilon_A + \varepsilon_b), \qquad \kappa(\mathbf{A}) = \lVert\mathbf{A}\rVert\,\lVert\mathbf{A}^{-1}\rVert.
$$

- **LU with partial pivoting ($\mathbf{P}\mathbf{A} = \mathbf{L}\mathbf{U}$):** Swapping the largest subdiagonal entry into the pivot bounds all multipliers $\lvert\ell_{ij}\rvert \le 1$, controlling element growth $\rho_n = \max_{i,j,k}\lvert u_{ij}^{(k)}\rvert / \max_{i,j}\lvert a_{ij}\rvert$ ($\frac{2}{3}n^3$ flops). Iterative refinement in `float64` (or mixed precision) drives the Rigal–Gaches backward error $\eta(\hat{\mathbf{x}})$ to $\mathcal{O}(u)$.
- **Cholesky ($\mathbf{A} = \mathbf{L}\mathbf{L}^\top$) and Thomas ($\mathcal{O}(n)$):** For symmetric positive-definite $\mathbf{A} \succ \mathbf{0}$, diagonal pivots remain strictly positive without row swaps ($\lVert\mathbf{L}\rVert_F^2 = \operatorname{tr}(\mathbf{A})$, $\frac{1}{3}n^3$ flops). Tridiagonal discretization matrices factor in $8n$ scalar operations via the Thomas algorithm.
- **Householder QR ($\mathbf{A} = \mathbf{Q}\mathbf{R}$):** Orthogonal reflectors $\mathbf{H}_k = \mathbf{I} - 2\mathbf{v}_k\mathbf{v}_k^\top / (\mathbf{v}_k^\top\mathbf{v}_k)$ choose $\mathbf{v}_k = \mathbf{z}_k + \operatorname{sign}(z_{k,1})\lVert\mathbf{z}_k\rVert_2\mathbf{e}_1$ (avoiding cancellation) to triangularize $\mathbf{A} \in \mathbb{R}^{m \times n}$ ($m \ge n$) in $2mn^2 - \frac{2}{3}n^3$ flops with exact 2-norm preservation $\lVert\mathbf{H}_k\mathbf{y}\rVert_2 = \lVert\mathbf{y}\rVert_2$.

### 5. Stationary Splittings, Preconditioned Krylov, and Multigrid (`iterative`)

Splitting $\mathbf{A} = \mathbf{M} - \mathbf{N}$ produces the fixed-point iteration $\mathbf{x}_{k+1} = \mathbf{G}\mathbf{x}_k + \mathbf{M}^{-1}\mathbf{b}$ with $\mathbf{G} = \mathbf{M}^{-1}\mathbf{N}$, converging for arbitrary $\mathbf{x}_0$ if and only if $\rho(\mathbf{G}) < 1$. On the 2D $m \times m$ Poisson stencil ($h = 1/(m+1)$):
- Jacobi gives $\rho(\mathbf{G}_J) = \cos(\pi h) \approx 1 - \frac{1}{2}\pi^2 h^2$ ($\mathcal{O}(m^2)$ iterations);
- Gauss–Seidel squares the factor, $\rho(\mathbf{G}_{GS}) = \cos^2(\pi h) \approx 1 - \pi^2 h^2$;
- **Young's optimal SOR** $\omega^{\ast} = 2 / (1 + \sin(\pi h))$ achieves $\rho(\mathbf{G}_{\omega^{\ast}}) = \omega^{\ast} - 1 \approx 1 - 2\pi h$, cutting iteration count from $\mathcal{O}(m^2)$ to $\mathcal{O}(m)$.

**Krylov subspace solvers** search $\mathbf{x}_k \in \mathbf{x}_0 + \mathcal{K}_k(\mathbf{A}, \mathbf{r}_0)$:
- **Conjugate Gradients (CG)** ($\mathbf{A} = \mathbf{A}^\top \succ \mathbf{0}$) minimizes the $\mathbf{A}$-energy error $\lVert\mathbf{e}_k\rVert_{\mathbf{A}} = (\mathbf{e}_k^\top\mathbf{A}\mathbf{e}_k)^{1/2}$; Chebyshev polynomial minimax theory yields

  $$
  \frac{\lVert\mathbf{e}_k\rVert_{\mathbf{A}}}{\lVert\mathbf{e}_0\rVert_{\mathbf{A}}} \le 2\left(\frac{\sqrt{\kappa_2(\mathbf{A})} - 1}{\sqrt{\kappa_2(\mathbf{A})} + 1}\right)^k.
  $$

  Left-right symmetric preconditioning with Jacobi diagonal scaling or **Incomplete Cholesky $\operatorname{IC}(0)$** replaces $\kappa_2(\mathbf{A})$ by $\kappa_2(\mathbf{M}^{-1}\mathbf{A})$, clustering eigenvalues across heterogeneous coefficient jumps.
- **GMRES** and **BiCGSTAB** extend Krylov projection to nonsymmetric advection-diffusion systems via Arnoldi orthogonalization + Givens plane rotations (`gmres`) or short bi-orthogonal recurrences (`bicgstab`).
- **Geometric Multigrid V-cycles and Full Multigrid (FMG)** exploit frequency complementarity: damped Jacobi/Gauss–Seidel smooths oscillatory modes ($k \in [m/2, m]$) in $2\text{–}3$ sweeps, full-weighting restriction transfers the smooth residual to spacing $2h$ where long waves become oscillatory, recursion solves down to a $1 \times 1$ grid, and bilinear prolongation corrects the fine field in $\mathcal{O}(N)$ total work with an $h$-independent contraction factor $\approx 0.08\text{–}0.12$ per V-cycle (`iterative.multigrid`). Nested iteration from coarse to fine (`iterative.fmg`) reaches discretization-level accuracy in a single $\mathcal{O}(N)$ upward pass.

### 6. Eigenvalue Algorithms and the SVD (`eigen`)

- **Power, Inverse, and Rayleigh-Quotient Iteration:** Power iteration amplifies the dominant mode at rate $\lvert\lambda_2/\lambda_1\rvert$; shift-and-invert $(\mathbf{A} - \sigma\mathbf{I})^{-1}$ targets the eigenvalue nearest $\sigma$ at rate $\lvert\lambda_j - \sigma\rvert / \lvert\lambda_\ell - \sigma\rvert$; updating $\sigma_k = \mathbf{q}_k^\top\mathbf{A}\mathbf{q}_k$ on symmetric $\mathbf{A}$ yields **cubic** convergence $\lvert\sigma_{k+1} - \lambda\rvert = \mathcal{O}(\lvert\sigma_k - \lambda\rvert^3)$.
- **Hessenberg Reduction + Wilkinson-Shifted QR:** Direct QR iteration costs $\mathcal{O}(n^3)$ *per step*. Pre-reducing $\mathbf{Q}_0^{\ast}\mathbf{A}\mathbf{Q}_0 = \mathbf{H}$ to upper Hessenberg form (tridiagonal when symmetric) drops each QR step to $\mathcal{O}(n^2)$, and Wilkinson's bottom-$2\times 2$ eigenvalue shift delivers quadratic/cubic deflation in $2\text{–}3$ sweeps per eigenvalue ($\mathcal{O}(n^3)$ total).
- **Jacobi Eigenvalue & QR-Preconditioned SVD Decomposition ($\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$):** Cyclic plane rotations annihilate off-diagonal entries monotonically, achieving high relative accuracy on tiny singular values; when $m > \frac{5}{3}n$, thin Householder QR pre-reduces $\mathbf{A}$ to an $n \times n$ upper-triangular factor before column Jacobi sweeps (Drmač & Veselić, 2008). By the **Eckart–Young–Mirsky theorem**, truncating at rank $k < r$ minimizes approximation error across both 2-norm and Frobenius norm:

  $$
  \min_{\operatorname{rank}(\mathbf{B}) \le k} \lVert\mathbf{A} - \mathbf{B}\rVert_2 = \lVert\mathbf{A} - \mathbf{A}_k\rVert_2 = \sigma_{k+1}, \qquad \min_{\operatorname{rank}(\mathbf{B}) \le k} \lVert\mathbf{A} - \mathbf{B}\rVert_F = \left(\sum_{j=k+1}^r \sigma_j^2\right)^{1/2}.
  $$

*Primary references:* Trefethen & Bau (1997); Golub & Van Loan (2013); Saad (2003); Briggs, Henson & McCormick (2000); Demmel (1997).

---

## Part III — Approximation, Least Squares, and Fast Fourier Transforms

### 7. Barycentric Chebyshev Interpolation, Splines, and Minimax (`approx`)

Every degree-$n$ polynomial interpolant $p_n$ satisfies $\lVert f - p_n\rVert_\infty \le (1 + \Lambda_n)\inf_{q \in \mathcal{P}_n}\lVert f - q\rVert_\infty$, where the **Lebesgue constant** $\Lambda_n = \max_{x \in [-1, 1]}\sum_{j=0}^n \lvert\ell_j(x)\rvert$ depends solely on the node geometry:
- Equispaced nodes suffer $\Lambda_n \sim \frac{2^{n+1}}{e \, n \ln n}$, causing **Runge's boundary blow-up** on analytic functions such as $1/(1 + 25x^2)$ whose complex poles at $\pm i/5$ lie inside the equispaced logarithmic potential contour.
- **Chebyshev nodes** $x_j = \cos(j\pi / n)$ project uniform circle angles onto $[-1, 1]$, clustering quadratically near $\pm 1$ to achieve $\Lambda_n \le \frac{2}{\pi}\ln(n + 1) + 1$ and geometric convergence $\mathcal{O}(\rho^{-n})$ inside any Bernstein ellipse of sum-of-semiaxes $\rho > 1$ free of singularities.
- Evaluating $p_n(x)$ via the **second barycentric formula** with closed-form weights $w_j = (-1)^j \delta_j$ ($\delta_0 = \delta_n = \frac{1}{2}$, else $1$) costs $\mathcal{O}(n)$ operations per query point and is forward stable across $[-1, 1]$ (Higham, 2004; Berrut & Trefethen, 2004).
- **Piecewise splines & Remez:** Natural, clamped, and not-a-knot $C^2$ cubic splines achieve $\mathcal{O}(h^4)$ convergence via a strictly diagonally dominant tridiagonal moment system; Fritsch–Carlson **PCHIP** enforces local monotonicity without overshoot on step data; the **Remez exchange algorithm** iteratively levels $n + 2$ alternating extrema to satisfy Chebyshev's equioscillation theorem for the true $L_\infty$ minimax polynomial $p_n^{\ast}$.

### 8. Linear, Regularized, and Nonlinear Least Squares (`linalg`, `optimize`)

For overdetermined data $\mathbf{A}\mathbf{x} \approx \mathbf{b}$ ($\mathbf{A} \in \mathbb{R}^{m \times n}$, $m \ge n$):
- Solving via Householder QR ($\mathbf{R}_1\mathbf{x} = \mathbf{Q}_1^\top\mathbf{b}$) avoids squaring $\kappa_2(\mathbf{A})$, keeping perturbation sensitivity proportional to $\kappa_2(\mathbf{A}) + \kappa_2(\mathbf{A})^2 \tan\theta$, where $\sin\theta = \lVert\mathbf{r}\rVert_2 / \lVert\mathbf{b}\rVert_2$ vanishes on small-residual problems.
- Rank-deficient or inverse-problem systems are stabilized by **truncated SVD pseudoinversion** $\mathbf{A}^{+} = \sum_{\sigma_i > \tau} \sigma_i^{-1}\mathbf{v}_i\mathbf{u}_i^\top$ or **Tikhonov ridge regularization** $\min_{\mathbf{x}} \bigl(\lVert\mathbf{A}\mathbf{x} - \mathbf{b}\rVert_2^2 + \lambda^2\lVert\mathbf{x}\rVert_2^2\bigr)$, applying smooth spectral filter factors $f_i = \sigma_i^2 / (\sigma_i^2 + \lambda^2)$.
- Nonlinear curve fitting $\min_{\boldsymbol{\theta}} \frac{1}{2}\lVert\mathbf{r}(\boldsymbol{\theta})\rVert_2^2$ is solved by **Levenberg–Marquardt** $(\mathbf{J}^\top\mathbf{J} + \mu\mathbf{D})\Delta\boldsymbol{\theta} = -\mathbf{J}^\top\mathbf{r}$, smoothly interpolating between Gauss–Newton ($\mu \to 0$) and scaled gradient descent ($\mu \to \infty$).

### 9. Discrete Fourier Transform, Bluestein Chirp-$z$, and Spectral Leakage (`fourier`)

The $N$-point DFT $X_k = \sum_{j=0}^{N-1} x_j \omega_N^{jk}$ ($\omega_N = e^{-2\pi i / N}$) is a scaled unitary transformation satisfying **Parseval's energy identity** $\sum_{j=0}^{N-1}\lvert x_j\rvert^2 = \frac{1}{N}\sum_{k=0}^{N-1}\lvert X_k\rvert^2$.
- **Cooley–Tukey radix-2 FFT** splits even and odd indices recursively to drop complexity from $\mathcal{O}(N^2)$ to $\frac{1}{2}N\log_2 N$ complex multiplications when $N = 2^q$.
- **Bluestein's chirp-$z$ identity** $2jk = j^2 + k^2 - (k - j)^2$ rewrites arbitrary-length (including prime-$N$) DFTs as an exact linear convolution padded to the next power of two, guaranteeing $\mathcal{O}(N\log N)$ runtime for *every* integer $N$.
- Sampling at rate $f_s$ folds any continuous frequency $f > f_{\text{Nyq}} = f_s / 2$ onto its alias $\lvert f - m f_s\rvert \le f_s / 2$; finite-window truncation convolves line spectra with a Dirichlet kernel ($\sim -13\text{ dB}$ sidelobes), attenuated to $-43\text{ dB}$ or $-58\text{ dB}$ by Hann or Blackman tapers at the cost of a wider main lobe.

*Primary references:* Trefethen (2019); Berrut & Trefethen (2004); de Boor (2001); Fritsch & Carlson (1980); Cooley & Tukey (1965); Brigham (1988).

---

## Part IV — Numerical Calculus, Automatic Differentiation, and Optimization

### 10. Finite Differences, Complex Step, AD, and Quadrature (`differentiation`, `quadrature`)

- **Step-size V-curve & Richardson extrapolation:** A central difference $\frac{f(x+h) - f(x-h)}{2h} = f'(x) + \frac{h^2}{6}f'''(x) + \mathcal{O}(h^4)$ incurs round-off $\lesssim u\lvert f(x)\rvert / h$, minimizing total error at $h_{\text{opt}} \sim (3 u \lvert f / f'''\rvert)^{1/3} \approx 5 \times 10^{-6}$. Fornberg's recursion generates exact finite-difference weights on arbitrary non-uniform stencils; Richardson extrapolation eliminates known powers of $h^2$ to build higher-order approximations and **Romberg integration**.
- **Complex-step & Automatic Differentiation:** For analytic $f$, Taylor expansion along the imaginary axis gives $f(x + ih) = f(x) + ih f'(x) - \frac{h^2}{2}f''(x) - i\frac{h^3}{6}f'''(x) + \dots$, so $\operatorname{Im}[f(x + ih)]/h = f'(x) + \mathcal{O}(h^2)$ involves **zero subtraction** and reaches $\mathcal{O}(u)$ accuracy at $h = 10^{-100}$ (Squire & Trapp, 1998). **Forward-mode dual numbers** $x + \varepsilon\dot{x}$ ($\varepsilon^2 = 0$) propagate directional derivatives $\mathbf{J}\mathbf{v}$ in one pass, whereas **reverse-mode backpropagation** on a dynamic computation graph computes the full gradient $\nabla L \in \mathbb{R}^n$ of a scalar objective in a single backward sweep independent of $n$.
- **Gaussian, Adaptive, Double-Exponential & Quasi-Monte Carlo Quadrature:**
  - **Golub–Welsch theorem (1969):** The $n$ Gauss–Legendre nodes and weights on $[-1, 1]$ (exact up to degree $2n - 1$) are the eigenvalues $\lambda_i$ and doubled first-component squares $2 v_{1,i}^2$ of the symmetric tridiagonal Jacobi recurrence matrix ($b_k = k / \sqrt{4k^2 - 1}$).
  - **Clenshaw–Curtis** integrates the FFT-computed Chebyshev interpolant in $\mathcal{O}(n\log n)$ operations; **Gauss–Kronrod $G_7\text{–}K_{15}$** embeds $7$ Gauss nodes inside a $15$-point rule for local adaptive subdivision; **Takahasi–Mori $\tanh\text{–}\sinh$** maps $(-1, 1) \to (-\infty, \infty)$ via $x = \tanh(\frac{\pi}{2}\sinh t)$ so integrand derivatives decay double-exponentially, curing integrable algebraic/logarithmic endpoint singularities; **Halton low-discrepancy QMC** improves $d$-dimensional integration from Monte Carlo $\mathcal{O}(N^{-1/2})$ toward $\mathcal{O}((\log N)^d / N)$ on smooth integrands.

### 11. Unconstrained and Constrained Optimization (`optimize`)

- **Unconstrained smooth minimization $\min_{\mathbf{x} \in \mathbb{R}^n} f(\mathbf{x})$:**
  - Steepest descent with exact line search on an SPD quadratic contracts energy at rate $\bigl(\frac{\kappa - 1}{\kappa + 1}\bigr)^2$, zig-zagging severely in narrow valleys ($\kappa \gg 1$).
  - **Damped / Trust-Region Dogleg Newton** combines the Cauchy steepest-descent step with the quadratic Newton step inside a dynamically adjusted radius $\Delta_k$, guaranteeing global convergence to second-order stationary points with local quadratic convergence.
  - **BFGS & L-BFGS** update an inverse-Hessian approximation $\mathbf{H}_k$ (or implicit $m$-pair two-loop recursion using $\mathcal{O}(mn)$ memory) satisfying the secant equation $\mathbf{H}_{k+1}\mathbf{y}_k = \mathbf{s}_k$; enforcing curvature $\mathbf{s}_k^\top\mathbf{y}_k > 0$ via Wolfe conditions preserves positive definiteness and superlinear convergence.
- **Constrained nonlinear & linear programming:**
  - First-order **Karush–Kuhn–Tucker (KKT)** optimality for $\min f(\mathbf{x})$ s.t. $\mathbf{h}(\mathbf{x}) = \mathbf{0},\ \mathbf{g}(\mathbf{x}) \le \mathbf{0}$ requires stationarity $\nabla f + \mathbf{J}_h^\top\boldsymbol{\lambda} + \mathbf{J}_g^\top\boldsymbol{\mu} = \mathbf{0}$, primal feasibility, dual non-negativity $\boldsymbol{\mu} \ge \mathbf{0}$, and complementary slackness $\mu_i g_i(\mathbf{x}^{\ast}) = 0$.
  - **Augmented Lagrangian** shifts multipliers $\boldsymbol{\lambda}_{k+1} = \boldsymbol{\lambda}_k + \rho\mathbf{h}(\mathbf{x}_k)$ so exact feasibility is reached at finite penalty $\rho$ without $\rho \to \infty$ ill-conditioning; **Sequential Quadratic Programming (SQP)** solves active-set quadratic subproblems equivalent to Newton steps on the KKT equations; **Primal–Dual Interior-Point LP** tracks the logarithmic barrier central path $x_i s_i = \tau \to 0$ with Mehrotra predictor–corrector directions.

*Primary references:* Fornberg (1988); Squire & Trapp (1998); Griewank & Walther (2008); Golub & Welsch (1969); Davis & Rabinowitz (1984); Takahasi & Mori (1974); Nocedal & Wright (2006).

---

## Part V — Initial-Value, Stiff, and Boundary-Value Differential Equations

### 12. Explicit, Adaptive, and Symplectic ODE Integrators (`ode`)

For $\mathbf{y}'(t) = \mathbf{f}(t, \mathbf{y}),\ \mathbf{y}(t_0) = \mathbf{y}_0$:
- An $s$-stage Runge–Kutta tableau $(\mathbf{A}, \mathbf{b}, \mathbf{c})$ achieves global order $p$ when its elementary weight polynomials match the rooted-tree Taylor coefficients up to order $p$ (local truncation error $\mathcal{O}(h^{p+1})$, global error $\mathcal{O}(h^p)$).
- **Dormand–Prince $\operatorname{RK}4(5)$** embeds a 4th-order companion $\hat{\mathbf{b}}$ inside a 7-stage 5th-order FSAL (*First Same As Last*, 6 effective evaluations/step) integrator, driving PI step control $h_{\text{new}} = h \cdot \min\bigl(5,\ \max(0.2,\ 0.9\,\text{err}^{-1/5})\bigr)$.
- **Störmer–Verlet / Velocity-Verlet** evolves separable Hamiltonian systems $H(\mathbf{q}, \mathbf{p}) = T(\mathbf{p}) + V(\mathbf{q})$ via an exact symplectic map ($\det \partial(\mathbf{q}_{n+1}, \mathbf{p}_{n+1}) / \partial(\mathbf{q}_n, \mathbf{p}_n) = 1$), conserving a shadow Hamiltonian $\tilde{H} = H + \mathcal{O}(h^2)$ with bounded oscillatory energy error over $10^5+$ periods where standard RK4 drifts secularly.

### 13. Stiffness, Stability Regions, BDF, and Radau IIA (`ode`)

Applying a Runge–Kutta step to Dahlquist's complex test equation $y' = \lambda y$ gives $y_{n+1} = R(z)\,y_n$ with $z = h\lambda$ and rational stability function

$$
R(z) = 1 + z\,\mathbf{b}^\top(\mathbf{I} - z\mathbf{A})^{-1}\mathbf{1} = \frac{\det(\mathbf{I} - z\mathbf{A} + z\mathbf{1}\mathbf{b}^\top)}{\det(\mathbf{I} - z\mathbf{A})}.
$$

- Every explicit $s$-stage RK method reduces $R(z)$ to a degree-$s$ polynomial ($1 + z + \frac{z^2}{2} + \dots$), which grows unboundedly as $\lvert z\rvert \to \infty$ — hence explicit stability domains $\mathcal{S} = \{z \in \mathbb{C} : \lvert R(z)\rvert \le 1\}$ are strictly bounded (e.g. $[-2, 0]$ on the negative real axis for Euler, $\approx [-2.785, 0]$ for RK4).
- **Dahlquist's Second Barrier:** No explicit linear multistep method can be A-stable, and the highest order of an **A-stable** ($\mathbb{C}^{-} \subseteq \mathcal{S}$) linear multistep method is $p = 2$, achieved with smallest error constant by the **Trapezoidal rule** $R(z) = \frac{1 + z/2}{1 - z/2}$ (which is A-stable but *not* L-stable since $\lvert R(-\infty)\rvert = 1$, causing ringing on ultra-stiff modes).
- **Backward Differentiation Formulas ($\operatorname{BDF}1\text{–}6$)** and **3-stage Order-5 Implicit Radau IIA** satisfy **L-stability** ($\lim_{\operatorname{Re} z \to -\infty} R(z) = 0$; BDF1–2 are strictly A/L-stable, BDF3–6 are $A(\alpha)$-stable while orders $\ge 7$ are zero-unstable, and Radau IIA is strictly A- and L-stable at order 5), integrating stiff chemical kinetics across $10^9$ eigenvalue ratios via fixed-step (`ode.bdf`, `ode.implicit_rk`) or stabilized embedded adaptive control (`ode.radau_adaptive`).

### 14. Boundary-Value Problems and Chebyshev Spectral Collocation (`bvp`)

For $y''(x) = p(x)y'(x) + q(x)y(x) + r(x)$ on $[a, b]$:
- Second-order central differences with fictitious ghost nodes at Robin boundaries $\alpha y + \beta y' = g$ preserve global $\mathcal{O}(h^2)$ accuracy across both interior and boundary nodes via an $\mathcal{O}(n)$ tridiagonal Thomas solve; nonlinear $y'' = f(x, y, y')$ converges quadratically under damped Newton–Thomas iterations or secant shooting.
- Discrete Sturm–Liouville operators $-(p y')' + q y = \lambda w y$ transform via $\mathbf{W}^{-1/2}\mathbf{A}\mathbf{W}^{-1/2}$ into symmetric tridiagonal eigenproblems recovering string/beam natural frequencies $(m\pi / L)^2 + \mathcal{O}(m^4 h^2)$.
- **Chebyshev spectral collocation** replaces local 3-point stencils with the dense $(N+1)\times(N+1)$ differentiation matrix $\mathbf{D}_N$ on $x_j = \cos(j\pi/N)$, converging exponentially ($\mathcal{O}(C^{-N})$) so $N = 16\text{–}24$ points reach machine precision on analytic BVPs.

*Primary references:* Hairer, Nørsett & Wanner (1993); Hairer & Wanner (1996); Ascher & Petzold (1998); Trefethen (2000).

---

## Part VI — Partial Differential Equations, Finite Elements, and Synthesis

### 15. Parabolic Diffusion, Hyperbolic Waves, and TVD Finite Volumes (`pde`)

Von Neumann Fourier mode insertion $u_j^n = g^n e^{i k j \Delta x}$ characterizes linear constant-coefficient stability via $\lvert g(\xi)\rvert \le 1$ for all phase angles $\xi = k\Delta x \in [-\pi, \pi]$:
- **1D Heat equation ($u_t = \kappa u_{xx}$, $r = \kappa\Delta t / \Delta x^2$):** The $\theta$-method has amplification factor

  $$
  g(\xi) = \frac{1 - 4(1 - \theta)r\sin^2(\xi/2)}{1 + 4\theta r\sin^2(\xi/2)}.
  $$

  Explicit FTCS ($\theta = 0$) requires $r \le \frac{1}{2}$; Crank–Nicolson ($\theta = \frac{1}{2}$) is second-order $\mathcal{O}(\Delta t^2 + \Delta x^2)$ and unconditionally A-stable ($\lvert g\rvert \le 1\ \forall r > 0$), though $g(\pi) \to -1$ as $r \to \infty$ (cured by Rannacher's two half-step Backward-Euler startup); Backward Euler ($\theta = 1$) is unconditionally L-stable. In 2D, **Peaceman–Rachford ADI** splits each step into two $\mathcal{O}(N)$ tridiagonal sweeps while retaining unconditional second-order stability.
- **Wave & Advection equations ($u_{tt} = c^2 u_{xx}$, $u_t + a u_x = 0$):** Explicit leapfrog wave propagation and 1D advection require the **Courant–Friedrichs–Lewy (CFL)** domain-of-dependence condition $\lvert\nu\rvert \le 1$ ($\nu = c\Delta t / \Delta x$ or $a\Delta t / \Delta x$). By **Godunov's barrier theorem (1959)**, any *linear* monotone (oscillation-free) advection scheme is at most first-order accurate (upwind numerical diffusion $\frac{1}{2}\lvert a\rvert\Delta x(1 - \lvert\nu\rvert)u_{xx}$). High-resolution finite-volume schemes equip Lax–Wendroff antidiffusive fluxes with nonlinear **Sweby TVD limiters** (`minmod`, `van_leer`, `mc`, `superbee`), satisfying $\operatorname{TV}(u^{n+1}) = \sum_j \lvert u_{j+1}^{n+1} - u_j^{n+1}\rvert \le \operatorname{TV}(u^n)$ while maintaining second-order accuracy on smooth profiles.

### 16. Elliptic PDEs and the Galerkin Finite Element Method (`fem`)

Multiplying $-\nabla\cdot(\kappa\nabla u) = f$ on $\Omega \subset \mathbb{R}^2$ by a test function $v \in V_0 = \{v \in H^1(\Omega) : v|_{\Gamma_D} = 0\}$ and integrating by parts via Green's identity lowers derivative requirements from second to first order and incorporates Neumann/Robin fluxes $\kappa\frac{\partial u}{\partial n} = g_N - h_c(u - u_\infty)$ naturally into the boundary integral:

$$
\int_\Omega \kappa\nabla u \cdot \nabla v\,\mathrm{d}\Omega + \int_{\Gamma_R} h_c u v\,\mathrm{d}\Gamma = \int_\Omega f v\,\mathrm{d}\Omega + \int_{\Gamma_N} g_N v\,\mathrm{d}\Gamma + \int_{\Gamma_R} h_c u_\infty v\,\mathrm{d}\Gamma.
$$

Over a conforming triangulation $\mathcal{T}_h$ of piecewise-linear ($P_1$) hat functions $\{\varphi_i\}_{i=1}^{N_h}$:
- Constant element gradients $\nabla\varphi_\alpha = \frac{1}{2\lvert K\rvert}[y_\beta - y_\gamma,\ x_\gamma - x_\beta]^\top$ assemble local $3 \times 3$ SPD element stiffness blocks $K_{\alpha\beta}^{(e)} = \kappa_e \lvert K\rvert\,\nabla\varphi_\alpha \cdot \nabla\varphi_\beta$ into the global sparse SPD system $\mathbf{K}\mathbf{u} = \mathbf{f}$.
- **Céa's Lemma + Aubin–Nitsche Duality:** Because $u_h$ is the exact $a(\cdot, \cdot)$-orthogonal projection of $u$ onto $V_h$, $P_1$ elements pass Iron's linear **patch test** up to machine precision on arbitrary distorted triangles and converge on smooth $H^2(\Omega)$ solutions at optimal rates

  $$
  \lVert\nabla(u - u_h)\rVert_{L^2(\Omega)} \le C_1 h\,\lvert u\rvert_{H^2(\Omega)}, \qquad \lVert u - u_h\rVert_{L^2(\Omega)} \le C_2 h^2\,\lvert u\rvert_{H^2(\Omega)}.
  $$

*Primary references:* Courant, Friedrichs & Lewy (1928); Peaceman & Rachford (1955); Harten (1983); LeVeque (2002, 2007); Hughes (2000).
