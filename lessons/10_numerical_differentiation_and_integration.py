# %% [markdown]
# # 10 · Numerical Differentiation and Integration
#
# Differentiation and integration sit at opposite ends of numerical conditioning: dividing a small
# function difference by a small step size $h$ amplifies measurement noise and IEEE 754 rounding
# error, whereas weighted summation across an interval averages and smooths them. Yet both operations
# rest on the same constructive principles — local polynomial or exponential approximation,
# asymptotic error expansion for Neville-Richardson extrapolation, orthogonal-polynomial spectral
# node placement, and coordinate transformations that remove singularities or subtractive
# cancellation. This chapter develops Fornberg's arbitrary-stencil difference weights, optimal step
# selection, complex-step and forward/reverse automatic differentiation, Newton-Cotes and Romberg
# integration, Golub-Welsch Gaussian quadrature, globally adaptive Gauss-Kronrod refinement,
# double-exponential `tanh-sinh` quadrature for singular turbulent wall flows, and quasi-Monte Carlo
# integration in eight dimensions.
#
# **Prerequisites:** Floating-point cancellation (Chapter 01), symmetric tridiagonal eigenvalues
# (Chapter 06), and Lagrange polynomial interpolation (Chapter 07).
#
# **Estimated time:** 90 min.

# %%
from scipy import integrate as sint
from engnumeric import differentiation as dif, quadrature as q

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Derive finite-difference weights on arbitrary stencils** via Fornberg's recursion and balance
#    $\mathcal{O}(h^p)$ truncation error against $\mathcal{O}(\varepsilon_{\text{mach}} / h^m)$
#    cancellation error to predict the optimal step $h_{\text{opt}} \sim \varepsilon_{\text{mach}}^{1/(p+m)}$.
# 2. **Eliminate subtractive cancellation in derivative evaluation** using Neville-Richardson
#    extrapolation, the Squire-Trapp complex-step approximation, forward-mode dual numbers, and
#    reverse-mode computational-graph backpropagation.
# 3. **Construct Gaussian quadrature rules from orthogonal-polynomial recurrences** via the
#    Golub-Welsch symmetric tridiagonal eigenvalue theorem, and compare Newton-Cotes, Romberg,
#    Clenshaw-Curtis, and Gauss-Legendre convergence rates.
# 4. **Select specialised integrators for peaks, endpoint singularities, and high dimensions**,
#    applying adaptive Gauss-Kronrod $(7, 15)$ bisection, double-exponential `tanh-sinh` quadrature,
#    and low-discrepancy Halton quasi-Monte Carlo sequences.
#
# ### Engineering Context
#
# Two contrasting fluid and structural calculations motivate the full toolkit of this chapter:
#
# - **Sensitivity gradients in simulation-driven design:** Gradient-based structural and process
#   optimisers (Chapter 11) require accurate partial derivatives $\partial J / \partial \theta_j$ of
#   outputs computed by black-box or legacy solvers. Perturbing $\theta_j$ by too large a step $h$
#   introduces curvature bias; perturbing by too small an $h$ erases leading significant digits.
#   Complex-step and automatic differentiation bypass this V-shaped accuracy ceiling entirely, while
#   reverse-mode adjoint propagation obtains gradients with respect to thousands of design variables
#   at a small multiple of one forward solve.
# - **Volumetric discharge of turbulent pipe flow:** Integrating an axisymmetric velocity profile
#   $Q = \int_0^R 2\pi r u(r) dr$ appears elementary until turbulence enters. Under Prandtl's
#   empirical $1/7$ power law $u(r) = U_{\max}(1 - r / R)^{1/7}$, the radial velocity gradient
#   $du / dr \propto -(1 - r / R)^{-6/7}$ diverges to $-\infty$ at the pipe wall $r = R$. That
#   endpoint derivative singularity destroys the high-order Taylor remainder that Simpson's rule and
#   Gauss-Legendre quadrature rely upon, motivating the double-exponential `tanh-sinh` coordinate
#   map.
#
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Finite-Difference Stencils and the Truncation-versus-Rounding V-Curve
#
# Given $n$ distinct stencil nodes $x_0', x_1', \dots, x_{n-1}'$, differentiating the degree $n - 1$
# Lagrange interpolant $m$ times at target location $x_{\ast}$ produces an exact linear functional
# $f^{(m)}(x_{\ast}) \approx \sum_{j=0}^{n-1} w_j f(x_j')$ for all polynomials of degree $\le n - 1$.
# Fornberg (1988) derived a stable nested recursion that computes all weights $w_j$ up to derivative
# order $m$ in $\mathcal{O}(m n^2)$ operations without forming ill-conditioned Vandermonde inverses.
#
# On a uniform grid $x_j' = x + s_j h$ with dimensionless integer offsets $s_j$, a scheme of
# truncation order $p$ evaluating the derivative of order $m$ incurs both a Taylor remainder
# $\mathcal{O}(h^p)$ and floating-point evaluation noise $\lvert \delta f \rvert \lesssim \varepsilon_{\text{mach}} \lvert f(x) \rvert$
# amplified by $h^{-m}$:
#
# $$
# E_m(h) = \left\lvert \frac{1}{h^m}\sum_{j} w_j \operatorname{fl}\bigl(f(x + s_j h)\bigr) - f^{(m)}(x) \right\rvert \lesssim C_p h^p + \frac{C_{\text{ro}} \varepsilon_{\text{mach}}}{h^m} \tag{10.1}
# $$
#
# Setting $dE_m / dh = 0$ yields the characteristic optimal step scaling and minimum achievable
# error floor:
#
# $$
# h_{\text{opt}} \asymp \varepsilon_{\text{mach}}^{1 / (p + m)}, \qquad E_m(h_{\text{opt}}) \asymp \varepsilon_{\text{mach}}^{p / (p + m)} \tag{10.2}
# $$
#
# For $m = 1$ in IEEE 754 double precision ( $\varepsilon_{\text{mach}} \approx 2.22 \times 10^{-16}$ ),
# equation (10.2) gives $h_{\text{opt}} \approx 1.5 \times 10^{-8}$ for a forward difference
# ( $p = 1$, losing half the significand ), $h_{\text{opt}} \approx 6.1 \times 10^{-6}$ for a
# 3-point central difference ( $p = 2$, $\sim 11$ accurate digits ), and
# $h_{\text{opt}} \approx 7.4 \times 10^{-4}$ for a 5-point central difference ( $p = 4$, $\sim 13$
# digits ).
#
# ### Complex-Step and Forward / Reverse Automatic Differentiation
#
# When $f(z)$ is real-analytic and implemented with complex-safe operations, expanding $f(x + i h)$
# in powers of $i h$ yields $f(x + i h) = f(x) + i h f'(x) - \frac{1}{2} h^2 f''(x) - \frac{i}{6} h^3 f'''(x) + \cdots$.
# Taking the imaginary part isolates $f'(x)$ **with zero subtraction**:
#
# $$
# f'(x) = \frac{\operatorname{Im} f(x + i h)}{h} + \frac{h^2}{6} f'''(x) + \mathcal{O}(h^4) \tag{10.3}
# $$
#
# Because no two nearly equal numbers are subtracted, choosing $h = 10^{-20}$ (or even $10^{-200}$ )
# pushes the $\mathcal{O}(h^2)$ truncation term far below underflow and recovers $f'(x)$ to full
# machine precision (Squire & Trapp, 1998).
#
# **Automatic differentiation (AD)** replaces approximate perturbation $i h$ with exact chain-rule
# algebra. In forward mode, replacing every scalar $v$ by a **dual number** $v + \dot{v}\epsilon$
# satisfying $\epsilon^2 = 0$ propagates values and directional derivatives simultaneously through
# $g(v + \dot{v}\epsilon) = g(v) + g'(v)\dot{v}\epsilon$. For $F : \mathbb{R}^d \to \mathbb{R}^k$,
# forward mode computes one column of the Jacobian per pass ( $d$ passes for a gradient when $k = 1$ ).
# In **reverse mode**, a forward pass records a directed acyclic computational graph of elementary
# operations and local partials $\partial v_\ell / \partial v_j$, after which a single backward
# topological sweep accumulates adjoints $\bar{v} _ j = \partial y / \partial v_j$:
#
# $$
# \bar{v}_y = 1, \qquad \bar{v}_j = \sum_{\ell \in \operatorname{children}(j)} \bar{v}_\ell \frac{\partial v_\ell}{\partial v_j} \tag{10.4}
# $$
#
# Equation (10.4) delivers the entire $d$ component gradient $\nabla f(\mathbf{x})$ in *one* reverse
# sweep whose arithmetic cost is at most a small constant multiple of evaluating $f(\mathbf{x})$ once.
#
# ### Golub-Welsch Gaussian Quadrature, Adaptive Gauss-Kronrod, and Tanh-Sinh
#
# Composite trapezoid and Simpson rules use fixed equispaced abscissas and integrate polynomials up
# to degrees $1$ and $3$ respectively; **Romberg integration** applies Neville-Richardson
# extrapolation $R_{i, k} = R_{i, k-1} + (R_{i, k-1} - R_{i-1, k-1}) / (4^k - 1)$ across halved
# trapezoid steps to cancel $h^2, h^4, \dots$ Euler-Maclaurin error terms. By freeing both the $n$
# nodes $x_j$ and $n$ weights $w_j$, **Gaussian quadrature** achieves exactness up to polynomial
# degree $2n - 1$ against a non-negative weight $\omega(x)$ of total mass $\mu_0 = \int \omega(x) dx$.
# If the monic orthogonal polynomials satisfy the three-term recurrence
# $\pi_{k+1}(x) = (x - \alpha_k)\pi_k(x) - \beta_k \pi_{k-1}(x)$, Golub and Welsch (1969) proved
# that the Gauss nodes and weights come directly from the eigendecomposition $\mathbf{J}\mathbf{V} = \mathbf{V}\boldsymbol{\Lambda}$
# of the $n \times n$ symmetric tridiagonal Jacobi matrix:
#
# $$
# \mathbf{J} = \begin{bmatrix} \alpha_0 & \sqrt{\beta_1} & & \\ \sqrt{\beta_1} & \alpha_1 & \ddots & \\ & \ddots & \ddots & \sqrt{\beta_{n-1}} \\ & & \sqrt{\beta_{n-1}} & \alpha_{n-1} \end{bmatrix}, \qquad x_j = \lambda_j, \qquad w_j = \mu_0 v_{0, j}^2 \tag{10.5}
# $$
#
# When an integrand exhibits localised interior peaks, QUADPACK's **adaptive Gauss-Kronrod** $(7, 15)$
# algorithm interleaves $8$ Kronrod nodes between the $7$ Gauss-Legendre nodes on each subinterval,
# uses $\lvert K_{15} - G_7 \rvert$ as a free local error estimator, and repeatedly bisects the worst
# subinterval in a max-heap until $\sum_e \lvert K_{15}^{(e)} - G_7^{(e)} \rvert \le \text{tol}$.
#
# When an integrand has integrable endpoint singularities at $x = \pm 1$ (such as $\ln(1 + x)$,
# $(1 - x)^{-1/2}$, or turbulent wall shear $(1 - r / R)^{1/7}$ ), mapping $[-1, 1] \leftrightarrow (-\infty, \infty)$
# via Takahasi and Mori's (1974) **double-exponential `tanh-sinh` transformation**
#
# $$
# \int_{-1}^{1} g(x) dx = \int_{-\infty}^{\infty} g\bigl(\psi(t)\bigr) \psi'(t) dt, \qquad \psi(t) = \tanh\left(\frac{\pi}{2}\sinh t\right), \qquad \psi'(t) = \frac{\frac{\pi}{2}\cosh t}{\cosh^2\left(\frac{\pi}{2}\sinh t\right)} \tag{10.6}
# $$
#
# forces $\psi'(t)$ to decay doubly exponentially as $\exp(-\frac{\pi}{2} e^{\lvert t \rvert})$, so
# the plain composite trapezoid rule in $t \in [-t_{\max}, t_{\max}]$ converges almost exponentially
# without ever evaluating $g(\pm 1)$.
#
# Finally, over the $d$ dimensional hypercube $[0, 1]^d$, tensor-product rules require $n^d$ points
# (the curse of dimensionality). Plain **Monte Carlo** averages $N$ uniform random draws with
# dimension-independent standard error $\sigma_f / \sqrt{N}$, whereas **quasi-Monte Carlo (QMC)**
# evaluates low-discrepancy radical-inverse **Halton sequences** (using distinct prime bases
# $b_1 = 2, b_2 = 3, \dots, b_d$ per coordinate) to achieve Koksma-Hlawka convergence
# $\mathcal{O}((\log N)^d / N)$ on smooth integrands of bounded Hardy-Krause variation.
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $h, p, m$ | Finite-difference step size, truncation accuracy order, and derivative order | Step units; integers $p, m \ge 1$ |
# | $\varepsilon_{\text{mach}}, h_{\text{opt}}$ | IEEE 754 machine epsilon ( $\approx 2.22 \times 10^{-16}$ ) and error-minimising step | Dimensionless; step units |
# | $a + b\epsilon, \bar{v} _ j$ | Forward-mode dual number ( $\epsilon^2 = 0$ ) and reverse-mode adjoint sensitivity | Primal / derivative units |
# | $\mathbf{J}, \mu_0$ | Golub-Welsch symmetric tridiagonal Jacobi matrix and zeroth weight moment | $\mathbb{R}^{n \times n}$; $\int \omega(x) dx$ |
# | $\psi(t), \psi'(t)$ | Double-exponential `tanh-sinh` coordinate map and Jacobian weight | $t \in \mathbb{R} \to (-1, 1)$ |
# | $R, U_{\max}, Q$ | Pipe inner radius, centreline velocity, and volumetric flow rate | $\text{m}$; $\text{m s}^{-1}$; $\text{m}^3\text{ s}^{-1}$ |
#
# ### Worked Arithmetic Example
#
# Verify two analytical benchmarks by hand before calling code:
#
# 1. **Two-point Golub-Welsch Gauss-Legendre rule** ( $n = 2$ on $[-1, 1]$ ):
#    For Legendre polynomials ( $\omega(x) = 1$, $\mu_0 = \int_{-1}^{1} 1 dx = 2$ ), the monic
#    recurrence coefficients are $\alpha_k = 0$ and $\beta_k = k^2 / (4k^2 - 1)$, giving
#    $\beta_1 = 1 / 3$. Equation (10.5) forms the $2 \times 2$ Jacobi matrix
#    $\mathbf{J} = [0,\ 1/\sqrt{3};\ 1/\sqrt{3},\ 0]$, whose
#    eigenvalues are $x _ {1,2} = \mp 1 / \sqrt{3} \approx \mp 0.5773502692$ with unit eigenvectors
#    $\mathbf{v} _ {1,2} = \frac{1}{\sqrt{2}}[1, \mp 1]^{\mathsf{T}}$. The weights are
#    $w_{1,2} = \mu_0 v_{0, j}^2 = 2 \cdot (1 / 2) = 1$. Testing degree $2n - 1 = 3$ monomials gives
#    $w_1 x_1^2 + w_2 x_2^2 = (-1/\sqrt{3})^2 + (1/\sqrt{3})^2 = 2 / 3 = \int_{-1}^{1} x^2 dx$
#    and $w_1 x_1^3 + w_2 x_2^3 = 0 = \int_{-1}^{1} x^3 dx$ identically.
# 2. **Closed-form turbulent 1/7 power-law pipe discharge:**
#    For $R = 0.05\text{ m}$ and $U_{\max} = 2.0\text{ m s}^{-1}$, substituting $s = 1 - r / R$
#    (so $r = R(1 - s)$ and $dr = -R ds$ ) transforms the flow integral into two elementary beta terms:
#
# $$
# Q = \int_0^R 2\pi r U_{\max}\left(1 - \frac{r}{R}\right)^{1/7} dr = 2\pi U_{\max} R^2 \int_0^1 (1 - s) s^{1/7} ds = 2\pi U_{\max} R^2 \left(\frac{7}{8} - \frac{7}{15}\right) = \frac{49}{120} \cdot 2\pi U_{\max} R^2 \tag{10.7}
# $$
#
#    Substituting $R = 0.05\text{ m}$ and $U_{\max} = 2.0\text{ m s}^{-1}$ gives
#    $Q = \frac{49}{120} \cdot 2\pi (2.0)(0.0025) = 0.012828170\text{ m}^3\text{ s}^{-1} = 12.828170\text{ L s}^{-1}$
#    (a mean-to-centreline velocity ratio $\bar{U} / U_{\max} = 49 / 60 \approx 0.8167$, compared
#    with $0.5000$ for laminar Poiseuille flow).
#
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# Below we build two core algorithms from scratch in pure Python/NumPy: (1) a minimal forward-mode
# dual-number class `ScratchDual` tested on Squire and Trapp's (1998) benchmark
# $f(x) = e^x / \sqrt{\sin^3 x + \cos^3 x}$ at $x = 1.5$, and (2) `scratch_golub_welsch_legendre(n)`
# constructing the $n$ point Gauss-Legendre rule directly from equation (10.5). Both are verified
# against `engnumeric.differentiation` and `engnumeric.quadrature`.

# %%
import math


class ScratchDual:
    """Minimal forward-mode dual number a + b * eps with eps^2 = 0."""

    def __init__(self, val: float, der: float = 0.0):
        self.val = float(val)
        self.der = float(der)

    def __add__(self, other):
        o = other if isinstance(other, ScratchDual) else ScratchDual(other)
        return ScratchDual(self.val + o.val, self.der + o.der)

    def __truediv__(self, other):
        o = other if isinstance(other, ScratchDual) else ScratchDual(other)
        return ScratchDual(self.val / o.val, (self.der * o.val - self.val * o.der) / (o.val**2))

    def __pow__(self, p: int):
        return ScratchDual(self.val**p, p * (self.val ** (p - 1)) * self.der)


def dual_exp(z: ScratchDual) -> ScratchDual:
    ev = math.exp(z.val)
    return ScratchDual(ev, ev * z.der)


def dual_sin(z: ScratchDual) -> ScratchDual:
    return ScratchDual(math.sin(z.val), math.cos(z.val) * z.der)


def dual_cos(z: ScratchDual) -> ScratchDual:
    return ScratchDual(math.cos(z.val), -math.sin(z.val) * z.der)


def dual_sqrt(z: ScratchDual) -> ScratchDual:
    sv = math.sqrt(z.val)
    return ScratchDual(sv, 0.5 * z.der / sv)


def scratch_golub_welsch_legendre(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy Golub-Welsch Legendre nodes and weights on [-1, 1]."""
    k = np.arange(1, n, dtype=float)
    off = k / np.sqrt(4.0 * k**2 - 1.0)
    J = np.diag(off, 1) + np.diag(off, -1)
    eigvals, eigvecs = np.linalg.eigh(J)
    weights = 2.0 * (eigvecs[0, :] ** 2)
    return eigvals, weights


# 1. Verify Squire-Trapp derivative across Dual AD, complex-step (h = 1e-200), and Richardson
f_st_num = lambda x: np.exp(x) / np.sqrt(np.sin(x) ** 3 + np.cos(x) ** 3)
f_st_lib = lambda x: dif.exp(x) / dif.sqrt(dif.sin(x) ** 3 + dif.cos(x) ** 3)
z_seed = ScratchDual(1.5, 1.0)
d_scratch = (dual_exp(z_seed) / dual_sqrt(dual_sin(z_seed) ** 3 + dual_cos(z_seed) ** 3)).der
d_lib_ad = dif.derivative(f_st_lib, 1.5)
d_cstep = dif.complex_step(f_st_num, 1.5, h=1e-200)
d_rich = dif.richardson_derivative(f_st_num, 1.5, h=0.1, levels=6)["value"]

assert abs(d_scratch - d_lib_ad) < 1e-15
assert abs(d_cstep - d_lib_ad) < 1e-14
assert abs(d_rich - d_lib_ad) < 1e-12

# 2. Verify reverse-mode AD gradient on 6-D Rosenbrock against forward-mode AD
rosen_ad = lambda v: sum((1.0 - v[i]) ** 2 + 100.0 * (v[i + 1] - v[i] ** 2) ** 2 for i in range(len(v) - 1))
x_r6 = np.full(6, 0.5)
val_r6, grad_rev = dif.gradient_reverse(rosen_ad, x_r6)
grad_fwd = dif.gradient_forward(rosen_ad, x_r6)
assert np.allclose(grad_rev, grad_fwd, rtol=1e-14, atol=1e-14)

# 3. Verify Fornberg 5-point central weights and Golub-Welsch 5-point Gauss-Legendre rule
w_fd5 = dif.fd_weights(0.0, [-2, -1, 0, 1, 2], 1)
assert np.allclose(w_fd5, [1 / 12, -2 / 3, 0.0, 2 / 3, -1 / 12], atol=1e-14)

xg_scr, wg_scr = scratch_golub_welsch_legendre(5)
xg_lib, wg_lib = q.gauss(5, "legendre")
assert np.allclose(xg_scr, xg_lib, atol=1e-14) and np.allclose(wg_scr, wg_lib, atol=1e-14)
assert abs(float(wg_scr @ (xg_scr**8)) - 2.0 / 9.0) < 1e-14

print(
    f"Squire-Trapp f'(1.5):\n"
    f"  ScratchDual = {d_scratch:.15f} | complex_step(1e-200) = {d_cstep:.15f} | Richardson = {d_rich:.15f}\n"
    f"6-D Rosenbrock reverse-mode vs forward-mode max |grad diff|: {np.max(np.abs(grad_rev - grad_fwd)):.2e}\n"
    f"5-point Golub-Welsch integral of x^8 on [-1, 1]: {float(wg_scr @ (xg_scr**8)):.15f} (exact 2/9 = {2/9:.15f})"
)

# %% [markdown]
# > **Numerical Watch-Outs:**
# > - **Non-analytic branches break complex-step differentiation:** `np.abs(z)` maps $x + i h \mapsto \sqrt{x^2 + h^2} \in \mathbb{R}$,
# >   whose imaginary part is identically *zero*, causing `dif.complex_step` to return `0.0` silently.
# >   Similarly, `max(x, 0)` or `np.conj(z)` violate the Cauchy-Riemann equations. Replace `abs(z)`
# >   by signed branches `(z if z.real >= 0 else -z)` before applying `complex_step`.
# > - **Endpoint cancellation in `tanh-sinh` abscissas:** For $\lvert t \rvert \ge 3.5$,
# >   $\tanh(\frac{\pi}{2}\sinh t)$ rounds directly to $\pm 1.0$ in `float64`, which would evaluate a
# >   singular integrand at the boundary $a$ or $b$ and trigger `ZeroDivisionError` or `inf`.
# >   Instead, compute the inward offset $d = \frac{b - a}{2} / (e^u \cosh u)$ directly (which never
# >   suffers $1 - \tanh u$ cancellation) and skip terms only once `a + d == a` in floating-point.
# > - **High-dimensional Halton correlation at small sample sizes:** Coordinates $7$ and $8$ of a Halton
# >   sequence use prime bases $17$ and $19$, producing diagonal stripes for $N \lesssim 500$ before
# >   the radical-inverse digits fill $[0, 1)^2$. Always test QMC convergence across multiple powers
# >   of two ( $N \ge 2^{12}$ ) or apply digit scrambling in high dimensions.
#
# ## 4. Library Workflow and Publication Visuals
#
# ### Differentiation V-Curves, Smooth Quadrature, and Adaptive Peak Refinement
#
# We first map the empirical truncation-versus-rounding V-curve of forward ( $p = 1$ ), 3-point
# central ( $p = 2$ ), and 5-point central ( $p = 4$ ) finite differences alongside `dif.complex_step`
# on $f(x) = \sin x$ at $x = 1.0$ across fifteen orders of magnitude in $h \in [10^{-15}, 1]$.
# Next, we benchmark composite trapezoid, Simpson, Romberg, and Gauss-Legendre rules on
# $\int_0^{\pi/2} e^x \cos x dx = (e^{\pi/2} - 1) / 2$, and deploy `q.adaptive` (QUADPACK Gauss-Kronrod
# $(7, 15)$ ) on a two-spike Lorentzian profile
# $g_{\text{peak}}(x) = [(x - 0.3)^2 + 10^{-4}]^{-1} + [(x - 0.8)^2 + 4 \times 10^{-4}]^{-1}$.

# %%
hs_grid = np.logspace(-15, 0, 180)
exact_cos1 = float(np.cos(1.0))
vcurves = {}
for key, scheme, pts, order_p in (
    ("Forward (p=1)", "forward", None, 1),
    ("Central 3-pt (p=2)", "central", None, 2),
    ("Central 5-pt (p=4)", "central", 5, 4),
):
    errs = np.array([abs(dif.finite_difference(np.sin, 1.0, float(h), scheme, points=pts) - exact_cos1) for h in hs_grid])
    vcurves[key] = (errs, dif.optimal_step(order_p))
cstep_errs = np.array([abs(dif.complex_step(np.sin, 1.0, float(h)) - exact_cos1) for h in hs_grid])

# Smooth quadrature comparison on int_0^(pi/2) exp(x) cos(x) dx
g_smooth = lambda x: np.exp(x) * np.cos(x)
exact_smooth = 0.5 * (np.exp(0.5 * np.pi) - 1.0)
quad_rows = []
for n_q in (4, 8, 16, 32):
    e_trap = abs(q.composite(g_smooth, 0.0, 0.5 * np.pi, n_q, "trapezoid") - exact_smooth)
    e_simp = abs(q.composite(g_smooth, 0.0, 0.5 * np.pi, n_q, "simpson") - exact_smooth)
    e_gl = abs(q.gauss_legendre(g_smooth, 0.0, 0.5 * np.pi, n_q) - exact_smooth)
    quad_rows.append((n_q, e_trap, e_simp, e_gl))

rom_tab = q.romberg(g_smooth, 0.0, 0.5 * np.pi, levels=6)
assert abs(rom_tab[-1, -1] - exact_smooth) < 1e-13
assert quad_rows[1][3] < 1e-14  # 8-point Gauss-Legendre already hits machine precision

table(
    quad_rows,
    ["n (intervals or nodes)", "Trapezoid O(h^2)", "Simpson O(h^4)", "Gauss-Legendre (2n-1)"],
    fmt="%.2e",
)

# Globally adaptive Gauss-Kronrod (7, 15) on sharp interior Lorentzian peaks
g_peaks = lambda x: 1.0 / ((x - 0.3) ** 2 + 1e-4) + 1.0 / ((x - 0.8) ** 2 + 4e-4)
ad_res = q.adaptive(g_peaks, 0.0, 1.0, tol=1e-10)
ref_peaks, _ = sint.quad(g_peaks, 0.0, 1.0, limit=200, epsabs=1e-12, epsrel=1e-12)
assert ad_res["converged"] and abs(ad_res["value"] - ref_peaks) < 1e-10
print(
    f"\nRomberg R[5, 5] error: {abs(rom_tab[5, 5] - exact_smooth):.2e}\n"
    f"Adaptive Gauss-Kronrod: {ad_res['value']:.10f} (est err {ad_res['error']:.2e}, "
    f"{ad_res['evaluations']} evals across {len(ad_res['intervals'])} subintervals; SciPy quad diff = {abs(ad_res['value'] - ref_peaks):.2e})"
)

# %% [markdown]
# #### How to Read the Smooth Quadrature Table
#
# - **Algebraic versus spectral convergence:** Doubling $n$ from $16$ to $32$ divides the composite
#   trapezoid error by $2^2 = 4$ ( $4.67 \times 10^{-3} \to 1.17 \times 10^{-3}$ ) and Simpson's
#   error by $2^4 = 16$ ( $3.95 \times 10^{-6} \to 2.46 \times 10^{-7}$ ). By contrast,
#   `Gauss-Legendre` reaches $6.66 \times 10^{-16}$ (full IEEE 754 precision) with only $n = 8$
#   function evaluations because $e^x \cos x$ is entire and its degree $15$ polynomial approximation
#   error is already below unit roundoff.

# %%
fig, axes = figure(1, 2)

# Panel (a): Finite-difference truncation-roundoff V-curves vs complex-step derivative
vc_styles = [
    ("Forward (p=1)", COLORS["crimson"], "-"),
    ("Central 3-pt (p=2)", COLORS["cobalt"], "-"),
    ("Central 5-pt (p=4)", COLORS["plum"], "-."),
]
for key, col, ls in vc_styles:
    errs, h_opt = vcurves[key]
    axes[0].loglog(hs_grid, np.maximum(errs, 1e-17), ls=ls, color=col, lw=1.55, label=key)
    axes[0].axvline(h_opt, color=col, ls=":", lw=0.9, alpha=0.75)
axes[0].loglog(hs_grid, np.maximum(cstep_errs, 1e-17), "--", color=COLORS["cerulean"], lw=1.8, label="Complex step $\\mathcal{O}(h^2)$")
slope_triangle(axes[0], 1e-12, 1.5e-2, -1.0, width_decades=1.2, label="roundoff $h^{-1}$", above=True, color=COLORS["muted"])
axes[0].set_xlim(1e-15, 1.0)
axes[0].set_ylim(5e-18, 4.0)
axes[0].set_xlabel("Step size $h$ (-)")
axes[0].set_ylabel("Absolute error $|D_h(\\sin)(1) - \\cos(1)|$ (-)")
axes[0].legend(loc="lower left", fontsize=7.2)
panel_label(axes[0], "(a)", "Truncation vs round-off V-curves")

# Panel (b): Adaptive Gauss-Kronrod subinterval clustering around sharp Lorentzian peaks
iv_mids = np.array([0.5 * (a + b) for a, b in ad_res["intervals"]])
iv_widths = np.array([b - a for a, b in ad_res["intervals"]])
axes[1].semilogy(iv_mids, iv_widths, "o", color=COLORS["cobalt"], ms=3.8, label=f"GK(7,15) intervals ({len(iv_widths)})")
axes[1].axvline(0.3, color=COLORS["crimson"], ls="--", lw=1.0, label="Peak centres $x = 0.3, 0.8$")
axes[1].axvline(0.8, color=COLORS["crimson"], ls="--", lw=1.0)
axes[1].set_xlim(0.0, 1.0)
axes[1].set_ylim(1e-4, 0.3)
axes[1].set_xlabel("Subinterval midpoint $x$ (-)")
axes[1].set_ylabel("Accepted interval width $\\Delta x_i$ (-)")
axes[1].legend(loc="lower center", fontsize=7.5)
panel_label(axes[1], "(b)", "Adaptive Gauss-Kronrod refinement")

show_figure(fig, "ch10_diff_vcurve_and_adaptive_gk")

# %% [markdown]
# **Figure 10.1.** (a) Truncation-versus-cancellation step-size V-curves for forward and central finite differences contrasted with subtraction-free complex-step differentiation down to $h = 10^{-15}$. (b) Automatic subinterval clustering by adaptive `G7`–`K15` Gauss–Kronrod quadrature around a sharp peak.
#
# ### Wall-Singular Turbulent Pipe Flow and Eight-Dimensional Quasi-Monte Carlo
#
# Next we compute the volumetric flow rate $Q = \int_0^R 2\pi r U_{\max}(1 - r / R)^{1/7} dr$ of
# turbulent water flow through a $100\text{ mm}$ diameter pipe ( $R = 0.05\text{ m}$,
# $U_{\max} = 2.0\text{ m s}^{-1}$, exact discharge $Q = 12.828170\text{ L s}^{-1}$ from equation
# (10.7) ), comparing composite Simpson, Gauss-Legendre, and double-exponential `q.tanh_sinh`. We
# also integrate the eight-dimensional separable benchmark
# $f_{\text{prod}}(\mathbf{x}) = \prod_{j=1}^{8} [1 + \frac{1}{2}(x_j - \frac{1}{2})]$ (exact integral
# $1$ over $[0, 1]^8$ ) across sample budgets $N = 2^7, 2^8, \dots, 2^{16}$, comparing plain Monte
# Carlo against Halton quasi-Monte Carlo.

# %%
R_pipe, U_max = 0.05, 2.0
flow_integrand = lambda r: 2.0 * np.pi * r * U_max * np.maximum(1.0 - r / R_pipe, 0.0) ** (1.0 / 7.0)
exact_Q = 2.0 * np.pi * U_max * (R_pipe**2) * 49.0 / 120.0

pipe_n = [6, 10, 16, 24, 40, 64]
err_pipe_simp = [abs(q.composite(flow_integrand, 0.0, R_pipe, n, "simpson") - exact_Q) / exact_Q for n in pipe_n]
err_pipe_gl = [abs(q.gauss_legendre(flow_integrand, 0.0, R_pipe, n) - exact_Q) / exact_Q for n in pipe_n]
ts_pipe = q.tanh_sinh(lambda r: 2.0 * np.pi * r * U_max * (1.0 - r / R_pipe) ** (1.0 / 7.0), 0.0, R_pipe, tol=1e-14)
err_pipe_ts = abs(ts_pipe["value"] - exact_Q) / exact_Q

assert err_pipe_ts < 1e-14
assert err_pipe_simp[-1] > 1e-4  # Simpson stalled by wall singularity

# Also test canonical algebraic & logarithmic singularities with tanh_sinh vs 20-pt Gauss-Legendre
for fn_s, ex_s in ((np.log, -1.0), (lambda x: 1.0 / np.sqrt(x), 2.0)):
    assert abs(q.tanh_sinh(fn_s, 0.0, 1.0)["value"] - ex_s) < 1e-13

# 8-D unit hypercube integration: Monte Carlo vs Halton QMC
dim_8 = 8
f_8d = lambda X: np.prod(1.0 + 0.5 * (X - 0.5), axis=1)
N_budgets = [2**k for k in range(7, 17)]
mc_se_8d = []
mc_rms_8d = []
qmc_err_8d = []
for n_b in N_budgets:
    mc_single = q.monte_carlo(f_8d, dim_8, n_b, R(1))
    mc_se_8d.append(mc_single["std_error"])
    # RMS error over 24 independent MC seeds for smooth empirical curve
    trials = [q.monte_carlo(f_8d, dim_8, n_b, R(100 + s))["value"] - 1.0 for s in range(24)]
    mc_rms_8d.append(float(np.sqrt(np.mean(np.square(trials)))))
    qmc_err_8d.append(abs(q.quasi_monte_carlo(f_8d, dim_8, n_b) - 1.0))

assert qmc_err_8d[-1] < 0.35 * mc_se_8d[-1]

pipe_rows = [
    ("Composite Simpson (40 intervals)", 41, err_pipe_simp[4]),
    ("Gauss-Legendre (40 nodes)", 40, err_pipe_gl[4]),
    ("Double-exponential tanh-sinh", ts_pipe["evaluations"], err_pipe_ts),
]
table(pipe_rows, ["Pipe-flow quadrature method", "Function evals", "Relative error |Q - Q_exact|/Q"], fmt="%.2e")
print(f"Exact turbulent pipe discharge Q = {exact_Q * 1e3:.6f} L/s; 8-D QMC error at N=65536: {qmc_err_8d[-1]:.2e} vs MC SE {mc_se_8d[-1]:.2e}")

# %%
fig, axes = figure(1, 2)

# Panel (a): Wall-singular 1/7 power-law pipe flow convergence
evals_simp = [n + 1 for n in pipe_n]
ts_tols = [1e-4, 1e-7, 1e-10, 1e-14]
ts_pts = [q.tanh_sinh(lambda r: 2.0 * np.pi * r * U_max * (1.0 - r / R_pipe) ** (1.0 / 7.0), 0.0, R_pipe, tol=tl) for tl in ts_tols]
axes[0].loglog(evals_simp, err_pipe_simp, "s--", color=COLORS["crimson"], lw=1.6, label="Simpson $\\mathcal{O}(n^{-8/7})$")
axes[0].loglog(pipe_n, err_pipe_gl, "o-", color=COLORS["cerulean"], lw=1.6, label="Gauss-Legendre $\\mathcal{O}(n^{-16/7})$")
axes[0].loglog(
    [p["evaluations"] for p in ts_pts],
    [max(abs(p["value"] - exact_Q) / exact_Q, 1e-16) for p in ts_pts],
    "^-",
    color=COLORS["cobalt"],
    lw=1.75,
    label="Double-exp tanh-sinh",
)
slope_triangle(axes[0], 16.0, 1.1e-1, -8.0 / 7.0, width_decades=0.45, label="slope $-8/7$", above=True, color=COLORS["crimson"])
axes[0].set_xlim(5.0, 260.0)
axes[0].set_ylim(3e-17, 1.2)
axes[0].set_xlabel("Function evaluations $N_{\\mathrm{eval}}$ (-)")
axes[0].set_ylabel("Relative discharge error $|\\hat{Q} - Q|/Q$ (-)")
axes[0].legend(loc="lower left", fontsize=7.2)
panel_label(axes[0], "(a)", "Wall-singular turbulent pipe flow")

# Panel (b): 8-D hypercube Monte Carlo vs Halton Quasi-Monte Carlo
axes[1].loglog(N_budgets, mc_rms_8d, "o--", color=COLORS["crimson"], lw=1.55, label="Monte Carlo RMS (24 seeds)")
axes[1].loglog(N_budgets, mc_se_8d, ":", color=COLORS["muted"], lw=1.3, label="Theoretical MC SE $\\sigma / \\sqrt{N}$")
axes[1].loglog(N_budgets, qmc_err_8d, "s-", color=COLORS["cobalt"], lw=1.7, label="Halton QMC (8-D)")
slope_triangle(axes[1], 1.5e3, 1.4e-2, -0.5, width_decades=0.75, label="$-1/2$", above=True, color=COLORS["crimson"])
slope_triangle(axes[1], 3.0e3, 1.3e-3, -1.0, width_decades=0.75, label="$-1$", above=False, color=COLORS["cobalt"])
axes[1].set_xlim(80.0, 1e5)
axes[1].set_ylim(5e-5, 1e-1)
axes[1].set_xlabel("Sample count $N$ in $[0, 1]^8$ (-)")
axes[1].set_ylabel("Integration error $|\\hat{I} - 1|$ (-)")
axes[1].legend(loc="upper right", fontsize=7.2)
panel_label(axes[1], "(b)", "8-D Monte Carlo vs Halton QMC")

show_figure(fig, "ch10_pipe_flow_and_qmc")

# %% [markdown]
# **Figure 10.2.** (a) Double-exponential tanh–sinh convergence on a wall-singular turbulent pipe-velocity profile where fixed polynomial rules stall. (b) Multidimensional error scaling of eight-dimensional Halton quasi-Monte Carlo versus $\mathcal{O}(N^{-1/2})$ pseudo-random Monte Carlo.
#
# ### How to Read Figures 10.1 and 10.2
#
# - **Figure 10.1(a) — Truncation-versus-roundoff V-curves (Tier 1 analytical derivative benchmark):**
#   Moving right to left (shrinking $h$ ), the forward, 3-point central, and 5-point central error
#   curves descend at slopes $+1$, $+2$, and $+4$ respectively until hitting their theoretical
#   dotted vertical optima $h_{\text{opt}} = \varepsilon_{\text{mach}}^{1/(p+1)}$, after which all
#   three climb upward along the shared $h^{-1}$ cancellation slope. The dashed cerulean complex-step
#   curve descends at slope $+2$ and then stays flat on the $10^{-16}$ machine-epsilon floor all the
#   way to $h = 10^{-15}$ (and beyond) because equation (10.3) performs zero subtraction.
# - **Figure 10.1(b) — Globally adaptive Gauss-Kronrod mesh (Tier 1 verified against SciPy QUADPACK):**
#   Each cobalt dot plots the final width $\Delta x_i$ of an accepted subinterval against its
#   midpoint. The heap refinement leaves coarse intervals of width $\Delta x \approx 0.0625$ in the
#   flat wings while bisecting down to $\Delta x \approx 3.9 \times 10^{-3}$ directly atop the sharp
#   Lorentzian spikes at $x = 0.3$ and $x = 0.8$.
# - **Figure 10.2(a) — Turbulent 1/7 power-law pipe flow (Tier 1 closed-form beta integral):**
#   Because $(1 - r / R)^{1/7}$ has an unbounded first derivative at $r = R$, composite Simpson loses
#   its fourth-order convergence and crawls along the shallow $-8/7$ slope, while 40-point
#   Gauss-Legendre reaches only $3.53 \times 10^{-5}$. The `tanh-sinh` coordinate map clusters
#   quadrature points exponentially near $r = R$ with doubly exponentially decaying weights,
#   reaching $< 10^{-14}$ relative accuracy in $145$ evaluations.
# - **Figure 10.2(b) — Eight-dimensional hypercube quadrature (Tier 1 exact unit-mean product):**
#   Plain Monte Carlo tracks the predicted $N^{-1/2}$ standard-error line (requiring $100\times$ more
#   samples for each extra decimal digit). After an initial transient at small $N$ caused by prime bases
#   $17$ and $19$, Halton QMC transitions to nearly $N^{-1}$ decay and beats Monte Carlo by almost an
#   order of magnitude at $N = 65{,}536$.
#
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Practical Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical / Algorithmic Cause | Numerical Consequence | Preventive Action / Diagnostic Check |
# | :--- | :--- | :--- | :--- |
# | **Tiny finite-difference step (e.g. 1e-12)** | Choosing $h \ll \varepsilon_{\text{mach}}^{1/(p+1)}$ assuming smaller $h$ means higher accuracy | Subtractive cancellation wipes out $8\text{--}12$ digits; noisy gradients stall optimisers | Use $h \approx \varepsilon_{\text{mach}}^{1/3} \max(1, \lvert x \rvert) \approx 6 \times 10^{-6}$ for central FD, or switch to complex-step / AD |
# | **Polynomial quadrature on singular wall profiles** | Unbounded derivative at boundary (e.g., $(1 - r / R)^{1/7}$ or $\sqrt{x}$ ) | Simpson and Gauss-Legendre drop from $\mathcal{O}(h^4)$ / spectral to $\mathcal{O}(n^{-\alpha})$ | Subtract or factor out the singularity analytically, or apply `quadrature.tanh_sinh` |
# | **Uniform grid on needle-like resonant peaks** | Fixed Newton-Cotes or low-order Gauss misses narrow interior peaks | Underestimates peak integral by $50\text{--}100\text{ \%}$ with no warning | Use `quadrature.adaptive` (Gauss-Kronrod heap bisection) and split at known peak locations |
# | **Forward-mode AD for many-input scalar cost** | Seeding one dual pass per design variable when $d = 10^4, k = 1$ | Gradient cost scales as $d$ forward solves instead of $1$ | Use reverse-mode AD (`gradient_reverse`) or discrete adjoint linear solves (Exercise 2) |
#
# ### Key Takeaways
#
# - **Finite differences face an inescapable V-curve ceiling:** Balancing $\mathcal{O}(h^p)$
#   truncation against $\mathcal{O}(\varepsilon_{\text{mach}} / h^m)$ cancellation fixes
#   $h_{\text{opt}} \sim \varepsilon_{\text{mach}}^{1/(p+m)}$; complex-step and AD remove
#   cancellation altogether.
# - **Forward versus reverse AD depends on input/output dimensions:** Forward dual numbers excel when
#   inputs are few ( $d \ll k$ ); reverse-mode backpropagation computes scalar-objective gradients in a
#   single backward sweep ( $k = 1 \ll d$ ).
# - **Golub-Welsch unifies Gaussian quadrature with symmetric eigenvalue linear algebra:** Every
#   classical Gauss rule (Legendre, Chebyshev, Laguerre, Hermite) comes from the eigenvalues and top
#   eigenvector entries of its three-term recurrence Jacobi matrix.
# - **Match the quadrature rule to smoothness and dimension:** Use Gauss-Legendre or Clenshaw-Curtis
#   for smooth 1-D functions, adaptive Gauss-Kronrod for interior peaks, `tanh-sinh` for endpoint
#   singularities, and QMC / Monte Carlo for $d \gtrsim 6$.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: Why is the optimal step size h* larger for a fourth-order 5-point central difference (≈ 10⁻³) than for a first-order forward difference (≈ 10⁻⁸)?</strong></summary>
#
# Both formulas suffer the same $\mathcal{O}(\varepsilon_{\text{mach}} / h)$ rounding amplification
# for a first derivative ( $m = 1$ ), but the fourth-order formula's truncation error $C_4 h^4$
# shrinks much faster than $C_1 h$ as $h$ decreases from $1$. Consequently, $C_4 h^4$ intersects the
# $\varepsilon_{\text{mach}} / h$ rounding wall much earlier — at
# $h_{\text{opt}} \sim \varepsilon_{\text{mach}}^{1/5} \approx 7.4 \times 10^{-4}$ rather than
# $\varepsilon_{\text{mach}}^{1/2} \approx 1.5 \times 10^{-8}$ — where the rounding floor
# $\varepsilon_{\text{mach}} / h_{\text{opt}}$ is five orders of magnitude smaller.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: You need the Jacobian of a chemical reactor simulator with 3 kinetic parameters (inputs) and 200 concentration-time residuals (outputs). Should you choose forward-mode or reverse-mode AD?</strong></summary>
#
# Choose **forward-mode AD** (`jacobian_forward`). Forward mode computes one full column of the
# $200 \times 3$ Jacobian per dual-number evaluation, requiring only $d = 3$ passes with zero tape
# memory overhead. Reverse mode computes one row per backward sweep and would require $k = 200$
# backward sweeps while storing the entire time-stepping computational graph in memory.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: How many Gauss-Legendre points are required to integrate any polynomial of degree 9 on [a, b] to machine precision?</strong></summary>
#
# Five points ( $n = 5$ ). An $n$ point Gaussian quadrature rule has $2n$ free degrees of freedom
# ( $n$ node positions and $n$ weights ) and integrates every polynomial of degree up to
# $2n - 1 = 2(5) - 1 = 9$ exactly.
# </details>
#
# ## 6. Exercises and References
#
# Complete worked solutions with verification assertions and diagnostic plots are available in
# [Worked Solutions](../solutions/10_solutions.ipynb).
#
# 1. **[Verify] Laminar parabolic versus turbulent 1/7 power-law pipe flow under 3-point Gauss-Legendre:**
#    In fully developed laminar Poiseuille flow through a circular pipe of radius $R = 0.05\text{ m}$
#    with centreline speed $U_{\max} = 2.0\text{ m s}^{-1}$, the exact axial velocity profile is
#    parabolic: $u_{\text{lam}}(r) = U_{\max}(1 - r^2 / R^2)$, with exact volumetric discharge
#    $Q_{\text{lam}} = \frac{1}{2}\pi U_{\max} R^2$. Evaluate both the laminar flow integral and the
#    turbulent $1/7$ power-law flow integral using $n = 3$ point `quadrature.gauss_legendre`. Verify
#    that 3 points recover $Q_{\text{lam}}$ to machine precision (relative error $< 10^{-15}$ ) while
#    leaving a relative error of roughly $1.0 \times 10^{-2}$ on $Q_{\text{turb}}$, and explain the
#    sixteen-order accuracy gap algebraically.
# 2. **[Diagnose] Self-adjoint structural compliance sensitivity on the 21-bar Pratt truss:**
#    Load the 24-metre Pratt truss bridge (`truss_nodes.csv` and `truss_members.csv`, steel
#    $E = 200\text{ GPa}$, Chapter 04) and solve $\mathbf{K}(\mathbf{A})\mathbf{u} = \mathbf{F}$ once
#    using `fem.truss` to evaluate structural compliance $C(\mathbf{A}) = \mathbf{F}^{\mathsf{T}}\mathbf{u}$.
#    Derive and evaluate the exact discrete adjoint gradient
#    $\partial C / \partial A_k = -\mathbf{u}^{\mathsf{T}}(\partial \mathbf{K} / \partial A_k)\mathbf{u} = -(E / L_k)(\mathbf{t} _ k^{\mathsf{T}}\mathbf{u} _ k)^2$
#    across all $21$ member cross-sectional areas from that *single* forward displacement vector,
#    verify relative agreement $< 10^{-8}$ against $42$ central-difference truss solves, and identify
#    the three members where adding steel reduces compliance most strongly.
# 3. **[Extend] Standalone recursive adaptive Simpson integrator versus double-exponential tanh-sinh:**
#    Implement a standalone recursive function `adaptive_simpson_counted(f, a, b, tol)` with Lyness's
#    Richardson error test $\lvert S_{\text{left}} + S_{\text{right}} - S_{\text{whole}} \rvert \le 15 \text{ tol}$
#    and degree-5 exact Richardson correction $(S_{\text{left}} + S_{\text{right}} - S_{\text{whole}}) / 15$, reusing
#    endpoint and midpoint values so each bisection costs only $2$ new function evaluations. Count
#    total evaluations on the turbulent $1/7$ power-law pipe-flow integral across
#    $\text{tol} \in \{10^{-6}, 10^{-8}, 10^{-10}\}$ and compare its evaluation growth against
#    `quadrature.tanh_sinh`.
#
# ### References
#
# - Fornberg, B. (1988). Generation of finite difference formulas on arbitrarily spaced grids.
#   *Mathematics of Computation*, 51(184), 699–706.
# - Golub, G. H., & Welsch, J. H. (1969). Calculation of Gauss quadrature rules. *Mathematics of
#   Computation*, 23(106), 221–230.
# - Griewank, A., & Walther, A. (2008). *Evaluating Derivatives: Principles and Techniques of
#   Algorithmic Differentiation* (2nd ed.). SIAM.
# - Squire, W., & Trapp, G. (1998). Using complex variables to estimate derivatives of real
#   functions. *SIAM Review*, 40(1), 110–112.
# - Takahasi, H., & Mori, M. (1974). Double exponential formulas for numerical integration.
#   *Publications of the Research Institute for Mathematical Sciences*, 9(3), 721–741.
