# %% [markdown]
# # 14 · Boundary-Value Problems and Spectral Collocation
#
# Initial-value problems specify the entire system state at a single starting instant and march
# forward along a causal timeline. Boundary-value problems (BVPs) split their constraints across
# two spatial endpoints: a cooling fin has a prescribed base temperature at $x = 0$ and a
# convective heat-loss balance at $x = L$, a loaded beam is supported at both ends, and a slender
# column buckles at discrete critical loads determined simultaneously by both supports. Because
# conditions at the far boundary couple backward to the near boundary, BVPs transform differential
# equations into coupled algebraic systems or root-finding shooting loops. This chapter develops
# second-order finite differences with Dirichlet and ghost-point Robin conditions, tridiagonal
# Newton iteration and Dormand-Prince shooting for nonlinear BVPs, Sturm-Liouville matrix
# eigenproblems for vibration and buckling, and Chebyshev spectral collocation for exponential
# convergence on smooth domains.
#
# **Prerequisites:** Tridiagonal linear solvers (Chapter 04), symmetric eigenvalue algorithms
# (Chapter 06), Chebyshev interpolation (Chapter 07), and adaptive Runge-Kutta integration
# (Chapter 12).
#
# **Estimated time:** 90 min.

# %%
from engnumeric import bvp, ode, roots

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Discretise linear second-order boundary-value problems** with Dirichlet and ghost-point
#    Robin boundary conditions into $O(n)$ tridiagonal systems, verify $O(h^2)$ convergence on
#    both interior and full-domain grid norms, and preserve second-order accuracy when extracting
#    boundary heat fluxes.
# 2. **Solve nonlinear two-point boundary-value problems** using both tridiagonal Newton iteration
#    on the discrete equations and adaptive Dormand-Prince secant shooting, explaining how initial
#    guesses select coexisting physical branches near thermal-ignition bifurcations.
# 3. **Formulate Sturm-Liouville vibration and variable-rigidity Euler column buckling problems**
#    as symmetric generalised matrix eigenvalue problems and interpret how stiffness distribution
#    governs critical buckling loads.
# 4. **Construct the Chebyshev differentiation matrix** on Gauss-Lobatto nodes and contrast
#    geometric $O(\rho^{-N})$ spectral accuracy against algebraic $O(N^{-2})$ finite-difference
#    convergence.
#
# ### Engineering Context
#
# Three recurring engineering design tasks motivate the four solver families in this chapter:
#
# - **Extended-surface thermal management:** Aluminium pin fins on power-electronics sinks lose
#   heat along their length by convection and, above $500\text{ K}$ in aerospace or exhaust
#   manifolds, by nonlinear Stefan-Boltzmann $T^4$ radiation. Predicting base heat duty requires
#   accurate boundary-derivative extraction and nonlinear Robin tip conditions.
# - **Exothermic slab thermal ignition:** In reactive porous catalysts, solid propellants, and
#   battery packs, Arrhenius heat generation competes against thermal conduction (Bratu's slab
#   model). Below a critical Frank-Kamenetskii parameter $\lambda_c$, a cool stable steady state
#   coexists with an unstable hot branch; above $\lambda_c$, no steady state exists and thermal
#   runaway occurs.
# - **Structural vibration and column stability:** Designing tapered columns and tensioned cables
#   requires finding the smallest eigenvalue $\lambda_1$ (natural frequency squared or critical
#   compressive load $P_{\text{cr}}$ ) of a differential operator with spatially varying stiffness.
#
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Second-Order Finite Differences and Ghost-Point Robin Conditions
#
# Consider the general linear second-order BVP on $[a, b]$ partitioned into $n$ uniform intervals
# of step $h = (b - a) / n$ with $n + 1$ grid nodes $x_i = a + i h$ ( $i = 0, \dots, n$ ):
#
# $$
# y''(x) = p(x) y'(x) + q(x) y(x) + r(x), \qquad x \in (a, b) \tag{14.1}
# $$
#
# Replacing $y''(x_i)$ and $y'(x_i)$ at each interior node $i = 1, \dots, n - 1$ by centred
# second-order difference quotients yields a tridiagonal linear equation:
#
# $$
# \frac{y_{i+1} - 2y_i + y_{i-1}}{h^2} = p_i \frac{y_{i+1} - y_{i-1}}{2h} + q_i y_i + r_i \implies \left(1 + \frac{h}{2} p_i\right) y_{i-1} - (2 + h^2 q_i) y_i + \left(1 - \frac{h}{2} p_i\right) y_{i+1} = h^2 r_i \tag{14.2}
# $$
#
# Because the local truncation error of both central quotients is $O(h^2)$, solving the resulting
# tridiagonal system via the Thomas algorithm delivers global $O(h^2)$ nodal accuracy in $O(n)$
# operations—provided the boundary conditions are also imposed to second order. For a Dirichlet
# condition $y(a) = y_a$, row $0$ is simply $y_0 = y_a$. For a convective Robin condition at the
# right tip $x_n = b$,
#
# $$
# \alpha_1 y(b) + \beta_1 y'(b) = g_1 \tag{14.3}
# $$
#
# a naive one-sided difference $(y_n - y_{n-1}) / h$ introduces an $O(h)$ boundary error that
# pollutes the entire domain. Instead, we introduce a fictitious **ghost node** $x_{n+1} = b + h$,
# enforce both the centred Robin approximation $\alpha_1 y_n + \beta_1 (y_{n+1} - y_{n-1}) / (2h) = g_1$
# and the interior PDE stencil (14.2) at $i = n$, and eliminate $y_{n+1} = y_{n-1} + \frac{2h}{\beta_1}(g_1 - \alpha_1 y_n)$
# algebraically. The modified last row retains tridiagonal form while preserving full $O(h^2)$
# accuracy up to and including the boundary node $x_n$.
#
# Once nodal temperatures $\theta_i = T_i - T_\infty$ are computed for a uniform pin fin of
# conductivity $k$, diameter $D$, cross-sectional area $A_c = \pi D^2 / 4$, and perimeter
# $P = \pi D$ (governed by $\theta'' = m^2 \theta$ with $m^2 = 4 h_c / (k D)$ ), the base heat
# transfer rate $Q_b = -k A_c \theta'(0)$ must likewise be extracted with a second-order three-point
# forward stencil rather than a first-order two-point difference:
#
# $$
# Q_{b}^{(1)} = -k A_c \frac{\theta_1 - \theta_0}{h} + O(h), \qquad Q_{b}^{(2)} = -k A_c \frac{-3\theta_0 + 4\theta_1 - \theta_2}{2h} + O(h^2) \tag{14.4}
# $$
#
# ### Nonlinear BVPs: Tridiagonal Newton versus Secant Shooting
#
# For a nonlinear two-point BVP $y'' = f(x, y, y')$ with $y(a) = y_a$ and $y(b) = y_b$, two
# distinct strategies apply:
#
# **1. Finite-difference Newton iteration.** Discretising at interior nodes $i = 1, \dots, n - 1$
# produces $n - 1$ coupled nonlinear residual equations:
#
# $$
# F_i(\mathbf{y}) = \frac{y_{i+1} - 2y_i + y_{i-1}}{h^2} - f\left(x_i, y_i, \frac{y_{i+1} - y_{i-1}}{2h}\right) = 0 \tag{14.5}
# $$
#
# Because $F_i$ depends only on $(y_{i-1}, y_i, y_{i+1})$, the Newton Jacobian
# $J_{ij} = \partial F_i / \partial y_j$ is strictly tridiagonal with diagonal
# $-2/h^2 - \partial_y f$ and off-diagonals $1/h^2 \pm (\partial_{y'} f)/(2h)$. Each Newton
# correction $\mathbf{J}\Delta\mathbf{y} = -\mathbf{F}$ costs a single $O(n)$ Thomas solve and
# converges quadratically near an isolated solution branch.
#
# **2. Shooting method.** Convert the second-order ODE into the first-order IVP system
# $u_1' = u_2$, $u_2' = f(x, u_1, u_2)$ with known initial value $u_1(a) = y_a$ and guessed
# initial slope $u_2(a) = s$. Integrating across $[a, b]$ with adaptive Dormand-Prince 5(4)
#    defines the scalar terminal mismatch $\Phi(s) = u_1(b; s) - y_b$, whose root $\Phi(s^{\ast}) = 0$
#    is found by secant iteration.
#
# ### Sturm-Liouville Eigenproblems and Chebyshev Spectral Collocation
#
# Many structural stability and vibration problems take the self-adjoint Sturm-Liouville form
#
# $$
# -\frac{d}{dx}\left(p(x)\frac{dy}{dx}\right) + q(x) y = \lambda w(x) y, \qquad y(0) = y(L) = 0 \tag{14.6}
# $$
#
# with $p(x) > 0$ and weight $w(x) > 0$. For a pinned Euler-Bernoulli column of variable bending
# rigidity $EI(x)$ under axial compression $P$, the moment balance $EI(x) y'' + P y = 0$ maps to
# equation (14.6) with $p = 1$, $q = 0$, $w(x) = 1 / EI(x)$, and eigenvalue $\lambda = P$.
# Discretising $-(p y')'$ on staggered midpoints $x_{i \pm 1/2}$ yields a symmetric positive
# definite stiffness matrix $\mathbf{A}\mathbf{y} = \lambda \mathbf{W}\mathbf{y}$, which Cholesky
# scaling $\mathbf{W}^{-1/2}\mathbf{A}\mathbf{W}^{-1/2}$ reduces to a standard symmetric matrix
# eigenproblem.
#
# Finally, when the solution on $[-1, 1]$ is analytic, we replace local three-point stencils with a
# single global degree $N$ polynomial interpolant through the **Chebyshev-Gauss-Lobatto** nodes
# $x_j = \cos(j\pi / N)$ ( $j = 0, \dots, N$, ordered from $x_0 = +1$ to $x_N = -1$ ). Differentiating
# the Lagrange cardinal basis produces the $(N + 1) \times (N + 1)$ Chebyshev differentiation matrix
# $\mathbf{D}$ (Trefethen, 2000):
#
# $$
# D_{ij} = \frac{c_i}{c_j} \frac{(-1)^{i+j}}{x_i - x_j} \quad (i \ne j), \qquad D_{ii} = -\sum_{j \ne i} D_{ij}, \qquad c_0 = c_N = 2,   c_1 = \dots = c_{N-1} = 1 \tag{14.7}
# $$
#
# Squaring $\mathbf{D}$ gives the spectral second-derivative operator $\mathbf{D}^2$, whose
# collocation error decays exponentially as $O(\rho^{-N})$ (where $\rho > 1$ is the Bernstein
# ellipse sum-of-semiaxes of analyticity) rather than algebraically as $O(N^{-2})$.
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $x, L, h$ | Axial coordinate, domain length, and uniform FD grid spacing $L / n$ | $\text{m}$ |
# | $\theta(x) = T(x) - T_\infty$ | Excess fin temperature above ambient fluid temperature $T_\infty$ | $\text{K}$ |
# | $k, h_c, \varepsilon, \sigma_{\text{SB}}$ | Thermal conductivity, convection coefficient, emissivity, Stefan-Boltzmann constant | $\text{W/(m K)}$, $\text{W/(m}^2\text{ K)}$, $(-)$, $5.67\times 10^{-8}\text{ W/(m}^2\text{ K}^4)$ |
# | $m = \sqrt{4 h_c / (k D)}$ | Fin thermo-geometric parameter for circular diameter $D$ | $\text{m}^{-1}$ |
# | $\lambda$ | Bratu Frank-Kamenetskii ignition parameter or Sturm-Liouville eigenvalue | Dimensionless or $\text{N}$ / $\text{m}^{-2}$ |
# | $\mathbf{D}, x_j$ | Chebyshev spectral differentiation matrix and Gauss-Lobatto nodes $\cos(j\pi/N)$ | $[-1, 1]$, $\mathbb{R}^{(N+1)\times(N+1)}$ |
#
# ### Worked Arithmetic Example
#
# Solve the convective aluminium pin fin $\theta'' = m^2 \theta$ by hand on a coarse
# two-interval grid ( $n = 2$, $h = 0.05\text{ m}$ ) with $L = 0.10\text{ m}$, $D = 0.006\text{ m}$,
# $k = 200\text{ W/(m K)}$, $h_c = 25\text{ W/(m}^2\text{ K)}$, and base excess temperature
# $\theta_0 = 60\text{ K}$.
#
# 1. **Dimensionless stencil weights:**
#    $m^2 = 4(25) / (200 \times 0.006) = 100 / 1.2 = 83.3333\text{ m}^{-2}$, so
#    $h^2 m^2 = (0.05)^2 (83.3333) = 5 / 24 \approx 0.208333$, and the interior diagonal entry is
#    $-(2 + h^2 m^2) = -53 / 24 \approx -2.208333$.
# 2. **Interior node** ( $i = 1$, $x_1 = 0.05\text{ m}$ ):
#    $\theta_0 - \frac{53}{24}\theta_1 + \theta_2 = 0 \implies \frac{53}{24}\theta_1 - \theta_2 = 60$.
# 3. **Ghost-point Robin tip** ( $i = 2$, $x_2 = 0.10\text{ m}$ ):
#    Tip convection $k \theta'(L) + h_c \theta(L) = 0$ gives
#    $\theta_3 = \theta_1 - 2 h (h_c / k) \theta_2 = \theta_1 - 2(0.05)(25/200)\theta_2 = \theta_1 - \frac{1}{80}\theta_2$.
#    Substituting $\theta_3$ into $\theta_1 - \frac{53}{24}\theta_2 + \theta_3 = 0$ yields
#    $2\theta_1 - \left(\frac{53}{24} + \frac{1}{80}\right)\theta_2 = 2\theta_1 - \frac{533}{240}\theta_2 = 0 \implies \theta_1 = \frac{533}{480}\theta_2 \approx 1.110417\theta_2$.
# 4. **Back-substitution check:**
#    $\left(\frac{53}{24}\cdot\frac{533}{480} - 1\right)\theta_2 = 1.452170\theta_2 = 60 \implies \theta_2 = 41.3175\text{ K}$
#    and $\theta_1 = 45.8796\text{ K}$. Even with just $n = 2$ intervals, $\theta_2 = 41.32\text{ K}$
#    lies within $0.24\text{ K}$ of the exact analytic convective-tip excess temperature $41.0754\text{ K}$.

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# Below we implement a pure-NumPy linear fin BVP solver assembling the three tridiagonal vectors,
# eliminating the ghost-point Robin condition at $x = L$, solving via a self-contained Thomas
# sweep, and computing both the first-order two-point and second-order three-point base heat fluxes.
# We verify exact nodal agreement against `bvp.linear_fd` and against our $n = 2$ hand calculation.

# %%
def scratch_thomas(lo: np.ndarray, di: np.ndarray, up: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Pure-NumPy Thomas algorithm for a tridiagonal system in O(n) operations."""
    n_sys = len(di)
    c = di.astype(float).copy()
    d = rhs.astype(float).copy()
    for i in range(1, n_sys):
        w = lo[i] / c[i - 1]
        c[i] -= w * up[i - 1]
        d[i] -= w * d[i - 1]
    x_out = np.empty(n_sys, dtype=float)
    x_out[-1] = d[-1] / c[-1]
    for i in range(n_sys - 2, -1, -1):
        x_out[i] = (d[i] - up[i] * x_out[i + 1]) / c[i]
    return x_out


def scratch_robin_fin_fd(
    L: float, k_cond: float, D: float, h_conv: float, theta_b: float, n: int
) -> dict:
    """Solve theta'' = m^2 theta with theta(0) = theta_b and k theta'(L) + h_c theta(L) = 0."""
    x = np.linspace(0.0, L, n + 1)
    dx = L / n
    m2 = 4.0 * h_conv / (k_cond * D)
    A_c = 0.25 * np.pi * D**2

    lo = np.ones(n + 1)
    di = np.full(n + 1, -(2.0 + dx**2 * m2))
    up = np.ones(n + 1)
    rhs = np.zeros(n + 1)

    # Left Dirichlet boundary at x = 0
    lo[0], di[0], up[0], rhs[0] = 0.0, 1.0, 0.0, theta_b

    # Right ghost-point Robin boundary: h_conv * theta_n + k_cond * theta'(L) = 0
    lo[-1] = 2.0
    di[-1] = -(2.0 + dx**2 * m2) - 2.0 * dx * (h_conv / k_cond)
    up[-1] = 0.0

    theta = scratch_thomas(lo, di, up, rhs)
    q_base_1st = -k_cond * A_c * (theta[1] - theta[0]) / dx
    q_base_2nd = -k_cond * A_c * (-3.0 * theta[0] + 4.0 * theta[1] - theta[2]) / (2.0 * dx)
    return {"x": x, "theta": theta, "Q_1st": q_base_1st, "Q_2nd": q_base_2nd}


L_fin, k_fin, D_fin, h_fin, Tb_fin = 0.10, 200.0, 0.006, 25.0, 60.0
m_fin = np.sqrt(4.0 * h_fin / (k_fin * D_fin))

hand_n2 = scratch_robin_fin_fd(L_fin, k_fin, D_fin, h_fin, Tb_fin, n=2)
scratch_n20 = scratch_robin_fin_fd(L_fin, k_fin, D_fin, h_fin, Tb_fin, n=20)
x_lib, th_lib = bvp.linear_fd(
    lambda s: 0.0 * s,
    lambda s: m_fin**2 + 0.0 * s,
    lambda s: 0.0 * s,
    0.0,
    L_fin,
    (Tb_fin, None),
    20,
    robin=(None, (h_fin, k_fin, 0.0)),
)

assert np.isclose(hand_n2["theta"][2], 60.0 / (53.0 / 24.0 * 533.0 / 480.0 - 1.0), atol=1e-12)
assert np.allclose(scratch_n20["theta"], th_lib, rtol=1e-13, atol=1e-13)
print(
    f"Hand n=2 check: theta_1 = {hand_n2['theta'][1]:.4f} K, theta_2 = {hand_n2['theta'][2]:.4f} K.\n"
    f"Max |scratch - bvp.linear_fd| discrepancy at n=20: {np.max(np.abs(scratch_n20['theta'] - th_lib)):.2e} K."
)

# %% [markdown]
# > **Numerical Watch-Outs:**
# > - **First-order post-processing wastes a second-order solver:**
# >   Computing base heat flow via $(\theta_1 - \theta_0) / h$ degrades an $O(h^2)$ temperature
# >   field to an $O(h)$ engineering heat duty. Always pair $O(h^2)$ nodal solutions with either the
# >   three-point boundary gradient $(-3\theta_0 + 4\theta_1 - \theta_2) / (2h)$ or a trapezoidal
# >   integral of lateral plus tip convection.
# > - **Exponential sensitivity of single shooting on stiff BVPs:**
# >   For $y'' = m^2 y$ on $[0, L]$ with $m L \gg 1$, the homogeneous mode $e^{+m x}$ amplifies any
# >   round-off or slope perturbation $\delta s$ at $x = 0$ by $\frac{1}{m}\sinh(m L) \approx \frac{e^{m L}}{2m}$
# >   at $x = L$. When $m L > 20$, single shooting loses double-precision digits and must be
# >   replaced by global finite-difference Newton (`bvp.nonlinear_fd`) or multiple shooting.
# > - **Chebyshev diagonal cancellation and conditioning:**
# >   Evaluating $D_{ii}$ from closed-form trigonometric identities suffers catastrophic
# >   subtractive cancellation near $x = \pm 1$. Computing off-diagonals first and setting
# >   $D_{ii} = -\sum_{j \ne i} D_{ij}$ enforces $\mathbf{D}\mathbf{1} = \mathbf{0}$ to machine
# >   precision, while noting that $\kappa(\mathbf{D}^2) = O(N^4)$ limits practical single-domain
# >   degrees to $N \lesssim 100$.
#
# ## 4. Library Workflow and Publication Visuals
#
# ### Grid Convergence, Flux Extraction, and a 600 K Convective-Radiative Fin
#
# We first benchmark `bvp.linear_fd` on the $6\text{ mm} \times 100\text{ mm}$ aluminium pin fin
# across $n \in \{5, 10, 20, 40, 80\}$ against the exact hyperbolic solution
#
# $$
# \theta_{\text{exact}}(x) = \theta_b \frac{\cosh(m(L - x)) + \frac{h_c}{m k}\sinh(m(L - x))}{\cosh(m L) + \frac{h_c}{m k}\sinh(m L)}, \qquad Q_{\text{exact}} = \sqrt{h_c P k A_c} \theta_b \frac{\sinh(m L) + \frac{h_c}{m k}\cosh(m L)}{\cosh(m L) + \frac{h_c}{m k}\sinh(m L)}
# $$
#
# reporting both **interior-node** and **full-domain** $L_\infty$ temperature errors alongside the
# $O(h)$ two-point and $O(h^2)$ three-point base heat-duty errors. Next, we raise the base
# temperature to $T_b = 600\text{ K}$ in $T_\infty = 300\text{ K}$ surroundings with anodized
# surface emissivity $\varepsilon = 0.90$, activating nonlinear $T^4$ radiation solved via
# `bvp.nonlinear_fd`.

# %%
def exact_fin_theta(x_arr: np.ndarray) -> np.ndarray:
    r_tip = h_fin / (m_fin * k_fin)
    num = np.cosh(m_fin * (L_fin - x_arr)) + r_tip * np.sinh(m_fin * (L_fin - x_arr))
    den = np.cosh(m_fin * L_fin) + r_tip * np.sinh(m_fin * L_fin)
    return Tb_fin * num / den


A_fin = 0.25 * np.pi * D_fin**2
P_fin = np.pi * D_fin
r_tip_val = h_fin / (m_fin * k_fin)
Q_exact = (
    np.sqrt(h_fin * P_fin * k_fin * A_fin)
    * Tb_fin
    * (np.sinh(m_fin * L_fin) + r_tip_val * np.cosh(m_fin * L_fin))
    / (np.cosh(m_fin * L_fin) + r_tip_val * np.sinh(m_fin * L_fin))
)

conv_rows = []
ns_fd = [5, 10, 20, 40, 80]
for n_grid in ns_fd:
    res_fd = scratch_robin_fin_fd(L_fin, k_fin, D_fin, h_fin, Tb_fin, n=n_grid)
    xg, thg = res_fd["x"], res_fd["theta"]
    th_ex = exact_fin_theta(xg)
    err_int = float(np.max(np.abs(thg[1:-1] - th_ex[1:-1])))
    err_full = float(np.max(np.abs(thg - th_ex)))
    err_q1 = abs(res_fd["Q_1st"] - Q_exact)
    err_q2 = abs(res_fd["Q_2nd"] - Q_exact)
    conv_rows.append((n_grid, L_fin / n_grid * 1e3, err_int, err_full, err_q1, err_q2))

conv_arr = np.array(conv_rows)
order_full = np.log2(conv_arr[-2, 3] / conv_arr[-1, 3])
order_q1 = np.log2(conv_arr[-2, 4] / conv_arr[-1, 4])
order_q2 = np.log2(conv_arr[-2, 5] / conv_arr[-1, 5])

assert 1.98 < order_full < 2.02
assert 0.97 < order_q1 < 1.03
assert 1.98 < order_q2 < 2.02

table(
    conv_rows,
    ["n", "dx (mm)", "Interior L_inf (K)", "Full-domain L_inf (K)", "|Q_1st - Q_ex| (W)", "|Q_2nd - Q_ex| (W)"],
    fmt="%.3e",
)

# High-temperature 600 K convective-radiative cooling fin (Dirichlet tip benchmark at T_inf + 30 K)
sigma_sb, eps_rad, T_amb, T_base_hi = 5.67e-8, 0.90, 300.0, 600.0


def rhs_rad_fin(x_val, T_val, Tp_val):
    return (4.0 / (k_fin * D_fin)) * (h_fin * (T_val - T_amb) + eps_rad * sigma_sb * (T_val**4 - T_amb**4))


def rhs_conv_only(x_val, T_val, Tp_val):
    return (4.0 / (k_fin * D_fin)) * h_fin * (T_val - T_amb)


sol_rad = bvp.nonlinear_fd(rhs_rad_fin, 0.0, L_fin, T_base_hi, T_amb + 30.0, 100)
sol_conv = bvp.nonlinear_fd(rhs_conv_only, 0.0, L_fin, T_base_hi, T_amb + 30.0, 100)

assert sol_rad["converged"] and sol_rad["iterations"] <= 8
mid_cooling = float(sol_conv["y"][50] - sol_rad["y"][50])
assert mid_cooling > 6.5
print(
    f"\nObserved convergence orders (n=40->80): full-domain T = {order_full:.3f}, "
    f"2-pt flux = {order_q1:.3f}, 3-pt flux = {order_q2:.3f}.\n"
    f"600 K radiating fin converged in {sol_rad['iterations']} Newton steps; mid-fin radiative cooling = {mid_cooling:.2f} K."
)

# %% [markdown]
# #### How to Read the Pin-Fin Convergence Table
#
# - **Interior versus full-domain supremum error** ( $L_\infty$ ): Because the ghost-point elimination at
#   $x = L$ uses centred $O(h^2)$ approximations for both $\theta'(L)$ and $\theta''(L)$, the
#   maximum error occurs right at the convective tip (`Full-domain L_inf` slightly exceeds
#   `Interior L_inf`), yet *both* columns divide by $4.00$ every time `n` doubles.
# - **Flux post-processing contrast:** At $n = 80$ (`dx = 1.25 mm`), the two-point base flux misses
#   $Q_{\text{exact}} = 2.2579\text{ W}$ by $1.76\times 10^{-2}\text{ W}$, whereas the three-point
#   stencil reduces the flux error $151$ fold to $1.17\times 10^{-4}\text{ W}$ with zero
#   extra linear-solver work.

# %%
fig, axes = figure(1, 2)

# Panel (a): Log-log grid convergence of nodal temperatures and base heat fluxes
dxs_m = conv_arr[:, 1] * 1e-3
axes[0].loglog(dxs_m * 1e3, conv_arr[:, 3], "o-", color=COLORS["cobalt"], label="Full-domain $\\|\\theta - \\theta_{\\mathrm{ex}}\\|_\\infty$ (K)")
axes[0].loglog(dxs_m * 1e3, conv_arr[:, 2], "s--", color=COLORS["cerulean"], label="Interior $\\|\\theta - \\theta_{\\mathrm{ex}}\\|_\\infty$ (K)")
axes[0].loglog(dxs_m * 1e3, conv_arr[:, 4], "^-", color=COLORS["crimson"], label="2-point base flux $|\\Delta Q_b|$ (W)")
axes[0].loglog(dxs_m * 1e3, conv_arr[:, 5], "D-", color=COLORS["plum"], label="3-point base flux $|\\Delta Q_b|$ (W)")
slope_triangle(axes[0], 1.6, 3.3e-2, 1.0, width_decades=0.36, label="$O(h)$", above=True, color=COLORS["crimson"])
slope_triangle(axes[0], 1.5, 9.0e-4, 2.0, width_decades=0.36, label="$O(h^2)$", above=True, color=COLORS["cobalt"])
axes[0].set_xlabel("Grid spacing $h = L / n$ (mm)")
axes[0].set_ylabel("Absolute error (K or W)")
axes[0].set_xlim(0.9, 26.0)
axes[0].set_ylim(3e-5, 0.5)
axes[0].legend(loc="lower right", fontsize=7.2)
panel_label(axes[0], "(a)", "Second-order FD and flux orders")

# Panel (b): 600 K convective-radiative fin vs convection-only fin
x_mm_grid = sol_rad["x"] * 1e3
axes[1].plot(x_mm_grid, sol_conv["y"] - 273.15, "--", color=COLORS["cobalt"], lw=1.7, label="Convection only ($h_c = 25\\,\\mathrm{W/(m^2 K)}$)")
axes[1].plot(x_mm_grid, sol_rad["y"] - 273.15, "-", color=COLORS["crimson"], lw=1.9, label="Convection + $T^4$ radiation ($\\varepsilon = 0.9$)")
axes[1].scatter(x_mm_grid[::10], sol_rad["y"][::10] - 273.15, color=COLORS["crimson"], s=20, zorder=3, label="Discrete FD nodes (every 10th)")
axes[1].set_xlabel("Axial position $x$ (mm)")
axes[1].set_ylabel("Fin temperature $T(x)$ ($^\\circ$C)")
axes[1].set_xlim(-2.0, 102.0)
axes[1].set_ylim(45.0, 340.0)
axes[1].legend(loc="upper right", fontsize=7.4)
panel_label(axes[1], "(b)", "High-temperature radiating fin (600 K)")

show_figure(fig, "ch14_fin_convergence_and_radiating")

# %% [markdown]
# **Figure 14.1.** (a) Second-order $\mathcal{O}(h^2)$ temperature and ghost-point base-flux convergence on a Robin convective pin fin. (b) Nonlinear tridiagonal Newton temperature profile of a 600 K radiative–convective fin compared against pure convection.
#
# ### Bratu Thermal Ignition, Variable-Rigidity Buckling, and Chebyshev Spectral Collocation
#
# Next we examine three phenomena where local linear intuition breaks down or can be accelerated:
#
# 1. **Dual-branch thermal ignition** (Bratu BVP $y'' + \lambda e^y = 0$, $y(0) = y(1) = 0$ ):
#    Starting `bvp.nonlinear_fd` from $y^{(0)} = 0$ converges to the cool stable branch, whereas
#    seeding $y^{(0)}(x) = A\sin(\pi x)$ (with $A \in \{4.5, 2.5, 1.4\}$ ) selects the hot unstable branch; at $\lambda = 1.0$, we
#    cross-verify `bvp.shooting` against the tridiagonal Newton slope.
# 2. **Sturm-Liouville vibration and variable-rigidity column buckling:**
#    We verify `bvp.sturm_liouville` against exact string eigenvalues $(m\pi)^2$ and compute the
#    critical buckling load $P_{\text{cr}}$ of a $3\text{ m}$ pinned column whose bending rigidity
#    $EI(x) = 1 + 0.5\sin(\pi x / L_c)$ is reinforced near mid-span.
# 3. **Exponential Chebyshev spectral convergence:**
#    On $u''(x) = e^{4x}$ over $[-1, 1]$ with $u(\pm 1) = 0$ and analytic solution
#    $u_{\text{exact}}(x) = (e^{4x} - x\sinh 4 - \cosh 4) / 16$, we pit `bvp.spectral_bvp` against
#    `bvp.linear_fd` for $N \in \{4, 8, 12, 16, 20, 24\}$.

# %%
x_bratu = np.linspace(0.0, 1.0, 201)
bratu_rows = []
bratu_profiles = {}
upper_seeds = {1.0: 4.5, 2.5: 2.5, 3.5: 1.4}
for lam_val in (1.0, 2.5, 3.5):
    low_sol = bvp.nonlinear_fd(lambda x, y, yp, lam=lam_val: -lam * np.exp(y), 0.0, 1.0, 0.0, 0.0, 200)
    up_guess = upper_seeds[lam_val] * np.sin(np.pi * x_bratu)
    up_sol = bvp.nonlinear_fd(lambda x, y, yp, lam=lam_val: -lam * np.exp(y), 0.0, 1.0, 0.0, 0.0, 200, y0=up_guess)
    bratu_rows.append((lam_val, float(low_sol["y"].max()), low_sol["iterations"], float(up_sol["y"].max()), up_sol["iterations"]))
    bratu_profiles[lam_val] = (low_sol["y"], up_sol["y"])

shoot_l1 = bvp.shooting(lambda x, y, yp: -np.exp(y), 0.0, 1.0, 0.0, 0.0, 0.3, 0.6)
dx_b = 1.0 / 200.0
fd_slope_l1 = (-3.0 * bratu_profiles[1.0][0][0] + 4.0 * bratu_profiles[1.0][0][1] - bratu_profiles[1.0][0][2]) / (2.0 * dx_b)
assert abs(shoot_l1["slope"] - fd_slope_l1) < 5e-5

# Sturm-Liouville string modes and variable-EI column buckling
sl_str = bvp.sturm_liouville(60, L=1.0, k=4)
exact_str_eigs = (np.arange(1, 5) * np.pi) ** 2
assert np.max(np.abs(sl_str["eigenvalues"] - exact_str_eigs) / exact_str_eigs) < 5e-3

L_col = 3.0
EI_var = lambda x: 1.0 + 0.5 * np.sin(np.pi * x / L_col)  # noqa: E731
col_buck = bvp.sturm_liouville(60, L=L_col, k=2, w=lambda x: 1.0 / EI_var(x))
P_euler_unif = np.pi**2 / L_col**2
gain_Pcr = (col_buck["eigenvalues"][0] / P_euler_unif - 1.0) * 100.0
gain_EI_mean = (1.0 / np.pi) * 100.0  # mean of 0.5 sin(pi x / L) is 1/pi = 31.83 %
assert gain_Pcr > 41.5

# Chebyshev spectral collocation vs finite differences on u'' = exp(4x), u(+-1) = 0
u_ex_spec = lambda x: (np.exp(4.0 * x) - x * np.sinh(4.0) - np.cosh(4.0)) / 16.0  # noqa: E731
Ns_spec = [4, 8, 12, 16, 20, 24]
err_spec, err_fd_comp = [], []
for N_pts in Ns_spec:
    xs_c, us_c = bvp.spectral_bvp(lambda x: 0.0 * x, lambda x: 0.0 * x, lambda x: np.exp(4.0 * x), (0.0, 0.0), N_pts)
    xf_c, uf_c = bvp.linear_fd(lambda x: 0.0 * x, lambda x: 0.0 * x, lambda x: np.exp(4.0 * x), -1.0, 1.0, (0.0, 0.0), N_pts)
    err_spec.append(float(np.max(np.abs(us_c - u_ex_spec(xs_c)))))
    err_fd_comp.append(float(np.max(np.abs(uf_c - u_ex_spec(xf_c)))))

assert err_spec[3] < 1e-10 and err_fd_comp[3] > 1e-2

table(
    bratu_rows,
    ["lambda", "Lower max y", "Lower Newton its", "Upper max y", "Upper Newton its"],
    fmt="%.4f",
)
print(
    f"\nShooting at lambda=1.0: y'(0) = {shoot_l1['slope']:.8f} ({shoot_l1['iterations']} secant steps) vs 3-pt FD {fd_slope_l1:.8f}.\n"
    f"Pinned column buckling: P_cr,1 = {col_buck['eigenvalues'][0]:.4f} (+{gain_Pcr:.1f} % over uniform {P_euler_unif:.4f} for +{gain_EI_mean:.1f} % mean EI).\n"
    f"At N = 16 intervals: Chebyshev max error = {err_spec[3]:.2e} vs FD max error = {err_fd_comp[3]:.2e}."
)

# %% [markdown]
# #### How to Read the Bratu and Buckling Results
#
# - **Branch coalescence near the turning point** ( $\lambda_c \approx 3.5138$ ): At $\lambda = 1.0$, the cool branch
#   peaks at $y_{\max} = 0.1405$ while the hot branch towers at $y_{\max} = 4.0915$. By
#   $\lambda = 3.50$, the two peaks squeeze together ( $1.0853$ versus $1.2944$ ) just prior to
#   thermal-runaway extinction.
# - **Structural efficiency of mid-span stiffening:** Adding $+31.8\text{ \%}$ average bending
#   stiffness concentrated as $\sin(\pi x / L_c)$ raises $P_{\text{cr},1}$ by $+41.8\text{ \%}$
#   (from $1.0966$ to $1.5545$ ) because curvature $y''(x)$ in the fundamental pinned buckling mode
#   peaks at mid-span and vanishes at the pinned supports.

# %%
fig, axes = figure(1, 2)

# Panel (a): Bratu dual-branch ignition profiles
cols_b = [COLORS["cobalt"], COLORS["plum"], COLORS["crimson"]]
for lam_val, col in zip((1.0, 2.5, 3.5), cols_b):
    y_lo, y_hi = bratu_profiles[lam_val]
    axes[0].plot(x_bratu, y_lo, "-", color=col, lw=1.7, label=f"$\\lambda = {lam_val}$ (lower)")
    axes[0].plot(x_bratu, y_hi, "--", color=col, lw=1.5, label=f"$\\lambda = {lam_val}$ (upper)")
axes[0].scatter(shoot_l1["x"][::2], shoot_l1["y"][::2], color=COLORS["ink"], s=16, zorder=4, label="Shooting ($\\lambda = 1.0$)")
axes[0].set_xlabel("Dimensionless slab coordinate $x$ (-)")
axes[0].set_ylabel("Dimensionless temperature $y(x)$ (-)")
axes[0].set_xlim(0.0, 1.0)
axes[0].set_ylim(-0.15, 5.45)
axes[0].legend(loc="upper right", fontsize=6.8, ncol=2)
panel_label(axes[0], "(a)", "Bratu thermal-ignition branches")

# Panel (b): Semilog spectral vs finite-difference convergence
axes[1].semilogy(Ns_spec, err_spec, "o-", color=COLORS["cobalt"], lw=1.8, label="Chebyshev collocation")
axes[1].semilogy(Ns_spec, err_fd_comp, "s-", color=COLORS["crimson"], lw=1.7, label="2nd-order finite differences")
axes[1].axhline(np.finfo(float).eps, ls=":", color=COLORS["muted"], lw=1.1, label="IEEE 754 $\\epsilon_{\\mathrm{mach}}$")
axes[1].set_xlabel("Polynomial degree / grid intervals $N$")
axes[1].set_ylabel("Max nodal error $\\|u - u_{\\mathrm{ex}}\\|_\\infty$ (-)")
axes[1].set_xlim(3, 25)
axes[1].set_ylim(1e-16, 10.0)
axes[1].legend(loc="lower left", fontsize=7.4)
panel_label(axes[1], "(b)", "Exponential spectral vs algebraic FD")

show_figure(fig, "ch14_bratu_eigen_spectral")

# %% [markdown]
# **Figure 14.2.** (a) Lower stable and upper unstable thermal-ignition branches of the nonlinear Bratu BVP up to the critical turning point $\lambda_c \approx 3.5138$. (b) Exponential Chebyshev spectral collocation convergence to $1.93 \times 10^{-11}$ at $N = 16$ and machine precision at $N = 20$ versus algebraic finite differences.
#
# ### How to Read Figures 14.1 and 14.2
#
# - **Figure 14.1(a) — Independent Tier-1 grid-refinement benchmark:**
#   On log-log axes against $h = L / n$, both the full-domain and interior temperature error curves
#   (cobalt circles and cerulean squares) parallel the $O(h^2)$ reference triangle. For the derived
#   base heat flow $Q_b$, the two-point difference (crimson upward triangles) decays slowly along
#   the $O(h)$ slope, whereas the three-point one-sided stencil (plum diamonds) restores full
#   $O(h^2)$ convergence.
# - **Figure 14.1(b) — Nonlinear radiative vs linear convective cooling fin:**
#   With the base held at $600\text{ K}$ ( $326.85~^\circ\text{C}$ ), Stefan-Boltzmann $T^4$ radiation
#   steepens the base temperature gradient sharply and cools the mid-span by nearly $7\text{ K}$
#   relative to the dashed convection-only curve even when both profiles are pinned to the same tip
#   temperature.
# - **Figure 14.2(a) — Coexisting Bratu steady states:**
#   Solid lines show the stable low-temperature conduction-dominated branch and dashed lines show
#   the unstable high-temperature branch for $\lambda \in \{1.0, 2.5, 3.5\}$. Black circular markers
#   from Dormand-Prince secant shooting at $\lambda = 1.0$ fall directly on the lower finite-difference
#   Newton curve.
# - **Figure 14.2(b) — Exponential versus algebraic BVP convergence:**
#   On semilog axes (linear $N$, logarithmic error), Chebyshev spectral collocation drops along a
#   straight downward line—characteristic of geometric $O(\rho^{-N})$ decay—reaching $1.93 \times 10^{-11}$ at
#   $N = 16$ and rounding-limited $4.0 \times 10^{-15}$ by $N = 20$, whereas second-order finite differences
#   curve almost flat at $O(N^{-2}) \approx 10^{-2}$.
#
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Practical Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical / Mathematical Cause | Observable Symptom | Preventive Action / Diagnostic Check |
# | :--- | :--- | :--- | :--- |
# | **First-order Robin boundary stencil** | Replacing $y'(b)$ by $(y_n - y_{n-1}) / h$ instead of eliminating a centred ghost node | Global nodal convergence drops from $O(h^2)$ to $O(h)$ everywhere in the domain | Eliminate $y_{n+1}$ from simultaneous centred PDE and centred Robin equations as in `bvp.linear_fd` |
# | **Shooting overflow on long fins** ( $m L > 20$ ) | Growing homogeneous mode $e^{+m x}$ amplifies $10^{-16}$ initial round-off by $e^{m L}$ | IVP integrator overflows or secant slope stalls before reaching $x = L$ | Switch to global tridiagonal finite differences (`bvp.linear_fd` / `bvp.nonlinear_fd`) or multiple shooting |
# | **Newton divergence near a fold bifurcation** | Discrete Jacobian $\mathbf{J}(\lambda)$ approaches singularity as branches coalesce at $\lambda_c$ | Newton steps oscillate or fail to converge for $\lambda \gtrsim \lambda_c$ | Use continuation in $\lambda$ from converged neighbours, or switch to pseudo-arclength continuation around the fold |
# | **Spectral ringing on non-smooth coefficients** | Global Chebyshev polynomial interpolates a step jump in conductivity $k(x)$ | Gibbs oscillations limit spectral convergence to algebraic rates | Partition the domain into smooth multi-domain spectral elements or use finite elements (Chapter 16) |
#
# ### Key Takeaways
#
# - **Boundary discretisation sets global order:**
#   Centred interior differences deliver $O(h^2)$ accuracy only when Neumann/Robin boundaries use
#   centred ghost-point elimination and derived boundary fluxes use three-point stencils.
# - **Global Newton and shooting complement each other:**
#   Tridiagonal Newton solves stiff and multi-branch BVPs simultaneously across all nodes in $O(n)$
#   cost per step, whereas shooting reuses high-order adaptive IVP solvers cleanly when modes do not
#   grow exponentially.
# - **Chebyshev collocation achieves machine precision in dozens of nodes on smooth BVPs:**
#   Clustering nodes near $\pm 1$ via $x_j = \cos(j\pi / N)$ suppresses Runge phenomenon and yields
#   exponential error decay for analytic solutions.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: Why does eliminating a ghost point yₙ₊₁ at a convective fin tip preserve tridiagonal structure instead of creating a new extra unknown?</strong></summary>
#
# Because two independent second-order equations hold simultaneously at the boundary node $x_n = L$:
# the interior differential equation $(y_{n+1} - 2y_n + y_{n-1})/h^2 = m^2 y_n$ and the centred
# Robin condition $k(y_{n+1} - y_{n-1})/(2h) + h_c y_n = 0$. Solving the Robin equation explicitly
# for $y_{n+1}$ in terms of $y_{n-1}$ and $y_n$ and substituting into the PDE row leaves an equation
# involving only $y_{n-1}$ and $y_n$, preserving the $(n + 1) \times (n + 1)$ tridiagonal system.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: In Bratu's slab problem y″ + λ exp(y) = 0, why does starting Newton from y = 0 find one physical solution while starting from A sin(π x) (A ≈ 1.4–4.5) finds a second solution?</strong></summary>
#
# Below the critical ignition threshold $\lambda_c \approx 3.5138$, the nonlinear reaction-diffusion
# operator possesses two distinct fixed points separated by a basin boundary: a low-temperature
# branch where linear conduction balances weak reaction, and a high-temperature branch where steep
# curvature balances exponentially accelerated reaction $e^y$. Newton's method is locally
# quadratically convergent within each branch's basin of attraction, so the initial iterate selects
# which steady state is recovered.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: When should an engineer choose second-order finite differences or finite elements over Chebyshev spectral collocation?</strong></summary>
#
# Whenever the material properties, source terms, or geometry lack smoothness—for example, a
# composite wall with a discontinuous conductivity jump $k(x)$ or sharp geometric corners. Spectral
# collocation relies on global analyticity for exponential convergence; across a discontinuity,
# global polynomials suffer Gibbs oscillations and dense $O(N^3)$ linear-algebra cost, whereas
# local sparse methods align nodes with the interface and retain clean second-order accuracy.
# </details>
#
# ## 6. Exercises and References
#
# Complete worked solutions with verification assertions and diagnostic plots are available in
# [Worked Solutions](../solutions/14_solutions.ipynb).
#
# 1. **[Verify] Physical convective-radiative tip condition on the 600 K cooling fin:**
#    In Section 4, the $600\text{ K}$ radiating fin (`D = 6 mm`, `L = 100 mm`, `k = 200 W/(m K)`,
#    `h_c = 25 W/(m^2 K)`, `eps = 0.9`, `T_inf = 300 K`) used an artificial fixed tip temperature.
#    Replace the tip condition by the true physical energy balance
#    $-k T'(L) = h_c(T(L) - T_\infty) + \varepsilon\sigma_{\text{SB}}(T(L)^4 - T_\infty^4)$.
#    Solve the nonlinear BVP by Dormand-Prince secant shooting on the unknown base slope $T'(0)$
#    both with and without radiation, cross-check the full radiative profile against a ghost-point
#    nonlinear finite-difference Newton solver ( $n = 200$ ), and quantify the percentage underestimate
#    in base heat dissipation $Q_b = -k A_c T'(0)$ when radiation is neglected.
# 2. **[Diagnose] Continuation of Bratu's two branches and fold singularity at thermal ignition:**
#    Trace both the lower and upper steady-state branches of Bratu's equation $y'' + \lambda e^y = 0$
#    on $[0, 1]$ with $y(0) = y(1) = 0$ across $\lambda \in [0.10, 3.51]$ using natural parameter
#    continuation (`n = 200`, feeding each converged profile as `y0` for the next $\lambda$ ).
#    Verify that the branches approach the critical turning point $\lambda_c \approx 3.5138$, and
#    compute the smallest singular value $\sigma_{\min}(\mathbf{J})$ of the tridiagonal Newton
#    Jacobian along the lower branch to demonstrate quantitatively why Newton struggles near the
#    ignition fold.
# 3. **[Extend] From-scratch Chebyshev differentiation matrix and spectral BVP solver:**
#    Implement `cheb_scratch(N)` in pure NumPy directly from equation (14.7)—using the negative row
#    sum for the diagonal entries—with zero calls to `engnumeric.bvp`. Verify exact matrix agreement
#    with `bvp.cheb(N)` at $N = 16$, solve $u''(x) = e^{4x}$ on $[-1, 1]$ with $u(\pm 1) = 0$ by
#    dense linear algebra, and assert that the maximum nodal error against
#    $(e^{4x} - x\sinh 4 - \cosh 4)/16$ matches `bvp.spectral_bvp` below $10^{-10}$.
#
# ### References
#
# - Ascher, U. M., Mattheij, R. M. M., & Russell, R. D. (1995). *Numerical Solution of Boundary
#   Value Problems for Ordinary Differential Equations*. SIAM.
# - Bergman, T. L., Lavine, A. S., Incropera, F. P., & DeWitt, D. P. (2017). *Fundamentals of Heat
#   and Mass Transfer* (8th ed., Ch. 3). Wiley.
# - LeVeque, R. J. (2007). *Finite Difference Methods for Ordinary and Partial Differential
#   Equations: Steady-State and Time-Dependent Problems* (Ch. 2). SIAM.
# - Trefethen, L. N. (2000). *Spectral Methods in MATLAB* (Chs. 6–7). SIAM.
