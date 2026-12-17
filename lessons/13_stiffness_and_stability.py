# %% [markdown]
# # 13 · Stiff Systems and Numerical Stability
#
# Why does an accurate explicit solver like Dormand-Prince 5(4) suddenly crawl at microsecond steps
# on a smooth chemical reaction or thermal diffusion curve that changes over minutes? Whenever a
# physical system couples fast dissipative mechanisms — radical recombination, RC parasitic
# capacitances, boundary-layer shear, or fine-mesh spatial diffusion — to slow macroscopic evolution,
# the fast modes decay almost instantaneously onto a slow invariant manifold, yet their large
# negative Jacobian eigenvalues remain poised to amplify any numerical perturbation exponentially if
# the time step exceeds an explicit stability ceiling. Overcoming **stiffness** requires **implicit
# integrators** whose stability regions cover the unbounded left half of the complex plane. This
# chapter derives Runge-Kutta and linear-multistep stability functions, contrasts A-stability against
# L-stability, explains why the trapezoidal rule rings on stiff transients while backward Euler and
# Radau IIA damp them, and solves Robertson's nine-decade chemical kinetics and the Method-of-Lines
# heat equation using Newton-driven BDF and implicit Runge-Kutta schemes.
#
# **Prerequisites:** Newton's method for nonlinear systems (Chapter 03), matrix eigenvalues
# (Chapter 06), and explicit Runge-Kutta / multistep IVP solvers (Chapter 12).
#
# **Estimated time:** 75 min.

# %%
from scipy import integrate as sint
from engnumeric import ode

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Derive and map complex stability regions** $\mathcal{S} = \{z \in \mathbb{C} : \lvert R(z) \rvert \le 1\}$
#    for explicit and implicit Runge-Kutta tableaux and Backward Differentiation Formulas (BDF1–BDF4).
# 2. **Distinguish A-stability from L-stability** via the asymptotic stiff decay factor
#    $\lim_{\operatorname{Re} z \to -\infty} \lvert R(z) \rvert$, predicting when A-stable
#    trapezoidal / Gauss integrators suffer persistent sign-flipping oscillations.
# 3. **Implement Newton-coupled implicit stepping** for stiff nonlinear ODE systems, preserving
#    exact linear conservation laws (such as elemental mass balance) across arbitrarily wide
#    rate-constant ratios.
# 4. **Quantify spatial-grid stiffness in the Method of Lines (MOL)**, proving why discretising
#    parabolic diffusion $u_t = \kappa u_{xx}$ produces a stiffness ratio scaling as $\Delta x^{-2}$
#    that mandates implicit time stepping on fine meshes.
#
# ### Engineering Context
#
# Two ubiquitous engineering simulations illustrate how stiffness arises in lumped and distributed
# systems:
#
# - **Combustion and atmospheric chemical kinetics (Robertson, 1966):** In the three-species
#   autocatalytic network $A \xrightarrow{k_1} B$, $B + B \xrightarrow{k_3} C + B$,
#   $B + C \xrightarrow{k_2} A + C$ with rate constants $k_1 = 0.04\text{ s}^{-1}$,
#   $k_2 = 10^4\text{ L mol}^{-1}\text{ s}^{-1}$, and $k_3 = 3 \times 10^7\text{ L mol}^{-1}\text{ s}^{-1}$,
#   reaction timescales span nine orders of magnitude. Radical intermediate $B$ equilibrates to
#   $y_2 \approx 3.6 \times 10^{-5}$ within milliseconds, after which $A$ converts slowly into $C$
#   over minutes and hours. An explicit solver remains trapped forever at sub-millisecond steps
#   dictated by $2 k_3 y_2 \approx 2200\text{ s}^{-1}$.
# - **Method-of-Lines transient heat conduction:** Semi-discretising a 1-D cooling fin or slab
#   $u_t = \kappa u_{xx}$ on $n_x$ spatial intervals of width $\Delta x = L / n_x$ converts the PDE
#   into $n_x - 1$ coupled ODEs $\mathbf{u}'(t) = \mathbf{L} _ {\Delta x}\mathbf{u}(t)$. Halving
#   $\Delta x$ to improve spatial resolution multiplies the fastest high-wavenumber eigenvalue
#   $\lambda_{\min} \approx -4\kappa / \Delta x^2$ four-fold while leaving the fundamental cooling
#   mode $\lambda_{\max} \approx -\pi^2\kappa / L^2$ unchanged — forcing explicit time steps to
#   shrink prohibitively as $\Delta t \propto \Delta x^2$.
#
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Dahlquist's Test Equation and the Runge-Kutta Stability Function
#
# Linearising $\mathbf{y}' = \mathbf{f}(t, \mathbf{y})$ around a slow trajectory and diagonalising
# the Jacobian $\mathbf{J} = \partial\mathbf{f} / \partial\mathbf{y}$ decouples each eigenmode into
# **Dahlquist's scalar test equation** $y'(t) = \lambda y(t)$ with $\operatorname{Re}\lambda < 0$,
# whose exact solution $y(t_n + h) = e^{h\lambda} y(t_n)$ decays monotonically in magnitude.
# Applying an $s$ stage Runge-Kutta tableau $(\mathbf{A}, \mathbf{b}, \mathbf{c})$ to $y' = \lambda y$
# yields $\mathbf{K} = \lambda(y_n \mathbf{e} + h\mathbf{A}\mathbf{K})$, where
# $\mathbf{e} = [1, \dots, 1]^{\mathsf{T}}$. Setting $z = h\lambda \in \mathbb{C}$ and solving for
# $\mathbf{K}$ gives the one-step amplification relation $y_{n+1} = R(z) y_n$ with rational
# **stability function**:
#
# $$
# R(z) = 1 + z \mathbf{b}^{\mathsf{T}}(\mathbf{I} - z\mathbf{A})^{-1}\mathbf{e} = \frac{\det(\mathbf{I} - z\mathbf{A} + z\mathbf{e}\mathbf{b}^{\mathsf{T}})}{\det(\mathbf{I} - z\mathbf{A})} \tag{13.1}
# $$
#
# The **region of absolute stability** is $\mathcal{S} = \{z \in \mathbb{C} : \lvert R(z) \rvert \le 1\}$.
# When the method is **explicit**, $\mathbf{A}$ is strictly lower triangular ( $\mathbf{A}^s = \mathbf{0}$ ),
# so $(\mathbf{I} - z\mathbf{A})^{-1} = \mathbf{I} + z\mathbf{A} + \dots + z^{s-1}\mathbf{A}^{s-1}$
# reduces $R(z)$ to a **polynomial** of degree at most $s$ (for $s = p \le 4$,
# $R(z) = \sum_{k=0}^{p} z^k / \prod_{j=1}^{k} j$, matching the truncated Taylor series of $e^z$ ).
# Because every non-constant polynomial grows unboundedly as $\lvert z \rvert \to \infty$, **no
# explicit Runge-Kutta method can have an unbounded stability region**: forward Euler is stable only
# on $[-2, 0]$ along the negative real axis, and classical RK4 only on $[-2.785, 0]$.
#
# ### Linear Multistep Boundary Locus and Backward Differentiation Formulas
#
# Applying a $k$ step linear multistep formula $\sum_{j=0}^{k}\alpha_j y_{n+j} = h\sum_{j=0}^{k}\beta_j f_{n+j}$
# to $y' = \lambda y$ yields the characteristic equation $\rho(w) - z\sigma(w) = 0$, where
# $\rho(w) = \sum_{j=0}^{k}\alpha_j w^j$ and $\sigma(w) = \sum_{j=0}^{k}\beta_j w^j$. Stability
# requires every root $w_r(z)$ to satisfy $\lvert w_r(z) \rvert \le 1$ (with simple roots on the unit
# circle). Sweeping $w = e^{i\theta}$ around the unit circle $\theta \in [0, 2\pi)$ traces the
# **root-locus boundary** directly in the complex $z$ plane:
#
# $$
# \partial\mathcal{S} \subset \left\{ z(\theta) = \frac{\rho(e^{i\theta})}{\sigma(e^{i\theta})} : \theta \in [0, 2\pi) \right\} \tag{13.2}
# $$
#
# **Backward Differentiation Formulas (BDF)** differentiate the degree $k$ polynomial interpolating
# $y_{n+1}, y_n, \dots, y_{n+1-k}$ at $t_{n+1}$, placing the sole derivative evaluation implicitly at
# the new time level $t_{n+1}$:
#
# $$
# y_{n+1} = \sum_{j=0}^{k-1} a_j y_{n-j} + h \beta \mathbf{f}(t_{n+1}, y_{n+1}) \tag{13.3}
# $$
#
# Specifically, BDF1 is backward Euler ( $a_0 = 1, \beta = 1$ ), BDF2 uses
# $a = [4/3, -1/3], \beta = 2/3$, BDF3 uses $a = [18/11, -9/11, 2/11], \beta = 6/11$, and BDF4 uses
# $a = [48/25, -36/25, 16/25, -3/25], \beta = 12/25$. At each step, nonlinear equation (13.3) is
# solved by Newton iteration on $\mathbf{G}(\mathbf{y}) = \mathbf{y} - \sum a_j \mathbf{y} _ {n-j} - h\beta\mathbf{f}(t _ {n+1}, \mathbf{y}) = \mathbf{0}$
# with iteration matrix $\mathbf{I} - h\beta\mathbf{J}(\mathbf{y})$.
#
# ### A-Stability versus L-Stability and Stiff Ringing
#
# Two nested stability concepts govern implicit stiff solvers:
#
# 1. **A-stability (Dahlquist, 1963):** A method is **A-stable** if its stability region contains the
#    entire closed left half-plane $\{z \in \mathbb{C} : \operatorname{Re} z \le 0\}$, removing all
#    step-size stability restrictions on dissipative linear modes. Backward Euler, implicit midpoint,
#    the trapezoidal rule, all $s$ stage Gauss-Legendre methods, all Radau IIA methods, and BDF1–BDF2
#    are A-stable. By **Dahlquist's second barrier**, no A-stable linear multistep method can exceed
#    order $p = 2$; BDF3–BDF6 sacrifice a small wedge near the imaginary axis while retaining
#    unbounded negative-real-axis $A(\alpha)$ stability (e.g., $\alpha = 86^\circ$ for BDF3 and
#    $73^\circ$ for BDF4).
# 2. **L-stability (Ehle, 1969):** Compare the stability functions of the second-order trapezoidal
#    rule and first-order backward Euler as $z = h\lambda \to -\infty$:
#
# $$
# R_{\text{trap}}(z) = \frac{1 + z / 2}{1 - z / 2} \xrightarrow{z \to -\infty} -1, \qquad R_{\text{BE}}(z) = \frac{1}{1 - z} \xrightarrow{z \to -\infty} 0 \tag{13.4}
# $$
#
#    Although the trapezoidal rule is A-stable ( $\lvert R_{\text{trap}}(z) \rvert < 1$ for all
#    $\operatorname{Re} z < 0$ ), $\lvert R_{\text{trap}}(-10^5) \rvert = 0.99996$ with a negative
#    sign: any initial offset from the slow manifold flips sign step after step without decaying
#    (**stiff ringing**). An A-stable method is **L-stable** if $\lim_{\lvert z \rvert \to \infty} \lvert R(z) \rvert = 0$,
#    damping infinitely stiff transients in a single step — achieved by backward Euler, 3-stage
#    fifth-order Radau IIA (`radau5`, where $b_i = a_{s,i}$ forces $R(\infty) = 1 - \mathbf{b}^{\mathsf{T}}\mathbf{A}^{-1}\mathbf{e} = 0$ ),
#    and mirrored in multistep BDF where all $k$ roots of $\rho(w) - z\sigma(w) = 0$ collapse to $0$
#    as $z \to -\infty$.
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $\lambda, z = h\lambda$ | Jacobian eigenvalue of $\partial\mathbf{f}/\partial\mathbf{y}$ and dimensionless complex step | $\text{s}^{-1}$; $\mathbb{C}$ |
# | $R(z), \mathcal{S}$ | One-step rational amplification factor and stability set $\{\lvert R(z) \rvert \le 1\}$ | $\mathbb{C}$; subset of $\mathbb{C}$ |
# | $\rho(w), \sigma(w)$ | First and second characteristic polynomials of a linear multistep method | Degree $k$ polynomials |
# | $\lvert R(-\infty) \rvert$ | Asymptotic stiff decay factor ( $0$ for L-stable; $1$ for trapezoidal / Gauss ) | Dimensionless in $[0, 1]$ |
# | $\Delta x, \mathbf{L} _ {\Delta x}$ | Spatial mesh width and discrete 1-D Laplacian tridiagonal matrix | $\text{m}$; $\mathbb{R}^{(n_x-1)\times(n_x-1)}$ |
#
# ### Worked Arithmetic Example
#
# Verify stiff amplification factors and Method-of-Lines stiffness ratios by hand:
#
# 1. **Amplification at large stiff step** ( $z = -50$, $\lambda = -1000\text{ s}^{-1}$ at macro-step $h = 0.05\text{ s}$ ):
#    - Exact decay factor: $e^{-50} \approx 1.93 \times 10^{-22}$ (the fast transient vanishes completely).
#    - Forward Euler: $R_{\text{FE}}(-50) = 1 + (-50) = -49$, blowing up by $49^{20} \approx 7 \times 10^{33}$
#      over $t = 1\text{ s}$ unless $h \le 2 / 1000 = 0.002\text{ s}$.
#    - Trapezoidal rule: $R_{\text{trap}}(-50) = (1 - 25)/(1 + 25) = -24 / 26 = -0.9231$, remaining
#      bounded yet oscillating in sign with $(0.9231)^{20} = 20.2\text{ \%}$ residual ringing amplitude
#      still present at $t = 1\text{ s}$.
#    - Backward Euler: $R_{\text{BE}}(-50) = 1 / (1 + 50) = +0.01961$, cutting the fast transient by
#      $98\text{ \%}$ on step 1 and below $10^{-34}$ by $t = 1\text{ s}$ without sign reversal.
# 2. **Method-of-Lines discrete Laplacian spectrum** ( $n_x = 50, \Delta x = 0.02, \kappa = 1$ ):
#    The interior Dirichlet tridiagonal matrix $\mathbf{L} _ {\Delta x} = \Delta x^{-2}\operatorname{tridiag}(1, -2, 1)$
#    has exact analytical eigenvalues $\lambda_m = -\frac{4}{\Delta x^2}\sin^2\left(\frac{m\pi}{2 n_x}\right)$
#    for $m = 1, \dots, n_x - 1$. At $n_x = 50$, the slowest mode ( $m = 1$ ) is
#    $\lambda_1 = -10{,}000\sin^2(\pi / 100) = -9.866\text{ s}^{-1} \approx -\pi^2$, while the
#    fastest grid sawtooth ( $m = 49$ ) is $\lambda_{49} = -10{,}000\sin^2(49\pi / 100) = -9990.1\text{ s}^{-1} \approx -4 / \Delta x^2$.
#    The stiffness ratio is $\lambda_{49} / \lambda_1 = 1012.5$, forcing forward Euler below
#    $h \le 2 / 9990.1 = 2.002 \times 10^{-4}\text{ s}$.
#
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# Below we write two transparent pure-NumPy implementations: (1) `scratch_stability_function(tab, z)`
# evaluating equation (13.1) across complex grids, and (2) `scratch_backward_euler_newton` solving
# the implicit step $y_{n+1} - y_n - h f(t_{n+1}, y_{n+1}) = 0$ on the Curtiss-Hirschfelder stiff
# test problem $y' = \lambda(y - \cos t) - \sin t$ ( $\lambda = -1000$, exact solution $y(t) = \cos t$ ).

# %%
def scratch_stability_function(tab: ode.Tableau, z_vals: np.ndarray) -> np.ndarray:
    """Pure-NumPy evaluation of R(z) = 1 + z b^T (I - z A)^(-1) e on an array of complex z."""
    z_arr = np.asarray(z_vals, dtype=complex)
    s = len(tab.b)
    e_ones = np.ones(s, dtype=complex)
    I_s = np.eye(s, dtype=complex)
    out = np.empty(z_arr.shape, dtype=complex)
    for idx, zz in np.ndenumerate(z_arr):
        out[idx] = 1.0 + zz * (tab.b @ np.linalg.solve(I_s - zz * tab.A, e_ones))
    return out


def scratch_backward_euler_newton(f, df_dy, t_span: tuple[float, float], y0: float, h: float) -> np.ndarray:
    """Pure-NumPy scalar Backward Euler solver with full Newton iteration per step."""
    t0, t1 = t_span
    n_steps = int(round((t1 - t0) / h))
    h_act = (t1 - t0) / n_steps
    ys = np.empty(n_steps + 1, dtype=float)
    ys[0] = y0
    for k in range(n_steps):
        t_next = t0 + (k + 1) * h_act
        z = ys[k]
        for _ in range(25):
            g_res = z - ys[k] - h_act * f(t_next, z)
            dz = -g_res / (1.0 - h_act * df_dy(t_next, z))
            z += dz
            if abs(dz) <= 1e-13 * max(1.0, abs(z)):
                break
        ys[k + 1] = z
    return ys


# 1. Verify scratch_stability_function and A-/L-stability properties across implicit RK tableaux
z_test = np.array([-50.0 + 0j, -1.0 + 2.0j, -1e8 + 0j])
for tab_key, exp_a, exp_r_inf in (
    ("backward_euler", True, 0.0),
    ("implicit_midpoint", True, 1.0),
    ("gauss4", True, 1.0),
    ("radau5", True, 0.0),
):
    t_obj = ode.TABLEAUX[tab_key]
    R_scr = scratch_stability_function(t_obj, z_test)
    R_lib = ode.stability_function(t_obj, z_test)
    assert np.allclose(R_scr, R_lib, rtol=1e-12, atol=1e-12)
    assert ode.is_a_stable(t_obj) is exp_a
    assert abs(ode.stiff_decay(t_obj) - exp_r_inf) < 1e-6

# Verify hand-computed amplification factors at z = -50
assert abs(float(scratch_stability_function(ode.TABLEAUX["euler"], np.array([-50.0]))[0].real) - (-49.0)) < 1e-12
assert abs(float(scratch_stability_function(ode.TABLEAUX["backward_euler"], np.array([-50.0]))[0].real) - (1.0 / 51.0)) < 1e-14

# 2. Verify Curtiss-Hirschfelder stiff equation (lambda = -1000): explicit stability wall vs implicit step
lam_ch = -1000.0
ch_vec = lambda t, y: np.array([lam_ch * (y[0] - np.cos(t)) - np.sin(t)])
ys_be_scr = scratch_backward_euler_newton(lambda t, y: lam_ch * (y - np.cos(t)) - np.sin(t), lambda t, y: lam_ch, (0.0, 1.0), 1.0, 0.05)
ys_be_lib = ode.bdf(ch_vec, (0.0, 1.0), [1.0], 0.05, order=1)["y"][:, 0]
assert np.allclose(ys_be_scr, ys_be_lib, rtol=1e-11, atol=1e-11)

# Explicit Euler at h = 0.0019 (< 0.002) stays bounded; at h = 0.0021 (> 0.002) blows up violently
y_eu_stable = ode.solve_fixed(ch_vec, (0.0, 1.0), [1.0], 0.0019, "euler")["y"][-1, 0]
y_eu_blowup = ode.solve_fixed(ch_vec, (0.0, 1.0), [1.0], 0.0021, "euler")["y"][-1, 0]
dp_stiff = ode.dopri45(ch_vec, (0.0, 1.0), [1.0], rtol=1e-6, atol=1e-9)
bdf2_stiff = ode.bdf(ch_vec, (0.0, 1.0), [1.0], 0.05, order=2)

assert abs(y_eu_stable - np.cos(1.0)) < 5e-3 and abs(y_eu_blowup) > 1e8
assert dp_stiff["accepted"] > 280  # pinned near 3.3 / 1000 = 0.0033 stability boundary
assert abs(bdf2_stiff["y"][-1, 0] - np.cos(1.0)) < 5e-4  # 20 steps at 25x explicit Euler limit

implicit_rows = [
    (ode.TABLEAUX[k].name, ode.TABLEAUX[k].order, str(ode.is_a_stable(ode.TABLEAUX[k])), ode.stiff_decay(ode.TABLEAUX[k]))
    for k in ("backward_euler", "implicit_midpoint", "gauss4", "radau5")
]
table(implicit_rows, ["Implicit RK tableau", "Order p", "A-stable", "|R(-infinity)|"], fmt="%.3f")
print(
    f"\nCurtiss-Hirschfelder (lambda = -1000) on [0, 1]:\n"
    f"  Explicit Euler h=0.0019 -> y(1)={y_eu_stable:.5f}; h=0.0021 -> y(1)={y_eu_blowup:.2e} (unstable)\n"
    f"  Adaptive dopri45: {dp_stiff['accepted']} steps ({dp_stiff['evaluations']} evals, mean h={np.mean(np.diff(dp_stiff['t'])):.2e})\n"
    f"  Implicit BDF2 at h=0.05 (20 steps): |y(1) - cos(1)| = {abs(bdf2_stiff['y'][-1, 0] - np.cos(1.0)):.2e}"
)

# %% [markdown]
# > **Numerical Watch-Outs:**
# > - **Freezing the Newton Jacobian at the start of an implicit RK step:** In simplified Newton
# >   solvers, approximating $\mathbf{J}(\mathbf{Y} _ i) \approx \mathbf{J}(\mathbf{y} _ n)$ across all
# >   stages fails on autocatalytic systems like Robertson's starting from $\mathbf{y} _ 0 = [1, 0, 0]^{\mathsf{T}}$:
# >   at $y_2 = 0$, the stiff derivative $-6 \times 10^7 y_2$ vanishes identically in $\mathbf{J}(\mathbf{y} _ 0)$,
# >   causing the un-damped stage update to overshoot $y_2$ by orders of magnitude. Re-evaluating
# >   $\mathbf{J}(\mathbf{Y} _ i)$ (or updating whenever Newton slows) captures stiffness as soon as
# >   $Y_{i, 2} > 0$.
# > - **Trapezoidal / Crank-Nicolson ringing on rough or off-manifold initial conditions:** Because
# >   $R_{\text{trap}}(-\infty) = -1$ and $R_{\text{gauss4}}(+\infty) = +1$, neither symmetric
# >   collocation rule damps unresolved stiff modes. Whenever initial data sit off the slow manifold
# >   or carry spatial jumps, start with an L-stable method (`radau5`, `BDF1/2`, or two backward-Euler
# >   half-steps — *Rannacher smoothing*).
# > - **Starting high-order BDF with lower-order BDF at the same large step:** Generating BDF3 or
# >   BDF4 history points via one or two coarse backward-Euler steps injects an $\mathcal{O}(h^2)$
# >   initial error onto the slow manifold that caps global accuracy at second order; `ode.bdf`
# >   avoids this by generating its $k - 1$ starting values with fifth-order L-stable `radau5`.
#
# ## 4. Library Workflow and Publication Visuals
#
# ### Stability Regions in the Complex Plane and Stiff Transient Ringing
#
# We first map the complex stability boundaries $\lvert R(z) \rvert = 1$ of explicit Runge-Kutta
# orders 1–4 alongside the exterior root-locus boundaries (13.2) of `BDF2`, `BDF3`, and `BDF4`.
# Second, we launch $y' = -10^6(y - \cos t)$ from an off-manifold initial value $y(0) = 2.0$ (where
# the true solution snaps from $2.0$ down to $\cos 0 = 1.0$ in microseconds) at a coarse macro-step
# $h = 0.1\text{ s}$ ( $z = -10^5$ ), comparing A-stable `ode.trapezoidal` against L-stable backward
# Euler (`BDF1`) and 3-stage `radau5`.

# %%
lam_fast = -1.0e6
very_stiff = lambda t, y: np.array([lam_fast * (y[0] - np.cos(t))])
h_macro = 0.1
tz_ring = ode.trapezoidal(very_stiff, (0.0, 1.0), [2.0], h_macro, jac=lambda t, y: np.array([[lam_fast]]))
be_damp = ode.bdf(very_stiff, (0.0, 1.0), [2.0], h_macro, order=1, jac=lambda t, y: np.array([[lam_fast]]))
ra_damp = ode.implicit_rk(very_stiff, (0.0, 1.0), [2.0], h_macro, "radau5", jac=lambda t, y: np.array([[lam_fast]]))

# Trapezoidal flips sign around cos(t) with amplitude ~ 1.0, whereas BE and Radau5 kill the transient on step 1
err_tz_s1 = float(tz_ring["y"][1, 0] - np.cos(tz_ring["t"][1]))
err_be_s1 = abs(float(be_damp["y"][1, 0] - np.cos(be_damp["t"][1])))
err_ra_s1 = abs(float(ra_damp["y"][1, 0] - np.cos(ra_damp["t"][1])))
assert err_tz_s1 < -0.95 and float(tz_ring["y"][2, 0] - np.cos(tz_ring["t"][2])) > 0.95
assert err_be_s1 < 5e-5 and err_ra_s1 < 5e-5

fig, axes = figure(1, 2)

# Panel (a): Explicit RK interior stability regions vs BDF exterior stability loci
Xg_s, Yg_s = np.meshgrid(np.linspace(-5.5, 1.8, 220), np.linspace(-3.8, 3.8, 220))
Zg_s = Xg_s + 1j * Yg_s
erk_specs = [
    ("euler", COLORS["coral"], "Euler ($p=1$)"),
    ("heun", COLORS["cerulean"], "Heun ($p=2$)"),
    ("rk3", COLORS["plum"], "RK3 ($p=3$)"),
    ("rk4", COLORS["cobalt"], "RK4 ($p=4$)"),
]
for key, col, lbl in erk_specs:
    R_mag = np.abs(ode.stability_function(ode.TABLEAUX[key], Zg_s))
    axes[0].contour(Xg_s, Yg_s, R_mag, levels=[1.0], colors=[col], linewidths=1.5)
    axes[0].plot([], [], "-", color=col, lw=1.5, label=lbl)

bdf_loci = [
    ([1 / 3, -4 / 3, 1.0], [0.0, 0.0, 2 / 3], COLORS["crimson"], "--", "BDF2 (ext.)"),
    ([-2 / 11, 9 / 11, -18 / 11, 1.0], [0.0, 0.0, 0.0, 6 / 11], COLORS["carmine"], "-.", "BDF3 (ext.)"),
    ([3 / 25, -16 / 25, 36 / 25, -48 / 25, 1.0], [0.0, 0.0, 0.0, 0.0, 12 / 25], COLORS["ink"], ":", "BDF4 (ext.)"),
]
for al_c, be_c, col, ls, lbl in bdf_loci:
    z_loc = ode.multistep_stability_boundary(np.array(al_c), np.array(be_c), points=360)
    axes[0].plot(z_loc.real, z_loc.imag, ls=ls, color=col, lw=1.4, label=lbl)

axes[0].axhline(0.0, color=COLORS["muted"], lw=0.6)
axes[0].axvline(0.0, color=COLORS["muted"], lw=0.6)
axes[0].set_xlim(-5.8, 5.8)
axes[0].set_ylim(-3.8, 6.8)
axes[0].set_xlabel("$\\mathrm{Re}(h\\lambda)$ (-)")
axes[0].set_ylabel("$\\mathrm{Im}(h\\lambda)$ (-)")
axes[0].legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, edgecolor=COLORS["muted"], fontsize=6.0, ncol=2, handlelength=1.35, columnspacing=0.75)
panel_label(axes[0], "(a)", "Explicit RK vs BDF stability loci")

# Panel (b): A-stable Trapezoidal ringing vs L-stable Backward Euler & Radau IIA damping
t_fine_c = np.linspace(0.0, 1.0, 250)
axes[1].plot(t_fine_c, np.cos(t_fine_c), "--", color=COLORS["ink"], lw=1.3, label="Slow manifold $\\cos t$")
axes[1].plot(tz_ring["t"], tz_ring["y"][:, 0], "o-", color=COLORS["crimson"], ms=3.8, lw=1.45, label="Trapezoidal ($R(-\\infty) = -1$)")
axes[1].plot(be_damp["t"], be_damp["y"][:, 0], "s-", color=COLORS["cerulean"], ms=4.0, lw=1.55, label="Backward Euler ($R(-\\infty) = 0$)")
axes[1].plot(ra_damp["t"], ra_damp["y"][:, 0], "^:", color=COLORS["cobalt"], ms=3.8, lw=1.6, label="Radau IIA ($R(-\\infty) = 0$)")
axes[1].set_xlim(-0.03, 1.03)
axes[1].set_ylim(-0.65, 2.98)
axes[1].set_xlabel("Time $t$ (s)")
axes[1].set_ylabel("State $y(t)$ (-)")
axes[1].legend(loc="upper center", ncol=2, fontsize=6.3, handlelength=1.35, columnspacing=0.75)
panel_label(axes[1], "(b)", "A-stable ringing vs L-stable damping")

show_figure(fig, "ch13_stability_regions_and_ringing")

# %% [markdown]
# **Figure 13.1.** (a) Complex absolute-stability boundaries $\lvert R(h\lambda)\rvert = 1$ for explicit RK1–RK4 and exterior stability loci for implicit `BDF2`–`BDF4` integrators. (b) Spurious stiff transient ringing of the A-stable trapezoidal rule versus immediate damping by L-stable Backward Euler and Radau IIA.
#
# ### Robertson's Nine-Decade Chemical Kinetics and the Method-of-Lines Heat Equation
#
# Next we integrate Robertson's (1966) stiff autocatalytic system from pure reactant
# $\mathbf{y}(0) = [1, 0, 0]^{\mathsf{T}}$ to $t = 40\text{ s}$ using `ode.bdf(..., order=2)` with
# analytical Jacobian, verifying species concentrations against SciPy's adaptive fifth-order `Radau`
# solver and checking exact linear mass conservation $y_1 + y_2 + y_3 = 1$. Finally, we assemble the
# Method-of-Lines 1-D discrete Laplacian across spatial grids $n_x \in \{12, 25, 50, 100\}$ to verify
# quadratic stiffness growth $\kappa_{\text{stiff}} \propto n_x^2 = \Delta x^{-2}$, and integrate the
# two-frequency initial temperature profile $u_0(x) = \sin(\pi x) + 0.5\sin(20\pi x)$ on $n_x = 50$
# to $t = 0.1\text{ s}$ with `BDF2` at $h = 0.005\text{ s}$ ( $25\times$ beyond the explicit Euler
# stability wall).

# %%
rob_rhs = lambda t, y: np.array(
    [
        -0.04 * y[0] + 1.0e4 * y[1] * y[2],
        0.04 * y[0] - 1.0e4 * y[1] * y[2] - 3.0e7 * (y[1] ** 2),
        3.0e7 * (y[1] ** 2),
    ]
)
rob_jac = lambda t, y: np.array(
    [
        [-0.04, 1.0e4 * y[2], 1.0e4 * y[1]],
        [0.04, -1.0e4 * y[2] - 6.0e7 * y[1], -1.0e4 * y[1]],
        [0.0, 6.0e7 * y[1], 0.0],
    ]
)

sol_rob = ode.bdf(rob_rhs, (0.0, 40.0), [1.0, 0.0, 0.0], 0.01, order=2, jac=rob_jac)
ref_rob = sint.solve_ivp(rob_rhs, (0.0, 40.0), [1.0, 0.0, 0.0], method="Radau", jac=rob_jac, rtol=1e-11, atol=1e-14)

mass_defect = float(np.max(np.abs(np.sum(sol_rob["y"], axis=1) - 1.0)))
rob_end_err = float(np.max(np.abs(sol_rob["y"][-1] - ref_rob.y[:, -1])))
eig_rob40 = np.sort(np.linalg.eigvals(rob_jac(40.0, sol_rob["y"][-1])).real)

assert mass_defect < 1e-12
assert rob_end_err < 1e-4

# Method-of-Lines 1-D heat equation stiffness scaling across spatial meshes
nx_list = [12, 25, 50, 100]
stiff_ratios = []
mol_rows = []
for nx_m in nx_list:
    dx_m = 1.0 / nx_m
    Lap_m = (np.diag(-2.0 * np.ones(nx_m - 1)) + np.diag(np.ones(nx_m - 2), 1) + np.diag(np.ones(nx_m - 2), -1)) / (dx_m**2)
    eigs_m = np.linalg.eigvalsh(Lap_m)
    ratio_m = float(eigs_m.min() / eigs_m.max())
    stiff_ratios.append(ratio_m)
    mol_rows.append((nx_m, dx_m, float(eigs_m.max()), float(eigs_m.min()), ratio_m, 2.0 / abs(float(eigs_m.min()))))

# Verify stiffness ratio quadruples when nx doubles (slope +2 with respect to nx)
assert 3.95 < (stiff_ratios[-1] / stiff_ratios[-2]) < 4.05

# Integrate two-mode heat decay on nx = 50 with BDF2 at h = 0.005 (25x explicit stability ceiling)
nx50 = 50
dx50 = 1.0 / nx50
Lap50 = (np.diag(-2.0 * np.ones(nx50 - 1)) + np.diag(np.ones(nx50 - 2), 1) + np.diag(np.ones(nx50 - 2), -1)) / (dx50**2)
x50 = np.linspace(dx50, 1.0 - dx50, nx50 - 1)
u0_50 = np.sin(np.pi * x50) + 0.5 * np.sin(20.0 * np.pi * x50)
sol_mol = ode.bdf(lambda t, u: Lap50 @ u, (0.0, 0.1), u0_50, 0.005, order=2, jac=lambda t, u: Lap50)
#Exact analytical PDE value at t = 0.1 (where exp(-(20*pi)^2 * 0.1) < 1e-170 has vanished completely)
u_exact_01 = np.exp(-(np.pi**2) * 0.1) * np.sin(np.pi * x50)
mol_err = float(np.max(np.abs(sol_mol["y"][-1] - u_exact_01)))
assert mol_err < 2e-3

table(
    mol_rows,
    ["Grid nx", "Mesh dx", "Slowest eig_1", "Fastest eig_min", "Stiffness ratio", "Explicit Euler dt_max"],
    fmt="%.3g",
)
print(
    f"\nRobertson t=40 s: BDF2 y(40) = {np.round(sol_rob['y'][-1], 6)} vs SciPy Radau {np.round(ref_rob.y[:, -1], 6)}\n"
    f"  Max mass-conservation defect |y1+y2+y3-1| = {mass_defect:.2e}; Jacobian eigs at t=40: {np.round(eig_rob40, 4)}\n"
    f"MOL heat equation (nx=50, BDF2 h=0.005 = 25x explicit limit): max error at t=0.1 s = {mol_err:.2e}"
)

# %% [markdown]
# #### How to Read the Method-of-Lines Stiffness Table
#
# - **Why refining a spatial PDE mesh creates stiffness:** Notice that `Slowest eig_1` stays locked
#   at $-9.87 \approx -\pi^2$ across every grid from $n_x = 12$ to $n_x = 100$ because it represents
#   the physical half-sine cooling mode of the slab. Meanwhile, `Fastest eig_min` explodes from
#   $-566$ to $-39{,}990$ ( $\approx -4 / \Delta x^2$ ), representing unphysical grid-scale sawtooth
#   modes. Consequently, `Stiffness ratio` grows quadratically ( $57.7 \to 253 \to 1010 \to 4050$ ) and
#   `Explicit Euler dt_max` collapses to $5 \times 10^{-5}\text{ s}$ at $n_x = 100$, whereas
#   implicit `BDF2` steps smoothly at $h = 0.005\text{ s}$ ( $100\times$ larger) on every mesh.

# %%
fig, axes = figure(1, 2)

# Panel (a): Robertson's 3-species stiff kinetics on logarithmic time axis
t_rob_pos = ref_rob.t[ref_rob.t > 1e-6]
y_rob_pos = ref_rob.y[:, ref_rob.t > 1e-6]
t_bdf_sub = sol_rob["t"][1::80]
y_bdf_sub = sol_rob["y"][1::80]

axes[0].semilogx(t_rob_pos, y_rob_pos[0], "-", color=COLORS["cobalt"], lw=1.6, label="$y_1$ (Reactant $A$)")
axes[0].semilogx(t_rob_pos, 1e4 * y_rob_pos[1], "-", color=COLORS["crimson"], lw=1.6, label="$10^4 y_2$ (Radical $B$)")
axes[0].semilogx(t_rob_pos, y_rob_pos[2], "-", color=COLORS["cerulean"], lw=1.6, label="$y_3$ (Product $C$)")
axes[0].semilogx(t_bdf_sub, y_bdf_sub[:, 0], "o", color=COLORS["cobalt"], ms=3.2)
axes[0].semilogx(t_bdf_sub, 1e4 * y_bdf_sub[:, 1], "s", color=COLORS["crimson"], ms=3.0, label="BDF2 markers")
axes[0].semilogx(t_bdf_sub, y_bdf_sub[:, 2], "^", color=COLORS["cerulean"], ms=3.2)
axes[0].set_xlim(1e-5, 45.0)
axes[0].set_ylim(-0.04, 1.08)
axes[0].set_xlabel("Reaction time $t$ (s)")
axes[0].set_ylabel("Concentration (-)")
axes[0].legend(loc="center left", fontsize=6.9)
panel_label(axes[0], "(a)", "Robertson stiff chemical kinetics")

# Panel (b): Quadratic MOL stiffness growth with spatial grid refinement nx
axes[1].loglog(nx_list, stiff_ratios, "o-", color=COLORS["cobalt"], lw=1.75, ms=5.0, label="Measured $|\\lambda_{\\min} / \\lambda_{\\max}|$")
axes[1].loglog(nx_list, (4.0 / (np.pi**2)) * np.square(nx_list), "--", color=COLORS["crimson"], lw=1.4, label="Asymptotic $(4/\\pi^2) n_x^2$")
slope_triangle(axes[1], 24.0, 100.0, 2.0, width_decades=0.40, label="slope $+2$", above=False, color=COLORS["cobalt"])
axes[1].set_xlim(9.0, 130.0)
axes[1].set_ylim(30.0, 8e3)
axes[1].set_xlabel("Spatial intervals $n_x = 1 / \\Delta x$ (-)")
axes[1].set_ylabel("Stiffness ratio $|\\lambda_{\\min} / \\lambda_{\\max}|$ (-)")
axes[1].legend(loc="upper left", fontsize=7.4)
panel_label(axes[1], "(b)", "Method-of-lines stiffness scaling")

show_figure(fig, "ch13_robertson_and_mol_heat")

# %% [markdown]
# **Figure 13.2.** (a) Multi-decade species evolution of Robertson's autocatalytic reaction integrated across $t \in [10^{-5}, 40]\text{ s}$ with exact mass conservation. (b) Quadratic growth of method-of-lines parabolic stiffness ratio $\lvert\lambda_{\min}/\lambda_{\max}\rvert \propto n_x^2$ with spatial refinement.
#
# ### How to Read Figures 13.1 and 13.2
#
# - **Figure 13.1(a) — Interior versus exterior stability geometries:** Solid cool-to-warm contours
#   enclose the *bounded* stability islands of explicit Euler, Heun, RK3, and RK4 (stable *inside*
#   each loop, reaching at most $\operatorname{Re} z = -2.785$ ). By contrast, BDF2, BDF3, and BDF4
#   are stable **outside** their dashed/dotted right-half-plane loops — encompassing the entire
#   negative real axis out to $-\infty$ so arbitrarily stiff dissipative modes never blow up.
# - **Figure 13.1(b) — Why A-stability alone permits ringing:** Starting at $y(0) = 2.0$ above the
#   dashed slow manifold $\cos t$ with $z = h\lambda = -10^5$, A-stable `Trapezoidal` bounces
#   violently between $\cos t - 1$ and $\cos t + 1$ at every step because
#   $R_{\text{trap}}(-10^5) \approx -1$. Both L-stable integrators (`Backward Euler` and `Radau IIA`)
#   annihilate the $+1.0$ initial transient on the very first step ( $t = 0.1\text{ s}$ ) and track
#   $\cos t$ smoothly thereafter.
# - **Figure 13.2(a) — Multi-decade kinetics:** Plotting $10^4 y_2$ reveals why Robertson's system is
#   stiff: radical $B$ surges from $0$ to $3.65 \times 10^{-5}$ inside $10^{-3}\text{ s}$ and then
#   rides a quasi-steady algebraic balance while $A$ drains slowly into $C$ over decades of time.
#   `BDF2` markers overlay the adaptive fifth-order SciPy `Radau` reference curves cleanly while
#   preserving $y_1 + y_2 + y_3 = 1$ to $3.18 \times 10^{-13}$.
# - **Figure 13.2(b) — Parabolic PDE stiffness law:** Measured discrete Laplacian eigenvalue ratios sit
#   directly atop the asymptotic $(4 / \pi^2) n_x^2$ line of log-log slope $+2$, illustrating why
#   spatial refinement turns every diffusive PDE into a stiff ODE system.
#
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Practical Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical / Algorithmic Cause | Symptom in Runtime or Solution | Preventive Action / Diagnostic Check |
# | :--- | :--- | :--- | :--- |
# | **Adaptive explicit solver on a stiff system** | Running `dopri45` / `RK45` when $\lvert \lambda_{\min} \rvert T \gg 10^4$ | Hundreds of step rejections; step size chatters at a constant $h \approx 3.3 / \lvert \lambda_{\min} \rvert$ even when $\mathbf{y}(t)$ looks flat | Switch to an implicit stiff solver (`bdf`, `implicit_rk` with `radau5`, or `scipy.integrate.solve_ivp(..., method="Radau"/"BDF")`) |
# | **Functional (Picard) iteration instead of Newton** | Solving $\mathbf{y} _ {n+1} = \mathbf{g}(\mathbf{y} _ {n+1})$ by fixed-point substitution $\mathbf{y}^{(m+1)} = \mathbf{R} + h\beta\mathbf{f}(\mathbf{y}^{(m)})$ | Contraction requires $h\beta \lVert \mathbf{J} \rVert < 1$, restoring the exact same small-step limit as an explicit solver | Always solve implicit stiff equations with Newton's method using $(\mathbf{I} - h\beta\mathbf{J})$ |
# | **Dense finite-difference Jacobian on large MOL PDEs** | Computing an $N \times N$ Jacobian via $N$ dense column perturbations when $N = 10^4$ | $\mathcal{O}(N^3)$ linear algebra dominates runtime | Supply the sparse / banded analytical Jacobian (e.g., tridiagonal Laplacian) to the implicit solver |
# | **BDF5/BDF6 on lightly damped oscillatory modes** | Eigenvalues near the imaginary axis ( $\pm i\omega$ ) fall inside the right-of-imaginary instability wedges of BDF5/6 | Spurious growing oscillations on undamped structural/acoustic modes | Cap BDF order at $k \le 2$ (A-stable) or use A-stable implicit RK (`radau5` / `gauss4`) for coupled stiff-oscillatory problems |
#
# ### Key Takeaways
#
# - **Stiffness is a ratio of timescales, not large derivatives:** Once fast modes settle onto the
#   slow manifold, $\mathbf{y}'(t)$ is small, yet explicit steps remain chained to $\mathcal{O}(1 / \lvert \lambda_{\min} \rvert)$
#   while implicit solvers step at the timescale of the active slow solution.
# - **Explicit stability regions are bounded polynomials; implicit ones are rational:** No explicit
#   RK method can be A-stable, whereas rational denominators $(\mathbf{I} - z\mathbf{A})^{-1}$ allow
#   implicit methods to stay bounded across the entire left half-plane.
# - **L-stability prevents stiff ringing:** Requiring $\lvert R(-\infty) \rvert = 0$ (`backward_euler`,
#   `radau5`, `BDF`) damps unresolved fast transients and PDE discontinuities immediately, avoiding
#   the $(-1)^n$ oscillations of the trapezoidal rule.
# - **Newton linear algebra replaces tiny steps:** Implicit stiff solvers trade thousands of cheap
#   stability-limited explicit steps for a few dozen larger steps costing 1–3 linear solves of
#   $(\mathbf{I} - h\beta\mathbf{J})\Delta\mathbf{y} = -\mathbf{G}$ each.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: You run an adaptive explicit solver (RK45) on a bioreactor model and notice 35 percent of attempted steps are rejected while accepted steps freeze at h = 2.1e-4 s even during a quasi-steady plateau. What is happening?</strong></summary>
#
# The system is **stiff**. During the plateau, solution curvature is tiny, so the PI controller
# repeatedly attempts to grow $h$; each time $h \lvert \lambda_{\min} \rvert$ crosses the explicit
# stability boundary ( $\approx 3.3$ for Dormand-Prince), the fast decaying eigenmode amplifies inside
# the stages, triggers $E_n > 1$ step rejection, and forces $h$ right back below the stability wall.
# Switching to an implicit BDF or Radau solver removes the stability ceiling immediately.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: Why can we not save matrix factorisations in an implicit stiff solver by replacing Newton's method with simple fixed-point iteration y⁽ᵐ⁺¹⁾ = rhs + h β f(y⁽ᵐ⁾)?</strong></summary>
#
# By the Banach contraction theorem, fixed-point iteration on $\mathbf{y} = \mathbf{rhs} + h\beta\mathbf{f}(\mathbf{y})$
# converges only when the Lipschitz spectral radius satisfies $h\beta \rho(\mathbf{J}) < 1$ — i.e.,
# $h < 1 / (\beta \lvert \lambda_{\min} \rvert)$, which re-imposes the tiny explicit step limit and
# defeats the entire purpose of using an implicit formula. Newton's method subtracts $h\beta\mathbf{J}$
# inside $(\mathbf{I} - h\beta\mathbf{J})^{-1}$, converging rapidly for arbitrarily large
# $h\lvert\lambda_{\min}\rvert \gg 1$.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: If you refine a 1-D Method-of-Lines diffusion mesh by a factor of 3 (making dx three times smaller), how does the maximum stable explicit time step change?</strong></summary>
#
# It shrinks by a factor of $3^2 = 9$. Because the fastest discrete second-derivative eigenvalue
# scales as $\lambda_{\min} \approx -4\kappa / \Delta x^2$, shrinking $\Delta x \to \Delta x / 3$
# multiplies $\lvert \lambda_{\min} \rvert$ nine-fold, tightening the explicit stability limit
# $\Delta t_{\max} \propto \Delta x^2$ nine-fold (requiring $3 \times 9 = 27$ times more space-time
# grid updates in 1-D).
# </details>
#
# ## 6. Exercises and References
#
# Complete worked solutions with verification assertions and diagnostic plots are available in
# [Worked Solutions](../solutions/13_solutions.ipynb).
#
# 1. **[Verify] Stiff Van der Pol relaxation oscillator — explicit versus adaptive and fixed-step BDF:**
#    Write the Van der Pol oscillator $y_1'' - \mu(1 - y_1^2)y_1' + y_1 = 0$ at $\mu = 100$ as a
#    2-component first-order system from $\mathbf{y}(0) = [2, 0]^{\mathsf{T}}$ over two asymptotic
#    relaxation periods $T_{\text{end}} = 2(3 - 2\ln 2)\mu \approx 322.74\text{ s}$, supplying its
#    exact $2 \times 2$ analytical Jacobian. Compare step counts across (i) explicit adaptive
#    `ode.dopri45` (`rtol = 1e-6, atol = 1e-8`), (ii) variable-step/order implicit SciPy
#    `solve_ivp(..., method="BDF")`, and (iii) fixed-step `ode.bdf(..., h=0.02, order=2)`. Verify
#    that variable-step BDF requires over $10\times$ fewer steps than explicit Dormand-Prince, and
#    explain why fixed-step BDF2 suffers noticeable jump-timing phase drift despite remaining stable.
# 2. **[Diagnose] Trapezoidal ringing versus BDF2 damping on discontinuous Method-of-Lines heat data:**
#    Discretise $u_t = u_{xx}$ on $(0, 1)$ with $n_x = 50$ intervals ( $\Delta x = 0.02$, homogeneous
#    Dirichlet boundaries) starting from the discontinuous hot-band profile
#    $u_0(x) = 1$ for $0.4 < x < 0.6$ and $0$ elsewhere. Integrate to $t = 0.2$ at macro-step
#    $h = 0.02$ ( $h\lvert\lambda_{\min}\rvert \approx 200$ ) using both `ode.trapezoidal` and
#    `ode.bdf(..., order=2)`. Count local spatial extrema across the first five steps and measure the
#    minimum nodal temperature, verifying quantitatively that BDF2 remains non-negative and unimodal
#    after three steps whereas Trapezoidal produces unphysical negative temperatures ( $< -0.15$ ) due to
#    $R_{\text{trap}}(-200) \approx -0.980$.
# 3. **[Extend] Standalone fixed-step BDF2 Newton solver on Robertson's chemical kinetics:**
#    Implement a standalone fixed-step BDF2 solver in pure NumPy with zero calls to `engnumeric`,
#    starting step 1 with backward Euler Newton iteration and solving
#    $\mathbf{y} _ {n+1} - \frac{4}{3}\mathbf{y} _ n + \frac{1}{3}\mathbf{y} _ {n-1} - \frac{2}{3}h\mathbf{f}(\mathbf{y} _ {n+1}) = \mathbf{0}$
#    by analytical-Jacobian Newton iteration for $4{,}000$ steps of $h = 0.01\text{ s}$ up to
#    $t = 40\text{ s}$ on Robertson's kinetics. Verify exact linear mass conservation
#    $\lvert y_1 + y_2 + y_3 - 1 \rvert < 10^{-12}$ at every step and agreement within $10^{-4}$
#    against SciPy's high-order `Radau` reference at $t = 40\text{ s}$.
#
# ### References
#
# - Curtiss, C. F., & Hirschfelder, J. O. (1952). Integration of stiff equations. *Proceedings of the
#   National Academy of Sciences*, 38(3), 235–243.
# - Dahlquist, G. (1963). A special stability problem for linear multistep methods. *BIT Numerical
#   Mathematics*, 3(1), 27–43.
# - Hairer, E., & Wanner, G. (1996). *Solving Ordinary Differential Equations II: Stiff and
#   Differential-Algebraic Problems* (2nd ed.). Springer.
# - Robertson, H. H. (1966). The solution of a set of reaction rate equations. In J. Walsh (Ed.),
#   *Numerical Analysis: An Introduction* (pp. 178–182). Academic Press.
