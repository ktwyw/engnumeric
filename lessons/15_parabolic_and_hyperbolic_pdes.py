# %% [markdown]
# # 15 · Parabolic and Hyperbolic PDEs: Diffusion, Waves, and Shocks
#
# Partial differential equations governing time-dependent transport split into two fundamentally
# different physical worlds. **Parabolic** diffusion equations ( $u_t = \kappa u_{xx}$ ) smooth sharp
# gradients instantaneously and propagate thermal or chemical disturbances with infinite speed of
# influence, making fine spatial grids stiff in time. **Hyperbolic** advection and wave equations
# ( $u_t + a u_x = 0$, $u_{tt} = c^2 u_{xx}$, and nonlinear conservation laws $u_t + \partial_x f(u) = 0$ )
# transport information along finite-speed characteristics without physical damping, and nonlinear
# wave steepening can form discontinuous shocks in finite time. Discretising both classes reliably
# requires von Neumann Fourier stability analysis, modified-equation error diagnosis, nonlinear
# total-variation-diminishing (TVD) flux limiters, and conservative finite-volume Riemann fluxes.
#
# **Prerequisites:** Tridiagonal solvers (Chapter 04), Fourier modes (Chapter 09), and stiff time
# integration ( $A$ stability versus $L$ stability, Chapter 13).
#
# **Estimated time:** 90 min.

# %%
from engnumeric import pde

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Perform von Neumann Fourier stability analysis** on the 1D heat-equation $\theta$ family,
#    derive the explicit FTCS stability barrier $r = \kappa\Delta t / \Delta x^2 \le 1/2$, and
#    explain why Crank-Nicolson ( $A$ stable but not $L$ stable) produces persistent high-wavenumber
#    sawtooth oscillations on non-smooth initial data when $r \gg 1$.
# 2. **Quantify numerical dissipation and dispersion** in linear advection via modified equations,
#    interpret Godunov's linear monotonicity barrier, and apply nonlinear TVD flux limiters
#    (`minmod`, `van-leer`, `mc`, `superbee`) to transport sharp fronts without spurious ringing.
# 3. **Enforce the Courant-Friedrichs-Lewy (CFL) domain-of-dependence condition** on hyperbolic
#    wave and advection solvers, and capture Rankine-Hugoniot shock formation in the inviscid
#    Burgers equation conservatively via Godunov's exact Riemann solver.
# 4. **Combine flux-limited advection with diffusive operator splitting** to forecast downstream
#    contaminant plume transport and dilution in a $10\text{ km}$ river reach.
#
# ### Engineering Context
#
# - **Thermal quenching and transient conduction:** Step changes in surface or band temperature
#   excite grid-scale Fourier modes. Choosing a time integrator that is stable yet lacks high-mode
#   damping predicts unphysical sub-ambient temperatures during early transient startup.
# - **Environmental river-spill forecasting:** When an accidental chemical release enters a river,
#   water-intake operators downstream need accurate arrival times and peak concentrations. Excess
#   numerical diffusion from a first-order upwind grid artificially flattens the predicted peak and
#   understates toxicity risk.
# - **Compressible gas dynamics and hydraulic surges:** Pressure waves in ducts and open-channel
#   bores steepen into shocks whose propagation speed depends strictly on integral conservation of
#   mass and momentum across the discontinuity.
#
# ## 2. Physical Principles and Mathematical Formulation
#
# ### The Parabolic $\theta$ Method and von Neumann Amplification Factors
#
# On a uniform grid $x_j = j\Delta x$ ( $j = 0, \dots, n_x$ ) and time levels $t_n = n\Delta t$, the
# weighted $\theta$ family discretises the 1D heat equation $u_t = \kappa u_{xx}$ ( $\kappa > 0$ ) by
# blending explicit ( $\theta = 0$, FTCS), Crank-Nicolson ( $\theta = 1/2$ ), and fully implicit Euler
# ( $\theta = 1$ ) spatial Laplacians with Fourier mesh ratio $r = \kappa\Delta t / \Delta x^2$:
#
# $$
# u_j^{n+1} - u_j^n = r\Bigl[(1 - \theta)(u_{j+1}^n - 2u_j^n + u_{j-1}^n) + \theta(u_{j+1}^{n+1} - 2u_j^{n+1} + u_{j-1}^{n+1})\Bigr] \tag{15.1}
# $$
#
# Each time step solves one tridiagonal system of size $n_x - 1$ in $O(n_x)$ work. Substituting a
# single discrete Fourier harmonic $u_j^n = g(\xi)^n e^{i j \xi}$ with dimensionless phase angle
# $\xi = k\Delta x \in [0, \pi]$ and using $e^{i\xi} - 2 + e^{-i\xi} = -4\sin^2(\xi / 2)$ yields the
# **von Neumann amplification factor**:
#
# $$
# g_\theta(\xi) = \frac{1 - 4(1 - \theta) r \sin^2(\xi / 2)}{1 + 4\theta r \sin^2(\xi / 2)} \tag{15.2}
# $$
#
# Stability requires $\lvert g_\theta(\xi) \rvert \le 1$ for every resolvable grid mode
# $\xi \in [0, \pi]$. Because $\sin^2(\xi / 2)$ attains its maximum $1$ at the grid Nyquist sawtooth
# mode $\xi = \pi$ ( $e^{i j \pi} = (-1)^j$ ):
#
# - **Explicit FTCS** ( $\theta = 0$ ): $g_0(\pi) = 1 - 4r$, so $-1 \le 1 - 4r \le 1$ forces the
#   severe parabolic step restriction $r \le 1/2$, or $\Delta t \le \Delta x^2 / (2\kappa)$.
# - **Implicit Euler** ( $\theta = 1$ ): $g_1(\xi) = 1 / (1 + 4r\sin^2(\xi/2)) \in (0, 1]$, which is
#   unconditionally stable and strongly damps sawtooth modes ( $g_1(\pi) \to 0$ as $r \to \infty$,
#   $L$ stable) at the price of $O(\Delta t)$ temporal accuracy.
# - **Crank-Nicolson** ( $\theta = 1/2$ ): $g_{1/2}(\xi) = (1 - 2r\sin^2(\xi/2))/(1 + 2r\sin^2(\xi/2))$
#   achieves $O(\Delta t^2 + \Delta x^2)$ accuracy and $\lvert g_{1/2} \rvert \le 1$ for all $r > 0$,
#   but as $r \to \infty$, $g_{1/2}(\pi) \to -1$: unresolved jumps flip sign at every step without
#   decaying.
#
# ### Linear Advection, Modified Equations, and Nonlinear TVD Flux Limiters
#
# For constant-speed advection $u_t + a u_x = 0$ ( $a > 0$ ) with Courant number
# $\nu = a\Delta t / \Delta x$, the first-order upwind update
# $u_j^{n+1} = u_j^n - \nu(u_j^n - u_{j-1}^n)$ is stable and monotone for $0 \le \nu \le 1$
# ( $\lvert g_{\text{up}}(\xi) \rvert^2 = 1 - 4\nu(1 - \nu)\sin^2(\xi/2) \le 1$ ). Expanding $u_j^{n+1}$
# and $u_{j-1}^n$ in Taylor series and replacing $u_{tt}$ via $u_{tt} = a^2 u_{xx}$ reveals the
# **modified PDE** actually solved to second order by the upwind grid:
#
# $$
# u_t + a u_x = D_{\text{num}} u_{xx} + O(\Delta x^2), \qquad D_{\text{num}} = \frac{1}{2} a \Delta x (1 - \nu) \tag{15.3}
# $$
#
# Upwind smears sharp fronts with artificial diffusivity $D_{\text{num}}$. Conversely, the
# second-order Lax-Wendroff scheme cancels $D_{\text{num}}$ completely, leaving a dispersive third
# derivative $-\frac{1}{6}a\Delta x^2(1 - \nu^2) u_{xxx}$ that trails spurious oscillations behind
# every step. **Godunov's theorem (1959)** proves that *no linear scheme of order greater than one
# preserves monotonicity*. High-resolution finite-volume methods bypass Godunov's linear barrier by
# writing a nonlinear numerical interface flux at cell face $x_{j+1/2}$:
#
# $$
# F_{j+1/2} = a u_j + \frac{1}{2} a (1 - \nu)\phi(r_j)(u_{j+1} - u_j), \qquad r_j = \frac{u_j - u_{j-1}}{u_{j+1} - u_j} \tag{15.4}
# $$
#
# Setting $\phi \equiv 0$ recovers upwind; $\phi \equiv 1$ recovers Lax-Wendroff. Sweby's TVD flux
# limiters—such as `minmod` $\phi(r) = \max(0, \min(1, r))$, `van-leer`
# $\phi(r) = (r + \lvert r \rvert)/(1 + \lvert r \rvert)$, `mc`, and `superbee`—enforce
# $\phi(1) = 1$ in smooth regions (second-order accuracy) while dropping $\phi(r) = 0$ at local
# extrema ( $r \le 0$ ), guaranteeing non-increasing total variation
# $\operatorname{TV}(u^{n+1}) \le \operatorname{TV}(u^n)$ where
# $\operatorname{TV}(u) = \sum_j \lvert u_{j+1} - u_j \rvert$.
#
# ### Wave CFL Limit and Conservative Godunov Riemann Flux for Burgers Shocks
#
# For the 1D wave equation $u_{tt} = c^2 u_{xx}$, the centred leapfrog stencil
# $u_j^{n+1} = 2u_j^n - u_j^{n-1} + \nu_w^2(u_{j+1}^n - 2u_j^n + u_{j-1}^n)$ is stable if and only if
# the wave Courant number satisfies $\nu_w = c\Delta t / \Delta x \le 1$ (Courant, Friedrichs, and
# Lewy, 1928), ensuring the numerical stencil encloses the physical characteristic cone
# $x \pm c\Delta t$.
#
# For a nonlinear conservation law $u_t + \partial_x f(u) = 0$ such as the inviscid Burgers equation with
# convex flux $f(u) = u^2 / 2$, characteristics carry speed $f'(u) = u$. Smooth compressive slopes
# ( $u_0'(x) < 0$ ) steepen until characteristics cross at the breaking time
# $t_b = 1 / \max_x(-u_0'(x))$, forming a shock discontinuity that travels at the
# **Rankine-Hugoniot jump speed**:
#
# $$
# s = \frac{f(u_L) - f(u_R)}{u_L - u_R} = \frac{1}{2}(u_L + u_R) \tag{15.5}
# $$
#
# Updating cell averages in strict conservation form
# $u_j^{n+1} = u_j^n - \frac{\Delta t}{\Delta x}(F_{j+1/2} - F_{j-1/2})$ telescopes interior fluxes
# so $\sum_j u_j^n \Delta x$ is conserved to machine rounding, and **Godunov's exact Riemann flux**
# evaluates $f(u)$ at the entropy-satisfying state straddling face $x_{j+1/2}$ (shock when
# $u_L > u_R$; rarefaction fan with sonic point $u = 0$ when $u_L \le u_R$ ).
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $\kappa, D_m, D_{\text{num}}$ | Thermal/mass diffusivity, river dispersion, and upwind numerical diffusion | $\text{m}^2\text{/s}$ |
# | $r = \kappa\Delta t / \Delta x^2$ | Dimensionless parabolic diffusion Fourier number | Dimensionless ( $r \le 1/2$ for FTCS) |
# | $\nu = a\Delta t / \Delta x, \nu_w = c\Delta t / \Delta x$ | Dimensionless hyperbolic advection and acoustic Courant numbers | Dimensionless ( $\nu, \nu_w \le 1$ ) |
# | $g(\xi), \xi = k\Delta x$ | von Neumann complex amplification factor at grid phase angle $\xi$ | $\mathbb{C}$, $\xi \in [0, \pi]$ |
# | $r_j, \phi(r_j)$ | Consecutive gradient smoothness ratio and Sweby TVD flux limiter | Dimensionless |
# | $\operatorname{TV}(u)$ | Periodic discrete total variation $\sum_j \lvert u_{j+1} - u_j \rvert$ | Solution units |
#
# ### Worked Arithmetic Example
#
# Verify two reference quantities by hand before running simulations:
#
# 1. **Nyquist sawtooth amplification in the heat equation** ( $\xi = \pi$, $\sin^2(\pi/2) = 1$ ):
#    - Explicit FTCS ( $\theta = 0$ ) at $r = 0.40$: $g_0(\pi) = 1 - 4(0.40) = -0.60$ (damped).
#      Stepping just past $1/2$ to $r = 0.55$: $g_0(\pi) = 1 - 4(0.55) = -1.20$; over $50$ steps,
#      round-off at $\xi = \pi$ amplifies by $1.20^{50} \approx 9{,}100$.
#    - Implicit Euler ( $\theta = 1$ ) versus Crank-Nicolson ( $\theta = 1/2$ ) at large step $r = 16$:
#      $g_1(\pi) = 1 / (1 + 64) = +0.01538$ (98.5 % damped in a single step), whereas
#      $g_{1/2}(\pi) = (1 - 32)/(1 + 32) = -31 / 33 \approx -0.9394$ (retains 93.9 % of its sawtooth
#      amplitude while flipping sign every step).
# 2. **Upwind artificial dispersion in a 10 km river reach:**
#    With flow speed $U = 0.5\text{ m/s}$, $n_r = 1{,}000$ cells ( $\Delta x = 10\text{ m}$ ), and
#    $\Delta t = 2.0\text{ s}$ ( $\nu = 0.5 \times 2.0 / 10 = 0.10$ ), equation (15.3) predicts an
#    artificial numerical diffusivity $D_{\text{num}} = \frac{1}{2}(0.5)(10)(1 - 0.10) = 2.25\text{ m}^2\text{/s}$ — over
#    $11\text{ \%}$ of a typical physical river dispersion coefficient $D_m = 20\text{ m}^2\text{/s}$.

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# Below we implement one periodic finite-volume TVD advection step from scratch in pure NumPy using
# equation (15.4) for both `minmod` and `van-leer` limiters, guarding cleanly against zero
# denominators on flat plateaus, and verify exact machine-precision agreement with `pde.advect`.

# %%
def scratch_tvd_advect(u0: np.ndarray, a: float, dx: float, dt: float, nt: int, limiter: str = "van-leer") -> np.ndarray:
    """Pure-NumPy periodic finite-volume TVD advection u_t + a u_x = 0 (a > 0)."""
    nu = a * dt / dx
    assert 0.0 <= nu <= 1.0, "TVD CFL stability requires 0 <= a * dt / dx <= 1"
    u = np.asarray(u0, dtype=float).copy()
    for _ in range(nt):
        u_next_cell = np.roll(u, -1)
        u_prev_cell = np.roll(u, 1)
        du_fwd = u_next_cell - u
        du_bwd = u - u_prev_cell
        safe_den = np.where(du_fwd != 0.0, du_fwd, 1.0)
        r_ratio = np.where(du_fwd != 0.0, du_bwd / safe_den, 0.0)
        if limiter == "minmod":
            phi = np.maximum(0.0, np.minimum(1.0, r_ratio))
        elif limiter == "van-leer":
            phi = (r_ratio + np.abs(r_ratio)) / (1.0 + np.abs(r_ratio))
        else:
            raise ValueError(f"Unsupported limiter: {limiter}")
        flux = a * u + 0.5 * a * (1.0 - nu) * phi * du_fwd
        u = u - (dt / dx) * (flux - np.roll(flux, 1))
    return u


n_test = 200
x_test = (np.arange(n_test) + 0.5) / n_test
u0_comp = np.where((x_test > 0.10) & (x_test < 0.30), 1.0, 0.0) + np.exp(-(((x_test - 0.65) / 0.05) ** 2))

u_vl_scratch = scratch_tvd_advect(u0_comp, a=1.0, dx=1.0 / n_test, dt=0.5 / n_test, nt=400, limiter="van-leer")
u_vl_lib = pde.advect(u0_comp, 1.0, 1.0 / n_test, 0.5 / n_test, 400, "van-leer")
u_mm_scratch = scratch_tvd_advect(u0_comp, a=1.0, dx=1.0 / n_test, dt=0.5 / n_test, nt=400, limiter="minmod")
u_mm_lib = pde.advect(u0_comp, 1.0, 1.0 / n_test, 0.5 / n_test, 400, "minmod")

assert np.allclose(u_vl_scratch, u_vl_lib, rtol=1e-14, atol=1e-14)
assert np.allclose(u_mm_scratch, u_mm_lib, rtol=1e-14, atol=1e-14)
assert pde.total_variation(u_vl_scratch) <= pde.total_variation(u0_comp) + 1e-12
print(
    f"Max |scratch - pde.advect| after 400 steps: van-leer = {np.max(np.abs(u_vl_scratch - u_vl_lib)):.2e}, "
    f"minmod = {np.max(np.abs(u_mm_scratch - u_mm_lib)):.2e}.\n"
    f"Total variation: initial = {pde.total_variation(u0_comp):.4f} -> van-leer after 1 period = {pde.total_variation(u_vl_scratch):.4f}."
)

# %% [markdown]
# > **Numerical Watch-Outs:**
# > - **Non-conservative nonlinear stencils move shocks at the wrong physical speed:**
# >   For smooth solutions, $u_t + \partial_x(u^2 / 2) = 0$ and $u_t + u u_x = 0$ are algebraically
# >   identical. Once a shock forms, however, discretising $u_j(u_j - u_{j-1})/\Delta x$ fails to
# >   telescope across the jump, stalling the shock behind the true Rankine-Hugoniot speed
# >   $s = \frac{1}{2}(u_L + u_R)$ (Hou and Le Floch, 1994). Always discretise nonlinear hyperbolic
# >   laws in flux-difference conservation form $(F_{j+1/2} - F_{j-1/2}) / \Delta x$.
# > - **Crank-Nicolson ringing on step initial or boundary data:**
# >   Unconditional von Neumann stability ( $\lvert g \rvert \le 1$ ) only prevents exponential blow-up;
# >   it does *not* prevent sign-flipping oscillations when $g(\pi) \approx -1$. Whenever initial data
# >   contain jumps or kinks and $r > 1$, damp the initial Nyquist modes with two backward-Euler
# >   half-steps (Rannacher startup, Exercise 2) or use $L$ stable BDF2.
# > - **Hidden upwind diffusion corrupting physical parameter fits:**
# >   Because $D_{\text{num}} = \frac{1}{2}a\Delta x(1 - \nu)$ scales linearly with $\Delta x$,
# >   calibrating a transport model on a coarse upwind grid absorbs $D_{\text{num}}$ directly into the
# >   inferred physical diffusivity $D_m$.
#
# ## 4. Library Workflow and Publication Visuals
#
# ### Heat-Equation Stability Thresholds and Flux-Limited Periodic Advection
#
# We first test `pde.heat_1d` and `pde.amplification` on a discontinuous unit hot band
# $u_0(x) = \chi_{(0.4, 0.6)}(x)$ up to $T = 0.02$ on $n_x = 40$ intervals across four
# configurations: stable FTCS ( $r = 0.40$ ), unstable FTCS just past the $1/2$ threshold
# ( $r = 0.533$ ), $L$ stable implicit Euler ( $r = 32$ ), and oscillatory Crank-Nicolson ( $r = 32$ ).
# Next, we advect our composite square-wave + Gaussian packet over one full periodic revolution
# ( $\nu = 0.5$, $400$ steps) across all six `pde.advect` schemes.

# %%
u0_band = lambda x: np.where((x > 0.4) & (x < 0.6), 1.0, 0.0)  # noqa: E731
heat_ftcs_ok = pde.heat_1d(u0_band, 1.0, 1.0, 0.02, 40, 80, theta=0.0)
heat_ftcs_bad = pde.heat_1d(u0_band, 1.0, 1.0, 0.02, 40, 60, theta=0.0)
heat_imp = pde.heat_1d(u0_band, 1.0, 1.0, 0.02, 40, 1, theta=1.0)
heat_cn_osc = pde.heat_1d(u0_band, 1.0, 1.0, 0.02, 40, 1, theta=0.5)

xi_grid = np.linspace(0.0, np.pi, 201)
assert float(np.max(np.abs(pde.amplification("ftcs", r=0.40, theta=xi_grid)))) <= 1.0
assert float(np.max(np.abs(pde.amplification("ftcs", r=0.5333, theta=xi_grid)))) > 1.10
assert float(np.max(np.abs(heat_ftcs_bad["u"]))) > 5.0
assert float(np.min(heat_cn_osc["u"])) < -0.05 and float(np.min(heat_imp["u"])) >= -1e-15

tv_init = pde.total_variation(u0_comp)
adv_schemes = ("upwind", "lax-wendroff", "minmod", "van-leer", "mc", "superbee")
adv_results = {}
adv_rows = []
for sch in adv_schemes:
    u_end = pde.advect(u0_comp, 1.0, 1.0 / n_test, 0.5 / n_test, 400, sch)
    adv_results[sch] = u_end
    tv_end = pde.total_variation(u_end)
    l1_err = float(np.mean(np.abs(u_end - u0_comp)))
    adv_rows.append((sch, tv_init, tv_end, l1_err, float(u_end.min()), float(u_end.max())))

assert adv_results["lax-wendroff"].min() < -0.08
for tvd_name in ("minmod", "van-leer", "mc", "superbee"):
    assert pde.total_variation(adv_results[tvd_name]) <= tv_init + 1e-12

table(
    adv_rows,
    ["Scheme", "Initial TV", "Final TV (1 period)", "L1 error", "Min u", "Max u"],
    fmt="%.4f",
)

# %% [markdown]
# #### How to Read the Advection Scheme Comparison Table
#
# - **Linear dilemma (`upwind` vs `lax-wendroff`):** Initial total variation equals `3.9950` (`2.0`
#   from the unit square pulse plus `1.9950` from the discrete Gaussian). `upwind` stays strictly positive
#   (`Min u = 0.0001`) yet diffusive damping collapses `Final TV` to `3.0539` (`L1 error = 0.1258`).
#   `lax-wendroff` cuts `L1 error` in half (`0.0608`) but violates monotonicity (`Min u = -0.2313`,
#   `Final TV = 5.8307`).
# - **Nonlinear TVD hierarchy** (`minmod` $\to$ `van-leer` $\to$ `mc` $\to$ `superbee`): Every TVD
#   limiter obeys `Final TV <= 3.9950` and `Min u >= 0.0000` while progressively sharpening fronts:
#   `superbee` achieves the lowest `L1 error = 0.0132` (`9.5` times sharper than `upwind`), while
#   `van-leer` (`0.0234`) and `mc` (`0.0187`, versus `minmod` `0.0399`) avoid over-steepening smooth Gaussian peaks.

# %%
fig, axes = figure(1, 2)

# Panel (a): Heat equation at T = 0.02 showing CN high-mode sawtooth oscillation vs FTCS & Implicit
axes[0].plot(heat_ftcs_ok["x"], u0_band(heat_ftcs_ok["x"]), ":", color=COLORS["muted"], lw=1.2, label="Initial hot band ($t = 0$)")
axes[0].plot(heat_ftcs_ok["x"], heat_ftcs_ok["u"], "-", color=COLORS["cobalt"], lw=1.9, label="FTCS ($r = 0.40$, exact ref.)")
axes[0].plot(heat_imp["x"], heat_imp["u"], "--", color=COLORS["plum"], lw=1.6, label="Implicit Euler ($r = 32$, $L$-stable)")
axes[0].plot(heat_cn_osc["x"], heat_cn_osc["u"], "o-", color=COLORS["crimson"], lw=1.3, ms=3.3, label="Crank-Nicolson ($r = 32$, ringing)")
axes[0].set_xlabel("Spatial coordinate $x$ (-)")
axes[0].set_ylabel("Temperature $u(x, T)$ (-)")
axes[0].set_xlim(0.0, 1.0)
axes[0].set_ylim(-0.18, 1.48)
axes[0].legend(loc="upper right", fontsize=7.0)
panel_label(axes[0], "(a)", "Heat equation: A- vs L-stability")

# Panel (b): Periodic advection of square + Gaussian wave after 1 revolution
axes[1].plot(x_test, u0_comp, "--", color=COLORS["ink"], lw=1.3, label="Exact after 1 period")
axes[1].plot(x_test, adv_results["upwind"], "-", color=COLORS["cerulean"], lw=1.5, label="Upwind (diffusive)")
axes[1].plot(x_test, adv_results["lax-wendroff"], "-", color=COLORS["coral"], lw=1.4, label="Lax-Wendroff (dispersive)")
axes[1].plot(x_test, adv_results["van-leer"], "-", color=COLORS["cobalt"], lw=1.8, label="van Leer TVD (monotone)")
axes[1].set_xlabel("Periodic coordinate $x$ (-)")
axes[1].set_ylabel("Advected scalar $u(x, 1)$ (-)")
axes[1].set_xlim(0.0, 1.0)
axes[1].set_ylim(-0.28, 1.82)
axes[1].legend(loc="upper center", fontsize=6.6, ncol=2, handlelength=1.45, columnspacing=0.85)
panel_label(axes[1], "(b)", "Advection: dissipation vs TVD")

show_figure(fig, "ch15_heat_stability_and_advection_tvd")

# %% [markdown]
# **Figure 15.1.** (a) One-dimensional heat-equation profiles at $T = 0.02$ comparing fine-step explicit FTCS ( $r = 0.40$ ), L-stable Implicit Euler ( $r = 32$ ), and oscillatory Crank–Nicolson ( $r = 32$ ) on step initial data. (b) Periodic advection of a composite square-pulse and Gaussian profile showing upwind smearing, Lax–Wendroff dispersion, and monotone van Leer TVD limiting.
#
# ### Wave CFL Limit, Burgers Shock Formation, and a 10 km River Pollutant Spill
#
# We now verify three hyperbolic and advection-diffusion benchmarks:
#
# 1. **1D wave equation CFL threshold (`pde.wave_1d`):** A Gaussian pluck released from rest on
#    $[0, 1]$ with $c = 1$ returns to its initial shape after period $T = 2.0$. At $\nu_w = 1.00$
#    and $0.80$ the wave stays bounded; at $\nu_w = 1.05 > 1$ the CFL cone is violated and the
#    amplitude explodes past $10^5$.
# 2. **Inviscid Burgers shock formation (`pde.burgers`):** From $u_0(x) = 0.5 + \sin(2\pi x)$, the
#    compressive slope steepens into a vertical shock at $t_b = 1/(2\pi) \approx 0.1592$ and
#    translates rightward at the mean Rankine-Hugoniot speed $s = 0.50$ while conserving
#    $\int_0^1 u dx = 0.500000000000$ to machine precision.
# 3. **Operator-split 10 km river contaminant spill:** A spill $c_0(x) = \exp(-((x - x_0)/w_0)^2)$
#    at $x_0 = 1{,}000\text{ m}$ ( $w_0 = 100\text{ m}$ ) is carried at $U = 0.5\text{ m/s}$ and
#    spread by longitudinal dispersion $D_m = 20\text{ m}^2\text{/s}$ over $3\text{ h}$
#    ( $10{,}800\text{ s}$ ). Its exact unbounded solution is the translating, spreading Gaussian:
#
# $$
# c_{\text{exact}}(x, t) = \frac{w_0}{\sqrt{w_0^2 + 4 D_m t}} \exp\left(-\frac{(x - x_0 - U t)^2}{w_0^2 + 4 D_m t}\right)
# $$

# %%
# 1. Wave equation CFL check over one full reflection period T = 2.0
u0_wave = lambda x: np.exp(-200.0 * (x - 0.30) ** 2)  # noqa: E731
v0_wave = lambda x: 0.0 * x  # noqa: E731
w_cfl_100 = pde.wave_1d(u0_wave, v0_wave, 1.0, 1.0, 2.0, 50, 100)
w_cfl_080 = pde.wave_1d(u0_wave, v0_wave, 1.0, 1.0, 2.0, 50, 125)
w_cfl_105 = pde.wave_1d(u0_wave, v0_wave, 1.0, 1.0, 2.0, 50, 95)

assert np.max(np.abs(w_cfl_100["u"][1:-1] - u0_wave(w_cfl_100["x"][1:-1]))) < 1e-7
assert np.max(np.abs(w_cfl_080["u"])) < 1.05
assert np.max(np.abs(w_cfl_105["u"])) > 1e4

# 2. Inviscid Burgers shock steepening and Rankine-Hugoniot conservation
n_burg = 400
x_burg = (np.arange(n_burg) + 0.5) / n_burg
u0_burg = 0.5 + np.sin(2.0 * np.pi * x_burg)
dt_burg = 0.4 / n_burg
burg_snaps = {}
for t_snap in (0.0, 0.10, 0.20, 0.40):
    n_st = int(round(t_snap / dt_burg))
    burg_snaps[t_snap] = pde.burgers(u0_burg, 1.0 / n_burg, dt_burg, n_st) if n_st > 0 else u0_burg.copy()

mass_burg_0 = float(np.mean(u0_burg))
mass_burg_end = float(np.mean(burg_snaps[0.40]))
assert abs(mass_burg_end - mass_burg_0) < 1e-13

# 3. 10 km river pollutant spill over 3 hours (operator splitting: van-Leer advection + explicit diffusion)
L_riv, U_riv, D_riv = 10_000.0, 0.5, 20.0
n_riv = 1000
dx_riv = L_riv / n_riv
x_riv = (np.arange(n_riv) + 0.5) * dx_riv
x0_sp, w0_sp = 1000.0, 100.0
c0_riv = np.exp(-(((x_riv - x0_sp) / w0_sp) ** 2))

dt_riv = 1.8  # nu = 0.09 <= 1, r = 20 * 1.8 / 100 = 0.36 <= 0.5 (exact integer 6000 steps for 3 h)
nt_3h = int(round(3.0 * 3600.0 / dt_riv))
c_riv = c0_riv.copy()
c_1p5h = None
for step_idx in range(1, nt_3h + 1):
    c_riv = pde.advect(c_riv, U_riv, dx_riv, dt_riv, 1, "van-leer")
    c_riv[1:-1] += (D_riv * dt_riv / dx_riv**2) * (c_riv[2:] - 2.0 * c_riv[1:-1] + c_riv[:-2])
    if step_idx == nt_3h // 2:
        c_1p5h = c_riv.copy()


def exact_river_plume(x_arr: np.ndarray, t_sec: float) -> np.ndarray:
    w_t = np.sqrt(w0_sp**2 + 4.0 * D_riv * t_sec)
    return (w0_sp / w_t) * np.exp(-(((x_arr - x0_sp - U_riv * t_sec) / w_t) ** 2))


c_ex_3h = exact_river_plume(x_riv, 3.0 * 3600.0)
mass_riv_0 = float(np.sum(c0_riv) * dx_riv)
mass_riv_3h = float(np.sum(c_riv) * dx_riv)

assert abs(x_riv[np.argmax(c_riv)] - (x0_sp + U_riv * 10800.0)) <= dx_riv
assert abs(c_riv.max() - c_ex_3h.max()) / c_ex_3h.max() < 0.01
assert abs(mass_riv_3h - mass_riv_0) / mass_riv_0 < 1e-6

table(
    [
        ("Wave leapfrog (Courant = 1.00, exact grid)", float(np.max(np.abs(w_cfl_100["u"]))), 1.0000),
        ("Wave leapfrog (Courant = 1.05, CFL violated)", float(np.max(np.abs(w_cfl_105["u"]))), 1.0000),
        ("Burgers spatial mean <u(x, 0.40)>", mass_burg_end, mass_burg_0),
        ("River 3 h peak concentration c_max (-)", float(c_riv.max()), float(c_ex_3h.max())),
        ("River 3 h integrated mass (m * c_0)", mass_riv_3h, float(np.sqrt(np.pi) * w0_sp)),
    ],
    ["Benchmark Observable", "Numerical Value", "Exact / Reference"],
    fmt="%.5g",
)

# %% [markdown]
# #### How to Read the Wave, Burgers, and River Spill Diagnostics
#
# - **Sharpness of the CFL barrier:** Crossing $\nu_w = 1.00$ by just $5\text{ \%}$ to
#   $\nu_w = 1.05$ causes the wave amplitude after $95$ steps to blow up from $1.0000$ to
#   $8.00\times 10^{15}$. At $\nu_w = 1.00$ exactly, the discrete leapfrog characteristics coincide
#   with d'Alembert's continuum characteristics $x \pm c t$, reproducing the initial Gaussian to
#   $10^{-15}$.
# - **Conservative shock and plume fidelity:** Godunov's Burgers solver holds the spatial mean at
#   `0.50000` before and long after wave breaking at $t_b = 0.159$, while the operator-split river
#   model predicts the $3\text{ h}$ diluted peak within $0.01\text{ \%}$ (`0.10695` versus analytic
#   `0.10696`) and conserves solute mass `177.25` across $6{,}000$ steps.

# %%
fig, axes = figure(1, 2)

# Panel (a): Inviscid Burgers wave steepening and Rankine-Hugoniot shock translation
cols_bg = [COLORS["muted"], COLORS["cerulean"], COLORS["cobalt"], COLORS["crimson"]]
styles_bg = [":", "--", "-.", "-"]
for (t_snap, u_snap), col, ls in zip(burg_snaps.items(), cols_bg, styles_bg):
    axes[0].plot(x_burg, u_snap, ls=ls, color=col, lw=1.75, label=f"$t = {t_snap:.2f}$")
axes[0].set_xlabel("Periodic coordinate $x$ (-)")
axes[0].set_ylabel("Velocity field $u(x, t)$ (-)")
axes[0].set_xlim(0.0, 1.0)
axes[0].set_ylim(-0.65, 1.68)
axes[0].legend(loc="lower left", fontsize=7.6, ncol=2)
panel_label(axes[0], "(a)", "Burgers shock formation ($t_b = 0.159$)")

# Panel (b): 10 km river pollutant spill transport and dispersion over 3 hours
x_km = x_riv / 1000.0
axes[1].plot(x_km, c0_riv, ":", color=COLORS["muted"], lw=1.4, label="Initial spill ($t = 0$ h)")
axes[1].plot(x_km, exact_river_plume(x_riv, 1.5 * 3600.0), "-", color=COLORS["cobalt"], lw=1.6, label="Analytic ($t = 1.5$ h)")
axes[1].scatter(x_km[::22], c_1p5h[::22], color=COLORS["cobalt"], s=18, zorder=3)
axes[1].plot(x_km, c_ex_3h, "-", color=COLORS["crimson"], lw=1.7, label="Analytic ($t = 3.0$ h)")
axes[1].scatter(x_km[::22], c_riv[::22], color=COLORS["crimson"], marker="s", s=18, zorder=3, label="Split van Leer + FD")
axes[1].set_xlabel("Downstream river distance $x$ (km)")
axes[1].set_ylabel("Relative concentration $c / c_0$ (-)")
axes[1].set_xlim(0.0, 10.0)
axes[1].set_ylim(-0.04, 1.08)
axes[1].legend(loc="upper right", fontsize=7.4)
panel_label(axes[1], "(b)", "River pollutant plume over 3 hours")

show_figure(fig, "ch15_burgers_shocks_and_river_spill")

# %% [markdown]
# **Figure 15.2.** (a) Steepening and shock formation at $t_b = (2\pi)^{-1} \approx 0.159$ in the inviscid Burgers equation solved with conservative Godunov Riemann fluxes. (b) Three-hour downstream transport and longitudinal dispersion of a 10 km river pollutant spill comparing operator-split van Leer TVD + explicit diffusion against the exact moving Gaussian solution.
#
# ### How to Read Figures 15.1 and 15.2
#
# - **Figure 15.1(a) — Parabolic high-mode damping comparison:**
#   Starting from the dotted square hot band, explicit FTCS at $r = 0.40$ (solid cobalt) and
#   $L$ stable implicit Euler at $r = 32$ (dashed plum) produce smooth, non-negative Gaussian-like
#   thermal bells. Crank-Nicolson at $r = 32$ (crimson circles) is stable in $L_2$ energy yet rings
#   with sharp double horns and unphysical negative undershoots down to $u = -0.072$ at the
#   original jump locations $x = 0.4$ and $0.6$.
# - **Figure 15.1(b) — Linear versus nonlinear TVD advection:**
#   After $400$ steps around $[0, 1]$, first-order upwind (cerulean) severely clips the Gaussian
#   crest and rounds the square edges, whereas Lax-Wendroff (coral) preserves height at the expense
#   of trailing dispersive wave packets. The nonlinear `van-leer` limiter (cobalt) tracks both the
#   sharp box and smooth Gaussian without a single undershoot.
# - **Figure 15.2(a) — Nonlinear Burgers shock capture:**
#   The smooth sine crest moves faster ( $u = 1.5$ ) than the trough ( $u = -0.5$ ), tilting forward at
#   $t = 0.10$ and breaking into a sharp shock by $t = 0.20$. Because $\bar{u} = 0.5 > 0$, Godunov's
#   conservative flux translates the vertical shock rightward at $s = 0.50$ while the shock height
#   gradually decays via N-wave dissipation.
# - **Figure 15.2(b) — River spill advection-dispersion benchmark:**
#   Solid curves show the exact moving Gaussian analytical solution at $1.5\text{ h}$ ( $x = 3.7\text{ km}$ )
#   and $3.0\text{ h}$ ( $x = 6.4\text{ km}$ ); discrete markers show the operator-split finite-volume
#   simulation, confirming accurate arrival timing and nine-fold diffusive peak attenuation.
#
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Practical Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical / Mathematical Cause | Observable Symptom | Preventive Action / Diagnostic Check |
# | :--- | :--- | :--- | :--- |
# | **Explicit parabolic blow-up on mesh refinement** | Halving $\Delta x$ quadruples $r = \kappa\Delta t/\Delta x^2$ past $1/2$ | Checkerboard $(-1)^j$ sawtooth explodes to $\pm\infty$ in dozens of steps | Switch to implicit $\theta \in [1/2, 1]$ or scale $\Delta t \propto \Delta x^2$ |
# | **Crank-Nicolson negative concentrations/temperatures** | $g_{1/2}(\pi) \to -1$ leaves initial discontinuities undamped for $r \gg 1$ | Alternating nodal spikes and negative values near initial step edges | Take two initial backward-Euler half-steps (Rannacher startup) before switching to $\theta = 1/2$ |
# | **False physical dispersion from coarse upwind grids** | Modified-equation term $D_{\text{num}} = \frac{1}{2}U\Delta x(1 - \nu)$ rivals $D_m$ | Plume peaks read artificially low; fitted $D_m$ changes when $\Delta x$ is refined | Use a TVD flux limiter (`van-leer`, `mc`) and check $D_{\text{num}} \ll D_m$ |
# | **Wrong shock speed in nonlinear gas/hydraulic flow** | Discretising convective form $u u_x$ instead of flux divergence $(u^2/2) _ x$ | Shock lags behind Rankine-Hugoniot speed; total momentum drifts | Formulate update strictly as $(F_{j+1/2} - F_{j-1/2}) / \Delta x$ with conservative Riemann fluxes |
#
# ### Key Takeaways
#
# - **von Neumann analysis exposes every linear grid pathology:**
#   $\lvert g(\xi) \rvert > 1$ diagnoses instability, $\lvert g(\xi) \rvert < 1$ measures numerical
#   damping, $\arg g(\xi) \ne -\nu\xi$ measures phase dispersion, and $g(\pi) \approx -1$ diagnoses
#   stiff oscillatory ringing.
# - **Flux limiters reconcile second-order accuracy with monotonicity:**
#   By adapting locally to the gradient ratio $r_j$, TVD schemes bypass Godunov's theorem for linear
#   discretisations.
# - **Conservation form is mandatory once waves break:**
#   Telescoping interface fluxes guarantee discrete mass/momentum conservation and exact
#   Rankine-Hugoniot shock propagation.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: Why does halving the spatial grid spacing dx force four times smaller explicit time steps in the heat equation, but only two times smaller steps in the wave equation?</strong></summary>
#
# In the parabolic heat equation $u_t = \kappa u_{xx}$, a second spatial derivative balances a first
# time derivative, so stability is governed by $r = \kappa\Delta t / \Delta x^2 \le 1/2$, forcing
# $\Delta t \propto \Delta x^2$. In the hyperbolic wave equation $u_{tt} = c^2 u_{xx}$ (and linear
# advection $u_t + a u_x = 0$ ), space and time derivatives have matching order along straight
# characteristics $x \pm c t$, so CFL stability is governed by $\nu_w = c\Delta t / \Delta x \le 1$,
# giving $\Delta t \propto \Delta x$.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: At the special Courant number ν = 1, what happens to the numerical diffusion D = ½ a Δx (1 − ν) of the first-order upwind advection scheme?</strong></summary>
#
# At $\nu = a\Delta t / \Delta x = 1$, $D_{\text{num}}$ vanishes identically and the upwind formula
# reduces to the exact shift $u_j^{n+1} = u_{j-1}^n$, transporting arbitrary profiles across one grid
# cell per time step with zero dissipation or dispersion. In variable-velocity flows or nonlinear
# PDEs where $a(x, t)$ varies across the domain, however, $\nu(x, t)$ is strictly less than $1$
# almost everywhere, so $D_{\text{num}} > 0$ cannot be avoided by tuning $\Delta t$.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: Why cannot a linear fourth-order central-difference advection scheme be used directly to transport a discontinuous chemical front?</strong></summary>
#
# By Godunov's theorem, every linear advection scheme of second or higher order cannot be monotone
# (total-variation-diminishing): eliminating first-order even-derivative numerical diffusion leaves
# odd-derivative dispersion errors in higher-order schemes (or non-monotone fourth-derivative
# hyper-viscosity), producing Gibbs overshoots and unphysical negative concentrations adjacent to the
# front.
# </details>
#
# ## 6. Exercises and References
#
# Complete worked solutions with verification assertions and diagnostic plots are available in
# [Worked Solutions](../solutions/15_solutions.ipynb).
#
# 1. **[Verify] Quantifying modified-equation numerical diffusion in the 10 km river spill:**
#    Re-run the $3\text{ h}$ operator-split river spill simulation (`L = 10 km`, `U = 0.5 m/s`,
#    `D_m = 20 m^2/s`, `n_r = 1000`, `dt = 0.8 * min(dx/U, dx^2/(2 D_m))`) comparing first-order
#    `upwind` advection against `van-leer` flux-limited advection. Compute the theoretical upwind
#    artificial diffusivity $D_{\text{num}} = \frac{1}{2} U \Delta x (1 - \nu)$, verify that the
#    `upwind` peak concentration matches the analytic Gaussian evaluated at effective dispersion
#    $D_m + D_{\text{num}}$ to within $0.3\text{ \%}$, and calculate the percentage bias an engineer
#    would incur when back-calibrating $D_m$ from `upwind` simulations.
# 2. **[Diagnose] Crank-Nicolson oscillations and Rannacher backward-Euler startup smoothing:**
#    Solve the 1D heat equation ( $\kappa = 1$, $L = 1$, $T = 0.01$, $n_x = 100$ ) from the hot-band
#    initial data $u_0(x) = \chi_{(0.4, 0.6)}(x)$ (assigning the midpoint average $1/2$ at the
#    jump nodes $x = 0.4$ and $0.6$ to avoid $O(\Delta x)$ sampling bias) across
#    $n_t \in \{2, 4, 8, 16, 32\}$ ( $r \in [3.125, 50]$ ). Measure the temporal $L_\infty$ error
#    against a reference time integration ( $n_t = 20{,}000$ on the same spatial mesh) for plain
#    Crank-Nicolson versus **Rannacher smoothing** (replacing the first Crank-Nicolson step $\Delta t$
#    by two backward-Euler half-steps of size $\Delta t / 2$ ). Confirm that Rannacher startup
#    suppresses sawtooth ringing at $r = 50$ by more than twenty-fold and restores $O(\Delta t^2)$
#    convergence.
# 3. **[Extend] From-scratch Lax-Wendroff and `superbee` TVD finite-volume solver:**
#    Write a standalone periodic finite-volume function `flux_advect_scratch(u0, nu, steps, use_superbee)`
#    in pure NumPy implementing unlimited Lax-Wendroff ( $\phi \equiv 1$ ) and Roe's `superbee`
#    limiter $\phi(r) = \max(0, \min(2r, 1), \min(r, 2))$. Measure the $L_\infty$ convergence order
#    of unlimited Lax-Wendroff after one period ( $\nu = 0.5$ ) on $u_0(x) = \sin(2\pi x)$ across
#    $n \in \{50, 100, 200\}$, verify $\operatorname{TV}(u_{\text{superbee}}) \le \operatorname{TV}(u_0)$
#    on a square pulse where Lax-Wendroff overshoots, and assert exact agreement with
#    `pde.advect(..., "superbee")`.
#
# ### References
#
# - Courant, R., Friedrichs, K., & Lewy, H. (1928). Uber die partiellen Differenzengleichungen der
#   mathematischen Physik. *Mathematische Annalen*, 100(1), 32–74.
# - LeVeque, R. J. (2002). *Finite Volume Methods for Hyperbolic Problems* (Chs. 4, 6, and 12).
#   Cambridge University Press.
# - Rannacher, R. (1984). Finite element solution of diffusion problems with irregular data.
#   *Numerische Mathematik*, 43(2), 309–327.
# - Strikwerda, J. C. (2004). *Finite Difference Schemes and Partial Differential Equations* (2nd
#   ed., Chs. 1–6). SIAM.
