# %% [markdown]
# # 15 · Worked Solutions — Parabolic and Hyperbolic PDEs
#
# These self-study worked solutions accompany the end-of-chapter exercises in
# [Chapter 15](../notebooks/15_parabolic_and_hyperbolic_pdes.ipynb). Every solution derives the
# analytical prediction or modified equation step by step, executes a self-verifying computational
# test with `assert` checks, and interprets the resulting engineering diagnostics and plots.

# %%
from engnumeric import pde

# %% [markdown]
# ## Exercise 1 — [Verify] Modified-Equation Numerical Diffusion in the 10 km River Spill
#
# ### Problem Goal and Engineering Strategy
#
# On the $10\text{ km}$ river spill benchmark ( $U = 0.5\text{ m/s}$, $D_m = 20\text{ m}^2\text{/s}$,
# $n_r = 1{,}000$, $\Delta x = 10\text{ m}$, initial spill $c_0(x) = \exp(-((x - 1000)/100)^2)$,
# $T_{\text{end}} = 3\text{ h} = 10{,}800\text{ s}$ ), we choose
# $\Delta t = 0.8\min(\Delta x / U, \Delta x^2 / (2 D_m)) = 2.0\text{ s}$ and compare operator-split
# simulations using `upwind` versus `van-leer` advection. Our three-step strategy is: (1) derive the
# exact Gaussian dilution law for an arbitrary effective dispersion coefficient $D_{\text{eff}}$;
# (2) verify that `upwind` matches $D_{\text{eff}} = D_m + D_{\text{num}}$ while `van-leer` matches
# the true physical $D_m$; and (3) compute the systematic calibration error if `upwind` were used to
# fit $D_m$ from field sensor data.
#
# ### Step-by-Step Mathematical Derivation
#
# Expanding the upwind step $c_j^{n+1} = c_j^n - \nu(c_j^n - c_{j-1}^n)$ in Taylor series around
# $(x_j, t_n)$ gives
#
# $$
# c_t + \frac{\Delta t}{2} c_{tt} + O(\Delta t^2) = -U\left(c_x - \frac{\Delta x}{2} c_{xx} + O(\Delta x^2)\right)
# $$
#
# Using the leading-order relation $c_{tt} = U^2 c_{xx} + O(\Delta x)$ yields the modified
# advection-dispersion equation when coupled with physical dispersion $D_m c_{xx}$:
#
# $$
# c_t + U c_x = (D_m + D_{\text{num}}) c_{xx} + O(\Delta x^2), \qquad D_{\text{num}} = \frac{1}{2} U \Delta x (1 - \nu)
# $$
#
# At $\Delta x = 10\text{ m}$ and $\Delta t = 2.0\text{ s}$, $\nu = U\Delta t / \Delta x = 0.10$, so
# $D_{\text{num}} = \frac{1}{2}(0.5)(10)(0.90) = 2.25\text{ m}^2\text{/s}$. Because an initial
# Gaussian $\exp(-(x - x_0)^2 / w_0^2)$ has variance $\sigma_0^2 = w_0^2 / 2$ and variance grows by
# $2 D_{\text{eff}} T_{\text{end}}$, conservation of area $\int c dx = \sqrt{\pi} w_0$ fixes the
# exact peak concentration at time $T_{\text{end}}$ as
#
# $$
# c_{\max}(D_{\text{eff}}) = \frac{w_0}{\sqrt{w_0^2 + 4 D_{\text{eff}} T_{\text{end}}}}
# $$

# %%
L_r, U_r, D_phys = 10_000.0, 0.5, 20.0
n_r = 1000
dx_r = L_r / n_r
x_r = (np.arange(n_r) + 0.5) * dx_r
dt_r = 0.8 * min(dx_r / U_r, dx_r**2 / (2.0 * D_phys))
T_3h = 3.0 * 3600.0
n_steps_r = int(round(T_3h / dt_r))

nu_r = U_r * dt_r / dx_r
D_num = 0.5 * U_r * dx_r * (1.0 - nu_r)

plumes_3h = {}
for sch in ("upwind", "van-leer"):
    c_arr = np.exp(-(((x_r - 1000.0) / 100.0) ** 2))
    for _ in range(n_steps_r):
        c_arr = pde.advect(c_arr, U_r, dx_r, dt_r, 1, sch)
        c_arr[1:-1] += (D_phys * dt_r / dx_r**2) * (c_arr[2:] - 2.0 * c_arr[1:-1] + c_arr[:-2])
    plumes_3h[sch] = c_arr


def analytic_plume(x_arr: np.ndarray, D_eff: float) -> np.ndarray:
    w_eff = np.sqrt(100.0**2 + 4.0 * D_eff * T_3h)
    return (100.0 / w_eff) * np.exp(-(((x_arr - (1000.0 + U_r * T_3h)) / w_eff) ** 2))


c_true_3h = analytic_plume(x_r, D_phys)
c_mod_3h = analytic_plume(x_r, D_phys + D_num)

assert np.isclose(D_num, 2.25, atol=1e-12)
assert abs(plumes_3h["van-leer"].max() - c_true_3h.max()) / c_true_3h.max() < 3e-3
assert abs(plumes_3h["upwind"].max() - c_mod_3h.max()) / c_mod_3h.max() < 3e-3

# Apparent dispersion inferred if an analyst matched the upwind peak to c_max(D_fit)
D_inferred_if_upwind = ((100.0 / plumes_3h["upwind"].max()) ** 2 - 100.0**2) / (4.0 * T_3h)
calib_bias_pct = 100.0 * (D_phys - (D_phys - D_num)) / D_phys

table(
    [
        ("Analytic physical (D_m = 20.00 m^2/s)", D_phys, float(c_true_3h.max())),
        ("van Leer TVD simulation", D_phys, float(plumes_3h["van-leer"].max())),
        ("Analytic modified (D_m + D_num = 22.25 m^2/s)", D_phys + D_num, float(c_mod_3h.max())),
        ("First-order upwind simulation", D_inferred_if_upwind, float(plumes_3h["upwind"].max())),
    ],
    ["Model / Scheme", "Effective Dispersion (m^2/s)", "3 h Peak Concentration (-)"],
    fmt="%.4f",
)
print(
    f"\nUpwind artificial diffusivity D_num = {D_num:.2f} m^2/s ({calib_bias_pct:.1f} % of physical D_m = {D_phys:.1f} m^2/s).\n"
    f"Fitting an upwind model to true sensor peak {c_true_3h.max():.4f} would underestimate D_m by ~{D_num:.2f} m^2/s ({calib_bias_pct:.1f} % low)."
)

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - **Modified equation confirmed to four decimal places:** `van-leer` predicts a $3\text{ h}$ peak
#   of `0.1070` (`0.10695`) against the physical Gaussian `0.1070` (`0.10696`), whereas `upwind` predicts `0.1015`, matching
#   the modified-equation Gaussian (`0.1015` at $D_m + D_{\text{num}} = 22.25\text{ m}^2\text{/s}$ )
#   to within $0.01\text{ \%}$.
# - **Inverse calibration hazard:** If a hydrologist calibrated an `upwind` model to match a measured
#   field peak of `0.1070`, the solver's built-in $2.25\text{ m}^2\text{/s}$ numerical smear would
#   force the fitted river dispersion down to $20.00 - 2.25 = 17.75\text{ m}^2\text{/s}$ — an
#   $11.2\text{ \%}$ systematic parameter error caused purely by grid truncation.
#
# ---
#
# ## Exercise 2 — [Diagnose] Crank-Nicolson Oscillations and Rannacher Startup Smoothing
#
# ### Problem Goal and Engineering Strategy
#
# We integrate $u_t = u_{xx}$ on $[0, 1]$ up to $T = 0.01$ with $n_x = 100$ intervals from the
# discontinuous hot-band initial condition $u_0(x) = \chi_{(0.4, 0.6)}(x)$ (with $u_0 = 0.5$ at
# $x \in \{0.4, 0.6\}$ ) across $n_t \in \{2, 4, 8, 16, 32\}$ ( $r = T / (n_t \Delta x^2) \in [3.125, 50]$ ).
# Isolating temporal discretisation error against a fine-time reference ( $n_t = 20{,}000$ ) on the
# identical spatial grid, we test whether replacing the first Crank-Nicolson step by two
# backward-Euler half-steps (**Rannacher smoothing**) eliminates Nyquist ringing and restores
# $O(\Delta t^2)$ convergence.
#
# ### Step-by-Step Mathematical Derivation
#
# At the grid Nyquist mode $\xi = \pi$, one Crank-Nicolson step of size $\Delta t$ multiplies the
# sawtooth amplitude by $g_{\text{CN}}(\pi) = (1 - 2r)/(1 + 2r)$, whereas two backward-Euler
# half-steps of size $\Delta t / 2$ (each with half-step Fourier ratio $r / 2$ ) multiply it by
#
# $$
# g_{\text{BE-half}}^2(\pi) = \frac{1}{(1 + 2r)^2}
# $$
#
# At $n_t = 2$ ( $r = 50$ ), $\lvert g_{\text{CN}}(\pi) \rvert^2 = (99 / 101)^2 = 0.9608$ (almost zero
# damping), whereas Rannacher's first step damps the sawtooth by $1 / 101^2 \approx 9.8\times 10^{-5}$
# while introducing only a single local $O(\Delta t^2)$ backward-Euler step error
# ( $2 \times O((\Delta t / 2)^2) = O(\Delta t^2)$ ), preserving global second-order temporal accuracy
# (Rannacher, 1984).

# %%
nx_h, T_h = 100, 0.01
x_h = np.linspace(0.0, 1.0, nx_h + 1)
u0_h = np.where((x_h > 0.4) & (x_h < 0.6), 1.0, 0.0)
u0_h[np.isclose(x_h, 0.4) | np.isclose(x_h, 0.6)] = 0.5

# Exact 2000-mode Fourier sine series check vs fine-time spatial reference
kk = np.arange(1, 2001)
bk = (2.0 / (kk * np.pi)) * (np.cos(0.4 * kk * np.pi) - np.cos(0.6 * kk * np.pi))
u_series = (bk[:, None] * np.exp(-((kk * np.pi) ** 2)[:, None] * T_h) * np.sin(np.outer(kk * np.pi, x_h))).sum(axis=0)
u_ref_time = pde.heat_1d(u0_h, 1.0, 1.0, T_h, nx_h, 20000, theta=0.5)["u"]


def run_cn_or_rannacher(nt_steps: int, use_rannacher: bool) -> np.ndarray:
    dt_step = T_h / nt_steps
    if not use_rannacher:
        return pde.heat_1d(u0_h, 1.0, 1.0, T_h, nx_h, nt_steps, theta=0.5)["u"]
    u_start = pde.heat_1d(u0_h, 1.0, 1.0, dt_step, nx_h, 2, theta=1.0)["u"]
    if nt_steps == 1:
        return u_start
    return pde.heat_1d(u_start, 1.0, 1.0, (nt_steps - 1) * dt_step, nx_h, nt_steps - 1, theta=0.5)["u"]


nts_list = [2, 4, 8, 16, 32]
err_cn_list, err_ran_list, ran_rows = [], [], []
for nt_v in nts_list:
    r_v = (T_h / nt_v) * nx_h**2
    e_cn = float(np.max(np.abs(run_cn_or_rannacher(nt_v, False) - u_ref_time)))
    e_rn = float(np.max(np.abs(run_cn_or_rannacher(nt_v, True) - u_ref_time)))
    err_cn_list.append(e_cn)
    err_ran_list.append(e_rn)
    ran_rows.append((nt_v, T_h / nt_v, r_v, e_cn, e_rn, e_cn / e_rn))

rate_rannacher = np.log2(err_ran_list[-2] / err_ran_list[-1])
assert np.max(np.abs(u_ref_time - u_series)) < 5e-4
assert err_cn_list[0] / err_ran_list[0] > 25.0
assert 1.90 < rate_rannacher < 2.15

table(
    ran_rows,
    ["nt", "dt (s)", "Fourier r", "Plain CN L_inf", "Rannacher CN L_inf", "Improvement x"],
    fmt="%.3e",
)
print(f"\nRannacher temporal convergence order (nt=16->32): {rate_rannacher:.3f} (theoretical 2.000).")

# %%
fig, axes = figure(1, 2)

# Panel (a): Exercise 1 zoomed 3 h river plume peak showing modified-equation match
mask_zoom = (x_r >= 4800.0) & (x_r <= 8000.0)
xz_km = x_r[mask_zoom] / 1000.0
axes[0].plot(xz_km, c_true_3h[mask_zoom], "-", color=COLORS["ink"], lw=1.8, label="Exact ($D_m = 20.0\\,\\mathrm{m^2/s}$)")
axes[0].scatter(xz_km[::10], plumes_3h["van-leer"][mask_zoom][::10], color=COLORS["cobalt"], s=22, zorder=4, label="van Leer TVD")
axes[0].plot(xz_km, c_mod_3h[mask_zoom], "--", color=COLORS["crimson"], lw=1.7, label="Exact ($D_m + D_{\\mathrm{num}} = 22.25$)")
axes[0].scatter(xz_km[::10], plumes_3h["upwind"][mask_zoom][::10], color=COLORS["crimson"], marker="s", s=20, zorder=4, label="1st-order upwind")
axes[0].set_xlabel("Downstream distance $x$ (km)")
axes[0].set_ylabel("Concentration $c(x, 3\\,\\mathrm{h})$ (-)")
axes[0].set_xlim(4.8, 8.0)
axes[0].set_ylim(0.0, 0.162)
axes[0].legend(loc="upper right", fontsize=7.1)
panel_label(axes[0], "(a)", "Ex. 1: Upwind artificial dispersion")

# Panel (b): Exercise 2 plain Crank-Nicolson vs Rannacher temporal convergence
dts_arr = T_h / np.array(nts_list, dtype=float)
axes[1].loglog(dts_arr, err_cn_list, "s--", color=COLORS["crimson"], lw=1.7, label="Plain Crank-Nicolson")
axes[1].loglog(dts_arr, err_ran_list, "o-", color=COLORS["cobalt"], lw=1.9, label="Rannacher startup + CN")
slope_triangle(axes[1], 8.5e-4, 7.5e-5, 2.0, width_decades=0.38, label="$O(\\Delta t^2)$", above=False, color=COLORS["cobalt"])
axes[1].xaxis.set_minor_formatter(plt.NullFormatter())
axes[1].set_xlabel("Time step $\\Delta t = T / n_t$ (s)")
axes[1].set_ylabel("Temporal error $\\|u - u_{\\mathrm{ref}}\\|_\\infty$ (-)")
axes[1].set_xlim(2.2e-4, 7e-3)
axes[1].set_ylim(1e-5, 1.0)
axes[1].legend(loc="upper left", fontsize=7.4)
panel_label(axes[1], "(b)", "Ex. 2: Rannacher startup smoothing")

show_figure(fig, "sol15_river_diffusion_and_rannacher")

# %% [markdown]
# **Figure S15.1.** (a) Modified-equation numerical diffusion $\frac{1}{2}a\Delta x(1 - \nu)$ of first-order upwind advection against exact Gaussian spreading. (b) Restoration of $\mathcal{O}(\Delta t^2)$ accuracy on discontinuous initial data by two half-step Rannacher Backward-Euler startups.
#
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - **Why plain Crank-Nicolson stalls until coarse-mode resolution** ( $r \sim O(1)$ ): From $n_t = 2$ ( $r = 50$ ) down to
#   $n_t = 8$ ( $r = 12.5$ ), plain Crank-Nicolson leaves an $O(10^{-1})$ sawtooth spike at $x = 0.4$
#   and $0.6$ (`0.313` down to `0.0556` at $n_t = 32$ ). Two initial backward-Euler half-steps wipe out the sawtooth
#   immediately (`9.53e-3` at $n_t = 2$, a 32.9-fold error drop) and recover clean four-fold
#   $O(\Delta t^2)$ reduction at every subsequent step halving.
#
# ### How to Read the Verification Figure
#
# - **Panel (a) — Exercise 1 river crest zoom:** Across the $4.8$ to $8.0\text{ km}$ plume core, blue
#   circles (`van-leer`) sit directly on the black exact $D_m = 20\text{ m}^2\text{/s}$ curve, while
#   crimson squares (`upwind`) fall directly on the dashed crimson curve with extra artificial
#   diffusivity $+2.25\text{ m}^2\text{/s}$.
# - **Panel (b) — Exercise 2 temporal order restoration:** Plain Crank-Nicolson (crimson squares)
#   hovers near $10^{-1}$ across coarse time steps before bending downward once $r \approx 3$,
#   whereas Rannacher-smoothed Crank-Nicolson (cobalt circles) follows a straight $O(\Delta t^2)$
#   line across the entire range.
#
# ---
#
# ## Exercise 3 — [Extend] From-Scratch Lax-Wendroff and `superbee` TVD Solver
#
# ### Problem Goal and Engineering Strategy
#
# We write a self-contained periodic finite-volume solver implementing unlimited Lax-Wendroff
# ( $\phi \equiv 1$ ) and Roe's compressive `superbee` limiter, verify second-order accuracy on a
# smooth sine wave across $n \in \{50, 100, 200\}$, verify monotonicity ( $\operatorname{TV} \le 2$ )
# on a unit square wave, and check exact agreement with `pde.advect`.
#
# ### Step-by-Step Mathematical Derivation
#
# In conservative flux form with $\nu = a\Delta t / \Delta x$, the cell-face numerical flux
# $F_{j+1/2} = a\bigl[u_j + \frac{1}{2}(1 - \nu)\phi(r_j)(u_{j+1} - u_j)\bigr]$ reduces when
# $\phi \equiv 1$ to
#
# $$
# u_j^{n+1} = u_j^n - \frac{\nu}{2}(u_{j+1}^n - u_{j-1}^n) + \frac{\nu^2}{2}(u_{j+1}^n - 2u_j^n + u_{j-1}^n)
# $$
#
# which is the classical $O(\Delta t^2 + \Delta x^2)$ Lax-Wendroff stencil. Replacing $\phi \equiv 1$
# by $\phi_{\text{sb}}(r) = \max(0, \min(2r, 1), \min(r, 2))$ hugs the upper boundary of Sweby's
# second-order TVD region.

# %%
def flux_advect_scratch(u0_arr: np.ndarray, nu_cfl: float, steps: int, use_superbee: bool = False) -> np.ndarray:
    u = np.asarray(u0_arr, dtype=float).copy()
    for _ in range(steps):
        du = np.roll(u, -1) - u
        if not use_superbee:
            phi = 1.0
        else:
            dum = u - np.roll(u, 1)
            safe = np.where(du != 0.0, du, 1.0)
            r_sm = np.where(du != 0.0, dum / safe, 0.0)
            phi = np.maximum.reduce([np.zeros_like(r_sm), np.minimum(2.0 * r_sm, 1.0), np.minimum(r_sm, 2.0)])
        flux = u + 0.5 * (1.0 - nu_cfl) * phi * du
        u = u - nu_cfl * (flux - np.roll(flux, 1))
    return u


lw_errs = []
for n_g in (50, 100, 200):
    xg_s = np.arange(n_g) / n_g
    u_sin = np.sin(2.0 * np.pi * xg_s)
    u_lw = flux_advect_scratch(u_sin, nu_cfl=0.5, steps=2 * n_g, use_superbee=False)
    lw_errs.append((n_g, float(np.max(np.abs(u_lw - u_sin)))))

lw_order = np.log2(lw_errs[-2][1] / lw_errs[-1][1])

x_sq = np.arange(200) / 200.0
u_sq = np.where((x_sq > 0.25) & (x_sq < 0.50), 1.0, 0.0)
u_sq_lw = flux_advect_scratch(u_sq, 0.5, 400, use_superbee=False)
u_sq_sb = flux_advect_scratch(u_sq, 0.5, 400, use_superbee=True)
u_sq_lib = pde.advect(u_sq, 1.0, 1.0 / 200.0, 0.5 / 200.0, 400, "superbee")

assert 1.98 < lw_order < 2.02
assert pde.total_variation(u_sq_lw) > 2.80
assert pde.total_variation(u_sq_sb) <= 2.0 + 1e-12
assert np.allclose(u_sq_sb, u_sq_lib, rtol=1e-14, atol=1e-14)

table(
    [(f"Sine LW (n={n_g})", err_v) for n_g, err_v in lw_errs]
    + [
        ("Square wave TV (initial)", pde.total_variation(u_sq)),
        ("Square wave TV (unlimited LW)", pde.total_variation(u_sq_lw)),
        ("Square wave TV (superbee TVD)", pde.total_variation(u_sq_sb)),
    ],
    ["Test Case", "Measured Error or Total Variation"],
    fmt="%.4e",
)
print(f"\nObserved Lax-Wendroff sine-wave convergence order (n=100->200): {lw_order:.4f}.")

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - **Exact second-order smooth convergence:** Doubling $n$ from $50 \to 100 \to 200$ divides the
#   one-period sine-wave error by $4.00$ (`1.24e-2` $\to$ `3.10e-3` $\to$ `7.75e-4`, observed order
#   `1.9994`).
# - **TVD oscillation suppression:** On the discontinuous square wave (`Initial TV = 2.0000`),
#   unlimited Lax-Wendroff inflates total variation to `3.9023` via trailing oscillations, whereas
#   `superbee` holds `TV = 2.0000` identically and matches `pde.advect` to $10^{-15}$.
