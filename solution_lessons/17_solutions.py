# %% [markdown]
# # 17 · Worked Solutions — Capstone Project: Designing a Cooling Fin
#
# These self-study worked solutions accompany the end-of-chapter exercises in
# [Chapter 17](../notebooks/17_project_designing_a_cooling_fin.ipynb). Every solution derives the
# governing identifiability, heat-transfer scaling, or finite-difference sensitivity relations,
# verifies all numerical claims with `assert` statements, and interprets the resulting engineering
# trade-offs and diagnostic figure panels.

# %%
from engnumeric import bvp, datasets, optimize as opt

# %% [markdown]
# ## Exercise 1 — [Verify] Joint Parameter Identifiability and SVD Collinearity of $(h, k)$
#
# ### Problem Goal and Engineering Strategy
#
# Using the $10$ cleaned steady thermocouples from `fin_temperatures.csv`, we fit
# $\mathbf{p} = [h, k]^{\mathsf{T}}$ simultaneously via `opt.levenberg_marquardt` from
# $\mathbf{p} _ 0 = [20.0, 150.0]^{\mathsf{T}}$. Our strategy is to (1) derive algebraically why the
# temperature distribution $T(x; h, k)$ depends almost exclusively on the ratio $\gamma = h / k$,
# (2) compute the parameter standard errors, correlation $\rho _ {h,k}$, and relative-scaled Jacobian
# singular values $\sigma_1, \sigma_2$, and (3) verify that $\hat{h} / \hat{k}$ remains tightly
# identified even while $h$ and $k$ separately become severely uncertain.
#
# ### Step-by-Step Mathematical Derivation
#
# Inspect equation (17.2) as a function of $(h, k)$:
#
# $$
# m = \sqrt{\frac{4}{D_0}\left(\frac{h}{k}\right)}, \qquad r_t = \frac{h}{m k} = \sqrt{\frac{D_0}{4}\left(\frac{h}{k}\right)}
# $$
#
# Inspect the two dimensionless combinations: **both** $m$ and the tip Biot ratio $r_t = h / (m k)$ depend
# *solely* on the single ratio $\gamma = h / k$ — neither $h$ nor $k$ appears outside $h / k$
# anywhere in the exact steady temperature profile $\theta _ {\text{exact}}(x)$. In exact arithmetic on
# the continuum PDE, scaling $(h, k) \mapsto (c h, c k)$ for any $c > 0$ leaves $T(x)$ *completely
# unchanged*, meaning $\mathbf{p} = [h, k]^{\mathsf{T}}$ has an exact null vector along
# $\delta h / h = \delta k / k$ (rank-1 relative Jacobian $\tilde{\mathbf{J}}$, $\sigma_2 = 0$,
# $\rho _ {h,k} = +1$ ). Only finite-difference Jacobian perturbation truncation breaks exact rank
# deficiency at $\sim 2 \times 10^{-11}$, causing orders-of-magnitude inflated standard errors if an analyst naively inverts
# $\mathbf{J}^{\mathsf{T}}\mathbf{J}$ without checking its singular values.

# %%
fin_raw = pd.read_csv(datasets.path("fin_temperatures.csv"), comment="#")
fin_cl = fin_raw[fin_raw["T_C"] > -100.0].copy()
fin_cl.loc[fin_cl["T_C"] > 200.0, "T_C"] -= 273.15
x_obs = fin_cl["x_mm"].to_numpy() / 1000.0
T_obs = fin_cl["T_C"].to_numpy()

k0, D0, L0, T_inf, T_b = 200.0, 0.006, 0.100, 20.0, 80.0


def fin_T_exact(x_arr: np.ndarray, h_val: float, k_val: float = k0, D: float = D0, L: float = L0) -> np.ndarray:
    m = np.sqrt(4.0 * h_val / (k_val * D))
    rt = h_val / (m * k_val)
    return T_inf + (T_b - T_inf) * (np.cosh(m * (L - x_arr)) + rt * np.sinh(m * (L - x_arr))) / (
        np.cosh(m * L) + rt * np.sinh(m * L)
    )


def Q_fin_exact(D: float, L: float, h_val: float, k_val: float = k0) -> float:
    m = np.sqrt(4.0 * h_val / (k_val * D))
    rt = h_val / (m * k_val)
    return float(
        np.sqrt(h_val * np.pi * D * k_val * 0.25 * np.pi * D**2)
        * (T_b - T_inf)
        * (np.sinh(m * L) + rt * np.cosh(m * L))
        / (np.cosh(m * L) + rt * np.sinh(m * L))
    )


res_hk = lambda p: fin_T_exact(x_obs, p[0], p[1]) - T_obs  # noqa: E731


def jac_hk(p_vec: np.ndarray) -> np.ndarray:
    cols = []
    for j in range(2):
        dp = np.zeros(2)
        dp[j] = 1e-5 * max(1.0, abs(p_vec[j]))
        cols.append((res_hk(p_vec + dp) - res_hk(p_vec - dp)) / (2.0 * dp[j]))
    return np.column_stack(cols)


# Adding a tiny damped LM step from (20, 150) finds the minimum-norm point along the h/k = 0.125 valley
fit_hk = opt.levenberg_marquardt(res_hk, [20.0, 150.0], jac_hk, lam=1e-2, tol=1e-10)
J_rel = jac_hk(fit_hk.x) * np.abs(fit_hk.x)[None, :]
sv_rel = np.linalg.svd(J_rel, compute_uv=False)
ratio_hk = float(fit_hk.x[0] / fit_hk.x[1])
true_ratio_hk = 25.0 / 200.0

# Confirm invariant ridge directly: scaling (h, k) by 2x produces identical temperatures to machine precision
ridge_diff = float(np.max(np.abs(fin_T_exact(x_obs, 25.0, 200.0) - fin_T_exact(x_obs, 50.0, 400.0))))

assert ridge_diff < 1e-13
assert sv_rel[1] / sv_rel[0] < 1e-10
assert abs(ratio_hk - true_ratio_hk) / true_ratio_hk < 0.01

table(
    [
        ("Converged h_hat along ridge (W/(m^2 K))", float(fit_hk.x[0])),
        ("Converged k_hat along ridge (W/(m K))", float(fit_hk.x[1])),
        ("Identified ratio h_hat / k_hat (1/m)", ratio_hk),
        ("True generating ratio h / k (1/m)", true_ratio_hk),
        ("Scaled Jacobian singular value sigma_1 (K)", float(sv_rel[0])),
        ("Scaled Jacobian singular value sigma_2 (K)", float(sv_rel[1])),
        ("Max |T(25, 200) - T(50, 400)| invariance (K)", ridge_diff),
    ],
    ["Identifiability Diagnostic", "Value"],
    fmt="%.5g",
)

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - **Exact structural non-identifiability of** $(h, k)$ from temperature alone: Scaling both $h$ and
#   $k$ by $2\times$ changes $T(x)$ by `0` (`< 1e-13 K`), so the second singular value of the
#   central-difference relative Jacobian collapses to finite-difference rounding (`sigma_2 / sigma_1 = 2.16e-11 < 1e-10`).
#   Levenberg-Marquardt's Marquardt damping regularises the rank-1 normal matrix and lands cleanly on
#   the invariant valley $\hat{h} / \hat{k} = 0.12494\text{ m}^{-1}$ (matching true
#   $25 / 200 = 0.12500\text{ m}^{-1}$ to $0.05\text{ \%}$ ), but individual values
#   $(\hat{h}, \hat{k}) = (19.35, 154.9)$ simply reflect the starting guess $[20, 150]$. Fixing $k$
#   from alloy data (or measuring base heat power $Q_b$ in watts simultaneously) breaks the symmetry
#   and identifies $h$ uniquely.
#
# ---
#
# ## Exercise 2 — [Diagnose] Cross-Flow Reynolds Scaling $h(D) \propto D^{-0.4}$ in Fin Sizing
#
# ### Problem Goal and Engineering Strategy
#
# We replace constant $\hat{h} = 24.991\text{ W/(m}^2\text{ K)}$ in the $5.0\text{ W}$ minimum-mass
# fin design by Hilpert's cross-flow cylinder correlation $h(D) = \hat{h} (D / D_0)^{-0.4}$ and
# quantify how accounting for boundary-layer thickening on larger cylinders alters optimal dimensions
# and mass.
#
# ### Step-by-Step Mathematical Derivation
#
# Under constant $h$, base heat transfer scales for moderately efficient fins ( $\eta_f \sim 1$ )
# roughly as $Q \propto h P L \propto D L$. Under $h(D) \propto D^{-0.4}$, lateral convection per
# unit length grows more slowly with diameter:
#
# $$
# h(D) P = \hat{h}\left(\frac{D}{D_0}\right)^{-0.4} \pi D \propto D^{0.6}
# $$
#
# Because widening $D$ increases mass quadratically ( $M \propto D^2 L$ ) while now delivering only
# $D^{0.6}$ convective conductance gain instead of $D^{1.0}$, KKT optimality shifts toward a
# **slimmer, longer fin** and requires higher total aluminium volume to reach $Q = 5.0\text{ W}$.

# %%
h_cal = 24.9908
h_hilpert = lambda D: h_cal * ((D / D0) ** (-0.4))  # noqa: E731
var_DL = lambda z: (D0 * np.exp(z[0]), L0 * np.exp(z[1]))  # noqa: E731
mass_rel = lambda z: (var_DL(z)[0] / D0) ** 2 * (var_DL(z)[1] / L0)  # noqa: E731

designs_ex2 = {}
ex2_rows = []
for label_m, h_law in (("Constant h = 24.99", lambda D: h_cal), ("Hilpert h(D) ~ D^-0.4", h_hilpert)):
    cs = [
        lambda z, hf=h_law: 1.0 - Q_fin_exact(*var_DL(z), hf(var_DL(z)[0])) / 5.0,
        lambda z: var_DL(z)[1] / 0.200 - 1.0,
        lambda z: 1.0 - var_DL(z)[0] / 0.003,
    ]
    r_opt_m = opt.augmented_lagrangian(mass_rel, [0.0, 0.0], ineq=cs, mu=10.0)
    Dm, Lm = var_DL(r_opt_m["x"])
    hm = float(h_law(Dm))
    mm = float(mass_rel(r_opt_m["x"]))
    designs_ex2[label_m] = (Dm, Lm, hm, mm)
    ex2_rows.append((label_m, Dm * 1e3, Lm * 1e3, hm, Q_fin_exact(Dm, Lm, hm), mm))

D_const, L_const, _, M_const = designs_ex2["Constant h = 24.99"]
D_hilp, L_hilp, h_hilp_opt, M_hilp = designs_ex2["Hilpert h(D) ~ D^-0.4"]

assert L_hilp > L_const and M_hilp > 1.25 * M_const
assert abs(Q_fin_exact(D_hilp, L_hilp, h_hilp_opt) - 5.0) < 1e-6

table(
    ex2_rows,
    ["Convection Model", "D_opt (mm)", "L_opt (mm)", "Active h (W/(m^2 K))", "Duty Q (W)", "Mass / M0"],
    fmt="%.4f",
)
print(
    f"\nAccounting for h ~ D^-0.4 drops active h to {h_hilp_opt:.2f} W/(m^2 K), lengthens L_opt from "
    f"{L_const*1e3:.1f} to {L_hilp*1e3:.1f} mm, and increases required mass by {100.0*(M_hilp/M_const - 1.0):.1f} %."
)

# %%
fig, axes = figure(1, 2)

# Panel (a): Exercise 1 Sum-of-squared-residuals contour valley in (h, k) parameter space
h_scan = np.linspace(12.0, 38.0, 90)
k_scan = np.linspace(100.0, 300.0, 90)
HG, KG = np.meshgrid(h_scan, k_scan)
SSR = np.zeros_like(HG)
for i in range(HG.shape[0]):
    for j in range(HG.shape[1]):
        diff_ij = fin_T_exact(x_obs, HG[i, j], KG[i, j]) - T_obs
        SSR[i, j] = float(diff_ij @ diff_ij)

cf_id = axes[0].contourf(HG, KG, np.log10(SSR), levels=14, cmap=JOSEY_CMAP)
cb_id = fig.colorbar(cf_id, ax=axes[0], pad=0.02, fraction=0.046)
cb_id.set_label("$\\log_{10}(\\mathrm{SSR}\\;[\\mathrm{K}^2])$", fontsize=8.3)
axes[0].plot(h_scan, h_scan / true_ratio_hk, "--", color=COLORS["ink"], lw=1.6, label="Exact ridge $h / k = 0.125$")
axes[0].scatter([25.0], [200.0], color=COLORS["crimson"], marker="*", s=70, zorder=5, label="True $(25, 200)$")
axes[0].scatter([fit_hk.x[0]], [fit_hk.x[1]], color=COLORS["cobalt"], s=36, zorder=5, label="Joint LM iterate")
axes[0].set_xlabel("Convection coefficient $h$ ($\\mathrm{W/(m^2 K)}$)")
axes[0].set_ylabel("Conductivity $k$ ($\\mathrm{W/(m K)}$)")
axes[0].set_xlim(12.0, 38.0)
axes[0].set_ylim(100.0, 300.0)
axes[0].legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, fontsize=7.0)
panel_label(axes[0], "(a)", "Ex. 1: Collinear $h/k$ valley")

# Panel (b): Exercise 2 Shift of Q = 5 W feasible boundary under Hilpert h(D) ~ D^-0.4
Dg_mm = np.linspace(5.0, 15.0, 120)
Lg_mm = np.linspace(80.0, 200.0, 120)
DM, LM = np.meshgrid(Dg_mm / 1e3, Lg_mm / 1e3)


def grid_Q(h_grid):
    mm = np.sqrt(4.0 * h_grid / (k0 * DM))
    rt = h_grid / (mm * k0)
    return (
        np.sqrt(h_grid * np.pi * DM * k0 * 0.25 * np.pi * DM**2)
        * (T_b - T_inf)
        * (np.sinh(mm * LM) + rt * np.cosh(mm * LM))
        / (np.cosh(mm * LM) + rt * np.sinh(mm * LM))
    )


axes[1].contour(Dg_mm, Lg_mm, (DM / D0) ** 2 * (LM / L0), levels=[2.5, 3.74, 5.10, 6.8], colors=COLORS["muted"], linestyles=":", linewidths=0.9)
axes[1].contour(Dg_mm, Lg_mm, grid_Q(h_cal), levels=[5.0], colors=[COLORS["cobalt"]], linewidths=1.9)
axes[1].contour(Dg_mm, Lg_mm, grid_Q(h_hilpert(DM)), levels=[5.0], colors=[COLORS["crimson"]], linestyles="--", linewidths=1.9)
axes[1].scatter([D_const * 1e3], [L_const * 1e3], color=COLORS["cobalt"], s=42, zorder=5, label=f"Const. $h$ opt. ({M_const:.2f}x mass)")
axes[1].scatter([D_hilp * 1e3], [L_hilp * 1e3], color=COLORS["crimson"], marker="D", s=44, zorder=5, label=f"Hilpert $h(D)$ opt. ({M_hilp:.2f}x mass)")
axes[1].set_xlabel("Fin diameter $D$ (mm)")
axes[1].set_ylabel("Fin length $L$ (mm)")
axes[1].set_xlim(5.0, 15.0)
axes[1].set_ylim(80.0, 200.0)
axes[1].legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0)
panel_label(axes[1], "(b)", "Ex. 2: Hilpert $h(D)$ design shift")

show_figure(fig, "sol17_identifiability_and_hilpert_design")

# %% [markdown]
# **Figure S17.1.** (a) Joint $(h, k)$ least-squares objective contours illustrating dimensionless Biot/fin-parameter $m L = \sqrt{4 h L^2 / (k D)}$ collinearity. (b) Shift in optimal minimum-mass $(D, L)$ design when constant $h$ is replaced by a diameter-dependent Hilpert cross-flow correlation $h(D) \propto D^{-0.4}$.
#
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - **Why constant convection under-sizes the fin in cross-flow:** If the constant $h$ design
#   ( $D = 10.34\text{ mm}, L = 126.1\text{ mm}$ ) were placed in the Hilpert cross-flow airstream, its
#   larger diameter would lower $h$ from $24.99$ to $20.10\text{ W/(m}^2\text{ K)}$ and dissipate
#   only $4.18\text{ W}$ instead of $5.00\text{ W}$. Re-optimising with $h(D)$ pushes length up to
#   $174.2\text{ mm}$ ( $D = 10.27\text{ mm}$, $h = 20.16\text{ W/(m}^2\text{ K)}$ ), requiring
#   $5.10\times$ baseline mass ( $+36.2\text{ \%}$ heavier than constant $h$ ).
#
# ### How to Read the Verification Figure
#
# - **Panel (a) — Exercise 1 collinear valley:** The deep blue minimum of $\log_{10}(\mathrm{SSR})$
#   forms an unbroken straight trough along the dashed line $k = 8 h$ ( $h / k = 0.125$ ). Both the
#   true parameter star $(25, 200)$ and the unconstrained joint fit $(19.4, 154.9)$ achieve identical
#   minimum residual sum of squares along that ray.
# - **Panel (b) — Exercise 2 boundary shift:** Accounting for $h(D) \propto D^{-0.4}$ shifts the
#   $Q = 5.0\text{ W}$ boundary upward from the solid cobalt curve to the dashed crimson curve,
#   moving the tangent minimum-mass design from $(10.34, 126.1)\text{ mm}$ (`3.74x`) to
#   $(10.27, 174.2)\text{ mm}$ (`5.10x`).
#
# ---
#
# ## Exercise 3 — [Extend] Direct Finite-Difference Simulation Inside Optimisation
#
# ### Problem Goal and Engineering Strategy
#
# We replace `Q_fin_exact` inside the Augmented Lagrangian constraint by `Q_fd_2nd(D, L, n=400)`,
# which calls `bvp.linear_fd` at every BFGS trial point and extracts base heat flow via the
# second-order three-point difference $(-3\theta_0 + 4\theta_1 - \theta_2) / (2\Delta x)$, proving
# that a verified numerical BVP solver can drive gradient-based constrained optimisation directly
# when closed-form formulas do not exist.
#
# ### Step-by-Step Mathematical Derivation
#
# Expanding $\theta_1 = \theta(0) + \Delta x \theta'(0) + \frac{\Delta x^2}{2}\theta''(0) + \frac{\Delta x^3}{6}\theta'''(0) + O(\Delta x^4)$
# and $\theta_2 = \theta(0) + 2\Delta x \theta'(0) + 2\Delta x^2 \theta''(0) + \frac{4\Delta x^3}{3}\theta'''(0) + O(\Delta x^4)$,
# forming $4\theta_1 - \theta_2 - 3\theta_0$ cancels $\theta''(0)$ identically:
#
# $$
# \frac{-3\theta_0 + 4\theta_1 - \theta_2}{2\Delta x} = \theta'(0) - \frac{\Delta x^2}{3}\theta'''(0) + O(\Delta x^3)
# $$
#
# At $n = 400$ ( $\Delta x = 2.5\times 10^{-4}\text{ m}$ ), both the nodal $\theta_i$ error and the
# boundary slope truncation are $O(10^{-6})$, yielding smooth objective/constraint evaluations for
# finite-difference BFGS gradients.

# %%
def Q_fd_2nd(D: float, L: float, h_val: float = h_cal, n_int: int = 400) -> float:
    m2 = 4.0 * h_val / (k0 * D)
    _, th = bvp.linear_fd(
        lambda s: 0.0 * s,
        lambda s: m2 + 0.0 * s,
        lambda s: 0.0 * s,
        0.0,
        L,
        (T_b - T_inf, None),
        n_int,
        robin=(None, (h_val, k0, 0.0)),
    )
    dx = L / n_int
    dth0 = (-3.0 * th[0] + 4.0 * th[1] - th[2]) / (2.0 * dx)
    return float(-k0 * (0.25 * np.pi * D**2) * dth0)


Q0_ex = Q_fin_exact(D0, L0, h_cal)
Q0_fd = Q_fd_2nd(D0, L0, h_cal, n_int=400)
rel_flux_err = abs(Q0_fd - Q0_ex) / Q0_ex

cons_fd = [
    lambda z: 1.0 - Q_fd_2nd(*var_DL(z)) / 5.0,
    lambda z: var_DL(z)[1] / 0.200 - 1.0,
    lambda z: 1.0 - var_DL(z)[0] / 0.003,
]
res_fd_opt = opt.augmented_lagrangian(mass_rel, [0.0, 0.0], ineq=cons_fd, mu=10.0)
D_fd_opt, L_fd_opt = var_DL(res_fd_opt["x"])

rel_D_diff = abs(D_fd_opt - D_const) / D_const
rel_L_diff = abs(L_fd_opt - L_const) / L_const

assert rel_flux_err < 5e-6
assert max(rel_D_diff, rel_L_diff) < 5e-4

table(
    [
        ("Analytic cosh/sinh model", Q0_ex, D_const * 1e3, L_const * 1e3),
        ("Finite-difference BVP (n=400, 3-pt flux)", Q0_fd, D_fd_opt * 1e3, L_fd_opt * 1e3),
    ],
    ["Forward Thermal Model", "Tested Fin Q (W)", "Optimal D (mm)", "Optimal L (mm)"],
    fmt="%.6f",
)
print(
    f"\nTested fin flux discrepancy: {rel_flux_err:.2e} relative.\n"
    f"Optimal design shift (FD vs analytic): dD/D = {100*rel_D_diff:.4f} %, dL/L = {100*rel_L_diff:.4f} %."
)

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - **Simulation-driven design verified to five digits:** At $400$ intervals, `Q_fd_2nd` matches the
#   analytic heat flow on the tested fin to `2.08e-6` relative (`2.257226` versus `2.257231 W`), and
#   the Augmented Lagrangian optimiser converges to `(10.3382 mm, 126.142 mm)` — within
#   `0.0006 %` of the analytical optimum. Replacing the uniform-area ODE inside `Q_fd_2nd` with
#   tapered variable-area or radiative `bvp.nonlinear_fd` models immediately generalises this
#   optimiser to fins with no closed-form solution.
