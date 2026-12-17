# %% [markdown]
# # 08 · Worked Solutions — Least Squares, Parameter Estimation, and Uncertainty Quantification
#
# These self-study worked solutions accompany the three end-of-chapter exercises in
# [Chapter 08](../notebooks/08_least_squares_and_data_fitting.ipynb). Each exercise sets out the
# physical estimation goal, derives the sensitivity and covariance relations step by step, executes
# self-verifying Python code with `assert` checks, and interprets the printed diagnostics and
# verification figure.

# %%
from engnumeric import eigen, optimize as opt, ode, datasets

ss = pd.read_csv(datasets.path("stress_strain.csv"), comment="#")
sig_all, eps_all = ss.stress_MPa.to_numpy(), ss.strain.to_numpy()

kin = pd.read_csv(datasets.path("reaction_kinetics.csv"), comment="#")
t_obs, data_kin = kin.t_min.to_numpy(), kin[["CA", "CB", "CC"]].to_numpy()


def fd_jacobian(res_fn, p_vec: np.ndarray, h_rel: float = 1e-6) -> np.ndarray:
    """Forward finite-difference sensitivity Jacobian d r / d p."""
    p_arr = np.asarray(p_vec, dtype=float)
    r0 = res_fn(p_arr)
    cols = []
    for j in range(len(p_arr)):
        step = h_rel * max(1.0, abs(p_arr[j]))
        dp = np.zeros_like(p_arr)
        dp[j] = step
        cols.append((res_fn(p_arr + dp) - r0) / step)
    return np.column_stack(cols)

# %% [markdown]
# ## Exercise 1 — [Verify] Three-Parameter Ramberg–Osgood Fit with Young's Modulus Free
#
# ### Problem Goal and Engineering Strategy
#
# We refit `stress_strain.csv` freeing Young's modulus $E$ (in $\text{GPa}$ ) alongside $(\sigma_y, n)$
# from initial guess `[300.0, 8.0, 180.0]`, inspect the $3 \times 3$ covariance standard errors and
# correlation matrix, and then repeat the fit using only plastic-knee data ( $\sigma \ge 300\text{ MPa}$ )
# to quantify how low-stress elastic measurements anchor $E$.
#
# ### Step-by-Step Mathematical Derivation
#
# With $\boldsymbol{\theta} = [\sigma_y, n, E_{\text{GPa}}]^{\mathsf{T}}$ and relative residual
#
# $$
# r_i(\boldsymbol{\theta}) = \frac{1}{\varepsilon_i}\left[\frac{\sigma_i}{10^3 E_{\text{GPa}}} + 0.002\left(\frac{\sigma_i}{\sigma_y}\right)^n - \varepsilon_i\right]
# $$
#
# examine the scaled sensitivity column for $E_{\text{GPa}}$ in two asymptotic regimes:
#
# - **Elastic regime (low stress below yield):** For $\sigma_i \ll \sigma_y$ where $\varepsilon_i \approx \sigma_i / (10^3 E)$,
#   $\partial r_i / \partial E_{\text{GPa}} = -\sigma_i / (10^3 E_{\text{GPa}}^2 \varepsilon_i) \approx -1 / E_{\text{GPa}}$,
#   whereas $\partial r_i / \partial \sigma_y$ and $\partial r_i / \partial n$ carry the tiny factor
#   $(\sigma_i / \sigma_y)^n \ll 10^{-4}$ and virtually vanish. Thus relative residuals give every
#   low-stress elastic point full $\mathcal{O}(1 / E)$ leverage on $E_{\text{GPa}}$ orthogonally to
#   $(\sigma_y, n)$.
# - **Plastic regime (300 MPa and above only):** Once purely elastic points are removed, elastic
#   and plastic strains overlap and trade off, causing $[(\mathbf{J}^{\mathsf{T}}\mathbf{J})^{-1}] _ {33}$
#   to swell dramatically.

# %%
def fit_ro_3param(sig_sub: np.ndarray, eps_sub: np.ndarray):
    res_fn = lambda p: (sig_sub / (p[2] * 1e3) + 0.002 * ((sig_sub / p[0]) ** p[1]) - eps_sub) / eps_sub  # noqa: E731
    fit = opt.levenberg_marquardt(res_fn, [300.0, 8.0, 180.0], lambda p: fd_jacobian(res_fn, p), tol=1e-10)
    J = fd_jacobian(res_fn, fit.x)
    r = res_fn(fit.x)
    cov = float((r @ r) / (len(r) - 3)) * np.linalg.inv(J.T @ J)
    se = np.sqrt(np.diag(cov))
    corr = cov / np.outer(se, se)
    return fit, se, corr


fit_full, se_full, corr_full = fit_ro_3param(sig_all, eps_all)
mask_hi = sig_all >= 300.0
fit_hi, se_hi, corr_hi = fit_ro_3param(sig_all[mask_hi], eps_all[mask_hi])

assert fit_full.converged and fit_hi.converged
assert se_full[2] < 0.6 and corr_full[0, 1] > 0.85 and abs(corr_full[0, 2]) < 0.45
assert se_hi[2] > 5.5 * se_full[2]

ro3_rows = [
    ("Full dataset (20..480 MPa, m=24)", fit_full.x[0], se_full[0], fit_full.x[1], se_full[1], fit_full.x[2], se_full[2]),
    ("Plastic knee (>=300 MPa, m=10)", fit_hi.x[0], se_hi[0], fit_hi.x[1], se_hi[1], fit_hi.x[2], se_hi[2]),
]
table(ro3_rows, ["Dataset subset", "sigma_y (MPa)", "SE(sigma_y)", "n (-)", "SE(n)", "E (GPa)", "SE(E)"], fmt="%.3f")
print("\nFull-dataset parameter correlation matrix [sigma_y, n, E]:\n", np.round(corr_full, 3))

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - **Full-range data decouples Young's modulus from yield parameters:** With 14 elastic/transition points below $300\text{ MPa}$
#   weighted relatively, $E = 199.36 \pm 0.49\text{ GPa}$ recovers the true $200\text{ GPa}$ modulus
#   tightly with modest cross-correlations, while
#   $\sigma_y$ and $n$ correlate strongly (`+0.88`) because raising $\sigma_y$ and steepening $n$
#   rotate the plastic power law similarly around $\sigma \approx \sigma_y$.
# - **Truncating the elastic range inflates standard error on E more than six-fold:** Dropping $\sigma < 300\text{ MPa}$
#   blows $\mathrm{SE}(E)$ up from `0.486 GPa` to `2.994 GPa` (and doubles $\mathrm{SE}(\sigma_y)$ from
#   `0.24 MPa` to `0.50 MPa`), explaining why tensile testing standards mandate dedicated low-strain
#   extensometer data to determine $E$.
#
# ---
#
# ## Exercise 2 — [Diagnose] Experimental Identifiability of $A \to B \to C$ Kinetics via Jacobian SVD
#
# ### Problem Goal and Engineering Strategy
#
# Evaluating the batch reactor sensitivity Jacobian $\mathbf{J}(\mathbf{k} _ {\text{true}})$ at
# $\mathbf{k} _ {\text{true}} = [0.80, 0.25]\text{ min}^{-1}$, we compute singular values $(\sigma_1, \sigma_2)$
# across three measurement designs — $C_A$ only, $C_C$ only, and $(C_A, C_B, C_C)$ jointly — to test
# identifiability before fitting noisy data.
#
# ### Step-by-Step Mathematical Derivation
#
# Solving $\dot{C} _ A = -k_1 C_A$, $\dot{C} _ B = k_1 C_A - k_2 C_B$, $C_A + C_B + C_C = C _ {A0}$ with
# $[C_A(0), C_B(0), C_C(0)] = [1, 0, 0]$ for $k_1 \neq k_2$ gives exact concentrations:
#
# $$
# C_A(t) = e^{-k_1 t}, \qquad C_B(t) = \frac{k_1}{k_2 - k_1}\bigl(e^{-k_1 t} - e^{-k_2 t}\bigr), \qquad C_C(t) = 1 - \frac{k_2 e^{-k_1 t} - k_1 e^{-k_2 t}}{k_2 - k_1}
# $$
#
# Taking partial derivatives with respect to $(k_1, k_2)$ reveals two structural traps:
#
# 1. **Observing reactant A only:** $\partial C_A / \partial k_2 \equiv 0$ for all $t \ge 0$. Column 2
#    of $\mathbf{J}$ is identically zero, so $\sigma_2(\mathbf{J}) = 0$ and $k_2$ is strictly
#    unidentifiable.
# 2. **Observing product C only:** Notice that $C_C(t; k_1, k_2) = C_C(t; k_2, k_1)$ is completely
#    **symmetric under swapping rate constants** (creating bimodal global ambiguity unless
#    one knows $k_1 > k_2$ ), and its two sensitivity columns have nearly parallel S-shaped profiles,
#    suppressing $\sigma_2 / \sigma_1$. Measuring $C_B(t)$ breaks exchange symmetry because $C_B$'s
#    amplitude prefactor $k_1 / (k_2 - k_1)$ is asymmetric in $(k_1, k_2)$.

# %%
def simulate_abc(k_vec: np.ndarray) -> np.ndarray:
    rhs = lambda _t, c: np.array([-k_vec[0] * c[0], k_vec[0] * c[0] - k_vec[1] * c[1], k_vec[1] * c[1]])  # noqa: E731
    return ode.solve_fixed(rhs, (0.0, 20.0), [1.0, 0.0, 0.0], 0.05, "rk4")["y"][::20]


k_true = np.array([0.80, 0.25])
ident_rows = []
sv_by_design = {}
for cols, label in (([0], "C_A(t) only"), ([2], "C_C(t) only"), ([0, 1, 2], "All three (C_A, C_B, C_C)")):
    res_sub = lambda kv, cols=cols: (simulate_abc(kv)[:, cols] - data_kin[:, cols]).ravel()  # noqa: E731
    J_sub = fd_jacobian(res_sub, k_true)
    _, sv, _ = eigen.svd(J_sub)
    sv_by_design[label] = sv
    ratio = float(sv[1] / sv[0])
    cond_j = np.inf if sv[1] < 1e-14 else float(sv[0] / sv[1])
    ident_rows.append((label, float(sv[0]), float(sv[1]), ratio, cond_j))

assert sv_by_design["C_A(t) only"][1] < 1e-14
assert sv_by_design["All three (C_A, C_B, C_C)"][1] > 4.0 * sv_by_design["C_C(t) only"][1]

table(ident_rows, ["Measured species", "sigma_1(J)", "sigma_2(J)", "sigma_2 / sigma_1", "cond_2(J)"], fmt="%.4g")

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - **`C_A(t) only` (`sigma_2 = 0`, `cond_2 = inf`):** Confirmed analytically — downstream decay of $B$
#   never feeds back into irreversible $A \to B$, so $\mathbf{J}^{\mathsf{T}}\mathbf{J}$ is singular.
# - **`C_C(t) only` versus `All three`:** Observing only product $C_C$ leaves a weak minor singular
#   value `sigma_2 = 0.1723` ( $\kappa_2(\mathbf{J}) = 22.63$, plus global $k_1 \leftrightarrow k_2$
#   exchange ambiguity), whereas measuring all three species boosts `sigma_2` more than five-fold to `0.8966`
#   and tightens $\kappa_2(\mathbf{J})$ to `6.13`.
#
# ---
#
# ## Exercise 3 — [Extend] Levenberg–Marquardt Solver from Scratch with Adaptive Marquardt Damping
#
# ### Problem Goal and Engineering Strategy
#
# We implement `levenberg_marquardt_scratch` directly from equation (8.3) in pure NumPy, compare its
# parameter trajectory from the poor start $\mathbf{p} _ 0 = [150.0\text{ MPa}, 3.0]$ against undamped
# Gauss–Newton and `optimize.levenberg_marquardt`, and plot both the 2D optimization trajectory and
# kinetic singular-value spectra in a two-panel verification figure.
#
# ### Step-by-Step Mathematical Derivation
#
# At parameter vector $\mathbf{p} _ k$ with residual $\mathbf{r} _ k = \mathbf{r}(\mathbf{p} _ k)$, cost
# $C_k = \mathbf{r} _ k^{\mathsf{T}}\mathbf{r} _ k$, and Jacobian $\mathbf{J} _ k$, forming
# $\mathbf{A} _ k = \mathbf{J} _ k^{\mathsf{T}}\mathbf{J} _ k$ and $\mathbf{g} _ k = \mathbf{J} _ k^{\mathsf{T}}\mathbf{r} _ k$
# defines the damped trial step $\Delta\mathbf{p} = -(\mathbf{A} _ k + \lambda_k \operatorname{diag}(\mathbf{A} _ k))^{-1}\mathbf{g} _ k$.
# When $\mathbf{p} _ 0 = [150, 3]$ sits deep inside an artificial plastic regime where
# $(480 / 150)^3 \approx 32.8$, an undamped Gauss–Newton step relies purely on local linearisation
# without step-length control (taking a cautious chord to $[204.24, 3.21]$ on relative residuals here,
# yet risking unguarded overshoots across high-curvature knees), whereas Marquardt's rejected-step loop
# multiplies $\lambda \leftarrow 4\lambda$ whenever a trial step increases cost or leaves the positive
# parameter orthant, then divides $\lambda \leftarrow \lambda / 3$ to recover fast local convergence.

# %%
def levenberg_marquardt_scratch(
    residual_fn, x0, jac_fn, lam0: float = 1e-3, tol: float = 1e-10, maxiter: int = 500
) -> dict:
    """Pure-NumPy Levenberg-Marquardt nonlinear least-squares solver."""
    x = np.array(x0, dtype=float)
    lam = float(lam0)
    r = residual_fn(x)
    cost = float(r @ r)
    history = [x.copy()]
    for k in range(1, maxiter + 1):
        J = jac_fn(x)
        A = J.T @ J
        d_floor = 1e-12 * max(float(np.max(np.diag(A))), 1e-30)
        step = np.linalg.solve(A + lam * np.diag(np.diag(A) + d_floor), -(J.T @ r))
        x_try = x + step
        if np.any(x_try <= 0.0):  # reject unphysical non-positive yield stress or exponent
            lam *= 4.0
            continue
        r_new = residual_fn(x_try)
        cost_new = float(r_new @ r_new)
        if np.isfinite(cost_new) and cost_new < cost:
            x, r, cost, lam = x_try, r_new, cost_new, lam / 3.0
            history.append(x.copy())
            if float(np.linalg.norm(step)) <= tol * max(1.0, float(np.linalg.norm(x))):
                return {"x": x, "converged": True, "iterations": k, "history": np.array(history)}
        else:
            lam *= 4.0
    return {"x": x, "converged": False, "iterations": maxiter, "history": np.array(history)}


E_fixed = 200e3
res_ro2 = lambda p: (sig_all / E_fixed + 0.002 * ((sig_all / p[0]) ** p[1]) - eps_all) / eps_all  # noqa: E731
jac_ro2 = lambda p: fd_jacobian(res_ro2, p)  # noqa: E731

# Check what undamped Gauss-Newton does on step 1 from [150.0, 3.0]
gn_step1 = np.linalg.lstsq(jac_ro2(np.array([150.0, 3.0])), -res_ro2(np.array([150.0, 3.0])), rcond=None)[0]
p_gn_after1 = np.array([150.0, 3.0]) + gn_step1

lm_my = levenberg_marquardt_scratch(res_ro2, [150.0, 3.0], jac_ro2, tol=1e-10)
lm_lib = opt.levenberg_marquardt(res_ro2, [150.0, 3.0], jac_ro2, tol=1e-10)

assert lm_my["converged"]
assert np.allclose(lm_my["x"], lm_lib.x, rtol=1e-9, atol=1e-9)

print(
    f"Undamped Gauss-Newton 1st step from [150, 3] moves to {np.round(p_gn_after1, 2).tolist()} "
    f"(cost changes from {float(res_ro2([150.0, 3.0]) @ res_ro2([150.0, 3.0])):.1f} to "
    f"{float(res_ro2(p_gn_after1) @ res_ro2(p_gn_after1)) if np.all(p_gn_after1 > 0) else np.nan:.1f})\n"
    f"Scratch LM from [150, 3]: sigma_y = {lm_my['x'][0]:.6f} MPa, n = {lm_my['x'][1]:.6f} ({lm_my['iterations']} steps)\n"
    f"Library LM from [150, 3]: sigma_y = {lm_lib.x[0]:.6f} MPa, n = {lm_lib.x[1]:.6f} (max |diff| = {np.max(np.abs(lm_my['x'] - lm_lib.x)):.2e})"
)

# %%
fig, axes = figure(1, 2)

# Panel (a): Exercise 3 scratch Levenberg-Marquardt trajectory across Ramberg-Osgood cost contours
sy_grid = np.linspace(135.0, 405.0, 85)
n_grid = np.linspace(2.2, 14.5, 85)
SY, NG = np.meshgrid(sy_grid, n_grid)
COST_G = np.empty_like(SY)
for i in range(SY.shape[0]):
    for j in range(SY.shape[1]):
        rv = res_ro2([SY[i, j], NG[i, j]])
        COST_G[i, j] = np.log10(0.5 * float(rv @ rv))

cf = axes[0].contourf(SY, NG, COST_G, levels=18, cmap=JOSEY_CMAP, alpha=0.85)
fig.colorbar(cf, ax=axes[0], pad=0.02, fraction=0.046, label="$\\log_{10}\\Phi(\\sigma_y, n)$")
hist_lm = lm_my["history"]
axes[0].plot(hist_lm[:, 0], hist_lm[:, 1], "o-", color=COLORS["ink"], ms=3.8, lw=1.5, label="Scratch LM path")
axes[0].plot(150.0, 3.0, "s", color=COLORS["crimson"], ms=6.0, label="Start $(150, 3)$")
axes[0].plot(lm_my["x"][0], lm_my["x"][1], "*", color=COLORS["cobalt"], ms=9.0, label="Optimum")
axes[0].set_xlabel("Yield stress parameter $\\sigma_y$ (MPa)")
axes[0].set_ylabel("Hardening exponent $n$ (-)")
axes[0].legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.9)
panel_label(axes[0], "(a)", "Levenberg-Marquardt valley trajectory")

# Panel (b): Exercise 2 Jacobian singular values across the three kinetic measurement designs
designs_lbl = ["$C_A$ only", "$C_C$ only", "All $(C_A, C_B, C_C)$"]
x_pos = np.arange(len(designs_lbl))
s1_vals = [max(sv_by_design[k][0], 1e-16) for k in ("C_A(t) only", "C_C(t) only", "All three (C_A, C_B, C_C)")]
s2_vals = [max(sv_by_design[k][1], 1e-16) for k in ("C_A(t) only", "C_C(t) only", "All three (C_A, C_B, C_C)")]

axes[1].bar(x_pos - 0.17, s1_vals, width=0.32, color=COLORS["cobalt"], edgecolor=COLORS["ink"], lw=0.5, label="Major $\\sigma_1(\\mathbf{J})$")
axes[1].bar(x_pos + 0.17, s2_vals, width=0.32, color=COLORS["crimson"], edgecolor=COLORS["ink"], lw=0.5, label="Minor $\\sigma_2(\\mathbf{J})$")
axes[1].set_yscale("log")
axes[1].set_xticks(x_pos, designs_lbl)
axes[1].set_ylabel("Jacobian singular value (mol min / L)")
axes[1].set_ylim(1e-17, 1e4)
axes[1].legend(loc="upper left", fontsize=7.5)
panel_label(axes[1], "(b)", "Jacobian SVD identifiability")

show_figure(fig, "sol08_lm_trajectory_and_identifiability")

# %% [markdown]
# **Figure S8.1.** (a) Damping-parameter adaptation along the curved Levenberg–Marquardt sum-of-squares valley. (b) Jacobian singular-value comparison across partial ( $C_A$ only, $C_C$ only) versus full $(C_A, C_B, C_C)$ species measurement designs.
#
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# From `[150.0, 3.0]`, our standalone `levenberg_marquardt_scratch` converges smoothly to
# `sigma_y = 349.385127 MPa, n = 11.899724`, matching `optimize.levenberg_marquardt` to `1.01e-10`.
#
# ### How to Read the Verification Figure
#
# - **Panel (a) — Levenberg–Marquardt trajectory across the Ramberg–Osgood log-cost landscape (Exercise 3):**
#   Notice the curved banana-shaped trough linking $(\sigma_y, n)$ near the optimum — the geometric
#   origin of the `+0.88` parameter correlation found in Exercise 1. Adaptive Marquardt damping steers
#   iterates cleanly from the high-cost plateau at $(150, 3)$ into the curved valley floor and down to
#   the star marker.
# - **Panel (b) — Kinetic sensitivity singular values by experimental campaign (Exercise 2):** On
#   logarithmic vertical axes, $\sigma_2(\mathbf{J})$ sits at machine zero ( $10^{-16}$ ) when only
#   $C_A$ is measured (unidentifiable $k_2$ ), rises to $0.172$ when $C_C$ is measured, and reaches $0.897$
#   when all three species including transient intermediate $C_B$ are monitored.
