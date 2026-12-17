# %% [markdown]
# # 17 · Capstone Project: Data-Driven Design and Validation of a Cooling Fin
#
# Real engineering analysis rarely invokes a single numerical algorithm in isolation. Turning raw
# laboratory measurements into a certified component design requires chaining data auditing,
# boundary-value solvers, nonlinear parameter estimation with uncertainty quantification,
# independent out-of-sample transient validation, constrained numerical optimisation, and structural
# vibration checks into one traceable workflow. In this capstone project, we analyse steady and
# transient thermocouple logs from an aluminium pin fin tested in fan-driven cross-flow
# (`fin_temperatures.csv` and `fin_transient.csv`), calibrate and validate a computational heat-sink
# model, and design the lightest pin fin capable of dissipating $5.0\text{ W}$ without resonating
# against the cooling fan's $150\text{ Hz}$ blade-pass excitation.
#
# **Prerequisites:** Nonlinear least squares and parameter covariance (Chapter 08), constrained
# Augmented Lagrangian optimisation (Chapter 11), stiff BDF integration and Method of Lines
# (Chapter 13), ghost-point Robin BVPs (Chapter 14), and Hermite cubic beam FEM (Chapter 16).
#
# **Estimated time:** 120 min.

# %%
from engnumeric import bvp, datasets, fem, ode, optimize as opt

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Audit and repair experimental sensor logs** (`fin_temperatures.csv`) with a transparent,
#    reproducible provenance record separating disconnected sensor dropouts from unit-conversion
#    faults before fitting physical models.
# 2. **Embed a verified finite-difference BVP solver inside Levenberg-Marquardt regression** to
#    infer the convective heat-transfer coefficient $\hat{h}$ alongside its Jacobian standard error
#    and $95\text{ \%}$ confidence interval.
# 3. **Validate the calibrated steady parameter out of sample** against transient warm-up
#    measurements (`fin_transient.csv`) by integrating the stiff Method-of-Lines heat equation with
#    second-order BDF2 at over $130$ times the explicit stability step limit.
# 4. **Synthesize a minimum-mass thermal-structural component design** via log-scaled Augmented
#    Lagrangian optimisation ( $Q \ge 5.0\text{ W}$, $L \le 200\text{ mm}$, $D \ge 3.0\text{ mm}$ ),
#    certify its cantilever resonance margin via Hermite cubic FEM, and document modeling caveats in
#    an auditable engineering report.
#
# ### Engineering Context
#
# A thermal test rig mounts a cylindrical $6061$ aluminium alloy pin fin (diameter
# $D_0 = 6.0\text{ mm}$, length $L_0 = 100.0\text{ mm}$, thermal conductivity
# $k = 200\text{ W/(m K)}$, density $\rho = 2700\text{ kg/m}^3$, specific heat
# $c_p = 900\text{ J/(kg K)}$, Young's modulus $E = 70\text{ GPa}$ ) onto an $80.0~^\circ\text{C}$
# heated copper base inside a $20.0~^\circ\text{C}$ ducted fan airstream:
#
# - **Test campaign 1 (`fin_temperatures.csv`):** Eleven thermocouples spaced every $10\text{ mm}$
#   from $x = 0$ to $100\text{ mm}$ record steady-state temperatures, subject to $\sim 0.15\text{ K}$
#   measurement noise and two realistic data-acquisition faults.
# - **Test campaign 2 (`fin_transient.csv`):** After stepping the base from $20~^\circ\text{C}$ to
#   $80~^\circ\text{C}$ at $t = 0$, the tip thermocouple records $61$ warm-up samples over
#   $900\text{ s}$ (noise $\sim 0.10\text{ K}$ ).
# - **Design mandate:** Scale $(D, L)$ to dissipate at least $Q_{\text{req}} = 5.0\text{ W}$ using
#   minimum aluminium mass while keeping $L \le 200\text{ mm}$, $D \ge 3.0\text{ mm}$, and the
#   fundamental cantilever bending frequency safely above $2 \times f_{\text{fan}} = 300\text{ Hz}$
#   (fan blade-pass frequency $f_{\text{fan}} = 150\text{ Hz}$ ).
#
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Steady Fin BVP, Analytic Benchmark, and Inverse Parameter Covariance
#
# For a uniform circular pin fin of cross-sectional area $A_c = \pi D^2 / 4$ and perimeter
# $P = \pi D$, excess temperature $\theta(x) = T(x) - T_\infty$ obeys the Robin BVP:
#
# $$
# \theta''(x) = m^2 \theta(x), \qquad \theta(0) = \theta_b = T_b - T_\infty, \qquad k \theta'(L) + h \theta(L) = 0, \qquad m = \sqrt{\frac{4 h}{k D}} \tag{17.1}
# $$
#
# With tip Biot ratio $r_t = h / (m k)$, equation (17.1) admits the exact analytical profile and
# base heat transfer rate $Q(D, L, h) = -k A_c \theta'(0)$:
#
# $$
# \theta_{\text{exact}}(x) = \theta_b \frac{\cosh(m(L - x)) + r_t \sinh(m(L - x))}{\cosh(m L) + r_t \sinh(m L)}, \qquad Q(D, L, h) = \sqrt{h P k A_c} \theta_b \frac{\sinh(m L) + r_t \cosh(m L)}{\cosh(m L) + r_t \sinh(m L)} \tag{17.2}
# $$
#
# Given $N_{\text{obs}}$ cleaned steady thermocouple readings $(x_i, T_{\text{obs},i})$, we estimate
# $h$ by minimising $\frac{1}{2}\sum_{i=1}^{N_{\text{obs}}} r_i(h)^2$ where
# $r_i(h) = T_{\text{FD}}(x_i; h) - T_{\text{obs},i}$. At the converged Levenberg-Marquardt optimum
# $\hat{h}$ with sensitivity vector $J_i = \partial r_i / \partial h$, unbiased residual variance
# and asymptotic parameter standard error follow from linearised Gauss-Markov theory:
#
# $$
# s^2 = \frac{\mathbf{r}(\hat{h})^{\mathsf{T}}\mathbf{r}(\hat{h})}{N_{\text{obs}} - 1}, \qquad \operatorname{SE}(\hat{h}) = \sqrt{\frac{s^2}{\mathbf{J}^{\mathsf{T}}\mathbf{J}}} \tag{17.3}
# $$
#
# ### Stiff Method-of-Lines Transient Validation
#
# During transient warm-up, axial conduction and lateral convection govern $T(x, t)$ on
# $x \in (0, L_0]$:
#
# $$
# \frac{\partial T}{\partial t} = \alpha \frac{\partial^2 T}{\partial x^2} - \beta (T - T_\infty), \qquad \alpha = \frac{k}{\rho c_p}, \qquad \beta = \frac{4 h}{\rho c_p D_0} \tag{17.4}
# $$
#
# Discretising $x_j = j\Delta x$ ( $j = 1, \dots, n_x$, $\Delta x = L_0 / n_x$ ) with $T_0 = T_b$
# and ghost-point tip $T_{n_x + 1} = T_{n_x - 1} - \frac{2\Delta x \hat{h}}{k}(T_{n_x} - T_\infty)$
# yields the linear Method-of-Lines ODE system $\dot{\mathbf{u}} = \mathbf{J} _ m \mathbf{u} + \mathbf{b}$,
# whose eigenvalues span from $-\beta - O(\alpha / L_0^2)$ down to $\approx -4\alpha / \Delta x^2$.
#
# ### Log-Scaled Minimum-Mass Optimisation and Cantilever Resonance
#
# Mapping positive geometry variables via dimensionless log coordinates
# $(D, L) = (D_{\text{ref}} e^{z_1}, L_{\text{ref}} e^{z_2})$ keeps iterates strictly positive and
# order-unity during unconstrained BFGS inner loops of the Augmented Lagrangian solver:
#
# $$
# \min_{\mathbf{z} \in \mathbb{R}^2} \frac{M(\mathbf{z})}{M_{\text{ref}}} = \left(\frac{D}{D_{\text{ref}}}\right)^2 \left(\frac{L}{L_{\text{ref}}}\right) \quad \text{s.t.} \quad 1 - \frac{Q(D, L, \hat{h})}{Q_{\text{req}}} \le 0, \quad \frac{L}{L_{\max}} - 1 \le 0, \quad 1 - \frac{D}{D_{\min}} \le 0 \tag{17.5}
# $$
#
# Finally, for a clamped-free circular cylinder ( $I = \pi D^4 / 64$, $A_c = \pi D^2 / 4$, so
# $\sqrt{I / A_c} = D / 4$ ), the exact Euler-Bernoulli fundamental bending frequency is
#
# $$
# f_1 = \frac{(1.875104)^2}{2\pi L^2}\sqrt{\frac{E I}{\rho A_c}} = \frac{(1.875104)^2 D}{8\pi L^2}\sqrt{\frac{E}{\rho}} \tag{17.6}
# $$
#
# | Symbol | Meaning | Units / Baseline Value |
# | :--- | :--- | :--- |
# | $D_0, L_0, D_{\text{opt}}, L_{\text{opt}}$ | Tested baseline and mass-optimal fin diameter and length | $\text{m}$ ( $6\text{ mm}, 100\text{ mm}$ ) |
# | $k, \rho, c_p, E$ | Aluminium 6061 conductivity, density, heat capacity, Young's modulus | $200\text{ W/(m K)}$, $2700\text{ kg/m}^3$, $900\text{ J/(kg K)}$, $70\text{ GPa}$ |
# | $\hat{h}, \operatorname{SE}(\hat{h}), s$ | Fitted convection coefficient, standard error, and residual SD | $\text{W/(m}^2\text{ K)}$, $\text{W/(m}^2\text{ K)}$, $\text{K}$ |
# | $\alpha, \beta, \mathbf{J} _ m$ | Thermal diffusivity, lateral cooling rate, and $n_x \times n_x$ MOL Jacobian | $\text{m}^2\text{/s}$, $\text{s}^{-1}$, $\text{s}^{-1}$ |
# | $\eta_f, f_1, f_{\text{fan}}$ | Fin thermal efficiency, fundamental cantilever frequency, fan tone | $(-)$, $\text{Hz}$, $150\text{ Hz}$ |
#
# ### Worked Arithmetic Example
#
# Before executing the computational pipeline, check three physical scales by hand:
#
# 1. **Kelvin unit repair in `fin_temperatures.csv`:**
#    Channel 5 at $x = 40\text{ mm}$ reads `340.96`, exceeding the $80~^\circ\text{C}$ base;
#    converting from kelvin gives $340.96 - 273.15 = 67.81~^\circ\text{C}$, sitting smoothly between
#    Channel 4 ( $70.34~^\circ\text{C}$ ) and Channel 6 ( $65.65~^\circ\text{C}$ ).
# 2. **Method-of-Lines stiffness on** $n_x = 40$ intervals ( $\Delta x = 2.5\times 10^{-3}\text{ m}$ ):
#    $\alpha = 200 / (2700 \times 900) = 8.2305\times 10^{-5}\text{ m}^2\text{/s}$, so the fastest
#    diffusive eigenvalue is $\lambda_{\min} \approx -4\alpha / \Delta x^2 = -52.68\text{ s}^{-1}$.
#    Forward Euler stability requires $\Delta t \le 2 / 52.68 = 0.0380\text{ s}$ ( $> 23{,}700$ steps
#    for $900\text{ s}$ ), whereas $A$ stable BDF2 integrates cleanly at $\Delta t = 5.0\text{ s}$
#    ( $180$ steps — a $131$ fold step enlargement).
# 3. **Tested fin bending resonance check:**
#    Equation (17.6) gives $f_1 = \frac{3.5160 \times 0.006}{8\pi (0.10)^2}\sqrt{70\times 10^9 / 2700} = 427.4\text{ Hz}$,
#    providing a $427.4 / 150 = 2.85\times$ margin above fan excitation.

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# Why do thermocouples near the tip govern the precision of $\hat{h}$ while the base thermocouple
# contributes zero Fisher information? Below we audit `fin_temperatures.csv`, wrap `bvp.linear_fd`
# inside a pure-NumPy damped Gauss-Newton (Levenberg-Marquardt) loop, inspect the local sensitivity
# profile $J_i = \partial T(x_i) / \partial h$, and verify exact agreement with
# `opt.levenberg_marquardt`.

# %%
k_al, D0, L0, T_inf, T_b = 200.0, 0.006, 0.100, 20.0, 80.0
rho_al, cp_al, E_al, f_fan = 2700.0, 900.0, 70e9, 150.0

raw_fin = pd.read_csv(datasets.path("fin_temperatures.csv"), comment="#")
clean_log = []
mask_dead = raw_fin["T_C"] < -100.0
for _, row in raw_fin[mask_dead].iterrows():
    clean_log.append(f"TC {int(row.thermocouple)} (x={row.x_mm:.0f} mm): {row.T_C:.1f} disconnected dropout -> removed")
fin_df = raw_fin[~mask_dead].copy()

mask_kelvin = fin_df["T_C"] > 200.0
for _, row in fin_df[mask_kelvin].iterrows():
    clean_log.append(
        f"TC {int(row.thermocouple)} (x={row.x_mm:.0f} mm): {row.T_C:.2f} K unit fault -> {row.T_C - 273.15:.2f} degC"
    )
fin_df.loc[mask_kelvin, "T_C"] -= 273.15

x_obs = fin_df["x_mm"].to_numpy() / 1000.0
T_obs = fin_df["T_C"].to_numpy()


def fin_profile_fd(h_val: float, D: float = D0, L: float = L0, n_int: int = 100, x_eval=None) -> np.ndarray:
    """Steady convective-tip pin-fin temperature T(x) via second-order ghost-point finite differences."""
    m2 = 4.0 * h_val / (k_al * D)
    xs, th = bvp.linear_fd(
        lambda s: 0.0 * s,
        lambda s: m2 + 0.0 * s,
        lambda s: 0.0 * s,
        0.0,
        L,
        (T_b - T_inf, None),
        n_int,
        robin=(None, (h_val, k_al, 0.0)),
    )
    return T_inf + (th if x_eval is None else np.interp(x_eval, xs, th))


def scratch_lm_scalar_h(h_init: float = 10.0, dh: float = 1e-4, tol: float = 1e-10) -> dict:
    """Pure-NumPy 1-parameter Levenberg-Marquardt estimator around the FD BVP solver."""
    h_cur = float(h_init)
    lam = 1e-3
    r_cur = fin_profile_fd(h_cur, x_eval=x_obs) - T_obs
    cost = float(r_cur @ r_cur)
    for it in range(1, 100):
        J_vec = (fin_profile_fd(h_cur + dh, x_eval=x_obs) - fin_profile_fd(h_cur - dh, x_eval=x_obs)) / (2.0 * dh)
        jtj = float(J_vec @ J_vec)
        step = -float(J_vec @ r_cur) / (jtj * (1.0 + lam))
        r_try = fin_profile_fd(h_cur + step, x_eval=x_obs) - T_obs
        cost_try = float(r_try @ r_try)
        if cost_try < cost:
            h_cur, r_cur, cost, lam = h_cur + step, r_try, cost_try, lam / 3.0
            if abs(step) <= tol * max(1.0, abs(h_cur)):
                J_fin = (fin_profile_fd(h_cur + dh, x_eval=x_obs) - fin_profile_fd(h_cur - dh, x_eval=x_obs)) / (2.0 * dh)
                return {"h": h_cur, "J": J_fin, "r": r_cur, "iterations": it}
        else:
            lam *= 4.0
    raise RuntimeError("LM did not converge")


res_fn = lambda p: fin_profile_fd(p[0], x_eval=x_obs) - T_obs  # noqa: E731
jac_fn = lambda p, dh=1e-4: ((fin_profile_fd(p[0] + dh, x_eval=x_obs) - fin_profile_fd(p[0] - dh, x_eval=x_obs)) / (2.0 * dh))[:, None]  # noqa: E731

scratch_fit = scratch_lm_scalar_h(10.0)
lib_fit = opt.levenberg_marquardt(res_fn, [10.0], jac_fn, tol=1e-10)

assert len(x_obs) == 10 and np.isclose(T_obs[4], 67.81, atol=1e-12)
assert abs(scratch_fit["h"] - lib_fit.x[0]) < 1e-9
assert abs(scratch_fit["J"][0]) < 1e-14 and abs(scratch_fit["J"][-1]) > 0.45
print("Data audit log:\n  " + "\n  ".join(clean_log))
print(
    f"Scratch LM vs opt.levenberg_marquardt discrepancy: {abs(scratch_fit['h'] - lib_fit.x[0]):.2e} W/(m^2 K).\n"
    f"Sensitivity dT/dh: base (x=0) = {scratch_fit['J'][0]:+.3f}, tip (x=100 mm) = {scratch_fit['J'][-1]:+.3f} K per W/(m^2 K)."
)

# %% [markdown]
# > **Numerical Watch-Outs:**
# > - **Documented data cleaning versus silent filtering:**
# >   Leaving a single kelvin entry (`340.96`) or sentinel (`-999`) inside ordinary least squares
# >   biases $\hat{h}$ by orders of magnitude, whereas silently deleting inconvenient points without
# >   physical cause constitutes data cherry-picking. Every repair must log the sensor ID, raw value,
# >   physical diagnosis, and action taken.
# > - **Step-size selection for simulation-in-the-loop Jacobians:**
# >   When differentiating a numerical BVP or ODE solver by central differences, $\delta h$ must sit
# >   well above linear-solver rounding ( $\sim 10^{-13}$ ) yet small enough that second-order
# >   curvature is negligible ( $\delta h \approx 10^{-4} h$ gives $\sim 11$ accurate Jacobian digits
# >   here).
# > - **Extrapolating constant** $h$ across geometry optimisation:
# >   Forced-convection Nusselt correlations on cylinders in cross-flow scale as
# >   $\mathrm{Nu} _ D \propto \mathrm{Re} _ D^{0.6}$, implying $h \propto D^{-0.4}$. Optimising $(D, L)$
# >   under fixed $\hat{h}$ produces a strong preliminary sizing that must be checked against
# >   diameter-dependent $h(D)$ (Exercise 2) and re-tested physically.
#
# ## 4. Library Workflow and Publication Visuals
#
# ### Solver Verification, Parameter Uncertainty, and Stiff Transient Validation
#
# Before trusting `fin_profile_fd` inside regression or design, we verify $O(\Delta x^2)$
# convergence against equation (17.2) across $n \in \{25, 50, 100, 200\}$, confirming that $n = 100$
# keeps discretisation error ( $9.91\times 10^{-5}\text{ K}$ ) more than $1{,}300$ times smaller than the
# $0.15\text{ K}$ thermocouple noise. We then compute $\hat{h}$, $\operatorname{SE}(\hat{h})$, and
# the $95\text{ \%}$ confidence interval, and validate $\hat{h}$ out of sample against the $61$ point
# transient tip record (`fin_transient.csv`) via stiff Method-of-Lines BDF2 (`ode.bdf`).

# %%
def fin_exact(x_arr: np.ndarray, h_val: float, D: float = D0, L: float = L0) -> np.ndarray:
    m = np.sqrt(4.0 * h_val / (k_al * D))
    rt = h_val / (m * k_al)
    num = np.cosh(m * (L - x_arr)) + rt * np.sinh(m * (L - x_arr))
    den = np.cosh(m * L) + rt * np.sinh(m * L)
    return T_inf + (T_b - T_inf) * num / den


verif_errs = [
    (n_v, float(np.max(np.abs(fin_profile_fd(25.0, n_int=n_v) - fin_exact(np.linspace(0.0, L0, n_v + 1), 25.0)))))
    for n_v in (25, 50, 100, 200)
]
assert verif_errs[2][1] < 1e-3 and 1.98 < np.log2(verif_errs[-2][1] / verif_errs[-1][1]) < 2.02

h_fit = float(lib_fit.x[0])
r_opt = res_fn(lib_fit.x)
J_opt = jac_fn(lib_fit.x)
s2_res = float((r_opt @ r_opt) / (len(r_opt) - 1))
se_h = float(np.sqrt(s2_res / (J_opt[:, 0] @ J_opt[:, 0])))
ci95_lo, ci95_hi = h_fit - 1.96 * se_h, h_fit + 1.96 * se_h

assert ci95_lo < 25.0 < ci95_hi
assert 0.08 < np.sqrt(s2_res) < 0.25

# Independent out-of-sample transient validation (Method of Lines + BDF2 at dt = 5.0 s)
tr_df = pd.read_csv(datasets.path("fin_transient.csv"), comment="#")
nx_mol = 40
dx_mol = L0 / nx_mol
alpha_al = k_al / (rho_al * cp_al)
beta_al = 4.0 * h_fit / (rho_al * cp_al * D0)


def mol_rhs(t_val: float, u_int: np.ndarray) -> np.ndarray:
    full_T = np.r_[T_b, u_int]
    T_ghost = full_T[-2] - 2.0 * dx_mol * (h_fit / k_al) * (full_T[-1] - T_inf)
    ext_T = np.r_[full_T, T_ghost]
    return alpha_al * (ext_T[2:] - 2.0 * ext_T[1:-1] + ext_T[:-2]) / dx_mol**2 - beta_al * (full_T[1:] - T_inf)


J_mol = np.zeros((nx_mol, nx_mol))
for i in range(nx_mol):
    J_mol[i, i] = -2.0 * alpha_al / dx_mol**2 - beta_al
    if i > 0:
        J_mol[i, i - 1] = alpha_al / dx_mol**2
    if i < nx_mol - 1:
        J_mol[i, i + 1] = alpha_al / dx_mol**2
J_mol[-1, -2] = 2.0 * alpha_al / dx_mol**2
J_mol[-1, -1] -= 2.0 * alpha_al / dx_mol * (h_fit / k_al)

eigs_mol = np.linalg.eigvals(J_mol).real
stiff_ratio = float(eigs_mol.min() / eigs_mol.max())
dt_euler_lim = float(2.0 / abs(eigs_mol.min()))

sim_tr = ode.bdf(mol_rhs, (0.0, 900.0), np.full(nx_mol, T_inf), 5.0, order=2, jac=lambda t, u: J_mol)
T_tip_pred = np.interp(tr_df["t_s"].to_numpy(), sim_tr["t"], sim_tr["y"][:, -1])
rms_tr = float(np.sqrt(np.mean((T_tip_pred - tr_df["T_tip_C"].to_numpy()) ** 2)))
t95_warmup = float(sim_tr["t"][np.argmax(sim_tr["y"][:, -1] - T_inf >= 0.95 * (sim_tr["y"][-1, -1] - T_inf))])

assert stiff_ratio > 1800.0 and 5.0 / dt_euler_lim > 125.0
assert rms_tr < 0.16

table(
    [
        ("FD solver verification error (n=100, K)", verif_errs[2][1]),
        ("Fitted convection coeff. h_hat (W/(m^2 K))", h_fit),
        ("Standard error SE(h_hat) (W/(m^2 K))", se_h),
        ("Steady thermocouple residual SD s (K)", float(np.sqrt(s2_res))),
        ("MOL stiffness ratio |lambda_min / lambda_max|", stiff_ratio),
        ("Transient out-of-sample tip RMS error (K)", rms_tr),
        ("Transient 95 % warm-up time t_95 (s)", t95_warmup),
    ],
    ["Calibration & Validation Stage", "Quantitative Value"],
    fmt="%.4g",
)
print(f"\n95 % confidence interval for h: [{ci95_lo:.2f}, {ci95_hi:.2f}] W/(m^2 K) (true generating value: 25.00).")

# %% [markdown]
# #### How to Read the Calibration and Validation Summary
#
# - **Hierarchy of errors** (`9.91e-5 K` $\ll$ `0.15 K`): At $n = 100$, the BVP solver error is
#   three orders of magnitude smaller than thermocouple scatter (`s = 0.135 K`), ensuring parameter
#   estimation reflects physical data rather than grid truncation.
# - **Zero-tuning transient validation:** Plugging the steady-only estimate
#   $\hat{h} = 24.99\text{ W/(m}^2\text{ K)}$ into the $40$ node Method-of-Lines transient model
#   predicts all $61$ warm-up tip temperatures to `0.103 K` RMS — matching the $0.10\text{ K}$
#   transient sensor noise floor without refitting a single parameter.

# %%
fig, axes = figure(1, 2)

# Panel (a): Steady thermocouple calibration and local sensitivity profile
x_fine_mm = np.linspace(0.0, L0, 200) * 1e3
axes[0].plot(x_fine_mm, fin_exact(x_fine_mm / 1e3, h_fit), "-", color=COLORS["cobalt"], lw=1.9, label=f"Fitted BVP ($\\hat{{h}} = {h_fit:.2f}\\,\\mathrm{{W/(m^2 K)}}$)")
axes[0].fill_between(
    x_fine_mm,
    fin_exact(x_fine_mm / 1e3, ci95_hi),
    fin_exact(x_fine_mm / 1e3, ci95_lo),
    color=COLORS["sky"],
    alpha=0.45,
    label="95 % parameter band ($\\pm 1.96\\,\\mathrm{SE}$)",
)
axes[0].scatter(x_obs * 1e3, T_obs, color=COLORS["crimson"], s=28, zorder=4, label="Cleaned thermocouples ($N = 10$)")
axes[0].set_xlabel("Axial position along fin $x$ (mm)")
axes[0].set_ylabel("Steady temperature $T(x)$ ($^\\circ$C)")
axes[0].set_xlim(-3.0, 103.0)
axes[0].set_ylim(58.5, 82.0)
axes[0].legend(loc="upper right", fontsize=7.2)
panel_label(axes[0], "(a)", "Steady calibration of $h$ (10 sensors)")

# Panel (b): Independent transient tip warm-up validation via stiff BDF2
axes[1].plot(sim_tr["t"], sim_tr["y"][:, -1], "-", color=COLORS["cobalt"], lw=1.9, label="Stiff MOL BDF2 ($\\Delta t = 5$ s)")
axes[1].scatter(tr_df["t_s"][::2], tr_df["T_tip_C"][::2], color=COLORS["crimson"], s=18, zorder=4, label="Transient tip test (every 2nd pt)")
axes[1].axvline(t95_warmup, ls=":", color=COLORS["plum"], lw=1.2, label=f"$t_{{95}} \\approx {t95_warmup:.0f}$ s")
axes[1].set_xlabel("Elapsed warm-up time $t$ (s)")
axes[1].set_ylabel("Tip temperature $T(L_0, t)$ ($^\\circ$C)")
axes[1].set_xlim(-15.0, 915.0)
axes[1].set_ylim(18.0, 66.0)
axes[1].legend(loc="lower right", fontsize=7.3)
panel_label(axes[1], "(b)", "Out-of-sample transient validation")

show_figure(fig, "ch17_calibration_and_transient_validation")

# %% [markdown]
# **Figure 17.1.** (a) Nonlinear least-squares calibration of convective heat-transfer coefficient $h$ and 95% confidence band on audited steady pin-fin telemetry (`fin_temperatures.csv`, synthetic data). (b) Out-of-sample stiff `BDF2` transient tip-temperature prediction validated against `fin_transient.csv`.
#
# ### Constrained Minimum-Mass Design, Resonance Check, and Traceable Report
#
# With the thermal model validated, we size $(D, L)$ to meet $Q(D, L, \hat{h}) \ge 5.0\text{ W}$,
# $L \le 200\text{ mm}$, and $D \ge 3.0\text{ mm}$ at minimum mass using
# `opt.augmented_lagrangian`, cross-check the optimal heat flow with our 3-point finite-difference
# base gradient, verify cantilever bending resonance clearance against $f_{\text{fan}} = 150\text{ Hz}$
# via `fem.beam_modes`, and emit the traceable design report.

# %%
Q_req, L_max, D_min = 5.0, 0.200, 0.003


def Q_analytic(D: float, L: float, h_val: float = h_fit) -> float:
    m = np.sqrt(4.0 * h_val / (k_al * D))
    rt = h_val / (m * k_al)
    P_per = np.pi * D
    A_cs = 0.25 * np.pi * D**2
    return float(
        np.sqrt(h_val * P_per * k_al * A_cs)
        * (T_b - T_inf)
        * (np.sinh(m * L) + rt * np.cosh(m * L))
        / (np.cosh(m * L) + rt * np.sinh(m * L))
    )


decode_DL = lambda z: (D0 * np.exp(z[0]), L0 * np.exp(z[1]))  # noqa: E731
rel_mass_fn = lambda z: (decode_DL(z)[0] / D0) ** 2 * (decode_DL(z)[1] / L0)  # noqa: E731
ineq_cons = [
    lambda z: 1.0 - Q_analytic(*decode_DL(z)) / Q_req,
    lambda z: decode_DL(z)[1] / L_max - 1.0,
    lambda z: 1.0 - decode_DL(z)[0] / D_min,
]

des_res = opt.augmented_lagrangian(rel_mass_fn, [0.0, 0.0], ineq=ineq_cons, mu=10.0)
D_opt, L_opt = decode_DL(des_res["x"])
mass_ratio_opt = float(rel_mass_fn(des_res["x"]))
m_opt = float(np.sqrt(4.0 * h_fit / (k_al * D_opt)))
eta_opt = float(np.tanh(m_opt * L_opt) / (m_opt * L_opt))

# Cross-check optimal heat flow with 400-interval FD solver and 3-point 2nd-order base flux
T_fd_opt = fin_profile_fd(h_fit, D=D_opt, L=L_opt, n_int=400)
dx_opt = L_opt / 400.0
Q_fd_3pt = float(-k_al * (0.25 * np.pi * D_opt**2) * (-3.0 * T_fd_opt[0] + 4.0 * T_fd_opt[1] - T_fd_opt[2]) / (2.0 * dx_opt))

assert abs(Q_analytic(D_opt, L_opt) - Q_req) < 1e-6
assert abs(Q_fd_3pt - Q_req) / Q_req < 1e-5
assert des_res["nu"][0] > 1.0 and des_res["nu"][1] < 1e-6 and des_res["nu"][2] < 1e-6

# Structural Hermite cubic FEM resonance check against 150 Hz fan blade-pass tone
modal_summary = {}
for label_f, Df, Lf in (("Tested baseline fin", D0, L0), ("Minimum-mass 5 W fin", D_opt, L_opt)):
    I_f = np.pi * Df**4 / 64.0
    A_f = 0.25 * np.pi * Df**2
    bm = fem.beam_modes(np.linspace(0.0, Lf, 21), E_al * I_f, rho_al * A_f, {0: "clamped"}, n_modes=2)
    f1_ex = (1.87510407**2) / (2.0 * np.pi * Lf**2) * np.sqrt((E_al * I_f) / (rho_al * A_f))
    modal_summary[label_f] = (Df * 1e3, Lf * 1e3, Q_analytic(Df, Lf), (Df / D0) ** 2 * (Lf / L0), bm["frequency_hz"][0], f1_ex, bm["frequency_hz"][0] / f_fan)

assert modal_summary["Minimum-mass 5 W fin"][4] / f_fan > 3.0

table(
    [(k_nm, *vals) for k_nm, vals in modal_summary.items()],
    ["Configuration", "D (mm)", "L (mm)", "Duty Q (W)", "Mass / M0", "FEM f1 (Hz)", "Exact f1 (Hz)", "Margin f1 / f_fan"],
    fmt="%.3f",
)

m0_grams = rho_al * (0.25 * np.pi * D0**2) * L0 * 1e3
print(
    f"\n=== TRACEABLE ENGINEERING DESIGN SUMMARY ===\n"
    f"1. Data Provenance: 10/11 steady sensors retained ({'; '.join(clean_log)}); 61 transient tip points.\n"
    f"2. Calibrated Parameter: h = {h_fit:.2f} +/- {se_h:.2f} W/(m^2 K) (95 % CI [{ci95_lo:.2f}, {ci95_hi:.2f}], s = {np.sqrt(s2_res):.3f} K).\n"
    f"3. Out-of-Sample Validation: Stiff MOL BDF2 (40 nodes, dt = 5 s) matches transient warmup to {rms_tr:.3f} K RMS.\n"
    f"4. Optimal Sizing (Q >= 5.0 W): D = {D_opt*1e3:.2f} mm, L = {L_opt*1e3:.1f} mm, mass = {mass_ratio_opt * m0_grams:.2f} g "
    f"({mass_ratio_opt:.2f}x baseline, mL = {m_opt*L_opt:.2f}, fin efficiency = {eta_opt:.2f}; 3-pt FD check Q = {Q_fd_3pt:.4f} W).\n"
    f"5. Vibration Clearance: Fundamental cantilever mode f1 = {modal_summary['Minimum-mass 5 W fin'][4]:.1f} Hz "
    f"({modal_summary['Minimum-mass 5 W fin'][6]:.2f}x above 150 Hz fan tone).\n"
    f"6. Primary Caveat: Cross-flow h scales with diameter (~ D^-0.4); prototype verification is required (see Exercise 2)."
)

# %% [markdown]
# #### How to Read the Optimal Design and Resonance Table
#
# - **Why the optimiser widens diameter by** $72\text{ \%}$ instead of stretching length to $200\text{ mm}$:
#   Lengthening a thin fin suffers diminishing thermal returns once $m L \gtrsim 1$ because the far
#   tip approaches ambient air temperature $T_\infty$. The Augmented Lagrangian balances lateral
#   surface growth against axial conduction drop, landing at $m L = 0.88$ (fin efficiency
#   $\eta_f = 0.80$, $D_{\text{opt}} = 10.34\text{ mm}$, $L_{\text{opt}} = 126.1\text{ mm}$ ) with
#   only the $Q \ge 5.0\text{ W}$ constraint active ( $\nu_1 = 6.22$ ).
# - **Simultaneous structural benefit:** Because $f_1 \propto D / L^2$, thickening $D$ by $1.72\times$
#   outpaces the $1.26^2 = 1.59\times$ length penalty, raising the first bending mode from
#   $427.4\text{ Hz}$ to $462.8\text{ Hz}$ ( $3.09\times$ the $150\text{ Hz}$ fan excitation).

# %%
fig, axes = figure(1, 2)

# Panel (a): Design-space mass contours, Q = 5 W active constraint boundary, and optimal point
D_grid_mm = np.linspace(4.0, 15.0, 140)
L_grid_mm = np.linspace(60.0, 200.0, 140)
DG, LG = np.meshgrid(D_grid_mm / 1e3, L_grid_mm / 1e3)
MG_rel = (DG / D0) ** 2 * (LG / L0)
m_mesh = np.sqrt(4.0 * h_fit / (k_al * DG))
rt_mesh = h_fit / (m_mesh * k_al)
QG = (
    np.sqrt(h_fit * (np.pi * DG) * k_al * (0.25 * np.pi * DG**2))
    * (T_b - T_inf)
    * (np.sinh(m_mesh * LG) + rt_mesh * np.cosh(m_mesh * LG))
    / (np.cosh(m_mesh * LG) + rt_mesh * np.sinh(m_mesh * LG))
)

axes[0].contourf(D_grid_mm, L_grid_mm, np.where(QG >= Q_req, MG_rel, np.nan), levels=12, cmap=JOSEY_CMAP, alpha=0.78)
cs_m = axes[0].contour(D_grid_mm, L_grid_mm, MG_rel, levels=[1.0, 2.5, 3.75, 6.0, 9.0], colors=COLORS["muted"], linewidths=0.8, linestyles=":")
axes[0].clabel(cs_m, fmt="%.2fx", fontsize=7.0)
axes[0].contour(D_grid_mm, L_grid_mm, QG, levels=[Q_req], colors=[COLORS["crimson"]], linewidths=2.0)
axes[0].scatter([D0 * 1e3], [L0 * 1e3], color=COLORS["cobalt"], s=42, zorder=5, label="Tested fin (2.26 W, 1.00x)")
axes[0].scatter([D_opt * 1e3], [L_opt * 1e3], color=COLORS["crimson"], marker="D", s=46, zorder=5, label=f"Optimal 5 W fin ({mass_ratio_opt:.2f}x)")
axes[0].text(7.2, 145.0, "$Q < 5\\,\\mathrm{W}$\n(infeasible)", fontsize=7.5, color=COLORS["muted"], ha="center")
axes[0].set_xlabel("Fin diameter $D$ (mm)")
axes[0].set_ylabel("Fin length $L$ (mm)")
axes[0].set_xlim(4.0, 15.0)
axes[0].set_ylim(60.0, 200.0)
axes[0].legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0)
panel_label(axes[0], "(a)", "Minimum-mass design space ($Q \\geq 5$ W)")

# Panel (b): Structural modal frequencies vs 150 Hz fan blade-pass resonance band
configs_x = np.array([0, 1])
f1_vals = [modal_summary["Tested baseline fin"][4], modal_summary["Minimum-mass 5 W fin"][4]]
axes[1].axhspan(0.75 * f_fan, 1.25 * f_fan, color=COLORS["peach"], alpha=0.85, label="Resonance danger ($150 \\pm 25\\%$ Hz)")
axes[1].axhline(f_fan, color=COLORS["crimson"], ls="--", lw=1.4, label="Fan blade-pass $f_{\\mathrm{fan}} = 150$ Hz")
axes[1].axhline(2.0 * f_fan, color=COLORS["plum"], ls=":", lw=1.3, label="$2\\times$ clearance target (300 Hz)")
bars = axes[1].bar(configs_x, f1_vals, width=0.42, color=[COLORS["cobalt"], COLORS["cerulean"]], edgecolor=COLORS["ink"], lw=0.9)
for bx, fv in zip(configs_x, f1_vals):
    axes[1].text(bx, fv + 14.0, f"{fv:.1f} Hz\n({fv / f_fan:.2f}x)", ha="center", va="bottom", fontsize=8.0, color=COLORS["ink"])
axes[1].set_xticks(configs_x)
axes[1].set_xticklabels(["Tested fin\n(6.0 x 100 mm)", "Optimal 5 W fin\n(10.3 x 126 mm)"])
axes[1].set_ylabel("Fundamental frequency $f_1$ (Hz)")
axes[1].set_xlim(-0.55, 1.55)
axes[1].set_ylim(0.0, 660.0)
axes[1].legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0)
panel_label(axes[1], "(b)", "Hermite FEM vibration margin")

show_figure(fig, "ch17_design_optimisation_and_modal_check")

# %% [markdown]
# **Figure 17.2.** (a) Augmented-Lagrangian minimum-mass cooling-fin design contours subject to the 5 W heat-rejection and aspect-ratio constraints. (b) Hermite cubic FEM natural frequencies confirming more than $3\times$ resonance clearance above the 150 Hz cooling-fan blade-pass frequency.
#
# ### How to Read Figures 17.1 and 17.2
#
# - **Figure 17.1(a) — Calibrated steady BVP with** $95\text{ \%}$ confidence band:
#   All ten audited thermocouple measurements (crimson circles) cluster tightly around the cobalt
#   finite-difference trajectory ( $\hat{h} = 24.99\text{ W/(m}^2\text{ K)}$ ) within the pale-blue
#   $\pm 1.96\operatorname{SE}(\hat{h})$ uncertainty envelope, which widens toward the tip where
#   $\lvert\partial T / \partial h\rvert$ is largest.
# - **Figure 17.1(b) — Zero-parameter out-of-sample transient prediction:**
#   Integrating the stiff $40$ node Method-of-Lines PDE with $\hat{h}$ fixed at its steady value
#   tracks the $61$ point transient warm-up curve from $20~^\circ\text{C}$ to $61.1~^\circ\text{C}$
#   across $900\text{ s}$, crossing $95\text{ \%}$ thermal response at $t_{95} = 125\text{ s}$.
# - **Figure 17.2(a) — Constrained** $(D, L)$ design landscape:
#   Colour shading fills the feasible region $Q(D, L, \hat{h}) \ge 5.0\text{ W}$ above the bold
#   crimson thermal-duty curve, while dotted grey isolines mark relative mass $M / M_0$. At the
#   crimson diamond $(10.34, 126.1)\text{ mm}$, the $3.75\times$ mass contour kisses the $5.0\text{ W}$
#   duty boundary tangentially — a visual verification of the KKT stationarity condition
#   $\nabla M + \nu_1 \nabla g_1 = \mathbf{0}$.
# - **Figure 17.2(b) — Structural resonance clearance:**
#   Both the tested baseline ( $427.4\text{ Hz}$ ) and the optimal $5\text{ W}$ design ( $462.8\text{ Hz}$ )
#   clear the $150\text{ Hz}$ fan excitation band and the $300\text{ Hz}$ ( $2\times$ ) safety line.
#
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Practical Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical / Numerical Cause | Consequence in Design Pipeline | Preventive Action / Diagnostic Check |
# | :--- | :--- | :--- | :--- |
# | **Unlogged or skipped sensor audit** | Passing `-999` or `340.96 K` directly into Levenberg-Marquardt | Corrupted $\hat{h}$ and meaningless $5\text{ W}$ geometry | Plot raw data against physical bounds $[T_\infty, T_b]$ and log every deterministic fault repair |
# | **Collinear multi-parameter fitting** | Fitting $(h, k)$ simultaneously from steady $T(x)$ alone | Profile depends almost solely on $h / k$; $100\times$ inflated standard errors | Fix handbook $k$ or diagnose Jacobian SVD condition number before fitting (Exercise 1) |
# | **Raw unscaled** $(D, L)$ optimisation | $D \sim 10^{-3}\text{ m}$ and $L \sim 10^{-1}\text{ m}$ differ by $20\times$ and can step negative | Line-search failure or `sqrt` domain errors on $D \le 0$ | Parameterise strictly positive variables logarithmically as $D_{\text{ref}} e^{z_1}, L_{\text{ref}} e^{z_2}$ |
# | **Ignoring Reynolds diameter scaling of** $h$ | Assuming constant $h = 25\text{ W/(m}^2\text{ K)}$ when $D$ grows by $72\text{ \%}$ | Under-delivers $5.0\text{ W}$ in cross-flow where $h \propto D^{-0.4}$ | Incorporate $h(D)$ correlation in optimisation (Exercise 2) and test prototype |
#
# ### Key Takeaways
#
# - **Verification precedes calibration, and validation precedes design:**
#   Checking the FD solver against an exact solution separates numerical error from experimental
#   scatter; testing $\hat{h}$ on an independent transient experiment separates physical validity
#   from curve fitting.
# - **Jacobians deliver both search directions and parameter uncertainty:**
#   The sensitivity matrix $\mathbf{J}$ at convergence provides parameter standard errors and reveals
#   which sensors carry the experimental information.
# - **Multi-disciplinary checks belong inside the computational loop:**
#   Coupling thermal sizing with a 20-element Hermite beam modal check certifies vibration safety in
#   milliseconds before metal is cut.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: Why does the thermocouple at the fin base x = 0 provide zero statistical information about the convective heat-transfer coefficient h?</strong></summary>
#
# Because $T(0) = T_b = 80.0~^\circ\text{C}$ is an imposed Dirichlet boundary condition independent
# of $h$. Differentiating $T(0; h)$ with respect to $h$ gives exact zero sensitivity
# $J_1 = \partial T(0) / \partial h = 0$, contributing zero to $\mathbf{J}^{\mathsf{T}}\mathbf{J}$.
# Only downstream sensors where conductive drop depends on lateral cooling carry information on $h$.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: Why was the transient validation test integrated with implicit BDF2 instead of adaptive explicit Dormand-Prince 5(4)?</strong></summary>
#
# Spatial discretisation of the $100\text{ mm}$ aluminium fin onto $40$ intervals introduces fast
# grid-scale conduction modes decaying at $\lambda_{\min} \approx -53\text{ s}^{-1}$, whereas overall
# fin warm-up evolves on the slow bulk cooling scale $\lambda_{\max} \approx -0.027\text{ s}^{-1}$
# (stiffness ratio $\sim 2{,}000$ ). An explicit Runge-Kutta solver would be pinned near
# $\Delta t \approx 0.06\text{ s}$ across all $900\text{ s}$, whereas $A$ stable BDF2 steps cleanly
# at $\Delta t = 5.0\text{ s}$ using the constant tridiagonal Jacobian.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: At the minimum-mass 5 W design, why does the Augmented Lagrangian multiplier ν₁ on the heat-duty constraint take a positive value (6.22) while ν₂ and ν₃ equal zero?</strong></summary>
#
# By Karush-Kuhn-Tucker complementary slackness ( $\nu_j g_j(\mathbf{z}^{\ast}) = 0$, $\nu_j \ge 0$ ),
# inactive geometric bounds ( $L^{\ast} = 126.1\text{ mm} < 200\text{ mm}$ and
# $D^{\ast} = 10.34\text{ mm} > 3.0\text{ mm}$ ) carry zero multipliers. Because minimising mass
# pushes heat dissipation down onto the boundary $Q = 5.0\text{ W}$, $g_1(\mathbf{z}^{\ast}) = 0$ is
# active, and $\nu_1 = 6.22$ measures the shadow mass sensitivity: demanding $1\text{ \%}$ more heat
# duty increases minimum relative fin mass by $0.01 \times 6.22 \approx 0.062$ ( $1.7\text{ \%}$ of
# the $3.745\times$ optimal mass).
# </details>
#
# ## 6. Exercises and References
#
# Complete worked solutions with verification assertions and diagnostic plots are available in
# [Worked Solutions](../solutions/17_solutions.ipynb).
#
# 1. **[Verify] Joint parameter identifiability and SVD collinearity of** $(h, k)$:
#    Attempt to estimate both the convection coefficient $h$ and the fin's thermal conductivity $k$
#    simultaneously from the cleaned steady thermocouple record (`fin_temperatures.csv`) via
#    `opt.levenberg_marquardt` starting from $(20, 150)$. Compute the $2 \times 2$ covariance matrix,
#    parameter standard errors, correlation coefficient $\rho_{h,k}$, and the singular values of the
#    relative-scaled Jacobian $\tilde{J} _ {ij} = p_j (\partial T_i / \partial p_j)$. Explain using
#    $m^2 = 4h / (k D)$ why $\sigma_2 / \sigma_1 \ll 10^{-2}$ makes $h$ and $k$ nearly unidentifiable
#    individually while determining their ratio $\hat{h} / \hat{k}$ to within $1\text{ \%}$.
# 2. **[Diagnose] Cross-flow Reynolds diameter scaling** $h(D) \propto D^{-0.4}$ in fin sizing:
#    For a cylinder in forced air cross-flow at moderate Reynolds numbers, Hilpert's correlation
#    implies $h(D) = \hat{h} (D / D_0)^{-0.4}$ with $D_0 = 6.0\text{ mm}$. Re-solve the constrained
#    minimum-mass $5.0\text{ W}$ Augmented Lagrangian optimisation with $h(D)$ replacing constant
#    $\hat{h}$, and compare optimal diameter, length, active $h(D_{\text{opt}})$, and relative mass
#    against the constant $h$ design.
# 3. **[Extend] Direct finite-difference simulation inside the optimisation loop:**
#    Replace the closed-form hyperbolic formula `Q_analytic(D, L)` inside the Augmented Lagrangian
#    constraints by a pure finite-difference forward model `Q_fd_2nd(D, L, n=400)` calling
#    `bvp.linear_fd` and extracting base heat duty via the second-order three-point one-sided
#    derivative $(-3\theta_0 + 4\theta_1 - \theta_2) / (2\Delta x)$. Verify relative flux agreement
#    better than $5\times 10^{-6}$ on the tested fin and confirm that optimal $(D_{\text{opt}}, L_{\text{opt}})$
#    agrees with the analytic optimum to within $0.05\text{ \%}$.
#
# ### References
#
# - Bergman, T. L., Lavine, A. S., Incropera, F. P., & DeWitt, D. P. (2017). *Fundamentals of Heat
#   and Mass Transfer* (8th ed., Chs. 3 and 7). Wiley.
# - Cook, R. D., Malkus, D. S., Plesha, M. E., & Witt, R. J. (2002). *Concepts and Applications of
#   Finite Element Analysis* (4th ed.). Wiley.
# - Hairer, E., & Wanner, G. (1996). *Solving Ordinary Differential Equations II: Stiff and
#   Differential-Algebraic Problems* (2nd ed.). Springer.
# - Nocedal, J., & Wright, S. J. (2006). *Numerical Optimization* (2nd ed., Chs. 10 and 17).
#   Springer.
