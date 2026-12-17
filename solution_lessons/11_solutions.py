# %% [markdown]
# # 11 · Worked Solutions — Optimisation
#
# These self-study worked solutions accompany the end-of-chapter exercises in
# [Chapter 11](../notebooks/11_optimisation.ipynb). Every solution is completely self-contained —
# stating the engineering objective and constraint formulation, deriving analytical KKT or
# convergence predictions step by step, verifying numerical outputs with `assert` statements, and
# interpreting the printed tables and two-panel verification figure.

# %%
from engnumeric import optimize as opt

P_load, L_col, E_col, rho_col, s_allow = 10.0e3, 5.0, 210.0e9, 7850.0, 250.0e6
R0_ref, t0_ref = 0.05, 0.005
w0_ref = rho_col * L_col * 2.0 * np.pi * R0_ref * t0_ref
Rt_map = lambda z: (R0_ref * np.exp(z[0]), t0_ref * np.exp(z[1]))
weight_norm = lambda z: (2.0 * np.pi * rho_col * L_col * Rt_map(z)[0] * Rt_map(z)[1]) / w0_ref
base_cons = [
    lambda z: P_load / (2.0 * np.pi * Rt_map(z)[0] * Rt_map(z)[1]) / s_allow - 1.0,
    lambda z: P_load / (np.pi**3 * E_col * (Rt_map(z)[0] ** 3) * Rt_map(z)[1] / (4.0 * L_col**2)) - 1.0,
    lambda z: (Rt_map(z)[0] / Rt_map(z)[1]) / 50.0 - 1.0,
    lambda z: 1.0 - Rt_map(z)[1] / 0.002,
]

# %% [markdown]
# ## Exercise 1 — [Verify] Minimum-Weight Tubular Column Under a 5 Hz Frequency Constraint
#
# ### Problem Goal and Engineering Strategy
#
# Adding a fundamental cantilever bending-frequency requirement $f_1(R, t) \ge f_{\min} = 5.0\text{ Hz}$
# protects the $5.0\text{ m}$ free-standing tubular steel column against dynamic resonance from
# adjacent rotating equipment. We append $g_5(\mathbf{z}) = 1 - f_1(\mathbf{z}) / 5.0 \le 0$ to the
# four static constraints of Chapter 11, re-solve with `opt.augmented_lagrangian`, derive the exact
# new radius, mass, and KKT multipliers analytically, and explain why dynamic stiffness displaces
# Euler buckling as the active design driver.
#
# ### Step-by-Step Mathematical Derivation
#
# For a thin-walled circular tube of mean radius $R$ and wall thickness $t$, the cross-sectional area
# is $A = 2\pi R t$ and the bending second moment of area is $I = \pi R^3 t$. Substituting both into
# the classical Euler-Bernoulli first-mode cantilever formula ( $\beta_1 L = 1.8751$ ) cancels $t$
# identically:
#
# $$
# f_1(R, t) = \frac{1.8751^2}{2\pi L^2}\sqrt{\frac{E I}{\rho A}} = \frac{1.8751^2}{2\pi L^2}\sqrt{\frac{E R^2}{2\rho}} = \frac{1.8751^2 R}{2\pi \sqrt{2} L^2}\sqrt{\frac{E}{\rho}}
# $$
#
# Notice that $f_1$ depends *linearly on radius* $R$ *alone* and is independent of wall thickness $t$
# (physically, thickening a thin shell increases bending stiffness $E I$ and linear mass density
# $\rho A$ in the exact same proportion). Evaluating $f_1$ at the static Euler-limited radius
# $R_{\text{static}}^{\ast} = 42.50\text{ mm}$ gives $f_1 = 3.48\text{ Hz} < 5.0\text{ Hz}$, proving
# that the static optimum violates the vibration requirement. Enforcing $f_1(R_{\text{freq}}^{\ast}) = 5.0\text{ Hz}$
# fixes the minimum dynamically admissible radius directly:
#
# $$
# R_{\text{freq}}^{\ast} = \frac{2\pi \sqrt{2} L^2 f_{\min}}{1.8751^2}\sqrt{\frac{\rho}{E}} = 0.061080\text{ m} = 61.08\text{ mm}
# $$
#
# At $R_{\text{freq}}^{\ast} = 61.08\text{ mm}$ and $t^{\ast} = t_{\min} = 2.000\text{ mm}$, the
# slenderness ratio $R^{\ast} / t^{\ast} = 30.54 < 50$ remains well inside the local-buckling limit,
# Euler buckling capacity jumps $(61.08 / 42.50)^3 = 2.97$ fold to $29.7\text{ kN} > 10\text{ kN}$
# (making Euler buckling strictly **inactive**), and minimum mass rises to $m_{\text{freq}}^{\ast} = 30.13\text{ kg}$
# ( $w_{\text{freq}}^{\ast} = m_{\text{freq}}^{\ast} / w_0 = 0.4886$ ).
#
# What are the exact KKT multipliers in log coordinates $z_1 = \ln(R / R_0), z_2 = \ln(t / t_0)$? At
# $g_5(\mathbf{z}) = 1 - e^{z_1 - z_{1,\text{freq}}} = 0$ and $g_4(\mathbf{z}) = 1 - e^{z_2 - z_{2,\min}} = 0$,
# we have $\nabla w = w_{\text{freq}}^{\ast}[1, 1]^{\mathsf{T}}$, $\nabla g_5 = [-1, 0]^{\mathsf{T}}$,
# and $\nabla g_4 = [0, -1]^{\mathsf{T}}$. KKT stationarity
# $\nabla w + \nu_5^{\ast}\nabla g_5 + \nu_4^{\ast}\nabla g_4 = \mathbf{0}$ immediately yields
# $\nu_5^{\ast} = w_{\text{freq}}^{\ast} = 0.4886$ and $\nu_4^{\ast} = w_{\text{freq}}^{\ast} = 0.4886$.

# %%
def f1_cantilever(z: np.ndarray) -> float:
    R_val, t_val = Rt_map(z)
    I_val = np.pi * (R_val**3) * t_val
    A_val = 2.0 * np.pi * R_val * t_val
    return (1.8751**2) / (2.0 * np.pi * L_col**2) * float(np.sqrt(E_col * I_val / (rho_col * A_val)))


freq_cons = base_cons + [lambda z: 1.0 - f1_cantilever(z) / 5.0]
res_static = opt.augmented_lagrangian(weight_norm, [0.0, 0.0], ineq=base_cons, mu=10.0, tol=1e-10)
res_freq = opt.augmented_lagrangian(weight_norm, [0.0, 0.0], ineq=freq_cons, mu=10.0, tol=1e-10)

R_st, t_st = Rt_map(res_static["x"])
R_fr, t_fr = Rt_map(res_freq["x"])
w_fr = weight_norm(res_freq["x"])

R_fr_exact = (2.0 * np.pi * np.sqrt(2.0) * (L_col**2) * 5.0 / (1.8751**2)) * np.sqrt(rho_col / E_col)
assert abs(R_fr - R_fr_exact) / R_fr_exact < 1e-6 and abs(t_fr - 0.002) < 1e-8
# Euler buckling multiplier drops to 0, while t_min and f1>=5 Hz multipliers both equal w_fr = 0.4886
assert res_freq["nu"][1] < 1e-7
assert abs(res_freq["nu"][3] - w_fr) < 1e-3 and abs(res_freq["nu"][4] - w_fr) < 1e-3

all_names = ("Compressive yield", "Euler buckling", "Local buckling R/t", "Min thickness 2 mm", "Frequency >= 5 Hz")
table(
    [(nm, g(res_freq["x"]), nu, "Active" if nu > 1e-5 else "Inactive") for nm, g, nu in zip(all_names, freq_cons, res_freq["nu"])],
    ["Constraint (with 5 Hz rule)", "Residual g(z*)", "KKT multiplier nu*", "Status"],
    fmt="%.4f",
)
print(
    f"\nWithout 5 Hz rule: R* = {R_st * 1e3:.2f} mm, t* = {t_st * 1e3:.3f} mm, mass = {weight_norm(res_static['x']) * w0_ref:.2f} kg, f1 = {f1_cantilever(res_static['x']):.2f} Hz\n"
    f"With    5 Hz rule: R* = {R_fr * 1e3:.2f} mm, t* = {t_fr * 1e3:.3f} mm, mass = {w_fr * w0_ref:.2f} kg, f1 = {f1_cantilever(res_freq['x']):.2f} Hz"
)

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - **Active-set handover** (`Euler buckling` $\to$ `Frequency >= 5 Hz`): Requiring $f_1 \ge 5.00\text{ Hz}$
#   expands the tube radius by $44\text{ \%}$ (from $42.50\text{ mm}$ to $61.08\text{ mm}$ ) while
#   holding wall thickness pinned at $2.000\text{ mm}$, raising mass from $20.96\text{ kg}$ to
#   $30.13\text{ kg}$. Because Euler buckling stiffness scales cubically with radius, the
#   vibration-sized tube has nearly three times the required static buckling strength
#   ( $g_{\text{Euler}} = -0.6630 < 0$, $\nu_{\text{Euler}}^{\ast} = 0.0000$ ).
# - **Equal unit elasticities** ( $\nu_4^{\ast} = \nu_5^{\ast} = 0.4886$ ): Because mass $m \propto R t$
#   is bilinear in $R$ and $t$, a $1\text{ \%}$ increase in either minimum thickness $t_{\min}$ or
#   minimum frequency $f_{\min}$ (which sets $R_{\min}$ linearly) increases optimal column mass by
#   exactly $1\text{ \%}$ ( $0.4886 w_0 \times 0.01 = 0.301\text{ kg}$ ).
#
# ---
#
# ## Exercise 2 — [Diagnose] Multi-Product Workshop LP and Shadow-Price Capacity Expansion
#
# ### Problem Goal and Engineering Strategy
#
# Given unit profits $\mathbf{p} = [40, 55, 30]^{\mathsf{T}}$, machine-hour consumption matrix
# $\mathbf{A}$, and weekly capacities $\mathbf{b} = [120, 100, 60, 150]^{\mathsf{T}}$ across four
# workstations (lathe, mill, drill, assembly), we solve $\min (-\mathbf{p}^{\mathsf{T}}\mathbf{x})$
# subject to $\mathbf{A}\mathbf{x} \le \mathbf{b}, \mathbf{x} \ge \mathbf{0}$ using Mehrotra's
# interior-point solver `opt.linprog_inequality`, diagnose which workstations bind production, and
# verify marginal duality by purchasing $\Delta b = 10\text{ h}$ on the highest-shadow-price machine.
#
# ### Step-by-Step Mathematical Derivation
#
# By strong linear-programming duality, at a non-degenerate optimal basis with primal production plan
# $\mathbf{x}^{\ast}$ and dual multipliers (shadow prices) $\mathbf{y}^{\ast} \ge \mathbf{0}$:
#
# $$
# P^{\ast}(\mathbf{b}) = \mathbf{p}^{\mathsf{T}}\mathbf{x}^{\ast} = \mathbf{b}^{\mathsf{T}}\mathbf{y}^{\ast}, \qquad \frac{\partial P^{\ast}}{\partial b_i} = y_i^{\ast}, \qquad y_i^{\ast}\bigl(b_i - (\mathbf{A}\mathbf{x}^{\ast}) _i\bigr) = 0
# $$
#
# Any workstation with unused slack hours ( $(\mathbf{A}\mathbf{x}^{\ast}) _ i < b_i$ ) must have zero
# shadow price ( $y_i^{\ast} = 0$ ), whereas expanding capacity by $\Delta b_m$ on the bottleneck
# machine $m = \arg\max_i y_i^{\ast}$ raises maximum profit by $\Delta P^{\ast} = y_m^{\ast}\Delta b_m$
# exactly so long as the active constraint basis does not change.

# %%
profit_u = np.array([40.0, 55.0, 30.0])
hours_A = np.array(
    [
        [2.0, 3.0, 1.0],  # Lathe
        [1.0, 2.0, 2.0],  # Mill
        [1.0, 1.0, 0.5],  # Drill
        [3.0, 2.0, 2.0],  # Assembly
    ]
)
cap_b = np.array([120.0, 100.0, 60.0, 150.0])
machines = ("Lathe", "Mill", "Drill", "Assembly")

lp_base = opt.linprog_inequality(-profit_u, hours_A, cap_b)
used_h = hours_A @ lp_base["x"]
sp = lp_base["shadow_prices"]
best_m = int(np.argmax(sp))

# Verify strong duality p^T x* == b^T y* and exact marginal profit gain for +10 hours on bottleneck machine
opt_profit = -lp_base["fun"]
assert abs(opt_profit - float(cap_b @ sp)) < 1e-6

delta_h = 10.0
cap_expanded = cap_b + delta_h * np.eye(4)[best_m]
lp_exp = opt.linprog_inequality(-profit_u, hours_A, cap_expanded)
actual_gain = (-lp_exp["fun"]) - opt_profit
predicted_gain = delta_h * float(sp[best_m])
assert abs(actual_gain - predicted_gain) < 1e-5

table(
    [(m_nm, u_h, c_h, c_h - u_h, s_p) for m_nm, u_h, c_h, s_p in zip(machines, used_h, cap_b, sp)],
    ["Workstation", "Used (h)", "Capacity (h)", "Slack (h)", "Shadow price ($/h)"],
    fmt="%.3f",
)
print(
    f"\nOptimal weekly mix: {np.round(lp_base['x'], 3)} units -> profit = ${opt_profit:.2f}\n"
    f"Best machine to expand: {machines[best_m]} (shadow price ${sp[best_m]:.3f}/h); "
    f"+10 h raises profit by ${actual_gain:.2f} (predicted ${predicted_gain:.2f})"
)

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - **Bottlenecks (`Lathe`, `Mill`, `Assembly`) versus slack (`Drill`):** The Drill consumes only
#   $51.875\text{ h}$ of its $60.000\text{ h}$ weekly budget ( $8.125\text{ h}$ idle slack), so its
#   shadow price is strictly USD 0.000 / h — adding drill shifts yields zero extra revenue.
#   Among the three saturated workstations, the **Lathe** carries the highest shadow price
#   ( USD 12.500 / h versus USD 5.625 / h on the Mill and USD 3.125 / h in
#   Assembly ). Adding $10\text{ h}$ of lathe time raises weekly profit by exactly USD 125.00.
#
# ---
#
# ## Exercise 3 — [Extend] Standalone Armijo-Backtracking Steepest Descent versus Exact Step
#
# ### Problem Goal and Engineering Strategy
#
# We write a standalone steepest-descent solver with Armijo backtracking ( $\alpha \in \{1, 1/2, 1/4, \dots\}$,
# $c_1 = 10^{-4}$ ) using zero calls to `engnumeric`, run it on $f(\mathbf{x}) = \frac{1}{2}(x_1^2 + 20 x_2^2)$
# from $\mathbf{x} _ 0 = (20, 1)$, and compare its iteration count and path against exact-line-search
# `opt.steepest_descent`.
#
# ### Step-by-Step Mathematical Derivation
#
# Under **exact** line search on $\mathbf{A} = \operatorname{diag}(1, 20)$ from $\mathbf{x} _ 0 = (20, 1)$
# where $\mathbf{g} _ 0 = [20, 20]^{\mathsf{T}}$ tilts at $45^\circ$ to both principal axes, every
# step lands at a tangent point where $\mathbf{g} _ {k+1} \perp \mathbf{g} _ k$, locking all subsequent
# gradients into the exact same two worst-case $45^\circ$ directions $[1, \pm 1]^{\mathsf{T}}$ so
# every single step suffers the worst-case Kantorovich factor $(19 / 21)^2 = 0.8186$.
#
# Under **dyadic Armijo backtracking** ( $\alpha \in \{1, 0.5, 0.25, 0.125, 0.0625, \dots\}$ ),
# $\alpha = 0.0625 = 1 / 16$ slightly *overshoots* the fast $x_2$ valley floor
# ( $1 - 20 / 16 = -0.25$ ), destroying the $45^\circ$ symmetry so subsequent gradients align almost
# purely with the slow $x_1$ axis where $\alpha = 1 = 1 / \lambda_1$ annihilates the $x_1$ error in
# a single giant step (an accidental Barzilai-Borwein-like spectrum sweep).

# %%
def standalone_armijo_sd(f, grad, x0, c1: float = 1e-4, rho: float = 0.5, tol: float = 1e-8, maxiter: int = 10000):
    """Standalone steepest descent with dyadic Armijo backtracking."""
    x = np.array(x0, dtype=float)
    hist = [x.copy()]
    f_vals = [float(f(x))]
    for k in range(1, maxiter + 1):
        g = grad(x)
        if float(np.linalg.norm(g, np.inf)) <= tol:
            return x, k - 1, np.array(hist), np.array(f_vals)
        p = -g
        fx = f_vals[-1]
        slope = float(g @ p)
        alpha = 1.0
        while float(f(x + alpha * p)) > fx + c1 * alpha * slope:
            alpha *= rho
        x = x + alpha * p
        hist.append(x.copy())
        f_vals.append(float(f(x)))
    return x, maxiter, np.array(hist), np.array(f_vals)


A_q = np.diag([1.0, 20.0])
fq = lambda v: 0.5 * float(v @ A_q @ v)
gq = lambda v: A_q @ v

x_arm, it_arm, hist_arm, f_arm = standalone_armijo_sd(fq, gq, [20.0, 1.0])
sd_exact = opt.steepest_descent(fq, [20.0, 1.0], gq, tol=1e-8, exact_quadratic_A=A_q)
f_exact_sd = np.array([fq(pt) for pt in sd_exact.history])

assert np.linalg.norm(x_arm) < 1e-8
assert it_arm < sd_exact.iterations  # Armijo breaks the worst-case 45-deg Kantorovich lock-in

table(
    [
        ("Exact quadratic line search", sd_exact.iterations, float(np.linalg.norm(sd_exact.x))),
        ("Standalone Armijo backtracking", it_arm, float(np.linalg.norm(x_arm))),
    ],
    ["Steepest-descent line search", "Iterations to ||g||_inf <= 1e-8", "Final ||x||_2"],
    fmt="%.3e",
)

# %%
fig, axes = figure(1, 2)

# Panel (a): Exercise 1 column design shift when adding the 5 Hz natural-frequency constraint
R_mm = np.linspace(25.0, 112.0, 260)
t_euler_mm = 1e3 * (4.0 * P_load * L_col**2) / (np.pi**3 * E_col * (R_mm * 1e-3) ** 3)
axes[0].plot(R_mm, t_euler_mm, "-", color=COLORS["cobalt"], lw=1.7, label="Euler buckling ($K = 2$)")
axes[0].axhline(2.0, color=COLORS["crimson"], ls="--", lw=1.6, label="Min thickness $t = 2$ mm")
axes[0].axvline(R_fr_exact * 1e3, color=COLORS["plum"], ls="-.", lw=1.7, label=f"Freq $f_1 = 5$ Hz ($R = {R_fr_exact * 1e3:.1f}$ mm)")
axes[0].fill_between(
    R_mm,
    np.maximum(t_euler_mm, 2.0),
    6.5,
    where=(R_mm >= R_fr_exact * 1e3),
    color=COLORS["ice"],
    alpha=0.7,
    label="Feasible ($f_1 \\geq 5$ Hz)",
)
axes[0].scatter([R_st * 1e3], [t_st * 1e3], color=COLORS["cobalt"], marker="o", s=50, zorder=5, label=f"Static opt ({weight_norm(res_static['x']) * w0_ref:.1f} kg)")
axes[0].scatter([R_fr * 1e3], [t_fr * 1e3], color=COLORS["ink"], marker="*", s=85, zorder=6, label=f"5 Hz opt ({w_fr * w0_ref:.1f} kg)")
axes[0].set_xlim(28.0, 110.0)
axes[0].set_ylim(1.2, 6.2)
axes[0].set_xlabel("Column mean radius $R$ (mm)")
axes[0].set_ylabel("Wall thickness $t$ (mm)")
axes[0].legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor=COLORS["muted"], fontsize=6.6)
panel_label(axes[0], "(a)", "5 Hz stiffness shift in column design")

# Panel (b): Exercise 3 exact-step Kantorovich zigzag vs Armijo backtracking objective decay
axes[1].semilogy(np.arange(len(f_exact_sd)), np.maximum(f_exact_sd, 1e-20), "--", color=COLORS["crimson"], lw=1.6, label=f"Exact line search ({sd_exact.iterations} steps)")
axes[1].semilogy(np.arange(len(f_arm)), np.maximum(f_arm, 1e-20), "-", color=COLORS["cobalt"], lw=1.65, label=f"Armijo backtracking ({it_arm} steps)")
axes[1].set_xlim(0, 235)
axes[1].set_ylim(1e-19, 5e2)
axes[1].set_xlabel("Iteration $k$ (-)")
axes[1].set_ylabel("Quadratic objective $f(\\mathbf{x}_k)$ (-)")
axes[1].legend(loc="upper right", fontsize=7.4)
panel_label(axes[1], "(b)", "Exact vs Armijo steepest descent")

show_figure(fig, "sol11_column_freq_and_armijo")

# %% [markdown]
# **Figure S11.1.** (a) Shift of the optimal tubular-column design when a 5 Hz fundamental frequency constraint becomes active. (b) Semi-logarithmic quadratic objective decay $f(\mathbf{x} _ k)$ comparing exact line search against dyadic Armijo backtracking steepest descent.
#
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - **Why inexact Armijo backtracking beats exact line search (`166` vs `214` iterations):** Exact line
#   search from $(20, 1)$ traps steepest descent permanently on the worst-case Kantorovich two-ray
#   oscillation, shrinking $f$ by an invariant $0.8186$ every step. Dyadic Armijo backtracking
#   occasionally takes $\alpha = 1$ or $\alpha = 0.5$ steps aligned near a coordinate eigenvector,
#   producing the staircase drops visible in Panel (b) and converging in $48$ fewer
#   iterations — proving that steepest descent's bottleneck is its *search direction*, never the
#   precision of its 1-D line minimisation.
#
# ### How to Read the Verification Figure
#
# - **Panel (a) — Exercise 1 active-set shift:** The vertical dash-dot plum barrier at
#   $R = 61.08\text{ mm}$ ( $f_1 = 5.0\text{ Hz}$ ) cuts off the original static optimum (cobalt circle
#   at $R = 42.50\text{ mm}$ ) and pushes the feasible corner rightward along $t = 2.0\text{ mm}$ to
#   the black star ( $30.1\text{ kg}$ ), where the solid cobalt Euler curve lies well below $2\text{ mm}$
#   (inactive).
# - **Panel (b) — Exercise 3 semilogy objective decay:** The dashed crimson exact-line-search curve
#   is a perfectly straight line of slope $\log_{10}((19/21)^2) = -0.0869$ per step, whereas the
#   solid cobalt Armijo curve alternates brief flat steps with multi-decade staircase drops when an
#   inexact step breaks the $45^\circ$ zigzag symmetry.
