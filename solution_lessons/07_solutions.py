# %% [markdown]
# # 07 · Worked Solutions — Interpolation, Splines, and Uniform Approximation
#
# These self-study worked solutions accompany the three end-of-chapter exercises in
# [Chapter 07](../notebooks/07_interpolation_and_approximation.ipynb). Every exercise presents the
# physical and computational goal, derives the governing quadrature or approximation formulas step by
# step, verifies the implementation with quantitative `assert` statements, and interprets the printed
# tables and diagnostic figure.

# %%
import matplotlib.ticker as mticker
from engnumeric import approx, quadrature as q, linalg as la, datasets

# %% [markdown]
# ## Exercise 1 — [Verify] Annual Energy Production of the 2 MW Wind Turbine Under CubicSpline vs PCHIP
#
# ### Problem Goal and Engineering Strategy
#
# Using `power_curve.csv` ( $v \in [0, 26]\text{ m/s}$ ) and a site Weibull wind distribution
# $w(u) = (k_w / c_w)(u / c_w)^{k_w - 1}\exp(-(u / c_w)^{k_w})$ ( $k_w = 2.0$, $c_w = 8.0\text{ m/s}$ ),
# we integrate $\bar{P} = \int_0^{26} P(u) w(u)\mathrm{d}u$ interval by interval ( $[a, a + 1]\text{ m/s}$ )
# via 8-point Gauss–Legendre quadrature for `CubicSpline(..., "not-a-knot")` and `approx.pchip`,
# decomposing the net difference interval by interval to see why severe local overshoots cancel in the
# annual integral.
#
# ### Step-by-Step Mathematical Derivation
#
# Because both interpolants are $C^{\infty}$ cubics inside each $1\text{ m/s}$ subinterval $[a, a + 1]$
# with slope discontinuities confined to integer knots $a \in \{0, \dots, 26\}$, splitting the integral
# at the knots avoids integrating across smoothness breaks:
#
# $$
# \bar{P} = \sum_{a=0}^{25} \int_{a}^{a+1} P(u) w(u)\mathrm{d}u, \qquad E_{\text{yr}} = 8760\text{ h} \times \bar{P}\text{ kW} \times 10^{-3}\frac{\text{MWh}}{\text{kWh}} = 8.76 \bar{P}\text{ MWh}
# $$
#
# Decomposing $\Delta\bar{P} = \bar{P} _ {\text{spline}} - \bar{P} _ {\text{PCHIP}}$ into positive
# excursions ( $P_{\text{spline}} > P_{\text{PCHIP}}$, primarily on $[12, 13]$ and $[24, 25]\text{ m/s}$
# where the spline overshoots $2000\text{ kW}$ ) and negative excursions ( $P_{\text{spline}} < P_{\text{PCHIP}}$,
# on $[2, 3]$, $[13, 14]$, and $[25, 26]\text{ m/s}$ ) reveals how opposite-sign ringing weighted by
# the decaying Weibull tail $\exp(-(u / 8)^2)$ nearly self-cancels in expectation while remaining
# hazardous for point-by-point control.

# %%
pc = pd.read_csv(datasets.path("power_curve.csv"), comment="#")
v_pc, P_pc = pc.wind_m_s.to_numpy(), pc.power_kW.to_numpy()
k_w, c_w = 2.0, 8.0
weibull_pdf = lambda u: (k_w / c_w) * ((u / c_w) ** (k_w - 1.0)) * np.exp(-((u / c_w) ** k_w))  # noqa: E731

sp_nak = approx.CubicSpline(v_pc, P_pc, "not-a-knot")
sp_pch = approx.pchip(v_pc, P_pc)

bin_diffs = np.array(
    [
        q.gauss_legendre(lambda u: (sp_nak(u) - sp_pch(u)) * weibull_pdf(u), float(a), float(a + 1), 8)
        for a in range(26)
    ]
)
mean_nak = sum(q.gauss_legendre(lambda u: sp_nak(u) * weibull_pdf(u), float(a), float(a + 1), 8) for a in range(26))
mean_pch = sum(q.gauss_legendre(lambda u: sp_pch(u) * weibull_pdf(u), float(a), float(a + 1), 8) for a in range(26))

pos_bias_kW = float(np.sum(bin_diffs[bin_diffs > 0]))
neg_bias_kW = float(np.sum(bin_diffs[bin_diffs < 0]))
net_diff_pct = 100.0 * (mean_nak / mean_pch - 1.0)

vv_dense = np.linspace(0.0, 26.0, 2601)
assert float(sp_nak(vv_dense).max()) > 2090.0 and float(sp_nak(vv_dense).min()) < -2.0
assert abs(net_diff_pct) < 0.05

aep_rows = [
    ("Not-a-knot CubicSpline", mean_nak, 8.76 * mean_nak, float(sp_nak(vv_dense).min()), float(sp_nak(vv_dense).max())),
    ("Fritsch-Carlson PCHIP", mean_pch, 8.76 * mean_pch, float(sp_pch(vv_dense).min()), float(sp_pch(vv_dense).max())),
]
table(aep_rows, ["Interpolant", "Mean power (kW)", "Annual energy (MWh)", "Min P(v) (kW)", "Max P(v) (kW)"], fmt="%.2f")
print(
    f"\nWeibull-weighted overshoot contributions: +{pos_bias_kW:.3f} kW, undershoot: {neg_bias_kW:.3f} kW "
    f"-> net difference {mean_nak - mean_pch:+.3f} kW ({net_diff_pct:+.3f} %)"
)

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - **Cancellation of opposite-signed errors in the integral:** Positive overshoot intervals add
#   `+1.247 kW` to mean power while negative undershoot intervals subtract `-1.433 kW` (further
#   damped near $25\text{ m/s}$ because $\exp(-(25/8)^2) \approx 5.7 \times 10^{-5}$ is tiny),
#   leaving a net annual energy discrepancy of just `-1.64 MWh` (`-0.031 %` out of `5280.05 MWh`).
# - **Why local bounds still matter:** An integrated metric like annual energy yield masks severe
#   pointwise violations (`2098 kW` above rated limit and `-3.27 kW` negative motoring below cut-in) that
#   would trigger false pitch-controller alarms in time-domain turbine simulations.
#
# ---
#
# ## Exercise 2 — [Diagnose] Minimax Remez Approximation vs Maclaurin Series for `exp(x)` on `[0, ln 2]`
#
# ### Problem Goal and Engineering Strategy
#
# Every hardware/libm `exp(x)` implementation splits $x = m \ln 2 + r$ with integer $m$ and reduced
# argument $r \in [0, \ln 2]$ (or $[-\frac{1}{2}\ln 2, \frac{1}{2}\ln 2]$ ), evaluates a polynomial
# approximation to $e^r \in [1, 2]$, and scales the exponent by $2^m$. We compare `approx.remez`
# against the Maclaurin polynomial $T_d(r) = \sum_{k=0}^{d} r^k / \prod_{j=1}^{k} j$ across degrees
# $d = 2, \dots, 11$ to find the exact degree required for IEEE 754 double precision.
#
# ### Step-by-Step Mathematical Derivation
#
# For $f(r) = e^r$ on $[a, b] = [0, \ln 2]$ (half-width $h_r = \frac{1}{2}\ln 2 \approx 0.34657$ ),
# Maclaurin's series expands around one endpoint ( $r = 0$ ), leaving endpoint error dominated by the
# first omitted term at $r = \ln 2$:
#
# $$
# e^{\ln 2} - T_d(\ln 2) \approx \frac{(\ln 2)^{d+1}}{\Gamma(d + 2)}
# $$
#
# Conversely, expressing $r = h_r (1 + s)$ with $s \in [-1, 1]$ shows that the monic degree $(d + 1)$
# polynomial of minimal uniform norm on $[0, \ln 2]$ is $2^{-d} h_r^{d+1} T_{d+1}(s)$, which shrinks
# the uniform minimax error by an extra factor of $2^{2d + 1}$ relative to endpoint Taylor expansion:
#
# $$
# E_d^{\text{Remez}} \approx \frac{e^{h_r} (\ln 2)^{d+1}}{2^{2d + 1} \Gamma(d + 2)}
# $$
#
# At $d = 10$, $2^{21} \approx 2.1 \times 10^6$, explaining why Remez achieves $\sim 10^6\times$
# smaller worst-case error than the Maclaurin series of identical degree.

# %%
b_ln2 = float(np.log(2.0))
remez_rows = []
deg_list = list(range(2, 12))
err_remez_list, err_taylor_list = [], []

for d in deg_list:
    # Evaluate degrees d = 2..11 via approx.remez; at d = 11 the uniform error approaches the float64 rounding floor
    rz = approx.remez(np.exp, degree=d, a=0.0, b=b_ln2, tol=1e-13)
    # Maclaurin series evaluated recursively: term_k = term_{k-1} * b / k
    t_sum, term = 1.0, 1.0
    for k_idx in range(1, d + 1):
        term *= b_ln2 / k_idx
        t_sum += term
    t_err = abs(2.0 - t_sum)
    err_remez_list.append(rz["max_error"])
    err_taylor_list.append(t_err)
    remez_rows.append((d, rz["max_error"], t_err, t_err / max(rz["max_error"], 1e-17)))

u_f64 = np.finfo(float).eps / 2.0
assert err_remez_list[deg_list.index(10)] > u_f64  # degree 10 (1.11e-15) remains above unit roundoff 1.11e-16
assert err_taylor_list[deg_list.index(10)] / err_remez_list[deg_list.index(10)] > 4.0e5

table(
    [r for r in remez_rows if r[0] in (2, 4, 6, 8, 10, 11)],
    ["Degree d", "Remez max error", "Maclaurin error at ln 2", "Ratio Maclaurin / Remez"],
    fmt="%.2e",
)
print(f"\nIEEE 754 double-precision unit roundoff u = {u_f64:.2e}: degree 10 leaves {err_remez_list[8]:.2e}, degree 11 hits rounding floor {err_remez_list[9]:.2e}")

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - **Degree 11 reaches the IEEE 754 double-precision rounding floor on [0, ln 2]:** At degree 10, Remez minimax error
#   is `1.11e-15` ( $\approx 5\text{ ulp}$ on $[1, 2]$ ), and one additional degree ( $d = 11$ ) pushes the
#   approximation error down to `6.66e-16` ( $3\text{ ulp}$ in `float64` ).
# - **Over four-hundred-thousand-fold advantage over Taylor series:** At degree 10, Maclaurin's error at $r = \ln 2$
#   is still `4.72e-10` — `4.25e5` times larger than Remez — because Taylor series expends all $11$
#   derivative conditions at $r = 0$ instead of balancing error across $[0, \ln 2]$.
#
# ---
#
# ## Exercise 3 — [Extend] Natural Cubic Spline from Scratch via Thomas Tridiagonal Elimination
#
# ### Problem Goal and Engineering Strategy
#
# We build `natural_spline_scratch(x, y)` directly from equation (7.4) using `linalg.thomas`, confirm
# machine-precision agreement with `approx.CubicSpline(x, y, "natural")` on $\sin x$ over $[0, 2\pi]$,
# verify why $\sin x$ achieves full $\mathcal{O}(h^4)$ convergence even under natural end conditions,
# and present a two-panel verification figure covering Exercises 2 and 3.
#
# ### Step-by-Step Mathematical Derivation
#
# Setting $M_0 = M_{n-1} = 0$ in equation (7.4) leaves an $(n - 2) \times (n - 2)$ tridiagonal system
# for $\mathbf{M} _ {\text{int}} = [M_1, \dots, M_{n-2}]^{\mathsf{T}}$ with diagonal
# $2(h_0 + h_1), \dots, 2(h_{n-3} + h_{n-2})$, off-diagonals $h_1, \dots, h_{n-3}$, and right-hand side
# $6(d_1 - d_0), \dots, 6(d_{n-2} - d_{n-3})$. On interval $[x_i, x_{i+1}]$ with local distances
# $a = x_{i+1} - t$ and $b = t - x_i$, integrating $S''(t) = (M_i a + M_{i+1} b)/h_i$ twice and matching
# $S(x_i) = y_i, S(x_{i+1}) = y_{i+1}$ gives
#
# $$
# S(t) = \frac{M_i a^3 + M_{i+1} b^3}{6 h_i} + \left(\frac{y_i}{h_i} - \frac{M_i h_i}{6}\right)a + \left(\frac{y_{i+1}}{h_i} - \frac{M_{i+1} h_i}{6}\right)b
# $$
#
# Because $\frac{\mathrm{d}^2}{\mathrm{d}x^2}(\sin x) = -\sin x$ vanishes identically at $x = 0$ and
# $x = 2\pi$, $M_0 = M_{n-1} = 0$ matches the exact second derivative of $\sin x$ at both boundaries,
# eliminating the $\mathcal{O}(h^2)$ natural-spline boundary penalty and preserving $\mathcal{O}(h^4)$
# global accuracy.

# %%
def natural_spline_scratch(x: np.ndarray, y: np.ndarray):
    """Pure-NumPy + Thomas O(n) natural cubic spline matching equation (7.4)."""
    xk = np.asarray(x, dtype=float)
    yk = np.asarray(y, dtype=float)
    n = len(xk)
    h = np.diff(xk)
    d = np.diff(yk) / h
    M = np.zeros(n)
    if n > 2:
        sub = np.r_[0.0, h[1:-1]]
        diag = 2.0 * (h[:-1] + h[1:])
        sup = np.r_[h[1:-1], 0.0]
        rhs = 6.0 * np.diff(d)
        M[1:-1] = la.thomas(sub, diag, sup, rhs)

    def eval_spline(t):
        t_arr = np.asarray(t, dtype=float)
        i = np.clip(np.searchsorted(xk, t_arr, side="right") - 1, 0, n - 2)
        a = xk[i + 1] - t_arr
        b = t_arr - xk[i]
        hi = h[i]
        return (M[i] * a**3 + M[i + 1] * b**3) / (6.0 * hi) + (yk[i] / hi - M[i] * hi / 6.0) * a + (
            yk[i + 1] / hi - M[i + 1] * hi / 6.0
        ) * b

    return eval_spline


x9 = np.linspace(0.0, 2.0 * np.pi, 9)
y9 = np.sin(x9)
t_test = np.linspace(0.0, 2.0 * np.pi, 1001)
S_my = natural_spline_scratch(x9, y9)
S_ref = approx.CubicSpline(x9, y9, "natural")
assert np.allclose(S_my(t_test), S_ref(t_test), atol=1e-14)

ms_sin = np.array([8, 16, 32, 64])
hs_sin = 2.0 * np.pi / ms_sin
errs_sin = [
    float(np.max(np.abs(natural_spline_scratch(np.linspace(0, 2 * np.pi, int(m) + 1), np.sin(np.linspace(0, 2 * np.pi, int(m) + 1)))(t_test) - np.sin(t_test))))
    for m in ms_sin
]
orders_sin = np.log2(np.array(errs_sin[:-1]) / np.array(errs_sin[1:]))
assert np.all(orders_sin > 3.95)

print(
    f"Max |natural_spline_scratch - approx.CubicSpline| (9 knots): {np.max(np.abs(S_my(t_test) - S_ref(t_test))):.2e}\n"
    f"Empirical convergence orders on sin(x) [0, 2pi]: {np.round(orders_sin, 3).tolist()} (exact 4.000)"
)

# %%
fig, axes = figure(1, 2)

# Panel (a): Exercise 2 Remez minimax vs Maclaurin uniform error decay on exp([0, ln 2])
axes[0].semilogy(deg_list, err_taylor_list, "s--", color=COLORS["crimson"], ms=4.4, label="Maclaurin series at $\\ln 2$")
axes[0].semilogy(deg_list, err_remez_list, "o-", color=COLORS["cobalt"], ms=4.4, label="Remez minimax on $[0, \\ln 2]$")
axes[0].axhline(u_f64, color=COLORS["plum"], ls=":", lw=1.3, label="Float64 unit roundoff $u$")
axes[0].set_xlabel("Polynomial degree $d$ (-)")
axes[0].set_ylabel("Maximum error on $[0, \\ln 2]$ (-)")
axes[0].set_xticks(deg_list)
axes[0].set_ylim(3e-17, 1e-1)
axes[0].legend(loc="upper right", fontsize=7.4)
panel_label(axes[0], "(a)", "Remez vs Maclaurin for $e^x$")

# Panel (b): Exercise 3 scratch natural spline O(h^4) convergence on sin(x)
axes[1].loglog(hs_sin, errs_sin, "o-", color=COLORS["cobalt"], ms=4.8, label="Scratch natural spline on $\\sin x$")
slope_triangle(axes[1], 0.13, 1.8e-5, 4.0, width_decades=0.30, label="slope $4$", above=True)
axes[1].set_xticks([0.1, 0.2, 0.4, 0.8])
axes[1].xaxis.set_major_formatter(mticker.ScalarFormatter())
axes[1].xaxis.set_minor_formatter(mticker.NullFormatter())
axes[1].set_xlabel("Knot spacing $h$ (rad)")
axes[1].set_ylabel("Max error $\\|S - \\sin\\|_\\infty$ (-)")
axes[1].legend(loc="lower right", fontsize=7.6)
panel_label(axes[1], "(b)", "Scratch natural spline convergence")

show_figure(fig, "sol07_remez_exp_and_natural_spline")

# %% [markdown]
# **Figure S7.1.** (a) Maximum uniform approximation error of Remez minimax polynomials versus Maclaurin expansion at $\ln 2$ for $e^x$ on $[0, \ln 2]$ across degrees $d \in \{2, \dots, 11\}$. (b) Fourth-order convergence of a from-scratch natural cubic spline on $\sin x$.
#
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# Our standalone `natural_spline_scratch` reproduces `approx.CubicSpline` to `1.11e-16` across all
# 1001 evaluation points and achieves empirical convergence orders `[4.079, 4.021, 4.005]` on
# $\sin x$, confirming fourth-order accuracy whenever natural end conditions align with vanishing
# endpoint curvature.
#
# ### How to Read the Verification Figure
#
# - **Panel (a) — Remez minimax versus Maclaurin decay for `exp(x)` (Exercise 2):** On semi-log axes,
#   the cobalt Remez line outpaces the crimson Maclaurin curve by an extra factor of $4$ per degree
#   ( $2^{2d+1}$ total factor), approaching the plum dotted IEEE 754 `float64` unit-roundoff floor at
#   degree $d = 11$.
# - **Panel (b) — Scratch natural cubic spline refinement (Exercise 3):** Log–log maximum error on
#   $\sin x$ follows the slope-4 reference triangle cleanly across three mesh doublings ( $m = 8, 16, 32, 64$ )
#   down to $2.42 \times 10^{-7}$ at $m = 64$.
