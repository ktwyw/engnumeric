# %% [markdown]
# # 07 · Interpolation, Splines, and Uniform Approximation
#
# Physical experiments, thermodynamic steam tables, CAD geometry kernels, and expensive CFD runs
# supply function values at discrete points; engineering simulation and control require smooth
# evaluations, derivatives, and integrals everywhere in between. Choosing an interpolant or
# approximant is a three-way trade-off among accuracy order, conditioning stability, and geometric
# shape fidelity. A single high-degree polynomial diverges violently on equispaced grids yet converges
# exponentially at Chebyshev nodes when evaluated in barycentric form; $C^2$ cubic splines achieve
# fourth-order accuracy on arbitrary meshes yet overshoot sharp knees on monotone data where
# Fritsch–Carlson PCHIP preserves monotonicity; B-splines provide compact local control; Remez
# exchange constructs optimal equioscillating minimax polynomials for math-library kernels; and
# radial basis functions extend smooth interpolation to unstructured scattered points in arbitrary
# dimensions.
#
# **Prerequisites:** Tridiagonal and dense linear systems, least squares, and conditioning
# (Chapter 04).
#
# **Estimated time:** 75 min.

# %%
import matplotlib.ticker as mticker
from scipy import interpolate as si
from engnumeric import approx, datasets

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Eliminate the Runge phenomenon and instability in polynomial interpolation:** Evaluate global
#    interpolants in $\mathcal{O}(n)$ operations via the second barycentric formula, explain node
#    sensitivity through the Lebesgue constant $\Lambda_n$, and achieve spectral accuracy at
#    Chebyshev nodes and via Clenshaw's Chebyshev-series recurrence.
# 2. **Select cubic spline boundary conditions and verify fourth-order convergence:** Formulate the
#    tridiagonal second-derivative continuity system for natural, clamped, not-a-knot, and periodic
#    cubic splines, and confirm $\mathcal{O}(h^4)$ error decay under grid refinement.
# 3. **Preserve physical monotonicity and local support:** Contrast $C^2$ cubic splines against $C^1$
#    monotone Fritsch–Carlson PCHIP on a 2 MW wind-turbine power curve, and construct compactly
#    supported Cox–de Boor B-spline bases satisfying partition of unity.
# 4. **Construct minimax polynomials and scattered-data surfaces:** Compute optimal uniform
#    approximations via the Remez exchange algorithm (verifying Chebyshev's equioscillation theorem)
#    and interpolate multi-dimensional scattered measurements with thin-plate radial basis functions.
#
# ### Engineering Context
#
# Consider a 2 MW variable-speed pitch-regulated wind turbine (`power_curve.csv`) tabulated at
# integer wind speeds $v \in \{0, 1, \dots, 26\}\text{ m/s}$: output is $0\text{ kW}$ below cut-in
# ( $3\text{ m/s}$ ), rises cubically to rated power ( $2000\text{ kW}$ at $12\text{ m/s}$ ), holds flat
# across the pitch-controlled plateau ( $12\text{ to }25\text{ m/s}$ ), and drops to $0\text{ kW}$ past
# cut-out ( $26\text{ m/s}$ ):
#
# - **Why global polynomials and oscillatory splines fail in turbine controllers:** Feeding a lookup
#   curve into a real-time torque/pitch controller or grid curtailment simulator demands strict
#   physical bounds ( $0 \le P(v) \le 2000\text{ kW}$ ) and monotonicity between cut-in and rated speed.
#   Any interpolant that invents negative power at $2.6\text{ m/s}$ or $2098\text{ kW}$ spikes above
#   nameplate rating corrupts control setpoints.
# - **When global polynomials excel:** Conversely, inside compiled floating-point elementary functions
#   ( $\sqrt{x}, e^x$ ) or spectral PDE solvers where evaluation points are free to choose, Chebyshev
#   and Remez minimax polynomials deliver 16-digit accuracy in a dozen multiply-adds.
#
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Barycentric Lagrange Form, Chebyshev Nodes, and Lebesgue Constants
#
# Given $n + 1$ distinct nodes $x_0 < x_1 < \dots < x_n$ with values $y_j = f(x_j)$, the unique
# interpolating polynomial $p_n \in \mathcal{P} _ n$ written in Lagrange basis
# $\ell_j(t) = \prod_{k \neq j} (t - x_k) / (x_j - x_k)$ rearranges — after dividing by the identity
# $1 \equiv \sum_{j=0}^{n} \ell_j(t)$ — into Berrut and Trefethen's **second barycentric form**:
#
# $$
# p_n(t) = \frac{\displaystyle\sum_{j=0}^{n} \frac{w_j y_j}{t - x_j}}{\displaystyle\sum_{j=0}^{n} \frac{w_j}{t - x_j}}, \qquad w_j = \frac{1}{\displaystyle\prod_{k \neq j} (x_j - x_k)} \tag{7.1}
# $$
#
# Common scale factors in $w_j$ cancel between numerator and denominator, preventing overflow. For
# $(n + 1)$ times continuously differentiable $f$ on $[a, b]$, the interpolation remainder and the
# **Lebesgue constant** $\Lambda_n$ comparing $\mathcal{I} _ n f = p_n$ against the best uniform
# polynomial $p_n^{\ast}$ satisfy
#
# $$
# f(t) - p_n(t) = \frac{f^{(n+1)}(\xi)}{\Gamma(n + 2)}\prod_{j=0}^{n}(t - x_j), \qquad \lVert f - p_n \rVert_{\infty} \le (1 + \Lambda_n)\lVert f - p_n^{\ast} \rVert_{\infty}, \qquad \Lambda_n = \max_{t \in [a,b]} \sum_{j=0}^{n} \lvert \ell_j(t) \rvert \tag{7.2}
# $$
#
# where $\Gamma(n + 2) = 1 \cdot 2 \cdots (n + 1)$. On equispaced nodes, $\prod \lvert t - x_j \rvert$
# swells near $\pm 1$ and $\Lambda_n \sim \frac{2^{n+1}}{e n \ln n}$ explodes exponentially (Runge's
# phenomenon). Clustering nodes at **second-kind Chebyshev extrema**
# $x_j = -\cos(\pi j / n)$ ( $j = 0, \dots, n$ ) equidistributes $\prod (t - x_j)$, yields closed-form
# alternating weights $w_j = (-1)^j$ (with $w_0, w_n$ halved), and bounds
# $\Lambda_n \le \frac{2}{\pi}\ln(n + 1) + 1$ ( $\Lambda_{80} < 3.8$ ).
#
# ### Chebyshev Series and Clenshaw's Recurrence
#
# Expanding $f(s)$ on $[-1, 1]$ in Chebyshev polynomials $T_k(s) = \cos(k \arccos s)$
# ( $T_{k+1}(s) = 2 s T_k(s) - T_{k-1}(s)$ ) via discrete cosine quadrature at first-kind roots
# $\theta_j = \pi(j + \frac{1}{2})/m$ produces spectral coefficients $c_k$. **Clenshaw's recurrence**
# evaluates $\sum_{k=0}^{m-1} c_k T_k(s)$ backward in $\mathcal{O}(m)$ stable operations:
#
# $$
# b_{m} = b_{m+1} = 0, \qquad b_k = 2 s b_{k+1} - b_{k+2} + c_k \quad (k = m - 1, \dots, 1), \qquad p(s) = s b_1 - b_2 + c_0 \tag{7.3}
# $$
#
# ### Cubic Splines, Monotone PCHIP, B-Splines, Remez Minimax, and RBFs
#
# On knots $x_0 < x_1 < \dots < x_n$ with intervals $h_i = x_{i+1} - x_i$ and secant slopes
# $d_i = (y_{i+1} - y_i)/h_i$, a $C^2$ cubic spline is uniquely parameterised by its knot second
# derivatives $M_i = S''(x_i)$. Enforcing continuity of $S'(x_i^{-}) = S'(x_i^{+})$ at interior knots
# $i = 1, \dots, n - 1$ yields the strictly diagonally dominant tridiagonal moment system
#
# $$
# h_{i-1} M_{i-1} + 2(h_{i-1} + h_i) M_i + h_i M_{i+1} = 6(d_i - d_{i-1}), \qquad i = 1, \dots, n - 1 \tag{7.4}
# $$
#
# closed by two end conditions (`natural` $M_0 = M_n = 0$; `clamped` matching $S'(x_0), S'(x_n)$;
# `not-a-knot` enforcing $S'''$ continuity at $x_1, x_{n-1}$; or `periodic`). To eliminate overshoot
# on monotone data, **Fritsch–Carlson PCHIP** relaxes $C^2$ continuity to $C^1$ Hermite cubics, setting
# knot slope $m_i = 0$ wherever $d_{i-1} d_i \le 0$ and otherwise using the weighted harmonic mean
#
# $$
# \frac{w_1 + w_2}{m_i} = \frac{w_1}{d_{i-1}} + \frac{w_2}{d_i}, \qquad w_1 = 2 h_i + h_{i-1}, \quad w_2 = h_i + 2 h_{i-1} \tag{7.5}
# $$
#
# Finally, by **Chebyshev's equioscillation theorem**, $p_n^{\ast} \in \mathcal{P} _ n$ minimises
# $\lVert f - p \rVert_{\infty}$ on $[a, b]$ if and only if $f(x) - p_n^{\ast}(x)$ attains its maximum
# magnitude $\pm E$ with alternating signs at $n + 2$ ordered reference points
# $a \le r_0 < r_1 < \dots < r_{n+1} \le b$, which the **Remez exchange algorithm** solves iteratively.
# For scattered multi-dimensional sites $\{\mathbf{p} _ j\} _ {j=1}^{N} \subset \mathbb{R}^d$, a
# **thin-plate radial basis function** (RBF) forms
# $s(\mathbf{x}) = \sum_{j=1}^{N} w_j \phi(\lVert \mathbf{x} - \mathbf{p} _ j \rVert_2) + c_0 + \mathbf{c}^{\mathsf{T}}\mathbf{x}$
# with $\phi(r) = r^2 \ln r$ subject to $\sum_j w_j = 0$ and $\sum_j w_j \mathbf{p} _ j = \mathbf{0}$.
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $x_j, y_j, w_j$ | Interpolation nodes, data values, and barycentric weights | Domain and response units |
# | $\Lambda_n$ | Lebesgue constant $\max_t \sum_j \lvert \ell_j(t) \rvert$ | Dimensionless, $\Lambda_n \ge 1$ |
# | $T_k(s), c_k$ | Degree $k$ Chebyshev polynomial and series expansion coefficient | $s \in [-1, 1]$ |
# | $h_i, d_i, M_i$ | Knot spacing, secant slope $(y_{i+1} - y_i)/h_i$, and knot curvature $S''(x_i)$ | $x$, $y/x$, and $y/x^2$ units |
# | $E$ | Levelled Remez minimax equioscillation error | Response units |
#
# ### Worked Arithmetic Example
#
# Verify two calculations by hand:
#
# 1. **Second-kind Chebyshev barycentric evaluation on a quadratic test function:**
#    For $n = 2$ on $f(t) = t^2$ at $t = 0.5$, nodes are $x = [-1, 0, +1]$ with values $y = [1, 0, 1]$ and analytic Chebyshev weights
#    $w = [\frac{1}{2}, -1, \frac{1}{2}]$. At $t = 0.5$, differences $t - x_j$ are $[1.5, 0.5, -0.5]$,
#    giving ratios $q_j = w_j / (t - x_j) = [\frac{1}{3}, -2, -1]$. Summing denominator
#    $\sum q_j = \frac{1}{3} - 3 = -\frac{8}{3}$ and numerator
#    $\sum q_j y_j = \frac{1}{3}(1) - 2(0) - 1(1) = -\frac{2}{3}$ yields
#    $p_2(0.5) = (-\frac{2}{3}) / (-\frac{8}{3}) = 0.25 = (0.5)^2$ identically.
# 2. **Fritsch–Carlson PCHIP slope at the rated-power knee of `power_curve.csv`:**
#    In `power_curve.csv`, $P(11) = 1533.2\text{ kW}$, $P(12) = 2000.0\text{ kW}$, and
#    $P(13) = 2000.0\text{ kW}$ ( $h_{11} = h_{12} = 1\text{ m/s}$ ). The left secant is
#    $d_{11} = 466.8\text{ kW/(m/s)}$ while the plateau secant is $d_{12} = 0.0\text{ kW/(m/s)}$.
#    Because $d_{11} d_{12} = 0 \le 0$, PCHIP sets $m_{12} = 0$ immediately, clamping the curve
#    horizontally onto the $2000\text{ kW}$ plateau without overshoot, whereas a $C^2$ cubic spline is
#    forced by equation (7.4) to enter $v = 12\text{ m/s}$ with positive slope and overshoot above
#    $2000\text{ kW}$ on $[12, 13]\text{ m/s}$.

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# Below we implement closed-form Chebyshev barycentric interpolation (equation 7.1) and Clenshaw's
# backward recurrence (equation 7.3) in pure NumPy and verify exact agreement against
# `approx.barycentric` and `approx.clenshaw`.

# %%
def scratch_chebyshev_barycentric(y_vals: np.ndarray, t_eval: np.ndarray) -> np.ndarray:
    """Evaluate the second-kind Chebyshev interpolant in O(n) via equation (7.1)."""
    m_pts = len(y_vals)
    x_nodes = -np.cos(np.pi * np.arange(m_pts) / (m_pts - 1))
    w = (-1.0) ** np.arange(m_pts)
    w[0] *= 0.5
    w[-1] *= 0.5
    t_arr = np.atleast_1d(np.asarray(t_eval, dtype=float))
    diff = t_arr[:, None] - x_nodes[None, :]
    hit = diff == 0.0
    diff[hit] = 1.0
    q = w[None, :] / diff
    out = (q @ y_vals) / np.sum(q, axis=1)
    r_idx, c_idx = np.nonzero(hit)
    out[r_idx] = y_vals[c_idx]
    return out


def scratch_clenshaw(coeffs: np.ndarray, t_eval: np.ndarray, a: float = -1.0, b: float = 1.0) -> np.ndarray:
    """Backward three-term Clenshaw evaluation of sum c_k T_k(s) on [a, b]."""
    s = (2.0 * np.asarray(t_eval, dtype=float) - (a + b)) / (b - a)
    b1 = np.zeros_like(s)
    b2 = np.zeros_like(s)
    for ck in coeffs[:0:-1]:
        b1, b2 = 2.0 * s * b1 - b2 + ck, b1
    return s * b1 - b2 + coeffs[0]


runge_fn = lambda t: 1.0 / (1.0 + 25.0 * t**2)  # noqa: E731
t_grid = np.linspace(-1.0, 1.0, 2001)
xc_21 = approx.chebyshev_points(21)
yc_21 = runge_fn(xc_21)

p_scratch = scratch_chebyshev_barycentric(yc_21, t_grid)
p_lib = approx.barycentric(xc_21, yc_21, approx.chebyshev_weights(21))(t_grid)
assert np.allclose(p_scratch, p_lib, rtol=1e-14, atol=1e-14)

f_osc = lambda t: np.exp(t) * np.sin(5.0 * t)  # noqa: E731
c_32 = approx.chebyshev_coefficients(f_osc, 32)
cl_scratch = scratch_clenshaw(c_32, t_grid)
cl_lib = approx.clenshaw(c_32, t_grid)
assert np.allclose(cl_scratch, cl_lib, rtol=1e-14, atol=1e-14)
assert np.max(np.abs(cl_lib - f_osc(t_grid))) < 1e-13

print(
    f"Barycentric Chebyshev (n=20) max |scratch - library| = {np.max(np.abs(p_scratch - p_lib)):.2e}\n"
    f"Clenshaw 32-term max error on exp(t)*sin(5t) = {np.max(np.abs(cl_lib - f_osc(t_grid))):.2e}"
)

# %% [markdown]
# > **Numerical Watch-Outs:**
# > - **Never fit or evaluate high-degree interpolants in the monomial basis:** Constructing a degree
# >   $80$ Vandermonde system $\sum_{k=0}^{80} a_k t^k$ overflows conditioning ( $\kappa > 10^{20}$ )
# >   even at Chebyshev nodes. Barycentric weights (`approx.chebyshev_weights`) and Clenshaw's
# >   recurrence bypass monomials entirely and remain stable at degrees in the thousands.
# > - **Unscaled barycentric product overflow at large degree:** Computing $\prod_{k \neq j} (x_j - x_k)$
# >   naively on $[-1, 1]$ underflows below `1e-308` around $n \approx 1000$ because the average
# >   factor magnitude is $1/2$ (transfinite diameter of $[-1, 1]$ ). Use analytic Chebyshev weights
# >   when nodes are Chebyshev, or rescale differences by $2 / (b - a)$ in logarithmic/rescaled loops.
# > - **Natural cubic spline accuracy loss near boundaries:** Forcing $S''(a) = S''(b) = 0$ when
# >   $f''(a), f''(b) \neq 0$ degrades boundary convergence from $\mathcal{O}(h^4)$ to $\mathcal{O}(h^2)$.
# >   Use `clamped` when end derivatives are known, or `not-a-knot` when they are not.
#
# ## 4. Library Workflow and Publication Visuals
#
# ### Runge's Phenomenon, Lebesgue Constants, and Cubic Spline Convergence
#
# We first quantify equispaced divergence versus Chebyshev spectral convergence and Lebesgue constants
# across polynomial degrees $n \in \{10, 20, 40, 60\}$ ( $11, 21, 41, 61$ nodes) on Runge's function,
# then verify $\mathcal{O}(h^4)$ error reduction ( $16\times$ per halving) of clamped `CubicSpline` on
# $\sin x$ and compare natural, not-a-knot, and clamped boundary conditions on $\cos x$ over $[0, 2\pi]$.

# %%
runge_rows = []
for n_pts in (11, 21, 41, 61):
    xe = np.linspace(-1.0, 1.0, n_pts)
    xc = approx.chebyshev_points(n_pts)
    err_eq = float(np.max(np.abs(approx.barycentric(xe, runge_fn(xe))(t_grid) - runge_fn(t_grid))))
    err_ch = float(np.max(np.abs(approx.barycentric(xc, runge_fn(xc), approx.chebyshev_weights(n_pts))(t_grid) - runge_fn(t_grid))))
    leb_eq = approx.lebesgue_constant(xe)
    leb_ch = approx.lebesgue_constant(xc)
    runge_rows.append((n_pts - 1, err_eq, leb_eq, err_ch, leb_ch))

assert runge_rows[-1][1] > 1e4 and runge_rows[-1][2] > 1e13
assert runge_rows[-1][3] < 1e-2 and runge_rows[-1][4] < 3.6

xs_fine = np.linspace(0.0, 2.0 * np.pi, 1001)
spline_errs = []
for m_int in (8, 16, 32, 64):
    xm = np.linspace(0.0, 2.0 * np.pi, m_int + 1)
    sp = approx.CubicSpline(xm, np.sin(xm), bc="clamped", slopes=(1.0, 1.0))
    spline_errs.append(float(np.max(np.abs(sp(xs_fine) - np.sin(xs_fine)))))

spline_ratios = np.array(spline_errs[:-1]) / np.array(spline_errs[1:])
assert np.all(spline_ratios > 15.5) and np.isclose(spline_ratios[-1], 16.0, atol=0.2)

table(runge_rows, ["Degree", "Equispaced max err", "Equispaced Lebesgue", "Chebyshev max err", "Chebyshev Lebesgue"], fmt="%.2e")
print(
    f"\nClamped CubicSpline errors on sin(x) (m = 8, 16, 32, 64): {[f'{e:.2e}' for e in spline_errs]}\n"
    f"Refinement ratios e(h)/e(h/2): {np.round(spline_ratios, 2).tolist()} (theoretical O(h^4) = 16.00)"
)

# %%
fig, axes = figure(1, 2)

# Panel (a): Runge's function interpolated on 15 equispaced vs 15 and 31 Chebyshev nodes
xe15 = np.linspace(-1.0, 1.0, 15)
xc15 = approx.chebyshev_points(15)
xc31 = approx.chebyshev_points(31)

axes[0].plot(t_grid, runge_fn(t_grid), "-", color=COLORS["ink"], lw=1.8, label="Exact $1 / (1 + 25 t^2)$")
axes[0].plot(t_grid, approx.barycentric(xe15, runge_fn(xe15))(t_grid), "--", color=COLORS["crimson"], lw=1.4, label="Equispaced ($n = 15$)")
axes[0].plot(t_grid, approx.barycentric(xc15, runge_fn(xc15))(t_grid), "-.", color=COLORS["cerulean"], lw=1.6, label="Chebyshev ($n = 15$)")
axes[0].plot(t_grid, approx.barycentric(xc31, runge_fn(xc31))(t_grid), ":", color=COLORS["cobalt"], lw=1.9, label="Chebyshev ($n = 31$)")
axes[0].scatter(xc15, runge_fn(xc15), color=COLORS["cobalt"], s=18, zorder=4)
axes[0].set_xlabel("Coordinate $t$ (-)")
axes[0].set_ylabel("Function value $f(t)$ (-)")
axes[0].set_xlim(-1.03, 1.03)
axes[0].set_ylim(-0.65, 1.58)
axes[0].legend(loc="upper center", fontsize=7.2, ncol=2)
panel_label(axes[0], "(a)", "Runge phenomenon vs Chebyshev nodes")

# Panel (b): Clamped CubicSpline O(h^4) vs Natural CubicSpline O(h^2) on cos(x) with nonzero f''(0)
ms_conv = np.array([8, 16, 32, 64, 128])
hs_conv = 2.0 * np.pi / ms_conv
err_clamp_cos = [
    float(np.max(np.abs(approx.CubicSpline(np.linspace(0, 2 * np.pi, int(m) + 1), np.cos(np.linspace(0, 2 * np.pi, int(m) + 1)), "clamped", (0.0, 0.0))(xs_fine) - np.cos(xs_fine))))
    for m in ms_conv
]
err_nat_cos = [
    float(np.max(np.abs(approx.CubicSpline(np.linspace(0, 2 * np.pi, int(m) + 1), np.cos(np.linspace(0, 2 * np.pi, int(m) + 1)), "natural")(xs_fine) - np.cos(xs_fine))))
    for m in ms_conv
]
err_nak_cos = [
    float(np.max(np.abs(approx.CubicSpline(np.linspace(0, 2 * np.pi, int(m) + 1), np.cos(np.linspace(0, 2 * np.pi, int(m) + 1)), "not-a-knot")(xs_fine) - np.cos(xs_fine))))
    for m in ms_conv
]

axes[1].loglog(hs_conv, err_nat_cos, "s--", color=COLORS["crimson"], ms=4.3, label="Natural BC ($S''=0 \\neq f''$)")
axes[1].loglog(hs_conv, err_nak_cos, "^-.", color=COLORS["cerulean"], ms=4.4, label="Not-a-knot BC")
axes[1].loglog(hs_conv, err_clamp_cos, "o-", color=COLORS["cobalt"], ms=4.4, label="Clamped BC (exact slope)")
slope_triangle(axes[1], 0.10, 6.0e-3, 2.0, width_decades=0.32, label="slope $2$", above=True)
slope_triangle(axes[1], 0.062, 6.0e-7, 4.0, width_decades=0.26, label="slope $4$", above=True)
axes[1].set_xticks([0.05, 0.1, 0.2, 0.4, 0.8])
axes[1].xaxis.set_major_formatter(mticker.ScalarFormatter())
axes[1].xaxis.set_minor_formatter(mticker.NullFormatter())
axes[1].set_ylim(4e-9, 3e-1)
axes[1].set_xlabel("Knot spacing $h$ (rad)")
axes[1].set_ylabel("Max error $\\|S - \\cos\\|_\\infty$ (-)")
axes[1].legend(loc="lower right", fontsize=7.4)
panel_label(axes[1], "(b)", "Cubic spline boundary convergence")

show_figure(fig, "ch07_runge_chebyshev_and_spline_order")

# %% [markdown]
# **Figure 7.1.** (a) Runge boundary oscillation on equispaced nodes versus uniform barycentric convergence on Chebyshev nodes for $1 / (1 + 25x^2)$. (b) Fourth-order $\mathcal{O}(h^4)$ mesh convergence of clamped and not-a-knot $C^2$ cubic splines.
#
# ### Wind-Turbine Power Curve Shape Preservation, B-Splines, Remez Minimax, and 2D RBFs
#
# Next we load `power_curve.csv` (2 MW turbine) to compare `CubicSpline(..., "not-a-knot")` against
# `approx.pchip` and `scipy.interpolate.PchipInterpolator`; verify Cox–de Boor B-spline partition of
# unity; compute the degree-4 Remez minimax polynomial for $\sqrt{x}$ on $[0.25, 1]$; and test 2D
# scattered-data thin-plate RBF interpolation on 60 random sensor sites.

# %%
pc_df = pd.read_csv(datasets.path("power_curve.csv"), comment="#")
v_tab, P_tab = pc_df.wind_m_s.to_numpy(), pc_df.power_kW.to_numpy()
vv = np.linspace(0.0, 26.0, 1301)

spl_pc = approx.CubicSpline(v_tab, P_tab, "not-a-knot")
pchip_pc = approx.pchip(v_tab, P_tab)
P_spl = spl_pc(vv)
P_pchip = pchip_pc(vv)
P_scipy = si.PchipInterpolator(v_tab, P_tab)(vv)

assert float(P_spl.max()) > 2050.0 and float(P_spl.min()) < -2.0
assert np.isclose(float(P_pchip.max()), 2000.0, atol=1e-12) and np.isclose(float(P_pchip.min()), 0.0, atol=1e-12)
assert np.all(np.diff(pchip_pc(np.linspace(0.0, 25.0, 1001))) >= -1e-10)
assert np.allclose(P_pchip, P_scipy, atol=1e-11)

# Cox-de Boor cubic B-spline partition of unity check
kn_vec = approx.clamped_knots(np.linspace(0.0, 1.0, 7), 3)
t_bs = np.linspace(0.0, 1.0, 301)
bs_sum = sum(approx.bspline_basis(kn_vec, 3, i, t_bs) for i in range(len(kn_vec) - 4))
assert np.allclose(bs_sum, 1.0, atol=1e-14)

# Remez minimax degree-4 approximation vs degree-4 Chebyshev interpolant on sqrt(x), [0.25, 1.0]
rz_sqrt = approx.remez(np.sqrt, degree=4, a=0.25, b=1.0)
cc_sqrt = approx.chebyshev_coefficients(np.sqrt, 5, a=0.25, b=1.0)
xq = np.linspace(0.25, 1.0, 2001)
err_rz_curve = np.sqrt(xq) - approx.clenshaw(rz_sqrt["coefficients"], xq, 0.25, 1.0)
err_ch_curve = np.sqrt(xq) - approx.clenshaw(cc_sqrt, xq, 0.25, 1.0)
assert np.isclose(rz_sqrt["max_error"], abs(rz_sqrt["E"]), rtol=1e-4)
assert rz_sqrt["max_error"] < float(np.max(np.abs(err_ch_curve)))

# 2D scattered thin-plate RBF test on 60 random sites
g7 = R(7)
pts_2d = g7.uniform(0.0, 1.0, (60, 2))
z_2d = np.sin(3.0 * pts_2d[:, 0]) * np.cos(2.0 * pts_2d[:, 1])
rbf_surf = approx.rbf(pts_2d, z_2d, kernel="thin_plate")
G_eval = np.column_stack([g.ravel() for g in np.meshgrid(np.linspace(0.15, 0.85, 40), np.linspace(0.15, 0.85, 40))])
rbf_rms = float(np.sqrt(np.mean((rbf_surf(G_eval) - np.sin(3.0 * G_eval[:, 0]) * np.cos(2.0 * G_eval[:, 1])) ** 2)))
assert rbf_rms < 0.01

summary_rows = [
    ("Not-a-knot CubicSpline (2 MW turbine)", float(P_spl.min()), float(P_spl.max()), "Violates [0, 2000] kW"),
    ("Fritsch-Carlson PCHIP (2 MW turbine)", float(P_pchip.min()), float(P_pchip.max()), "Monotone & bounded"),
    ("Chebyshev degree-4 on sqrt([0.25, 1])", -float(np.max(np.abs(err_ch_curve))), float(np.max(np.abs(err_ch_curve))), "Near-minimax"),
    ("Remez degree-4 on sqrt([0.25, 1])", -rz_sqrt["max_error"], rz_sqrt["max_error"], "Exact equioscillation"),
]
table(summary_rows, ["Approximant", "Min value / -err", "Max value / +err", "Diagnostic property"], fmt="%.4g")
print(f"\nPCHIP vs SciPy max difference: {np.max(np.abs(P_pchip - P_scipy)):.2e} kW | 2D Thin-plate RBF interior RMS error: {rbf_rms:.2e}")

# %% [markdown]
# #### How to Read the Shape-Preservation and Minimax Summary Table
#
# - **Wind-turbine bounds (`[0, 2000] kW`):** `CubicSpline` overshoots rated capacity to `2098 kW`
#   near cut-out ( $24.6\text{ m/s}$ ) and dips to `-3.27 kW` below cut-in ( $2.6\text{ m/s}$ ),
#   whereas `PCHIP` stays strictly within `[0.0, 2000.0] kW` and matches
#   SciPy's `PchipInterpolator` to $10^{-13}\text{ kW}$.
# - **Remez versus Chebyshev truncation:** On $\sqrt{x}$ over $[0.25, 1]$, degree-4 Chebyshev
#   series projection achieves `2.71e-4` max error, while Remez exchange levels the six error extrema in
#   3 iterations down to `1.72e-4` ( $36\text{ \%}$ smaller uniform error for the exact same evaluation
#   cost).

# %%
fig, axes = figure(1, 2)

# Panel (a): 2 MW wind-turbine power curve: CubicSpline overshoot vs monotone PCHIP
axes[0].axhline(2000.0, color=COLORS["ice"], lw=1.2)
axes[0].axhline(0.0, color=COLORS["ice"], lw=1.2)
axes[0].plot(vv, P_spl, "--", color=COLORS["crimson"], lw=1.5, label=f"CubicSpline (max {P_spl.max():.0f} kW)")
axes[0].plot(vv, P_pchip, "-", color=COLORS["cobalt"], lw=1.9, label="PCHIP (monotone)")
axes[0].plot(v_tab, P_tab, "o", color=COLORS["ink"], ms=3.8, label="Manufacturer table")
axes[0].set_xlabel("Hub-height wind speed $v$ (m/s)")
axes[0].set_ylabel("Electrical power output $P(v)$ (kW)")
axes[0].set_xlim(-0.4, 26.5)
axes[0].set_ylim(-140.0, 2780.0)
axes[0].legend(loc="upper left", fontsize=7.4)
panel_label(axes[0], "(a)", "Wind-turbine power curve interpolation")

# Panel (b): Remez degree-4 equioscillating error curve vs Chebyshev degree-4 error on sqrt(x)
ref_pts = rz_sqrt["reference"]
err_ref = np.sqrt(ref_pts) - approx.clenshaw(rz_sqrt["coefficients"], ref_pts, 0.25, 1.0)

axes[1].axhline(abs(rz_sqrt["E"]) * 1e5, color=COLORS["muted"], ls=":", lw=1.1, label=f"Minimax $\\pm |E| = \\pm {abs(rz_sqrt['E']) * 1e5:.2f}\\times 10^{{-5}}$")
axes[1].axhline(-abs(rz_sqrt["E"]) * 1e5, color=COLORS["muted"], ls=":", lw=1.1)
axes[1].plot(xq, err_ch_curve * 1e5, "--", color=COLORS["cerulean"], lw=1.5, label="Chebyshev interp. ($d = 4$)")
axes[1].plot(xq, err_rz_curve * 1e5, "-", color=COLORS["crimson"], lw=1.8, label="Remez minimax ($d = 4$)")
axes[1].plot(ref_pts, err_ref * 1e5, "o", color=COLORS["crimson"], ms=4.8, zorder=4)
axes[1].set_xlabel("Input argument $x$ (-)")
axes[1].set_ylabel("Approximation error $(f - p_4) \\times 10^5$ (-)")
axes[1].set_xlim(0.23, 1.02)
axes[1].set_ylim(-31.0, 44.0)
axes[1].legend(loc="upper right", fontsize=7.2)
panel_label(axes[1], "(b)", "Remez equioscillation on $\\sqrt{x}$")

show_figure(fig, "ch07_wind_power_pchip_and_remez")

# %% [markdown]
# **Figure 7.2.** (a) Overshoot-free Fritsch–Carlson PCHIP versus $C^2$ cubic spline interpolation of a 2 MW wind-turbine power curve (`power_curve.csv`, synthetic data). (b) Chebyshev equioscillation of the Remez minimax polynomial error on $\sqrt{x}$.
#
# ### How to Read Figures 7.1 and 7.2
#
# - **Figure 7.1(a) — Runge's phenomenon and Chebyshev resolution:** On 15 equispaced nodes (crimson
#   dashed), edge oscillations exceed $\pm 0.5$ even though the centre looks smooth. Switching to 15
#   Chebyshev extrema (cerulean dash-dot, blue markers clustered toward $\pm 1$ ) tames the wings
#   immediately, and 31 Chebyshev nodes (cobalt dotted) become visually indistinguishable from the
#   black analytical curve.
# - **Figure 7.1(b) — Cubic spline boundary-condition convergence on cos(x):** Because $\cos''(0) = \cos''(2\pi) = -1 \neq 0$,
#   forcing `natural` end conditions ( $S'' = 0$, crimson squares) caps global convergence at
#   $\mathcal{O}(h^2)$ (slope 2). Both `not-a-knot` (cerulean triangles) and `clamped` with exact end
#   slopes (cobalt circles) achieve full fourth-order $\mathcal{O}(h^4)$ convergence (slope 4).
# - **Figure 7.2(a) — 2 MW wind-turbine power curve:** Across the sharp rated knee at $12\text{ m/s}$
#   and the vertical cut-out drop between $25$ and $26\text{ m/s}$, `CubicSpline` (crimson dashed)
#   rings violently above $2000\text{ kW}$ and below $0\text{ kW}$, whereas `PCHIP` (cobalt solid)
#   tracks every plateau and ramp monotonically without inventing artificial extrema.
# - **Figure 7.2(b) — Chebyshev equioscillation of the Remez minimax polynomial:** The degree-4
#   Chebyshev series projection (cerulean dashed) concentrates smaller ripples near $x = 1$ and rises to
#   $2.71 \times 10^{-4}$ at $x = 0.25$. Remez exchange (crimson curve and 6 circular markers)
#   redistributes the error until all $d + 2 = 6$ alternating extrema touch the horizontal dotted
#   rails $\pm \lvert E \rvert = \pm 1.72 \times 10^{-4}$ identically, proving global optimality.
#
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Practical Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical / Algorithmic Cause | Numerical Consequence | Preventive Action / Diagnostic Check |
# | :--- | :--- | :--- | :--- |
# | **High-degree polynomial fit to fixed equispaced table** | Fitting degree $n \ge 10$ global polynomial to fixed uniform sensor logs | Exponential Lebesgue constant $\Lambda_n \sim 2^n$ produces massive edge ringing | Use piecewise `CubicSpline` or `pchip` when node locations are fixed; use global polynomials only at Chebyshev/Gauss nodes |
# | **Cubic spline overshoot on step/plateau tables** | Enforcing continuous $S''$ across flat-to-steep transitions (saturation, shocks, valve limits) | Unphysical negative concentrations/powers or exceedance of rated limits | Switch to `approx.pchip` (or tension/akima splines) whenever monotonicity or positivity is a physical invariant |
# | **Interpolating noisy experimental data** | Forcing an exact interpolant through $N$ noisy measurements instead of smoothing | Derivative $S'(x)$ amplifies measurement noise $\sigma$ as $\mathcal{O}(\sigma / h)$ | Use least-squares B-splines (`approx.bspline_lsq`) with fewer knots than data points or regression (Chapter 08) |
# | **Gaussian RBF ill-conditioning at flat shape parameter** | Taking shape parameter $\varepsilon \to 0$ in $\exp(-(\varepsilon r)^2)$ | Kernel matrix $\boldsymbol{\Phi}$ becomes nearly rank-1 ( $\kappa(\boldsymbol{\Phi}) \gg 1/u$ ) | Use scale-free polyharmonic `thin_plate` RBFs ( $r^2 \ln r$ + linear polynomial) or cross-validate $\varepsilon$ |
#
# ### Key Takeaways
#
# - **Nodes and basis decide polynomial behaviour separately:** Equispaced versus Chebyshev nodes
#   decide *mathematical* convergence ( $\Lambda_n$ ); monomials versus barycentric/Clenshaw decide
#   *floating-point* stability.
# - **Smoothness trades off against shape preservation:** $C^2$ cubic splines deliver $\mathcal{O}(h^4)$
#   accuracy on smooth functions; $C^1$ Fritsch–Carlson PCHIP sacrifices second-derivative continuity
#   to guarantee zero overshoot on monotone engineering tables.
# - **Equioscillation characterises best uniform approximation:** A degree $d$ polynomial is minimax
#   optimal on $[a, b]$ if and only if its error alternates sign across $d + 2$ equal-magnitude extrema.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: If a dataset is already recorded at 40 fixed equispaced timestamps, will switching from monomial evaluation to the stable barycentric formula eliminate Runge oscillations near the ends of the time window?</strong></summary>
#
# No. Barycentric evaluation eliminates *floating-point rounding instability* when evaluating the
# unique degree-39 interpolating polynomial, so it computes the true mathematical interpolant
# accurately — including its massive mathematical Runge oscillations caused by the equispaced nodes'
# Lebesgue constant $\Lambda_{39} > 10^9$. When nodes are fixed and equispaced, switch the *model* to
# piecewise splines (`CubicSpline` or `pchip`) or least-squares approximation.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: You halve the knot spacing h of a cubic spline interpolating f(x) = exp(x) on [0, 1]. By what factor does the maximum interior error decrease under clamped end conditions versus natural end conditions?</strong></summary>
#
# Because $f''(x) = e^x$ is nonzero at both $x = 0$ ( $f''(0) = 1$ ) and $x = 1$ ( $f''(1) = e$ ), a
# clamped spline supplied with exact end slopes $f'(0) = 1, f'(1) = e$ (or a `not-a-knot` spline)
# converges globally at fourth order $\mathcal{O}(h^4)$, shrinking maximum error by $2^4 = 16\times$
# per halving. A natural spline forces $S''(0) = S''(1) = 0 \neq f''$, creating an $\mathcal{O}(h^2)$
# boundary layer near the endpoints so the global maximum error shrinks by only $2^2 = 4\times$ per
# halving.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: How can you verify immediately whether a degree-5 polynomial approximation p(x) to cos(x) on [0, pi/2] is the exact minimax optimal polynomial without running another optimiser?</strong></summary>
#
# Plot or sample the error curve $e(x) = \cos(x) - p(x)$ across $[0, \pi/2]$ and count its alternating
# global extrema. By Chebyshev's equioscillation theorem, a degree $d = 5$ polynomial is the unique
# minimax approximation if and only if $e(x)$ attains its maximum absolute value $\pm \lVert e \rVert_{\infty}$
# at $d + 2 = 7$ ordered points $0 \le r_0 < r_1 < \dots < r_6 \le \pi/2$ with strictly alternating
# signs $e(r_{k+1}) = -e(r_k)$.
# </details>
#
# ## 6. Exercises and References
#
# Complete worked solutions with verification assertions and diagnostic figures are available in
# [Worked Solutions](../solutions/07_solutions.ipynb).
#
# 1. **[Verify] Annual energy production of the 2 MW wind turbine under CubicSpline versus PCHIP:**
#    Compute the expected mean electrical power $\bar{P} = \int_0^{26} P(u) w(u)\mathrm{d}u$ and
#    annual energy yield $E_{\text{yr}} = 8.76 \bar{P}\text{ MWh}$ ( $8760\text{ h/yr}$ ) of the
#    `power_curve.csv` turbine at a site governed by the Weibull wind-speed density
#    $w(u) = (k_w / c_w)(u / c_w)^{k_w - 1}\exp(-(u / c_w)^{k_w})$ with shape $k_w = 2.0$ and scale
#    $c_w = 8.0\text{ m/s}$. Integrate piecewise over each $1\text{ m/s}$ knot interval $[a, a + 1]$
#    using 8-point `quadrature.gauss_legendre` for both `approx.CubicSpline(v, P, "not-a-knot")` and
#    `approx.pchip(v, P)`. Explain why their annual energy totals differ by less than $0.05\text{ \%}$
#    even though `CubicSpline` violates rated power by $+98\text{ kW}$ and dips to $-3.3\text{ kW}$
#    locally below cut-in.
# 2. **[Diagnose] Minimax Remez approximation versus Maclaurin series for a double-precision `exp(x)` kernel:**
#    Hardware/software elementary-function libraries reduce $e^x$ to $2^m e^r$ with $r \in [0, \ln 2]$.
#    Compute minimax polynomials on $[0, \ln 2]$ for degrees $d = 2, 3, \dots, 11$ via
#    `approx.remez(np.exp, d, 0.0, np.log(2), tol=1e-13)` and compare their uniform maximum errors against the
#    degree $d$ Maclaurin polynomial $\sum_{k=0}^{d} r^k / \prod_{j=1}^{k} j$ evaluated at $r = \ln 2$.
#    Quantify the accuracy advantage of Remez at degree 10 and determine whether degree 10 or degree 11
#    is needed to push uniform error toward the IEEE 754 `float64` rounding floor ( $u = 2^{-53} \approx 1.11 \times 10^{-16}$ ).
# 3. **[Extend] Natural cubic spline from scratch via Thomas tridiagonal elimination:**
#    Implement `natural_spline_scratch(x, y)` in pure NumPy + `linalg.thomas` directly from equation
#    (7.4) across $N = \text{len}(x)$ knots with $M_0 = M_{N-1} = 0$, returning a vectorised evaluator $S(t)$ on $[x_0, x_{N-1}]$.
#    Verify machine-precision agreement ( $\le 10^{-14}$ ) against `approx.CubicSpline(x, y, "natural")`
#    on $y = \sin x$ over 9 knots in $[0, 2\pi]$, and measure its empirical convergence order across
#    $m \in \{8, 16, 32, 64\}$ intervals on $\sin x$ (where $\sin''(0) = \sin''(2\pi) = 0$ happens to
#    satisfy the natural boundary condition exactly).
#
# ### References
#
# - Berrut, J.-P., & Trefethen, L. N. (2004). Barycentric Lagrange interpolation. *SIAM Review*, 46(3),
#   501–517.
# - de Boor, C. (2001). *A Practical Guide to Splines* (Revised ed., Chs. IV and IX). Springer.
# - Fritsch, F. N., & Carlson, R. E. (1980). Monotone piecewise cubic interpolation. *SIAM Journal on
#   Numerical Analysis*, 17(2), 238–246.
# - Trefethen, L. N. (2013). *Approximation Theory and Approximation Practice* (Chs. 3–5, 10, and 15).
#   SIAM.
