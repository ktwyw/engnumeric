# %% [markdown]
# # 02 · Roots of Equations
#
# Solving a nonlinear scalar equation $f(x) = 0$ — where $x$ might be an orbital eccentric anomaly,
# the molar volume of a compressed fluid, a turbulent pipe friction factor, or a structural buckling
# wavenumber — introduces every strategic trade-off of scientific computing. **Bracketing methods**
# trap a sign change inside shrinking intervals $[a_k, b_k]$ and guarantee convergence for any
# continuous function, whereas **open methods** extrapolate local tangents, secants, or parabolas to
# achieve superlinear, quadratic, or cubic convergence near a root at the risk of overshooting or
# cycling far away. This chapter develops bracketing solvers (bisection, Illinois false position,
# and Brent–Dekker), open solvers (fixed-point with Aitken acceleration, secant, Steffensen, Newton
# with multiplicity restoration, and Halley), global basin geometry in the complex plane, and
# polynomial root finders (Horner deflation, Laguerre polishing, Durand–Kerner, and companion-matrix
# eigenvalues), anchored by Kepler's orbital equation and the van der Waals equation of state.
#
# **Prerequisites:** [Chapter 00](00_python_for_numerical_computing.ipynb) and
# [Chapter 01](01_floating_point_and_error_analysis.ipynb), Intermediate Value Theorem, and Taylor
# series in one real or complex variable.
#
# **Estimated time:** 75 min.

# %%
from matplotlib.colors import ListedColormap
from scipy import optimize as sopt
from engnumeric import floating as fl, roots

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Diagnose endpoint stagnation in plain regula falsi** on strongly convex functions and explain
#    how the Illinois weight-halving rule and Brent's inverse-quadratic-plus-bisection hybrid
#    combine guaranteed bracketing with superlinear convergence.
# 2. **Derive and compare asymptotic convergence orders and Ostrowski efficiency indices**
#    $E = p^{1/m}$ across secant ( $p \approx 1.618$ ), Steffensen ( $p = 2$ ), Newton ( $p = 2$ ), and
#    Halley ( $p = 3$ ) iterations.
# 3. **Restore quadratic convergence at multiple roots and accelerate linear fixed-point schemes**
#    using modified Newton steps $x_{k+1} = x_k - m f(x_k)/f'(x_k)$ and Aitken's $\Delta^2$
#    extrapolation, while recognising fractal global basin boundaries in the complex plane.
# 4. **Extract all real and complex roots of polynomials reliably** by combining Horner evaluation,
#    Laguerre's cubic iteration, synthetic deflation, and full-polynomial Newton polishing, and
#    apply scalar root solvers to Kepler's orbital equation and real-gas thermodynamics.
#
# ### Engineering Context
#
# - **Spacecraft orbit propagation (Kepler's equation):** Predicting the position of a satellite or
#   high-eccentricity transfer stage at time $t$ requires inverting $E - e\sin E = M$ for the
#   eccentric anomaly $E$ given eccentricity $0 \le e < 1$ and mean anomaly $M \in [0, \pi]$. Near
#   pericentre on a nearly parabolic orbit ( $e = 0.999, M = 0.01$ ), the local slope
#   $f'(E) = 1 - e\cos E \approx 10^{-3}$ almost vanishes, causing naive Newton steps from $E_0 = M$
#   to launch wild overshoots unless initialised safely or safeguarded.
# - **Supercritical and subcritical real-gas thermodynamics:** Industrial $\mathrm{CO} _ 2$ capture
#   and pipeline compression operate around $T = 300\text{ K}$ and $P = 50\text{ bar}$ — right near
#   the critical point ( $T_c = 304.2\text{ K}, P_c = 73.8\text{ bar}$ ) where ideal-gas predictions
#   err by more than $25\text{ \%}$. Rewriting the van der Waals equation of state produces a cubic
#   polynomial in molar volume $V_m$ whose real positive roots identify vapour, liquid, or
#   single-phase states.
#
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Bracketing Methods: Bisection, Illinois Regula Falsi, and Brent–Dekker
#
# Whenever $f \in C[a, b]$ satisfies $f(a) f(b) < 0$, the Intermediate Value Theorem guarantees at
# least one root $x^{\ast} \in (a, b)$. **Bisection** evaluates $m_k = a_k + (b_k - a_k)/2$ and
# retains whichever half-interval changes sign, shrinking bracket width deterministically as
# $b_k - a_k = 2^{-k}(b_0 - a_0)$ (linear rate $C = 1/2$, roughly $1$ binary bit per function
# evaluation).
#
# **Regula falsi** (false position) replaces the midpoint by the secant $x$ intercept through
# $(a_k, f(a_k))$ and $(b_k, f(b_k))$:
#
# $$
# c_k = \frac{a_k f(b_k) - b_k f(a_k)}{f(b_k) - f(a_k)} \tag{2.1}
# $$
#
# On a strictly convex or concave curve such as $f(x) = x^{10} - 1$ over $[0, 1.3]$, every secant
# chord lies on one side of the graph, so $c_k$ always approaches $x^{\ast}$ from the left while the
# right endpoint $b_k = 1.3$ never moves — degrading regula falsi to painfully slow one-sided linear
# convergence. The **Illinois algorithm** (Dowell & Jarratt, 1971) detects whenever the same bracket
# side is replaced twice in succession and halves the *retained* stale endpoint's ordinate
# ( $f_{\text{stale}} \leftarrow f_{\text{stale}} / 2$ ) before forming the next chord (2.1), forcing
# the secant across the root and restoring superlinear order $3^{1/3} \approx 1.442$. **Brent's
# method** (1973) maintains three points $(a, b, c)$, proposes an inverse quadratic interpolation
# (or secant) step whenever the step stays well inside the bracket and contracts at least half as
# fast as prior steps, and falls back to bisection otherwise.
#
# ### Open Methods, Efficiency Index, Multiple Roots, and Acceleration
#
# Expanding $0 = f(x^{\ast}) = f(x_k) + f'(x_k)(x^{\ast} - x_k) + \frac{1}{2}f''(\xi_k)(x^{\ast} - x_k)^2$
# around a simple root ( $f'(x^{\ast}) \neq 0$ ) yields **Newton–Raphson** and its relatives:
#
# $$
# \begin{aligned}
# x_{k+1} &= x_k - \frac{f(x_k)}{f'(x_k)} \qquad &&\text{(Newton, } p = 2,\ m = 2\text{)}, \\
# x_{k+1} &= x_k - f(x_k)\frac{x_k - x_{k-1}}{f(x_k) - f(x_{k-1})} \qquad &&\text{(Secant, } p = \tfrac{1 + \sqrt{5}}{2} \approx 1.618,\ m = 1\text{)}, \\
# x_{k+1} &= x_k - \frac{f(x_k)^2}{f\bigl(x_k + f(x_k)\bigr) - f(x_k)} \qquad &&\text{(Steffensen, } p = 2,\ m = 2\text{, derivative-free)}, \\
# x_{k+1} &= x_k - \frac{2 f(x_k) f'(x_k)}{2\bigl[f'(x_k)\bigr]^2 - f(x_k) f''(x_k)} \qquad &&\text{(Halley, } p = 3,\ m = 3\text{)}.
# \end{aligned} \tag{2.2}
# $$
#
# If an iteration of order $p$ requires $m$ scalar evaluations of $f$ and its derivatives per step,
# $k$ steps multiply accurate digits by $p^k$ at a cost of $m k$ evaluations. Ostrowski's
# **efficiency index** $E = p^{1/m}$ measures digit growth *per scalar evaluation*: secant achieves
# $E = 1.618^{1} = 1.618$, beating Halley ( $3^{1/3} \approx 1.442$ ) and Newton/Steffensen
# ( $2^{1/2} \approx 1.414$ ) whenever each derivative costs as much as $f$ itself.
#
# At a root of **multiplicity** $m_{\text{mult}} \ge 2$, $f(x) = (x - x^{\ast})^{m_{\text{mult}}} q(x)$
# with $q(x^{\ast}) \neq 0$. Differentiating gives
# $f(x)/f'(x) = (x - x^{\ast}) / [m_{\text{mult}} + (x - x^{\ast}) q'(x)/q(x)]$, so plain Newton
# shrinks the error only linearly with ratio $e_{k+1} / e_k \to (m_{\text{mult}} - 1)/m_{\text{mult}}$.
# Multiplying the step by $m_{\text{mult}}$ restores quadratic convergence:
#
# $$
# x_{k+1} = x_k - m_{\text{mult}} \frac{f(x_k)}{f'(x_k)} \tag{2.3}
# $$
#
# ### Polynomial Evaluation, Laguerre's Method, and Engineering Models
#
# For a degree $n$ polynomial $p(x) = a_0 x^n + a_1 x^{n-1} + \cdots + a_n$, **Horner's nested
# recurrence** evaluates $p(x)$ and $p'(x)$ simultaneously in $2n$ multiplications and $2n$
# additions: setting $b_0 = a_0$ and $d_0 = 0$, iterate $d_j = d_{j-1} x + b_{j-1}$ and
# $b_j = b_{j-1} x + a_j$ for $j = 1, \dots, n$ to obtain $p(x) = b_n$ and $p'(x) = d_n$ (while
# $b_0, \dots, b_{n-1}$ are the deflated quotient coefficients when $b_n = 0$ ). **Laguerre's
# method** forms $G = p'(x)/p(x)$ and $H = G^2 - p''(x)/p(x)$ and steps by
#
# $$
# \Delta x = \frac{n}{G \pm \sqrt{(n - 1)(n H - G^2)}} \tag{2.4}
# $$
#
# choosing the denominator sign of larger modulus; it converges cubically to simple real or complex
# roots from virtually any starting point. Equivalently, the roots of monic
# $x^n + c_1 x^{n-1} + \cdots + c_n$ are the eigenvalues of its $n \times n$ Frobenius **companion
# matrix** $\mathbf{C}$ whose first row is $[-c_1, \dots, -c_n]$ and whose first subdiagonal is all
# ones.
#
# Finally, our two physical models take the root-finding forms
#
# $$
# f_{\text{Kepler}}(E) = E - e\sin E - M = 0, \qquad P V_m^3 - (P b + R_{\text{gas}} T)V_m^2 + a V_m - a b = 0 \tag{2.5}
# $$
#
# where the van der Waals compressibility factor $Z = P V_m / (R_{\text{gas}} T)$ quantifies
# departure from ideal-gas behaviour ( $Z = 1$ ).
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $[a_k, b_k], c_k$ | Active sign-change bracket and secant/chord estimate at step $k$ | State variable units |
# | $p, m, E = p^{1/m}$ | Convergence order, scalar evaluations per step, and Ostrowski efficiency index | Dimensionless |
# | $m_{\text{mult}}$ | Root multiplicity where $f^{(j)}(x^{\ast}) = 0$ for $j < m_{\text{mult}}$ | Integer $\ge 1$ |
# | $E, e, M$ | Eccentric anomaly, orbital eccentricity, and mean anomaly in Kepler's equation | $E, M$ in rad; $e \in [0, 1)$ |
# | $P, T, V_m, Z$ | Pressure, absolute temperature, molar volume, and compressibility $P V_m/(R_{\text{gas}} T)$ | $\text{Pa}$, $\text{K}$, $\text{m}^3/\text{mol}$, $(-)$ |
# | $a, b, R_{\text{gas}}$ | Van der Waals attraction/excluded-volume constants and universal gas constant | $\text{Pa m}^6/\text{mol}^2$, $\text{m}^3/\text{mol}$, $8.314\text{ J/(mol K)}$ |
#
# ### Worked Arithmetic Example
#
# Trace two Horner evaluations and one Newton step by hand on Wallis's cubic
# $p(x) = x^3 - 2x - 5$ ( $\mathbf{a} = [1, 0, -2, -5]$ ) from $x_0 = 2$:
#
# 1. **Horner pass at** $x_0 = 2$:
#    - Start: $b_0 = 1,\ d_0 = 0$.
#    - $j = 1$: $d_1 = 0(2) + 1 = 1$, $b_1 = 1(2) + 0 = 2$.
#    - $j = 2$: $d_2 = 1(2) + 2 = 4$, $b_2 = 2(2) - 2 = 2$.
#    - $j = 3$: $d_3 = 4(2) + 2 = 10 = p'(2)$, $b_3 = 2(2) - 5 = -1 = p(2)$.
#    (Check directly: $2^3 - 4 - 5 = -1$ and $3(2^2) - 2 = 10$.)
# 2. **Newton update:** $x_1 = x_0 - p(x_0)/p'(x_0) = 2 - (-1)/10 = 2.1000$.
# 3. **Second Newton step from** $x_1 = 2.1$: $p(2.1) = 9.261 - 4.2 - 5 = +0.061$ and
#    $p'(2.1) = 3(4.41) - 2 = 11.23$, giving $x_2 = 2.1 - 0.061 / 11.23 \approx 2.0945681$ —
#    already accurate to $5$ significant digits ( $x^{\ast} \approx 2.0945515$ ) in just two steps.

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# Below we implement the **Illinois false-position step** (`scratch_illinois_falsi`) and
# **simultaneous Horner value-and-derivative evaluation** (`scratch_horner`) from scratch and verify
# both against `engnumeric.roots`. Watch how `side` tracks consecutive replacements of the same
# bracket endpoint in `scratch_illinois_falsi`: whenever `fc` has the same sign as `fb`, `b` moves
# to `c` while `a` stays put; if `a` also stayed put on the immediately preceding iteration
# (`side == 1`), `fa` is halved (`fa *= 0.5`), tilting the next secant chord steeply enough to cross
# $x^{\ast}$.

# %%
def scratch_illinois_falsi(f, a: float, b: float, tol: float = 1e-12, maxiter: int = 200) -> tuple[float, int, list[float]]:
    """From-scratch Illinois false-position bracketing solver."""
    fa, fb = float(f(a)), float(f(b))
    if fa * fb > 0.0:
        raise ValueError("Bracket endpoints must have opposite signs.")
    side = 0
    c = a
    hist = []
    for k in range(1, maxiter + 1):
        c_old = c
        c = (a * fb - b * fa) / (fb - fa)
        fc = float(f(c))
        hist.append(c)
        if fc == 0.0 or (k > 1 and abs(c - c_old) < tol * max(1.0, abs(c))):
            return c, k, hist
        if fc * fb < 0.0:
            a, fa = b, fb
            b, fb = c, fc
            side = 0
        else:
            b, fb = c, fc
            if side == 1:
                fa *= 0.5
            side = 1
    return c, maxiter, hist


def scratch_horner(coeffs, x: float) -> tuple[float, float]:
    """Evaluate polynomial p(x) and derivative p'(x) together in 2n multiplications."""
    p = 0.0
    dp = 0.0
    for a_k in coeffs:
        dp = dp * x + p
        p = p * x + float(a_k)
    return p, dp


f_steep = lambda x: x**10 - 1.0  # noqa: E731
c_scr, it_scr, h_scr = scratch_illinois_falsi(f_steep, 0.0, 1.3, tol=1e-12)
res_ill_lib = roots.regula_falsi(f_steep, 0.0, 1.3, tol=1e-12, illinois=True)

p_val, dp_val = scratch_horner([1.0, 0.0, -2.0, -5.0], 2.1)
p_lib, dp_lib = roots.horner([1.0, 0.0, -2.0, -5.0], 2.1)

assert it_scr == res_ill_lib.iterations and np.isclose(c_scr, res_ill_lib.x, atol=1e-15)
assert np.isclose(p_val, p_lib, atol=1e-15) and np.isclose(dp_val, dp_lib, atol=1e-15)

print(f"Illinois on x^10 - 1 = 0 over [0, 1.3]: scratch = {c_scr:.15f} ({it_scr} steps), library = {res_ill_lib.x:.15f} ({res_ill_lib.iterations} steps)")
print(f"Horner at x = 2.1 on x^3 - 2x - 5: p = {p_val:.6f}, p' = {dp_val:.6f}")

# %% [markdown]
# > **Numerical Watch-Outs:**
# > - **Stopping on** $\lvert f(x_k)\rvert < \text{tol}$ versus $\lvert\Delta x_k\rvert < \text{tol}$:
# >   At a double root $f(x) = (x - 1)^2$, $\lvert f(x_k)\rvert < 10^{-12}$ is satisfied when the
# >   root error $\lvert x_k - 1\rvert$ is still $10^{-6}$ (half the target digits lost). Conversely,
# >   on a nearly vertical curve, $\lvert\Delta x_k\rvert$ is tiny while $\lvert f(x_k)\rvert$
# >   remains moderate. Always check relative step size
# >   $\lvert x_{k+1} - x_k\rvert \le \text{tol}\max(1, \lvert x_{k+1}\rvert)$ *and* audit the final
# >   residual.
# > - **Steffensen underflow/overflow when** $\lvert f(x_k)\rvert$ is extreme: Steffensen probes
# >   $f(x_k + f(x_k))$; if $\lvert f(x_0)\rvert \sim 10^4$, the probe step $x_0 + 10^4$ jumps out
# >   of the domain, whereas once $\lvert f(x_k)\rvert < \varepsilon_{\text{mach}}\lvert x_k\rvert$,
# >   $\operatorname{fl}(x_k + f(x_k)) = x_k$ produces a zero denominator. Use Steffensen only from
# >   dimensionally scaled initial guesses where $\lvert f(x_0)\rvert \lesssim 1$.
# > - **Unpolished sequential polynomial deflation:** Synthetic division accumulates small rounding
# >   perturbations into quotient coefficients, especially if roots are deflated in decreasing order
# >   of magnitude. Always polish every deflated root with a few Newton steps on the *original*
# >   undeflated polynomial (`polish=True` in `roots.polynomial_roots`).
#
# ## 4. Library Workflow and Publication Visuals
#
# ### Bracketing Stagnation, Open Convergence Orders, and Multiple-Root Restoration
#
# Let us run three systematic comparisons:
#
# 1. Bracketing solvers (`bisection`, plain `regula_falsi`, Illinois `regula_falsi`, and `brent`)
#    on $f(x) = x^{10} - 1$ over $[0.0, 1.3]$.
# 2. Open solvers (`secant`, `steffensen`, `newton`, and `halley`) on $g(x) = x^3 - 2x - 5$,
#    measuring empirical orders $p_k$ and Ostrowski efficiency indices $p^{1/m}$.
# 3. Multiplicity degradation and restoration on $h(x) = (x - 1)^2(x + 2)$ around the double root
#    $x^{\ast} = 1$, plus Aitken acceleration of $x = \cos x$.

# %%
brack_runs = {
    "Bisection": roots.bisection(f_steep, 0.0, 1.3, tol=1e-12),
    "Plain regula falsi": roots.regula_falsi(f_steep, 0.0, 1.3, tol=1e-12, illinois=False, maxiter=5000),
    "Illinois falsi": roots.regula_falsi(f_steep, 0.0, 1.3, tol=1e-12, illinois=True),
    "Brent-Dekker": roots.brent(f_steep, 0.0, 1.3, tol=1e-12),
}
assert brack_runs["Plain regula falsi"].iterations > 90
assert brack_runs["Illinois falsi"].iterations <= 20
assert brack_runs["Brent-Dekker"].iterations <= 15

print("Bracketing solvers on f(x) = x^10 - 1 over [0.0, 1.3]:")
table(
    [(nm, r.iterations, abs(r.x - 1.0)) for nm, r in brack_runs.items()],
    ["Method", "Iterations", "Final |x - 1|"],
    fmt="%.3e",
)

g_cub = lambda x: x**3 - 2.0 * x - 5.0  # noqa: E731
dg_cub = lambda x: 3.0 * x**2 - 2.0  # noqa: E731
d2g_cub = lambda x: 6.0 * x  # noqa: E731
r_cub = float(sopt.brentq(g_cub, 2.0, 3.0, xtol=1e-15))

open_runs = [
    ("Secant", roots.secant(g_cub, 3.0, 2.9), 1, 0.5 * (1.0 + np.sqrt(5.0))),
    ("Steffensen", roots.steffensen(g_cub, 2.2), 2, 2.0),
    ("Newton", roots.newton(g_cub, dg_cub, 3.0), 2, 2.0),
    ("Halley", roots.halley(g_cub, dg_cub, d2g_cub, 3.0), 3, 3.0),
]

open_rows = []
for nm, res, m_eval, p_theo in open_runs:
    errs = [abs(xk - r_cub) for xk in res.history if abs(xk - r_cub) > 1e-15]
    p_emp = float(fl.observed_order(errs)[-1])
    open_rows.append((nm, res.iterations, m_eval, p_emp, p_theo, p_theo ** (1.0 / m_eval)))

assert abs(open_rows[0][3] - 1.618) < 0.05
assert abs(open_rows[1][3] - 2.0) < 0.08
assert abs(open_rows[2][3] - 2.0) < 0.03
assert abs(open_rows[3][3] - 3.0) < 0.15

print("\nOpen solvers on g(x) = x^3 - 2x - 5:")
table(
    open_rows,
    ["Method", "Iterations", "Evals/step m", "Observed order p", "Theoretical p", "Efficiency p^(1/m)"],
    fmt="%.4g",
)

h_mult = lambda x: (x - 1.0) ** 2 * (x + 2.0)  # noqa: E731
dh_mult = lambda x: 2.0 * (x - 1.0) * (x + 2.0) + (x - 1.0) ** 2  # noqa: E731
res_m1 = roots.newton(h_mult, dh_mult, 2.0, tol=1e-12, multiplicity=1)
res_m2 = roots.newton(h_mult, dh_mult, 2.0, tol=1e-12, multiplicity=2)
ratios_m1 = [abs(res_m1.history[k + 1] - 1.0) / abs(res_m1.history[k] - 1.0) for k in range(5, 10)]

fp_plain = roots.fixed_point(np.cos, 1.0)
fp_acc = roots.fixed_point(np.cos, 1.0, accelerate=True)

assert np.isclose(ratios_m1[-1], 0.5, atol=0.01)
assert res_m2.iterations <= 6 and res_m1.iterations >= 20
assert fp_acc.iterations <= 6 and fp_plain.iterations > 70

print(
    f"\nDouble root (x - 1)^2 (x + 2) = 0: plain Newton {res_m1.iterations} steps (asymptotic error ratio = {ratios_m1[-1]:.4f}), "
    f"multiplicity=2 Newton {res_m2.iterations} steps."
)
print(f"Fixed point x = cos(x): plain {fp_plain.iterations} steps vs Aitken-accelerated {fp_acc.iterations} steps.")

# %% [markdown]
# #### How to Read the Bracketing and Open-Method Tables
#
# - **Bracketing table:** Plain regula falsi requires $108$ iterations on $x^{10} - 1$ because
#   $b = 1.3$ stays frozen while $a_k$ creeps toward $1.0$ from below; Illinois halving cuts the
#   count nearly seven-fold to $16$ steps, and Brent–Dekker finishes in $15$ steps (nearly three
#   times faster than bisection's $41$ steps while retaining bisection's ironclad bracket guarantee).
# - **Open-method table:** Observed orders match theory ( $1.60$, $2.00$, $2.00$, $2.99$ ), and
#   Ostrowski's last column `p^(1/m)` explains why `Secant` ( $1.618$ ) and `Halley` ( $1.442$ ) are so
#   competitive with `Newton` ( $1.414$ ) per scalar evaluation.

# %%
fig, axes = figure(1, 2)

# Panel (a): Bracketing convergence on x^10 - 1 = 0
for nm, col, mk, max_k in (
    ("Plain regula falsi", COLORS["muted"], "-", 70),
    ("Bisection", COLORS["cerulean"], "o-", 45),
    ("Illinois falsi", COLORS["coral"], "s-", 45),
    ("Brent-Dekker", COLORS["cobalt"], "^-", 45),
):
    h_cur = brack_runs[nm].history[:max_k]
    err_cur = [max(abs(xv - 1.0), 1e-16) for xv in h_cur]
    axes[0].semilogy(np.arange(1, len(err_cur) + 1), err_cur, mk, color=col, ms=3.5, lw=1.5, label=nm)
axes[0].set_xlabel("Iteration $k$ (-)")
axes[0].set_ylabel("Root error $|x_k - 1|$ (-)")
axes[0].set_xlim(0.0, 50.0)
axes[0].set_ylim(1e-16, 2.0)
axes[0].legend(loc="lower center", bbox_to_anchor=(0.55, 0.01), fontsize=7.2)
panel_label(axes[0], "(a)", "Bracketing on steep $x^{10} - 1 = 0$")

# Panel (b): Open-method orders and double-root linear degradation
e_m1 = [max(abs(xv - 1.0), 1e-16) for xv in res_m1.history[:15]]
axes[1].semilogy(np.arange(len(e_m1)), e_m1, "--", color=COLORS["muted"], lw=1.4, label="Newton double root ($C = 1/2$)")
for (nm, res, _, _), col, mk in zip(
    open_runs,
    (COLORS["cerulean"], COLORS["coral"], COLORS["cobalt"], COLORS["crimson"]),
    ("o-", "d-", "s-", "^-"),
):
    ec = [max(abs(xv - r_cub), 1e-16) for xv in res.history]
    axes[1].semilogy(np.arange(len(ec)), ec, mk, color=col, ms=4.2, label=nm)
axes[1].set_xlabel("Iteration $k$ (-)")
axes[1].set_ylabel("Root error $|x_k - x^{\\ast}|$ (-)")
axes[1].set_xlim(-0.3, 14.5)
axes[1].set_ylim(1e-16, 3.0)
axes[1].legend(loc="upper right", fontsize=7.2)
panel_label(axes[1], "(b)", "Open convergence orders ($p = 1..3$)")

show_figure(fig, "ch02_bracketing_and_orders")

# %% [markdown]
# **Figure 2.1.** (a) Plain Regula Falsi stagnation on $x^{10} - 1 = 0$ compared with Illinois halving and safeguarded Brent-Dekker steps. (b) Asymptotic convergence orders $p = 1$, $1.618$, $2$, and $3$ for double-root Newton ( $C = 1/2$ ), secant, simple-root Newton/Steffensen, and Halley iterations.
#
# ### Complex Newton Basins, Polynomial Solvers, Kepler's Orbit, and Real-Gas $\mathrm{CO} _ 2$
#
# Next we map which cube root of unity $\omega_j = e^{2\pi i j / 3}$ ( $j = 0, 1, 2$ ) complex Newton
# iteration reaches from a $360 \times 360$ grid of initial guesses $z_0 \in [-2, 2]^2$, verify
# agreement among `roots.polynomial_roots` (`"laguerre"` and `"durand-kerner"`) and
# `roots.companion_matrix` eigenvalues on $p(x) = (x - 3)(x^2 + 1)(x^2 + 4)$, and solve our two
# physical case studies: Kepler's equation at $e = 0.999$ and van der Waals $\mathrm{CO} _ 2$ at
# $T = 300\text{ K}, P = 50\text{ bar}$.

# %%
grid_xy = np.linspace(-2.0, 2.0, 360)
Z0 = grid_xy[None, :] + 1j * grid_xy[:, None]
cube_roots = np.exp(2j * np.pi * np.arange(3) / 3.0)
W_iter = Z0.copy()
for _ in range(36):
    W_iter = W_iter - (W_iter**3 - 1.0) / (3.0 * W_iter**2)
basin_idx = np.argmin(np.abs(W_iter[..., None] - cube_roots), axis=-1)
disk_mask = np.abs(Z0) <= 2.0
basin_fracs = np.bincount(basin_idx[disk_mask]) / int(disk_mask.sum())
assert np.allclose(basin_fracs, 1.0 / 3.0, atol=0.005)

poly_5 = np.array([1.0, -3.0, 5.0, -15.0, 4.0, -12.0])  # (x - 3)(x^2 + 1)(x^2 + 4)
canon_sort = lambda z: z[np.lexsort((np.round(z.imag, 10), np.round(z.real, 10)))]  # noqa: E731
exact_p5 = canon_sort(np.array([0.0 - 2.0j, 0.0 + 2.0j, 0.0 - 1.0j, 0.0 + 1.0j, 3.0 + 0.0j]))

r_lag = canon_sort(roots.polynomial_roots(poly_5, method="laguerre", polish=True))
r_dk = canon_sort(roots.polynomial_roots(poly_5, method="durand-kerner", polish=True))
r_comp = canon_sort(np.linalg.eigvals(roots.companion_matrix(poly_5)))

assert np.allclose(r_lag, exact_p5, atol=1e-13)
assert np.allclose(r_dk, exact_p5, atol=1e-13)
assert np.allclose(r_comp, exact_p5, atol=1e-13)

W20_base = roots.wilkinson_polynomial(20)
W20_pert = W20_base.copy()
W20_pert[1] -= 2.0**-23  # Wilkinson's classic perturbation of -210 x^19
max_imag_pert = float(np.max(np.abs(np.roots(W20_pert).imag)))
assert max_imag_pert > 2.5

# Engineering 1: Kepler's equation E - e sin(E) - M = 0 for near-parabolic orbit e = 0.999
e_orb = 0.999
kepler_rows = []
for M_val in (0.01, 0.20, 1.00, 3.00):
    fk = lambda E, Mv=M_val: E - e_orb * np.sin(E) - Mv  # noqa: E731
    dfk = lambda E: 1.0 - e_orb * np.cos(E)  # noqa: E731
    r_naive = roots.newton(fk, dfk, M_val)
    r_safe = roots.newton(fk, dfk, np.pi)
    assert np.isclose(r_naive.x, r_safe.x, atol=1e-12)
    kepler_rows.append((M_val, r_safe.x, r_naive.iterations, r_safe.iterations))

print("Kepler's equation (e = 0.999): naive start E0 = M vs concave-safe start E0 = pi:")
table(kepler_rows, ["Mean anomaly M (rad)", "Eccentric anomaly E (rad)", "Newton steps (E0=M)", "Newton steps (E0=pi)"], fmt="%.8f")

# Engineering 2: van der Waals equation of state for CO2 at 300 K, 50 bar
a_vdw, b_vdw, R_gas = 0.3640, 4.267e-5, 8.314
T_co2, P_co2 = 300.0, 50.0e5
vdw_cubic = [P_co2, -(P_co2 * b_vdw + R_gas * T_co2), a_vdw, -a_vdw * b_vdw]
V_roots = roots.polynomial_roots(vdw_cubic)
real_V = V_roots.real[np.abs(V_roots.imag) < 1e-12]
V_ideal = R_gas * T_co2 / P_co2
Z_co2 = float(P_co2 * real_V[0] / (R_gas * T_co2))

assert real_V.size == 1
assert 0.70 < Z_co2 < 0.76
print(
    f"\nvan der Waals CO2 at {T_co2:.0f} K, {P_co2 / 1e5:.0f} bar: V_m = {real_V[0] * 1e6:.2f} cm^3/mol "
    f"(ideal gas {V_ideal * 1e6:.2f} cm^3/mol), compressibility Z = {Z_co2:.4f}"
)

# %%
fig, axes = figure(1, 2)

# Panel (a): Newton fractal basins of attraction for z^3 - 1 = 0
basin_cmap = ListedColormap([COLORS["cobalt"], COLORS["cerulean"], COLORS["coral"]])
axes[0].imshow(basin_idx, extent=(-2.0, 2.0, -2.0, 2.0), origin="lower", cmap=basin_cmap, alpha=0.88)
axes[0].scatter(cube_roots.real, cube_roots.imag, color="white", edgecolor=COLORS["ink"], s=48, lw=1.3, zorder=4, label="Roots $\\omega_j$")
axes[0].set_xlabel("$\\mathrm{Re}(z_0)$ (-)")
axes[0].set_ylabel("$\\mathrm{Im}(z_0)$ (-)")
axes[0].set_xlim(-2.0, 2.0)
axes[0].set_ylim(-2.0, 2.0)
axes[0].legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor=COLORS["muted"], fontsize=7.5)
panel_label(axes[0], "(a)", "Newton basins for $z^3 - 1 = 0$")

# Panel (b): Van der Waals CO2 isotherms (285 K subcritical vs 300 K) and 50 bar cubic root
Vm_grid = np.linspace(6.2e-5, 8.0e-4, 400)
for T_iso, col, ls, lbl in (
    (285.0, COLORS["cerulean"], "-.", "vdW $T = 285$ K (subcritical)"),
    (300.0, COLORS["cobalt"], "-", "vdW $T = 300$ K"),
):
    P_iso = (R_gas * T_iso / (Vm_grid - b_vdw) - a_vdw / (Vm_grid**2)) / 1e5
    axes[1].plot(Vm_grid * 1e6, P_iso, ls=ls, color=col, lw=1.7, label=lbl)

P_id_bar = (R_gas * 300.0 / Vm_grid) / 1e5
axes[1].plot(Vm_grid * 1e6, P_id_bar, "--", color=COLORS["muted"], lw=1.2, label="Ideal gas $300$ K")
axes[1].axhline(50.0, color=COLORS["crimson"], ls=":", lw=1.2)
axes[1].scatter([real_V[0] * 1e6], [50.0], color=COLORS["crimson"], s=45, zorder=5, label=f"Root $V_m = {real_V[0]*1e6:.0f}$ cm$^3$/mol")
axes[1].scatter([V_ideal * 1e6], [50.0], color=COLORS["muted"], marker="s", s=36, zorder=5, label=f"Ideal $V_m = {V_ideal*1e6:.0f}$ cm$^3$/mol")
axes[1].set_xlabel("Molar volume $V_m$ (cm$^3$/mol)")
axes[1].set_ylabel("Pressure $P$ (bar)")
axes[1].set_xlim(55.0, 720.0)
axes[1].set_ylim(20.0, 95.0)
axes[1].legend(loc="upper right", fontsize=7.0)
panel_label(axes[1], "(b)", "Van der Waals $\\mathrm{CO}_2$ isotherms")

show_figure(fig, "ch02_basins_and_engineering")

# %% [markdown]
# **Figure 2.2.** (a) Complex-plane Newton fractal basins of attraction for the cube roots of unity $z^3 - 1 = 0$. (b) Subcritical $285\text{ K}$ and near-critical $300\text{ K}$ van der Waals isotherms of real-gas $\mathrm{CO} _ 2$ compared with the $300\text{ K}$ ideal-gas isotherm at $50\text{ bar}$.
#
# ### How to Read Figures 2.1 and 2.2
#
# - **Figure 2.1(a) — Bracketing solvers on** $x^{10} - 1 = 0$: Plain regula falsi (grey curve) crawls
#   horizontally across the top of the panel because $f(1.3) \approx 12.8$ dwarfs $\lvert f(a_k)\rvert \le 1$.
#   Illinois ordinates-halving (coral squares) breaks that stalemate, and Brent–Dekker (cobalt
#   triangles) plunges vertically once inverse quadratic interpolation locks in.
# - **Figure 2.1(b) — Open convergence orders:** On semi-log axes, Newton at a double root (dashed
#   grey line) decays linearly with constant slope $-\log_{10} 2$, whereas simple-root Secant,
#   Steffensen, Newton, and Halley curve downward with progressively steeper superlinear curvature
#   ( $p = 1.60, 2.0, 2.0, 3.0$ ).
# - **Figure 2.2(a) — Complex Newton fractal basins:** Each colour encodes which of the three cube
#   roots of unity (white markers) Newton reaches from $z_0 = \operatorname{Re}(z_0) + i\operatorname{Im}(z_0)$.
#   Along every boundary between two basins sits a necklace of lobes belonging to the *third* root,
#   illustrating why unguarded Newton steps far from a root behave unpredictably.
# - **Figure 2.2(b) — Van der Waals** $\mathrm{CO} _ 2$ isotherms: At $T = 300\text{ K}$ (solid cobalt)
#   and $P = 50\text{ bar}$ (dotted crimson), intermolecular attraction pulls the true molar volume
#   down to $366\text{ cm}^3/\text{mol}$ ( $Z = 0.733$ ), well left of the ideal-gas square at
#   $499\text{ cm}^3/\text{mol}$. At $T = 285\text{ K}$ (dash-dot cerulean), the subcritical
#   van der Waals loop oscillates across $50\text{ bar}$, producing three real cubic roots (liquid,
#   unstable spinodal, and vapour).
#
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Practical Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical / Mathematical Cause | Observed Symptom | Preventive Action / Diagnostic Check |
# | :--- | :--- | :--- | :--- |
# | **Near-zero derivative overshoot** | Starting Newton where $f'(x_0) \approx 0$ (e.g., Kepler $E_0 = M \ll 1, e \to 1$ ) | First step jumps far outside physical domain; $3\times$ extra steps or divergence | Use a concavity-aligned start ( $E_0 = \pi$ ) or hybridise with a bracket (`roots.brent`) |
# | **Regula falsi endpoint freeze** | Strongly curved $f''(x)$ of single sign across bracket $[a, b]$ | Hundreds of iterations for a few digits despite valid sign change | Always enable the Illinois modification (`illinois=True`) or default to `roots.brent` |
# | **Linear creep at a multiple root** | Tangency $f(x^{\ast}) = f'(x^{\ast}) = 0$ (critical isotherm inflection, repeated eigenvalue) | Newton takes $25+$ steps with constant error ratio $(m - 1)/m$; achievable accuracy capped at $u^{1/m}$ | Supply known `multiplicity=m` or apply Newton to $u(x) = f(x)/f'(x)$ (which makes every root simple) |
# | **Deflation drift on high-degree polynomials** | Accumulating rounding errors in sequential synthetic division | Later roots miss $p(\hat{r}) = 0$ by $10^{-8}$ or more | Polish every root with Newton on the original polynomial (`polish=True`) and check backward error |
#
# ### Key Takeaways
#
# - **Brent–Dekker is the default scalar solver when a bracket exists:** It guarantees convergence
#   no slower than bisection while matching secant/quadratic speed on smooth functions.
# - **Count evaluations per digit, not iterations alone:** By Ostrowski's index $p^{1/m}$, the
#   single-evaluation secant method ( $1.618$ ) outpaces two-evaluation Newton ( $1.414$ ) whenever
#   $f'$ costs as much as $f$.
# - **Multiple roots degrade both speed and limiting accuracy:** At multiplicity $m$, $f(x)$ drops
#   below roundoff $u$ when $\lvert x - x^{\ast}\rvert \sim u^{1/m}$ ( $10^{-8}$ for a double root in
#   `binary64`).
# - **Always polish deflated polynomial roots:** Laguerre or companion eigenvalues locate all
#   complex roots globally, and Newton polishing on the original coefficients restores backward
#   stability.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: If Newton's method on a smooth scalar equation exhibits a steady error ratio eₖ₊₁ / eₖ = 0.667 over ten consecutive iterations, what does that ratio tell you about the root?</strong></summary>
#
# At a root of multiplicity $m$, plain Newton converges linearly with asymptotic ratio
# $e_{k+1}/e_k \to (m - 1)/m$. Solving $(m - 1)/m = 2/3 \approx 0.667$ identifies a **triple root**
# ( $m = 3$, where $f(x^{\ast}) = f'(x^{\ast}) = f''(x^{\ast}) = 0 \neq f'''(x^{\ast})$ ). Passing
# `multiplicity=3` (or solving $u(x) = f(x)/f'(x) = 0$ ) restores quadratic convergence.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: Why is E₀ = π guaranteed to converge monotonically without overshoot for Kepler's equation f(E) = E − e sin(E) − M = 0 for every 0 &lt; e &lt; 1 and 0 &lt; M &lt; π?</strong></summary>
#
# On $(0, \pi)$, $f'(E) = 1 - e\cos E > 0$ and $f''(E) = e\sin E > 0$, so $f$ is strictly increasing
# and strictly convex, with $f(0) = -M < 0$ and $f(\pi) = \pi - M > 0$. By Fourier's sufficiency
# condition for Newton's method, starting at the endpoint where $f$ and $f''$ share the same sign —
# here $E_0 = \pi$ where $f(\pi) > 0$ and $f''(E) \ge 0$ across $[E^{\ast}, \pi]$ — guarantees that
# every tangent line crosses above $E^{\ast}$, producing a strictly decreasing sequence
# $\pi = E_0 > E_1 > E_2 > \dots \to E^{\ast}$ with zero overshoot.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: When solving f(x) = 0 where f(x) comes from a 10-second CFD simulation and no adjoint derivative f'(x) is available, why is Brent's method or the secant method preferable to Steffensen's method?</strong></summary>
#
# Steffensen requires *two* CFD runs per iteration ( $f(x_k)$ and $f(x_k + f(x_k))$ ), giving
# efficiency index $2^{1/2} \approx 1.414$, and its probe step $x_k + f(x_k)$ is dimensionally
# inconsistent unless $f$ is carefully pre-scaled. The secant method (and Brent's method once inside
# its superlinear phase) requires only *one* CFD run per step with efficiency index $1.618$, while
# Brent additionally prevents wild extrapolations from leaving the physical bracket.
# </details>
#
# ## 6. Exercises and References
#
# Complete worked solutions with verification assertions and diagnostic plots are available in
# [Worked Solutions](../solutions/02_solutions.ipynb).
#
# 1. **[Verify] Kepler's orbital anomaly: starting-guess sensitivity and Halley's cubic method:**
#    Solve $E - e\sin E - M = 0$ at $e = 0.99$ across $40$ equispaced mean anomalies
#    $M \in [0.01, \pi]$ using (i) `roots.newton` from $E_0 = M$, (ii) `roots.newton` from
#    $E_0 = \pi$, and (iii) `roots.halley` from $E_0 = \pi$. Plot iteration counts against $M$,
#    verify agreement of all three root profiles to $10^{-13}$, and explain why Halley's extra
#    second derivative $f''(E) = e\sin E$ adds virtually zero transcendental evaluation overhead
#    over Newton in an orbital propagator.
# 2. **[Diagnose] Turbulent pipe friction: fixed-point contraction, Aitken acceleration, and Brent:**
#    For turbulent pipe flow at Reynolds number $\operatorname{Re} = 10^5$ and relative roughness
#    $\varepsilon / D = 10^{-4}$, rewrite the Colebrook–White equation in the dimensionless variable
#    $x = 1 / \sqrt{f_D}$ as the fixed-point map
#    $x = g(x) = -2\log_{10}\bigl(\frac{\varepsilon/D}{3.7} + \frac{2.51 x}{\operatorname{Re}}\bigr)$.
#    Compute $\lvert g'(x^{\ast})\rvert$ analytically at the converged root, compare iteration and
#    evaluation counts of `roots.fixed_point(g, 7.0)` with `accelerate=False` and `accelerate=True`
#    against `roots.brent`, and explain why plain fixed-point iteration already gains nearly one
#    full decimal digit per step on Colebrook's equation.
# 3. **[Extend] From-scratch Horner–Newton–deflation pipeline for van der Waals real-gas cubics:**
#    Write a standalone function `solve_vdw_cubic(P, T, a, b, R_gas)` that evaluates $(p, p')$ via
#    your own Horner loop, finds a real root by Newton's method starting from $V_0 = R_{\text{gas}} T / P$,
#    deflates the cubic by synthetic division, and extracts the remaining two roots with the
#    cancellation-free Vieta quadratic formula. Verify against `roots.polynomial_roots` for
#    $\mathrm{CO} _ 2$ both at $T = 300\text{ K}, P = 50\text{ bar}$ ( $1$ real root, $2$ complex
#    conjugate roots) and in the subcritical two-phase region at $T = 285\text{ K}, P = 50\text{ bar}$
#    ( $3$ distinct positive real roots).
#
# ### References
#
# - Brent, R. P. (1973). *Algorithms for Minimization Without Derivatives* (Ch. 4). Prentice-Hall.
# - Danby, J. M. A., & Burkardt, T. M. (1983). The solution of Kepler's equation, I. *Celestial
#   Mechanics*, 31(2), 95–107.
# - Dowell, M., & Jarratt, P. (1971). A modified regula falsi method for computing the root of an
#   equation. *BIT Numerical Mathematics*, 11(2), 168–174.
# - Ostrowski, A. M. (1973). *Solution of Equations in Euclidean and Banach Spaces* (3rd ed.).
#   Academic Press.
