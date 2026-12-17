# %% [markdown]
# # 02 · Worked Solutions — Roots of Equations
#
# These self-contained worked solutions accompany the end-of-chapter exercises in
# [Chapter 02](../notebooks/02_roots_of_equations.ipynb). Each exercise states the engineering model
# and numerical strategy, derives the local derivative or contraction law analytically, verifies the
# implementation with quantitative `assert` checks, and walks through the printed tables and
# verification figure.

# %%
from engnumeric import floating as fl, roots

# %% [markdown]
# ## Exercise 1 — [Verify] Kepler's Orbital Anomaly: Starting-Guess Sensitivity and Halley's Cubic Method
#
# ### Problem Goal and Engineering Strategy
#
# For orbital eccentricity $e = 0.99$, we solve $f(E) = E - e\sin E - M = 0$ across $40$ equispaced
# mean anomalies $M \in [0.01, \pi]$ comparing three open solvers: Newton from $E_0 = M$, Newton
# from $E_0 = \pi$, and Halley from $E_0 = \pi$. We verify solution agreement across all $40$ points
# and quantify why Halley's cubic formula is unusually cheap for Kepler's equation.
#
# ### Step-by-Step Mathematical Derivation
#
# Differentiating $f(E) = E - e\sin E - M$ twice yields
#
# $$
# f'(E) = 1 - e\cos E, \qquad f''(E) = e\sin E
# $$
#
# Two analytical properties govern solver choice:
#
# 1. **Pericentre ill-conditioning of naive** $E_0 = M$: At $M = 0.01$ and $e = 0.99$,
#    $f'(0.01) = 1 - 0.99\cos(0.01) \approx 0.01005$, whereas $f(0.01) = -0.99\sin(0.01) \approx -0.00990$.
#    The first Newton step jumps to $E_1 \approx 0.01 + 0.985 \approx 0.995\text{ rad}$ — far past
#    the true root $E^{\ast} \approx 0.342\text{ rad}$ — requiring many corrective steps. Starting
#    at $E_0 = \pi$ places the iterate on the convex side ( $f(\pi) > 0, f''(E) > 0$ on $(0, \pi)$ )
#    where $f'(\pi) = 1 + e = 1.99$, guaranteeing monotone descent without overshoot.
# 2. **Zero extra transcendental cost in Halley's step:** Evaluating $f(E_k)$ and $f'(E_k)$ already
#    computes $s_k = e\sin E_k$ and $c_k = e\cos E_k$ (often via a single hardware `sincos`
#    instruction). Because $f''(E_k) = s_k$ is *already in a register*, Halley's cubic update
#
# $$
# E_{k+1} = E_k - \frac{2 f(E_k) f'(E_k)}{2[f'(E_k)]^2 - f(E_k) s_k}
# $$
#
#    attains order $p = 3$ for just $3$ extra floating-point multiplications/subtractions and zero
#    additional trigonometric calls — why Danby & Burkardt (1983) recommend Halley and Laguerre-Conway
#    schemes in celestial mechanics.

# %%
e_ex1 = 0.99
Ms_ex1 = np.linspace(0.01, np.pi, 40)
iters_ex1 = {"Newton (E0 = M)": [], "Newton (E0 = pi)": [], "Halley (E0 = pi)": []}
max_discrepancy = 0.0

for Mv in Ms_ex1:
    fk = lambda E, M_cur=Mv: E - e_ex1 * np.sin(E) - M_cur  # noqa: E731
    dfk = lambda E: 1.0 - e_ex1 * np.cos(E)  # noqa: E731
    d2fk = lambda E: e_ex1 * np.sin(E)  # noqa: E731

    rn_m = roots.newton(fk, dfk, float(Mv))
    rn_pi = roots.newton(fk, dfk, np.pi)
    rh_pi = roots.halley(fk, dfk, d2fk, np.pi)

    max_discrepancy = max(max_discrepancy, abs(rn_m.x - rn_pi.x), abs(rh_pi.x - rn_pi.x))
    iters_ex1["Newton (E0 = M)"].append(rn_m.iterations)
    iters_ex1["Newton (E0 = pi)"].append(rn_pi.iterations)
    iters_ex1["Halley (E0 = pi)"].append(rh_pi.iterations)

assert max_discrepancy < 1e-13
assert max(iters_ex1["Newton (E0 = M)"]) > max(iters_ex1["Newton (E0 = pi)"])
assert max(iters_ex1["Halley (E0 = pi)"]) < max(iters_ex1["Newton (E0 = pi)"])

summary_ex1 = [
    (nm, min(v), float(np.mean(v)), max(v))
    for nm, v in iters_ex1.items()
]
table(summary_ex1, ["Kepler solver (e = 0.99)", "Min steps", "Mean steps", "Max steps"], fmt="%.2f")

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - `Newton (E0 = M)` spikes to $45$ steps near pericentre ( $M \approx 0.17\text{ rad}$ ), whereas `Newton (E0 = pi)`
#   never exceeds $10$ steps across the entire half-orbit (and finishes in $1$ step at $M = \pi$
#   where $E^{\ast} = \pi$ ).
# - `Halley (E0 = pi)` cuts the mean iteration count from $5.33$ to $4.33$ and caps worst-case
#   pericentre work at $7$ steps — a $\sim 20\text{ \%}$ saving in `sincos` evaluations.
#
# ---
#
# ## Exercise 2 — [Diagnose] Turbulent Pipe Friction: Fixed-Point Contraction, Aitken Acceleration, and Brent
#
# ### Problem Goal and Engineering Strategy
#
# At $\operatorname{Re} = 10^5$ and $\varepsilon / D = 10^{-4}$, we solve the Colebrook–White
# correlation in $x = 1 / \sqrt{f_D}$ via $x = g(x)$, compute the analytical contraction factor
# $\lvert g'(x^{\ast})\rvert$, and compare plain fixed-point iteration, Aitken/Steffensen
# acceleration, and Brent's bracketing solver.
#
# ### Step-by-Step Mathematical Derivation
#
# Differentiating $g(x) = -2\log_{10}\bigl(\alpha + \beta x\bigr) = -\frac{2}{\ln 10}\ln(\alpha + \beta x)$
# with $\alpha = \frac{\varepsilon / D}{3.7} = \frac{10^{-4}}{3.7} \approx 2.7027 \times 10^{-5}$
# and $\beta = \frac{2.51}{\operatorname{Re}} = 2.51 \times 10^{-5}$ gives
#
# $$
# g'(x) = -\frac{2}{\ln 10}\frac{\beta}{\alpha + \beta x} \implies \lvert g'(x^{\ast})\rvert = \frac{2}{\ln 10}\frac{1}{x^{\ast} + \alpha / \beta}
# $$
#
# Near typical turbulent friction factors $f_D \in [0.01, 0.04]$, $x^{\ast} = 1/\sqrt{f_D} \in [5, 10]$
# and $\alpha / \beta \approx 1.077$, making $\lvert g'(x^{\ast})\rvert \approx 0.8686 / (7.35 + 1.08) \approx 0.103$.
# Because $\lvert g'(x^{\ast})\rvert \approx 0.103 \approx 10^{-0.987}$, each plain fixed-point step
# multiplies the error by $\sim 0.103$ — gaining almost **one full decimal digit per evaluation**
# ( $13$ steps for $13$ digits). Aitken acceleration turns every $2$ evaluations of $g$ into one
# quadratically convergent Steffensen step.

# %%
Re_pipe, eps_rel = 1.0e5, 1.0e-4
alpha_c = eps_rel / 3.7
beta_c = 2.51 / Re_pipe

g_cole = lambda x: -2.0 * np.log10(alpha_c + beta_c * x)  # noqa: E731
res_fp_plain = roots.fixed_point(g_cole, 7.0, tol=1e-13, accelerate=False)
res_fp_acc = roots.fixed_point(g_cole, 7.0, tol=1e-13, accelerate=True)
res_brent_c = roots.brent(lambda x: g_cole(x) - x, 1.0, 20.0, tol=1e-14)

x_star_c = res_brent_c.x
f_darcy = 1.0 / (x_star_c**2)
contraction = abs(-2.0 / np.log(10.0) * beta_c / (alpha_c + beta_c * x_star_c))

assert np.isclose(res_fp_plain.x, x_star_c, atol=1e-12)
assert np.isclose(res_fp_acc.x, x_star_c, atol=1e-13)
assert 0.10 < contraction < 0.11
assert res_fp_acc.iterations <= 4

cole_rows = [
    ("Plain fixed point x = g(x)", res_fp_plain.iterations, res_fp_plain.iterations, 1.0 / res_fp_plain.x**2),
    ("Aitken/Steffensen fixed point", res_fp_acc.iterations, 2 * res_fp_acc.iterations, 1.0 / res_fp_acc.x**2),
    ("Brent bracketing [1, 20]", res_brent_c.iterations, 2 + res_brent_c.iterations, f_darcy),
]
print(f"Colebrook contraction factor |g'(x*)| = {contraction:.5f} (gains {-np.log10(contraction):.3f} digits/step)")
table(cole_rows, ["Colebrook solver", "Iterations", "g(x) evaluations", "Darcy friction f_D"], fmt="%.8f")

# %%
fig, axes = figure(1, 2)

# Panel (a): Exercise 1 — Kepler iteration count vs mean anomaly M at e = 0.99
for nm, lbl, col, mk in (
    ("Newton (E0 = M)", "Newton ($E_0 = M$)", COLORS["crimson"], "o-"),
    ("Newton (E0 = pi)", "Newton ($E_0 = \\pi$)", COLORS["cobalt"], "s-"),
    ("Halley (E0 = pi)", "Halley ($E_0 = \\pi$)", COLORS["cerulean"], "^-"),
):
    axes[0].plot(Ms_ex1, iters_ex1[nm], mk, color=col, ms=3.5, lw=1.5, label=lbl)
axes[0].set_xlabel("Mean anomaly $M$ (rad)")
axes[0].set_ylabel("Iterations to convergence (-)")
axes[0].set_xlim(-0.05, 3.25)
axes[0].set_ylim(0.0, 48.0)
axes[0].legend(loc="upper right", fontsize=7.5)
panel_label(axes[0], "(a)", "Kepler $e = 0.99$ iteration counts")

# Panel (b): Exercise 2 — Colebrook fixed-point contraction vs Aitken & Brent
err_fp = [max(abs(xv - x_star_c), 1e-16) for xv in res_fp_plain.history]
err_acc = [max(abs(xv - x_star_c), 1e-16) for xv in res_fp_acc.history]
err_br = [max(abs(xv - x_star_c), 1e-16) for xv in res_brent_c.history]
k_fp = np.arange(len(err_fp))

axes[1].semilogy(k_fp, err_fp[0] * (contraction**k_fp), "--", color=COLORS["muted"], lw=1.2, label="Slope $|g'(x^{\\ast})|^k$")
axes[1].semilogy(k_fp, err_fp, "o-", color=COLORS["cobalt"], ms=4.0, label="Plain fixed point")
axes[1].semilogy(2 * np.arange(len(err_acc)), err_acc, "s-", color=COLORS["crimson"], ms=4.5, label="Aitken (vs $g$ evals)")
axes[1].semilogy(2 + np.arange(1, len(err_br) + 1), err_br, "^-", color=COLORS["cerulean"], ms=4.2, label="Brent (vs $g$ evals)")
axes[1].set_xlabel("Cumulative evaluations of $g(x)$ (-)")
axes[1].set_ylabel("Error $|x_k - x^{\\ast}|$ (-)")
axes[1].set_xlim(-0.5, 16.0)
axes[1].set_ylim(1e-16, 20.0)
axes[1].legend(loc="upper right", fontsize=7.2)
panel_label(axes[1], "(b)", "Colebrook friction convergence")

show_figure(fig, "sol02_kepler_and_colebrook")

# %% [markdown]
# **Figure S2.1.** (a) Iteration counts across mean anomalies on a high-eccentricity $e = 0.99$ Kepler orbit for Newton ( $E_0 = M$ and $E_0 = \pi$ ) and Halley ( $E_0 = \pi$ ) solvers. (b) Error decay versus cumulative $g(x)$ evaluations for plain fixed-point, Aitken-accelerated fixed-point, and Brent solvers on the implicit Colebrook turbulent pipe-friction equation.
#
# ### How to Read the Verification Figure
#
# - **Panel (a) — Exercise 1:** `Newton (E0 = M)` (crimson circles) surges sharply at small $M$
#   where $1 - e\cos M$ is near $0.01$, whereas `Newton (E0 = pi)` (cobalt squares) and `Halley (E0 = pi)`
#   (cerulean triangles) stay flat and predictable across the full anomaly domain.
# - **Panel (b) — Exercise 2:** Plotting error against *cumulative evaluations of* $g(x)$ shows
#   plain fixed-point iteration (cobalt circles) riding right on the theoretical linear decay line
#   $\lvert x_0 - x^{\ast}\rvert \cdot (0.1031)^k$ (dashed grey), while Aitken acceleration (crimson
#   squares, $2$ evaluations per outer step) curves quadratically downward to machine precision by
#   $6$ evaluations and terminates at $8$ evaluations ( $4$ outer steps).
#
# ---
#
# ## Exercise 3 — [Extend] From-Scratch Horner–Newton–Deflation Pipeline for Van der Waals Real-Gas Cubics
#
# ### Problem Goal and Engineering Strategy
#
# We write `solve_vdw_cubic(P, T, a, b, R_gas)` from scratch using Horner's recurrence for Newton
# iteration from $V_0 = R_{\text{gas}} T / P$, synthetic-division deflation to a quadratic, and
# Vieta's cancellation-free quadratic solver (handling both real and complex discriminants), and
# verify all three roots against `roots.polynomial_roots` at $T = 300\text{ K}, P = 50\text{ bar}$
# and subcritical $T = 285\text{ K}, P = 50\text{ bar}$.
#
# ### Step-by-Step Mathematical Derivation
#
# Given $p(V) = c_0 V^3 + c_1 V^2 + c_2 V + c_3$ with $c_0 = P$, $c_1 = -(P b + R_{\text{gas}} T)$,
# $c_2 = a$, and $c_3 = -a b$:
#
# 1. **Horner + Newton from vapour/ideal guess** $V_0 = R_{\text{gas}} T / P$: Iterate
#    $V \leftarrow V - p(V)/p'(V)$ until $\lvert\Delta V\rvert \le 10^{-15}\lvert V\rvert$ to obtain
#    the gas-side real root $V_1$.
# 2. **Synthetic division by** $(V - V_1)$: Set $q_0 = c_0$, $q_1 = c_1 + q_0 V_1$, and
#    $q_2 = c_2 + q_1 V_1$, leaving $q(V) = q_0 V^2 + q_1 V + q_2 = 0$.
# 3. **Vieta quadratic roots + single polish step:** Compute $\Delta = q_1^2 - 4 q_0 q_2$. If
#    $\Delta \ge 0$, set $t = -\frac{1}{2}(q_1 + \operatorname{sign}(q_1)\sqrt{\Delta})$ so
#    $V_2 = t / q_0$ and $V_3 = q_2 / t$ (followed by one Newton polish step on $p(V)$ to eliminate
#    any deflation roundoff); if $\Delta < 0$, return the complex conjugate pair
#    $(-q_1 \pm i\sqrt{-\Delta}) / (2 q_0)$.

# %%
def my_horner_pair(c, x):
    p = c[0] + 0.0 * x
    dp = 0.0 * x
    for ak in c[1:]:
        dp = dp * x + p
        p = p * x + ak
    return p, dp


def solve_vdw_cubic(P: float, T: float, a: float = 0.3640, b: float = 4.267e-5, R_gas: float = 8.314) -> np.ndarray:
    c = np.array([P, -(P * b + R_gas * T), a, -a * b], dtype=float)
    v = R_gas * T / P
    for _ in range(60):
        pv, dpv = my_horner_pair(c, v)
        step = pv / dpv
        v -= step
        if abs(step) <= 1e-15 * abs(v):
            break

    q0 = c[0]
    q1 = c[1] + q0 * v
    q2 = c[2] + q1 * v
    disc = q1 * q1 - 4.0 * q0 * q2
    if disc >= 0.0:
        sgn = 1.0 if q1 >= 0.0 else -1.0
        t = -0.5 * (q1 + sgn * np.sqrt(disc))
        r2, r3 = complex(t / q0), complex(q2 / t)
    else:
        r2 = complex(-q1, np.sqrt(-disc)) / (2.0 * q0)
        r3 = complex(-q1, -np.sqrt(-disc)) / (2.0 * q0)

    out = np.array([complex(v), r2, r3], dtype=complex)
    for i in range(3):
        for _ in range(3):
            pv, dpv = my_horner_pair(c, out[i])
            out[i] -= pv / dpv
    out = np.where(np.abs(out.imag) < 1e-13 * np.maximum(np.abs(out), 1.0), out.real + 0j, out)
    return out[np.lexsort((np.round(out.imag, 10), np.round(out.real, 10)))]


canon_roots = lambda z: z[np.lexsort((np.round(z.imag, 10), np.round(z.real, 10)))]  # noqa: E731
for T_state, expected_real_count in ((300.0, 1), (285.0, 3)):
    c_state = [50.0e5, -(50.0e5 * 4.267e-5 + 8.314 * T_state), 0.3640, -0.3640 * 4.267e-5]
    ours = solve_vdw_cubic(50.0e5, T_state)
    ref = canon_roots(roots.polynomial_roots(c_state))
    real_mask = np.abs(ours.imag) < 1e-12
    assert int(np.sum(real_mask)) == expected_real_count
    assert np.allclose(ours, ref, rtol=1e-12, atol=1e-15)
    print(f"CO2 at T = {T_state:.0f} K, P = 50 bar ({expected_real_count} real root(s)):")
    for idx, rt in enumerate(ours, 1):
        kind = "real molar volume" if abs(rt.imag) < 1e-12 else "complex non-physical"
        print(f"  root {idx}: {rt.real * 1e6:9.3f} + {rt.imag * 1e6:+9.3f}j cm^3/mol  ({kind})")

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - At $T = 300\text{ K}, P = 50\text{ bar}$, only one root is real ( $365.644\text{ cm}^3/\text{mol}$,
#   dense gas phase ), while the other two form a non-physical complex conjugate pair
#   ( $87.933 \pm 27.630 i\text{ cm}^3/\text{mol}$ ).
# - Cooling by $15\text{ K}$ to $T = 285\text{ K}$ at $50\text{ bar}$ enters the subcritical
#   two-phase dome, splitting the complex pair into three distinct real positive roots: saturated
#   liquid-like phase ( $92.785\text{ cm}^3/\text{mol}$ ), thermodynamically unstable mechanical
#   spinodal root ( $105.033\text{ cm}^3/\text{mol}$ where $\partial P / \partial V_m > 0$ ), and
#   vapour-like phase ( $318.750\text{ cm}^3/\text{mol}$ ). Both states match `roots.polynomial_roots`
#   to $15$ digits.
