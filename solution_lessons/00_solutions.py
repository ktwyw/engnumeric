# %% [markdown]
# # 00 · Worked Solutions — Python for Numerical Computing
#
# These self-contained worked solutions accompany the end-of-chapter exercises in
# [Chapter 00](../notebooks/00_python_for_numerical_computing.ipynb). Each solution states the
# physical or mathematical objective, derives the governing convergence or error relation step by
# step, verifies the numerical code with explicit `assert` statements, and interprets the resulting
# tables and diagnostic plots.

# %%
import scipy.optimize
from engnumeric import floating as fl, quadrature, roots

# %% [markdown]
# ## Exercise 1 — [Verify] Convergence Orders and Function-Evaluation Cost on Dottie's Equation
#
# ### Problem Goal and Engineering Strategy
#
# We seek the unique real root $x^{\ast} \approx 0.7390851332151607$ of Dottie's transcendental
# equation $f(x) = \cos x - x = 0$ on $[0, 1]$ using three algorithms: bisection on $[0, 1]$, the
# secant method from $(x_0, x_1) = (0, 1)$, and Newton's method from $x_0 = 1$. Our three-step
# strategy is:
#
# 1. Establish the exact scalar-evaluation accounting rule per step for each method.
# 2. Measure the asymptotic observed orders $p_k$ from the iterate histories and assert agreement
#    with $(1 + \sqrt{5})/2$ and $2.0$.
# 3. Compare iteration counts versus cumulative evaluations required to drive
#    $\lvert x_k - x^{\ast}\rvert < 10^{-12}$.
#
# ### Step-by-Step Mathematical Derivation
#
# Let $f(x) = \cos x - x$ with derivative $f'(x) = -\sin x - 1$. At $x^{\ast} \approx 0.7391$,
# $f'(x^{\ast}) \approx -1.6736 \neq 0$, so $x^{\ast}$ is a simple root:
#
# $$
# e_{k+1} \approx \left\lvert \frac{f''(x^{\ast})}{2 f'(x^{\ast})} \right\rvert e_k^2 \quad (\text{Newton},~p = 2), \qquad e_{k+1} \approx \left\lvert \frac{f''(x^{\ast})}{2 f'(x^{\ast})} \right\rvert^{\varphi - 1} e_k^{\varphi} \quad \left(\text{Secant},~\varphi = \frac{1 + \sqrt{5}}{2}\right)
# $$
#
# To compare computational work fairly when $f$ and $f'$ each cost one scalar evaluation:
#
# - **Bisection:** Evaluates $f(a)$ and $f(b)$ at startup ( $2$ evaluations ), plus $1$ midpoint
#   evaluation $f(m_k)$ per step $k \ge 1$, totalling $N_{\text{eval}}(k) = 2 + k$. Note that
#   `bisection` records `history[0]` after $1$ midpoint step ( $k = 1$ ).
# - **Secant:** Evaluates $f(x_0)$ and $f(x_1)$ for indices $0$ and $1$ of `history`, then $1$ new
#   evaluation $f(x_{m})$ per secant step: index $m \ge 1$ in `history` has consumed
#   $N_{\text{eval}}(m) = m + 1$ evaluations (at $m = 0$, $1$ evaluation; at $m = 1$, $2$
#   evaluations; at $m = k + 1$ after $k$ secant updates, $k + 1$ evaluations if the terminal
#   iterate $x_{k+1}$ stops on step size $\lvert x_{k+1} - x_k\rvert$, or $k + 2$ if verified by
#   $f(x_{k+1})$ — we count $2 + (m - 1) = m + 1$ evaluations through `history[m]` for $m \ge 1$ ).
# - **Newton:** Evaluates both $f(x_m)$ and $f'(x_m)$ on every step prior to producing `history[m+1]`,
#   so `history[m]` uses $N_{\text{eval}}(m) = 2m$ scalar evaluations.

# %%
f_dot = lambda x: np.cos(x) - x  # noqa: E731
df_dot = lambda x: -np.sin(x) - 1.0  # noqa: E731
root_dot = float(scipy.optimize.brentq(f_dot, 0.0, 1.0, xtol=1e-16))

res_bis = roots.bisection(f_dot, 0.0, 1.0, tol=1e-14)
res_sec = roots.secant(f_dot, 0.0, 1.0, tol=1e-14)
res_new = roots.newton(f_dot, df_dot, 1.0, tol=1e-14)

runs_ex1 = [
    ("Bisection", res_bis, lambda idx: 2 + (idx + 1)),
    ("Secant", res_sec, lambda idx: 1 if idx == 0 else idx + 1),
    ("Newton", res_new, lambda idx: 2 * idx),
]

rows_ex1 = []
eval_histories = {}
for name, res, eval_fn in runs_ex1:
    errs = [abs(xk - root_dot) for xk in res.history]
    evals = [eval_fn(i) for i in range(len(errs))]
    eval_histories[name] = (evals, [max(e, 1e-17) for e in errs])
    idx12 = next(i for i, e in enumerate(errs) if e < 1e-12)
    iters12 = idx12 + 1 if name == "Bisection" else (max(idx12 - 1, 0) if name == "Secant" else idx12)
    pos_errs = [e for e in errs if e > 1e-15]
    p_obs = np.nan if name == "Bisection" else float(fl.observed_order(pos_errs)[-1])
    rows_ex1.append((name, iters12, evals[idx12], p_obs))

assert rows_ex1[0][2] >= 35
assert rows_ex1[1][2] <= 9 and rows_ex1[2][2] <= 10
assert abs(rows_ex1[1][3] - 0.5 * (1.0 + np.sqrt(5.0))) < 0.06
assert abs(rows_ex1[2][3] - 2.0) < 0.04

table(
    rows_ex1,
    ["Method", "Steps to 1e-12", "Scalar evaluations to 1e-12", "Observed order p"],
    fmt="%.4g",
)

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - **Evaluation parity between Secant and Newton:** Newton reaches $12$ accurate digits in just
#   $4$ steps ( $8$ total evaluations of $f$ and $f'$ ), while Secant reaches $12$ digits in $5$
#   secant updates ( $7$ evaluations of $f$ alone). Because $\varphi^3 \approx 4.236 > 4 = 2^2$,
#   three single-evaluation secant steps gain slightly more accuracy than two two-evaluation Newton
#   steps whenever $f'$ is as expensive to evaluate as $f$.
# - **Bisection reliability cost:** Bisection requires $39$ midpoint steps ( $41$ evaluations),
#   matching $\lceil \log_2(10^{12}) \rceil = 40$ binary bits of precision.
#
# ---
#
# ## Exercise 2 — [Diagnose] Pre-Asymptotic Super-Convergence of the Trapezoid Rule on a Gaussian
#
# ### Problem Goal and Engineering Strategy
#
# We integrate $g(x) = e^{-x^2}$ over $[0, 3]$ with the composite trapezoid rule on
# $n = 2, 4, 8, \dots, 1024$ subintervals, comparing against a $60$ point Gauss–Legendre benchmark
# accurate to machine precision. We compute local refinement slopes $\log_2(E_n / E_{2n})$ and
# compare the asymptotic tail directly against the leading Euler–Maclaurin boundary term.
#
# ### Step-by-Step Mathematical Derivation
#
# For any smooth function $g \in C^{2m+2}[a, b]$, the Euler–Maclaurin summation formula expresses
# the composite trapezoid error with step $h = (b - a)/n$ as an asymptotic expansion in endpoint
# odd derivatives:
#
# $$
# I_{\text{trap}}(h) - \int_{a}^{b} g(x) dx = \frac{h^2}{12}\bigl[g'(b) - g'(a)\bigr] - \frac{h^4}{720}\bigl[g'''(b) - g'''(a)\bigr] + \cdots
# $$
#
# On $[a, b] = [0, 3]$ for $g(x) = e^{-x^2}$, $g'(x) = -2x e^{-x^2}$ vanishes identically at the
# symmetry point $x = 0$ ( $g'(0) = 0$ ) and is exponentially small at $x = 3$:
# $g'(3) = -6 e^{-9} \approx -7.4046 \times 10^{-4}$. At coarse grids ( $n = 4, 8$ ), $g$ resembles a
# smooth bell curve decaying nearly to zero at the boundary, so spectral/aliased Fourier errors
# decay super-algebraically until they drop below the tiny boundary-derivative floor
# $\frac{h^2}{12}\lvert g'(3)\rvert = \frac{9}{12 n^2}(6 e^{-9}) = \frac{9 e^{-9}}{2 n^2}$. Once
# $n \ge 32$, that $O(h^2)$ term dominates and locks the observed rate onto $2.00$.

# %%
g_gauss = lambda x: np.exp(-(x**2))  # noqa: E731
exact_g = quadrature.gauss_legendre(g_gauss, 0.0, 3.0, 60)

ns_ex2 = 2 * 2 ** np.arange(10)
errs_ex2 = np.array([abs(quadrature.composite(g_gauss, 0.0, 3.0, int(n), "trapezoid") - exact_g) for n in ns_ex2])
hs_ex2 = 3.0 / ns_ex2
em_lead = (hs_ex2**2 / 12.0) * abs(-6.0 * np.exp(-9.0))
local_rates = np.log2(errs_ex2[:-1] / errs_ex2[1:])

assert local_rates[0] > 9.0
assert abs(local_rates[-1] - 2.0) < 0.005
assert np.isclose(errs_ex2[-1], em_lead[-1], rtol=1e-3)

rows_ex2 = [
    (int(ns_ex2[i]), errs_ex2[i], em_lead[i], np.nan if i == 0 else local_rates[i - 1])
    for i in range(len(ns_ex2))
]
table(
    rows_ex2,
    ["n", "Observed |error|", "Euler-Maclaurin h^2/12 |g'(3)|", "Local order log2(E_{n/2}/E_n)"],
    fmt="%.4g",
)

# %%
fig, axes = figure(1, 2)

# Panel (a): Exercise 1 — Error vs cumulative scalar function/derivative evaluations on cos(x) - x = 0
for name, col, mk in (("Bisection", COLORS["cerulean"], "o"), ("Secant", COLORS["coral"], "s"), ("Newton", COLORS["cobalt"], "^")):
    ev, er = eval_histories[name]
    axes[0].semilogy(ev, er, f"{mk}-", color=col, ms=4.2, label=name)
axes[0].axhline(1e-12, color=COLORS["muted"], ls="--", lw=1.0, label="Target $10^{-12}$")
axes[0].set_xlabel("Cumulative scalar evaluations of $f, f'$ (-)")
axes[0].set_ylabel("Absolute root error $|x_k - x^{\\ast}|$ (-)")
axes[0].set_xlim(0.0, 44.0)
axes[0].set_ylim(1e-17, 2.0)
axes[0].legend(loc="upper right", fontsize=7.6)
panel_label(axes[0], "(a)", "Dottie root error vs evaluations")

# Panel (b): Exercise 2 — Pre-asymptotic vs asymptotic Euler-Maclaurin trapezoid error on [0, 3]
axes[1].loglog(ns_ex2, errs_ex2, "o-", color=COLORS["cobalt"], ms=4.5, label="Observed trapezoid error")
axes[1].loglog(ns_ex2, em_lead, "--", color=COLORS["crimson"], lw=1.6, label="$\\frac{h^2}{12}|g'(3) - g'(0)|$")
slope_triangle(axes[1], 128.0, 4.5e-9, -2.0, width_decades=0.45, label="slope $-2$", above=False, color=COLORS["crimson"])
axes[1].set_xlabel("Subinterval count $n$ (-)")
axes[1].set_ylabel("Quadrature error $|I_n - I_{\\mathrm{exact}}|$ (-)")
axes[1].set_xlim(1.5, 1500.0)
axes[1].set_ylim(1e-11, 1e-1)
axes[1].legend(loc="upper right", fontsize=7.4)
panel_label(axes[1], "(b)", "Trapezoid pre-asymptotic drop")

show_figure(fig, "sol00_dottie_and_trapezoid")

# %% [markdown]
# **Figure S0.1.** (a) Root error on Dottie's equation $\cos x - x = 0$ versus cumulative scalar evaluations for bisection, secant, and Newton iterations. (b) Pre-asymptotic super-convergence of the trapezoid rule on $e^{-x^2}$ transitioning onto the Euler–Maclaurin $\mathcal{O}(h^2)$ boundary asymptote.
#
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - At $n = 2 \to 4$, the trapezoid error plunges nearly a thousand-fold from $2.20 \times 10^{-2}$
#   to $2.72 \times 10^{-5}$ (apparent local order $9.66$ ), because the exponential Fourier tail
#   drops beneath the small endpoint slope $\lvert g'(3)\rvert \approx 7.4 \times 10^{-4}$ right
#   around $n = 4$.
# - From $n = 16$ onward, the observed error hugs $\frac{h^2}{12}\lvert g'(3)\rvert$ closely
#   ( $5.2963 \times 10^{-10}$ observed versus $5.2962 \times 10^{-10}$ leading term at $n = 1024$ )
#   with local order $2.000$.
#
# ### How to Read the Verification Figure
#
# - **Panel (a) — Exercise 1 evaluation efficiency:** Plotting $\lvert x_k - x^{\ast}\rvert$ against
#   cumulative scalar evaluations reveals that `Secant` (coral squares, $7$ evaluations) and `Newton`
#   (cobalt triangles, $8$ evaluations) cross the dashed $10^{-12}$ threshold at nearly the same
#   evaluation budget, whereas `Bisection` descends linearly to $41$ evaluations.
# - **Panel (b) — Exercise 2 Euler–Maclaurin transition:** At $n = 2$, the cobalt trapezoid curve
#   sits nearly three orders of magnitude above the dashed crimson Euler–Maclaurin asymptote; by
#   $n = 8$, the pre-asymptotic transient has died out and the discrete markers lie directly on the
#   slope $-2$ line.
#
# ---
#
# ## Exercise 3 — [Extend] From-Scratch Convergence-Order and Aitken Acceleration Diagnostics
#
# ### Problem Goal and Engineering Strategy
#
# We write standalone NumPy implementations of `my_observed_order(errors)` and `my_aitken(seq)`
# without calling `engnumeric.floating`, verify exact recovery of $p_k = 2$ on
# $e_k = 10^{-2^k}$ ( $k = 0, \dots, 4$ ), and accelerate $15$ fixed-point steps of
# $x_{k+1} = \cos(x_k)$ starting from $x_0 = 1.0$.
#
# ### Step-by-Step Mathematical Derivation
#
# 1. **Exact quadratic test sequence:** For $e_k = 10^{-2^k}$,
#    $\ln(e_{k+1}/e_k) = \ln(10^{-2^{k+1} + 2^k}) = -2^k \ln 10$ and
#    $\ln(e_k/e_{k-1}) = -2^{k-1} \ln 10$. Their ratio is
#    $p_k = (-2^k \ln 10) / (-2^{k-1} \ln 10) = 2$ identically for every $k \ge 1$.
# 2. **Aitken's** $\Delta^2$ process: If $x_k - x^{\ast} \approx \lambda^k c$ with constant ratio
#    $\lambda = g'(x^{\ast})$, then $\Delta x_k = x_{k+1} - x_k \approx c \lambda^k(\lambda - 1)$
#    and $\Delta^2 x_k = x_{k+2} - 2x_{k+1} + x_k \approx c \lambda^k(\lambda - 1)^2$. Eliminating
#    $c \lambda^k$ gives the accelerated sequence
#
# $$
# \hat{x}_k = x_k - \frac{(x_{k+1} - x_k)^2}{x_{k+2} - 2x_{k+1} + x_k}
# $$

# %%
def my_observed_order(errors) -> np.ndarray:
    e = np.abs(np.asarray(errors, dtype=float))
    e = e[e > 0.0]
    if e.size < 3:
        return np.array([], dtype=float)
    return np.log(e[2:] / e[1:-1]) / np.log(e[1:-1] / e[:-2])


def my_aitken(seq) -> np.ndarray:
    x = np.asarray(seq, dtype=float)
    d1 = x[1:-1] - x[:-2]
    d2 = x[2:] - 2.0 * x[1:-1] + x[:-2]
    with np.errstate(divide="ignore", invalid="ignore"):
        acc = x[:-2] - (d1 * d1) / d2
    return np.where(d2 != 0.0, acc, x[2:])


seq_quad = 10.0 ** (-(2.0 ** np.arange(5)))
p_hand = my_observed_order(seq_quad)
p_ref = fl.observed_order(seq_quad)

fp_seq = [1.0]
for _ in range(15):
    fp_seq.append(float(np.cos(fp_seq[-1])))
fp_arr = np.array(fp_seq)

ait_hand = my_aitken(fp_arr)
ait_ref = fl.aitken(fp_arr)

assert np.allclose(p_hand, 2.0, atol=1e-14)
assert np.allclose(p_hand, p_ref, atol=1e-14)
assert np.allclose(ait_hand, ait_ref, rtol=1e-14, atol=1e-15)
assert abs(ait_hand[-1] - root_dot) < 1e-3 * abs(fp_arr[-1] - root_dot)

rows_ex3 = [
    (k, abs(fp_arr[k + 2] - root_dot), abs(ait_hand[k] - root_dot), abs(fp_arr[k + 2] - root_dot) / abs(ait_hand[k] - root_dot))
    for k in range(0, len(ait_hand), 3)
]
print("Quadratic synthetic orders (hand vs library):", p_hand, p_ref)
table(
    rows_ex3,
    ["Index k", "Raw fixed-point |x_{k+2} - x*|", "Aitken |x_hat_k - x*|", "Accuracy gain factor"],
    fmt="%.4g",
)

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - `my_observed_order` recovers `[2., 2., 2.]` to machine precision on $e_k = 10^{-2^k}$ and agrees
#   identically with `fl.observed_order`.
# - On the linearly contracting fixed-point sequence $x_{k+1} = \cos(x_k)$ (where
#   $\lvert g'(x^{\ast})\rvert = \sin(0.7391) \approx 0.6736$ ), Aitken's $\Delta^2$ formula reduces
#   the error at $k = 12$ by more than three orders of magnitude without evaluating any analytical
#   derivative.
