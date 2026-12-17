# %% [markdown]
# # 01 · Worked Solutions — Floating-Point Arithmetic and Error Analysis
#
# These self-contained worked solutions accompany the end-of-chapter exercises in
# [Chapter 01](../notebooks/01_floating_point_and_error_analysis.ipynb). Every exercise derives the
# governing rounding or conditioning relation analytically, verifies the Python implementation with
# explicit `assert` statements, and interprets the printed diagnostics and verification figure.

# %%
from decimal import Decimal, getcontext
from engnumeric import floating as fl

# %% [markdown]
# ## Exercise 1 — [Verify] Cancellation in $(e^x - 1)/x$ and Higham's Self-Cancelling Logarithm Trick
#
# ### Problem Goal and Engineering Strategy
#
# Computing $f(x) = (e^x - 1)/x$ appears throughout reaction-engineering residence-time weighting,
# exponential integrators ( $\varphi_1(z) = (e^z - 1)/z$ ), and financial discounting. As $x \to 0$,
# $e^x \approx 1 + x$ cancels against $1$ in the numerator. We evaluate naive `(exp(x) - 1)/x`,
# library `expm1(x)/x`, and Higham's formula `(y - 1)/log(y)` with `y = exp(x)` across
# $x = 10^{-1}, \dots, 10^{-15}$ against a $60$ digit `Decimal` reference, and prove why Higham's
# substitution cancels the numerator's rounding error.
#
# ### Step-by-Step Mathematical Derivation
#
# Let $y = \operatorname{fl}(e^x) = e^x(1 + \delta)$ with $\lvert\delta\rvert \le u \approx 1.11 \times 10^{-16}$.
# For $10^{-15} \le x \le 10^{-1}$, $y > 1$ is strictly distinct from $1.0$. Why does naive division
# $(y - 1)/x$ fail while $(y - 1)/\ln y$ succeeds?
#
# 1. **Naive division** $(y - 1)/x$: Because $y$ sits inside $[1, 2)$, subtracting $1$ is exact by
#    Sterbenz's lemma, giving $y - 1 = e^x(1 + \delta) - 1 \approx x + \delta$. Dividing by the
#    unperturbed denominator $x$ yields $(y - 1)/x \approx 1 + \delta / x$, magnifying $\delta$ by
#    $1 / x$ and losing $k$ digits at $x = 10^{-k}$.
# 2. **Higham's trick** $(y - 1)/\ln y$: Define the effective perturbed argument $\tilde{x} = \ln y$.
#    Because $y = e^{\tilde{x}}$ *identically*, the ratio $(y - 1)/\ln y = (e^{\tilde{x}} - 1)/\tilde{x} = f(\tilde{x})$
#    evaluates the *exact* function $f$ at the slightly shifted point
#    $\tilde{x} = \ln(e^x(1 + \delta)) \approx x + \delta$. Although $\tilde{x}$ has a large relative
#    error $\delta / x$ compared with $x$, $f(t) = 1 + t/2 + t^2/6 + \cdots$ has an ultra-gentle
#    slope $f'(0) = 1/2$:
#
# $$
# \frac{\lvert f(\tilde{x}) - f(x)\rvert}{\lvert f(x)\rvert} \approx \frac{\frac{1}{2}\lvert\tilde{x} - x\rvert}{1} \approx \frac{\lvert\delta\rvert}{2} \le \frac{u}{2}
# $$
#
#    Furthermore, because $y \approx 1 + \tilde{x}$ is close to $1$, $\operatorname{fl}(\ln y)$ is
#    evaluated accurately to $O(u)$ relative error around $y - 1$, so dividing $y - 1$ by
#    $\operatorname{fl}(\ln y)$ cancels the $\delta$ shift out of *both* numerator and denominator.

# %%
getcontext().prec = 60


def exact_phi1(x_val: float) -> float:
    xd = Decimal(str(x_val))
    return float((xd.exp() - Decimal(1)) / xd)


ks_ex1 = np.arange(1, 16)
xs_ex1 = 10.0 ** (-ks_ex1.astype(float))

err_naive_ex1, err_expm1_ex1, err_higham_ex1 = [], [], []
rows_ex1 = []
for k, xv in zip(ks_ex1, xs_ex1):
    ref = exact_phi1(xv)
    v_naive = float((np.exp(xv) - 1.0) / xv)
    v_expm1 = float(np.expm1(xv) / xv)
    yv = float(np.exp(xv))
    v_higham = 1.0 if yv == 1.0 else float((yv - 1.0) / np.log(yv))

    e_n = max(fl.relative_error(v_naive, ref), 1e-17)
    e_e = max(fl.relative_error(v_expm1, ref), 1e-17)
    e_h = max(fl.relative_error(v_higham, ref), 1e-17)
    err_naive_ex1.append(e_n)
    err_expm1_ex1.append(e_e)
    err_higham_ex1.append(e_h)
    if k in (1, 4, 8, 12, 15):
        rows_ex1.append((xv, v_naive, v_expm1, v_higham, e_n, e_h))

assert err_naive_ex1[-1] > 0.05
assert max(err_expm1_ex1) < 5e-16
assert max(err_higham_ex1) < 1e-15

table(
    rows_ex1,
    ["x", "Naive (e^x-1)/x", "expm1(x)/x", "Higham (y-1)/ln y", "Naive rel err", "Higham rel err"],
    fmt="%.12g",
)

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - At $x = 10^{-8}$, naive `(exp(x) - 1)/x` jumps to `1.00000001613` ( $1.11 \times 10^{-8}$
#   relative error, $8$ digits lost), and at $x = 10^{-15}$ it returns `1.11022302463` — an $11\text{ \%}$
#   error in the very first decimal place because $\operatorname{fl}(e^{10^{-15}}) = 1 + 2^{-52}$.
# - Both `expm1(x)/x` and Higham's `(y - 1)/ln(y)` maintain relative error below $3 \times 10^{-16}$
#   all the way down to $x = 10^{-15}$.
#
# ---
#
# ## Exercise 2 — [Diagnose] Ill-Conditioned Problem versus Unstable Formula: $x - \sin x$ and $1/(1 - x)$
#
# ### Problem Goal and Engineering Strategy
#
# We contrast $f(x) = x - \sin x$ near $x = 0$ against $g(x) = 1 / (1 - x)$ near $x = 1$ to show
# why losing $8$ digits on $x - \sin x$ at $x = 10^{-4}$ is an **algorithmic cancellation bug**
# curable by Taylor expansion, whereas losing $8$ digits on $1 / (1 - x)$ at $x = 1 - 10^{-8}$ is an
# **inescapable problem-conditioning barrier** once $x$ is stored in IEEE 754 `binary64`.
#
# ### Step-by-Step Mathematical Derivation
#
# 1. **Conditioning of** $f(x) = x - \sin x$ near $x = 0$: Using $f'(x) = 1 - \cos x$ and Maclaurin
#    expansions $1 - \cos x = \frac{x^2}{2} - \frac{x^4}{24} + \cdots$ and
#    $x - \sin x = \frac{x^3}{6} - \frac{x^5}{120} + \cdots$, equation (1.7) gives
#
# $$
# \kappa_f(x) = \left\lvert \frac{x(1 - \cos x)}{x - \sin x} \right\rvert = \frac{\frac{x^3}{2} - \frac{x^5}{24} + \cdots}{\frac{x^3}{6} - \frac{x^5}{120} + \cdots} \xrightarrow{x \to 0} 3
# $$
#
#    Because $\kappa_f(x) \approx 3$ is $O(1)$ everywhere near $0$, *no* small input forces a
#    backward-stable algorithm to lose $8$ digits. Naive subtraction `x - np.sin(x)` loses
#    $2k$ digits at $x = 10^{-k}$ because $\sin x$ agrees with $x$ to $O(x^3)$, so at
#    $x = 10^{-4}$ ( $\sin x \approx x - 1.67 \times 10^{-13}$ ) roughly $8$ digits cancel. Replacing
#    subtraction for $\lvert x\rvert < 0.2$ with the five-term alternating series
#    $x^3/6 - x^5/120 + x^7/5040 - x^9/362880 + x^{11}/39916800$ restores all $16$ digits.
# 2. **Conditioning of** $g(x) = 1 / (1 - x)$ near $x = 1$: With $g'(x) = 1 / (1 - x)^2$,
#
# $$
# \kappa_g(x) = \left\lvert \frac{x \cdot (1 - x)^{-2}}{(1 - x)^{-1}} \right\rvert = \frac{\lvert x\rvert}{\lvert 1 - x\rvert}
# $$
#
#    At $x = 1 - \delta$ with $\delta = 10^{-8}$, $\kappa_g(1 - 10^{-8}) \approx 10^8$. Merely
#    rounding the real number $x = 1 - 10^{-8}$ into an IEEE 754 `binary64` float
#    $\hat{x} = \operatorname{fl}(1 - 10^{-8})$ shifts $1 - \hat{x}$ from $10^{-8}$ to
#    $1.0000000050247593 \times 10^{-8}$ — a relative error of $5.02 \times 10^{-9}$, losing $8$
#    decimal digits *before any algorithm even begins*. Only supplying the offset $\delta = 1 - x$
#    directly as input data avoids that loss.

# %%
def exact_x_minus_sin(xv: float) -> float:
    # Alternating Taylor series in Decimal for exact reference
    xd = Decimal(str(xv))
    s_acc = Decimal(0)
    term = (xd**3) / Decimal(6)
    for m in range(1, 18):
        s_acc += term
        denom = Decimal((2 * m + 2) * (2 * m + 3))
        term = -term * xd * xd / denom
    return float(s_acc)


deltas_ex2 = np.logspace(-1, -7, 13)
kappa_f_vals, err_f_naive, err_f_series = [], [], []
kappa_g_vals, err_g_float = [], []

for d in deltas_ex2:
    # f(x) = x - sin(x) evaluated at x = d
    ref_f = exact_x_minus_sin(float(d))
    kf = abs(float(d) * (2.0 * np.sin(0.5 * d) ** 2) / ref_f)
    v_f_naive = float(d - np.sin(d))
    v_f_ser = (
        float(d**3 / 6.0 - d**5 / 120.0 + d**7 / 5040.0 - d**9 / 362880.0 + d**11 / 39916800.0)
        if d < 0.2
        else v_f_naive
    )
    kappa_f_vals.append(kf)
    err_f_naive.append(max(fl.relative_error(v_f_naive, ref_f), 1e-17))
    err_f_series.append(max(fl.relative_error(v_f_ser, ref_f), 1e-17))

    # g(x) = 1 / (1 - x) evaluated from stored float x_hat = fl(1 - d) vs exact 1 / d
    d_dec = Decimal(f"{d:.1e}")
    x_hat = float(Decimal(1) - d_dec)
    ref_g = float(Decimal(1) / d_dec)
    kg = abs(x_hat / (1.0 - x_hat))
    v_g = 1.0 / (1.0 - x_hat)
    kappa_g_vals.append(kg)
    err_g_float.append(max(fl.relative_error(v_g, ref_g), 1e-17))

# Specific check at x = 1 - 1e-8 for g(x)
x_8 = float(Decimal("1") - Decimal("1e-8"))
err_g_1e8 = fl.relative_error(1.0 / (1.0 - x_8), 1.0e8)

assert max(kappa_f_vals) < 3.05
assert err_f_naive[6] > 1e-9 and max(err_f_series) < 1e-15
assert err_g_1e8 > 1e-9

print(f"x - sin(x) at x = 1e-4: kappa_f = {3.0:.3f}, naive rel err = {fl.relative_error(1e-4 - np.sin(1e-4), exact_x_minus_sin(1e-4)):.2e}")
print(f"1 / (1 - x) at x = fl(1 - 1e-8): kappa_g = {x_8 / (1.0 - x_8):.2e}, inherent rel err = {err_g_1e8:.2e}")

# %%
fig, axes = figure(1, 2)

# Panel (a): Exercise 1 — Relative error of (e^x - 1)/x methods
axes[0].loglog(xs_ex1, err_naive_ex1, "o-", color=COLORS["crimson"], ms=4.2, label="Naive $(e^x - 1)/x$")
axes[0].loglog(xs_ex1, err_expm1_ex1, "s-", color=COLORS["cobalt"], ms=4.2, label="$\\mathrm{expm1}(x)/x$")
axes[0].loglog(xs_ex1, err_higham_ex1, "^--", color=COLORS["cerulean"], ms=4.2, label="Higham $(y - 1)/\\ln y$")
slope_triangle(axes[0], 2.5e-10, 4e-6, -1.0, width_decades=1.5, label="slope $-1$", above=True, color=COLORS["crimson"])
axes[0].set_xlabel("Evaluation point $x$ (-)")
axes[0].set_ylabel("Relative error (-)")
axes[0].set_xlim(3e-16, 0.3)
axes[0].set_ylim(5e-18, 1.0)
axes[0].legend(loc="lower left", fontsize=7.4)
panel_label(axes[0], "(a)", "Cancellation fixes for $(e^x - 1)/x$")

# Panel (b): Exercise 2 — Algorithmic cancellation vs problem ill-conditioning
axes[1].loglog(deltas_ex2, err_f_naive, "o-", color=COLORS["crimson"], ms=4.2, label="Naive $x - \\sin x$ ($\\kappa \\approx 3$)")
axes[1].loglog(deltas_ex2, err_f_series, "s-", color=COLORS["cobalt"], ms=4.2, label="Series $x - \\sin x$ ($\\kappa \\approx 3$)")
axes[1].loglog(deltas_ex2, err_g_float, "^-", color=COLORS["coral"], ms=4.5, label="$1/(1 - \\hat{x})$ at $\\hat{x}=\\mathrm{fl}(1-\\delta)$")
axes[1].set_xlabel("Distance $\\delta$ ($x = \\delta$ or $x = 1 - \\delta$)")
axes[1].set_ylabel("Relative forward error (-)")
axes[1].set_xlim(5e-8, 0.2)
axes[1].set_ylim(5e-18, 1.5)
axes[1].legend(loc="upper right", fontsize=7.1)
panel_label(axes[1], "(b)", "Formula vs data conditioning")

show_figure(fig, "sol01_expm1_and_conditioning")

# %% [markdown]
# **Figure S1.1.** (a) Relative accuracy of $(e^x - 1)/x$ as $x \to 0$ comparing naive subtraction against `expm1(x)/x` and Higham's `(y - 1)/\ln y` formula. (b) Separation of intrinsic problem conditioning $\kappa_f(x)$ from unstable algorithmic intermediate subtractions.
#
# ### How to Read the Verification Figure
#
# - **Panel (a) — Exercise 1:** Naive `(exp(x) - 1)/x` loses one digit per decade of $x$ (slope
#   $-1$ on log-log axes), whereas both `expm1(x)/x` and Higham's `(y - 1)/ln(y)` remain flat at
#   the $10^{-16}$ rounding floor across $15$ orders of magnitude.
# - **Panel (b) — Exercise 2:** Naive $x - \sin x$ rises steeply as $\delta^{-2}$ ( $O(u / x^2)$ )
#   even though $\kappa_f \approx 3$, so switching to the alternating Taylor series drops its error
#   back to $10^{-16}$ (cobalt squares). By contrast, $1 / (1 - \hat{x})$ (coral triangles) rises
#   along $O(u / \delta)$ because $\kappa_g = 1 / \delta$ amplifies the initial rounding of
#   $\hat{x} = \operatorname{fl}(1 - \delta)$ itself.
#
# ---
#
# ## Exercise 3 — [Extend] Hardware Parameter Discovery for `float32` and `float64` by Binary Halving
#
# ### Problem Goal and Engineering Strategy
#
# We write `probe_ieee_format(dtype)` using scalar typed arithmetic `t = np.dtype(dtype).type` (no
# calls to `np.finfo` inside the probe) to discover $\varepsilon_{\text{mach}}$, the smallest
# positive normal float $x_{\text{tiny}}$, and the smallest positive subnormal float
# $x_{\text{sub}}$.
#
# ### Step-by-Step Mathematical Derivation
#
# 1. **Machine epsilon** $\varepsilon_{\text{mach}}$: Halve $\varepsilon \leftarrow \varepsilon / 2$
#    starting from $1$ while $\operatorname{fl}(1 + \varepsilon / 2) \neq 1$. It terminates at
#    $2^{-p+1}$ ( $2^{-23}$ for `binary32` with $p = 24$ significand bits; $2^{-52}$ for `binary64`
#    with $p = 53$ ).
# 2. **Smallest normal** $x_{\text{tiny}}$ vs subnormals without `finfo`: For any normal power of
#    two $x = 2^e \ge x_{\text{tiny}}$, adding a relative perturbation $\varepsilon_{\text{mach}}$
#    produces the next distinct float: $\operatorname{fl}(x \cdot (1 + \varepsilon_{\text{mach}})) > x$.
#    As soon as $x$ steps one factor of $2$ below $x_{\text{tiny}}$ into the subnormal range
#    ( $x = 2^{e_{\min} - 1}$ ), it loses $1$ bit of precision so its ULP spacing remains equal to
#    $x_{\text{tiny}} \cdot \varepsilon_{\text{mach}} = 2 x \cdot \varepsilon_{\text{mach}}$:
#    multiplying by $(1 + \varepsilon_{\text{mach}})$ lands strictly halfway to the next subnormal
#    and rounds back to $x$ under round-to-nearest-even. Thus halving $x$ while
#    $\operatorname{fl}((x / 2) \cdot (1 + \varepsilon_{\text{mach}})) \neq x / 2$ stops *exactly*
#    at $x_{\text{tiny}} = 2^{e_{\min}}$ ( $2^{-126}$ and $2^{-1022}$ ).
# 3. **Smallest subnormal** $x_{\text{sub}}$: Continue halving until $\operatorname{fl}(x / 2) = 0$,
#    stopping at $2^{e_{\min} - (p - 1)}$ ( $2^{-149}$ and $2^{-1074}$ ).

# %%
def probe_ieee_format(dtype) -> dict:
    t = np.dtype(dtype).type
    one, two, zero = t(1), t(2), t(0)

    eps = one
    while t(one + t(eps / two)) != one:
        eps = t(eps / two)

    factor = t(one + eps)
    tiny = one
    while t(tiny / two) > zero and t(t(tiny / two) * factor) != t(tiny / two):
        tiny = t(tiny / two)

    sub = tiny
    while t(sub / two) > zero:
        sub = t(sub / two)

    return {"eps": float(eps), "tiny": float(tiny), "smallest_subnormal": float(sub)}


rows_ex3 = []
for dt in (np.float32, np.float64):
    found = probe_ieee_format(dt)
    fi = np.finfo(dt)
    assert found["eps"] == float(fi.eps)
    assert found["tiny"] == float(fi.tiny)
    assert found["smallest_subnormal"] == float(fi.smallest_subnormal)
    rows_ex3.append(
        (
            dt.__name__,
            found["eps"],
            np.log2(found["eps"]),
            found["tiny"],
            found["smallest_subnormal"],
        )
    )

table(
    rows_ex3,
    ["IEEE type", "Machine epsilon", "log2(eps)", "Smallest normal (tiny)", "Smallest subnormal"],
    fmt="%.6e",
)

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - `float32` (`binary32`) exhibits $\varepsilon_{\text{mach}} = 2^{-23} \approx 1.1921 \times 10^{-7}$
#   ( $\sim 7$ decimal digits), smallest normal $2^{-126} \approx 1.1755 \times 10^{-38}$, and
#   $23$ steps of gradual underflow down to $2^{-149} \approx 1.4013 \times 10^{-45}$.
# - `float64` (`binary64`) exhibits $\varepsilon_{\text{mach}} = 2^{-52} \approx 2.2204 \times 10^{-16}$,
#   smallest normal $2^{-1022} \approx 2.2251 \times 10^{-308}$, and $52$ steps of gradual underflow
#   down to $2^{-1074} \approx 4.9407 \times 10^{-324}$ — matching `np.finfo` bit for bit.
