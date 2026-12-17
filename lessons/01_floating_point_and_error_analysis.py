# %% [markdown]
# # 01 · Floating-Point Arithmetic and Error Analysis
#
# Every engineering simulation in this book executes inside finite-word-length binary arithmetic —
# almost always IEEE 754 double precision (`binary64`), which packs a sign, an $11$ bit exponent,
# and a $52$ bit fractional significand into $64$ bits. That representation provides roughly $15$ to
# $17$ decimal digits of precision across dynamic ranges spanning $10^{-308}$ to $10^{308}$, yet
# introduces a tiny rounding perturbation in nearly every elementary operation. Most of the time
# those $10^{-16}$ perturbations remain harmless; occasionally — through subtractive cancellation or
# million-step accumulation — they destroy every significant digit of an answer. This chapter opens
# up the IEEE 754 bit layout, shows how algebraic reformulation and compensated summation eliminate
# avoidable rounding loss, and separates the two concepts that organise all of numerical analysis:
# the **conditioning** of a mathematical problem and the **backward stability** of a numerical
# algorithm.
#
# **Prerequisites:** [Chapter 00](00_python_for_numerical_computing.ipynb), Taylor's theorem with
# remainder, and binary positional notation.
#
# **Estimated time:** 75 min.

# %%
from engnumeric import floating as fl, roots

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Decode IEEE 754 `binary64` numbers bit by bit** into sign, biased exponent, significand,
#    normal versus subnormal regimes, machine epsilon $\varepsilon_{\text{mach}} = 2^{-52}$, unit
#    roundoff $u = 2^{-53}$, and scale-dependent spacing $\operatorname{ulp}(x)$.
# 2. **Identify and eliminate subtractive cancellation** in small-angle kinematics, quadratic
#    characteristic roots, and high-offset sensor variance calculations by algebraic reformulation
#    (half-angle identities, Vieta's root product, and Welford's recurrence).
# 3. **Bound and suppress rounding-error accumulation in long sums** of $N$ terms by comparing
#    naive left-to-right summation ( $O(N u)$ ), recursive pairwise summation ( $O(u \log_2 N)$ ), and
#    Kahan–Babuška–Neumaier compensated summation ( $O(u)$ ).
# 4. **Separate problem ill-conditioning from algorithmic instability** using the relative condition
#    number $\kappa_f(x) = \lvert x f'(x) / f(x)\rvert$, backward error analysis, and Wilkinson's
#    degree $20$ polynomial benchmark.
#
# ### Engineering Context
#
# Three practical failures motivate error analysis in scientific software:
#
# - **High-offset pressure-transducer telemetry:** An absolute piezoelectric transducer mounted on
#   an atmospheric wind tunnel reports $P_i \approx 1.000000 \times 10^5\text{ Pa}$ (or
#   $10^9\text{ Pa}$ in high-pressure hydraulics) with turbulent fluctuations of a few Pascals.
#   Computing turbulent variance via the textbook one-pass formula
#   $(\sum P_i^2 - N \bar{P}^2)/(N - 1)$ subtracts two $18$ digit numbers that agree in their first
#   $16$ digits, returning pure noise or even a negative variance.
# - **Time-marching and finite-volume conservation:** Integrating an explicit ODE over $10^6$ time
#   steps or summing fluxes across $10^6$ finite-volume cells adds millions of small increments to a
#   running state; uncompensated left-to-right addition drifts systematically by six decimal digits.
# - **High-order transfer-function poles:** Control engineers converting a cascade of $20$ real
#   first-order poles $s = 1, 2, \dots, 20$ into expanded polynomial coefficients discover that
#   tiny $10^{-16}$ rounding perturbations in the expanded coefficients displace computed poles far
#   into the complex plane — an intrinsic conditioning barrier rather than a defective root finder.
#
# ## 2. Physical Principles and Mathematical Formulation
#
# ### IEEE 754 Double Precision (`binary64`) and Unit in the Last Place
#
# An IEEE 754 `binary64` word stores $64$ bits partitioned as $1$ sign bit $s \in \{0, 1\}$, an
# $11$ bit unsigned biased exponent $E \in \{0, 1, \dots, 2047\}$, and a $52$ bit fractional
# mantissa $f = \sum_{j=1}^{52} b_j 2^{-j} \in [0, 1 - 2^{-52}]$:
#
# $$
# x = \begin{cases}
# (-1)^s (1 + f) 2^{E - 1023}, & 1 \le E \le 2046 \quad (\text{normal}), \\
# (-1)^s f 2^{-1022}, & E = 0 \quad (\text{zero if } f = 0,\text{ else subnormal}), \\
# \pm\infty \text{ or } \mathrm{NaN}, & E = 2047.
# \end{cases} \tag{1.1}
# $$
#
# Across each octave $[2^e, 2^{e+1})$ with unbiased exponent $e = E - 1023$, the $2^{52}$ normal
# floating-point numbers are equispaced by one **unit in the last place**,
#
# $$
# \operatorname{ulp}(x) = 2^{e - 52}, \qquad \varepsilon_{\text{mach}} = \operatorname{ulp}(1) = 2^{-52} \approx 2.2204 \times 10^{-16}, \qquad u = \frac{\varepsilon_{\text{mach}}}{2} = 2^{-53} \approx 1.1102 \times 10^{-16} \tag{1.2}
# $$
#
# Under IEEE 754 round-to-nearest-even arithmetic, every real $x$ in the normal range rounds to a
# representable float $\operatorname{fl}(x) = x(1 + \delta)$ with relative rounding error
# $\lvert\delta\rvert \le u$, and each elementary operation $\circ \in \{+, -, \times, /\}$ obeys
# the fundamental axiom $\operatorname{fl}(a \circ b) = (a \circ b)(1 + \delta)$ with
# $\lvert\delta\rvert \le u$. Notice from equation (1.2) that at $x = 10^{16} \in [2^{53}, 2^{54})$,
# $\operatorname{ulp}(10^{16}) = 2^{53 - 52} = 2.0$, so $\operatorname{fl}(10^{16} + 1) = 10^{16}$:
# unit increments vanish completely below half an ulp.
#
# ### Subtractive Cancellation and Stable Algebraic Reformulations
#
# Suppose $\hat{a} = a(1 + \delta_a)$ and $\hat{b} = b(1 + \delta_b)$ are previously rounded
# approximations to two nearly equal numbers $a \approx b$. Their exact floating-point difference
# $\hat{a} - \hat{b}$ carries relative error
#
# $$
# \frac{\lvert(\hat{a} - \hat{b}) - (a - b)\rvert}{\lvert a - b\rvert} = \frac{\lvert a\delta_a - b\delta_b\rvert}{\lvert a - b\rvert} \le \frac{\lvert a\rvert + \lvert b\rvert}{\lvert a - b\rvert} \max(\lvert\delta_a\rvert, \lvert\delta_b\rvert) \tag{1.3}
# $$
#
# When $a$ and $b$ agree to $m$ decimal digits, $\lvert a - b\rvert \approx 10^{-m}\lvert a\rvert$,
# amplifying prior rounding errors by $10^m$ and leaving $16 - m$ valid digits. Three canonical
# cures replace the dangerous subtraction algebraically:
#
# 1. **Small-angle curvature** $(1 - \cos x)/x^2$: Near $x = 0$, $\cos x \approx 1 - x^2/2$, so
#    $1 - \operatorname{fl}(\cos x)$ loses all $16$ digits by $x = 10^{-8}$. Applying the half-angle
#    identity avoids subtraction altogether:
#
# $$
# \frac{1 - \cos x}{x^2} = \frac{2\sin^2(x / 2)}{x^2} = \frac{1}{2}\left(\frac{\sin(x / 2)}{x / 2}\right)^2 \tag{1.4}
# $$
#
# 2. **Quadratic roots** $a x^2 + b x + c = 0$ when $b^2 \gg 4 a c$: Computing both roots from
#    $(-b \pm \sqrt{b^2 - 4ac})/(2a)$ cancels $-b$ against $+\operatorname{sign}(b)\sqrt{b^2 - 4ac}$
#    on the smaller root. Instead, form the non-cancelling auxiliary quantity $q$ and recover the
#    smaller root from Vieta's product $x_1 x_2 = c / a$:
#
# $$
# q = -\frac{1}{2}\Bigl(b + \operatorname{sign}(b)\sqrt{b^2 - 4ac}\Bigr), \qquad x_1 = \frac{q}{a}, \qquad x_2 = \frac{c}{q} \tag{1.5}
# $$
#
# 3. **Welford's online sample variance:** Rather than subtracting $N\bar{x}^2$ from $\sum x_i^2$,
#    update the running mean $\mu_k$ and centered sum of squares $M_{2,k}$ incrementally:
#
# $$
# d_k = x_k - \mu_{k-1}, \qquad \mu_k = \mu_{k-1} + \frac{d_k}{k}, \qquad M_{2,k} = M_{2,k-1} + d_k(x_k - \mu_k), \qquad s^2 = \frac{M_{2,N}}{N - 1} \tag{1.6}
# $$
#
# ### Compensated Summation, Problem Conditioning, and Backward Error
#
# Summing $S = \sum_{i=1}^{N} x_i$ from left to right accumulates $N - 1$ roundings bounded by
# $\lvert\hat{S} _ {\text{naive}} - S\rvert \lesssim (N - 1)u \sum \lvert x_i\rvert$. Recursive
# pairwise summation organises the additions into a binary tree of depth $\lceil\log_2 N\rceil$,
# shrinking the error factor from $N u$ to $u \log_2 N$. Kahan's compensated summation (1965)
# captures the low-order bits lost during $t = s + y$ inside a running compensation variable
# $c = (t - s) - y$ and subtracts $c$ on the next step, achieving an $N$ independent bound
# $\lvert\hat{S} _ {\text{Kahan}} - S\rvert \le (2u + O(N u^2))\sum \lvert x_i\rvert$.
#
# Finally, for any differentiable scalar map $y = f(x)$, a relative input perturbation $\delta_x$
# induces a first-order relative output change governed by the **relative condition number**
# $\kappa_f(x)$:
#
# $$
# \frac{f(x(1 + \delta_x)) - f(x)}{f(x)} \approx \left(\frac{x f'(x)}{f(x)}\right)\delta_x \implies \kappa_f(x) = \left\lvert \frac{x f'(x)}{f(x)} \right\rvert \tag{1.7}
# $$
#
# If an algorithm computes $\hat{y} = f(x(1 + \eta))$ — the *exact* solution to a problem whose
# input data were perturbed by a small **relative backward error** $\lvert\eta\rvert = O(u)$ — the
# algorithm is **backward stable**, and its **relative forward error** obeys the master inequality
#
# $$
# \text{relative forward error} = \frac{\lvert\hat{y} - f(x)\rvert}{\lvert f(x)\rvert} \lesssim \kappa_f(x) \times \lvert\eta\rvert \tag{1.8}
# $$
#
# For an approximate root $\hat{r}$ of a degree $n$ polynomial $p(x) = \sum_{k=0}^{n} a_{n-k} x^k$,
# the Oettli–Prager theorem gives the exact minimum componentwise relative coefficient perturbation
# $\eta_{\text{root}}(\hat{r})$ making $\hat{r}$ an exact root, paired with the root condition
# number $\kappa_{\text{root}}(r)$:
#
# $$
# \eta_{\text{root}}(\hat{r}) = \frac{\lvert p(\hat{r})\rvert}{\sum_{k=0}^{n} \lvert a_{n-k}\rvert \lvert\hat{r}\rvert^k}, \qquad \kappa_{\text{root}}(r) = \frac{\sum_{k=0}^{n} \lvert a_{n-k}\rvert \lvert r\rvert^k}{\lvert r\rvert \lvert p'(r)\rvert} \tag{1.9}
# $$
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $s, E, f$ | IEEE 754 sign bit, $11$ bit biased exponent, and $52$ bit fractional significand | $s \in \{0,1\}$, $E \in [0,2047]$, $f \in [0,1)$ |
# | $\varepsilon_{\text{mach}}, u$ | Machine epsilon $2^{-52}$ and unit roundoff $\varepsilon_{\text{mach}}/2 = 2^{-53}$ | Dimensionless (`binary64`) |
# | $\operatorname{ulp}(x)$ | Spacing between $\lvert x\rvert$ and the next representable float away from zero | Same units as $x$ |
# | $c$ | Kahan low-order rounding-error compensation accumulator | Same units as summands $x_i$ |
# | $\kappa_f(x), \kappa_{\text{root}}(r)$ | Relative condition numbers of function evaluation (1.7) and polynomial root (1.9) | Dimensionless, $\ge 0$ |
# | $\eta_{\text{root}}(\hat{r})$ | Relative backward error of approximate polynomial root $\hat{r}$ | Dimensionless, $\ge 0$ |
#
# ### Worked Arithmetic Example
#
# Trace subtractive cancellation and Vieta's cure (1.5) in $4$ significant-digit decimal arithmetic
# on the quadratic $x^2 + 100 x + 0.01 = 0$ (whose exact roots are $x_1 \approx -99.9999000$ and
# $x_2 \approx -1.00000100 \times 10^{-4}$ ):
#
# 1. **Discriminant in** $4$ digit arithmetic: $b^2 = 10000 = 1.000 \times 10^4$ and
#    $4ac = 0.04000$. Rounding $b^2 - 4ac = 9999.96$ to $4$ digits gives $1.000 \times 10^4$, whose
#    square root rounds to $\hat{d} = 100.0$.
# 2. **Naive formula for** $x_2$: $(-b + \hat{d})/(2a) = (-100.0 + 100.0)/2 = 0.000$ — a $100\text{ \%}$
#    relative error ( $0$ accurate digits) caused by cancelling $100.0$ against $100.0$.
# 3. **Stable Vieta formula (1.5):** $q = -\frac{1}{2}(100.0 + 100.0) = -100.0$, giving
#    $x_1 = q / 1 = -100.0$ and $x_2 = c / q = 0.01000 / (-100.0) = -1.000 \times 10^{-4}$ —
#    recovering all $4$ working digits on both roots without increasing hardware precision.

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# Let us implement Kahan's compensated summation, Welford's one-pass variance recurrence (1.6), and
# Vieta's stable quadratic solver (1.5) directly in pure Python/NumPy so every floating-point
# assignment is visible, and verify each against `engnumeric.floating`. Notice in
# `scratch_kahan_sum` that the parentheses in `c = (t - s) - y` are mathematically zero in exact
# real arithmetic yet essential in floating-point arithmetic: `(t - s)` recovers the high-order part
# of `y` that actually entered `t`, so subtracting `y` isolates the dropped low-order tail `-err`.

# %%
import math


def scratch_kahan_sum(values) -> float:
    """Compensated summation carrying each addition's dropped low-order bits into the next step."""
    s = 0.0
    c = 0.0
    for v in values:
        y = float(v) - c
        t = s + y
        c = (t - s) - y
        s = t
    return s


def scratch_welford_variance(values) -> float:
    """One-pass sample variance immune to large DC baseline offsets."""
    mean = 0.0
    m2 = 0.0
    n = 0
    for x in values:
        n += 1
        xf = float(x)
        d = xf - mean
        mean += d / n
        m2 += d * (xf - mean)
    return m2 / (n - 1)


def scratch_quadratic_stable(a: float, b: float, c: float) -> tuple[float, float]:
    """Cancellation-free real roots of a x^2 + b x + c = 0 via Vieta's product."""
    disc = b * b - 4.0 * a * c
    q = -0.5 * (b + math.copysign(math.sqrt(disc), b))
    r1 = q / a
    r2 = c / q
    return (r1, r2) if r1 >= r2 else (r2, r1)


vals_test = [0.1] * 100_000
exact_test = fl.exact_sum(vals_test)
assert scratch_kahan_sum(vals_test) == fl.kahan_sum(vals_test) == exact_test

sensor_offset = 1.0e9 + np.array([4.0, 7.0, 13.0, 16.0])
assert np.isclose(scratch_welford_variance(sensor_offset), 30.0, rtol=1e-14, atol=1e-14)
assert np.isclose(scratch_welford_variance(sensor_offset), fl.sample_variance_welford(sensor_offset), atol=1e-15)

r_hi, r_lo = scratch_quadratic_stable(1.0, 1.0e8, 1.0)
assert (r_hi, r_lo) == fl.quadratic_roots_stable(1.0, 1.0e8, 1.0)
assert np.isclose(r_hi, -1.0e-8, rtol=1e-15)

print(f"100,000 x 0.1: scratch Kahan = {scratch_kahan_sum(vals_test):.16f} (0 ULP from exact {exact_test:.16f})")
print(
    f"Variance of 1e9 + [4, 7, 13, 16] (true 30): naive = {fl.sample_variance_naive(sensor_offset):.4f}, "
    f"scratch Welford = {scratch_welford_variance(sensor_offset):.12f}"
)
print(
    f"Small root of x^2 + 1e8 x + 1 = 0: naive = {fl.quadratic_roots_naive(1.0, 1.0e8, 1.0)[0]:.6e}, "
    f"stable = {r_hi:.16e}"
)

# %% [markdown]
# > **Numerical Watch-Outs:**
# > - **Aggressive compiler flags (`-ffast-math`) break Kahan summation:** Associative
# >   re-ordering rewrites `(t - s) - y` into `(s + y - s) - y = 0`, optimising the compensation
# >   variable `c` out of existence. Never compile compensated arithmetic with unsafe floating-point
# >   reassociation enabled.
# > - **Kahan failure when a summand dwarfs the running sum:** If $\lvert v_k\rvert \gg \lvert s\rvert$,
# >   `(t - s)` drops the bits of `s` rather than `y`. Use Neumaier's branch (`fl.neumaier_sum`),
# >   which tests `abs(s) >= abs(v)` and captures whichever operand is smaller in magnitude.
# > - **Direct equality tests on non-terminating decimals:** Because $1/10 = 0.0001100110011\dots_2$
# >   is periodic in base $2$, `0.1 + 0.2` rounds to $0.3000000000000000444\dots$, sitting $1$ ULP
# >   above `0.3`. Always assert numerical agreement with scale-relative tolerances (`np.isclose`
# >   or ULP bounds) rather than `==` on computed reals.
#
# ## 4. Library Workflow and Publication Visuals
#
# ### IEEE 754 Bit Inspection, ULP Staircase, and Small-Angle Cancellation
#
# We first inspect the binary representation of five representative IEEE 754 values — normal floats,
# the non-terminating decimal `0.1`, a subnormal float `1e-310` below $2^{-1022} \approx 2.225 \times 10^{-308}$,
# and $+\infty$ — and verify `fl.machine_epsilon()` and `fl.ulp(x)`. We then quantify the
# $O(u / x^2)$ cancellation amplification of $(1 - \cos x)/x^2$ against the stable half-angle form
# (1.4) across nine orders of magnitude in $x$.

# %%
bit_rows = []
for val in (1.0, -2.5, 0.1, 1.0e-310, float("inf")):
    d = fl.decompose(val)
    bit_rows.append((repr(val), d["kind"], d["exponent"], d["bits"][:26] + "...", d["exact"][:30]))

eps_m = fl.machine_epsilon()
u_round = fl.unit_roundoff()
assert eps_m == 2.0**-52 and u_round == 2.0**-53
assert fl.ulp(1.0) == 2.0**-52 and fl.ulp(1.0e16) == 2.0
assert 1.0e16 + 1.0 == 1.0e16
assert fl.ulp_distance(0.1 + 0.2, 0.3) == 1

print(f"machine_epsilon = {eps_m:.4e} (2^-52), unit_roundoff u = {u_round:.4e} (2^-53)")
print(f"ulp(1) = {fl.ulp(1.0):.3e}, ulp(1e6) = {fl.ulp(1.0e6):.3e}, ulp(1e16) = {fl.ulp(1.0e16):.1f}\n")
table(bit_rows, ["Value", "Class", "Unbiased exp", "Sign|Exp|Fraction prefix", "Exact stored value (truncated)"])

x_ang = np.logspace(-1, -9, 17)
f_cos_naive = (1.0 - np.cos(x_ang)) / (x_ang**2)
f_cos_stable = 2.0 * (np.sin(0.5 * x_ang) ** 2) / (x_ang**2)
# Exact 5-term Maclaurin reference: 1/2 - x^2/24 + x^4/720 - x^6/40320 + x^8/3628800 (truncation < 1e-18 for x <= 0.1)
f_cos_exact = 0.5 - (x_ang**2) / 24.0 + (x_ang**4) / 720.0 - (x_ang**6) / 40320.0 + (x_ang**8) / 3628800.0

err_cos_naive = np.maximum(np.abs(f_cos_naive - f_cos_exact) / f_cos_exact, 1e-17)
err_cos_stable = np.maximum(np.abs(f_cos_stable - f_cos_exact) / f_cos_exact, 1e-17)

assert f_cos_naive[-1] == 0.0
assert np.max(err_cos_stable) < 1e-15

# %% [markdown]
# #### How to Read the IEEE 754 Bit-Decomposition Table
#
# - **`1.0` and `-2.5` (`normal`):** `1.0` has sign `0`, unbiased exponent `0` (biased bits
#   `01111111111` $= 1023$ ), and an all-zero fraction because the leading `1.` bit is implicit.
#   `-2.5` $= -1.25 \times 2^1$ sets sign `1`, exponent `1`, and fraction bit $2^{-2}$.
# - **`0.1` (`normal`, periodic fraction):** Its fraction repeats `1001` endlessly and rounds to the
#   nearest $53$ bit dyadic rational $3602879701896397 / 2^{55} \approx 0.10000000000000000555$.
# - **`1e-310` (`subnormal`):** Biased exponent bits are all zero (`exponent = -1022`) and the
#   implicit leading `1.` bit drops to `0.`, trading precision bits for gradual underflow down to
#   $2^{-1074} \approx 4.94 \times 10^{-324}$.

# %%
fig, axes = figure(1, 2)

# Panel (a): Stair-step growth of ULP spacing across binary64 magnitudes
x_ulp = np.logspace(-6, 17, 600)
y_ulp = np.array([fl.ulp(float(xv)) for xv in x_ulp])
axes[0].loglog(x_ulp, y_ulp, "-", color=COLORS["cobalt"], lw=1.6, label="$\\mathrm{ulp}(x) = 2^{\\lfloor\\log_2 x\\rfloor - 52}$")
axes[0].loglog(x_ulp, 2.0 * u_round * x_ulp, "--", color=COLORS["crimson"], lw=1.1, label="Upper envelope $2u x$")
axes[0].loglog(x_ulp, u_round * x_ulp, ":", color=COLORS["muted"], lw=1.1, label="Lower envelope $u x$")
axes[0].set_xlabel("Magnitude $|x|$ (-)")
axes[0].set_ylabel("Unit in the last place $\\mathrm{ulp}(x)$ (-)")
axes[0].set_xlim(1e-6, 1e17)
axes[0].set_ylim(1e-23, 100.0)
axes[0].legend(loc="upper left", fontsize=7.5)
panel_label(axes[0], "(a)", "Scale-dependent binary64 ULP spacing")

# Panel (b): Subtractive cancellation in (1 - cos x)/x^2 vs half-angle reformulation
axes[1].loglog(x_ang, err_cos_naive, "o-", color=COLORS["crimson"], ms=4.2, label="Naive $(1 - \\cos x)/x^2$")
axes[1].loglog(x_ang, err_cos_stable, "s-", color=COLORS["cobalt"], ms=4.2, label="Stable $2\\sin^2(x/2)/x^2$")
slope_triangle(axes[1], 3.5e-6, 4.0e-5, -2.0, width_decades=0.8, label="slope $-2$", above=True, color=COLORS["crimson"])
axes[1].set_xlabel("Angle $x$ (rad)")
axes[1].set_ylabel("Relative error $|\\hat{f}(x) - f(x)| / |f(x)|$ (-)")
axes[1].set_xlim(5e-10, 0.2)
axes[1].set_ylim(5e-18, 5.0)
axes[1].legend(loc="lower left", fontsize=7.5)
panel_label(axes[1], "(b)", "Cancellation vs half-angle identity")

show_figure(fig, "ch01_ulp_and_cancellation")

# %% [markdown]
# **Figure 1.1.** (a) Staircase scaling of IEEE 754 `binary64` ULP spacing across binary decades $2^e$. (b) Catastrophic subtractive cancellation in $(1 - \cos x)/x^2$ as $x \to 0$ versus the subtraction-free half-angle identity $2\sin^2(x/2)/x^2$.
#
# ### Million-Term Summation Accumulation and Wilkinson's Polynomial Conditioning
#
# Next we examine error accumulation across $N = 10^1, 10^2, \dots, 10^6$ additions of $0.1$ using
# `naive_sum`, `pairwise_sum`, `kahan_sum`, and `neumaier_sum`, comparing against `fl.exact_sum`.
# Finally, we test conditioning versus backward stability on elementary functions and on
# Wilkinson's degree $20$ polynomial $W_{20}(x) = \prod_{j=1}^{20}(x - j)$, whose simple roots
# $r_j = j$ carry condition numbers reaching $5.40 \times 10^{13}$ at $r_{14} = 14$ and
# $5.03 \times 10^{13}$ at $r_{15} = 15$.

# %%
ns_sum = [10**k for k in range(1, 7)]
err_sum_naive, err_sum_pair, err_sum_kahan = [], [], []
for n_cur in ns_sum:
    seq_cur = [0.1] * n_cur
    # Exact sum in binary64 of n_cur copies of fl(0.1) via Fraction(fl(0.1)) * n_cur
    ex_cur = float(fl.exact_value(0.1) * n_cur)
    err_sum_naive.append(max(fl.relative_error(fl.naive_sum(seq_cur), ex_cur), 1e-17))
    err_sum_pair.append(max(fl.relative_error(fl.pairwise_sum(seq_cur), ex_cur), 1e-17))
    err_sum_kahan.append(max(fl.relative_error(fl.kahan_sum(seq_cur), ex_cur), 1e-17))

vals_1m = [0.1] * 1_000_000
exact_1m = float(fl.exact_value(0.1) * 1_000_000)
s_naive_1m = fl.naive_sum(vals_1m)
s_pair_1m = fl.pairwise_sum(vals_1m)
s_kahan_1m = fl.kahan_sum(vals_1m)
s_neum_1m = fl.neumaier_sum(vals_1m)

assert fl.ulp_distance(s_kahan_1m, exact_1m) == 0
assert fl.ulp_distance(s_neum_1m, exact_1m) == 0
assert fl.ulp_distance(s_pair_1m, exact_1m) <= 2
assert fl.ulp_distance(s_naive_1m, exact_1m) > 80_000

sum_rows = [
    ("Naive left-to-right", s_naive_1m, abs(s_naive_1m - exact_1m), fl.ulp_distance(s_naive_1m, exact_1m)),
    ("Recursive pairwise", s_pair_1m, abs(s_pair_1m - exact_1m), fl.ulp_distance(s_pair_1m, exact_1m)),
    ("Kahan compensated", s_kahan_1m, abs(s_kahan_1m - exact_1m), fl.ulp_distance(s_kahan_1m, exact_1m)),
    ("Neumaier compensated", s_neum_1m, abs(s_neum_1m - exact_1m), fl.ulp_distance(s_neum_1m, exact_1m)),
]
print("Summing 1,000,000 copies of fl(0.1):")
table(sum_rows, ["Summation algorithm", "Computed sum", "Absolute error", "ULP distance"], fmt="%.10f")

cond_rows = [
    ("log(x) at x = 1.0001", fl.condition_number(np.log, 1.0001, df=lambda x: 1.0 / x)),
    ("exp(x) at x = 50", fl.condition_number(np.exp, 50.0, df=np.exp)),
    ("sqrt(x) at x = 7", fl.condition_number(np.sqrt, 7.0, df=lambda x: 0.5 / np.sqrt(x))),
    ("tan(x) at x = 1.5707", fl.condition_number(np.tan, 1.5707, df=lambda x: 1.0 / np.cos(x) ** 2)),
]
print("\nRelative condition numbers |x f'(x) / f(x)| of elementary functions:")
table(cond_rows, ["Function and evaluation point", "Condition number kappa_f"], fmt="%.4g")

W20 = roots.wilkinson_polynomial(20)
r_w20 = np.sort(roots.polynomial_roots(W20).real)
true_r = np.arange(1.0, 21.0)
rel_fwd_w20 = np.abs(r_w20 - true_r) / true_r
bwd_w20 = np.array([fl.backward_error_root(W20, ri) for ri in r_w20])
cond_w20 = np.array([roots.root_condition_number(W20, rj) for rj in true_r])

assert np.max(bwd_w20) < 1e-14
assert np.max(cond_w20) > 1e13
assert np.all(rel_fwd_w20 <= 5.0 * cond_w20 * np.maximum(bwd_w20, u_round))

print(
    f"\nWilkinson W_20: max relative forward error = {np.max(rel_fwd_w20):.2e}, "
    f"max backward error = {np.max(bwd_w20):.2e}, kappa(r=15) = {cond_w20[14]:.2e}"
)

# %% [markdown]
# #### How to Read the Summation and Conditioning Tables
#
# - **Summation table (`1,000,000` copies of `fl(0.1)`):** Naive summation drifts to
#   `100000.0000013329` — $91{,}595$ ULPs away from the exact rational sum of those million
#   doubles — losing five to six significant digits. Recursive pairwise, Kahan, and Neumaier
#   summation all achieve `0` ULP error (exact nearest-float rounding).
# - **Conditioning table:** `sqrt(x)` is uniformly well conditioned ( $\kappa = 0.5$ everywhere),
#   whereas `log(x)` near $x = 1$ ( $\kappa \approx 10^4$ ) and `tan(x)` near $\pi/2$
#   ( $\kappa \approx 1.6 \times 10^4$ ) amplify input rounding errors four orders of magnitude
#   regardless of how accurately $\ln$ or $\tan$ is implemented internally.

# %%
fig, axes = figure(1, 2)

# Panel (a): Relative summation error vs number of terms N
axes[0].loglog(ns_sum, err_sum_naive, "o-", color=COLORS["crimson"], ms=4.5, label="Naive left-to-right ($O(N u)$)")
axes[0].loglog(ns_sum, err_sum_pair, "s-", color=COLORS["cerulean"], ms=4.5, label="Pairwise ($O(u \\log_2 N)$)")
axes[0].loglog(ns_sum, err_sum_kahan, "^-", color=COLORS["cobalt"], ms=4.8, label="Kahan compensated ($O(u)$)")
slope_triangle(axes[0], 1e3, 2e-13, 1.0, width_decades=0.8, label="slope $1$", above=True, color=COLORS["crimson"])
axes[0].set_xlabel("Number of summands $N$ (-)")
axes[0].set_ylabel("Relative summation error (-)")
axes[0].set_xlim(6.0, 2e6)
axes[0].set_ylim(5e-18, 1e-6)
axes[0].legend(loc="upper left", fontsize=7.4)
panel_label(axes[0], "(a)", "Accumulated rounding error in sums")

# Panel (b): Wilkinson W_20 root conditioning, forward error, and backward error
axes[1].semilogy(true_r, cond_w20 * u_round, "--", color=COLORS["muted"], lw=1.4, label="Bound $\\kappa(r_j) \\cdot u$")
axes[1].semilogy(true_r, np.maximum(rel_fwd_w20, 1e-17), "o-", color=COLORS["crimson"], ms=4.2, label="Relative forward error")
axes[1].semilogy(true_r, np.maximum(bwd_w20, 1e-17), "s-", color=COLORS["cobalt"], ms=4.2, label="Oettli-Prager backward error")
axes[1].set_xlabel("True root index $r_j = j$ (-)")
axes[1].set_ylabel("Dimensionless error or bound (-)")
axes[1].set_xlim(0.5, 20.5)
axes[1].set_ylim(3e-18, 1.0)
axes[1].legend(loc="lower right", bbox_to_anchor=(0.98, 0.14), fontsize=7.3)
panel_label(axes[1], "(b)", "Wilkinson $W_{20}$ root errors")

show_figure(fig, "ch01_summation_and_wilkinson")

# %% [markdown]
# **Figure 1.2.** (a) Accumulated rounding error when summing $10^6$ terms by naive left-to-right, pairwise, and Kahan compensated summation against exact rational arithmetic. (b) Relative forward error, Oettli–Prager backward error, and condition-number bound $\kappa(r_j)\cdot u$ across the roots of Wilkinson's degree-20 polynomial $W_{20}(x)$ in `binary64` arithmetic.
#
# ### How to Read Figures 1.1 and 1.2
#
# - **Figure 1.1(a) — Binary64 ULP staircase:** $\operatorname{ulp}(x)$ stays constant across each
#   dyadic octave $[2^e, 2^{e+1})$ and jumps by a factor of $2$ at every power of two, remaining
#   tightly bracketed between $u \lvert x\rvert$ and $2u \lvert x\rvert$.
# - **Figure 1.1(b) — Catastrophic cancellation on** $(1 - \cos x)/x^2$: As $x$ shrinks from $10^{-1}$
#   to $10^{-8}$, the naive formula's relative error grows along slope $-2$ as $O(u / x^2)$ until
#   $\operatorname{fl}(\cos x) = 1.0$ hits $100\text{ \%}$ relative error at $x = 10^{-8}$. The
#   half-angle formula $2\sin^2(x/2)/x^2$ (cobalt squares) remains flat at machine precision
#   ( $\sim 10^{-16}$ ) across the entire domain.
# - **Figure 1.2(a) — Summation scaling with** $N$: Naive summation grows proportionally to $N$
#   (slope $+1$ on log-log axes), losing roughly one decimal digit per decade of $N$, while
#   pairwise and Kahan summation remain near the $10^{-16}$ rounding floor even at $N = 10^6$.
# - **Figure 1.2(b) — Wilkinson's polynomial** $W_{20}$: The cobalt backward-error curve sits flat at
#   $\sim 10^{-16}$ across all $20$ roots — proving that Laguerre-plus-Newton polishing is
#   **backward stable**. Yet the crimson forward-error arch rises twelve orders of magnitude between
#   $r_1 = 1$ and $r_{15} = 15$, tracking the dashed theoretical ceiling $\kappa(r_j) \cdot u$
#   faithfully as predicted by equation (1.8).
#
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Practical Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical / Mathematical Cause | Observed Symptom | Preventive Action / Diagnostic Check |
# | :--- | :--- | :--- | :--- |
# | **Small-difference cancellation** | Subtracting $1 - \cos x$, $\sqrt{1 + \varepsilon} - 1$, or $-b + \sqrt{b^2 - 4ac}$ | Loss of up to $16$ digits; abrupt jump to `0.0` at tiny perturbations | Apply trigonometric half-angles, conjugate rationalisation, `np.expm1` / `np.log1p`, or Vieta's root product |
# | **Negative or noisy sample variance** | Textbook formula $\sum x_i^2 - N\bar{x}^2$ on high-DC sensor signals | Computed variance jitters wildly or becomes negative when $\bar{x} / s \gtrsim 10^8$ | Use Welford's recurrence (`fl.sample_variance_welford`) or shift by the first sample $x_1$ |
# | **Secular drift in million-step integration** | Naive `state += dt * rhs` over $N \ge 10^6$ small steps | Mass, energy, or phase drifts by $O(N u) \sim 10^{-10}$ | Accumulate time increments with Kahan compensation (`fl.kahan_sum`) |
# | **Blaming solver for ill-conditioned problem** | Expanded polynomial roots or near-singular design matrices ( $\kappa \gg 10^{12}$ ) | Large forward error despite $\eta \approx 10^{-16}$ backward residual | Measure backward error (1.9) and $\kappa$ separately; reformulate the physical parametrisation (e.g., factored poles or orthogonal polynomials) |
#
# ### Key Takeaways
#
# - **Relative spacing in `binary64` is uniform; absolute spacing is not:** Every normal octave
#   holds $2^{52}$ floats spaced by $\operatorname{ulp}(x) \in [u\lvert x\rvert, 2u\lvert x\rvert]$
#   with $u = 2^{-53} \approx 1.11 \times 10^{-16}$.
# - **Subtraction does not create error; it amplifies existing error:** Algebraic reformulation
#   eliminates cancellation without resorting to quadruple or arbitrary-precision software floats.
# - **Compensated summation breaks the** $O(N u)$ barrier: Kahan and Neumaier summation carry each
#   step's rounding residual forward, keeping million-term sums accurate to $O(u)$.
# - **Forward error** $\lesssim$ Condition number $\times$ Backward error: A backward-stable
#   algorithm delivers the exact answer to a $10^{-16}$ nearby input; if $\kappa \sim 10^{13}$, only
#   better problem formulation or higher-precision input data can restore the lost $13$ digits.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: Why does evaluating 1e16 + 1.0 + 1.0 in Python return 1e16, whereas 1.0 + 1.0 + 1e16 returns 10000000000000002.0?</strong></summary>
#
# Floating-point addition is not associative. Because $10^{16} \in [2^{53}, 2^{54})$, its spacing is
# $\operatorname{ulp}(10^{16}) = 2.0$. Adding `1.0` directly to `1e16` lands halfway between
# $10^{16}$ and $10^{16} + 2$, and round-to-nearest-even rounds back to the even significand
# $10^{16}$ twice in a row. Conversely, `(1.0 + 1.0)` first forms `2.0` exactly, and
# `2.0 + 1e16` equals one full ULP step above $10^{16}$, which is exactly representable.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: How can you tell whether an inaccurate numerical root r̂ of p(x) = 0 is caused by an unstable root-finding algorithm or an ill-conditioned polynomial?</strong></summary>
#
# Compute the Oettli–Prager relative backward error
# $\eta(\hat{r}) = \lvert p(\hat{r})\rvert / \sum \lvert a_{n-k}\rvert \lvert\hat{r}\rvert^k$. If
# $\eta(\hat{r}) \gg u \approx 10^{-16}$, the algorithm stopped prematurely or is numerically
# unstable (polishing on the original polynomial is required). If $\eta(\hat{r}) \sim 10^{-16}$ yet
# the forward error is large, the algorithm is backward stable and the polynomial root itself has a
# large condition number $\kappa_{\text{root}}(r)$.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: What is the stable reformulation of sqrt(1 + x) - 1 for tiny x near 1e-12, and how many digits does the naive expression lose?</strong></summary>
#
# At $x = 10^{-12}$, $\sqrt{1 + x} \approx 1 + 5 \times 10^{-13}$ agrees with $1$ in its first $12$
# digits, so naive subtraction loses $12$ of $16$ double-precision digits. Multiplying numerator and
# denominator by the conjugate $\sqrt{1 + x} + 1$ yields the subtraction-free identity
# $\sqrt{1 + x} - 1 = x / (\sqrt{1 + x} + 1)$, which retains all $16$ significant digits down to
# machine underflow.
# </details>
#
# ## 6. Exercises and References
#
# Complete worked solutions with verification assertions and diagnostic plots are available in
# [Worked Solutions](../solutions/01_solutions.ipynb).
#
# 1. **[Verify] Cancellation in** $(e^x - 1)/x$ and Higham's self-cancelling logarithm trick:
#    Evaluate $f(x) = (e^x - 1)/x$ at $x = 10^{-k}$ for $k = 1, 2, \dots, 15$ using (i) the naive
#    formula `(np.exp(x) - 1) / x`, (ii) `np.expm1(x) / x`, and (iii) Higham's formula
#    `(y - 1) / np.log(y)` with `y = np.exp(x)` (returning `1.0` if `y == 1.0`). Compare against a
#    high-precision `Decimal` (or full Maclaurin-series) reference, plot the relative errors on log-log axes, and
#    explain algebraically why `(y - 1) / np.log(y)` achieves full $15$ digit accuracy even though
#    `y = fl(exp(x))` has already lost $k$ digits of $x$.
# 2. **[Diagnose] Ill-conditioned problem versus unstable formula**: $x - \sin x$ and $1/(1 - x)$:
#    Derive and compute the relative condition numbers $\kappa_f(x)$ of $f(x) = x - \sin x$ as
#    $x \to 0$ and $\kappa_g(x)$ of $g(x) = 1 / (1 - x)$ as $x \to 1$. Show that naive evaluation
#    of $x - \sin x$ loses $8$ digits near $x = 10^{-4}$ despite $\kappa_f(x) \approx 3$ (and fix it
#    with a Taylor series), whereas *every* double-precision algorithm taking $\hat{x} = \operatorname{fl}(x)$
#    as input must lose $8$ digits on $1 / (1 - x)$ at $x = 1 - 10^{-8}$.
# 3. **[Extend] Hardware parameter discovery for `float32` and `float64` by binary halving:**
#    Without calling `np.finfo` inside your algorithm, write a function `probe_ieee_format(dtype)`
#    that discovers (i) machine epsilon $\varepsilon_{\text{mach}}$, (ii) the smallest positive
#    normal number `tiny` (detecting where gradual underflow begins via loss of exact doubling or
#    ulp ratio change), and (iii) the smallest positive subnormal number for both `np.float32` and
#    `np.float64`. Assert exact equality against `np.finfo(dtype)`.
#
# ### References
#
# - Goldberg, D. (1991). What every computer scientist should know about floating-point arithmetic.
#   *ACM Computing Surveys*, 23(1), 5–48.
# - Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms* (2nd ed., Chs. 1–5).
#   SIAM.
# - Kahan, W. (1965). Further remarks on reducing truncation errors. *Communications of the ACM*,
#   8(1), 40.
# - Wilkinson, J. H. (1963). *Rounding Errors in Algebraic Processes* (Ch. 2). Prentice-Hall.
