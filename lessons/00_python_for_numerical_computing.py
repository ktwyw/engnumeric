# %% [markdown]
# # 00 · Python for Numerical Computing
#
# Numerical methods in engineering translate continuous physical conservation laws into finite
# sequences of arithmetic operations that can be inspected, executed, and falsified. Every algorithm
# studied in this book is implemented transparently from scratch in `engnumeric` using NumPy array
# primitives and held to three quantitative standards: agreement with exact analytical solutions
# where closed forms exist, agreement with independent reference solvers in SciPy, and an
# empirically measured order of convergence matching asymptotic theory. This opening chapter
# establishes our computational workbench: vectorised array evaluation, asymptotic flop counting,
# solver `Result` histories, observed convergence-order diagnostics, reproducible random streams,
# and physics-backed engineering datasets.
#
# **Prerequisites:** Elementary calculus (Taylor's theorem, Riemann sums), linear algebra
# fundamentals (matrix-vector multiplication), and basic Python syntax.
#
# **Estimated time:** 60 min.

# %%
import scipy.integrate
import scipy.optimize
import scipy.special
from engnumeric import datasets, floating, quadrature, roots

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Replace explicit Python loops with vectorised NumPy array expressions and broadcasting**,
#    and estimate algorithm cost independently of hardware clock speed using leading-order
#    floating-point operation (flop) counts.
# 2. **Extract and diagnose iterative solver `Result` histories**, distinguishing linear
#    convergence from superlinear and quadratic convergence on semi-logarithmic error plots.
# 3. **Derive and compute the observed order of convergence** $p_k$ from three successive iterate
#    errors or three successive grid refinements to detect derivative or discretisation bugs
#    automatically.
# 4. **Verify numerical implementations reproducibly** using the three-way verification triad
#    (from-scratch solver, SciPy reference, and closed-form analytical truth), seeded random
#    number generators, and documented engineering benchmark datasets.
#
# ### Engineering Context
#
# Consider two recurring tasks in thermal and structural analysis:
#
# - **Multi-load structural simulation:** A finite-element truss or thermal network produces a
#   dense or banded $n \times n$ linear system $\mathbf{A}\mathbf{x} = \mathbf{b}$. Factoring
#   $\mathbf{A} = \mathbf{P}^{\mathsf{T}}\mathbf{L}\mathbf{U}$ requires roughly $\frac{2}{3}n^3$
#   floating-point operations, whereas solving for each new wind, thermal, or live load vector
#   $\mathbf{b}^{(m)}$ via triangular substitution costs only $2n^2$ flops. Understanding
#   asymptotic operation counts explains why production solvers factor once and reuse factors across
#   hundreds of load cases.
# - **Sensor telemetry with physical faults:** Real laboratory logs rarely arrive clean. In our
#   bundled aluminium cooling-fin experiment (`fin_temperatures.csv`, analysed end-to-end in
#   Chapter 17), eleven thermocouples record steady axial temperatures, including one channel
#   inadvertently logged in Kelvin and one open-circuit channel reading `-999`. Reproducible
#   numerical pipelines inspect data provenance and validate solver convergence before fitting
#   physical transport parameters.
#
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Vectorised Array Operations and Asymptotic Flop Counts
#
# Let $f : [a, b] \to \mathbb{R}$ be sampled on $N + 1$ equispaced grid nodes
# $x_j = a + j h$ with spacing $h = (b - a) / N$ for $j = 0, 1, \dots, N$. Evaluating a damped
# oscillatory response such as $y_j = e^{-x_j}\sin(10 x_j)$ in a Python `for` loop incurs
# dynamic type-dispatch overhead on every index $j$. Expressing the calculation over contiguous
# double-precision arrays delegates the loop to compiled C/Fortran vector kernels while preserving
# one-to-one mathematical readability. Its exact spatial average over $[0, 1]$ follows from
# integration by parts:
#
# $$
# \bar{y}_{\text{exact}} = \int_{0}^{1} e^{-x}\sin(10x) dx = \frac{10 - e^{-1}\bigl(10\cos 10 + \sin 10\bigr)}{101} \tag{0.1}
# $$
#
# To compare algorithms independently of processor clock rate or compiler flags, we count dominant
# floating-point arithmetic operations (additions, subtractions, multiplications, and divisions) as
# problem size $n \to \infty$. Gaussian elimination on an $n \times n$ matrix eliminates column $k$
# across $(n - k)$ rows of length $(n - k)$, accumulating
#
# $$
# W_{\text{LU}}(n) = 2 \sum_{k=1}^{n-1} (n - k)^2 = \frac{2}{3}n^3 - n^2 + \frac{1}{3}n \sim \frac{2}{3}n^3 \text{ flops}, \qquad W_{\text{tri}}(n) = 2n^2 \text{ flops} \tag{0.2}
# $$
#
# where $W_{\text{tri}}(n)$ accounts for one unit-lower-triangular forward solve ( $n^2$ flops )
# plus one upper-triangular back-substitution ( $n^2$ flops ).
#
# ### Convergence of Iterative Sequences and Observed Order
#
# Suppose an iterative solver generates scalar or vector iterates $x_0, x_1, x_2, \dots$
# converging to an exact solution $x^{\ast}$, with error $e_k = \lvert x_k - x^{\ast} \rvert > 0$.
# The iteration has **order of convergence** $p \ge 1$ with asymptotic error constant $C > 0$ if
#
# $$
# e_{k+1} \approx C e_k^p \qquad (k \to \infty) \tag{0.3}
# $$
#
# When $p = 1$ and $0 < C < 1$, convergence is **linear**: taking logarithms yields
# $\ln e_k \approx \ln e_0 + k \ln C$, a straight line of slope $\ln C < 0$ on semi-logarithmic
# axes (iteration $k$ horizontal, $\log_{10} e_k$ vertical) that gains roughly $-\log_{10} C$
# decimal digits per step. When $p > 1$, convergence is **superlinear** (for instance, the secant
# method with $p = (1 + \sqrt{5})/2 \approx 1.618$, or **quadratic** for Newton's method with
# $p = 2$, where the number of accurate digits roughly doubles every step).
#
# Because $C$ is generally unknown, taking ratios of equation (0.3) across two consecutive steps
# eliminates $C$:
#
# $$
# \frac{e_{k+1}}{e_k} \approx \left(\frac{e_k}{e_{k-1}}\right)^p \implies p_k = \frac{\ln(e_{k+1} / e_k)}{\ln(e_k / e_{k-1})} \tag{0.4}
# $$
#
# Similarly, when a continuum discretisation with mesh spacing $h$ satisfies
# $E(h) = \lvert I(h) - I_{\text{exact}} \rvert \approx C h^q$, halving the step to $h / 2$ yields
# the grid-convergence order estimator
#
# $$
# q_h = \log_2 \left(\frac{E(h)}{E(h / 2)}\right) \tag{0.5}
# $$
#
# Measuring $p_k$ and $q_h$ provides a stringent diagnostic test: if a coded Newton solver returns
# $p_k \approx 1.0$ instead of $2.0$ near a simple root, its Jacobian or derivative formula
# contains an algebraic error.
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $x_j, h, N$ | Grid node $a + j h$, mesh spacing $(b - a)/N$, and subinterval count | Physical coordinate units; integer $N \ge 1$ |
# | $n$ | Matrix dimension (number of linear unknowns) | Positive integer |
# | $W_{\text{LU}}, W_{\text{tri}}$ | Leading floating-point operation counts for LU factorisation and triangular solve | Flops (dimensionless operation count) |
# | $x_k, x^{\ast}, e_k$ | Iterate at step $k$, exact root, and absolute error $\lvert x_k - x^{\ast} \rvert$ | State variable units |
# | $p, C$ | Asymptotic convergence order and asymptotic error constant in $e_{k+1} \approx C e_k^p$ | Dimensionless $p \ge 1$; $[x]^{1-p}$ |
# | $p_k, q_h$ | Empirical iterate order estimator (0.4) and mesh-refinement order estimator (0.5) | Dimensionless |
#
# ### Worked Arithmetic Example
#
# Verify the three-iterate order formula (0.4) by hand on three successive errors from a
# quadratically convergent Newton sequence with $C = 0.5$:
#
# 1. **Successive errors:** Start from $e_1 = 10^{-1}$. Equation (0.3) with $p = 2$ and $C = 0.5$
#    gives $e_2 = 0.5 \times (10^{-1})^2 = 5 \times 10^{-3}$ and
#    $e_3 = 0.5 \times (5 \times 10^{-3})^2 = 1.25 \times 10^{-5}$.
# 2. **Consecutive error ratios:**
#    $e_2 / e_1 = (5 \times 10^{-3}) / 10^{-1} = 0.05$ and
#    $e_3 / e_2 = (1.25 \times 10^{-5}) / (5 \times 10^{-3}) = 0.0025 = (0.05)^2$.
# 3. **Observed order:** Substituting into equation (0.4) eliminates $C = 0.5$ identically:
#    $p_2 = \ln(0.0025) / \ln(0.05) = \ln(0.05^2) / \ln(0.05) = 2\ln(0.05) / \ln(0.05) = 2.000$.
#    Conversely, for a linearly convergent scheme with $e_1 = 10^{-2}$, $e_2 = 5 \times 10^{-3}$,
#    and $e_3 = 2.5 \times 10^{-3}$, both consecutive ratios equal $e_2 / e_1 = e_3 / e_2 = 0.5$,
#    so $p_2 = \ln(0.5) / \ln(0.5) = 1.000$, recovering $p = 1$ immediately.

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# Two diagnostic kernels underpin almost every verification table in this textbook:
#
# 1. **Three-point observed order (`scratch_observed_order`):** Given an error history
#    $\mathbf{e} = [e_0, e_1, \dots, e_{m-1}]$, filter strictly positive entries (once an iterate
#    hits machine precision and rounds to $e_m = 0$, logarithms become undefined) and vectorise
#    $\ln(e_{k+1}/e_k) / \ln(e_k/e_{k-1})$ across interior indices $k = 1, \dots, m - 2$.
# 2. **Vectorised composite trapezoid rule (`scratch_composite_trapezoid`):** Sample $f$ once on
#    all $N + 1$ nodes $\mathbf{x} = \operatorname{linspace}(a, b, N + 1)$ and weight interior
#    values by $1$ and endpoints by $1/2$:
#    $I_N = h \bigl(\frac{1}{2}y_0 + \sum_{j=1}^{N-1} y_j + \frac{1}{2}y_N\bigr)$.
#
# Below we implement both in pure NumPy and verify them against `engnumeric.floating` and
# `engnumeric.quadrature` on Wallis's cubic $f(x) = x^3 - 2x - 5$ (Newton, 1669) and the damped
# sinusoid (0.1).

# %%
def scratch_observed_order(errors) -> np.ndarray:
    """Estimate convergence order p_k = ln(e_{k+1}/e_k) / ln(e_k/e_{k-1}) from positive errors."""
    e = np.abs(np.asarray(errors, dtype=float))
    e = e[e > 0.0]
    if e.size < 3:
        return np.array([], dtype=float)
    return np.log(e[2:] / e[1:-1]) / np.log(e[1:-1] / e[:-2])


def scratch_composite_trapezoid(f, a: float, b: float, n: int) -> float:
    """Vectorised composite trapezoid rule on n uniform subintervals."""
    x = np.linspace(a, b, n + 1)
    y = np.asarray(f(x), dtype=float)
    h = (b - a) / n
    return float(h * (0.5 * y[0] + np.sum(y[1:-1]) + 0.5 * y[-1]))


f_wallis = lambda x: x**3 - 2.0 * x - 5.0  # noqa: E731
df_wallis = lambda x: 3.0 * x**2 - 2.0  # noqa: E731
root_wallis = scipy.optimize.brentq(f_wallis, 2.0, 3.0, xtol=1e-15)

res_newton = roots.newton(f_wallis, df_wallis, 3.0)
err_newton = [abs(xk - root_wallis) for xk in res_newton.history if abs(xk - root_wallis) > 1e-15]
p_scratch = scratch_observed_order(err_newton)
p_lib = floating.observed_order(err_newton)

damped_sin = lambda x: np.exp(-x) * np.sin(10.0 * x)  # noqa: E731
trap_scratch = scratch_composite_trapezoid(damped_sin, 0.0, 1.0, 1000)
trap_lib = quadrature.composite(damped_sin, 0.0, 1.0, 1000, rule="trapezoid")

assert np.allclose(p_scratch, p_lib, rtol=1e-13, atol=1e-13)
assert np.isclose(p_scratch[-1], 2.0, atol=0.03)
assert np.isclose(trap_scratch, trap_lib, rtol=1e-14, atol=1e-15)

print(f"Wallis root: {res_newton.x:.15f} in {res_newton.iterations} Newton steps")
print("Newton observed orders (scratch vs engnumeric):", np.round(p_scratch, 4), np.round(p_lib, 4))
print(f"Composite trapezoid (n=1000): scratch = {trap_scratch:.12f}, engnumeric = {trap_lib:.12f}")

# %% [markdown]
# > **Numerical Watch-Outs:**
# > - **Roundoff contamination in the tail of `observed_order`:** Once iterate errors approach
# >   machine precision ( $e_k \lesssim 10^{-15}$ in IEEE 754 double precision ), rounding noise
# >   dominates $e_{k+1}$, causing equation (0.4) to swing wildly or divide by zero when two
# >   consecutive iterates coincide. Always truncate error sequences above $10^{-14}\max(1, \lvert x^{\ast}\rvert)$
# >   before estimating asymptotic order.
# > - **Non-monotone midpoint errors in bisection:** Bisection halves the *bracket width*
# >   $b_k - a_k = 2^{-k}(b_0 - a_0)$ deterministically at every step, but a midpoint
# >   $m_k = (a_k + b_k)/2$ can land accidentally close to $x^{\ast}$ at step $k$ and move slightly
# >   further away at step $k + 1$. Applying equation (0.4) to raw midpoint errors of bisection
# >   produces erratic numbers; judge bisection's linear rate $C = 1/2$ from its bracket width
# >   instead.
# > - **Sample mean of** $N + 1$ endpoints versus integral average: Averaging `y.mean()` across
# >   `np.linspace(0, 1, N + 1)` weights endpoints $y_0$ and $y_N$ equally with interior nodes,
# >   introducing an $O(1/N)$ bias relative to $\int_0^1 y(x) dx$ whenever $y(0) \neq y(1)$. Use
# >   trapezoidal endpoint half-weights ( $O(1/N^2)$ ) when approximating spatial averages on grids.
#
# ## 4. Library Workflow and Publication Visuals
#
# ### Vectorisation, Broadcast Demeaning, Iteration Histories, and the Verification Triad
#
# Let us exercise the complete workflow of `engnumeric`:
#
# 1. Evaluate $y(x) = e^{-x}\sin(10x)$ across $1{,}000{,}001$ points in one vectorised call,
#    demonstrate matrix column-centering via NumPy broadcasting `A - A.mean(axis=0)`, and compare
#    $\frac{2}{3}n^3$ factorisation cost against $2n^2$ solve cost at $n = 512$.
# 2. Compare `roots.bisection`, `roots.secant`, and `roots.newton` on $x^3 - 2x - 5 = 0$,
#    tabulating iteration counts, final errors, and observed convergence orders.
# 3. Run the three-way verification triad on the Gaussian integral
#    $\int_0^2 e^{-x^2} dx = \frac{\sqrt{\pi}}{2}\operatorname{erf}(2)$ comparing
#    `quadrature.adaptive`, `scipy.integrate.quad`, and the closed-form error function.

# %%
x_million = np.linspace(0.0, 1.0, 1_000_001)
y_million = damped_sin(x_million)
exact_mean = float((10.0 - np.exp(-1.0) * (10.0 * np.cos(10.0) + np.sin(10.0))) / 101.0)
trap_million = scratch_composite_trapezoid(damped_sin, 0.0, 1.0, 1_000_000)

A_demo = np.arange(12.0).reshape(3, 4)
A_centered = A_demo - A_demo.mean(axis=0)
n_sys = 512
flops_lu = 2.0 * n_sys**3 / 3.0
flops_tri = 2.0 * n_sys**2

assert np.allclose(A_centered.mean(axis=0), 0.0, atol=1e-14)
assert abs(trap_million - exact_mean) < 2e-12
assert flops_lu / flops_tri == n_sys / 3.0

print(
    f"Vectorised grid: {y_million.size:,} values | sample mean = {y_million.mean():.9f} "
    f"| trapezoid integral = {trap_million:.12f} | exact = {exact_mean:.12f}"
)
print(
    f"Matrix size n = {n_sys}: LU factorisation ~ {flops_lu:.2e} flops vs triangular solve ~ {flops_tri:.2e} flops "
    f"(ratio = {flops_lu / flops_tri:.1f}x)"
)

solver_runs = {
    "Bisection [2, 3]": roots.bisection(f_wallis, 2.0, 3.0, tol=1e-13),
    "Secant (3.0, 2.9)": roots.secant(f_wallis, 3.0, 2.9, tol=1e-13),
    "Newton (x0 = 3.0)": roots.newton(f_wallis, df_wallis, 3.0, tol=1e-13),
}

summary_rows = []
for label, res in solver_runs.items():
    errs = [abs(xk - root_wallis) for xk in res.history if abs(xk - root_wallis) > 1e-15]
    orders = floating.observed_order(errs)
    ord_tail = np.nan if label.startswith("Bisection") else float(orders[-1])
    theo = 1.0 if label.startswith("Bisection") else (0.5 * (1.0 + np.sqrt(5.0)) if label.startswith("Secant") else 2.0)
    summary_rows.append((label, res.iterations, abs(res.x - root_wallis), ord_tail, theo))

assert abs(summary_rows[1][3] - 0.5 * (1.0 + np.sqrt(5.0))) < 0.05
assert abs(summary_rows[2][3] - 2.0) < 0.03

print("\nRoot-solver convergence summary on x^3 - 2x - 5 = 0:")
table(
    summary_rows,
    ["Method", "Iterations", "Final |x - x*|", "Observed order p", "Theoretical order"],
    fmt="%.4g",
)

gauss_fn = lambda t: np.exp(-(t**2))  # noqa: E731
val_eng = quadrature.adaptive(gauss_fn, 0.0, 2.0, tol=1e-12)["value"]
val_scipy = float(scipy.integrate.quad(gauss_fn, 0.0, 2.0, epsabs=1e-13)[0])
val_exact = float(0.5 * np.sqrt(np.pi) * scipy.special.erf(2.0))

assert abs(val_eng - val_exact) < 1e-12
assert abs(val_eng - val_scipy) < 1e-12
print(
    f"\nThree-way verification on integral_0^2 exp(-x^2) dx:\n"
    f"  engnumeric.quadrature.adaptive : {val_eng:.15f}\n"
    f"  scipy.integrate.quad           : {val_scipy:.15f}\n"
    f"  exact sqrt(pi)/2 * erf(2)      : {val_exact:.15f}"
)

# %% [markdown]
# #### How to Read the Root-Solver Convergence Table
#
# - **`Iterations` and `Final |x - x*|`:** All three solvers reach the unique real root
#   $x^{\ast} \approx 2.094551481542327$ to better than $10^{-13}$, but `Bisection [2, 3]` needs
#   $44$ interval halvings ( $2^{-44} \approx 5.7 \times 10^{-14}$ ), whereas `Secant` needs $8$
#   steps and `Newton` needs only $6$ steps.
# - **`Observed order p` versus `Theoretical order`:** `Secant` registers an observed order near
#   the golden ratio $\varphi = (1 + \sqrt{5})/2 \approx 1.618$, and `Newton` registers $2.00$,
#   confirming exact derivative consistency. `Bisection` is listed as `NaN` for midpoint-based
#   $p_k$ because midpoint errors oscillate inside the deterministic $2^{-k}$ bracket envelope.

# %%
fig, axes = figure(1, 2)

# Panel (a): Semi-log convergence histories on x^3 - 2x - 5 = 0
k_bis = np.arange(1, len(solver_runs["Bisection [2, 3]"].history) + 1)
e_bis = [max(abs(xk - root_wallis), 1e-16) for xk in solver_runs["Bisection [2, 3]"].history]
e_sec = [max(abs(xk - root_wallis), 1e-16) for xk in solver_runs["Secant (3.0, 2.9)"].history]
e_new = [max(abs(xk - root_wallis), 1e-16) for xk in solver_runs["Newton (x0 = 3.0)"].history]

axes[0].semilogy(k_bis, 0.5**k_bis, "--", color=COLORS["muted"], lw=1.2, label="Bracket bound $2^{-k}$")
axes[0].semilogy(k_bis, e_bis, "o-", color=COLORS["cerulean"], ms=3.2, lw=1.3, label="Bisection ($p = 1$)")
axes[0].semilogy(np.arange(len(e_sec)), e_sec, "s-", color=COLORS["coral"], ms=4.5, label="Secant ($p \\approx 1.62$)")
axes[0].semilogy(np.arange(len(e_new)), e_new, "^-", color=COLORS["cobalt"], ms=5.0, label="Newton ($p = 2$)")
axes[0].set_xlabel("Iteration index $k$ (-)")
axes[0].set_ylabel("Absolute root error $|x_k - x^{\\ast}|$ (-)")
axes[0].set_xlim(-0.5, 45.5)
axes[0].set_ylim(1e-17, 3.0)
axes[0].legend(loc="upper right", fontsize=7.6)
panel_label(axes[0], "(a)", "Linear vs superlinear error decay")

# Panel (b): Asymptotic operation counts for dense LU vs reusable triangular solve
n_grid = 2 ** np.arange(4, 13, dtype=float)
axes[1].loglog(n_grid, (2.0 / 3.0) * n_grid**3, "o-", color=COLORS["crimson"], ms=4.5, label="LU factorisation ($2n^3/3$)")
axes[1].loglog(n_grid, 2.0 * n_grid**2, "s-", color=COLORS["cobalt"], ms=4.5, label="Triangular solve ($2n^2$)")
slope_triangle(axes[1], 120.0, 2.4e6, 3.0, width_decades=0.45, label="slope 3", above=True, color=COLORS["crimson"])
slope_triangle(axes[1], 180.0, 2.5e4, 2.0, width_decades=0.45, label="slope 2", above=False, color=COLORS["cobalt"])
axes[1].set_xlabel("Matrix dimension $n$ (-)")
axes[1].set_ylabel("Leading arithmetic cost (flops)")
axes[1].set_xlim(12.0, 5500.0)
axes[1].set_ylim(2e2, 2e11)
axes[1].legend(loc="upper left", fontsize=7.8)
panel_label(axes[1], "(b)", "Factorisation vs reuse flop scaling")

show_figure(fig, "ch00_convergence_and_flops")

# %% [markdown]
# **Figure 0.1.** (a) Semi-logarithmic root-error trajectories comparing linear bisection against superlinear secant and quadratic Newton iterations. (b) Asymptotic floating-point operation scaling contrasting dense LU factorisation at $\frac{2}{3}n^3$ flops with $2n^2$ triangular back-substitutions.
#
# ### Reproducible Experiments, Grid Convergence, and Bundled Engineering Datasets
#
# Every stochastic or noisy test in `engnumeric` uses an explicitly seeded PCG64 generator
# `np.random.default_rng(seed)` so results reproduce bit-for-bit across runs. In addition,
# `engnumeric.datasets` bundles eight engineering CSV datasets generated from documented physical
# equations with known measurement noise and deliberate instrumentation faults. Below we catalogue
# all eight files, measure mesh-refinement slopes for composite trapezoid ( $O(h^2)$ ) versus
# composite Simpson ( $O(h^4)$ ) quadrature on equation (0.1), and inspect the raw versus cleaned
# temperature profile in `fin_temperatures.csv`.

# %%
rng_demo = R(2026)
draws_first = rng_demo.normal(size=4)
assert np.allclose(draws_first, R(2026).normal(size=4), atol=0.0)

dataset_rows = [(name, datasets.describe(name)) for name in datasets.available()]
assert len(dataset_rows) == 8
print("Reproducible draws (seed=2026):", np.round(draws_first, 6))
print("\nBundled engineering datasets in engnumeric.datasets:")
table(dataset_rows, ["Dataset filename", "Documented physical model and faults"])

ns_quad = 2 ** np.arange(4, 12)
err_trap = np.array([abs(quadrature.composite(damped_sin, 0.0, 1.0, int(n), "trapezoid") - exact_mean) for n in ns_quad])
err_simp = np.array([abs(quadrature.composite(damped_sin, 0.0, 1.0, int(n), "simpson") - exact_mean) for n in ns_quad])

rate_trap = float(np.log2(err_trap[-2] / err_trap[-1]))
rate_simp = float(np.log2(err_simp[-3] / err_simp[-2]))
assert abs(rate_trap - 2.0) < 0.01
assert abs(rate_simp - 4.0) < 0.02

fin_df = pd.read_csv(datasets.path("fin_temperatures.csv"), comment="#")
mask_dead = fin_df["T_C"] < -100.0
mask_kelvin = fin_df["T_C"] > 200.0
assert int(mask_dead.sum()) == 1 and int(mask_kelvin.sum()) == 1

# Exact hyperbolic-cosine pin-fin profile with generating parameters (k=200 W/(m K), D=6 mm, L=100 mm, h=25 W/(m^2 K))
x_fin_mm = np.linspace(0.0, 100.0, 200)
m_fin = np.sqrt(4.0 * 25.0 / (200.0 * 0.006))
r_fin = 25.0 / (m_fin * 200.0)
x_m = x_fin_mm / 1000.0
T_fin_true = 20.0 + 60.0 * (np.cosh(m_fin * (0.1 - x_m)) + r_fin * np.sinh(m_fin * (0.1 - x_m))) / (
    np.cosh(0.1 * m_fin) + r_fin * np.sinh(0.1 * m_fin)
)

# %%
fig, axes = figure(1, 2)

# Panel (a): Grid-refinement order verification for composite trapezoid and Simpson rules
axes[0].loglog(ns_quad, err_trap, "o-", color=COLORS["cobalt"], ms=4.5, label="Composite trapezoid ($O(n^{-2})$)")
axes[0].loglog(ns_quad, err_simp, "s-", color=COLORS["crimson"], ms=4.5, label="Composite Simpson ($O(n^{-4})$)")
slope_triangle(axes[0], 180.0, 3.5e-4, -2.0, width_decades=0.45, label="slope $-2$", above=True, color=COLORS["cobalt"])
slope_triangle(axes[0], 64.0, 1.0e-7, -4.0, width_decades=0.42, label="slope $-4$", above=False, color=COLORS["crimson"])
axes[0].set_xlabel("Subinterval count $n = 1 / h$ (-)")
axes[0].set_ylabel("Quadrature error $|I_n - I_{\\mathrm{exact}}|$ (-)")
axes[0].set_xlim(11.0, 3000.0)
axes[0].set_ylim(1e-14, 1e-1)
axes[0].legend(loc="lower left", fontsize=7.5)
panel_label(axes[0], "(a)", "Mesh-refinement convergence slopes")

# Panel (b): Aluminium pin-fin telemetry with documented Kelvin and dead-channel faults
valid = ~(mask_dead | mask_kelvin)
axes[1].plot(x_fin_mm, T_fin_true, "-", color=COLORS["ink"], lw=1.6, label="Exact convective-fin model")
axes[1].scatter(
    fin_df.loc[valid, "x_mm"],
    fin_df.loc[valid, "T_C"],
    color=COLORS["cobalt"],
    s=34,
    zorder=3,
    label="Valid thermocouples ($^\\circ$C)",
)
axes[1].scatter(
    fin_df.loc[mask_kelvin, "x_mm"],
    fin_df.loc[mask_kelvin, "T_C"] - 273.15,
    color=COLORS["coral"],
    marker="^",
    s=52,
    zorder=4,
    label="Kelvin reading ($-273.15$ K fix)",
)
axes[1].axvline(float(fin_df.loc[mask_dead, "x_mm"].iloc[0]), color=COLORS["crimson"], ls="--", lw=1.2, label="Dead channel ($-999$ dropped)")
axes[1].set_xlabel("Axial position along fin $x$ (mm)")
axes[1].set_ylabel("Steady fin temperature $T$ ($^\\circ$C)")
axes[1].set_xlim(-4.0, 104.0)
axes[1].set_ylim(54.0, 83.0)
axes[1].legend(loc="upper right", fontsize=7.3)
panel_label(axes[1], "(b)", "Telemetry audit: cooling fin")

show_figure(fig, "ch00_quadrature_and_fin_dataset")

# %% [markdown]
# **Figure 0.2.** (a) Log-log mesh-refinement slopes of composite trapezoid at $\mathcal{O}(n^{-2})$ and composite Simpson at $\mathcal{O}(n^{-4})$ quadrature against exact integral (0.1). (b) Aluminium pin-fin telemetry audit (`fin_temperatures.csv`, synthetic data) restoring the Kelvin-offset channel and flagging the dead sensor.
#
# ### How to Read Figures 0.1 and 0.2
#
# - **Figure 0.1(a) — Semi-logarithmic iteration trajectories:** On semi-log axes, bisection (cerulean
#   circles) fluctuates just beneath the straight dashed $2^{-k}$ bracket bound, gaining roughly
#   $0.301$ decimal digits per step. Secant (coral squares) and Newton (cobalt triangles) curve
#   steeply downward — the visual hallmark of superlinear convergence $p > 1$ — reaching machine
#   precision in $8$ and $6$ steps, respectively.
# - **Figure 0.1(b) — Log-log operation counts:** Power laws $W(n) = c n^\alpha$ appear as straight
#   lines of slope $\alpha$ on log-log axes. The slope-3 LU factorisation curve outgrows the slope-2
#   triangular-solve curve rapidly: at $n = 4096$, factoring costs $4.6 \times 10^{10}$ flops
#   whereas each new right-hand side costs $3.4 \times 10^7$ flops (over $1{,}360$ times cheaper).
# - **Figure 0.2(a) — Mesh-refinement verification against exact integral (0.1):** Doubling $n$ cuts
#   the composite trapezoid error by $2^2 = 4$ (slope $-2$ ) and the composite Simpson error by
#   $2^4 = 16$ (slope $-4$ ), driving Simpson's error down to $6.11 \times 10^{-12}$ at $n = 1024$
#   and $3.82 \times 10^{-13}$ at $n = 2048$.
# - **Figure 0.2(b) — Sensor data provenance (`fin_temperatures.csv`):** Blue circles lie directly on
#   the analytical convective-fin temperature curve (solid black line), the coral triangle shows
#   the mid-fin channel restored to the physical curve after subtracting $273.15\text{ K}$, and the
#   dashed crimson vertical line marks the axial station where an open-circuit thermocouple reported
#   `-999` and was excluded prior to parameter estimation.
#
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Practical Failure Modes and Diagnostic Checks
#
# | Failure Mode | Computational Cause | Observed Symptom | Preventive Action / Diagnostic Check |
# | :--- | :--- | :--- | :--- |
# | **Quadratic scheme runs linearly** | Sign or chain-rule error in hand-coded derivative $f'(x)$ | `observed_order` plateaus at $p_k \approx 1.0$ instead of $2.0$ | Assert `abs(p_k - 2.0) < 0.05` on a smooth test root and check $f'(x)$ against central finite differences |
# | **Repeated LU inside a load loop** | Calling `solve(A, b_m)` from scratch for $M$ right-hand sides | Runtime scales as $O(M n^3)$ instead of $O(n^3 + M n^2)$ | Factor $\mathbf{P}\mathbf{A} = \mathbf{L}\mathbf{U}$ once outside the loop and call `lu_solve` |
# | **Roundoff tail corrupts order estimate** | Feeding converged iterates with $e_k \approx 10^{-16}$ into equation (0.4) | Last entries of `observed_order` jump to negative or huge values | Filter $e_k > 10^{-14}\max(1, \lvert x^{\ast}\rvert)$ before taking log ratios |
# | **Unseeded stochastic tests** | Calling legacy `np.random.randn` without a fixed seed | Benchmarks drift across runs; regression tests flake intermittently | Instantiate `rng = np.random.default_rng(seed)` locally in every experiment |
#
# ### Key Takeaways
#
# - **Vectorise array loops, count flops for scaling:** Compiled NumPy array kernels make elementwise
#   evaluations fast, while leading-order flop formulas ( $\frac{2}{3}n^3$ versus $2n^2$ ) predict
#   how runtime scales with dimension $n$ on any hardware.
# - **Iteration histories turn black boxes into glass boxes:** Every iterative method in
#   `engnumeric` returns a `Result` storing `history` and `residuals` so convergence rates can be
#   plotted and audited directly.
# - **Observed convergence order is a sensitive bug detector:** Semi-log straight lines indicate
#   linear convergence ( $p = 1$ ); downward-curving semi-log trajectories and log-ratio estimates
#   $p_k$ verify superlinear and quadratic orders quantitatively.
# - **Three-way verification builds justifiable trust:** Agreement among a transparent from-scratch
#   code, an independent SciPy solver, and an exact mathematical benchmark falsifies both coding
#   mistakes and formulation errors.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: Why does a linearly convergent method appear as a straight line on a semi-log plot whereas a quadratically convergent method curves downward?</strong></summary>
#
# For linear convergence $e_{k+1} = C e_k$ with $0 < C < 1$, unrolling the recurrence gives
# $e_k = C^k e_0$, so $\log_{10} e_k = \log_{10} e_0 + k \log_{10} C$ is an affine function of
# iteration index $k$ with constant negative slope $\log_{10} C$. For quadratic convergence
# $e_{k+1} = C e_k^2$, $\log_{10}(C e_k)$ doubles at every step:
# $\log_{10}(C e_k) = 2^k \log_{10}(C e_0)$, producing exponential decay of the logarithm itself
# and therefore rapid downward curvature on semi-log axes.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: A finite-element thermal solver assembles a dense 1500 x 1500 stiffness matrix and must evaluate 300 transient boundary-load steps. Roughly how much work is saved by factoring LU once versus solving from scratch at every step?</strong></summary>
#
# Solving from scratch $300$ times costs $300 \times \frac{2}{3}(1500)^3 = 6.75 \times 10^{11}$
# flops. Factoring once costs $\frac{2}{3}(1500)^3 = 2.25 \times 10^9$ flops, and $300$ triangular
# solves add $300 \times 2(1500)^2 = 1.35 \times 10^9$ flops, for a total of
# $3.60 \times 10^9$ flops — reducing total arithmetic work by a factor of $187.5$.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: When auditing a new second-order quadrature or finite-difference code, by what factor should the absolute error drop each time the subinterval count n is doubled?</strong></summary>
#
# A second-order scheme satisfies $E(h) \approx C h^2 = C (b - a)^2 / n^2$. Doubling $n$ to $2n$
# halves $h$ to $h / 2$ and divides the leading error term by $2^2 = 4$, yielding
# $q_h = \log_2(E(h) / E(h/2)) \approx 2.0$. If the observed ratio is only $2$ ( $q_h \approx 1$ ),
# boundary weights or stencil coefficients have dropped the scheme to first order.
# </details>
#
# ## 6. Exercises and References
#
# Complete worked solutions with verification assertions and diagnostic plots are available in
# [Worked Solutions](../solutions/00_solutions.ipynb).
#
# 1. **[Verify] Convergence orders and function-evaluation cost on Dottie's equation:**
#    For $f(x) = \cos x - x = 0$, run `roots.bisection` on $[0, 1]$, `roots.secant` from
#    $(x_0, x_1) = (0, 1)$, and `roots.newton` from $x_0 = 1$. Plot $\lvert x_k - x^{\ast}\rvert$
#    against both iteration count and cumulative scalar evaluations (counting each evaluation of
#    $f$ or $f'$ as $1$ evaluation), verify that the observed orders of secant and Newton match
#    $1.618$ and $2.00$, and determine how many total evaluations each method requires to achieve
#    $12$ accurate decimal places ( $\lvert x_k - x^{\ast}\rvert < 10^{-12}$ ).
# 2. **[Diagnose] Pre-asymptotic super-convergence of the trapezoid rule on a Gaussian:**
#    Integrate $g(x) = e^{-x^2}$ over $[0, 3]$ using `quadrature.composite(..., rule="trapezoid")`
#    for $n = 2, 4, 8, \dots, 1024$ against a high-order Gauss–Legendre reference. Plot the error
#    on log-log axes and compute local refinement slopes $\log_2(E_n / E_{2n})$. Explain via the
#    Euler–Maclaurin leading remainder $\frac{h^2}{12}\lvert g'(3) - g'(0)\rvert$ why the observed
#    rate exceeds $9$ from $n = 2 \to 4$ before settling onto $2.00$ for $n \ge 32$.
# 3. **[Extend] From-scratch convergence-order and Aitken acceleration diagnostics:**
#    Implement `my_observed_order(errors)` and `my_aitken(seq)` in pure NumPy without calling
#    `engnumeric.floating`. Verify `my_observed_order` on the exact quadratic test sequence
#    $e_k = 10^{-2^k}$ for $k = 0, \dots, 4$, and verify `my_aitken` against `floating.aitken` on
#    $15$ fixed-point iterates of $x_{k+1} = \cos(x_k)$ starting from $x_0 = 1.0$.
#
# ### References
#
# - Burden, R. L., Faires, J. D., & Burden, A. M. (2016). *Numerical Analysis* (10th ed., Chs. 1–2).
#   Cengage Learning.
# - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed., Chs. 1 and 3). Johns
#   Hopkins University Press.
# - Quarteroni, A., Sacco, R., & Saleri, F. (2007). *Numerical Mathematics* (2nd ed., Chs. 1–2).
#   Springer.
# - Trefethen, L. N., & Weideman, J. A. C. (2014). The exponentially convergent trapezoidal rule.
#   *SIAM Review*, 56(3), 385–458.
