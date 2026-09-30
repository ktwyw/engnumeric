"""Generate the course notebooks (single source of truth) and execute them.

python notebooks/build_notebooks.py            # write and execute all notebooks
python notebooks/build_notebooks.py 03 15      # only notebooks whose names start with 03 or 15
python notebooks/build_notebooks.py --no-run   # write without executing
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).resolve().parent
NOTEBOOKS: dict[str, list] = {}
EXTRAS: dict[str, dict] = {}

COLAB = """try:                      # on Google Colab (or anywhere engnumeric is missing): install it from GitHub
    import engnumeric
except ImportError:
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/engnumeric"], check=True)"""

STYLE = '''plt.rcParams.update({"figure.figsize": (7, 4), "figure.dpi": 90, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})

import inspect
from IPython.display import Code

def show_source(obj):
    """Display the source code of a library function or class."""
    return Code(inspect.getsource(obj), language="python")

def heading(text):
    print(f"\\n{text}\\n" + "=" * len(text))'''


def md(text):
    return new_markdown_cell(text.strip("\n"))


def code(text):
    return new_code_cell(text.strip("\n"))


def setup_cell(extra_imports=()):
    lines = ["import matplotlib.pyplot as plt", "import numpy as np", "import pandas as pd"]
    for imp in extra_imports:
        if imp not in lines:
            lines.append(imp)
    return code(COLAB + "\n" + "\n".join(lines) + "\n" + STYLE)


def read_data(name):
    """Code snippet reading a bundled CSV file (comment lines start with #)."""
    return f'pd.read_csv(datasets.path("{name}"), comment="#")'


# =====================================================================================================


NOTEBOOKS["00_python_for_numerical_computing"] = [
    md(r"""
# 00 · Python for numerical computing

Numerical methods are algorithms you can read, run and test. This course implements each one from scratch in
`engnumeric` (NumPy only), then holds it to three standards: agreement with an independent reference (SciPy),
agreement with exact results, and a measured order of convergence that matches the theory. This notebook sets
up the tools and the working style: arrays and vectorisation, iteration histories, log-scale convergence plots,
the observed order of convergence, and reproducible experiments.
"""),
    setup_cell(["import scipy", "from engnumeric import floating, roots, quadrature, datasets"]),
    md("## Arrays, vectorisation and operation counts"),
    code(r"""x = np.linspace(0, 1, 1_000_001)
y = np.exp(-x) * np.sin(10 * x)            # one vectorised expression: a million evaluations in compiled loops
print(f"{y.size:,} values, mean {y.mean():.6f}; exact mean of e^-x sin 10x on [0, 1]: {(10 - np.exp(-1) * (10 * np.cos(10) + np.sin(10))) / 101:.6f}")
A = np.arange(12.0).reshape(3, 4)
print("broadcasting: A - column means =", np.round(A - A.mean(axis=0), 2).tolist())
n = 512
print(f"cost of an n x n LU (n = {n}): about 2n^3/3 = {2 * n**3 / 3:.2e} flops; of a triangular solve: n^2 = {n**2:.2e}")"""),
    md(r"""
Vectorised NumPy expressions run their loops in compiled code, so a million evaluations are one line and a
blink. For algorithms, though, the useful measure of cost is not the time on one machine but the operation
count: LU costs about 2n³/3 flops and a triangular solve n², which is why the factorisation is done once and
reused.

## Every method returns its history
"""),
    code(r"""r = roots.newton(lambda x: x**3 - 2 * x - 5, lambda x: 3 * x**2 - 2, 3.0)
print(r)
for k, xk in enumerate(r.history):
    print(f"  iterate {k}: {xk:.16f}")"""),
    md(r"""
Every iterative method in the library returns a `Result` with the answer, a convergence flag, the iteration
count and the history of iterates (and of residuals where the method has them). The history is the raw
material for everything this course asks of a method: how fast it converges, when it stops, and whether it
behaves as the theory says.

## Convergence plots and the observed order
"""),
    code(r"""root = scipy.optimize.brentq(lambda x: x**3 - 2 * x - 5, 2, 3, xtol=1e-15)
methods = {"bisection": roots.bisection(lambda x: x**3 - 2 * x - 5, 2.0, 3.0),
           "secant": roots.secant(lambda x: x**3 - 2 * x - 5, 3.0, 2.9),
           "Newton": roots.newton(lambda x: x**3 - 2 * x - 5, lambda x: 3 * x**2 - 2, 3.0)}
for name, res in methods.items():
    err = [abs(x - root) for x in res.history if abs(x - root) > 0]
    plt.semilogy(err, "o-", label=name)
    print(f"{name:<9}: {res.iterations:2d} iterations, observed orders {np.round(floating.observed_order(err), 2)[:6]}")
plt.xlabel("iteration"); plt.ylabel("|error|"); plt.legend(); plt.title("convergence on a log scale: slope = rate, curvature = order"); plt.show()"""),
    md(r"""
On a semi-log plot linear convergence is a straight line (bisection: the error halves each step) and
superlinear convergence curves downward. The observed order p_k = log(e_{k+1}/e_k)/log(e_k/e_{k-1}) makes it
quantitative: about 1.6 for the secant method, 2 for Newton - the golden ratio and the square, as the theory
predicts. (Bisection's "orders" are noise: its error is not monotone - a midpoint can land close to the root by
luck - so its rate is judged from the halving bracket instead.) Measuring the order is the most sensitive test of an implementation: a Newton code that converges
only linearly has a bug in its derivative.

## Checking against references and exact results
"""),
    code(r"""f = lambda x: np.exp(-x**2)                        # noqa: E731
ours = quadrature.adaptive(f, 0, 2, tol=1e-12)["value"]
ref = scipy.integrate.quad(f, 0, 2, epsabs=1e-13)[0]
exact = np.sqrt(np.pi) / 2 * scipy.special.erf(2)
print(f"engnumeric {ours:.15f}\nSciPy      {ref:.15f}\nexact      {exact:.15f}   (sqrt(pi)/2 erf 2)")"""),
    md(r"""
Three numbers that must agree: our implementation, an independent library, and the exact answer when one
exists. SciPy is the reference throughout the course, used only to check - every algorithm we study is
written out in `engnumeric`, and 364 such comparisons run in the validation suite on every change.

## Reproducible experiments and the course data
"""),
    code(r"""rng = np.random.default_rng(2026)                  # a seeded generator: the same "random" numbers every run
print("reproducible draws:", np.round(rng.normal(size=3), 6))
for name in datasets.available():
    print(f"  {name:<24} {datasets.describe(name)}")"""),
    md(r"""
Random test matrices and noisy data come from seeded generators, so every result in these notebooks can be
reproduced exactly. The data files are generated from stated models with stated noise and deliberate faults -
a thermocouple logged in kelvin, an aliased tone, a dead sensor - so that the analyses have a known answer to
be checked against.
"""),
]

NOTEBOOKS["01_floating_point_and_error_analysis"] = [
    md(r"""
# 01 · Floating point and error analysis

Every computation in this course runs in IEEE 754 double precision: 64 bits, about 16 significant digits,
and a rounding error in almost every operation. This notebook opens up the format, shows where the rounding
errors come from and when they are catastrophic (cancellation, accumulation), and separates the two ideas that
organise all of numerical analysis: the *conditioning* of a problem and the *stability* of an algorithm.
"""),
    setup_cell(["from engnumeric import floating as fl"]),
    md("## The double, bit by bit"),
    code(r"""for v in (1.0, -2.5, 0.1, 1e-310, float("inf")):
    d = fl.decompose(v)
    print(f"{v!r:>8}: {d['bits']}  {d['kind']:<9} exponent {str(d['exponent']):>5}  exact value {d['exact'][:40]}")
print(f"\nmachine epsilon found by halving: {fl.machine_epsilon()} = 2^{np.log2(fl.machine_epsilon()):.0f}; unit roundoff u = {fl.unit_roundoff()}")
print(f"ulp(1) = {fl.ulp(1.0):.3e}, ulp(1e6) = {fl.ulp(1e6):.3e}, ulp(1e16) = {fl.ulp(1e16)}")"""),
    md(r"""
A double is a sign, an 11-bit exponent and a 52-bit fraction: the value (−1)^s × 1.f × 2^e. Numbers are
spaced one *unit in the last place* apart, and the spacing grows with the magnitude: at 10¹⁶ consecutive
doubles are 2 apart, so 10¹⁶ + 1 cannot be stored. 0.1 has no finite binary expansion and is stored as the
nearest double - which is why 0.1 + 0.2 != 0.3.

## Cancellation
"""),
    code(r"""x = np.logspace(-1, -9, 9)
naive = (1 - np.cos(x)) / x**2
stable = 2 * np.sin(x / 2) ** 2 / x**2
for xi, a, b in zip(x, naive, stable):
    print(f"x = {xi:.0e}: (1 - cos x)/x^2 = {a:.16f}   2 sin^2(x/2)/x^2 = {b:.16f}")
print(f"\nquadratic x^2 + 1e8 x + 1: naive small root {fl.quadratic_roots_naive(1, 1e8, 1)[0]:.6e}, stable {fl.quadratic_roots_stable(1, 1e8, 1)[0]:.16e}")"""),
    md(r"""
Subtracting nearly equal numbers keeps their rounding errors and discards their agreeing digits: 1 − cos x for
x = 10⁻⁸ is computed as exactly 0, although the true value is 5×10⁻¹⁷. The cure is algebra, not precision:
rewrite 1 − cos x = 2 sin²(x/2), or compute the small root of a quadratic from the product of the roots
(Vieta) instead of the formula's subtraction.

## Accumulation: summing a million numbers
"""),
    code(r"""vals = [0.1] * 1_000_000
exact = fl.exact_sum(vals)
for name, fn in (("naive", fl.naive_sum), ("pairwise", fl.pairwise_sum), ("Kahan", fl.kahan_sum)):
    s = fn(vals)
    print(f"{name:<9}: {s:.10f}  error {abs(s - exact):.2e} = {fl.ulp_distance(s, exact)} ulp")
v = 1e9 + np.array([4.0, 7.0, 13.0, 16.0])
print(f"\nvariance of 1e9 + [4, 7, 13, 16] (true 30): textbook formula {fl.sample_variance_naive(v):.4f}, Welford {fl.sample_variance_welford(v):.4f}")"""),
    md(r"""
Each addition makes a relative error up to u, and n of them can accumulate to n u - a million additions lose
ten digits in the worst case, about six here. Pairwise summation reduces the growth to log₂ n; Kahan's
compensated summation carries each addition's rounding error into the next and is correctly rounded here.
The one-pass variance formula is a cancellation disguised as a sum: Σx² and n x̄² agree in their first 18
digits and their difference is noise.

## Conditioning versus stability
"""),
    code(r"""for f, df, x0, name in ((np.log, lambda x: 1 / x, 1.0001, "log near 1"), (np.exp, np.exp, 50.0, "exp at 50"), (np.sqrt, lambda x: 0.5 / np.sqrt(x), 7.0, "sqrt"), (np.tan, lambda x: 1 / np.cos(x) ** 2, 1.5707, "tan near pi/2")):
    print(f"{name:<14}: condition number |x f'(x)/f(x)| = {fl.condition_number(f, x0, df=df):.3g}")"""),
    md(r"""
The condition number measures how much the *problem* amplifies relative errors in its data: evaluating log x
near 1 turns a 10⁻¹⁶ perturbation of x into a 10⁻¹² change of the answer, whatever the algorithm. Stability
is a property of the *algorithm*: a stable one delivers the exact answer to a nearby problem (small backward
error), and then its forward error is at most the condition number times the backward error - forward error ≲
κ × backward error. When a result is poor, the first question is which of the two is to blame.

## Backward error: the test of stability
"""),
    code(r"""from engnumeric import roots
W = roots.wilkinson_polynomial(20)
r = roots.polynomial_roots(W)
fwd = np.max(np.abs(np.sort(r.real) - np.arange(1, 21)))
bwd = max(fl.backward_error_root(W, ri) for ri in r)
print(f"Wilkinson's polynomial: largest forward error {fwd:.2e}, largest backward error {bwd:.2e}")
print(f"condition number of the root 15: {roots.root_condition_number(W, 15.0):.2e} - so a backward error of 1e-16 allows a forward error of ~1e-3")"""),
    md(r"""
The computed roots of Wilkinson's polynomial are wrong in the third or fourth digit, yet each is the exact root
of a polynomial whose coefficients differ from the given ones by a relative 10⁻¹⁶: the algorithm is stable and
the problem is ill conditioned. No algorithm in double precision could do better, which is exactly what the
backward error proves.
"""),
]

NOTEBOOKS["02_roots_of_equations"] = [
    md(r"""
# 02 · Roots of equations

Finding x with f(x) = 0 is the oldest numerical problem, and the methods for it introduce every theme of the
course: guaranteed but slow (bracketing) versus fast but fallible (open methods), orders of convergence, the
cost of derivatives, acceleration, and what makes a problem hard (multiple roots, ill-conditioned polynomials).
The engineering examples are Kepler's equation for an orbit and the van der Waals equation for a real gas.
"""),
    setup_cell(["from scipy import optimize as sopt", "from engnumeric import roots, floating as fl"]),
    md("## Bracketing methods and the Illinois fix"),
    code(r"""f = lambda x: x**10 - 1                            # noqa: E731
for name, res in (("bisection", roots.bisection(f, 0.0, 1.3)), ("regula falsi", roots.regula_falsi(f, 0.0, 1.3, illinois=False, maxiter=5000)),
                  ("Illinois", roots.regula_falsi(f, 0.0, 1.3)), ("Brent", roots.brent(f, 0.0, 1.3))):
    print(f"{name:<13}: root {res.x:.15f} in {res.iterations:4d} iterations")"""),
    md(r"""
Regula falsi draws the secant through the bracket, which sounds better than bisection - but for a convex
function one end never moves and convergence becomes linear and very slow (hundreds of iterations here). The
Illinois modification halves the stale end's function value when it repeats, restoring superlinear
convergence; Brent's method combines inverse quadratic interpolation with bisection safeguards and is the
standard bracketing solver.

## Orders of convergence
"""),
    code(r"""g = lambda x: x**3 - 2 * x - 5                     # noqa: E731
dg, d2g = (lambda x: 3 * x**2 - 2), (lambda x: 6 * x)
r_ = sopt.brentq(g, 2, 3, xtol=1e-15)
cases = {"secant": roots.secant(g, 3.0, 2.9).history, "Steffensen": roots.steffensen(g, 2.2).history,
         "Newton": roots.newton(g, dg, 3.0).history, "Halley": roots.halley(g, dg, d2g, 3.0).history}
for name, hist in cases.items():
    e = [abs(x - r_) for x in hist if abs(x - r_) > 1e-15]
    print(f"{name:<11}: {len(hist) - 1} iterations, observed orders {np.round(fl.observed_order(e), 2)}")"""),
    md(r"""
The secant method (order 1.618) needs no derivative; Newton (order 2) needs f′; Halley (order 3) needs f″ too;
Steffensen reaches order 2 without derivatives at the price of two function evaluations per step. Counting
cost per digit gained, the secant method often wins: two Newton steps (four evaluations if f′ costs as much
as f) quadruple the digits, three secant steps (three evaluations) multiply them by 4.2.

## Multiple roots and acceleration
"""),
    code(r"""h = lambda x: (x - 1) ** 2 * (x + 2)                # noqa: E731
dh = lambda x: 2 * (x - 1) * (x + 2) + (x - 1) ** 2   # noqa: E731
plain, fixed = roots.newton(h, dh, 2.0, tol=1e-12), roots.newton(h, dh, 2.0, multiplicity=2)
print(f"Newton at a double root: {plain.iterations} iterations, error ratios {np.round([abs(plain.history[k+1]-1)/abs(plain.history[k]-1) for k in range(3, 8)], 3)}")
print(f"with multiplicity 2 supplied: {fixed.iterations} iterations")
fp, fpa = roots.fixed_point(np.cos, 1.0), roots.fixed_point(np.cos, 1.0, accelerate=True)
print(f"x = cos x: plain fixed point {fp.iterations} iterations, Aitken-accelerated {fpa.iterations}; root {fpa.x:.15f}")"""),
    md(r"""
At a root of multiplicity m, Newton's method converges only linearly with ratio (m − 1)/m - here 1/2 - because
f′ vanishes too. Knowing m restores quadratic convergence. A linearly convergent fixed-point iteration can be
accelerated by Aitken's Δ² extrapolation (Steffensen's method), turning thirty iterations into a handful.

## Newton's basins of attraction
"""),
    code(r"""xs = np.linspace(-2, 2, 400)
Z = xs[None, :] + 1j * xs[:, None]
cube_roots = np.exp(2j * np.pi * np.arange(3) / 3)
W = Z.copy()
for _ in range(40):
    W = W - (W**3 - 1) / (3 * W**2)
basin = np.argmin(np.abs(W[..., None] - cube_roots), axis=-1)
plt.imshow(basin, extent=(-2, 2, -2, 2), origin="lower", cmap="viridis"); plt.title("Newton's method for z^3 = 1: which root each start reaches"); plt.xlabel("Re z0"); plt.ylabel("Im z0"); plt.show()
print("fraction of starts reaching each root:", np.round(np.bincount(basin.ravel()) / basin.size, 3))"""),
    md(r"""
Started anywhere in the complex plane, Newton's method for z³ = 1 reaches one of three roots - but the
boundaries between the basins are fractal: arbitrarily close starting points near a boundary go to different
roots. Newton is locally quadratically convergent and globally unpredictable, which is why practical solvers
bracket, damp or continue.

## Polynomials: Laguerre, deflation and Wilkinson
"""),
    code(r"""p = np.array([1.0, -3.0, 5.0, -15.0, 4.0, -12.0])       # (x - 3)(x^2 + 1)(x^2 + 4)
print("Laguerre with deflation and polishing:", np.round(roots.polynomial_roots(p), 12))
print("Durand-Kerner:                        ", np.round(roots.polynomial_roots(p, "durand-kerner"), 12))
print("companion-matrix eigenvalues:         ", np.round(np.sort_complex(np.linalg.eigvals(roots.companion_matrix(p))), 12))
W = roots.wilkinson_polynomial(20)
Wp = W.copy(); Wp[1] -= 2.0**-23
print(f"\nWilkinson: changing the x^19 coefficient by 2^-23 moves roots up to {np.max(np.abs(np.roots(Wp).imag)):.2f} into the complex plane")"""),
    md(r"""
Laguerre's method converges from almost any start, deflation removes each root found, and polishing on the
original polynomial repairs the error deflation accumulates. The companion matrix turns root finding into an
eigenvalue problem (how numpy.roots works). And Wilkinson's example is the warning: for clustered roots the
coefficients determine the roots so weakly that no method can find them from rounded coefficients.

## Engineering: Kepler's equation and a real gas
"""),
    code(r"""e_ = 0.999                                          # a nearly parabolic orbit
for M_ in (0.01, 0.2, 1.0, 3.0):
    kepler = lambda E: E - e_ * np.sin(E) - M_       # noqa: E731
    dk = lambda E: 1 - e_ * np.cos(E)                # noqa: E731
    naive, safe = roots.newton(kepler, dk, M_), roots.newton(kepler, dk, np.pi)
    print(f"M = {M_:4.2f}: E = {safe.x:.12f}; Newton from E0 = M: {naive.iterations:2d} iterations, from E0 = pi: {safe.iterations:2d}")
a, b, R, T, P = 0.3640, 4.267e-5, 8.314, 300.0, 50e5   # CO2, van der Waals constants (SI)
cubic = [P, -(P * b + R * T), a, -a * b]
V = roots.polynomial_roots(cubic)
print(f"\nvan der Waals CO2 at 300 K, 50 bar: molar volume roots {np.round(V.real[np.abs(V.imag) < 1e-12], 7)} m3/mol (one real root: supercritical-like)")
print(f"ideal gas: {R * T / P:.7f} m3/mol; compressibility Z = {P * V.real[np.abs(V.imag) < 1e-12].max() / (R * T):.3f}")"""),
    md(r"""
Kepler's equation for a nearly parabolic orbit shows the practical side of starting values: from the naive
E₀ = M, where f′ = 1 − e cos E is almost zero for small M, Newton's first steps overshoot and it needs up to
three times as many iterations; from E₀ = π (the standard safe start, where f′ ≈ 2) it converges steadily in
six to ten. The van der Waals equation is a cubic in the molar volume; its real roots are the physically
possible states, and a compressibility of 0.73 says the ideal-gas law would be wrong by about a quarter.
"""),
]

NOTEBOOKS["03_nonlinear_systems"] = [
    md(r"""
# 03 · Nonlinear systems

Most engineering models are systems: the positions of a mechanism, the equilibrium of a structure, the
compositions of a reacting mixture. Newton's method generalises directly - solve the linearised system with
the Jacobian at every step - and so do its strengths and weaknesses: quadratic convergence near a solution,
unpredictability far from one, and the cost of the Jacobian. This notebook develops Newton with a line
search, Broyden's quasi-Newton method, and homotopy continuation, with a four-bar linkage as the engineering
example.
"""),
    setup_cell(["from scipy import optimize as sopt", "from engnumeric import roots, floating as fl"]),
    md("## Newton's method for systems"),
    code(r"""F = lambda x: np.array([x[0] ** 2 + x[1] ** 2 - 4.0, np.exp(x[0]) + x[1] - 1.0])   # noqa: E731
J = lambda x: np.array([[2 * x[0], 2 * x[1]], [np.exp(x[0]), 1.0]])               # noqa: E731
res = roots.newton_system(F, [1.0, -1.0], J)
print(f"solution {res.x}, {res.iterations} iterations; SciPy fsolve: {sopt.fsolve(F, [1.0, -1.0], xtol=1e-12)}")
print("residual norms:", ["%.1e" % r for r in res.residuals])
print("observed order:", np.round(fl.observed_order(res.residuals[:-1]), 2))"""),
    md(r"""
Each step solves J(x) Δx = −F(x): linearise, solve, update. Near the solution the residual is squared each
iteration - 10⁻², 10⁻⁴, 10⁻⁹ - as in one dimension. A finite-difference Jacobian (one extra F evaluation per
unknown) keeps the convergence nearly quadratic; the library uses one when J is not supplied.

## Damping: the line search
"""),
    code(r"""at = lambda x: np.array([np.arctan(x[0])])            # noqa: E731
dat = lambda x: np.array([[1 / (1 + x[0] ** 2)]])     # noqa: E731
for ls in (False, True):
    r = roots.newton_system(at, [2.0], dat, line_search=ls, maxiter=30)
    print(f"line search {ls!s:<5}: {'converged to ' + str(np.round(r.x, 12)) if r.converged else r.message} after {r.iterations} iterations")"""),
    md(r"""
Undamped Newton on arctan x from x₀ = 2 overshoots further every step and diverges. A backtracking line search
accepts a full step only if it reduces ‖F‖² sufficiently (Armijo), otherwise halves it: the iteration
becomes globally better behaved while keeping quadratic convergence once full steps are accepted.

## Broyden's method: Newton without Jacobians
"""),
    code(r"""rb = roots.broyden(F, [1.0, -1.0])
print(f"Broyden: {rb.iterations} iterations (one F evaluation each), solution {rb.x}")
print("residual norms:", ["%.1e" % r for r in rb.residuals])
print(f"cost in F evaluations: Newton with a difference Jacobian {(res.iterations) * 3} (F plus 2 per Jacobian, each step), Broyden {rb.iterations + 3} (one per step plus the initial Jacobian)")"""),
    md(r"""
Broyden's method replaces the Jacobian by an approximation updated with a rank-one correction after each step
(applied to the inverse by the Sherman-Morrison formula), so each iteration costs one function evaluation and
no linear solve. Convergence is superlinear rather than quadratic - a few more iterations - but for large or
expensive systems it is far cheaper.

## Engineering: position analysis of a four-bar linkage
"""),
    code(r"""a1, a2, a3, a4 = 4.0, 2.0, 5.0, 4.5                     # ground, crank, coupler, rocker lengths
def loop(v, th2):
    th3, th4 = v
    return np.array([a2 * np.cos(th2) + a3 * np.cos(th3) - a4 * np.cos(th4) - a1,
                     a2 * np.sin(th2) + a3 * np.sin(th3) - a4 * np.sin(th4)])
guess = np.array([0.5, 1.5])
path = []
for th2 in np.linspace(0, 2 * np.pi, 73):
    r = roots.newton_system(lambda v: loop(v, th2), guess)
    guess = r.x                                         # continuation: the last solution starts the next
    path.append(r.x)
path = np.degrees(np.unwrap(np.array(path), axis=0))
plt.plot(np.linspace(0, 360, 73), path[:, 0], label="coupler angle"); plt.plot(np.linspace(0, 360, 73), path[:, 1], label="rocker angle")
plt.xlabel("crank angle (deg)"); plt.ylabel("angle (deg)"); plt.legend(); plt.show()
print(f"rocker swings between {path[:, 1].min():.2f} and {path[:, 1].max():.2f} degrees (Grashof: s + l = {2 + 5} <= p + q = {4 + 4.5})")"""),
    md(r"""
The loop-closure equations give two nonlinear equations for the coupler and rocker angles at each crank angle.
Solving around the full revolution, each solution starts the next - natural-parameter continuation - so Newton
always starts close and never jumps to the other assembly branch. The linkage satisfies the Grashof condition,
so the crank turns fully and the rocker oscillates.

## Homotopy continuation
"""),
    code(r"""G = lambda x: np.array([np.arctan(x[0]) + 0.2 * x[1], np.arctan(x[1]) - 0.2 * x[0]])   # a coupled model problem, root at 0
for x0 in ([2.0, 2.0], [3.0, -1.0]):
    direct = roots.newton_system(G, x0, line_search=False, maxiter=50)
    cont = roots.homotopy(G, x0, steps=40)
    print(f"from {x0}: plain Newton {'reaches ' + str(np.round(direct.x, 6)) if direct.converged else 'fails (' + direct.message + ', wandering to ' + str(np.round(direct.x, 2)) + ')'}; homotopy reaches {np.round(cont.x, 10)}")
path = np.array(cont.history)
plt.plot(path[:, 0], path[:, 1], "o-", ms=3); plt.xlabel("x1"); plt.ylabel("x2"); plt.title("the homotopy path from the start to the root"); plt.show()"""),
    md(r"""
Homotopy continuation deforms an easy problem (whose solution is the starting point) into the hard one,
H(x, t) = F(x) − (1 − t) F(x₀), following the solution as t goes from 0 to 1 with Newton as the corrector.
It trades speed for reliability, and it is how path-following methods compute all the solutions of polynomial
systems.
"""),
]

NOTEBOOKS["04_linear_systems_direct_methods"] = [
    md(r"""
# 04 · Linear systems: direct methods and conditioning

Solving A x = b is the inner loop of almost everything else in this course. Gaussian elimination is a
factorisation, PA = LU; pivoting makes it stable; symmetry and bandedness make it cheaper; and the condition
number decides how many digits any method can deliver. The engineering system is the stiffness matrix of a
Pratt truss bridge.
"""),
    setup_cell(["from scipy import linalg as sla", "from engnumeric import linalg as la, fem, datasets"]),
    md("## Elimination is factorisation"),
    code(r"""A = np.array([[2.0, 1.0, 1.0], [4.0, -6.0, 0.0], [-2.0, 7.0, 2.0]])
f = la.lu(A)
print("L =\n", f["L"], "\nU =\n", f["U"], "\nrow order p =", f["p"])
print("PA - LU =", np.max(np.abs(f["P"] @ A - f["L"] @ f["U"])))
print("x =", la.lu_solve(f, np.array([5.0, -2.0, 9.0])), "; det =", la.det(A))"""),
    md(r"""
Elimination records its multipliers in L and leaves U behind; the row swaps are the permutation P. Once
factored, each new right-hand side costs two triangular solves (n² flops) instead of a new elimination (2n³/3):
factor once, solve many times.

## Why pivot
"""),
    code(r"""Ab = np.array([[1e-20, 1.0], [1.0, 1.0]]); bb = np.array([1.0, 2.0])
print("no pivoting:     ", la.solve(Ab, bb, "none"), "  (x1 should be 1)")
print("partial pivoting:", la.solve(Ab, bb))
for n in (10, 30, 50):
    W = la.wilkinson_growth_matrix(n)
    print(f"Wilkinson's matrix n = {n}: growth factor partial {la.lu(W)['growth']:.3g} (= 2^{n-1}), complete {la.lu(W, 'complete')['growth']:.3g}")"""),
    md(r"""
A tiny pivot creates a huge multiplier, the U entries swamp the data, and the answer is lost: x₁ = 0 instead of
1. Partial pivoting (the largest entry in the column) keeps multipliers at most 1 and is stable in practice;
its worst case is Wilkinson's matrix, where elements grow by 2^(n−1). Complete pivoting bounds the growth but
costs O(n³) comparisons; in practice partial pivoting's growth is almost always modest.

## Symmetric and banded systems
"""),
    code(r"""rng = np.random.default_rng(0)
M = rng.normal(size=(6, 6)); S = M @ M.T + 6 * np.eye(6)
L = la.cholesky(S)
print("Cholesky: max |LL^T - S| =", np.max(np.abs(L @ L.T - S)), "; SciPy agrees:", np.allclose(L, sla.cholesky(S, lower=True)))
try:
    la.cholesky(M + M.T)
except ValueError as e:
    print("indefinite matrix:", e)
Ld, d = la.ldlt(M + M.T)
ev = np.linalg.eigvalsh(M + M.T)
print(f"LDL^T of the indefinite matrix: D has {np.sum(d > 0)} positive and {np.sum(d < 0)} negative entries; the matrix has {np.sum(ev > 0)} positive and {np.sum(ev < 0)} negative eigenvalues")
n = 1000
x = la.thomas(np.r_[0, -np.ones(n - 1)], 2 * np.ones(n), np.r_[-np.ones(n - 1), 0], np.ones(n))
print(f"\nThomas on a 1000 x 1000 tridiagonal system: 8n = {8 * n} flops instead of 2n^3/3 = {2 * n**3 / 3:.1e}; x[500] = {x[500]:.1f} (exact {501 * 500 / 2:.1f})")"""),
    md(r"""
A symmetric positive-definite matrix factors as L Lᵀ with half the work and no pivoting, and the factorisation
fails exactly when the matrix is not positive definite - the cheapest test there is. LDLᵀ handles symmetric
indefinite matrices, and by Sylvester's law of inertia the signs of D count the positive and negative
eigenvalues. Band structure cuts the cost from n³ to n × bandwidth²: a tridiagonal solve is linear in n.

## Conditioning: what no algorithm can fix
"""),
    code(r"""for n in (4, 8, 12):
    H = la.hilbert(n)
    b = H @ np.ones(n)
    x = la.solve(H, b)
    print(f"Hilbert n = {n:2d}: cond_1 = {la.cond(H):.1e} (estimate {la.condest(H):.1e}), forward error {np.max(np.abs(x - 1)):.1e}, backward error {la.backward_error(H, x, b):.1e}")"""),
    md(r"""
The condition number κ(A) = ‖A‖ ‖A⁻¹‖ bounds the amplification of relative errors: with κ = 10¹⁶ (Hilbert,
n = 12) the forward error can reach order one, and does. Yet the backward error stays at 10⁻¹⁷ - LU with
pivoting solved a nearby system exactly. Hager's estimator gets κ₁ from a few extra solves at O(n²) cost,
cheap enough to report with every solution.

## Engineering: a Pratt truss bridge
"""),
    code(r"""nodes = pd.read_csv(datasets.path("truss_nodes.csv"), comment="#"); members = pd.read_csv(datasets.path("truss_members.csv"), comment="#")
EA = 200e6 * members.area_mm2.to_numpy() * 1e-6                 # kN (E = 200 GPa)
supports = {int(r.node): (int(r.fix_x), int(r.fix_y)) for r in nodes.itertuples() if r.fix_x or r.fix_y}
loads = {int(r.node): (r.Fx_kN, r.Fy_kN) for r in nodes.itertuples() if r.Fy_kN}
t = fem.truss(nodes[["x_m", "y_m"]].to_numpy(), list(zip(members.i, members.j)), EA, supports, loads)
print(f"midspan deflection {1000 * t['u'][3, 1]:.2f} mm; reactions {t['reactions'][1]:.1f} and {t['reactions'][13]:.1f} kN")
print(pd.DataFrame({"i": members.i, "j": members.j, "force_kN": np.round(t["forces"], 1)}).T.to_string())
P = nodes[["x_m", "y_m"]].to_numpy(); U = t["u"] * 50
for (i, j), fk in zip(zip(members.i, members.j), t["forces"]):
    plt.plot(*P[[i, j]].T, color="0.8"); plt.plot(*(P + U)[[i, j]].T, color="C3" if fk > 0 else "C0", lw=1 + abs(fk) / 80)
plt.axis("equal"); plt.title("deformed shape x 50 (red tension, blue compression)"); plt.show()"""),
    md(r"""
Assembling the member stiffnesses gives a symmetric positive-definite system once supports remove the rigid
motions; its solution is the displacements and, through them, the member forces: bottom chord in tension and
top chord in compression, largest at midspan, where the top chord carries M/h = 1080/4 = 270 kN as the hand
calculation says; every diagonal in tension and the end posts in compression - the Pratt pattern; and the
midspan vertical a zero-force member. Every structural-analysis program is this calculation at scale.
"""),
]

NOTEBOOKS["05_iterative_methods_and_multigrid"] = [
    md(r"""
# 05 · Iterative methods and multigrid

Direct methods cost O(n³) and fill in the zeros of sparse matrices; a 2-D grid of a million points would need
terabytes. Iterative methods only multiply by A. This notebook studies the stationary methods through their
iteration matrices (and the one number, the spectral radius, that decides them), then the Krylov methods -
conjugate gradients, preconditioning, GMRES - and finally multigrid, whose cost grows only linearly with the
number of unknowns. The application is steady heat conduction in a plate.
"""),
    setup_cell(["from engnumeric import iterative as it, linalg as la"]),
    md("## Stationary methods and the spectral radius"),
    code(r"""n = 30
A = la.poisson1d(n); b = np.ones(n)
rhoJ = it.spectral_radius(it.iteration_matrix(A, "jacobi"))
w_opt = it.optimal_omega(rhoJ)
print(f"Jacobi rho = {rhoJ:.5f} (= cos(pi h)); Gauss-Seidel {it.spectral_radius(it.iteration_matrix(A, 'gauss-seidel')):.5f} (= rho_J^2); SOR at omega = {w_opt:.4f}: {it.spectral_radius(it.iteration_matrix(A, 'sor', w_opt)):.5f}")
for name, res in (("Jacobi", it.jacobi(A, b, tol=1e-8)), ("Gauss-Seidel", it.gauss_seidel(A, b, tol=1e-8)), ("SOR (optimal)", it.sor(A, b, w_opt, tol=1e-8))):
    plt.semilogy(res.residuals, label=f"{name}: {res.iterations} iterations")
plt.xlabel("iteration"); plt.ylabel("relative residual"); plt.legend(); plt.show()"""),
    md(r"""
A stationary method x ← G x + c converges exactly when the spectral radius of G is below one, and reduces the
error by about ρ(G) per step. For the model problem ρ_J = cos πh ≈ 1 − π²h²/2: the number of Jacobi
iterations grows like n², Gauss-Seidel is twice as fast, and SOR with Young's optimal ω has ρ ≈ 1 − 2πh, so
its iterations grow only like n - a factor of ten here, a factor of a thousand on fine grids.

## Conjugate gradients and preconditioning
"""),
    code(r"""m = 30
P2 = it.poisson2d(m); b2 = np.random.default_rng(1).normal(size=m * m)
kappa = np.linalg.cond(P2)
cg = it.conjugate_gradient(P2, b2, tol=1e-8)
jp = it.conjugate_gradient(P2, b2, M=it.jacobi_preconditioner(P2), tol=1e-8)
ic = it.conjugate_gradient(P2, b2, M=it.ic_preconditioner(P2), tol=1e-8)
print(f"2-D Poisson, {m*m} unknowns, kappa = {kappa:.0f}: bound 0.5 sqrt(kappa) ln(2/tol) = {0.5 * np.sqrt(kappa) * np.log(2e8):.0f}")
for name, r in (("CG", cg), ("CG + Jacobi", jp), ("CG + incomplete Cholesky", ic)):
    plt.semilogy(r.residuals, label=f"{name}: {r.iterations}"); print(f"  {name:<26}: {r.iterations} iterations")
plt.xlabel("iteration"); plt.ylabel("relative residual"); plt.legend(); plt.show()"""),
    md(r"""
Conjugate gradients minimises the energy norm of the error over a growing Krylov space; its convergence
depends on √κ rather than κ, so on the model problem its iterations grow like n rather than n². A
preconditioner M ≈ A that is cheap to invert clusters the eigenvalues: Jacobi (the diagonal) does nothing for
a constant diagonal, while incomplete Cholesky - Cholesky that drops all fill-in - cuts the iterations by two
thirds.

## GMRES and BiCGSTAB for nonsymmetric systems
"""),
    code(r"""nc = 100
for pe in (0.2, 0.9):
    C = la.poisson1d(nc) + pe * (np.eye(nc, k=1) - np.eye(nc, k=-1))      # convection-diffusion, cell Peclet ~ 2 pe
    bc = np.ones(nc)
    g = it.gmres(C, bc, restart=nc, tol=1e-10); g20 = it.gmres(C, bc, restart=20, tol=1e-10, maxiter=5000); bi = it.bicgstab(C, bc, tol=1e-10)
    print(f"convection strength {pe}: full GMRES {g.iterations}, GMRES(20) {g20.iterations}, BiCGSTAB {bi.iterations} iterations")
plt.semilogy(g.residuals, label="GMRES (monotone by construction)"); plt.semilogy(bi.residuals, label="BiCGSTAB (erratic)"); plt.legend(); plt.xlabel("iteration"); plt.show()"""),
    md(r"""
CG needs symmetry. GMRES builds an orthonormal Krylov basis by Arnoldi's process and minimises the residual
over it, so its residual never increases - but the basis grows with every iteration, and restarting to limit
memory can slow it (GMRES(20) needs almost three times as many iterations). BiCGSTAB uses short recurrences
with constant memory and an erratic residual. On this badly conditioned 1-D problem both need about n
iterations - no better than a direct solve - which is the real lesson: Krylov methods are fast only on
well-conditioned or well-preconditioned systems.

## Multigrid: optimal complexity
"""),
    code(r"""for m in (15, 31, 63, 127):
    h = 1 / (m + 1)
    r = it.multigrid(np.ones((m, m)), h, tol=1e-10)
    rate = (r.residuals[-1] / r.residuals[1]) ** (1 / (len(r.residuals) - 2))
    print(f"{m*m:6d} unknowns: {r.iterations:2d} V-cycles, average reduction factor {rate:.3f} per cycle")"""),
    md(r"""
Relaxation methods kill the oscillatory error quickly and the smooth error slowly - but smooth error on a fine
grid is oscillatory on a coarser one. Multigrid smooths, restricts the residual to a coarser grid, solves
there (recursively), interpolates the correction back and smooths again. Each V-cycle reduces the error by
a grid-independent factor (0.15 to 0.17 here, from 225 to 16 000 unknowns) at a cost proportional to the
number of unknowns: O(n) overall, which no other method achieves.

## Engineering: a heated plate
"""),
    code(r"""m = 63
h = 1 / (m + 1)
g = np.arange(1, m + 1) * h
X, Y = np.meshgrid(g, g, indexing="ij")
q = np.where((np.abs(X - 0.3) < 0.1) & (np.abs(Y - 0.6) < 0.1), 5e4, 0.0) + np.where((np.abs(X - 0.7) < 0.08) & (np.abs(Y - 0.3) < 0.08), 8e4, 0.0)
k_plate = 150.0                                      # W/(m K); plate edges held at 0 (temperature rise above ambient)
r = it.multigrid(q / k_plate, h, tol=1e-10)
plt.contourf(X, Y, r.x, 30, cmap="inferno"); plt.colorbar(label="temperature rise (K) for a 1 m plate"); plt.title("two heat sources in a plate: steady conduction by multigrid"); plt.gca().set_aspect("equal"); plt.show()
print(f"{m*m} unknowns in {r.iterations} V-cycles; hottest point {r.x.max():.1f} K above the edges")"""),
    md(r"""
Two heat sources in a conducting plate with cooled edges: −k∇²T = q, the 5-point Laplacian on a 63 × 63 grid,
solved by multigrid in a dozen V-cycles. Direct elimination of this banded system would take about n × m² =
10⁷ flops per solve; multigrid's cost is a small multiple of the 4000 unknowns - and the gap widens with
every refinement.
"""),
]

NOTEBOOKS["06_eigenvalues_and_the_svd"] = [
    md(r"""
# 06 · Eigenvalue problems and the SVD

Eigenvalues are the natural frequencies of structures, the stability of equilibria and the growth rates of
modes; singular values measure conditioning, rank and the information in data. This notebook builds the
eigenvalue algorithms from the power method to the shifted QR algorithm that every library uses, then the SVD
and what it is for: condition numbers, rank-deficient least squares, low-rank approximation and principal
components. The application is the vibration of a multi-storey building.
"""),
    setup_cell(["from engnumeric import eigen, linalg as la, floating as fl"]),
    md("## The power method and its relatives"),
    code(r"""rng = np.random.default_rng(3)
Q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
S = Q @ np.diag([10.0, 9.0, 5, 3, 2, 1, -1, -4]) @ Q.T
pw = eigen.power_iteration(S, tol=1e-14)
inv = eigen.inverse_iteration(S, shift=2.9)
rqi = eigen.rayleigh_quotient_iteration(S, rng.normal(size=8))
print(f"power iteration: lambda = {pw.x[0]:.12f} in {pw.iterations} iterations (rate (9/10)^2 = 0.81 per step)")
print(f"inverse iteration with shift 2.9: lambda = {inv.x[0]:.12f} in {inv.iterations} iterations (rate |2.9 - 3|/|2.9 - 2| = 0.11)")
print(f"Rayleigh-quotient iteration: lambda = {rqi.x[0]:.12f} in {rqi.iterations} iterations; errors {['%.0e' % abs(v - rqi.x[0]) for v in rqi.history[:-1]]}")
plt.semilogy(np.abs(np.array(pw.history) - 10), label="power"); plt.semilogy(np.abs(np.array(inv.history) - 3), label="inverse, shift 2.9"); plt.xlabel("iteration"); plt.ylabel("eigenvalue error"); plt.legend(); plt.show()"""),
    md(r"""
The power method multiplies by A and normalises; the component along the dominant eigenvector wins at the rate
|λ₂/λ₁| (squared for the Rayleigh quotient of a symmetric matrix). Inverse iteration applies the same idea to
(A − σI)⁻¹ and converges to the eigenvalue nearest the shift at the rate |λ − σ|/|λ' − σ|; updating the shift
to the current Rayleigh quotient gives cubic convergence - three or four iterations to machine precision.

## The QR algorithm
"""),
    code(r"""A = rng.normal(size=(10, 10))
H, Qh = eigen.hessenberg(A)
print("Hessenberg form: zeros below the subdiagonal:", np.max(np.abs(np.tril(H, -2))) == 0, "; Q H Q^T = A to", f"{np.max(np.abs(Qh @ H @ Qh.T - A)):.1e}")
res = eigen.qr_algorithm(A)
print(f"shifted QR: {res['iterations']} steps for 10 eigenvalues; deflations after steps {res['deflation_steps']}")
ref = np.linalg.eigvals(A)
print("largest distance to numpy's eigenvalues:", f"{max(np.min(np.abs(ref - v)) for v in res['eigenvalues']):.1e}")
G = Q[:5, :5] @ np.diag([5.0, 4.0, 3.0, 2.0, 1.0]) @ np.linalg.inv(Q[:5, :5])
print(f"eigenvalues 5, 4, 3, 2, 1: unshifted QR needs {eigen.qr_algorithm(G, shift='none')['iterations']} steps, Wilkinson-shifted {eigen.qr_algorithm(G)['iterations']}")"""),
    md(r"""
The QR algorithm factors A = QR and forms RQ = QᵀAQ: a similarity transformation, so the eigenvalues are kept,
and the iterates converge to triangular form with the eigenvalues on the diagonal. Three refinements make it
practical: reduce to Hessenberg form first (each step then costs O(n²)), shift by an estimate of an eigenvalue
(Wilkinson's shift from the trailing 2 × 2 block gives quadratic convergence), and deflate as soon as a
subdiagonal entry becomes negligible. The result: about three steps per eigenvalue, against hundreds for the
unshifted algorithm when eigenvalues are close in ratio.

## Symmetric matrices: Jacobi's method and Gershgorin's discs
"""),
    code(r"""Sm = A + A.T
je = eigen.jacobi_eigen(Sm)
print(f"Jacobi: {je['sweeps']} sweeps; off-diagonal norm per sweep {['%.1e' % v for v in je['off_history']]}")
print("eigenvalues:", np.round(je["eigenvalues"], 6))
for c, r in eigen.gershgorin(Sm)[:3]:
    print(f"  Gershgorin disc centre {c:6.2f}, radius {r:5.2f}")"""),
    md(r"""
Jacobi's method annihilates the off-diagonal entries one plane rotation at a time; each sweep reduces the
off-diagonal norm, quadratically once it is small. It is slower than QR but exceptionally accurate and
naturally parallel. Gershgorin's discs - centred on the diagonal entries with the off-diagonal row sums as
radii - locate every eigenvalue before any computation, a useful sanity check.

## Engineering: the modes of a building
"""),
    code(r"""m_floor = np.array([2.0, 2.0, 2.0, 1.5]) * 1e5            # kg, floors 1..4
k_story = np.array([4.0, 4.0, 3.0, 2.0]) * 1e8             # N/m, storey stiffnesses
n = 4
K = np.zeros((n, n))
for i in range(n):
    K[i, i] += k_story[i]
    if i + 1 < n:
        K[i, i] += k_story[i + 1]; K[i, i + 1] = K[i + 1, i] = -k_story[i + 1]
Minv_half = np.diag(1 / np.sqrt(m_floor))
lam = eigen.jacobi_eigen(Minv_half @ K @ Minv_half)
freq = np.sqrt(lam["eigenvalues"]) / (2 * np.pi)
shapes = Minv_half @ lam["eigenvectors"]
print("natural frequencies (Hz):", np.round(freq, 3))
for j in range(n):
    plt.plot(np.r_[0, shapes[:, j] / np.max(np.abs(shapes[:, j]))], range(n + 1), "o-", label=f"mode {j + 1}: {freq[j]:.2f} Hz")
plt.xlabel("normalised floor displacement"); plt.ylabel("floor"); plt.legend(); plt.title("mode shapes of a four-storey shear building"); plt.show()"""),
    md(r"""
A shear building has one horizontal degree of freedom per floor: K v = ω² M v. With the diagonal mass matrix
the problem becomes a standard symmetric one, M^(-1/2) K M^(-1/2), whose eigenvalues are ω² and whose
eigenvectors (rescaled) are the mode shapes: the first sways all floors together, the higher ones reverse
direction up the height. An earthquake whose frequency content sits near 2 Hz would excite the first mode.

## The SVD: conditioning, rank and low-rank approximation
"""),
    code(r"""x = np.linspace(0, 1, 60); y = np.linspace(0, 1, 80)
Xg, Yg = np.meshgrid(x, y, indexing="ij")
F = 1 / (1 + 10 * ((Xg - 0.5) ** 2 + (Yg - 0.4) ** 2)) + np.exp(-((Xg - 0.3) ** 2 + (Yg - 0.7) ** 2 + 1.4 * (Xg - 0.3) * (Yg - 0.7)) / 0.02)   # not separable
U, s, Vt = eigen.svd(F)
print("singular values 1-12:", ["%.1e" % v for v in s[:12]])
fig, axes = plt.subplots(1, 4, figsize=(12, 3))
for ax, k in zip(axes, (1, 3, 8, 16)):
    Fk = eigen.low_rank(F, k)
    ax.imshow(Fk.T, origin="lower", cmap="viridis"); ax.set_title(f"rank {k}: error {np.linalg.norm(F - Fk, 2):.1e}"); ax.axis("off")
plt.tight_layout(); plt.show()
print(f"storage: full {F.size} numbers, rank 16 {16 * (60 + 80 + 1)}; condition number of the Hilbert matrix (n = 6) from the SVD: {eigen.cond2(la.hilbert(6)):.3e}")"""),
    md(r"""
The SVD writes any matrix as a sum of rank-one layers ordered by importance. Truncating after k terms gives
the best rank-k approximation (Eckart-Young), with error equal to the first discarded singular value. For a
smooth but non-separable field the singular values decay geometrically, so a few layers capture nearly
everything: the rank-16 approximation stores less than half the numbers and is accurate to the size of the
seventeenth singular value. The ratio of the largest to smallest singular
value is the 2-norm condition number, and small singular values identify the directions in which a problem is
nearly singular.

## Principal components of sensor data
"""),
    code(r"""t = np.linspace(0, 10, 500)
latent = np.column_stack([np.sin(t), 0.4 * np.cos(3 * t)])
mixing = rng.normal(size=(2, 6))
X = latent @ mixing + 0.05 * rng.normal(size=(500, 6))       # six sensors driven by two underlying signals
p = eigen.pca(X)
print("explained variance ratio by component:", np.round(p["explained_ratio"], 4))
print(f"two components explain {100 * p['explained_ratio'][:2].sum():.2f} % of the variance of six sensors")"""),
    md(r"""
Six sensors driven by two underlying signals plus noise: the SVD of the centred data finds that two
components carry 99.6 % of the variance and the remaining four, each at the noise level, the rest. Principal component analysis is the SVD applied
to data - dimension reduction, sensor fault detection and model identification all start here.
"""),
]

NOTEBOOKS["07_interpolation_and_approximation"] = [
    md(r"""
# 07 · Interpolation and approximation

Tables, measurements and expensive models give values at points; engineering needs values in between, smooth
curves, derivatives and integrals. This notebook contrasts the ways of filling the gaps - polynomials in
barycentric form, Chebyshev interpolation, splines with their end conditions, B-splines, monotone cubic
interpolation, the best uniform approximation by the Remez algorithm, and radial basis functions for
scattered data - and asks of each: how accurate, how stable, and does it respect the shape of the data?
"""),
    setup_cell(["from scipy import interpolate as si", "from engnumeric import approx, datasets"]),
    md("## Polynomial interpolation and the Runge phenomenon"),
    code(r"""runge = lambda t: 1 / (1 + 25 * t**2)                # noqa: E731
tt = np.linspace(-1, 1, 2001)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for n in (11, 21):
    xe, xc = np.linspace(-1, 1, n), approx.chebyshev_points(n)
    axes[0].plot(tt, approx.barycentric(xe, runge(xe))(tt), label=f"equispaced, n = {n}")
    axes[1].plot(tt, approx.barycentric(xc, runge(xc))(tt), label=f"Chebyshev, n = {n}")
for ax in axes:
    ax.plot(tt, runge(tt), "k--", lw=1); ax.set_ylim(-1, 2); ax.legend()
plt.show()
for n in (11, 21, 41, 81):
    xe, xc = np.linspace(-1, 1, n), approx.chebyshev_points(n)
    ee = np.max(np.abs(approx.barycentric(xe, runge(xe))(tt) - runge(tt)))
    ec = np.max(np.abs(approx.barycentric(xc, runge(xc))(tt) - runge(tt)))
    print(f"n = {n:2d}: equispaced error {ee:9.2e} (Lebesgue constant {approx.lebesgue_constant(xe):9.2e}), Chebyshev error {ec:.2e} (Lebesgue {approx.lebesgue_constant(xc):.2f})")"""),
    md(r"""
Interpolating Runge's function at equispaced points diverges near the ends as the degree grows; at Chebyshev
points - clustered towards the ends like the projections of equally spaced points on a circle - it converges
geometrically. The Lebesgue constant explains why: it bounds how much worse than the best approximation an
interpolant can be, and it grows like 2ⁿ for equispaced points but only like (2/π) log n for Chebyshev points.
Evaluated in the barycentric form, polynomial interpolation of degree 80 is perfectly stable.

## Chebyshev series and Clenshaw's recurrence
"""),
    code(r"""f = lambda t: np.exp(t) * np.sin(5 * t)             # noqa: E731
for n in (8, 16, 24, 32):
    c = approx.chebyshev_coefficients(f, n)
    print(f"{n:2d} terms: max error {np.max(np.abs(approx.clenshaw(c, tt) - f(tt))):.1e}; last coefficient {abs(c[-1]):.1e}")
c = approx.chebyshev_coefficients(f, 40)
plt.semilogy(np.abs(c), "o"); plt.xlabel("k"); plt.ylabel("|c_k|"); plt.title("Chebyshev coefficients decay geometrically for smooth functions"); plt.show()"""),
    md(r"""
Expanded in Chebyshev polynomials, a smooth function's coefficients decay geometrically, and the size of the
last coefficient is a reliable error estimate: truncate when it reaches machine precision. Clenshaw's
recurrence evaluates the series stably - this is how libraries such as Chebfun represent functions.

## Cubic splines and their end conditions
"""),
    code(r"""xk = np.linspace(0, 2 * np.pi, 9); yk = np.sin(xk)
xs = np.linspace(0, 2 * np.pi, 400)
for bc, extra in (("natural", {}), ("clamped", {"slopes": (1.0, 1.0)}), ("not-a-knot", {}), ("periodic", {})):
    s = approx.CubicSpline(xk, yk, bc, **extra)
    print(f"{bc:<11}: max error {np.max(np.abs(s(xs) - np.sin(xs))):.2e}; S''(0) = {float(s(0.0, 2)):+.3f} (true 0); integral {s.integral():+.2e} (true 0)")
errs = []
for m in (8, 16, 32, 64):
    xm = np.linspace(0, 2 * np.pi, m + 1)
    errs.append(np.max(np.abs(approx.CubicSpline(xm, np.sin(xm), "clamped", (1.0, 1.0))(xs) - np.sin(xs))))
print("clamped spline errors under refinement:", ["%.1e" % e for e in errs], "-> ratios", np.round(np.array(errs[:-1]) / np.array(errs[1:]), 1))"""),
    md(r"""
A cubic spline is piecewise cubic with continuous first and second derivatives; the two remaining conditions
at the ends distinguish the variants. "Natural" forces S″ = 0 at the ends; "clamped" uses known slopes;
"not-a-knot" makes the first two and last two pieces one cubic; "periodic" matches the ends. Here sin″ vanishes
at 0 and 2π, so the natural condition happens to be exact and the natural and periodic splines do best; in
general a natural spline is only second-order accurate near the ends, because forcing S″ = 0 where f″ ≠ 0
costs accuracy there. On nine points not-a-knot is the least accurate - it spends its freedom on the interior -
and with correct end conditions the error falls like h⁴, sixteen times per halving.

## Shape preservation: a wind-turbine power curve
"""),
    code(r"""pc = pd.read_csv(datasets.path("power_curve.csv"), comment="#")
v, P = pc.wind_m_s.to_numpy(), pc.power_kW.to_numpy()
vv = np.linspace(0, 26, 1001)
spl, mono = approx.CubicSpline(v, P, "not-a-knot"), approx.pchip(v, P)
plt.plot(v, P, "ko", ms=4, label="manufacturer table"); plt.plot(vv, spl(vv), label="cubic spline"); plt.plot(vv, mono(vv), label="PCHIP (monotone)")
plt.xlim(0, 26); plt.xlabel("wind speed (m/s)"); plt.ylabel("power (kW)"); plt.legend(); plt.show()
print(f"cubic spline: max {spl(vv).max():.1f} kW (rated 2000), min {spl(vv).min():.1f} kW; PCHIP: max {mono(vv).max():.1f}, min {mono(vv).min():.1f}")
print(f"PCHIP agrees with SciPy's PchipInterpolator to {np.max(np.abs(mono(vv) - si.PchipInterpolator(v, P)(vv))):.1e}")"""),
    md(r"""
A power curve rises and then saturates at rated power, with a jump to zero at cut-out. A cubic spline, smooth
by construction, overshoots rated power and dips below zero near cut-in and cut-out - an annual-energy
calculation would credit the turbine with power it cannot produce. PCHIP chooses its slopes so that monotone
data stay monotone and local extrema are not invented, at the price of a discontinuous second derivative.

## B-splines, minimax and scattered data
"""),
    code(r"""kn = approx.clamped_knots(np.linspace(0, 1, 7), 3)
tb = np.linspace(0, 1, 300)
for i in range(len(kn) - 4):
    plt.plot(tb, approx.bspline_basis(kn, 3, i, tb))
plt.title("cubic B-spline basis: local support, partition of unity"); plt.show()
rz = approx.remez(np.sqrt, 4, 0.25, 1.0)
cc = approx.chebyshev_coefficients(np.sqrt, 5, 0.25, 1.0)
xq = np.linspace(0.25, 1, 2001)
print(f"sqrt on [1/4, 1] by degree-4 polynomials: minimax error {rz['max_error']:.2e} (Remez, {rz['iterations']} iterations), Chebyshev interpolation {np.max(np.abs(approx.clenshaw(cc, xq, 0.25, 1.0) - np.sqrt(xq))):.2e}")
rng = np.random.default_rng(7)
pts = rng.uniform(0, 1, (60, 2)); z = np.sin(3 * pts[:, 0]) * np.cos(2 * pts[:, 1])
s_rbf = approx.rbf(pts, z, "thin_plate")
G = np.column_stack([g.ravel() for g in np.meshgrid(np.linspace(0.15, 0.85, 50), np.linspace(0.15, 0.85, 50))])
err = np.abs(s_rbf(G) - np.sin(3 * G[:, 0]) * np.cos(2 * G[:, 1]))
print(f"thin-plate RBF through 60 scattered points: inside the data (x, y in [0.15, 0.85]) max error {err.max():.1e}, RMS {np.sqrt(np.mean(err**2)):.1e}")"""),
    md(r"""
B-splines are the basis behind splines in CAD: each basis function lives on only k + 1 knot intervals, so
moving one control point changes the curve only locally, and they sum to one. The Remez exchange algorithm
finds the polynomial of given degree with the smallest maximum error - the equioscillating best approximation
used to implement √x and eˣ in math libraries - a modest improvement on Chebyshev interpolation, which is
near-best. Radial basis functions interpolate data scattered in any number of dimensions, where grids and
splines do not apply.
"""),
]

NOTEBOOKS["08_least_squares_and_data_fitting"] = [
    md(r"""
# 08 · Least squares and data fitting

Measurements outnumber parameters, so models are fitted by least squares: minimise the sum of squared
residuals. For linear models this is a linear-algebra problem whose conditioning decides the method -
normal equations, QR or SVD. For nonlinear models it is an optimisation solved by Gauss-Newton and
Levenberg-Marquardt, and the Jacobian at the solution gives the parameters' uncertainties. The applications
are a tensile test (Ramberg-Osgood) and reaction kinetics with an ODE model inside the fit.
"""),
    setup_cell(
        [
            "from scipy import optimize as sopt",
            "from engnumeric import linalg as la, eigen, optimize as opt, ode, datasets",
        ]
    ),
    md("## Three ways to solve a linear least-squares problem"),
    code(r"""rng = np.random.default_rng(11)
x = np.linspace(0, 1, 50)
for deg in (3, 8, 14):
    V = np.vander(x, deg + 1)
    c_true = rng.normal(size=deg + 1)
    y = V @ c_true
    try:
        ne = f"{np.max(np.abs(la.lstsq_normal(V, y) - c_true)):.1e}"
    except ValueError:
        ne = "Cholesky fails: A^T A is numerically indefinite"
    c_qr = la.lstsq_qr(V, y)["x"]
    U, s, Vt = eigen.svd(V)
    c_svd = Vt.T @ ((U.T @ y) / s)
    print(f"degree {deg:2d}: cond(V) = {s[0] / s[-1]:.1e}; coefficient errors - normal equations {ne}, QR {np.max(np.abs(c_qr - c_true)):.1e}, SVD {np.max(np.abs(c_svd - c_true)):.1e}")"""),
    md(r"""
Fitting a polynomial in the monomial basis gives a Vandermonde matrix whose condition number explodes with
the degree. The normal equations AᵀA x = Aᵀb square it: once κ² exceeds 1/ε ≈ 10¹⁶ the computed AᵀA is
not even positive definite and Cholesky refuses it, while QR (Householder) still delivers the coefficients to
about κε. The SVD is comparable to QR - both stay within the κε bound, and their last digits vary with
the machine's BLAS library - and it also reveals rank deficiency; in practice QR is
the default, the SVD the tool when the problem may be nearly rank deficient - and a better basis (Chebyshev,
orthogonal polynomials) the real cure.

## Nonlinear regression: the Ramberg-Osgood law
"""),
    code(r"""ss = pd.read_csv(datasets.path("stress_strain.csv"), comment="#")
sig, eps = ss.stress_MPa.to_numpy(), ss.strain.to_numpy()
E = 200e3
model = lambda p: sig / E + 0.002 * (sig / p[0]) ** p[1]                      # noqa: E731
resid = lambda p: (model(p) - eps) / eps                                      # relative residuals (1 % noise is proportional)
jac = lambda p: np.column_stack([(-0.002 * p[1] / p[0] * (sig / p[0]) ** p[1]) / eps, (0.002 * (sig / p[0]) ** p[1] * np.log(sig / p[0])) / eps])
gn = opt.gauss_newton(resid, [300.0, 8.0], jac)
lm = opt.levenberg_marquardt(resid, [150.0, 3.0], jac)
print(f"Gauss-Newton from (300, 8): sigma_y = {gn.x[0]:.2f} MPa, n = {gn.x[1]:.3f} ({gn.iterations} iterations)")
print(f"Levenberg-Marquardt from (150, 3): sigma_y = {lm.x[0]:.2f} MPa, n = {lm.x[1]:.3f} ({lm.iterations} iterations)")
print(f"SciPy least_squares: {sopt.least_squares(resid, [300.0, 8.0], jac=jac).x}")
Jm = jac(lm.x); r = resid(lm.x)
s2 = r @ r / (len(r) - 2)
cov = s2 * np.linalg.inv(Jm.T @ Jm)
se = np.sqrt(np.diag(cov))
print(f"standard errors: sigma_y +/- {se[0]:.2f} MPa, n +/- {se[1]:.3f}; correlation {cov[0, 1] / (se[0] * se[1]):+.3f}  (true values 350 MPa, 12)")
plt.loglog(sig, eps, "o", label="test"); sg = np.linspace(20, 480, 200); plt.loglog(sg, sg / E + 0.002 * (sg / lm.x[0]) ** lm.x[1], label="Ramberg-Osgood fit"); plt.xlabel("stress (MPa)"); plt.ylabel("strain"); plt.legend(); plt.show()"""),
    md(r"""
Gauss-Newton linearises the model at the current parameters and solves the linear least-squares problem for
the step - fast near the solution but unreliable far from it. Levenberg-Marquardt blends in a steepest-descent
component when steps fail and converges from a much poorer start. The inverse of JᵀJ at the solution, scaled
by the residual variance, is the parameters' covariance matrix: standard errors and correlations come free
with the fit, and the fitted yield stress and exponent sit within about one standard error of the values the
data were generated from.

## An ODE inside the fit: reaction rate constants
"""),
    code(r"""kin = pd.read_csv(datasets.path("reaction_kinetics.csv"), comment="#")
t_obs, data = kin.t_min.to_numpy(), kin[["CA", "CB", "CC"]].to_numpy()

def simulate(k):
    rhs = lambda t, c: np.array([-k[0] * c[0], k[0] * c[0] - k[1] * c[1], k[1] * c[1]])   # noqa: E731
    sol = ode.solve_fixed(rhs, (0.0, 20.0), [1.0, 0.0, 0.0], 0.05, "rk4")
    return sol["y"][::20]                                                                   # every 1 min

res_k = lambda k: (simulate(k) - data).ravel()                                             # noqa: E731
def jac_k(k, h=1e-6):
    r0 = res_k(k)
    return np.column_stack([(res_k(k + h * np.eye(2)[j]) - r0) / h for j in range(2)])

fit = opt.levenberg_marquardt(res_k, [0.3, 0.1], jac_k, tol=1e-8)          # a difference Jacobian limits the attainable tolerance
print(f"k1 = {fit.x[0]:.4f} /min, k2 = {fit.x[1]:.4f} /min in {fit.iterations} iterations, converged: {fit.converged} (true 0.8 and 0.25)")
Jk = jac_k(fit.x); rk = res_k(fit.x); covk = rk @ rk / (rk.size - 2) * np.linalg.inv(Jk.T @ Jk)
print(f"standard errors: {np.sqrt(np.diag(covk))}")
sim = simulate(fit.x)
for j, name in enumerate(("A", "B", "C")):
    plt.plot(t_obs, data[:, j], "o", color=f"C{j}"); plt.plot(t_obs, sim[:, j], color=f"C{j}", label=name)
plt.xlabel("t (min)"); plt.ylabel("concentration (mol/L)"); plt.legend(); plt.show()"""),
    md(r"""
When the model is the solution of a differential equation, each residual evaluation integrates the ODE, and
the Jacobian comes from finite differences of the simulations. The fitted rate constants land within a few
standard errors of the generating values, and the intermediate B - which rises and falls - is what makes the
two constants identifiable: with only A measured, k₂ could not be estimated at all.

## Weighted least squares
"""),
    code(r"""xw = np.linspace(0, 10, 40)
sigma = 0.1 + 0.2 * xw                                     # measurement error growing with x
A = np.column_stack([np.ones_like(xw), xw])
Aw = A / sigma[:, None]
ols_fits, wls_fits = [], []
for _ in range(2000):                                      # many repeats of the experiment
    yw = 2.0 + 0.5 * xw + sigma * rng.normal(size=xw.size)
    ols_fits.append(la.lstsq_qr(A, yw)["x"]); wls_fits.append(la.lstsq_qr(Aw, yw / sigma)["x"])
ols_fits, wls_fits = np.array(ols_fits), np.array(wls_fits)
print(f"over 2000 repeats (true intercept 2, slope 0.5):")
print(f"  ordinary LS: intercept 2 +/- {ols_fits[:, 0].std():.3f}, slope 0.5 +/- {ols_fits[:, 1].std():.4f}")
print(f"  weighted LS: intercept 2 +/- {wls_fits[:, 0].std():.3f}, slope 0.5 +/- {wls_fits[:, 1].std():.4f}")
print(f"  WLS covariance formula predicts +/- {np.sqrt(np.linalg.inv(Aw.T @ Aw)[0, 0]):.3f} and {np.sqrt(np.linalg.inv(Aw.T @ Aw)[1, 1]):.4f}")"""),
    md(r"""
When the measurement errors differ, each residual should be divided by its standard deviation before
squaring: precise points then count for more. Weighted least squares is ordinary least squares on the scaled
system. Any single experiment can favour either estimate by luck, so the comparison is made over many repeats:
the weighted estimates scatter much less - above all the intercept, which the precise points near x = 0
determine - and the covariance (AᵀWA)⁻¹ predicts that scatter.
"""),
]

NOTEBOOKS["09_fourier_analysis_and_the_fft"] = [
    md(r"""
# 09 · Fourier analysis and the FFT

The discrete Fourier transform turns a sampled signal into its frequency content; the fast Fourier transform
computes it in O(n log n) instead of O(n²) and is one of the most important algorithms ever written. This
notebook builds the FFT (radix-2 and Bluestein's algorithm for any length), then studies what the spectrum of a
finite, sampled signal really shows - resolution, leakage, windows, scalloping and aliasing - on a gearbox
vibration record with a fault signature and a trap. It closes with fast convolution and spectral derivatives.
"""),
    setup_cell(["from engnumeric import fourier as fou, datasets"]),
    md("## The DFT and the FFT"),
    code(r"""rng = np.random.default_rng(5)
x = rng.normal(size=256) + 1j * rng.normal(size=256)
print("DFT from its definition vs numpy:", f"{np.max(np.abs(fou.dft(x) - np.fft.fft(x))):.1e}")
print("radix-2 FFT vs numpy:            ", f"{np.max(np.abs(fou.fft(x) - np.fft.fft(x))):.1e}")
for n in (97, 1000):
    xb = rng.normal(size=n)
    print(f"Bluestein FFT, n = {n:4d} (not a power of 2): relative error {np.max(np.abs(fou.fft(xb) - np.fft.fft(xb))) / np.max(np.abs(np.fft.fft(xb))):.1e}")
for n in (1024, 2**16, 2**20):
    print(f"n = {n:8d}: DFT ~ n^2 = {n**2:.1e} complex multiply-adds, FFT ~ (n/2) log2 n = {n / 2 * np.log2(n):.1e} butterflies ({n**2 / (n / 2 * np.log2(n)):.0f}x fewer)")"""),
    md(r"""
Cooley and Tukey's radix-2 FFT splits the transform into its even and odd samples, recursively: after
reordering the input by bit reversal, log₂ n stages of "butterflies" combine pairs of half-length transforms.
For a million points that is a hundred thousand times less work than the definition. Bluestein's algorithm
rewrites a transform of any length as a convolution, which power-of-two FFTs compute - so every length costs
O(n log n).

## Resolution, leakage and windows
"""),
    code(r"""fs = 1000.0; t = np.arange(1000) / fs
tone = 2.0 * np.sin(2 * np.pi * 50.5 * t) + 0.02 * np.sin(2 * np.pi * 80 * t)       # a strong tone between bins and a weak one
fig, ax = plt.subplots(figsize=(9, 4))
for w in ("rectangular", "hann", "flattop"):
    f_, a_ = fou.amplitude_spectrum(tone, 1 / fs, w)
    ax.semilogy(f_, a_, label=f"{w}: peak {a_.max():.3f}")
ax.set_xlim(20, 120); ax.set_ylim(1e-6, 5); ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("amplitude"); ax.legend(); plt.show()
print("true amplitudes: 2.0 at 50.5 Hz (between bins), 0.02 at 80 Hz")"""),
    md(r"""
A 1 s record has 1 Hz resolution; a tone at 50.5 Hz falls between bins and "leaks" into all of them. With no
window (rectangular) the leakage decays only like 1/k and buries the weak 80 Hz tone, and the peak reads 36 %
low (scalloping). The Hann window's leakage falls like 1/k³ and reveals the weak tone; the flat-top window
reads amplitudes to a fraction of a percent at the cost of a broad peak. Choosing a window is choosing between
resolution, dynamic range and amplitude accuracy.

## Aliasing
"""),
    code(r"""for f_true in (100, 400, 600, 900, 1100):
    print(f"a {f_true:4d} Hz tone sampled at 1 kHz appears at {fou.alias_frequency(f_true, 1000.0):5.0f} Hz")
tt = np.linspace(0, 0.01, 1000); ts = np.arange(0, 0.0101, 1e-3)
plt.plot(tt * 1e3, np.sin(2 * np.pi * 900 * tt), lw=0.8, label="900 Hz signal"); plt.plot(ts * 1e3, np.sin(2 * np.pi * 900 * ts), "o-", label="samples at 1 kHz (look like 100 Hz)")
plt.xlabel("t (ms)"); plt.legend(); plt.show()"""),
    md(r"""
Sampling at fs cannot distinguish frequencies that differ by multiples of fs: everything above the Nyquist
frequency fs/2 folds back into [0, fs/2]. Once sampled, an aliased component is indistinguishable from a real
one - which is why data loggers filter out high frequencies before sampling.

## A gearbox vibration record
"""),
    code(r"""gv = pd.read_csv(datasets.path("gearbox_vibration.csv"), comment="#")
dt = gv.t_s.iloc[1] - gv.t_s.iloc[0]
f_, a_ = fou.amplitude_spectrum(gv.accel_g.to_numpy(), dt, "hann")
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(f_, a_); axes[0].set_xlabel("frequency (Hz)"); axes[0].set_ylabel("amplitude (g)"); axes[0].set_title(f"spectrum, resolution {f_[1]:.2f} Hz")
axes[1].plot(f_, a_, "o-", ms=3); axes[1].set_xlim(540, 610); axes[1].set_xlabel("frequency (Hz)"); axes[1].set_title("around the gear mesh")
plt.tight_layout(); plt.show()
peaks = sorted([(a_[i], f_[i]) for i in range(1, len(a_) - 1) if a_[i] > a_[i - 1] and a_[i] > a_[i + 1] and a_[i] > 0.05], reverse=True)
for amp, fr in peaks:
    print(f"  peak at {fr:7.2f} Hz: {amp:.3f} g")"""),
    md(r"""
The spectrum shows the shaft at 25 Hz, the 23-tooth gear mesh at 575 Hz, and sidebands at 575 ± 25 Hz - the
signature of a damaged tooth modulating the mesh once per revolution. But there is a fourth peak at 598 Hz,
just below the upper sideband, that no gear produces: it is the 1450 Hz bearing tone, folded to 2048 − 1450 =
598 Hz because the logger's anti-alias filter was off (as the file's header admits). With a 2 s record the
0.5 Hz resolution separates it from the 600 Hz sideband; with a 0.25 s record the two would merge and the
fault would look worse than it is.

## Fast convolution and spectral derivatives
"""),
    code(r"""sig = gv.accel_g.to_numpy()[:2048]
kernel = np.ones(21) / 21                                   # a moving-average filter
print(f"FFT convolution vs numpy.convolve: {np.max(np.abs(fou.convolve(sig, kernel) - np.convolve(sig, kernel))):.1e} (cost n log n instead of n m)")
for n in (8, 16, 32, 64):
    xp = 2 * np.pi * np.arange(n) / n
    u = np.exp(np.sin(xp))
    err_s = np.max(np.abs(fou.spectral_derivative(u, 2 * np.pi) - np.cos(xp) * u))
    err_fd = np.max(np.abs((np.roll(u, -1) - np.roll(u, 1)) / (2 * 2 * np.pi / n) - np.cos(xp) * u))
    print(f"n = {n:2d}: spectral derivative error {err_s:.1e}, central difference {err_fd:.1e}")"""),
    md(r"""
Convolution in time is multiplication in frequency, so filtering by FFT costs O(n log n) whatever the filter
length. And differentiating a periodic function by multiplying its Fourier coefficients by ik is
exponentially accurate: 32 points give 13 digits where the central difference gives 2. This spectral accuracy
is the basis of the spectral methods for PDEs (notebook 14 uses its Chebyshev cousin).
"""),
]

NOTEBOOKS["10_numerical_differentiation_and_integration"] = [
    md(r"""
# 10 · Numerical differentiation and integration

Differentiation amplifies noise and rounding; integration smooths them. This notebook treats both with the
same questions: what is the order of the error, where does rounding take over, and how can the result be
improved by extrapolation or by a better choice of points? It covers finite differences on any stencil, the
optimal step, Richardson extrapolation, the complex step and automatic differentiation; then Newton-Cotes,
Romberg, Gaussian quadrature built from an eigenvalue problem, adaptive Gauss-Kronrod, double-exponential
quadrature for singularities, and quasi-Monte Carlo in many dimensions. The application is the flow rate
through a pipe from its velocity profile.
"""),
    setup_cell(
        [
            "from scipy import integrate as sint",
            "from engnumeric import differentiation as dif, quadrature as q, floating as fl",
        ]
    ),
    md("## Finite differences and the optimal step"),
    code(r"""print("5-point first-derivative weights:", dif.fd_weights(0, [-2, -1, 0, 1, 2], 1))
print("uneven stencil (0, 0.5, 1.2) at x = 0.3:", np.round(dif.fd_weights(0.3, [0.0, 0.5, 1.2], 1), 6))
hs = np.logspace(-14, 0, 200)
for scheme, pts, label in (("forward", None, "forward (order 1)"), ("central", None, "central (order 2)"), ("central", 5, "5-point (order 4)")):
    err = [abs(dif.finite_difference(np.sin, 1.0, h, scheme, points=pts) - np.cos(1.0)) + 1e-18 for h in hs]
    plt.loglog(hs, err, label=f"{label}: best {min(err):.0e} at h = {hs[int(np.argmin(err))]:.0e}")
plt.xlabel("h"); plt.ylabel("error"); plt.legend(); plt.title("truncation error falls with h, round-off error grows as 1/h"); plt.show()
print("optimal steps eps^(1/(p+1)):", {p: f"{dif.optimal_step(p):.0e}" for p in (1, 2, 4)})"""),
    md(r"""
Fornberg's algorithm gives the weights of a difference formula on any set of points. The error of a formula
of order p is truncation Chʳ plus round-off ε/h: the total is V-shaped on a log-log plot, with its minimum near
h = ε^(1/(p+1)) - 10⁻⁸ for forward differences (8 digits), 6×10⁻⁶ for central (11 digits), 10⁻³ for the
5-point formula (13 digits). No choice of h does better, because the subtraction f(x + h) − f(x − h) loses
digits to cancellation.

## Richardson extrapolation, the complex step and automatic differentiation
"""),
    code(r"""f = lambda x: np.exp(x) / np.sqrt(np.sin(x) ** 3 + np.cos(x) ** 3)            # Squire and Trapp's test function
exact = 4.05342789389862
rd = dif.richardson_derivative(f, 1.5, h=0.1, levels=6)
print(f"Richardson (6 levels): {rd['value']:.14f}, error {abs(rd['value'] - exact):.1e}")
for h in (1e-4, 1e-10, 1e-20, 1e-200):
    print(f"complex step h = {h:.0e}: {dif.complex_step(f, 1.5, h):.14f}")
fad = lambda x: dif.exp(x) / dif.sqrt(dif.sin(x) ** 3 + dif.cos(x) ** 3)        # the same function written with AD-aware operations
print(f"forward-mode AD (dual numbers): {dif.derivative(fad, 1.5):.14f}")
rosen = lambda v: sum((1 - v[i]) ** 2 + 100 * (v[i + 1] - v[i] ** 2) ** 2 for i in range(len(v) - 1))
val, grad = dif.gradient_reverse(rosen, np.full(6, 0.5))
print(f"reverse-mode AD: Rosenbrock (n = 6) at 0.5: value {val}, gradient {grad}")"""),
    md(r"""
Richardson extrapolation combines differences at h, h/2, h/4... to cancel the h², h⁴... error terms. The complex
step f′(x) ≈ Im f(x + ih)/h involves no subtraction, so h can be 10⁻²⁰⁰ and the result is exact to rounding.
Automatic differentiation goes further: it propagates derivatives through every arithmetic operation exactly.
Forward mode (dual numbers) costs one pass per input variable; reverse mode (backpropagation) computes the
whole gradient of a scalar function in one backward pass - the reason large models can be trained.

## Newton-Cotes, Romberg and Gauss
"""),
    code(r"""g = lambda x: np.exp(x) * np.cos(x)                 # noqa: E731
exact_g = (np.exp(np.pi / 2) - 1) / 2                     # integral over [0, pi/2]
for n in (4, 8, 16, 32):
    print(f"n = {n:2d}: trapezoid {abs(q.composite(g, 0, np.pi / 2, n, 'trapezoid') - exact_g):.1e}, Simpson {abs(q.composite(g, 0, np.pi / 2, n, 'simpson') - exact_g):.1e}, Gauss-Legendre ({n} points) {abs(q.gauss_legendre(g, 0, np.pi / 2, n) - exact_g):.1e}")
R = q.romberg(g, 0, np.pi / 2, 6)
print("Romberg diagonal errors:", ["%.1e" % abs(R[i, i] - exact_g) for i in range(6)])
x, w = q.gauss(5, "legendre")
print("5-point Gauss-Legendre nodes (eigenvalues of the Jacobi matrix):", np.round(x, 10))"""),
    md(r"""
The trapezoid rule is second order, Simpson fourth; Romberg's table extrapolates the trapezoid results to
orders 6, 8, 10... Gaussian quadrature chooses the points too, and n points integrate polynomials of degree
2n − 1 exactly - eight points already give machine precision here. Golub and Welsch showed the nodes and
weights are the eigenvalues and first eigenvector components of a symmetric tridiagonal matrix built from the
orthogonal polynomials' recurrence, which is how every Gauss rule in the library is computed.

## Adaptivity and singularities
"""),
    code(r"""peak = lambda x: 1 / ((x - 0.3) ** 2 + 1e-4) + 1 / ((x - 0.8) ** 2 + 4e-4)
ad = q.adaptive(peak, 0, 1, tol=1e-10)
print(f"adaptive Gauss-Kronrod: {ad['value']:.12f} (error estimate {ad['error']:.1e}) with {ad['evaluations']} evaluations on {len(ad['intervals'])} intervals; SciPy quad {sint.quad(peak, 0, 1, limit=200, epsabs=1e-12)[0]:.12f}")
widths = [b - a for a, b in ad["intervals"]]
mids = [(a + b) / 2 for a, b in ad["intervals"]]
plt.semilogy(mids, widths, "o"); plt.xlabel("x"); plt.ylabel("interval width"); plt.title("adaptive refinement concentrates at the peaks"); plt.show()
for name, fn, a, b, ex in (("log x", np.log, 0, 1, -1.0), ("1/sqrt(x)", lambda x: 1 / np.sqrt(x), 0, 1, 2.0), ("sqrt(1 - x^2)", lambda x: np.sqrt(1 - x * x), 0, 1, np.pi / 4)):
    ts = q.tanh_sinh(fn, a, b)
    print(f"tanh-sinh, {name:<14}: error {abs(ts['value'] - ex):.1e} with {ts['evaluations']} evaluations; Gauss-Legendre (20 points) error {abs(q.gauss_legendre(fn, a, b, 20) - ex):.1e}")"""),
    md(r"""
A globally adaptive integrator keeps the interval with the largest error estimate (the difference between the
7-point Gauss and 15-point Kronrod rules, which share points) and bisects it, until the total estimate meets
the tolerance: the work concentrates where the integrand is difficult. Endpoint singularities defeat Gaussian
rules, which assume smoothness; the tanh-sinh substitution makes the transformed integrand decay doubly
exponentially at the ends, and the plain trapezoid rule then converges almost as fast as for a smooth function.

## Engineering: flow through a pipe from its velocity profile
"""),
    code(r"""R_pipe, U_max = 0.05, 2.0                                  # m, m/s
u = lambda r: U_max * (1 - r / R_pipe) ** (1 / 7)            # turbulent 1/7 power law: infinite slope at the wall
flow = lambda r: 2 * np.pi * r * u(r)
exact_Q = 2 * np.pi * U_max * R_pipe**2 * 49 / 120           # closed form of the 1/7 power-law integral
print(f"exact flow rate {exact_Q * 1000:.6f} L/s")
for n in (6, 10, 20, 40):
    print(f"  Gauss-Legendre {n:2d} points: error {abs(q.gauss_legendre(flow, 0, R_pipe, n) - exact_Q) / exact_Q:.1e}   Simpson {n:2d} intervals: {abs(q.composite(flow, 0, R_pipe, n, 'simpson') - exact_Q) / exact_Q:.1e}")
ts = q.tanh_sinh(lambda r: 2 * np.pi * r * U_max * (1 - r / R_pipe) ** (1 / 7), 0, R_pipe)
print(f"  tanh-sinh: relative error {abs(ts['value'] - exact_Q) / exact_Q:.1e} with {ts['evaluations']} evaluations")"""),
    md(r"""
The 1/7 power-law velocity profile of turbulent pipe flow has an infinite derivative at the wall, and every
polynomial-based rule converges slowly - Simpson's error falls only like h^(8/7), and forty Gauss points give
four or five digits. The double-exponential rule, which treats the wall singularity by its change of
variable, reaches machine precision with a few dozen evaluations.

## Many dimensions: Monte Carlo and quasi-Monte Carlo
"""),
    code(r"""d = 8
fprod = lambda X: np.prod(1 + 0.5 * (X - 0.5), axis=1)        # exact integral over the unit cube: 1
for n in (2**8, 2**12, 2**16):
    mc = q.monte_carlo(fprod, d, n, np.random.default_rng(1))
    print(f"N = {n:6d}: Monte Carlo error {abs(mc['value'] - 1):.1e} (standard error {mc['std_error']:.1e}), Halton quasi-Monte Carlo {abs(q.quasi_monte_carlo(fprod, d, n) - 1):.1e}")"""),
    md(r"""
In eight dimensions a product Gauss rule with 10 points per axis needs 10⁸ evaluations; Monte Carlo's error
falls like 1/√N regardless of dimension (the standard error is the honest measure; a single run's error is
partly luck). Quasi-Monte Carlo replaces random points by low-discrepancy sequences that fill the cube more
evenly, and its error falls nearly like 1/N for smooth integrands. In eight dimensions Halton's sequence
starts badly - its coordinates built on the larger primes are poorly spread for small N - but its faster rate
wins: from 4096 to 65536 points its error falls elevenfold against Monte Carlo's fourfold, and at 65536 points
it is several times below Monte Carlo's standard error. Scrambled and Sobol sequences fix the small-N problem.
"""),
]

NOTEBOOKS["11_optimisation"] = [
    md(r"""
# 11 · Optimisation

Design is optimisation: the lightest structure that is strong enough, the cheapest production plan that meets
demand, the parameters that best fit the data. This notebook builds the unconstrained methods from steepest
descent through Newton, trust regions, conjugate gradients and quasi-Newton (BFGS, L-BFGS); then constrained
optimisation (the KKT conditions, penalty and augmented Lagrangian methods, SQP), linear programming by an
interior-point method, and global search for multimodal problems. The engineering design is the classic
minimum-weight tubular column.
"""),
    setup_cell(["from scipy import optimize as sopt", "from engnumeric import optimize as opt, floating as fl"]),
    md("## Steepest descent and its zigzag"),
    code(r"""A = np.diag([1.0, 20.0])
fq = lambda x: 0.5 * x @ A @ x                               # noqa: E731
sd = opt.steepest_descent(fq, [20.0, 1.0], lambda x: A @ x, tol=1e-8, exact_quadratic_A=A)
X, Y = np.meshgrid(np.linspace(-2, 21, 200), np.linspace(-3, 3, 200))
plt.contour(X, Y, 0.5 * (X**2 + 20 * Y**2), 30, cmap="Greys"); H = np.array(sd.history); plt.plot(H[:, 0], H[:, 1], "C3o-", ms=3)
plt.title(f"steepest descent, condition number 20: {sd.iterations} iterations"); plt.show()
print(f"f decreases by ((kappa - 1)/(kappa + 1))^2 = {(19 / 21) ** 2:.3f} per step; Newton would take one step")"""),
    md(r"""
Steepest descent follows the negative gradient, which on an elongated valley points across it rather than
along it: the iterates zigzag, and on a quadratic with condition number κ the error falls only by
((κ − 1)/(κ + 1))² per step. Every better method is a way of using curvature information to point along the
valley.

## Newton, trust regions and quasi-Newton methods
"""),
    code(r"""x0 = [-1.2, 1.0]
runs = {"Newton (line search)": opt.newton(opt.rosenbrock, x0, opt.rosenbrock_grad, opt.rosenbrock_hess),
        "dogleg trust region": opt.trust_region(opt.rosenbrock, x0, opt.rosenbrock_grad, opt.rosenbrock_hess),
        "BFGS": opt.bfgs(opt.rosenbrock, x0, opt.rosenbrock_grad),
        "L-BFGS (m = 7)": opt.lbfgs(opt.rosenbrock, x0, opt.rosenbrock_grad),
        "nonlinear CG (PR+)": opt.nonlinear_cg(opt.rosenbrock, x0, opt.rosenbrock_grad),
        "Nelder-Mead (no gradients)": opt.nelder_mead(opt.rosenbrock, x0)}
X, Y = np.meshgrid(np.linspace(-1.5, 1.5, 300), np.linspace(-0.5, 1.5, 300))
plt.contour(X, Y, (1 - X) ** 2 + 100 * (Y - X**2) ** 2, np.logspace(-1, 3, 20), cmap="Greys")
for name, r in runs.items():
    print(f"{name:<27}: {r.iterations:4d} iterations -> {np.round(r.x, 8)}")
    if r.history:
        H = np.array(r.history); plt.plot(H[:, 0], H[:, 1], ".-", ms=3, label=name)
plt.legend(fontsize=7); plt.title("paths on Rosenbrock's banana valley"); plt.show()
bf = runs["BFGS"]
print("BFGS gradient norms, last steps:", ["%.0e" % g for g in bf.residuals[-6:]], "(superlinear)")"""),
    md(r"""
Newton's method minimises the local quadratic model and converges quadratically, but needs the Hessian and a
safeguard when it is not positive definite (here a multiple of the identity is added until Cholesky succeeds).
A trust region limits the step to where the model is trusted and adjusts the radius by comparing actual and
predicted reduction. BFGS builds a Hessian approximation from gradient differences alone - superlinear
convergence without second derivatives; L-BFGS keeps only the last few updates and scales to millions of
variables. All reach (1, 1); Nelder-Mead gets there without any derivatives, slowly.

## Constraints: KKT conditions, penalties and the augmented Lagrangian
"""),
    code(r"""f = lambda x: x[0] + x[1]                                    # minimise x + y on the circle x^2 + y^2 = 2
h = lambda x: x[0] ** 2 + x[1] ** 2 - 2
pen = opt.penalty(f, [0.5, 0.2], eq=[h], outer=7)
for mu, x, viol in pen["history"]:
    print(f"penalty mu = {mu:8.0f}: x = {np.round(x, 6)}, constraint violation {viol:.1e}")
al = opt.augmented_lagrangian(f, [0.5, 0.2], eq=[h])
print(f"augmented Lagrangian: x = {np.round(al['x'], 10)}, multiplier {al['lambda'][0]:.8f}, {al['iterations']} outer iterations")
sq = opt.sqp_equality(f, lambda x: np.array([1.0, 1.0]), lambda x, lam: 2 * lam[0] * np.eye(2), lambda x: np.array([h(x)]), lambda x: 2 * x.reshape(1, 2), [-0.8, -1.3])
print(f"SQP: x = {np.round(sq['x'], 12)}, multiplier {sq['lambda'][0]:.12f}, steps {['%.0e' % s for s in sq['step_history']]}")
print("KKT residual at the solution:", f"{opt.kkt_residual(lambda x: np.array([1.0, 1.0]), al['x'], [lambda x: 2 * x], al['lambda']):.1e}")"""),
    md(r"""
At a constrained minimum the gradient of f is a combination of the constraint gradients - the KKT conditions,
with the multipliers measuring how much the optimum would improve per unit relaxation of each constraint. The
quadratic penalty approaches the solution only as μ → ∞, with an ill-conditioned subproblem each time. The
augmented Lagrangian adds a multiplier estimate and converges with μ fixed. SQP applies Newton's method to the
KKT conditions directly: quadratic convergence, steps 10⁻¹, 10⁻², 10⁻⁵, 10⁻¹⁰.

## Engineering: the minimum-weight tubular column
"""),
    code(r"""P, L, E, rho, s_allow = 10e3, 5.0, 210e9, 7850.0, 250e6       # load (N), length (m), steel
R0, t0 = 0.05, 0.005                                           # reference radius and wall thickness (m)
w0 = rho * L * 2 * np.pi * R0 * t0                             # reference weight (kg)
Rt = lambda z: (R0 * np.exp(z[0]), t0 * np.exp(z[1]))          # logarithmic, scaled variables: positive and of order one
weight = lambda z: rho * L * 2 * np.pi * Rt(z)[0] * Rt(z)[1] / w0
cons = [lambda z: P / (2 * np.pi * Rt(z)[0] * Rt(z)[1]) / s_allow - 1,                               # stress <= allowable
        lambda z: P / (np.pi**2 * E * np.pi * Rt(z)[0] ** 3 * Rt(z)[1] / (4 * L**2)) - 1,            # load <= Euler buckling load (free top: K = 2)
        lambda z: Rt(z)[0] / Rt(z)[1] / 50 - 1,                                                        # R/t <= 50 (local buckling)
        lambda z: 1 - Rt(z)[1] / 0.002]                                                              # t >= 2 mm
res = opt.augmented_lagrangian(weight, [0.0, 0.0], ineq=cons, mu=10.0)
R_opt, t_opt = Rt(res["x"])
print(f"optimum: R = {R_opt * 1000:.2f} mm, t = {t_opt * 1000:.3f} mm, weight {weight(res['x']) * w0:.3f} kg ({res['iterations']} outer iterations)")
for name, g, nu in zip(("stress", "Euler buckling", "local buckling R/t", "minimum thickness"), cons, res["nu"]):
    print(f"  {name:<20}: g = {g(res['x']):+.2e}, multiplier {nu:.4f} ({'active' if nu > 1e-6 else 'inactive'})")
ref = sopt.minimize(weight, [0.0, 0.0], constraints=[{"type": "ineq", "fun": lambda z, g=g: -g(z)} for g in cons], method="SLSQP", options={"ftol": 1e-14})
print(f"SciPy SLSQP in the same variables: R = {Rt(ref.x)[0] * 1000:.2f} mm, t = {Rt(ref.x)[1] * 1000:.3f} mm")
raw_cons = [lambda v: P / (2 * np.pi * v[0] * v[1]) / s_allow - 1, lambda v: P / (np.pi**2 * E * np.pi * v[0] ** 3 * v[1] / (4 * L**2)) - 1,
            lambda v: v[0] / v[1] / 50 - 1, lambda v: 1 - v[1] / 0.002]
raw = sopt.minimize(lambda v: rho * L * 2 * np.pi * v[0] * v[1], [0.05, 0.005], constraints=[{"type": "ineq", "fun": lambda v, g=g: -g(v)} for g in raw_cons], method="SLSQP")
print(f"SciPy SLSQP in the raw variables (m): {'success' if raw.success else 'fails (' + raw.message + '), ending at R = ' + f'{raw.x[0]:.1e} m'}")"""),
    md(r"""
A steel column carrying 10 kN over 5 m must not yield, buckle overall (Euler) or buckle locally (thin walls),
and cannot be thinner than 2 mm. The optimum has the thinnest allowed wall and the radius at which Euler
buckling just occurs - two constraints active at once, the typical outcome of structural optimisation - while
the stress is far below yield: a slender column is designed by stability, not strength. The multipliers price
the active constraints (in units of the reference weight). Formulation matters as much as the algorithm:
working in logarithms of radius and thickness keeps the variables positive and of order one; in the raw
variables, which differ by a factor of ten and allow negative values, even SciPy's SLSQP fails.

## Linear programming and global search
"""),
    code(r"""c = [-3.0, -5.0]                                              # Wyndor Glass: maximise 3 x1 + 5 x2
A_ub = [[1, 0], [0, 2], [3, 2]]; b_ub = [4, 12, 18]
lp = opt.linprog_inequality(c, A_ub, b_ub)
print(f"interior point: x = {np.round(lp['x'], 8)}, profit {-lp['fun']:.6f}, shadow prices {np.round(lp['shadow_prices'], 6)}, {lp['iterations']} iterations")
print("duality gap per iteration:", ["%.0e" % g for g in lp["gap_history"]])
de = opt.differential_evolution(opt.rastrigin, [(-5.12, 5.12)] * 4)
local = opt.bfgs(opt.rastrigin, [2.2, -1.1, 3.3, 0.7])
print(f"Rastrigin (4-D, ~10^4 local minima): differential evolution finds {np.round(de['x'], 6)} (f = {de['fun']:.1e}); BFGS from a random start stops at f = {local.x @ local.x * 0 + opt.rastrigin(local.x):.3f}")"""),
    md(r"""
A linear program's optimum lies at a vertex of the feasible polygon; the simplex method walks from vertex to
vertex, while the interior-point method follows a central path through the inside, reducing the duality gap by
orders of magnitude per iteration. Its dual variables are the shadow prices: an extra hour in plant 2 is worth
1.5, in plant 3 one unit, in plant 1 nothing (it has slack). For multimodal functions no local method
suffices; population methods such as differential evolution explore globally at the cost of many more
evaluations.
"""),
]

NOTEBOOKS["12_initial_value_problems"] = [
    md(r"""
# 12 · Initial-value problems

Dynamics - of structures, circuits, reactors, orbits - is written as y′ = f(t, y). This notebook builds the
Runge-Kutta family from its Butcher tableaux and order conditions, measures the orders, then turns to the
adaptive Dormand-Prince pair that every modern library uses by default: error estimation, step-size control,
dense output and event location. It closes with multistep methods and with the long-time behaviour of
integrators for Hamiltonian systems, where symplectic methods preserve what others slowly destroy.
"""),
    setup_cell(["from scipy import integrate as sint", "from engnumeric import ode, floating as fl"]),
    md("## Runge-Kutta methods as tableaux"),
    code(r"""for name in ("heun", "rk3", "rk4", "rk38"):
    t = ode.TABLEAUX[name]
    oc = ode.order_conditions(t)
    print(f"{t.name:<28} order {t.order}: residuals " + ", ".join(f"{k.split(':')[0]}={v:+.0e}" for k, v in oc.items() if k[0].isdigit()))
f = lambda t, y: y * np.cos(t)                       # noqa: E731, exact solution exp(sin t)
exact = np.exp(np.sin(2.0))
hs = [0.2, 0.1, 0.05, 0.025, 0.0125]
for name in ("euler", "heun", "rk3", "rk4"):
    errs = [abs(ode.solve_fixed(f, (0, 2), [1.0], h, name)["y"][-1, 0] - exact) for h in hs]
    plt.loglog(hs, errs, "o-", label=f"{name}: slope {np.log(errs[-2] / errs[-1]) / np.log(2):.2f}")
plt.xlabel("step h"); plt.ylabel("error at t = 2"); plt.legend(); plt.show()"""),
    md(r"""
An s-stage Runge-Kutta method is defined by its Butcher tableau (A, b, c); it has order p when the tableau
satisfies the order conditions up to p - one condition for order 1, two for 2, four for 3, eight for 4 - each
matching a term of the Taylor expansion of the exact solution. The log-log plot confirms the orders: halving h
divides the error by 2, 4, 8 and 16.

## Adaptive step-size control: Dormand-Prince 5(4)
"""),
    code(r"""mu = 1.0                                               # Kepler orbit, eccentricity 0.9
e = 0.9
y0 = [1 - e, 0.0, 0.0, np.sqrt((1 + e) / (1 - e))]
kepler = lambda t, y: np.r_[y[2:], -y[:2] / np.linalg.norm(y[:2]) ** 3]    # noqa: E731
sol = ode.dopri45(kepler, (0, 2 * np.pi), y0, rtol=1e-9, atol=1e-12)
h = np.diff(sol["t"])
print(f"one orbit: {sol['accepted']} accepted steps, {sol['rejected']} rejected, {sol['evaluations']} evaluations")
print(f"step size near periapsis (end of the orbit) {h[-3]:.1e}, near apoapsis {h.max():.1e}: ratio {h.max() / h[-3]:.0f}")
print(f"returns to the start with error {np.max(np.abs(sol['y'][-1] - y0)):.1e}")
ref = sint.solve_ivp(kepler, (0, 2 * np.pi), y0, rtol=1e-9, atol=1e-12)
print(f"SciPy RK45: {ref.nfev} evaluations, error {np.max(np.abs(ref.y[:, -1] - y0)):.1e}")
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(sol["y"][:, 0], sol["y"][:, 1], ".", ms=3); axes[0].set_aspect("equal"); axes[0].set_title("steps crowd near periapsis")
axes[1].semilogy(sol["t"][1:], h); axes[1].set_xlabel("t"); axes[1].set_ylabel("step size"); plt.show()
for rtol in (1e-4, 1e-6, 1e-8, 1e-10):
    s_ = ode.dopri45(kepler, (0, 2 * np.pi), y0, rtol=rtol, atol=rtol * 1e-3)
    print(f"rtol = {rtol:.0e}: {s_['accepted']:5d} steps, orbit-closure error {np.max(np.abs(s_['y'][-1] - y0)):.1e}")"""),
    md(r"""
An embedded pair computes two solutions of orders 5 and 4 from the same stages; their difference estimates
the local error, and a PI controller chooses the next step to keep it at the tolerance. On an eccentric orbit
the steps shrink a hundredfold at periapsis, where the body moves fastest, and grow again at apoapsis - a
fixed step small enough for periapsis would waste most of its work. The global error follows the tolerance
roughly proportionally.

## Dense output and events: a projectile with drag
"""),
    code(r"""g, k_drag = 9.81, 0.02                                  # quadratic drag coefficient per unit mass (1/m)
def proj(t, y):
    v = np.hypot(y[2], y[3])
    return np.array([y[2], y[3], -k_drag * v * y[2], -g - k_drag * v * y[3]])
def flight(angle_deg, v0=50.0):
    a = np.radians(angle_deg)
    return ode.dopri45(proj, (0, 30), [0, 0, v0 * np.cos(a), v0 * np.sin(a)], rtol=1e-10, atol=1e-12, events=[lambda t, y: y[1] if t > 0.01 else 1.0])
angles = np.arange(20, 61, 2.5)
ranges = [flight(a)["event"]["y"][0] for a in angles]
best = angles[int(np.argmax(ranges))]
print(f"range is greatest near {best} degrees ({max(ranges):.1f} m); without drag: 45 degrees, {50**2 / g:.1f} m")
s45 = flight(45.0)
print(f"at 45 degrees the projectile lands at t = {s45['event']['t']:.6f} s, x = {s45['event']['y'][0]:.4f} m (located between steps on the dense output)")
plt.plot(angles, ranges, "o-"); plt.xlabel("launch angle (deg)"); plt.ylabel("range (m)"); plt.show()"""),
    md(r"""
Between steps the solver has a cubic Hermite interpolant (dense output), so an event - here the projectile
reaching the ground - can be located to machine precision by root finding on the interpolant without forcing
steps to land on it. With quadratic drag the best launch angle drops below 45 degrees, because a lower
trajectory spends less time losing speed to the air.

## Multistep methods
"""),
    code(r"""for h in (0.1, 0.05, 0.025):
    e_ab = abs(ode.adams_pc(f, (0, 2), [1.0], h)["y"][-1, 0] - exact)
    e_rk = abs(ode.solve_fixed(f, (0, 2), [1.0], h, "rk4")["y"][-1, 0] - exact)
    print(f"h = {h:.3f}: Adams-Bashforth-Moulton (2 evaluations per step) error {e_ab:.1e}; RK4 (4 per step) {e_rk:.1e}")"""),
    md(r"""
Multistep methods reuse the derivative values of previous steps: the fourth-order Adams-Bashforth predictor
and Adams-Moulton corrector cost two evaluations per step against RK4's four. Per step RK4 is about twenty
times more accurate, but at equal cost - Adams at h/2 against RK4 at h - the errors are the same (1.2×10⁻⁶
against 1.1×10⁻⁶).
They need starting values (from a one-step method) and are awkward to use with variable steps, which is why
one-step methods dominate general-purpose codes while multistep methods dominate stiff ones (next notebook).

## Long-time integration: symplectic methods
"""),
    code(r"""y0c = [0.5, 0.0, 0.0, np.sqrt(3.0)]                  # eccentricity 0.5, period 2 pi
H = lambda q, p: 0.5 * np.sum(p * p, axis=-1) - 1 / np.linalg.norm(q, axis=-1)     # noqa: E731
E0 = H(np.array(y0c[:2]), np.array(y0c[2:]))
h, periods = 0.02, 200
n = int(round(periods * 2 * np.pi / h))
sv = ode.stormer_verlet(lambda q: -q / np.linalg.norm(q) ** 3, y0c[:2], y0c[2:], h, n)
rk = ode.solve_fixed(kepler, (0, n * h), y0c, h, "rk4")
t_ = np.arange(n + 1) * h / (2 * np.pi)
plt.semilogy(t_, np.abs(H(rk["y"][:, :2], rk["y"][:, 2:]) - E0) + 1e-16, label="RK4 (order 4)")
plt.semilogy(t_, np.abs(H(sv["q"], sv["p"]) - E0) + 1e-16, label="Stormer-Verlet (order 2, symplectic)")
plt.xlabel("orbits"); plt.ylabel("energy error"); plt.legend(); plt.show()
e_rk = np.abs(H(rk["y"][:, :2], rk["y"][:, 2:]) - E0); e_sv = np.abs(H(sv["q"], sv["p"]) - E0)
for frac in (0.25, 0.5, 1.0):
    i = int(frac * n)
    print(f"after {frac * periods:5.0f} orbits: RK4 energy error {e_rk[i]:.2e}, Verlet's largest so far {e_sv[:i + 1].max():.2e}")"""),
    md(r"""
RK4 is far more accurate per step than the second-order Störmer-Verlet method, and after 200 orbits its energy
error is still the smaller one - but it doubles every time the integration time doubles, while Verlet's
oscillates within a fixed band from the first orbit on. Extrapolated, RK4's drift overtakes Verlet's bound
after about 10⁴ orbits and keeps growing. Verlet is symplectic: it exactly conserves a
slightly perturbed energy, so its error is bounded for exponentially long times. For molecular dynamics,
celestial mechanics and any long simulation of a conservative system, preserving structure matters more than
local accuracy.
"""),
]

NOTEBOOKS["13_stiffness_and_stability"] = [
    md(r"""
# 13 · Stiff systems and stability

A system is stiff when it contains time scales far faster than the solution of interest: an explicit method
must then take steps small enough for the fastest scale, long after it has decayed. The cure is implicit
methods, whose stability does not depend on the step. This notebook maps stability regions, defines A- and
L-stability, shows why the trapezoidal rule can ring where backward Euler damps, and solves the classic stiff
problems - Robertson's chemical kinetics and the heat equation by the method of lines - with BDF and Radau
methods.
"""),
    setup_cell(["from scipy import integrate as sint", "from engnumeric import ode"]),
    md("## Stability regions"),
    code(r"""X, Y = np.meshgrid(np.linspace(-6, 2, 400), np.linspace(-4, 4, 400))
Z = X + 1j * Y
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for name in ("euler", "heun", "rk3", "rk4"):
    axes[0].contour(X, Y, np.abs(ode.stability_function(ode.TABLEAUX[name], Z)), [1.0], colors=f"C{list(('euler', 'heun', 'rk3', 'rk4')).index(name)}")
    axes[0].plot([], [], color=f"C{list(('euler', 'heun', 'rk3', 'rk4')).index(name)}", label=name)
axes[0].set_title("explicit RK: stable inside the curves"); axes[0].legend(); axes[0].set_aspect("equal"); axes[0].axhline(0, color="k", lw=0.5); axes[0].axvline(0, color="k", lw=0.5)
for alpha, beta, lab in (([1 / 3, -4 / 3, 1.0], [0.0, 0.0, 2 / 3], "BDF2"), ([-2 / 11, 9 / 11, -18 / 11, 1.0], [0, 0, 0, 6 / 11], "BDF3"), ([3 / 25, -16 / 25, 36 / 25, -48 / 25, 1.0], [0, 0, 0, 0, 12 / 25], "BDF4")):
    b = ode.multistep_stability_boundary(np.array(alpha), np.array(beta))
    axes[1].plot(b.real, b.imag, label=lab)
axes[1].set_title("BDF: stable OUTSIDE the curves"); axes[1].legend(); axes[1].set_xlim(-2, 8); axes[1].set_aspect("equal"); axes[1].axvline(0, color="k", lw=0.5)
plt.show()
for name in ("backward_euler", "implicit_midpoint", "gauss4", "radau5"):
    t = ode.TABLEAUX[name]
    print(f"{t.name:<36}: A-stable {ode.is_a_stable(t)}, |R(-infinity)| = {ode.stiff_decay(t):.3f}")"""),
    md(r"""
Applied to y′ = λy, a method multiplies the solution by R(hλ) each step; it is stable when |R| ≤ 1. Explicit
Runge-Kutta methods have bounded stability regions - RK4 reaches only −2.79 on the negative real axis - so a
decay rate λ forces h < 2.79/|λ|. BDF methods are stable outside the plotted curves: BDF2 contains the whole
left half-plane (A-stable), BDF3 and BDF4 nearly all of it. Among implicit Runge-Kutta methods, Gauss and
Radau IIA are A-stable, and Radau IIA and backward Euler are also L-stable: R(−∞) = 0, so infinitely stiff
components are damped in a single step.

## Stiffness in practice
"""),
    code(r"""lam = -1000.0
stiff = lambda t, y: np.array([lam * (y[0] - np.cos(t)) - np.sin(t)])       # noqa: E731, exact y = cos t
for h in (0.0019, 0.0021):
    y_end = ode.solve_fixed(stiff, (0, 1), [1.0], h, "euler")["y"][-1, 0]
    print(f"explicit Euler, h = {h}: y(1) = {y_end:.4e} ({'stable' if abs(y_end) < 2 else 'unstable: h > 2/|lambda| = 0.002'})")
dp = ode.dopri45(stiff, (0, 1), [1.0], rtol=1e-6, atol=1e-9)
print(f"adaptive Dormand-Prince: {dp['accepted']} steps (mean h {np.mean(np.diff(dp['t'])):.1e}, held near its stability limit 3.3/|lambda| = 3.3e-03), {dp['evaluations']} evaluations")
for q in (1, 2):
    s_ = ode.bdf(stiff, (0, 1), [1.0], 0.05, q)
    print(f"BDF{q} with h = 0.05 (25x beyond explicit stability): error {abs(s_['y'][-1, 0] - np.cos(1)):.1e}")"""),
    md(r"""
The solution is simply cos t, yet explicit Euler blows up for h > 2/1000, and the adaptive explicit solver,
though it never fails, spends hundreds of steps - its error estimator keeps rejecting larger steps because they
are unstable, not because they are inaccurate. Implicit methods take the steps the solution needs.

## A-stable is not enough: ringing and L-stability
"""),
    code(r"""lam2 = -1e6
very_stiff = lambda t, y: np.array([lam2 * (y[0] - np.cos(t))])          # noqa: E731
y_start = [2.0]                                                          # starts far from the slow solution cos t
h = 0.1
tz = ode.trapezoidal(very_stiff, (0, 1), y_start, h)
be = ode.bdf(very_stiff, (0, 1), y_start, h, 1)
ra = ode.implicit_rk(very_stiff, (0, 1), y_start, h, "radau5")
for name, s_ in (("trapezoidal (A-stable)", tz), ("backward Euler (L-stable)", be), ("Radau IIA (L-stable)", ra)):
    print(f"{name:<27}: y - cos t at the first steps {np.round(s_['y'][1:5, 0] - np.cos(s_['t'][1:5]), 4)}")
plt.plot(tz["t"], tz["y"][:, 0], "o-", label="trapezoidal: the fast transient rings"); plt.plot(be["t"], be["y"][:, 0], "s-", label="backward Euler: damped at once")
plt.plot(tz["t"], np.cos(tz["t"]), "k--", label="cos t"); plt.legend(); plt.show()"""),
    md(r"""
The trapezoidal rule is A-stable, but its R(hλ) tends to −1 as hλ → −∞: a very fast transient is not damped
but flips sign every step, and the error rings on indefinitely. Backward Euler and Radau IIA are L-stable -
R(−∞) = 0 - and wipe the transient out in one step. For stiff problems with fast initial transients (and for
PDEs with rough initial data) L-stability is what matters.

## Robertson's chemical kinetics
"""),
    code(r"""rob = lambda t, y: np.array([-0.04 * y[0] + 1e4 * y[1] * y[2], 0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1] ** 2, 3e7 * y[1] ** 2])   # noqa: E731
def rob_jac(y):
    return np.array([[-0.04, 1e4 * y[2], 1e4 * y[1]], [0.04, -1e4 * y[2] - 6e7 * y[1], -1e4 * y[1]], [0.0, 6e7 * y[1], 0.0]])
sol = ode.bdf(rob, (0, 40), [1.0, 0.0, 0.0], 0.01, order=2)
ref = sint.solve_ivp(rob, (0, 40), [1.0, 0.0, 0.0], method="Radau", rtol=1e-10, atol=1e-14)
print(f"BDF2, h = 0.01: y(40) = {sol['y'][-1]}; SciPy Radau: {ref.y[:, -1]}")
print(f"mass conservation y1 + y2 + y3 - 1 = {np.sum(sol['y'][-1]) - 1:.1e}; Newton iterations {sol['newton_iterations']} for {len(sol['t']) - 1} steps")
ev = np.sort(np.linalg.eigvals(rob_jac(sol["y"][-1])).real)
print(f"Jacobian eigenvalues at t = 40: {np.round(ev, 4)} - one is zero (mass conservation); fast/slow ratio {ev[0] / ev[1]:.0e}")
fig, axes = plt.subplots(1, 3, figsize=(12, 3))
for j in range(3):
    axes[j].semilogx(sol["t"][1:], sol["y"][1:, j]); axes[j].set_title(f"y{j + 1}")
plt.tight_layout(); plt.show()"""),
    md(r"""
Robertson's problem models three reactions with rate constants spanning nine orders of magnitude; the
intermediate y₂ reaches a quasi-steady state in microseconds and then evolves over seconds and hours. BDF2
with a fixed step of 0.01 s integrates to 40 s accurately and conserves mass exactly (BDF methods preserve
linear invariants), with about two Newton iterations per step. An explicit method would need steps of
microseconds for the whole run.

## The method of lines: PDEs become stiff ODEs
"""),
    code(r"""nx = 50
dx = 1.0 / nx
Lap = (np.diag(-2 * np.ones(nx - 1)) + np.diag(np.ones(nx - 2), 1) + np.diag(np.ones(nx - 2), -1)) / dx**2
eig = np.linalg.eigvalsh(Lap)
print(f"eigenvalues of the discrete Laplacian: from {eig.max():.1f} (slowest, ~ -pi^2) to {eig.min():.0f} (~ -4/dx^2): stiffness ratio {eig.min() / eig.max():.0f}")
heat = lambda t, u: Lap @ u                                              # noqa: E731
x = np.linspace(dx, 1 - dx, nx - 1)
u0 = np.sin(np.pi * x) + 0.5 * np.sin(20 * np.pi * x)
s_bdf = ode.bdf(heat, (0, 0.1), u0, 0.005, 2, jac=lambda t, u: Lap)
exact_u = np.exp(-np.pi**2 * 0.1) * np.sin(np.pi * x)
print(f"BDF2 with h = 0.005 (explicit limit: {2 / abs(eig.min()):.1e}): max error at t = 0.1 {np.max(np.abs(s_bdf['y'][-1] - exact_u)):.1e}")"""),
    md(r"""
Discretising the heat equation in space gives an ODE system whose eigenvalues run from −π² to about −4/Δx²:
refining the grid makes the system stiffer, and an explicit method's step must shrink like Δx² (the
FTCS condition of notebook 15 is this stability limit in disguise). An implicit method steps at the pace of the
slow decay; with the Jacobian supplied (here the Laplacian itself) each Newton iteration is one linear solve.
"""),
]

NOTEBOOKS["14_boundary_value_problems_and_spectral_methods"] = [
    md(r"""
# 14 · Boundary-value problems and spectral methods

When conditions are given at both ends - a fin's base and tip temperatures, a beam's supports, a column's end
conditions - the problem is a boundary-value problem. This notebook solves them by finite differences (with
Dirichlet and Robin conditions and, for nonlinear problems, Newton's method), by shooting, and by Chebyshev
spectral collocation, whose exponential convergence turns 20 points into 14 digits. It also treats the
eigenvalue problems behind buckling and vibration, and a radiating fin as the nonlinear engineering case.
"""),
    setup_cell(["from engnumeric import bvp, eigen"]),
    md("## Finite differences, convergence and boundary conditions"),
    code(r"""k, D, L, h, Tb = 200.0, 0.006, 0.1, 25.0, 60.0            # aluminium pin fin; base 60 K above ambient
m = np.sqrt(4 * h / (k * D))
exact = lambda x: Tb * (np.cosh(m * (L - x)) + h / (m * k) * np.sinh(m * (L - x))) / (np.cosh(m * L) + h / (m * k) * np.sinh(m * L))   # noqa: E731
for n in (5, 10, 20, 40):
    x, th = bvp.linear_fd(lambda x: 0 * x, lambda x: m**2 + 0 * x, lambda x: 0 * x, 0.0, L, (Tb, None), n, robin=(None, (h, k, 0.0)))
    print(f"n = {n:2d}: max error {np.max(np.abs(th - exact(x))):.2e}")
Q = k * np.pi * D**2 / 4 * (-(th[1] - th[0]) / (x[1] - x[0]))
print(f"heat through the base (one-sided difference, n = 40): {Q:.4f} W; exact {np.sqrt(h * np.pi * D * k * np.pi * D**2 / 4) * Tb * (np.sinh(m * L) + h / (m * k) * np.cosh(m * L)) / (np.cosh(m * L) + h / (m * k) * np.sinh(m * L)):.4f} W")"""),
    md(r"""
The fin equation θ″ = m²θ with the base temperature fixed and convection at the tip (k θ′ + h θ = 0, imposed
with a ghost point) becomes a tridiagonal system; the error falls fourfold per halving. Derived quantities need
the same care as the solution: the base heat flow from a one-sided difference is only first-order accurate,
and a second-order formula or the energy balance over the fin would do better.

## Nonlinear problems: Newton on the discrete equations, and shooting
"""),
    code(r"""theta_c = []
for lam in (0.5, 1.0, 2.0, 3.0, 3.5):
    lower = bvp.nonlinear_fd(lambda x, y, yp, lam=lam: -lam * np.exp(y), 0, 1, 0, 0, 200)
    upper = bvp.nonlinear_fd(lambda x, y, yp, lam=lam: -lam * np.exp(y), 0, 1, 0, 0, 200, y0=6 * np.sin(np.pi * np.linspace(0, 1, 201)))
    print(f"Bratu lambda = {lam}: lower branch max y = {lower['y'].max():.4f} ({lower['iterations']} Newton iterations), upper branch max y = {upper['y'].max():.4f}" + ("" if upper["converged"] else " (not found)"))
sh = bvp.shooting(lambda x, y, yp: -np.exp(y), 0.0, 1.0, 0.0, 0.0, 0.3, 0.6)
print(f"shooting (lambda = 1): y'(0) = {sh['slope']:.10f} after {sh['iterations']} secant iterations on the initial slope")"""),
    md(r"""
Bratu's problem y″ + λeʸ = 0 (thermal ignition, the combustion of a slab) has two solutions for λ below a
critical value of about 3.51 and none above it. Newton's method on the discrete equations finds the lower
branch from a zero start and the upper branch from a large one - the starting guess selects the solution. The
shooting method instead guesses the missing initial slope, integrates, and adjusts the guess by the secant
method until the far boundary condition is met.

## Eigenvalue problems: strings, beams and buckling
"""),
    code(r"""sl = bvp.sturm_liouville(100, k=4)
print("-y'' = lambda y on [0, 1]:", np.round(sl["eigenvalues"], 4), "exact (m pi)^2:", np.round((np.arange(1, 5) * np.pi) ** 2, 4))
Lc = 3.0
EI = lambda x: 1.0 + 0.5 * np.sin(np.pi * x / Lc)                 # a column stiffer in the middle
col = bvp.sturm_liouville(200, L=Lc, k=2, w=lambda x: 1 / EI(x))
print(f"pinned column of varying stiffness: buckling loads P_cr = {np.round(col['eigenvalues'], 4)} (uniform EI = 1 would give {np.pi**2 / Lc**2:.4f} and {4 * np.pi**2 / Lc**2:.4f})")
for j in range(3):
    plt.plot(sl["x"][1:-1], sl["modes"][:, j], label=f"mode {j + 1}")
plt.legend(); plt.title("string modes"); plt.show()"""),
    md(r"""
Eigenvalue problems ask for the parameter values at which non-trivial solutions exist: the natural frequencies
of a string or beam, the buckling loads of a column (EI y″ + P y = 0, pinned ends, which is a Sturm-Liouville
problem with weight 1/EI). Finite differences turn them into matrix eigenvalue problems, solved here by
Jacobi's method; stiffening the middle of the column (by 32 % on average) raises its buckling load by 42 %,
because the middle is where a pinned column bends most.

## Spectral collocation: exponential convergence
"""),
    code(r"""u_ex = lambda x: (np.exp(4 * x) - x * np.sinh(4) - np.cosh(4)) / 16     # noqa: E731, solves u'' = e^(4x), u(+-1) = 0
Ns = [4, 8, 12, 16, 20, 24]
err_sp, err_fd = [], []
for N in Ns:
    xs, us = bvp.spectral_bvp(lambda x: 0 * x, lambda x: 0 * x, lambda x: np.exp(4 * x), (0.0, 0.0), N)
    err_sp.append(np.max(np.abs(us - u_ex(xs))))
    xf, uf = bvp.linear_fd(lambda x: 0 * x, lambda x: 0 * x, lambda x: np.exp(4 * x), -1.0, 1.0, (0.0, 0.0), N)
    err_fd.append(np.max(np.abs(uf - u_ex(xf))))
plt.semilogy(Ns, err_sp, "o-", label="Chebyshev collocation"); plt.semilogy(Ns, err_fd, "s-", label="finite differences"); plt.xlabel("N"); plt.ylabel("max error"); plt.legend(); plt.show()
print("spectral:", ["%.0e" % e for e in err_sp]); print("FD:      ", ["%.0e" % e for e in err_fd])
D, xc = bvp.cheb(4)
print("Chebyshev differentiation matrix, N = 4:\n", np.round(D, 3))"""),
    md(r"""
Spectral collocation represents the solution by one global polynomial through Chebyshev points and
differentiates it with a dense matrix. For smooth solutions the error falls exponentially - 10⁻¹¹ at N = 16,
where finite differences manage 10⁻² - because the interpolant converges geometrically (notebook 07). The
price is a dense, ill-conditioned matrix; for smooth problems on simple domains it is by far the most
efficient method.

## Engineering: a radiating fin
"""),
    code(r"""sigma_sb, eps_r, T_inf, T_base = 5.67e-8, 0.9, 300.0, 600.0              # radiation to surroundings at 300 K
Lr, kr, Dr = 0.1, 200.0, 0.006
def radiating(x, T, Tp):
    return 4 / (kr * Dr) * (25.0 * (T - T_inf) + eps_r * sigma_sb * (T**4 - T_inf**4))
sol = bvp.nonlinear_fd(radiating, 0.0, Lr, T_base, T_inf + 30.0, 100)    # tip temperature guessed; refine below
sol_lin = bvp.nonlinear_fd(lambda x, T, Tp: 4 / (kr * Dr) * 25.0 * (T - T_inf), 0.0, Lr, T_base, T_inf + 30.0, 100)
print(f"Newton iterations: {sol['iterations']} ({['%.0e' % v for v in sol['history']]})")
plt.plot(sol["x"] * 1000, sol["y"] - 273.15, label="convection + radiation"); plt.plot(sol_lin["x"] * 1000, sol_lin["y"] - 273.15, "--", label="convection only")
plt.xlabel("x (mm)"); plt.ylabel("T (degC)"); plt.legend(); plt.show()
print(f"temperature at mid-length: {sol['y'][50] - 273.15:.1f} degC with radiation, {sol_lin['y'][50] - 273.15:.1f} degC without")"""),
    md(r"""
At 600 K radiation removes as much heat as convection, and the fin equation acquires a T⁴ term: nonlinear, so
Newton's method on the discrete equations, converging quadratically in a handful of iterations. (The far end is
held at a guessed temperature here; the exercise asks for the physically correct convective-radiative tip
condition.) Radiation cools the fin most near the hot base, where T⁴ is largest; at mid-length it runs 7 K
cooler than the convection-only fin, even with the far end pinned at the same temperature.
"""),
]

NOTEBOOKS["15_parabolic_and_hyperbolic_pdes"] = [
    md(r"""
# 15 · Parabolic and hyperbolic PDEs

Diffusion smooths, waves travel: the heat equation and the advection and wave equations need different
numerical care. This notebook analyses finite-difference schemes by von Neumann's method - each Fourier mode
is multiplied by an amplification factor per step - and uses it to explain the FTCS stability limit,
Crank-Nicolson's oscillations, the CFL condition, numerical diffusion and dispersion. High-resolution
flux-limited schemes then capture discontinuities without oscillating, and Godunov's method handles the shocks
of Burgers' equation. The application is a pollutant pulse carried and spread by a river.
"""),
    setup_cell(["from engnumeric import pde, fourier as fou"]),
    md("## The heat equation: explicit, implicit, Crank-Nicolson"),
    code(r"""x = np.linspace(0, 1, 41)
u0 = lambda x: np.where((x > 0.4) & (x < 0.6), 1.0, 0.0)          # a hot band: discontinuous initial data
fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
for ax, (theta, nt, title) in zip(axes, ((0.0, 800, "FTCS, r = 0.4"), (0.0, 600, "FTCS, r = 0.53 (unstable)"), (0.5, 10, "Crank-Nicolson, r = 32"))):
    r = pde.heat_1d(u0, 1.0, 1.0, 0.02, 40, nt, theta=theta)
    for t, u in r["snapshots"].items():
        ax.plot(r["x"], u, label=f"t = {t:.3f}")
    ax.set_title(f"{title} (r = {r['r']:.2f})"); ax.set_ylim(-0.6, 1.2)
axes[0].legend(fontsize=7); plt.tight_layout(); plt.show()
th = np.linspace(0, np.pi, 200)
for sch, r_ in (("ftcs", 0.4), ("ftcs", 0.6), ("implicit", 10.0), ("crank-nicolson", 10.0)):
    g = pde.amplification(sch, r=r_, theta=th)
    print(f"{sch:<15} r = {r_:4}: max |g| = {np.max(np.abs(g)):.3f}, g at the highest mode (theta = pi) = {float(g[-1]):+.3f}")"""),
    md(r"""
FTCS multiplies the mode e^(ijθ) by g = 1 − 4r sin²(θ/2) per step, r = κΔt/Δx²: stable only while r ≤ 1/2,
and just beyond it the highest mode grows by |1 − 4r| each step and swamps the solution. Implicit Euler's g =
1/(1 + 4r sin²) is below one for any r. Crank-Nicolson is second order and also unconditionally stable, but for
large r its g tends to −1 for the highest modes: a sharp initial profile oscillates from step to step
instead of smoothing - stable, yet visibly wrong, the PDE face of the trapezoidal rule's ringing in notebook 13.

## Advection: dissipation, dispersion and flux limiters
"""),
    code(r"""n = 200
xa = (np.arange(n) + 0.5) / n
shape = np.where((xa > 0.1) & (xa < 0.3), 1.0, 0.0) + np.exp(-((xa - 0.65) / 0.05) ** 2)
nu = 0.5
steps = int(round(1.0 / (nu / n)))                               # one full period
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(xa, shape, "k--", lw=1, label="exact (after one period)")
for sch in ("upwind", "lax-wendroff", "minmod", "superbee"):
    u = pde.advect(shape, 1.0, 1 / n, nu / n, steps, sch)
    ax.plot(xa, u, label=f"{sch}: TV {pde.total_variation(u):.2f}, L1 error {np.sum(np.abs(u - shape)) / n:.3f}")
ax.legend(fontsize=8); plt.show()
print(f"initial total variation {pde.total_variation(shape):.2f}")
for sch in ("upwind", "lax-wendroff"):
    g = pde.amplification(sch, nu=nu, theta=np.linspace(0, np.pi, 5))
    print(f"{sch:<13}: |g| at theta = 0..pi: {np.round(np.abs(g), 3)}; phase error {np.round(np.angle(g) + nu * np.linspace(0, np.pi, 5), 3)}")"""),
    md(r"""
First-order upwind is monotone but diffusive: |g| < 1 damps every mode and smears the square wave and the
Gaussian alike (at ν = 1/2 its phase happens to be exact, so its error is pure damping). Second-order Lax-Wendroff keeps the amplitude but gets the phase speed wrong for short waves
(dispersion), so oscillations trail every discontinuity and the total variation grows. Godunov's theorem says
no linear scheme can be both second order and oscillation-free; flux limiters escape by being nonlinear - they
use Lax-Wendroff where the solution is smooth and upwind at jumps. Minmod is cautious, superbee compressive
(it keeps the square wave sharpest but squares off the Gaussian's peak).

## The wave equation and the CFL condition
"""),
    code(r"""for T, nt, lab in ((2.0, 100, "Courant 1.0"), (2.0, 125, "Courant 0.8"), (2.0, 95, "Courant 1.05")):
    w = pde.wave_1d(lambda x: np.exp(-200 * (x - 0.3) ** 2), lambda x: 0 * x, 1.0, 1.0, T, 50, nt)
    print(f"{lab}: max |u| after one period {np.max(np.abs(w['u'])):.3e}")
w = pde.wave_1d(lambda x: np.exp(-200 * (x - 0.3) ** 2), lambda x: 0 * x, 1.0, 1.0, 0.25, 50, 25)
plt.plot(w["x"], np.exp(-200 * (w["x"] - 0.3) ** 2), "k--", label="initial pulse"); plt.plot(w["x"], w["u"], label="t = 0.25: two half-pulses"); plt.legend(); plt.show()"""),
    md(r"""
The leapfrog scheme for u_tt = c²u_xx is stable when the Courant number cΔt/Δx is at most one: the numerical
domain of dependence must contain the physical one (Courant, Friedrichs and Lewy, 1928). At exactly one the
scheme reproduces d'Alembert's solution on the grid, at 0.8 it is stable but slightly dispersive, and at 1.05
the shortest waves grow without bound.

## Shocks: Burgers' equation by Godunov's method
"""),
    code(r"""nb = 400
xb = (np.arange(nb) + 0.5) / nb
u0b = 0.5 + np.sin(2 * np.pi * xb)
for t_end, col in ((0.0, "k"), (0.1, "C0"), (0.2, "C1"), (0.4, "C2")):
    steps = int(round(t_end / (0.4 / nb)))
    ub = pde.burgers(u0b, 1 / nb, 0.4 / nb, steps) if steps else u0b
    plt.plot(xb, ub, col, label=f"t = {t_end}")
plt.legend(); plt.title("Burgers: the wave steepens into a shock (breaking time 1/(2 pi) = 0.16)"); plt.show()
ub = pde.burgers(u0b, 1 / nb, 0.4 / nb, 400)
print(f"integral of u conserved: {np.sum(u0b) / nb:.12f} -> {np.sum(ub) / nb:.12f}")"""),
    md(r"""
In Burgers' equation u_t + (u²/2)_x = 0 each value travels at its own speed, the wave steepens and breaks at t
= 1/max|u₀′| = 1/(2π), and a shock forms whose speed is fixed by conservation (Rankine-Hugoniot). Godunov's
finite-volume method solves a Riemann problem at every cell face; being conservative, it puts the shock in the
right place and conserves the integral of u to rounding.

## Engineering: a pollutant pulse in a river
"""),
    code(r"""Lr, U, Dm = 10_000.0, 0.5, 20.0                                  # river length (m), velocity (m/s), dispersion (m^2/s)
nr = 1000; dxr = Lr / nr; xr = (np.arange(nr) + 0.5) * dxr
c = np.exp(-((xr - 1000) / 100) ** 2)                               # spill centred at 1 km
dt = 0.8 * min(dxr / U, dxr**2 / (2 * Dm))
T_end = 3 * 3600.0
for step in range(int(T_end / dt)):
    c = pde.advect(c, U, dxr, dt, 1, "van-leer")                     # advection: flux-limited
    c[1:-1] += Dm * dt / dxr**2 * (c[2:] - 2 * c[1:-1] + c[:-2])     # dispersion: explicit (dt well inside its limit)
peak_x = xr[np.argmax(c)]
sigma_exact = np.sqrt(100**2 / 2 + 2 * Dm * T_end)
print(f"after 3 h: peak at {peak_x / 1000:.2f} km (advected to {(1000 + U * T_end) / 1000:.2f} km), peak concentration {c.max():.3f} (analytic {100 / np.sqrt(2) / sigma_exact:.3f})")
print(f"mass conserved: {np.sum(c) * dxr:.3f} vs {np.sqrt(np.pi) * 100:.3f}")
plt.plot(xr / 1000, np.exp(-((xr - 1000) / 100) ** 2), "k--", label="spill"); plt.plot(xr / 1000, c, label="after 3 h"); plt.xlabel("distance (km)"); plt.ylabel("relative concentration"); plt.legend(); plt.show()"""),
    md(r"""
Advection by the flux-limited scheme and dispersion by an explicit diffusion step (operator splitting) carry
the spill 5.4 km downstream in three hours and spread it; the peak concentration matches the analytic Gaussian
solution to about a percent and mass is conserved. A first-order upwind scheme would have added a numerical
dispersion of UΔx(1 − ν)/2 - comparable to the physical one - and predicted too low a peak: the scheme's
error would have been mistaken for the river's mixing.
"""),
]

NOTEBOOKS["16_elliptic_pdes_and_finite_elements"] = [
    md(r"""
# 16 · Elliptic PDEs and finite elements

Steady states - temperature fields, stress functions, potential flows - satisfy elliptic equations like
Poisson's. Finite differences solve them on grids; the finite element method solves them on meshes, from a weak
form that handles complicated geometry, variable materials and natural boundary conditions systematically. This
notebook builds 1-D linear and quadratic elements and measures their convergence in the L2 and energy norms,
assembles beams and their vibration modes, and solves Poisson's equation with 2-D triangles - applied to the
torsion of a square shaft.
"""),
    setup_cell(["from engnumeric import fem, pde, iterative as it"]),
    md("## Laplace's equation by finite differences"),
    code(r"""bc = lambda x, y: np.where(np.isclose(y, 1.0), np.sin(np.pi * x), 0.0)      # top edge heated sinusoidally
mg, sor = pde.laplace_2d(bc, 31), pde.laplace_2d(bc, 31, method="sor")
g = mg["x"]; X, Y = np.meshgrid(g, g, indexing="ij")
exact = np.sin(np.pi * X) * np.sinh(np.pi * Y) / np.sinh(np.pi)
print(f"multigrid: {mg['iterations']} V-cycles, max error {np.max(np.abs(mg['u'] - exact)):.1e}; SOR (optimal omega): {sor['iterations']} sweeps, same answer to {np.max(np.abs(sor['u'] - mg['u'])):.0e}")
plt.contourf(X, Y, mg["u"], 20, cmap="coolwarm"); plt.colorbar(); plt.gca().set_aspect("equal"); plt.title("Laplace: a sinusoidal edge temperature decays into the plate"); plt.show()"""),
    md(r"""
With Dirichlet data the boundary values move to the right-hand side and the interior is a Poisson problem;
multigrid needs a dozen cycles, SOR with the optimal factor just over a hundred sweeps. The error against the
separable exact solution is the O(h²) discretisation error, not the solver's.

## The finite element method in 1-D
"""),
    code(r"""ex_u = lambda x: np.sin(np.pi * x); ex_du = lambda x: np.pi * np.cos(np.pi * x)
rows = []
for order in (1, 2):
    for ne in (4, 8, 16, 32):
        nodes = np.linspace(0, 1, ne + 1)
        X_, U_ = fem.solve_1d(nodes, f=lambda x: np.pi**2 * np.sin(np.pi * x), order=order)
        e = fem.errors_1d(nodes, X_, U_, ex_u, ex_du, order)
        rows.append((order, ne, e["L2"], e["H1"], np.max(np.abs(U_ - ex_u(X_)))))
tab = pd.DataFrame(rows, columns=["order", "elements", "L2 error", "H1 error", "nodal error"])
print(tab.to_string(index=False, float_format="%.2e"))
for order in (1, 2):
    t = tab[tab.order == order]
    print(f"order {order}: L2 rate {np.log2(t['L2 error'].iloc[-2] / t['L2 error'].iloc[-1]):.2f}, H1 rate {np.log2(t['H1 error'].iloc[-2] / t['H1 error'].iloc[-1]):.2f}")"""),
    md(r"""
The weak form of −u″ = f - multiply by a test function, integrate by parts - needs only first derivatives, so
piecewise-linear "hat" functions suffice. Assembly adds each element's 2 × 2 stiffness matrix into the global
one. Linear elements converge at O(h) in the energy (H1) norm and O(h²) in L2; quadratic elements one order
more. In 1-D the linear-element solution is also exact at the nodes (to quadrature error) - superconvergence -
which is why the nodal error is so much smaller than the L2 error.

## Beams: deflection and vibration
"""),
    code(r"""EI, L = 2.0e4, 3.0
b = fem.beam(np.linspace(0, L, 4), EI, q=lambda x: -1000.0 + 0 * x, supports={0: "clamped"})
print(f"cantilever, uniform load: tip deflection {b['w'][-1] * 1000:.4f} mm (exact qL^4/8EI = {-1000 * L**4 / (8 * EI) * 1000:.4f} mm) with 3 elements")
modes = fem.beam_modes(np.linspace(0, L, 21), EI, 20.0, {0: "clamped"})
exact_f = np.array([1.8751, 4.6941, 7.8548]) ** 2 / (2 * np.pi * L**2) * np.sqrt(EI / 20.0)
print("natural frequencies (Hz):", np.round(modes["frequency_hz"], 4), " exact:", np.round(exact_f, 4))
for j in range(3):
    plt.plot(modes["x"], modes["w_modes"][:, j] / np.max(np.abs(modes["w_modes"][:, j])), label=f"mode {j + 1}: {modes['frequency_hz'][j]:.2f} Hz")
plt.legend(); plt.title("cantilever mode shapes (Hermite cubic elements, consistent mass)"); plt.show()"""),
    md(r"""
Beam elements carry deflection and rotation at each node, with Hermite cubics between: three elements give
the exact tip deflection of a uniformly loaded cantilever (the nodal values are exact for polynomial loads).
Adding the consistent mass matrix turns the static problem into the generalised eigenproblem K v = ω² M v,
whose frequencies converge like h⁴ to the classical values (βₙL)² √(EI/ρA)/(2πL²).

## 2-D linear triangles: the patch test and convergence
"""),
    code(r"""def boundary(pts):
    return np.where(np.isclose(pts[:, 0], 0) | np.isclose(pts[:, 0], 1) | np.isclose(pts[:, 1], 0) | np.isclose(pts[:, 1], 1))[0]
pts, tris = fem.unit_square_mesh(8)
patch = fem.poisson_p1(pts, tris, lambda x, y: 0 * x, lambda x, y: 1 + 2 * x - 3 * y, boundary(pts))
print(f"patch test (a linear field must be reproduced exactly): error {np.max(np.abs(patch['u'] - (1 + 2 * pts[:, 0] - 3 * pts[:, 1]))):.1e}")
ex2 = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)
for n in (4, 8, 16, 32):
    pts, tris = fem.unit_square_mesh(n)
    r = fem.poisson_p1(pts, tris, lambda x, y: 2 * np.pi**2 * ex2(x, y), lambda x, y: 0 * x, boundary(pts))
    print(f"{2 * n * n:5d} triangles: nodal error {np.max(np.abs(r['u'] - ex2(pts[:, 0], pts[:, 1]))):.2e}")
plt.triplot(pts[:, 0], pts[:, 1], tris, lw=0.3, color="0.6"); plt.tricontourf(pts[:, 0], pts[:, 1], tris, r["u"], 20, cmap="viridis", alpha=0.9); plt.gca().set_aspect("equal"); plt.show()"""),
    md(r"""
Linear triangles have constant gradients, so each element's stiffness is area × Bᵀ B, assembled node by node.
The patch test - reproduce any linear field exactly - is the basic consistency check of an element (and
catches most assembly bugs); convergence is O(h²) at the nodes.

## Engineering: torsion of a square shaft
"""),
    code(r"""a = 0.04                                                         # side of the square shaft (m)
G_mod, twist = 80e9, 0.01                                          # shear modulus (Pa), twist per unit length (rad/m)
for n in (8, 16, 32):
    pts, tris = fem.unit_square_mesh(n)
    P = pts * a                                                     # scale the mesh to the shaft
    r = fem.poisson_p1(P, tris, lambda x, y: 2.0 + 0 * x, lambda x, y: 0 * x, boundary(pts))   # -laplacian(phi) = 2 (unit G theta)
    area = (a / n) ** 2 / 2
    J = 2 * sum(area * r["u"][list(t)].mean() for t in tris)      # torsion constant J = 2 * integral of phi
    print(f"{2 * n * n:5d} triangles: J = {J:.4e} m^4 = {J / a**4:.5f} a^4")
print(f"exact (Saint-Venant series): J = 0.14058 a^4 = {0.140577 * a**4:.4e} m^4; torque at the given twist {G_mod * twist * 0.140577 * a**4:.1f} N m")"""),
    md(r"""
Saint-Venant torsion of a prismatic shaft reduces to Prandtl's stress function φ with −∇²φ = 2Gθ and φ = 0 on
the boundary; the torque is twice the integral of φ, and the shear stresses are its derivatives. For a square
section the torsion constant is 0.1406 a⁴ (a series solution), and the finite-element value converges to it
from below - as it must, since the displacement-type method is stiffer than reality and underestimates J - the
same computation handles an I-beam, a keyway or any cross-section a mesh can describe.
"""),
]

NOTEBOOKS["17_project_designing_a_cooling_fin"] = [
    md(r"""
# 17 · Project: designing a cooling fin from test data

**Problem.** An aluminium pin fin (6 mm diameter, 100 mm long) was tested on a heated base in a fan-driven
airflow: steady temperatures from eleven thermocouples along its length, and the tip temperature during the
warm-up. The task is to turn these data into a validated model and then into a design: estimate the heat
transfer coefficient h with its uncertainty, check the model against the transient test, choose the fin
diameter and length that dissipate a required heat flow with the least material, and make sure the fin does
not resonate with the fan's vibration. Every step uses a method from the course, and every number can be traced
back to the data files.
"""),
    setup_cell(["from engnumeric import bvp, ode, optimize as opt, fem, datasets"]),
    md("## 1. Read and clean the steady test"),
    code(r"""fin = pd.read_csv(datasets.path("fin_temperatures.csv"), comment="#")
print(fin.to_string(index=False))
log = []
bad = fin.T_C < -100
log.append(f"thermocouple {int(fin.thermocouple[bad].iloc[0])}: -999 (disconnected), dropped")
fin = fin[~bad].copy()
kel = fin.T_C > 200
log.append(f"thermocouple {int(fin.thermocouple[kel].iloc[0])}: {fin.T_C[kel].iloc[0]} logged in kelvin, converted")
fin.loc[kel, "T_C"] -= 273.15
print("\n".join(log))
x_obs, T_obs = fin.x_mm.to_numpy() / 1000, fin.T_C.to_numpy()"""),
    md("## 2. The model and its numerical solution"),
    code(r"""k, D0, L0, T_inf, T_b = 200.0, 0.006, 0.100, 20.0, 80.0

def fin_profile(h, D=D0, L=L0, n=100, x=None):
    # theta'' = m^2 theta, theta(0) = T_b - T_inf, convective tip k theta' + h theta = 0, by finite differences
    m2 = 4 * h / (k * D)
    xs, th = bvp.linear_fd(lambda s: 0 * s, lambda s: m2 + 0 * s, lambda s: 0 * s, 0.0, L, (T_b - T_inf, None), n, robin=(None, (h, k, 0.0)))
    return T_inf + (th if x is None else np.interp(x, xs, th))

def fin_exact(x, h, D=D0, L=L0):
    m = np.sqrt(4 * h / (k * D)); r = h / (m * k)
    return T_inf + (T_b - T_inf) * (np.cosh(m * (L - x)) + r * np.sinh(m * (L - x))) / (np.cosh(m * L) + r * np.sinh(m * L))

for n in (25, 50, 100, 200):
    print(f"n = {n:3d}: max difference from the analytic fin solution at h = 25: {np.max(np.abs(fin_profile(25.0, n=n) - fin_exact(np.linspace(0, L0, n + 1), 25.0))):.2e} K")"""),
    md(r"""
The finite-difference fin model (notebook 14) is checked against the analytic cosh/sinh solution before it is
trusted: second-order convergence, and 100 intervals put the discretisation error below 10⁻³ K - a hundred
times below the thermocouple noise. The numerical model is what the design will use, because it extends to
cases (varying section, radiation) where no formula exists.

## 3. Estimate h by nonlinear least squares
"""),
    code(r"""res = lambda p: fin_profile(p[0], x=x_obs) - T_obs
def jac(p, dh=1e-4):
    return ((fin_profile(p[0] + dh, x=x_obs) - fin_profile(p[0] - dh, x=x_obs)) / (2 * dh))[:, None]
fit = opt.levenberg_marquardt(res, [10.0], jac, tol=1e-10)
h_fit = fit.x[0]
r = res(fit.x); J = jac(fit.x)
s2 = r @ r / (len(r) - 1)
se_h = np.sqrt(s2 / (J[:, 0] @ J[:, 0]))
print(f"h = {h_fit:.3f} +/- {se_h:.3f} W/(m^2 K)  ({fit.iterations} Levenberg-Marquardt iterations); residual standard deviation {np.sqrt(s2):.3f} K")
print(f"95 % interval: [{h_fit - 1.96 * se_h:.2f}, {h_fit + 1.96 * se_h:.2f}] (the data were generated with h = 25 and 0.15 K noise)")
xx = np.linspace(0, L0, 200)
plt.plot(x_obs * 1000, T_obs, "o", label="thermocouples (cleaned)"); plt.plot(xx * 1000, fin_exact(xx, h_fit), label=f"model, h = {h_fit:.2f}")
plt.xlabel("x (mm)"); plt.ylabel("T (degC)"); plt.legend(); plt.show()
print("residuals (K):", np.round(r, 3))"""),
    md(r"""
The heat transfer coefficient enters the model nonlinearly, so it is fitted by Levenberg-Marquardt with the
fin solver inside the residual and a central-difference Jacobian. The residuals are the size of the
thermocouple noise and show no trend - the model fits - and the standard error from the Jacobian gives a 95 %
interval of about ±0.2 W/(m² K) that contains the value the data were generated with. The thermocouples near
the tip carry the information: the base temperature is imposed and says nothing about h.

## 4. Check against the transient test (method of lines, stiff)
"""),
    code(r"""tr = pd.read_csv(datasets.path("fin_transient.csv"), comment="#")
rho, cp, nx = 2700.0, 900.0, 40
dx = L0 / nx
alpha, beta = k / (rho * cp), 4 * h_fit / (rho * cp * D0)
def rhs(t, u):
    full = np.r_[T_b, u]
    ghost = full[-2] - 2 * dx * h_fit / k * (full[-1] - T_inf)
    ext = np.r_[full, ghost]
    return alpha * (ext[2:] - 2 * ext[1:-1] + ext[:-2]) / dx**2 - beta * (full[1:] - T_inf)
Jm = np.zeros((nx, nx))
for i in range(nx):
    Jm[i, i] = -2 * alpha / dx**2 - beta
    if i > 0: Jm[i, i - 1] = alpha / dx**2
    if i < nx - 1: Jm[i, i + 1] = alpha / dx**2
Jm[-1, -2] = 2 * alpha / dx**2; Jm[-1, -1] -= 2 * alpha / dx * h_fit / k
lam = np.linalg.eigvals(Jm).real
print(f"method-of-lines eigenvalues from {lam.min():.1f} to {lam.max():.4f} 1/s: stiffness ratio {lam.min() / lam.max():.0f}; explicit (Euler) step limit {2 / abs(lam.min()):.3f} s")
sim = ode.bdf(rhs, (0, 900), np.full(nx, T_inf), 5.0, order=2, jac=lambda t, u: Jm)
T_tip = np.interp(tr.t_s, sim["t"], sim["y"][:, -1])
print(f"BDF2 with 5 s steps: tip temperature vs the transient test, RMS difference {np.sqrt(np.mean((T_tip - tr.T_tip_C) ** 2)):.3f} K (test noise 0.1 K)")
t95 = sim["t"][np.argmax(sim["y"][:, -1] - T_inf >= 0.95 * (sim["y"][-1, -1] - T_inf))]
print(f"the tip reaches 95 % of its final rise after about {t95:.0f} s")
plt.plot(tr.t_s, tr.T_tip_C, "o", ms=3, label="transient test"); plt.plot(sim["t"], sim["y"][:, -1], label="model with the fitted h"); plt.xlabel("t (s)"); plt.ylabel("tip temperature (degC)"); plt.legend(); plt.show()"""),
    md(r"""
The fitted h was estimated from steady data alone; the transient test is an independent check. Discretised in
space, the transient fin is a stiff ODE system (real eigenvalues from −53 to −0.027 1/s, a ratio of about
2000), so it is integrated with BDF2 at 5 s steps - some 130 times the explicit stability limit - using the
constant Jacobian. The
predicted warm-up agrees with the measured tip temperatures to the test noise: the model is validated for both
steady and transient use.

## 5. Design: the lightest fin that dissipates 5 W
"""),
    code(r"""Q_req, L_max, D_min = 5.0, 0.20, 0.003
def Q_fin(D, L, h=h_fit):
    m = np.sqrt(4 * h / (k * D)); r = h / (m * k)
    return np.sqrt(h * np.pi * D * k * np.pi * D**2 / 4) * (T_b - T_inf) * (np.sinh(m * L) + r * np.cosh(m * L)) / (np.cosh(m * L) + r * np.sinh(m * L))
print(f"the tested fin (D = 6 mm, L = 100 mm) dissipates {Q_fin(D0, L0):.3f} W")
Dref, Lref = 0.006, 0.1
var = lambda z: (Dref * np.exp(z[0]), Lref * np.exp(z[1]))                   # logarithmic scaled variables
mass = lambda z: np.pi * var(z)[0] ** 2 / 4 * var(z)[1] / (np.pi * Dref**2 / 4 * Lref)   # relative to the tested fin
cons = [lambda z: 1 - Q_fin(*var(z)) / Q_req, lambda z: var(z)[1] / L_max - 1, lambda z: 1 - var(z)[0] / D_min]
des = opt.augmented_lagrangian(mass, [0.0, 0.0], ineq=cons, mu=10.0)
D_opt, L_opt = var(des["x"])
print(f"optimum: D = {D_opt * 1000:.3f} mm, L = {L_opt * 1000:.1f} mm, dissipating {Q_fin(D_opt, L_opt):.4f} W with {mass(des['x']):.3f} x the tested fin's mass")
for name, g, nu in zip(("heat duty >= 5 W", "length <= 200 mm", "diameter >= 3 mm"), cons, des["nu"]):
    print(f"  {name:<18}: g = {g(des['x']):+.2e}, multiplier {nu:.4f}")
m_opt = np.sqrt(4 * h_fit / (k * D_opt))
print(f"m L = {m_opt * L_opt:.2f}: fin efficiency tanh(mL)/(mL) = {np.tanh(m_opt * L_opt) / (m_opt * L_opt):.2f}")
print(f"check with the finite-difference model: Q = {k * np.pi * D_opt**2 / 4 * (fin_profile(h_fit, D_opt, L_opt, 400)[0] - fin_profile(h_fit, D_opt, L_opt, 400)[1]) / (L_opt / 400):.4f} W (one-sided difference)")"""),
    md(r"""
The heat duty rises with diameter and saturates with length (a long fin's tip approaches ambient temperature
and does little). The tested fin gives 2.26 W, so 5 W needs a bigger fin. Minimising the mass subject to
Q ≥ 5 W, in logarithmic scaled variables as in notebook 11, grows both dimensions - diameter by 72 %, length
by 26 % - to 3.7 times the tested mass: only the duty constraint is active. The optimum balances the two ways
of adding heat transfer, and lands at m L ≈ 0.9 with a fin efficiency of 0.80: making the fin longer instead
would push it into the inefficient, saturating range. The finite-difference model confirms the analytic heat
flow used in the optimisation (to the first-order accuracy of its base-flux difference).

## 6. Structural check: will the fan make it resonate?
"""),
    code(r"""E_al = 70e9
f_fan = 150.0                                                     # blade-pass excitation (Hz)
for D_, L_, lab in ((D0, L0, "tested fin"), (D_opt, L_opt, "optimised fin")):
    I = np.pi * D_**4 / 64; A = np.pi * D_**2 / 4
    fm = fem.beam_modes(np.linspace(0, L_, 21), E_al * I, rho * A, {0: "clamped"}, n_modes=2)
    f_exact = 1.8751**2 / (2 * np.pi * L_**2) * np.sqrt(E_al * I / (rho * A))
    print(f"{lab:<14}: first natural frequency {fm['frequency_hz'][0]:7.1f} Hz (formula {f_exact:7.1f}), second {fm['frequency_hz'][1]:7.1f} Hz; margin over the fan's {f_fan:.0f} Hz: x{fm['frequency_hz'][0] / f_fan:.1f}")"""),
    md(r"""
The fin is a cantilever; its first bending frequency from Hermite beam elements with consistent mass agrees
with the classical formula, f ∝ D/L². The optimised fin is longer, but its larger diameter more than
compensates, so its first mode rises slightly, to three times the fan's blade-pass frequency: resonance is not a
concern (a margin of two or more is the usual guideline).

## 7. The report
"""),
    code(r"""report = f'''# Cooling-fin design from test data

Data: {len(x_obs)} of 11 thermocouples used ({'; '.join(log)}); transient tip record, 61 points.
Model: fin equation by second-order finite differences (100 intervals, error < 1e-3 K against the analytic solution).
Heat transfer coefficient: h = {h_fit:.2f} +/- {se_h:.2f} W/(m^2 K) (Levenberg-Marquardt, residual s.d. {np.sqrt(s2):.2f} K, no trend).
Validation: transient warm-up predicted with the fitted h by the method of lines (BDF2, 5 s steps) to {np.sqrt(np.mean((T_tip - tr.T_tip_C) ** 2)):.2f} K RMS.
Design (Q >= {Q_req} W, L <= {L_max * 1000:.0f} mm, D >= {D_min * 1000:.0f} mm, minimum mass): D = {D_opt * 1000:.2f} mm, L = {L_opt * 1000:.1f} mm, {mass(des['x']):.2f} x the tested fin's mass.
Structure: first natural frequency {fem.beam_modes(np.linspace(0, L_opt, 21), E_al * np.pi * D_opt**4 / 64, rho * np.pi * D_opt**2 / 4, {0: "clamped"}, n_modes=1)['frequency_hz'][0]:.0f} Hz, well above the {f_fan:.0f} Hz fan excitation.
Caveats: h is assumed uniform and independent of fin geometry; a new diameter changes the flow around the fin, so the design should be re-tested.
'''
print(report)"""),
    md(r"""
The report states where each number comes from - which data were used and how they were repaired, which
method produced each result, how it was checked - and what the analysis assumes. The last caveat matters most:
h was measured for a 6 mm fin, and the convection coefficient of a cylinder in cross-flow depends on its
diameter, so the optimised design is a well-founded proposal to test, not a guarantee.
"""),
]


# =====================================================================================================
# Teaching layer
def _x(objectives, prereq, time, inside, exercises=(), implement=""):
    return dict(
        objectives=objectives, prereq=prereq, time=time, inside=inside, exercises=list(exercises), implement=implement
    )


EXTRAS["00_python_for_numerical_computing"] = _x(
    [
        "use vectorised NumPy and count operations",
        "read iteration histories and plot convergence on log scales",
        "measure orders of convergence",
        "validate against references and exact results reproducibly",
    ],
    "basic Python",
    "45 min",
    [
        md(r"""
## Inside the algorithm: the observed order of convergence
"""),
        code(r"""e = [abs(x - root) for x in methods["Newton"].history if abs(x - root) > 0]
p = [np.log(e[k + 1] / e[k]) / np.log(e[k] / e[k - 1]) for k in range(1, len(e) - 1)]
print("by hand:", np.round(p, 3), "\nlibrary:", np.round(floating.observed_order(e), 3))"""),
    ],
    [
        "For f(x) = cos x - x, run bisection, secant and Newton from sensible starts, plot their errors on a semi-log "
        "scale, and measure their orders. How many function evaluations does each need for 12 correct digits?",
        "Integrate e^(-x^2) over [0, 3] with the composite trapezoid rule for n = 4, 8, ..., 1024 and plot the error on "
        "log-log axes. Measure the order from the slope. Why does it look much better than 2 at first? (Hint: the "
        "Euler-Maclaurin formula and the derivative at the ends.)",
    ],
    "**Implement it yourself:** write `observed_order(errors)` and check it on the sequence e_k = 10^(-2^k), whose "
    "order is exactly 2.",
)

EXTRAS["01_floating_point_and_error_analysis"] = _x(
    [
        "decompose IEEE 754 doubles and reason with ulps and machine epsilon",
        "recognise and remove cancellation",
        "control accumulated error in sums",
        "separate conditioning from stability using backward error",
    ],
    "notebook 00",
    "60 min",
    [
        md(r"""
## Inside the algorithm: Kahan summation
"""),
        code(r"""s = c = 0.0
for v_ in vals:
    y_ = v_ - c
    t_ = s + y_
    c = (t_ - s) - y_
    s = t_
print("by hand:", s, "; library:", fl.kahan_sum(vals), "; exact:", exact)"""),
    ],
    [
        "The function f(x) = (e^x - 1)/x suffers cancellation for small x. Show it for x = 10^-k, k = 1..15, then fix it "
        "in two ways: with numpy.expm1, and with the trick (e^x - 1)/log(e^x) (Higham). Explain why the second works.",
        "Compute the condition number of evaluating f(x) = x - sin x and of g(x) = 1/(1 - x) near x = 1. For each, find an "
        "input where a stable algorithm must still lose 8 digits.",
    ],
    "**Implement it yourself:** find machine epsilon for float32 and float64 by halving, and the smallest positive "
    "normal and subnormal numbers by repeated division; compare with numpy.finfo.",
)

EXTRAS["02_roots_of_equations"] = _x(
    [
        "compare bracketing and open methods",
        "measure convergence orders and cost per digit",
        "handle multiple roots and accelerate linear convergence",
        "find all roots of polynomials and judge their conditioning",
    ],
    "notebook 01",
    "75 min",
    [
        md(r"""
## Inside the algorithm: the Illinois step
"""),
        code(r"""a_, b_, fa, fb, side = 0.0, 1.3, f(0.0), f(1.3), 0
for k in range(1, 40):
    c_ = (a_ * fb - b_ * fa) / (fb - fa); fc = f(c_)
    if fc * fb < 0:
        a_, fa, b_, fb, side = b_, fb, c_, fc, 0
    else:
        b_, fb = c_, fc
        if side == 1:
            fa /= 2
        side = 1
    if abs(fc) < 1e-14:
        break
print("by hand: root", c_, "after", k, "iterations; library:", roots.regula_falsi(f, 0.0, 1.3).iterations)"""),
    ],
    [
        "Solve Kepler's equation for e = 0.99 and mean anomalies M from 0.01 to pi with Newton from E0 = M and from "
        "E0 = pi. Plot the iteration counts. Then use Halley's method: when is the extra derivative worth it?",
        "The Colebrook equation relates friction factor f and Reynolds number. Rewrite it as a fixed point in 1/sqrt(f), "
        "iterate, accelerate with Aitken, and compare the iteration counts with Brent's method.",
    ],
    "**Implement it yourself:** write Horner's scheme returning p(x) and p'(x), use it inside Newton to find a root of "
    "the van der Waals cubic, deflate, and find the remaining roots of the quadratic by the stable formula.",
)

EXTRAS["03_nonlinear_systems"] = _x(
    [
        "apply Newton's method to systems with analytic and difference Jacobians",
        "globalise it with a line search",
        "use Broyden's update",
        "trace solution branches by continuation and homotopy",
    ],
    "notebook 02",
    "60 min",
    [
        md(r"""
## Inside the algorithm: a Newton step for a system
"""),
        code(r"""x_ = np.array([1.0, -1.0])
for k in range(6):
    dx = np.linalg.solve(J(x_), -F(x_)); x_ = x_ + dx
    print(f"step {k + 1}: ||F|| = {np.linalg.norm(F(x_)):.2e}")
print("library:", res.x)"""),
    ],
    [
        "A two-bar truss with a vertical load P undergoes large displacement: equilibrium is two nonlinear equations "
        "in the node's (u, v). Solve for P from 0 to its limit with continuation; what happens to Newton's method at the "
        "snap-through load, and why?",
        "Chemical equilibrium of CO + H2O = CO2 + H2 and CH4 + H2O = CO + 3H2 at given K1, K2 is a 2 x 2 system in the "
        "extents. Solve it with Newton and with Broyden from a poor guess, and compare function evaluations.",
    ],
    "**Implement it yourself:** implement Broyden's good update of the inverse Jacobian with the Sherman-Morrison "
    "formula and reproduce the library's iteration count on the notebook's system.",
)

EXTRAS["04_linear_systems_direct_methods"] = _x(
    [
        "factor A as PA = LU and reuse the factors",
        "explain pivoting and growth factors",
        "exploit symmetry and bandedness",
        "estimate condition numbers and distinguish forward from backward error",
    ],
    "notebook 01",
    "75 min",
    [
        md(r"""
## Inside the algorithm: Doolittle elimination with partial pivoting
"""),
        code(r"""U_ = A.copy(); L_ = np.eye(3); p_ = np.arange(3)
for k in range(2):
    i = k + np.argmax(np.abs(U_[k:, k]))
    U_[[k, i]] = U_[[i, k]]; L_[[k, i], :k] = L_[[i, k], :k]; p_[[k, i]] = p_[[i, k]]
    L_[k + 1:, k] = U_[k + 1:, k] / U_[k, k]
    U_[k + 1:, k:] -= np.outer(L_[k + 1:, k], U_[k, k:])
print("by hand U:\n", np.round(U_, 12), "\nlibrary U:\n", f["U"])"""),
    ],
    [
        "Remove the diagonal members of the Pratt truss one at a time and try to solve: which removals make the stiffness "
        "matrix singular (a mechanism), and how does the LU factorisation reveal it? Then make one diagonal 10^8 times "
        "softer and report the condition number and the accuracy of the deflection.",
        "Time-free cost study: count the flops of LU for n = 100, 200, 400 using the 2n^3/3 formula and of 100 solves "
        "with the factors. For a truss with 10^4 nodes and bandwidth 40, compare dense and banded elimination costs.",
    ],
    "**Implement it yourself:** write the Cholesky factorisation column by column and use it to solve the truss "
    "system; check against `linalg.cholesky` and `numpy.linalg.solve`.",
)

EXTRAS["05_iterative_methods_and_multigrid"] = _x(
    [
        "analyse stationary methods through iteration matrices and spectral radii",
        "choose the optimal SOR factor",
        "use preconditioned CG, GMRES and BiCGSTAB",
        "explain and apply multigrid's O(n) complexity",
    ],
    "notebook 04",
    "75 min",
    [
        md(r"""
## Inside the algorithm: conjugate gradients in ten lines
"""),
        code(r"""x_ = np.zeros_like(b2); r_ = b2.copy(); p_ = r_.copy(); rr = r_ @ r_
for k in range(2000):
    Ap = P2 @ p_; alpha = rr / (p_ @ Ap)
    x_ += alpha * p_; r_ -= alpha * Ap
    rr_new = r_ @ r_
    if np.sqrt(rr_new) / np.linalg.norm(b2) < 1e-8:
        break
    p_ = r_ + rr_new / rr * p_; rr = rr_new
print("by hand:", k + 1, "iterations; library:", cg.iterations)"""),
    ],
    [
        "For the 2-D Poisson problem measure SOR's iterations at omega = 1, 1.5, 1.8, 1.9 and the optimal value for grids "
        "m = 15, 31, 63. Plot iterations against m for Gauss-Seidel and optimal SOR and confirm the n^2 and n growth.",
        "Make the plate's conductivity jump by a factor of 100 across a line (a composite). How do CG, CG with incomplete "
        "Cholesky and multigrid (which assumes constant coefficients here) cope? Explain the multigrid result.",
    ],
    "**Implement it yourself:** write one two-grid cycle for the 1-D Poisson problem (smooth, restrict, solve the "
    "coarse problem exactly, interpolate, smooth) and measure its convergence factor.",
)

EXTRAS["06_eigenvalues_and_the_svd"] = _x(
    [
        "use power, inverse and Rayleigh-quotient iteration and predict their rates",
        "explain the shifted QR algorithm with Hessenberg reduction and deflation",
        "solve generalised vibration problems",
        "use the SVD for conditioning, low-rank approximation and PCA",
    ],
    "notebook 04",
    "75 min",
    [
        md(r"""
## Inside the algorithm: one shifted QR step
"""),
        code(r"""H2, _ = eigen.hessenberg(G)
mu = H2[-1, -1]
Qs, Rs = np.linalg.qr(H2 - mu * np.eye(5))
H3 = Rs @ Qs + mu * np.eye(5)
print("last subdiagonal entry before and after one step:", f"{abs(H2[-1, -2]):.2e} -> {abs(H3[-1, -2]):.2e}")
print("eigenvalues preserved:", np.allclose(np.sort(np.linalg.eigvals(H3).real), np.sort(np.linalg.eigvals(G).real)))"""),
    ],
    [
        "Add a tuned mass damper on top of the building (mass 5 % of the top floor, stiffness tuned to the first mode) and "
        "recompute the frequencies. How does the first mode split? Plot the new mode shapes.",
        "For the smooth field of the notebook, add noise of standard deviation 0.01 and plot the singular values. Choose the "
        "rank at which the singular values meet the noise level and show that the truncated SVD removes most of the noise.",
    ],
    "**Implement it yourself:** write inverse iteration with a fixed shift using one LU factorisation and find the "
    "building's second mode; compare with Jacobi's method.",
)

EXTRAS["07_interpolation_and_approximation"] = _x(
    [
        "interpolate stably in barycentric form and choose good nodes",
        "use Chebyshev series and Clenshaw's recurrence",
        "select spline end conditions and monotone interpolants",
        "compute minimax and RBF approximations",
    ],
    "notebook 04",
    "75 min",
    [
        md(r"""
## Inside the algorithm: barycentric evaluation
"""),
        code(r"""xn = approx.chebyshev_points(9); yn = runge(xn)
w = approx.barycentric_weights(xn)
t0 = 0.123
val = np.sum(w * yn / (t0 - xn)) / np.sum(w / (t0 - xn))
print("by hand:", val, "; library:", approx.barycentric(xn, yn)(t0)[0])"""),
    ],
    [
        "Integrate the power curve against a Weibull wind-speed distribution (shape 2, scale 8 m/s) to get the mean power, "
        "using the not-a-knot spline and PCHIP. By how much does the spline's overshoot change the annual energy?",
        "Approximate e^x on [0, ln 2] (the core of an exp routine) by minimax polynomials of degree 2 to 6 and plot the "
        "error against degree. What degree does double precision need, and how does that compare with Taylor series?",
    ],
    "**Implement it yourself:** build the natural cubic spline by solving the tridiagonal system for the second "
    "derivatives with the Thomas algorithm and compare with `approx.CubicSpline`.",
)

EXTRAS["08_least_squares_and_data_fitting"] = _x(
    [
        "choose between normal equations, QR and SVD by conditioning",
        "fit nonlinear models with Gauss-Newton and Levenberg-Marquardt",
        "obtain parameter uncertainties and correlations from the Jacobian",
        "fit ODE models and weighted data",
    ],
    "notebooks 04 and 06",
    "75 min",
    [
        md(r"""
## Inside the algorithm: one Gauss-Newton step
"""),
        code(r"""p = np.array([300.0, 8.0])
step = np.linalg.lstsq(jac(p), -resid(p), rcond=None)[0]
print("first Gauss-Newton step from (300, 8):", step, "-> new parameters", p + step, "; library's first iterate:", gn.history[1])"""),
    ],
    [
        "Refit the Ramberg-Osgood law with E as a third free parameter. How large do the standard errors become, and what "
        "does the correlation matrix say about fitting E and sigma_y together from these data?",
        "Fit the kinetics using only the C_A measurements, then only C_C. Which rate constants remain identifiable in each "
        "case? Use the singular values of the Jacobian to explain.",
    ],
    "**Implement it yourself:** write Levenberg-Marquardt with the lambda update rule of the notebook and reproduce the "
    "Ramberg-Osgood fit from the start (150, 3).",
)

EXTRAS["09_fourier_analysis_and_the_fft"] = _x(
    [
        "implement the radix-2 FFT and understand Bluestein's algorithm",
        "read spectra: resolution, leakage, windows, scalloping",
        "recognise and prevent aliasing",
        "use FFTs for convolution and spectral derivatives",
    ],
    "notebook 06",
    "75 min",
    [
        md(r"""
## Inside the algorithm: the recursive FFT in five lines
"""),
        code(r"""def fft_rec(v):
    n = len(v)
    if n == 1:
        return v.astype(complex)
    even, odd = fft_rec(v[0::2]), fft_rec(v[1::2])
    tw = np.exp(-2j * np.pi * np.arange(n // 2) / n) * odd
    return np.r_[even + tw, even - tw]
print("recursive FFT vs numpy:", f"{np.max(np.abs(fft_rec(x) - np.fft.fft(x))):.1e}")"""),
    ],
    [
        "Analyse the first 0.25 s of the gearbox record. Can you still separate the 598 Hz alias from the 600 Hz sideband? "
        "Zero-padding to 2 s: does it help, and why not?",
        "Filter the gearbox signal with a band-pass around 575 Hz by zeroing FFT coefficients, compute the envelope with "
        "the analytic signal (the FFT-based Hilbert transform), and find the modulation frequency. What does it identify?",
    ],
    "**Implement it yourself:** write the recursive radix-2 FFT and count its multiplications for n = 2^k; confirm "
    "(n/2) log2 n.",
)

EXTRAS["10_numerical_differentiation_and_integration"] = _x(
    [
        "derive difference formulas and find the optimal step",
        "use Richardson extrapolation, the complex step and AD",
        "compare Newton-Cotes, Romberg and Gauss rules and construct Gauss rules by Golub-Welsch",
        "integrate adaptively, over singularities and in many dimensions",
    ],
    "notebook 06",
    "90 min",
    [
        md(r"""
## Inside the algorithm: Golub-Welsch for Gauss-Legendre
"""),
        code(r"""n_ = 5
k_ = np.arange(1, n_)
Jm = np.diag(k_ / np.sqrt(4 * k_**2 - 1), 1); Jm = Jm + Jm.T
ev, V = np.linalg.eigh(Jm)
print("nodes:", np.round(ev, 12)); print("weights 2 v0^2:", np.round(2 * V[0] ** 2, 12)); print("library:", np.round(q.gauss(5)[1], 12))"""),
    ],
    [
        "The 1/7 power law is an approximation; a laminar profile u = U(1 - (r/R)^2) is exact for laminar flow. Integrate "
        "both profiles with 3-point Gauss-Legendre and explain why the laminar one is exact.",
        "Compute the gradient of the compliance C = F.u of the notebook-04 truss with respect to all 21 member areas by the "
        "adjoint method - the reverse-mode idea applied to a linear solve: dC/dA_k = -u^T (dK/dA_k) u, one solve for all "
        "21 derivatives - and compare with finite differences, which need 21 extra solves.",
    ],
    "**Implement it yourself:** write adaptive Simpson recursively with the (S2 - S1)/15 correction and count its "
    "evaluations on the pipe-flow integrand against tanh-sinh.",
)

EXTRAS["11_optimisation"] = _x(
    [
        "explain steepest descent's zigzag and the role of curvature",
        "use Newton, trust-region, CG and quasi-Newton methods",
        "state and check KKT conditions; use penalty, augmented Lagrangian and SQP",
        "solve LPs by interior points and multimodal problems globally",
    ],
    "notebooks 03 and 08",
    "90 min",
    [
        md(r"""
## Inside the algorithm: the BFGS update
"""),
        code(r"""H_ = np.eye(2); x_ = np.array(x0); g_ = opt.rosenbrock_grad(x_)
p_ = -H_ @ g_; a_ = opt.wolfe(opt.rosenbrock, opt.rosenbrock_grad, x_, p_)
s_ = a_ * p_; y_ = opt.rosenbrock_grad(x_ + s_) - g_
rho_ = 1 / (s_ @ y_); V_ = np.eye(2) - rho_ * np.outer(s_, y_)
H_new = V_ @ H_ @ V_.T + rho_ * np.outer(s_, s_)
print("secant condition H y = s:", np.allclose(H_new @ y_, s_), "; H stays positive definite:", bool(np.all(np.linalg.eigvalsh(H_new) > 0)))"""),
    ],
    [
        "Add a deflection-free natural-frequency constraint to the column (first bending frequency of the free-standing tube "
        ">= 5 Hz) and re-optimise. Which constraints are active now, and what are their multipliers?",
        "Write the production-planning LP of a workshop with three products and four machines (invent realistic data), solve "
        "it with the interior-point method, and use the shadow prices to decide which machine to buy more time on.",
    ],
    "**Implement it yourself:** write steepest descent with a backtracking line search and compare its iterations on the "
    "notebook's quadratic with those of the exact-step version.",
)

EXTRAS["12_initial_value_problems"] = _x(
    [
        "read Butcher tableaux and verify order conditions",
        "measure the order of RK methods",
        "use adaptive step control, dense output and events",
        "choose symplectic integrators for long-time Hamiltonian dynamics",
    ],
    "notebooks 02 and 10",
    "75 min",
    [
        md(r"""
## Inside the algorithm: one RK4 step from its tableau
"""),
        code(r"""tab = ode.TABLEAUX["rk4"]
y_, t_, h_ = np.array([1.0]), 0.0, 0.1
K = []
for i in range(4):
    K.append(f(t_ + tab.c[i] * h_, y_ + h_ * sum(tab.A[i, j] * K[j] for j in range(i))))
print("by hand:", y_ + h_ * sum(bi * ki for bi, ki in zip(tab.b, K)), "; library:", ode.rk_step(tab, f, t_, y_, h_))"""),
    ],
    [
        "Find the launch angle that maximises the drag-affected range by combining the event-located range with "
        "Brent's minimiser (notebook 11). How does the optimal angle change with the drag coefficient?",
        "Integrate the Kepler orbit with e = 0.99 over 10 periods with Dormand-Prince at rtol 1e-6 and with Stormer-Verlet "
        "at a fixed step using the same number of force evaluations. Which keeps the orbit closed, and which the energy?",
    ],
    "**Implement it yourself:** write Heun's method with an embedded Euler error estimate and a simple step-size "
    "controller h_new = 0.9 h (tol/err)^(1/2); test it on the Kepler orbit.",
)

EXTRAS["13_stiffness_and_stability"] = _x(
    [
        "compute stability functions and regions",
        "distinguish A-stability from L-stability",
        "recognise stiffness and choose implicit methods",
        "apply BDF and Radau methods to kinetics and the method of lines",
    ],
    "notebook 12",
    "75 min",
    [
        md(r"""
## Inside the algorithm: one backward-Euler step by Newton
"""),
        code(r"""y_old, t_new, h_ = np.array([1.0]), 0.05, 0.05
z = y_old.copy()
for _ in range(5):
    G = z - y_old - h_ * stiff(t_new, z)
    z = z - G / (1 - h_ * lam)
print("by hand:", z, "; library:", ode.bdf(stiff, (0, 0.05), [1.0], 0.05, 1)["y"][-1])"""),
    ],
    [
        "For the Van der Pol oscillator with mu = 1000, compare the number of steps taken by Dormand-Prince and by BDF2 "
        "with a step chosen for accuracy over two periods. Plot the solution and mark where each method spends its steps.",
        "Solve the method-of-lines heat equation with the trapezoidal rule and with BDF2 at h = 0.02 from the discontinuous "
        "initial data of notebook 15. Which one rings, and why? Relate it to R(-infinity).",
    ],
    "**Implement it yourself:** write BDF2 with a fixed step and a Newton solve using a supplied Jacobian; reproduce the "
    "Robertson result at t = 40.",
)

EXTRAS["14_boundary_value_problems_and_spectral_methods"] = _x(
    [
        "discretise BVPs with Dirichlet and Robin conditions",
        "solve nonlinear BVPs by Newton and by shooting",
        "compute Sturm-Liouville eigenvalues for vibration and buckling",
        "use Chebyshev collocation and recognise exponential convergence",
    ],
    "notebooks 04, 07 and 12",
    "75 min",
    [
        md(r"""
## Inside the algorithm: the ghost-point Robin condition
"""),
        code(r"""n_ = 10; hh = L / n_
A_ = np.zeros((n_ + 1, n_ + 1)); b_ = np.zeros(n_ + 1)
A_[0, 0] = 1; b_[0] = Tb
for i in range(1, n_):
    A_[i, i - 1: i + 2] = [1, -(2 + hh**2 * m**2), 1]
A_[n_, n_ - 1] = 2; A_[n_, n_] = -(2 + hh**2 * m**2) - 2 * hh * h / k      # ghost node eliminated
print("by hand:", np.linalg.solve(A_, b_)[-1], "; library:", bvp.linear_fd(lambda x: 0 * x, lambda x: m**2 + 0 * x, lambda x: 0 * x, 0.0, L, (Tb, None), n_, robin=(None, (h, k, 0.0)))[1][-1])"""),
    ],
    [
        "Replace the radiating fin's fixed tip temperature by the physical condition -k T'(L) = h (T - T_inf) + "
        "eps sigma (T^4 - T_inf^4), solve with shooting (guess T(L) or T'(0)), and compare the heat flow with the "
        "convection-only fin.",
        "Trace Bratu's two branches: for lambda from 0.1 to 3.5 compute both solutions by continuation and plot max y "
        "against lambda. Locate the turning point and explain why Newton struggles near it.",
    ],
    "**Implement it yourself:** build the Chebyshev differentiation matrix from Trefethen's formula and solve "
    "u'' = e^(4x) with N = 16; reproduce the error of the library.",
)

EXTRAS["15_parabolic_and_hyperbolic_pdes"] = _x(
    [
        "analyse schemes by von Neumann's method",
        "explain FTCS's stability limit and Crank-Nicolson's oscillations",
        "control numerical diffusion and dispersion with flux limiters",
        "apply the CFL condition and handle shocks conservatively",
    ],
    "notebooks 09 and 13",
    "90 min",
    [
        md(r"""
## Inside the algorithm: one flux-limited update
"""),
        code(r"""u_ = shape.copy(); du = np.roll(u_, -1) - u_; dum = u_ - np.roll(u_, 1)
with np.errstate(divide="ignore", invalid="ignore"):
    rr = np.where(du != 0, dum / np.where(du != 0, du, 1), 0.0)
phi = np.maximum(0, np.minimum(1, rr))                          # minmod
flux = u_ + 0.5 * (1 - nu) * phi * du
by_hand = u_ - nu * (flux - np.roll(flux, 1))
print("max difference from the library:", np.max(np.abs(by_hand - pde.advect(shape, 1.0, 1 / n, nu / n, 1, "minmod"))))"""),
    ],
    [
        "Repeat the river simulation with first-order upwind advection and compare the peak concentration with the analytic "
        "solution. Estimate the numerical dispersion coefficient U dx (1 - nu)/2 and show it explains the difference.",
        "Solve the heat equation with the hot-band initial data using Crank-Nicolson with two initial backward-Euler steps "
        "(Rannacher smoothing). Does it remove the oscillations while keeping second-order accuracy?",
    ],
    "**Implement it yourself:** write the Lax-Wendroff scheme for periodic advection and measure its order on a sine "
    "wave; then add the superbee limiter.",
)

EXTRAS["16_elliptic_pdes_and_finite_elements"] = _x(
    [
        "solve Laplace and Poisson problems with Dirichlet data",
        "derive and assemble 1-D finite elements and measure L2 and H1 rates",
        "use beam elements for deflection and vibration",
        "assemble 2-D linear triangles, pass the patch test and solve torsion problems",
    ],
    "notebooks 05 and 14",
    "90 min",
    [
        md(r"""
## Inside the algorithm: one triangle's stiffness matrix
"""),
        code(r"""xy = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
M_ = np.column_stack([np.ones(3), xy]); area = 0.5 * abs(np.linalg.det(M_))
B = np.linalg.inv(M_)[1:, :]
Ke = area * B.T @ B
print(Ke, "\nrow sums (must be zero):", Ke.sum(axis=1))"""),
    ],
    [
        "Compute the torsion constant of a 2:1 rectangular section and compare with the series value 0.229 a b^3 "
        "(b the short side). Then cut a square keyway into one side (remove elements) and find the loss of stiffness.",
        "For the cantilever beam, compare the natural frequencies from the consistent mass matrix with those from a lumped "
        "(diagonal) mass matrix for 2, 4, 8 elements. Which converges from above, which from below?",
    ],
    "**Implement it yourself:** assemble the 1-D linear-element stiffness matrix and load vector for -u'' = 1 by hand for "
    "four elements and check the nodal exactness.",
)

EXTRAS["17_project_designing_a_cooling_fin"] = _x(
    [
        "clean experimental data with a documented log",
        "fit a model with a numerical solver inside and quantify uncertainty",
        "validate a model on independent data with a stiff solver",
        "optimise a design with constraints and check it structurally",
    ],
    "notebooks 08, 11, 13, 14 and 16",
    "2-3 h",
    [
        md(r"""
## Inside the analysis: the sensitivity of the temperatures to h
"""),
        code(r"""sens = jac([h_fit])[:, 0]
for xi, s in zip(x_obs * 1000, sens):
    print(f"x = {xi:5.1f} mm: dT/dh = {s:+.3f} K per W/(m^2 K)")
print("the base thermocouple carries no information about h; those near the tip carry the most")"""),
    ],
    [
        "Estimate h and the conductivity k together from the steady data. Are they separately identifiable? Use the "
        "correlation of the estimates and the singular values of the Jacobian to explain.",
        "Redo the design with h depending on diameter as h = 25 (D/6 mm)^(-0.4) (a Hilpert-type correlation). How much do "
        "the optimal dimensions and mass change?",
    ],
    "**Implement it yourself:** replace the analytic heat flow in the optimisation by the finite-difference model with a "
    "second-order one-sided difference at the base and show that the optimum is unchanged to 0.1 %.",
)


def apply_extras(name, cells):
    ex = EXTRAS[name]
    header = md(
        "**What you will learn**\n"
        + "\n".join(f"- {o}" for o in ex["objectives"])
        + f"\n\n**Before you start:** {ex['prereq']}  ·  **Time:** about {ex['time']}"
    )
    cells = [cells[0], header] + list(cells[1:])
    idx = [i for i, c in enumerate(cells) if c.cell_type == "markdown" and "## Exercises" in c.source]
    if idx:
        i = idx[0]
        n_items = len(re.findall(r"^\d+\. ", cells[i].source, flags=re.MULTILINE))
        cells[i] = md(cells[i].source.rstrip() + f"\n{n_items + 1}. {ex['implement']}")
        return cells[:i] + list(ex["inside"]) + cells[i:]
    items = ex["exercises"] + [ex["implement"]]
    exercises = md("## Exercises\n" + "\n".join(f"{k}. {t}" for k, t in enumerate(items, 1)))
    return cells + list(ex["inside"]) + [exercises]


def write_all(run: bool = True, only=()):
    import nbclient

    for name in sorted(NOTEBOOKS):
        if only and not name.startswith(tuple(only)):
            continue
        cells = apply_extras(name, NOTEBOOKS[name])
        nb = new_notebook(
            cells=cells,
            metadata={
                "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                "language_info": {"name": "python"},
            },
        )
        if run:
            nbclient.NotebookClient(
                nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}
            ).execute()
        nbformat.write(nb, HERE / f"{name}.ipynb")
        print("wrote", name)


if __name__ == "__main__":
    write_all(run="--no-run" not in sys.argv, only=[a for a in sys.argv[1:] if not a.startswith("--")])
