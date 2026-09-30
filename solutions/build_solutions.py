"""Build the worked solutions to every exercise of the course, as executed notebooks.

The exercise texts are taken from ../notebooks/build_notebooks.py, so questions and solutions cannot
drift apart; the build fails if a notebook's number of solutions differs from its number of exercises.

    python solutions/build_solutions.py            # build and execute all solution notebooks
    python solutions/build_solutions.py 05 12      # only those whose names start with 05 or 12
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_notebook

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("course", HERE.parent / "notebooks" / "build_notebooks.py")
course = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(course)
md, code = course.md, course.code
SOLUTIONS: dict[str, dict] = {}


def solutions(name, setup="", imports=()):
    """Register the solutions of one course notebook: a function returning one list of cells per exercise."""

    def deco(fn):
        SOLUTIONS[name] = {"setup": setup, "imports": list(imports), "answers": fn()}
        return fn

    return deco


def exercises(name) -> list[str]:
    cells = course.apply_extras(name, list(course.NOTEBOOKS[name]))
    text = [c.source for c in cells if c.cell_type == "markdown" and "## Exercises" in c.source][0]
    items = re.split(r"\n(?=\d+\. )", text.split("## Exercises")[1].strip())
    return [re.sub(r"^\d+\.\s*", "", it).strip() for it in items]


def notebook_cells(name) -> list:
    title = re.sub(r"^#\s*", "", course.NOTEBOOKS[name][0].source.splitlines()[0])
    entry = SOLUTIONS[name]
    ex = exercises(name)
    if len(ex) != len(entry["answers"]):
        raise ValueError(f"{name}: {len(ex)} exercises but {len(entry['answers'])} solutions")
    cells = [
        md(f"""
# Solutions · {title}

Worked solutions to the exercises of [notebook {name[:2]}](../notebooks/{name}.ipynb). Try each exercise
yourself before reading its solution - the learning happens in the attempt. Solutions are one way to
answer each question; other correct approaches exist.
"""),
        course.setup_cell(entry["imports"]),
    ] + ([code(entry["setup"])] if entry["setup"] else [])
    for i, (text, answer) in enumerate(zip(ex, entry["answers"]), 1):
        cells.append(md(f"## Exercise {i}\n\n{text}"))
        cells.extend(answer)
    return cells


def write_all(only=()):
    import nbclient

    for name in SOLUTIONS:
        if only and not name.startswith(tuple(only)):
            continue
        nb = new_notebook(
            cells=notebook_cells(name),
            metadata={
                "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                "language_info": {"name": "python"},
            },
        )
        nbclient.NotebookClient(
            nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}
        ).execute()
        path = HERE / f"{name[:2]}_solutions.ipynb"
        nbformat.write(nb, path)
        print("wrote", path.name)


@solutions(
    "00_python_for_numerical_computing",
    imports=["from scipy import optimize as sopt", "from engnumeric import roots, quadrature, floating as fl"],
)
def _():
    return [
        [
            code(r"""f = lambda x: np.cos(x) - x                          # noqa: E731
df = lambda x: -np.sin(x) - 1                         # noqa: E731
root = sopt.brentq(f, 0, 1, xtol=1e-16)
runs = {"bisection": (roots.bisection(f, 0.0, 1.0, tol=1e-14), 1, 2), "secant": (roots.secant(f, 0.0, 1.0), 1, 2),
        "Newton": (roots.newton(f, df, 1.0), 2, 0)}
for name, (res, per_it, start) in runs.items():
    err = [abs(x - root) for x in res.history]
    k12 = next(k for k, e in enumerate(err) if e < 1e-12)
    plt.semilogy([max(e, 1e-17) for e in err], "o-", label=name)
    orders = fl.observed_order([e for e in err if e > 0])
    print(f"{name:<9}: 12 digits after {k12:2d} iterations = {start + per_it * k12:2d} evaluations; observed orders {np.round(orders[1:5], 2)}")
plt.xlabel("iteration"); plt.ylabel("|error|"); plt.legend(); plt.show()"""),
            md(r"""
Bisection gains one bit per evaluation (about 40 evaluations for 12 digits); the secant method needs only a
handful because its order is 1.618; Newton needs even fewer iterations but spends two evaluations on each
(f and f′). Measured in evaluations the secant and Newton methods are close - which is why derivative-free
superlinear methods are so popular when f′ costs as much as f.
"""),
        ],
        [
            code(r"""g = lambda x: np.exp(-(x**2))                         # noqa: E731
exact = quadrature.gauss_legendre(g, 0, 3, 60)
ns = 4 * 2 ** np.arange(9)
errs = np.array([abs(quadrature.composite(g, 0, 3, n, "trapezoid") - exact) for n in ns])
plt.loglog(ns, errs, "o-"); plt.xlabel("n"); plt.ylabel("error"); plt.show()
print("local slopes:", np.round(np.log2(errs[:-1] / errs[1:]), 2))
print(f"Euler-Maclaurin leading term h^2/12 |f'(3) - f'(0)| at n = 1024: {(3 / 1024) ** 2 / 12 * abs(-6 * np.exp(-9)):.2e}; observed {errs[-1]:.2e}")"""),
            md(r"""
The error first falls much faster than h² and only settles to slope 2 at large n. By the Euler-Maclaurin
formula the trapezoid error is (h²/12)(f′(b) − f′(a)) + O(h⁴) + ..., with coefficients built from the odd
derivatives at the ends. Here f′(0) = 0 and f′(3) = −6e⁻⁹ ≈ −7×10⁻⁴, so the h² term has a tiny coefficient;
the integrand behaves almost like a smooth periodic function (all end derivatives near zero), for which the
trapezoid rule converges exponentially. Only when that exponential part has died does the small h² term show.
"""),
        ],
        [
            code(r"""def observed_order(e):
    e = np.asarray(e, float)
    return np.log(e[2:] / e[1:-1]) / np.log(e[1:-1] / e[:-2])

seq = 10.0 ** -(2.0 ** np.arange(5))
print("sequence:", seq)
print("by hand:", observed_order(seq), " library:", fl.observed_order(seq))"""),
            md(r"""
Each ratio of logarithms compares successive error reductions: for e_k = 10^(−2^k) the exponent doubles every
step, which is exactly quadratic convergence, and the formula returns 2 at every step.
"""),
        ],
    ]


@solutions("01_floating_point_and_error_analysis", imports=["from engnumeric import floating as fl"])
def _():
    return [
        [
            code(r"""print(f"{'x':>8} {'naive':>22} {'expm1(x)/x':>22} {'(y-1)/log y':>22}")
for k in range(1, 16, 2):
    x = 10.0**-k
    naive = (np.exp(x) - 1) / x
    good = np.expm1(x) / x
    y = np.exp(x)
    higham = (y - 1) / np.log(y) if y != 1 else 1.0
    print(f"{x:8.0e} {naive:22.16f} {good:22.16f} {higham:22.16f}")"""),
            md(r"""
The naive quotient loses about k digits at x = 10⁻ᵏ because eˣ − 1 subtracts two nearly equal numbers, and at
x = 10⁻¹⁵ it is wrong in the first digit. `expm1` computes eˣ − 1 without forming eˣ first. Higham's trick is
subtler: y = fl(eˣ) is rounded, but (y − 1)/log y is the value of the *same* function at the slightly wrong
point log y, and (e^t − 1)/t is so flat near 0 that evaluating it at the wrong point hardly matters - the
rounding errors of the numerator and denominator cancel.
"""),
        ],
        [
            code(r"""f = lambda x: x - np.sin(x)                           # noqa: E731
cf = lambda x: abs(x * (1 - np.cos(x)) / (x - np.sin(x)))     # |x f'(x) / f(x)|
for x in (1e-4, 1e-2, 1.0, 10.0):
    series = x**3 / 6 - x**5 / 120 + x**7 / 5040
    print(f"x = {x:6.0e}: condition number {cf(x):6.3f}; naive x - sin x = {f(x):.10e}" + (f", series {series:.10e}" if x < 0.1 else ""))
g_cond = lambda x: abs(x / (1 - x))                  # noqa: E731
for d in (1e-2, 1e-5, 1e-8):
    print(f"1/(1 - x) at x = 1 - {d:.0e}: condition number {g_cond(1 - d):.1e} -> about {np.log10(g_cond(1 - d)):.0f} digits lost by any algorithm")"""),
            md(r"""
x − sin x is *well* conditioned everywhere - its condition number tends to 3 as x → 0 - so the digits the
naive formula loses near 0 are the algorithm's fault (cancellation), and the Taylor series fixes them: no
input forces a stable algorithm to lose 8 digits. 1/(1 − x) is different: near x = 1 its condition number is
|x/(1 − x)|, 10⁸ at x = 1 − 10⁻⁸, so a relative perturbation of 10⁻¹⁶ in x (the rounding of x itself) changes
the answer by 10⁻⁸ relative. Eight digits are lost by *every* algorithm; only better input data helps.
"""),
        ],
        [
            code(r"""for dt in (np.float32, np.float64):
    one, eps = dt(1), dt(1)
    while one + eps / dt(2) != one:
        eps = eps / dt(2)
    tiny = dt(1)
    while tiny / dt(2) > 0 and (tiny / dt(2)) * dt(2) == tiny and tiny / dt(2) >= np.finfo(dt).tiny:
        tiny = tiny / dt(2)
    sub = dt(1)
    while sub / dt(2) > 0:
        sub = sub / dt(2)
    fi = np.finfo(dt)
    print(f"{dt.__name__}: eps {eps:.4e} (finfo {fi.eps:.4e}), smallest normal {tiny:.4e} (finfo {fi.tiny:.4e}), smallest subnormal {sub:.4e} (finfo {fi.smallest_subnormal:.4e})")"""),
            md(r"""
Machine epsilon is the gap between 1 and the next float: 2⁻²³ for float32, 2⁻⁵² for float64. Dividing by two
keeps full precision down to the smallest normal number (2⁻¹²⁶, 2⁻¹⁰²²); below it gradual underflow gives
subnormal numbers with fewer significant bits, down to 2⁻¹⁴⁹ and 2⁻¹⁰⁷⁴.
"""),
        ],
    ]


@solutions("02_roots_of_equations", imports=["from engnumeric import roots"])
def _():
    return [
        [
            code(r"""e = 0.99
Ms = np.linspace(0.01, np.pi, 40)
its = {"Newton, E0 = M": [], "Newton, E0 = pi": [], "Halley, E0 = pi": []}
for M in Ms:
    f = lambda E, M=M: E - e * np.sin(E) - M
    df = lambda E: 1 - e * np.cos(E)
    d2f = lambda E: e * np.sin(E)
    its["Newton, E0 = M"].append(roots.newton(f, df, M).iterations)
    its["Newton, E0 = pi"].append(roots.newton(f, df, np.pi).iterations)
    its["Halley, E0 = pi"].append(roots.halley(f, df, d2f, np.pi).iterations)
for k, v in its.items():
    plt.plot(Ms, v, "o-", ms=3, label=f"{k} (max {max(v)})")
plt.xlabel("mean anomaly M"); plt.ylabel("iterations"); plt.legend(); plt.show()"""),
            md(r"""
From E₀ = M, Newton's iteration count rises sharply for small M, where f′ = 1 − e cos E is nearly zero and the
first step overshoots. From E₀ = π it is uniform. Halley's method needs about a third fewer iterations; since
f″ = e sin E costs almost nothing once sin E is computed for f, the extra derivative is worth it here - the
reason Halley-type iterations are popular in orbit codes.
"""),
        ],
        [
            code(r"""Re, rel = 1e5, 1e-4
g = lambda x: -2 * np.log10(rel / 3.7 + 2.51 * x / Re)         # x = 1/sqrt(f) = g(x)
plain = roots.fixed_point(g, 7.0)
acc = roots.fixed_point(g, 7.0, accelerate=True)
br = roots.brent(lambda x: g(x) - x, 1.0, 20.0)
f_fric = 1 / plain.x**2
print(f"friction factor f = {f_fric:.6f}")
print(f"plain fixed point: {plain.iterations} iterations; Aitken/Steffensen: {acc.iterations}; Brent: {br.iterations}")
print(f"contraction factor |g'(x*)| = {abs(-2 / np.log(10) * 2.51 / Re / (rel / 3.7 + 2.51 * plain.x / Re)):.3f}")"""),
            md(r"""
Written for x = 1/√f the Colebrook equation is a fixed point x = g(x) with a small contraction factor
|g′(x*)| ≈ 0.1, so plain iteration already converges fast - about one digit per step. Aitken acceleration makes it
quadratic, and Brent's bracketing method needs a similar number of evaluations. For a well-contracting fixed
point the simplest method is competitive.
"""),
        ],
        [
            code(r"""def horner(c, x):
    p, dp = c[0], 0.0
    for a in c[1:]:
        dp = dp * x + p
        p = p * x + a
    return p, dp

a, b, R, T, P = 0.3640, 4.267e-5, 8.314, 300.0, 50e5
c = np.array([P, -(P * b + R * T), a, -a * b])
x = R * T / P                                        # ideal-gas volume as the start
for _ in range(50):
    p, dp = horner(c, x)
    step = p / dp
    x -= step
    if abs(step) < 1e-15 * abs(x):
        break
q = [c[0]]
for ai in c[1:-1]:
    q.append(ai + q[-1] * x)                         # synthetic division by (V - x)
A_, B_, C_ = q
disc = B_ * B_ - 4 * A_ * C_
if disc >= 0:
    t = -0.5 * (B_ + np.sign(B_) * np.sqrt(disc))
    others = [t / A_, C_ / t]
else:
    others = [complex(-B_, np.sqrt(-disc)) / (2 * A_), complex(-B_, -np.sqrt(-disc)) / (2 * A_)]
print("Newton + Horner root:", x, "; remaining roots:", others)
print("library:", roots.polynomial_roots(c))"""),
            md(r"""
Horner's scheme evaluates p and p′ together in 2n operations; Newton from the ideal-gas volume converges to
the real root; synthetic division deflates the cubic to a quadratic, whose roots come from the stable formula
(or are a complex pair, as here - one real state at this temperature and pressure).
"""),
        ],
    ]


@solutions("03_nonlinear_systems", imports=["from engnumeric import roots"])
def _():
    return [
        [
            code(r"""a, h0, EA = 1.0, 0.2, 1.0e4                          # shallow two-bar (von Mises) truss
supports = np.array([[-a, 0.0], [a, 0.0]])
L0 = np.hypot(a, h0)

def residual(uv, P):
    apex = np.array([0.0, h0]) + uv
    F = np.array([0.0, -P])
    for s in supports:
        d = apex - s
        L = np.linalg.norm(d)
        F -= EA * (L - L0) / L0 * d / L              # bar force (tension positive) acting on the apex
    return F

v = np.linspace(0, -2 * h0, 400)                     # the equilibrium path by displacement control (u = 0 by symmetry)
P_path = np.array([residual(np.array([0.0, vi]), 0.0)[1] for vi in v])   # the load P that balances the bars at deflection v
P_max = P_path.max()
print(f"limit load P_max = {P_max:.3f} at v = {v[np.argmax(P_path)]:.4f}")
guess = np.zeros(2)
for P in np.linspace(0, 1.2 * P_max, 25):
    r = roots.newton_system(lambda uv: residual(uv, P), guess, maxiter=50)
    J = roots.jacobian_fd(lambda uv: residual(uv, P), r.x)
    status = "ok" if r.converged and abs(r.x[1] - guess[1]) < 0.05 else ("JUMP (snap-through)" if r.converged else r.message)
    print(f"P = {P:7.2f}: v = {r.x[1]:+.4f}, det J = {np.linalg.det(J):+.3e}  {status}")
    guess = r.x
plt.plot(-v, P_path); plt.axhline(P_max, ls="--", color="0.6"); plt.xlabel("apex deflection -v"); plt.ylabel("load P"); plt.show()"""),
            md(r"""
Under load control the equilibrium path rises to a limit point, where the tangent stiffness (the Jacobian)
becomes singular: det J → 0 and Newton's steps grow. Beyond P_max no nearby equilibrium exists, and Newton
either fails or converges to the distant inverted configuration - the structure snaps through. Following the
path past the limit point needs displacement control or arc-length continuation, which parametrise the path
by something other than the load.
"""),
        ],
        [
            code(r"""K1, K2 = 1.0, 30.0                                   # shift and reforming equilibrium constants (P = 1 bar)
def F(xi):
    x1, x2 = xi
    n = np.array([1 - x2, 3 - x2 - x1, x2 - x1, x1, 3 * x2 + x1])     # CH4, H2O, CO, CO2, H2
    if np.any(n <= 0):
        return np.array([1e3, 1e3])                    # outside the physical region
    nt = n.sum()
    return np.array([np.log(n[3] * n[4]) - np.log(n[2] * n[1]) - np.log(K1),
                     np.log(n[2] * n[4] ** 3) - np.log(n[0] * n[1]) - 2 * np.log(nt) - np.log(K2)])
for x0 in ([0.2, 0.5], [0.05, 0.3]):
    nw = roots.newton_system(F, x0)
    bw = roots.broyden(F, x0)
    print(f"start {x0}: Newton extents {np.round(nw.x, 6)} in {nw.iterations} iterations (~{nw.iterations * 3} F evaluations);"
          f" Broyden {np.round(bw.x, 6)} in {bw.iterations} iterations ({bw.iterations + 3} F evaluations)")"""),
            md(r"""
Written in logarithms the equilibrium conditions are much closer to linear, and Newton with a line search
converges from both starts in seven iterations (about 21 evaluations with a difference Jacobian). Broyden is
the cautionary tale: without a line search it steps out of the physical region from the first start, where
the constant "penalty" residual gives it no useful information, and it never recovers; from the second start
it succeeds, but only after 92 iterations - far more evaluations than Newton. Its savings per iteration are
real only close to the solution; far from it, globalisation (a line search or trust region) matters more than
the cost of the Jacobian.
"""),
        ],
        [
            code(r"""F2 = lambda x: np.array([x[0] ** 2 + x[1] ** 2 - 4.0, np.exp(x[0]) + x[1] - 1.0])   # noqa: E731
x = np.array([1.0, -1.0]); fx = F2(x)
B = np.linalg.inv(roots.jacobian_fd(F2, x))
for k in range(1, 100):
    dx = -B @ fx
    x_new = x + dx; f_new = F2(x_new)
    Bdf = B @ (f_new - fx)
    B += np.outer(dx - Bdf, dx @ B) / (dx @ Bdf)    # Sherman-Morrison update of the inverse
    x, fx = x_new, f_new
    if np.linalg.norm(dx) <= 1e-12 * max(1, np.linalg.norm(x)):
        break
lib = roots.broyden(F2, [1.0, -1.0])
print(f"by hand: {x} after {k} iterations; library: {lib.x} after {lib.iterations}")"""),
            md(r"""
Broyden's good update makes the smallest change to the Jacobian approximation that satisfies the secant
condition J Δx = ΔF; applied to the inverse by Sherman-Morrison it costs O(n²) per step and needs no linear
solve. The hand-written loop reproduces the library step for step.
"""),
        ],
    ]


@solutions(
    "04_linear_systems_direct_methods",
    imports=["from engnumeric import linalg as la, fem, datasets"],
    setup=r"""nodes = pd.read_csv(datasets.path("truss_nodes.csv"), comment="#"); members = pd.read_csv(datasets.path("truss_members.csv"), comment="#")
P = nodes[["x_m", "y_m"]].to_numpy()
EA_all = 200e6 * members.area_mm2.to_numpy() * 1e-6
fixed = [0, 1, 13]                                     # node 0 x and y, node 6 y
free = [i for i in range(2 * len(P)) if i not in fixed]

def stiffness(EA, skip=()):
    K = np.zeros((2 * len(P), 2 * len(P)))
    for k, (i, j) in enumerate(zip(members.i, members.j)):
        if k in skip:
            continue
        d = P[j] - P[i]; L = np.hypot(*d); c, s = d / L
        t = np.array([-c, -s, c, s]); idx = [2 * i, 2 * i + 1, 2 * j, 2 * j + 1]
        K[np.ix_(idx, idx)] += EA[k] / L * np.outer(t, t)
    return K[np.ix_(free, free)]

F = np.zeros(2 * len(P))
for r in nodes.itertuples():
    F[2 * r.node + 1] += r.Fy_kN
F = F[free]""",
)
def _():
    return [
        [
            code(r"""diagonals = [k for k, (i, j) in enumerate(zip(members.i, members.j)) if abs(P[i, 0] - P[j, 0]) > 1e-9 and abs(P[i, 1] - P[j, 1]) > 1e-9]
K0 = stiffness(EA_all)
print(f"intact truss: smallest |pivot| / largest {np.min(np.abs(np.diag(la.lu(K0)['U']))) / np.max(np.abs(np.diag(la.lu(K0)['U']))):.1e}")
for k in diagonals:
    U = la.lu(stiffness(EA_all, skip=[k]))["U"]
    piv = np.abs(np.diag(U))
    print(f"remove member {k:2d} ({members.i[k]}-{members.j[k]}): smallest |pivot| / largest = {piv.min() / piv.max():.1e} -> {'singular (mechanism)' if piv.min() / piv.max() < 1e-12 else 'stiff'}")
EA_soft = EA_all.copy(); EA_soft[diagonals[0]] *= 1e-8
Ks = stiffness(EA_soft)
x1, x2 = la.solve(Ks, F), np.linalg.solve(Ks, F)
print(f"\none diagonal 1e8 softer: cond_1 = {la.condest(Ks):.1e}; midspan deflection {x1[free.index(7)] * 1000:.4g} mm; agreement with LAPACK {np.max(np.abs(x1 - x2)) / np.max(np.abs(x2)):.1e}; backward error {la.backward_error(Ks, x1, F):.1e}")"""),
            md(r"""
The Pratt truss is statically determinate (members + reactions = 2 × nodes), so removing *any* member turns it
into a mechanism: the stiffness matrix becomes singular, and LU with partial pivoting reveals it by a pivot at
rounding level. A member 10⁸ times softer leaves a nearly singular matrix (κ ≈ 10¹⁰): our LU and LAPACK agree
to about κε ≈ 10⁻⁸ relative, and the backward error stays at rounding level - the solver is fine. The answer,
a midspan deflection of some 200 km, is the real warning: the structure is nearly a mechanism, and a linear
small-displacement model is meaningless there.
"""),
        ],
        [
            code(r"""for n in (100, 200, 400):
    print(f"n = {n}: LU {2 * n**3 / 3:.2e} flops; 100 solves with the factors {100 * 2 * n**2:.2e} flops")
n, bw = 2 * 10_000, 40
print(f"\ntruss with 10^4 nodes (n = {n} unknowns): dense LU {2 * n**3 / 3:.1e} flops, banded LU (bandwidth {bw}) about {2 * n * bw**2:.1e} flops ({2 * n**3 / 3 / (2 * n * bw**2):.0e} x fewer)")
print(f"storage: dense {n * n * 8 / 1e9:.1f} GB, banded {n * (2 * bw + 1) * 8 / 1e6:.1f} MB")"""),
            md(r"""
LU cost grows like n³ (doubling n costs eight times as much) while each solve with stored factors costs 2n²:
once n exceeds about 300, a hundred solves cost less than the one factorisation they reuse. For a large structure numbered so that connected nodes are
close, the matrix is banded, and banded elimination costs about 2n b² - five orders of magnitude less work, and
kilobytes per row rather than gigabytes in total.
"""),
        ],
        [
            code(r"""def cholesky(A):
    n = len(A); L = np.zeros_like(A)
    for j in range(n):
        d = A[j, j] - L[j, :j] @ L[j, :j]
        if d <= 0:
            raise ValueError("not positive definite")
        L[j, j] = np.sqrt(d)
        L[j + 1:, j] = (A[j + 1:, j] - L[j + 1:, :j] @ L[j, :j]) / L[j, j]
    return L
K0 = stiffness(EA_all)
L = cholesky(K0)
x = np.linalg.solve(L.T, np.linalg.solve(L, F))
print(f"max |L - library L| = {np.max(np.abs(L - la.cholesky(K0))):.1e}; max |x - numpy solve| = {np.max(np.abs(x - np.linalg.solve(K0, F))):.1e}")
print(f"midspan deflection {x[free.index(7)] * 1000:.3f} mm")"""),
            md(r"""
Column by column: the diagonal entry is what remains of A_jj after subtracting the squares already placed in
row j, and the column below it follows by one division. The truss stiffness matrix (supports applied) is
positive definite, so the factorisation succeeds and reproduces the library and NumPy.
"""),
        ],
    ]


@solutions("05_iterative_methods_and_multigrid", imports=["from engnumeric import iterative as it, linalg as la"])
def _():
    return [
        [
            code(r"""rows = []
for m in (7, 15, 31):
    A = it.poisson2d(m); b = np.ones(m * m)
    h = 1 / (m + 1)
    w_opt = it.optimal_omega(np.cos(np.pi * h))
    row = {"m": m}
    for w in (1.0, 1.5, 1.8, 1.9):
        row[f"omega {w}"] = it.sor(A, b, w, tol=1e-6, maxiter=20000).iterations
    row["optimal omega"] = round(w_opt, 3)
    row["iterations at optimum"] = it.sor(A, b, w_opt, tol=1e-6, maxiter=20000).iterations
    rows.append(row)
tab = pd.DataFrame(rows).set_index("m"); print(tab.to_string())
gs, so = tab["omega 1.0"].to_numpy(), tab["iterations at optimum"].to_numpy()
print("growth per doubling of m: Gauss-Seidel", np.round(gs[1:] / gs[:-1], 2), " optimal SOR", np.round(so[1:] / so[:-1], 2))"""),
            md(r"""
(The library's stationary methods sweep dense rows for clarity, so the grids stop at 31 × 31.) Doubling m
roughly quadruples Gauss-Seidel's iterations (they grow like m², i.e. like n) and only doubles optimal SOR's
(like m). A fixed ω is good only for one grid: ω = 1.9 is too large for the coarse grid and ω = 1.8 too small
for the fine one, while Young's formula tracks the optimum.
"""),
        ],
        [
            code(r"""m = 31; h = 1 / (m + 1)
kx = np.where(np.arange(m + 1) * h < 0.5, 1.0, 100.0)            # conductivity jumps at x = 0.5 (per x-face)
def idx(i, j): return i * m + j
A = np.zeros((m * m, m * m))
for i in range(m):
    for j in range(m):
        kl, kr = kx[i], kx[i + 1]                                # faces left and right of node i (x-direction)
        kc = 1.0 if (i + 1) * h < 0.5 else 100.0                # conductivity for the y-faces
        A[idx(i, j), idx(i, j)] = kl + kr + 2 * kc
        if i > 0: A[idx(i, j), idx(i - 1, j)] = -kl
        if i < m - 1: A[idx(i, j), idx(i + 1, j)] = -kr
        if j > 0: A[idx(i, j), idx(i, j - 1)] = -kc
        if j < m - 1: A[idx(i, j), idx(i, j + 1)] = -kc
A /= h * h
b = np.ones(m * m)
cg = it.conjugate_gradient(A, b, tol=1e-8, maxiter=5000)
ic = it.conjugate_gradient(A, b, M=it.ic_preconditioner(A), tol=1e-8, maxiter=5000)
mg = it.multigrid(b.reshape(m, m), h, tol=1e-10).x.ravel()
print(f"condition number {np.linalg.cond(A):.1e}: CG {cg.iterations} iterations, CG + incomplete Cholesky {ic.iterations}")
print(f"constant-coefficient multigrid solves a different problem: relative residual in the composite problem {np.linalg.norm(A @ mg - b) / np.linalg.norm(b):.2f}")"""),
            md(r"""
The conductivity jump raises the condition number a hundredfold; plain CG slows accordingly, while incomplete
Cholesky - built from the actual matrix - absorbs most of the jump. The library's geometric multigrid assumes
the constant-coefficient Laplacian: applied here it solves the wrong equation, and its answer leaves an O(1)
residual. Multigrid for jumping coefficients needs operator-dependent interpolation or algebraic multigrid,
which build the coarse problems from the matrix itself.
"""),
        ],
        [
            code(r"""def two_grid(u, f, n, sweeps=3, w=2 / 3):
    h = 1 / (n + 1)
    A = la.poisson1d(n) / h**2
    D = np.diag(A)
    for _ in range(sweeps):
        u = u + w * (f - A @ u) / D                          # weighted Jacobi smoothing
    r = f - A @ u
    nc = (n - 1) // 2
    rc = 0.25 * r[0:-2:2] + 0.5 * r[1:-1:2] + 0.25 * r[2::2]  # full weighting
    ec = np.linalg.solve(la.poisson1d(nc) / (2 * h) ** 2, rc)
    e = np.zeros(n); e[1::2] = ec
    e[0::2] = 0.5 * (np.r_[0.0, ec] + np.r_[ec, 0.0])        # linear interpolation
    u = u + e
    for _ in range(sweeps):
        u = u + w * (f - A @ u) / D
    return u
n = 63; f = np.random.default_rng(0).normal(size=n)
exact = np.linalg.solve(la.poisson1d(n) * (n + 1) ** 2, f)
u = np.zeros(n); errs = []
for _ in range(8):
    u = two_grid(u, f, n); errs.append(np.max(np.abs(u - exact)))
print("error per cycle:", ["%.1e" % e for e in errs]); print("convergence factors:", np.round(np.array(errs[1:]) / np.array(errs[:-1]), 3))"""),
            md(r"""
Weighted Jacobi removes the oscillatory half of the error; the coarse grid, solved exactly, removes the smooth
half. Each cycle reduces the error by a factor of 0.02 to 0.04 with six smoothing sweeps, independent of n -
replace the exact coarse solve by the same idea recursively and the V-cycle is born.
"""),
        ],
    ]


@solutions(
    "06_eigenvalues_and_the_svd",
    imports=["from engnumeric import eigen, linalg as la"],
    setup=r"""m_floor = np.array([2.0, 2.0, 2.0, 1.5]) * 1e5
k_story = np.array([4.0, 4.0, 3.0, 2.0]) * 1e8

def building(masses, springs):
    n = len(masses); K = np.zeros((n, n))
    for i in range(n):
        K[i, i] += springs[i]
        if i + 1 < n:
            K[i, i] += springs[i + 1]; K[i, i + 1] = K[i + 1, i] = -springs[i + 1]
    return K

def modes(M, K):
    Mh = np.diag(1 / np.sqrt(M))
    e = eigen.jacobi_eigen(Mh @ K @ Mh)
    return np.sqrt(e["eigenvalues"]) / (2 * np.pi), Mh @ e["eigenvectors"]""",
)
def _():
    return [
        [
            code(r"""f0, _ = modes(m_floor, building(m_floor, k_story))
md_ = 0.05 * m_floor[-1]
kd = md_ * (2 * np.pi * f0[0]) ** 2                     # tuned to the first mode
M5 = np.r_[m_floor, md_]; K5 = building(M5, np.r_[k_story, kd])
f5, S5 = modes(M5, K5)
print("without damper (Hz):", np.round(f0, 3)); print("with damper (Hz):   ", np.round(f5, 3))
for j in range(2):
    v = S5[:, j] / np.max(np.abs(S5[:4, j]))
    plt.plot(np.r_[0, v], range(6), "o-", label=f"{f5[j]:.3f} Hz")
plt.yticks(range(6), ["ground", "1", "2", "3", "4", "damper"]); plt.legend(); plt.xlabel("normalised displacement"); plt.show()"""),
            md(r"""
A mass tuned to the first frequency couples to the first mode and splits it into two modes on either side of
the original 2.50 Hz: one with the damper moving in phase with the building, one in antiphase, and in both the
damper moves far more than the roof. With damping added, energy put into the building near 2.5 Hz is drawn
into the damper - the principle of the tuned mass dampers in tall buildings.
"""),
        ],
        [
            code(r"""x = np.linspace(0, 1, 60); y = np.linspace(0, 1, 80)
Xg, Yg = np.meshgrid(x, y, indexing="ij")
F = 1 / (1 + 10 * ((Xg - 0.5) ** 2 + (Yg - 0.4) ** 2)) + np.exp(-((Xg - 0.3) ** 2 + (Yg - 0.7) ** 2 + 1.4 * (Xg - 0.3) * (Yg - 0.7)) / 0.02)
noisy = F + 0.01 * np.random.default_rng(1).normal(size=F.shape)
s = eigen.svd(noisy)[1]
noise_level = 0.01 * (np.sqrt(60) + np.sqrt(80))              # largest singular value of a pure-noise matrix
k = int(np.sum(s > noise_level))
plt.semilogy(s, "o", ms=3); plt.axhline(noise_level, color="C3", label="noise level"); plt.legend(); plt.show()
Fk = eigen.low_rank(noisy, k)
print(f"rank chosen {k}; RMS error of the noisy data {np.sqrt(np.mean((noisy - F) ** 2)):.4f}, of the rank-{k} approximation {np.sqrt(np.mean((Fk - F) ** 2)):.4f}")"""),
            md(r"""
The singular values of the field decay geometrically until they meet a plateau at the noise level, about
σ(√m + √n) for independent noise of standard deviation σ. Keeping only the singular values above the plateau
keeps the signal and discards much of the noise: the truncated SVD's error is less than half the noise it
started with (the remaining error is the noise that lies in the kept directions).
"""),
        ],
        [
            code(r"""M = np.diag(m_floor); K = building(m_floor, k_story)
f_ref, _ = modes(m_floor, K)
sigma = (2 * np.pi * 6.0) ** 2                         # shift near the second mode
fact = la.lu(K - sigma * M)                            # one factorisation
x = np.ones(4)
for it in range(50):
    y = la.lu_solve(fact, M @ x)
    x_new = y / np.sqrt(y @ M @ y)
    if np.linalg.norm(np.abs(x_new) - np.abs(x)) < 1e-13:
        break
    x = x_new
lam = x_new @ K @ x_new / (x_new @ M @ x_new)
print(f"inverse iteration: {np.sqrt(lam) / (2 * np.pi):.6f} Hz after {it + 1} iterations; Jacobi: {f_ref[1]:.6f} Hz")"""),
            md(r"""
For the generalised problem K v = ω² M v, inverse iteration solves (K − σM) y = M x: one LU factorisation of
K − σM serves every iteration, and the M-normalised iterate converges to the mode whose ω² is nearest σ. The
Rayleigh quotient gives the frequency; it matches Jacobi's method to all digits printed.
"""),
        ],
    ]


@solutions(
    "07_interpolation_and_approximation",
    imports=["from engnumeric import approx, quadrature as q, linalg as la, datasets"],
)
def _():
    return [
        [
            code(r"""pc = pd.read_csv(datasets.path("power_curve.csv"), comment="#")
v, P = pc.wind_m_s.to_numpy(), pc.power_kW.to_numpy()
k_w, c_w = 2.0, 8.0
weib = lambda u: k_w / c_w * (u / c_w) ** (k_w - 1) * np.exp(-((u / c_w) ** k_w))    # noqa: E731
res = {}
for name, s in (("not-a-knot spline", approx.CubicSpline(v, P, "not-a-knot")), ("PCHIP", approx.pchip(v, P))):
    mean_P = sum(q.gauss_legendre(lambda u: s(u) * weib(u), a, a + 1, 8) for a in range(0, 26))
    res[name] = mean_P
    print(f"{name:<18}: mean power {mean_P:.2f} kW, annual energy {mean_P * 8.76:.1f} MWh")
print(f"difference: {res['not-a-knot spline'] - res['PCHIP']:+.2f} kW ({100 * (res['not-a-knot spline'] / res['PCHIP'] - 1):+.2f} %)")"""),
            md(r"""
The mean power is the integral of the power curve against the wind-speed distribution, computed here with
Gauss-Legendre on each 1 m/s interval (both interpolants are cubic on each interval, so 8 points are more than
enough for the polynomial part). The annual energies differ by only 0.03 %: the spline's overshoot above rated
power and its dips below zero nearly cancel in the integral. The lesson is not that the overshoot is harmless
- a spline that reports 2098 kW from a 2000 kW turbine is wrong wherever power is read point by point, for
instance in a controller or a curtailment calculation - but that integrated quantities can hide local errors.
"""),
        ],
        [
            code(r"""a, b = 0.0, np.log(2)
xs = np.linspace(a, b, 5001)
print(f"{'degree':>6} {'minimax error':>15} {'relative':>10} {'Taylor error at ln 2':>22}")
for n in range(2, 11):
    rz = approx.remez(np.exp, n, a, b)
    taylor = abs(np.exp(b) - sum(b**k / np.prod(np.arange(1, k + 1)) for k in range(n + 1)))
    print(f"{n:6d} {rz['max_error']:15.2e} {rz['max_error'] / 1:10.1e} {taylor:22.2e}")
print(f"double precision needs a relative error below {np.finfo(float).eps / 2:.1e}")"""),
            md(r"""
The minimax error falls by a factor of roughly 25-50 per degree, and double precision (an error below about
10⁻¹⁶ with eˣ between 1 and 2) needs degree 11 on [0, ln 2]; degree 10 still leaves 9×10⁻¹⁶. The Taylor
polynomial of the same degree is 30 times worse at degree 2 and half a million times worse at degree 10,
because it spends all its accuracy near x = 0 - which is why library routines use minimax (or near-minimax)
polynomials after range reduction.
"""),
        ],
        [
            code(r"""x = np.linspace(0, 2 * np.pi, 9); y = np.sin(x)
h = np.diff(x); n = len(x)
sub = h[1:-1] / 6; diag = (h[:-1] + h[1:]) / 3
rhs = (y[2:] - y[1:-1]) / h[1:] - (y[1:-1] - y[:-2]) / h[:-1]
M = np.zeros(n)
M[1:-1] = la.thomas(np.r_[0.0, sub], diag, np.r_[sub, 0.0], rhs)      # natural spline: M_0 = M_n = 0
def S(t):
    i = np.clip(np.searchsorted(x, t) - 1, 0, n - 2)
    dx0, dx1 = t - x[i], x[i + 1] - t
    return (M[i] * dx1**3 + M[i + 1] * dx0**3) / (6 * h[i]) + (y[i] / h[i] - M[i] * h[i] / 6) * dx1 + (y[i + 1] / h[i] - M[i + 1] * h[i] / 6) * dx0
t = np.linspace(0, 2 * np.pi, 1000)
print("max difference from approx.CubicSpline:", f"{np.max(np.abs(S(t) - approx.CubicSpline(x, y, 'natural')(t))):.1e}")"""),
            md(r"""
The natural spline's second derivatives M_i at the knots satisfy a symmetric, diagonally dominant tridiagonal
system (continuity of the first derivative at each interior knot), solved in O(n) by the Thomas algorithm;
the spline on each interval is then an explicit cubic in terms of y and M.
"""),
        ],
    ]


@solutions(
    "08_least_squares_and_data_fitting",
    imports=["from engnumeric import optimize as opt, ode, datasets"],
    setup=r"""ss = pd.read_csv(datasets.path("stress_strain.csv"), comment="#")
sig, eps = ss.stress_MPa.to_numpy(), ss.strain.to_numpy()
kin = pd.read_csv(datasets.path("reaction_kinetics.csv"), comment="#")
t_obs, data = kin.t_min.to_numpy(), kin[["CA", "CB", "CC"]].to_numpy()

def fd_jac(res, p, h=1e-6):
    r0 = res(p)
    return np.column_stack([(res(p + h * max(1, abs(p[j])) * np.eye(len(p))[j]) - r0) / (h * max(1, abs(p[j]))) for j in range(len(p))])""",
)
def _():
    return [
        [
            code(r"""res3 = lambda p: (sig / (p[2] * 1e3) + 0.002 * (sig / p[0]) ** p[1] - eps) / eps      # E in GPa
fit = opt.levenberg_marquardt(res3, [300.0, 8.0, 180.0], lambda p: fd_jac(res3, p), tol=1e-10)
J = fd_jac(res3, fit.x); r = res3(fit.x)
cov = r @ r / (len(r) - 3) * np.linalg.inv(J.T @ J)
se = np.sqrt(np.diag(cov)); corr = cov / np.outer(se, se)
print(f"sigma_y = {fit.x[0]:.2f} +/- {se[0]:.2f} MPa, n = {fit.x[1]:.3f} +/- {se[1]:.3f}, E = {fit.x[2]:.1f} +/- {se[2]:.1f} GPa")
print("correlation matrix:\n", np.round(corr, 3))"""),
            md(r"""
With E free the fit still converges, and E is determined better than one might fear - 199.4 ± 0.5 GPa - because
the relative residuals give the low-stress points, where the strain is almost purely elastic, full weight.
Its correlation with the plastic parameters is moderate (about −0.3); the strong correlation in the problem is
between σ_y and n (0.88), which trade off along the curved part of the stress-strain curve. The price of the
third parameter is small here, but it would grow quickly with fewer points in the elastic range - the reason
E is usually measured separately with an extensometer.
"""),
        ],
        [
            code(r"""def simulate(k):
    rhs = lambda t, c: np.array([-k[0] * c[0], k[0] * c[0] - k[1] * c[1], k[1] * c[1]])   # noqa: E731
    return ode.solve_fixed(rhs, (0.0, 20.0), [1.0, 0.0, 0.0], 0.05, "rk4")["y"][::20]
k_true = np.array([0.8, 0.25])
for cols, name in (([0], "C_A only"), ([2], "C_C only"), ([0, 1, 2], "all three")):
    res = lambda k, cols=cols: (simulate(k)[:, cols] - data[:, cols]).ravel()
    J = fd_jac(res, k_true)
    sv = np.linalg.svd(J, compute_uv=False)
    print(f"{name:<10}: singular values of the Jacobian {np.round(sv, 5)}; ratio {sv[-1] / sv[0]:.1e}")"""),
            md(r"""
C_A = e^(−k₁t) does not depend on k₂ at all: the Jacobian's second singular value is zero and k₂ is not
identifiable from C_A. C_C depends on both constants, but symmetrically enough that the smaller singular value
is small - the product and sum of the rate constants are much better determined than each one. With all three
species measured, and B's rise and fall in particular, both singular values are healthy. The singular values
of the sensitivity matrix are the quantitative test of an experimental design before the experiment is run.
"""),
        ],
        [
            code(r"""res = lambda p: (sig / 200e3 + 0.002 * (sig / p[0]) ** p[1] - eps) / eps      # noqa: E731
p = np.array([150.0, 3.0]); lam = 1e-3
r = res(p); cost = r @ r
for k in range(500):
    J = fd_jac(res, p)
    A = J.T @ J
    step = np.linalg.solve(A + lam * np.diag(np.diag(A)), -J.T @ r)
    r_new = res(p + step)
    if r_new @ r_new < cost:
        p, r, cost, lam = p + step, r_new, r_new @ r_new, lam / 3
        if np.linalg.norm(step) < 1e-10 * np.linalg.norm(p):
            break
    else:
        lam *= 4
print(f"by hand: sigma_y = {p[0]:.3f} MPa, n = {p[1]:.4f} after {k + 1} iterations")
print(f"library: {opt.levenberg_marquardt(res, [150.0, 3.0], lambda q: fd_jac(res, q)).x}")"""),
            md(r"""
Levenberg-Marquardt solves the damped normal equations (JᵀJ + λ diag JᵀJ) p = −Jᵀr; a successful step
shrinks λ towards Gauss-Newton, a failed one grows it towards scaled steepest descent. From the poor start
(150, 3) the hand-written loop reaches the same fit as the library.
"""),
        ],
    ]


@solutions(
    "09_fourier_analysis_and_the_fft",
    imports=["from engnumeric import fourier as fou, datasets"],
    setup=r"""gv = pd.read_csv(datasets.path("gearbox_vibration.csv"), comment="#")
x = gv.accel_g.to_numpy(); dt = gv.t_s.iloc[1] - gv.t_s.iloc[0]""",
)
def _():
    return [
        [
            code(r"""short = x[: int(0.25 / dt)]
fig, ax = plt.subplots(figsize=(9, 4))
for sig, lab in ((x, "2 s record"), (short, "0.25 s record"), (np.r_[short, np.zeros(len(x) - len(short))], "0.25 s zero-padded to 2 s")):
    f_, a_ = fou.amplitude_spectrum(sig, dt, "hann")
    if len(sig) == len(x) and lab.startswith("0.25"):
        a_ = a_ * len(x) / len(short)                      # undo the amplitude dilution of the padding
    ax.plot(f_, a_, ".-", ms=3, label=f"{lab}: resolution {1 / (len(sig) * dt):.2f} Hz")
ax.set_xlim(540, 620); ax.legend(); ax.set_xlabel("Hz"); plt.show()"""),
            md(r"""
A 0.25 s record has 4 Hz bins, and the Hann window's main lobe spans four bins: 598 and 600 Hz merge into one
broad peak whose height mixes the aliased bearing tone with the sideband, making the fault look far worse
than it is. Zero-padding to 2 s samples the same blurred spectrum more finely - a smoother curve, but the two
components stay merged. Resolution is set by the length of the record, never by padding.
"""),
        ],
        [
            code(r"""n = len(x)
X = fou.fft(x)
fr = fou.fftfreq(n, dt)
band = (np.abs(fr) > 540) & (np.abs(fr) < 610)
analytic = np.where(fr > 0, 2.0, 0.0) * band * X                     # band-pass + zero negative frequencies
env = np.abs(fou.ifft(analytic))
f_e, a_e = fou.amplitude_spectrum(env - env.mean(), dt, "hann")
top = np.argsort(a_e)[::-1][:6]
for i in sorted(top, key=lambda i: -a_e[i]):
    print(f"envelope component at {f_e[i]:6.2f} Hz: {a_e[i]:.3f} g")
plt.plot(f_e, a_e); plt.xlim(0, 80); plt.xlabel("modulation frequency (Hz)"); plt.show()"""),
            md(r"""
Keeping only the band around the mesh frequency and only positive frequencies gives the analytic signal, whose
magnitude is the envelope of the mesh vibration. Its spectrum shows modulation at 25 Hz (the ±25 Hz sidebands:
once per revolution of the 25 Hz shaft - the damaged gear is on that shaft) and a strong component at 23 Hz:
the beat between the mesh at 575 Hz and the aliased bearing tone at 598 Hz, which falls inside the band. Without
knowing about the alias, an analyst could mistake it for a second fault on a 23 Hz shaft; there is none.
"""),
        ],
        [
            code(r"""count = {"mult": 0}
def fft_rec(v):
    n = len(v)
    if n == 1:
        return v.astype(complex)
    even, odd = fft_rec(v[0::2]), fft_rec(v[1::2])
    count["mult"] += n // 2
    tw = np.exp(-2j * np.pi * np.arange(n // 2) / n) * odd
    return np.r_[even + tw, even - tw]
for k in (4, 8, 12):
    n = 2**k; count["mult"] = 0
    v = np.random.default_rng(k).normal(size=n)
    err = np.max(np.abs(fft_rec(v) - np.fft.fft(v)))
    print(f"n = 2^{k:2d}: {count['mult']:6d} twiddle multiplications = (n/2) log2 n = {n // 2 * k}; error {err:.1e}")"""),
            md(r"""
Each level of the recursion performs n/2 twiddle multiplications (one per butterfly), and there are log₂ n
levels: (n/2) log₂ n in total, against n² for the definition.
"""),
        ],
    ]


@solutions(
    "10_numerical_differentiation_and_integration", imports=["from engnumeric import quadrature as q, fem, datasets"]
)
def _():
    return [
        [
            code(r"""R, U = 0.05, 2.0
lam = lambda r: 2 * np.pi * r * U * (1 - (r / R) ** 2)      # noqa: E731
turb = lambda r: 2 * np.pi * r * U * (1 - r / R) ** (1 / 7)  # noqa: E731
print(f"laminar: 3-point Gauss {q.gauss_legendre(lam, 0, R, 3):.15f}, exact pi U R^2 / 2 = {np.pi * U * R**2 / 2:.15f}")
print(f"1/7 law: 3-point Gauss relative error {abs(q.gauss_legendre(turb, 0, R, 3) / (2 * np.pi * U * R**2 * 49 / 120) - 1):.1e}")"""),
            md(r"""
The laminar integrand 2πrU(1 − r²/R²) is a cubic polynomial in r, and an n-point Gauss rule is exact for
degree 2n − 1 = 5, so three points give the flow rate exactly. The power-law profile is not a polynomial and
has an infinite derivative at the wall; three points leave a percent-level error.
"""),
        ],
        [
            code(r"""nodes = pd.read_csv(datasets.path("truss_nodes.csv"), comment="#"); members = pd.read_csv(datasets.path("truss_members.csv"), comment="#")
P = nodes[["x_m", "y_m"]].to_numpy(); bars = list(zip(members.i, members.j))
E = 200e6; A0 = members.area_mm2.to_numpy() * 1e-6
supports = {0: (1, 1), 6: (0, 1)}
loads = {int(r.node): (0.0, r.Fy_kN) for r in nodes.itertuples() if r.Fy_kN}
Fvec = np.zeros(2 * len(P))
for n_, (fx, fy) in loads.items():
    Fvec[2 * n_ + 1] = fy
def compliance(A):
    t = fem.truss(P, bars, E * A, supports, loads)
    return Fvec @ t["u"].ravel(), t
C0, t0 = compliance(A0)
u = t0["u"].ravel()
adj = np.zeros(len(bars))
for k, (i, j) in enumerate(bars):
    d = P[j] - P[i]; L = np.hypot(*d); c, s = d / L
    tv = np.array([-c, -s, c, s]); idx = [2 * i, 2 * i + 1, 2 * j, 2 * j + 1]
    adj[k] = -(E / L) * (tv @ u[idx]) ** 2               # -u^T (dK/dA_k) u
fd = np.array([(compliance(A0 + 1e-10 * np.eye(len(bars))[k])[0] - C0) / 1e-10 for k in range(len(bars))])
print(f"compliance {C0:.4f} kN m; largest relative difference adjoint vs finite differences {np.max(np.abs(adj - fd) / np.max(np.abs(adj))):.1e}")
print("most effective members to thicken:", np.argsort(adj)[:3], "(most negative dC/dA)")
print("cost: adjoint 1 solve (u is already known) + 21 dot products; finite differences 21 extra solves")"""),
            md(r"""
For compliance the adjoint problem is the original one (the structure is self-adjoint), so the whole
gradient comes from the displacements already computed: dC/dA_k = −(E/L_k)(member elongation)², a dot product
per member. Finite differences need a new solve per member and agree to about 10⁻⁶ (their truncation error).
For 21 members the difference is modest; for a model with 10⁶ design variables it is the difference between
possible and impossible - the reason reverse-mode differentiation drives structural optimisation and machine
learning alike.
"""),
        ],
        [
            code(r"""R, U = 0.05, 2.0
calls = {"n": 0}
def flow(r):
    calls["n"] += 1
    return 2 * np.pi * r * U * (1 - r / R) ** (1 / 7)
exact = 2 * np.pi * U * R**2 * 49 / 120

def adaptive_simpson(f, a, b, tol, fa, fm, fb, whole, depth=50):
    m = (a + b) / 2; lm, rm = (a + m) / 2, (m + b) / 2
    flm, frm = f(lm), f(rm)
    left, right = (m - a) / 6 * (fa + 4 * flm + fm), (b - m) / 6 * (fm + 4 * frm + fb)
    if depth == 0 or abs(left + right - whole) <= 15 * tol:
        return left + right + (left + right - whole) / 15
    return adaptive_simpson(f, a, m, tol / 2, fa, flm, fm, left, depth - 1) + adaptive_simpson(f, m, b, tol / 2, fm, frm, fb, right, depth - 1)

for tol in (1e-6, 1e-9, 1e-12):
    calls["n"] = 0
    fa, fm, fb = flow(0.0), flow(R / 2), flow(R)
    val = adaptive_simpson(flow, 0.0, R, tol, fa, fm, fb, R / 6 * (fa + 4 * fm + fb))
    print(f"tol {tol:.0e}: adaptive Simpson error {abs(val - exact) / exact:.1e} with {calls['n']} evaluations")
ts = q.tanh_sinh(flow, 0, R)
print(f"tanh-sinh: error {abs(ts['value'] - exact) / exact:.1e} with {ts['evaluations']} evaluations")"""),
            md(r"""
Adaptive Simpson concentrates its points at the wall, where the integrand's derivative blows up, and meets its
tolerances - but at a steeply rising cost, since the local error near the singularity falls only slowly with
h. The double-exponential rule handles the endpoint singularity by its change of variables and reaches machine
precision with far fewer evaluations.
"""),
        ],
    ]


@solutions(
    "11_optimisation",
    imports=["from engnumeric import optimize as opt"],
    setup=r"""P, L, E, rho, s_allow = 10e3, 5.0, 210e9, 7850.0, 250e6
R0, t0 = 0.05, 0.005
w0 = rho * L * 2 * np.pi * R0 * t0
Rt = lambda z: (R0 * np.exp(z[0]), t0 * np.exp(z[1]))
weight = lambda z: rho * L * 2 * np.pi * Rt(z)[0] * Rt(z)[1] / w0
cons = [lambda z: P / (2 * np.pi * Rt(z)[0] * Rt(z)[1]) / s_allow - 1,
        lambda z: P / (np.pi**2 * E * np.pi * Rt(z)[0] ** 3 * Rt(z)[1] / (4 * L**2)) - 1,
        lambda z: Rt(z)[0] / Rt(z)[1] / 50 - 1,
        lambda z: 1 - Rt(z)[1] / 0.002]""",
)
def _():
    return [
        [
            code(r"""def f1(z):                                              # first bending frequency of the free-standing tube (cantilever)
    R, t = Rt(z)
    I, A = np.pi * R**3 * t, 2 * np.pi * R * t
    return 1.8751**2 / (2 * np.pi * L**2) * np.sqrt(E * I / (rho * A))
cons_f = cons + [lambda z: 1 - f1(z) / 5.0]
names = ("stress", "Euler buckling", "local buckling R/t", "minimum thickness", "frequency >= 5 Hz")
for label, cs in (("without", cons), ("with", cons_f)):
    r = opt.augmented_lagrangian(weight, [0.0, 0.0], ineq=cs, mu=10.0)
    R, t = Rt(r["x"])
    print(f"{label} the frequency constraint: R = {R * 1000:.2f} mm, t = {t * 1000:.3f} mm, weight {weight(r['x']) * w0:.2f} kg, f1 = {f1(r['x']):.2f} Hz")
    for nm, g, nu in zip(names, cs, r["nu"]):
        if nu > 1e-6:
            print(f"   active: {nm} (multiplier {nu:.4f})")"""),
            md(r"""
For a thin tube f₁ ∝ R √(E/ρ)/L², independent of the wall thickness, so the frequency requirement is a
minimum radius (about 61 mm). The optimum moves to that radius with the minimum thickness: frequency and
minimum thickness are now the active constraints, Euler buckling becomes inactive (the larger radius is far
stiffer), and the column is heavier. A stiffness requirement has replaced strength and stability as the
design driver - common in structures near machinery.
"""),
        ],
        [
            code(r"""profit = np.array([40.0, 55.0, 30.0])                 # per unit of products 1-3
hours = np.array([[2.0, 3.0, 1.0],                     # machine-hours per unit, rows = lathe, mill, drill, assembly
                  [1.0, 2.0, 2.0],
                  [1.0, 1.0, 0.5],
                  [3.0, 2.0, 2.0]])
available = np.array([120.0, 100.0, 60.0, 150.0])
lp = opt.linprog_inequality(-profit, hours, available)
print(f"plan: {np.round(lp['x'], 3)} units; profit {-lp['fun']:.2f}")
for name, used, cap, sp in zip(("lathe", "mill", "drill", "assembly"), hours @ lp["x"], available, lp["shadow_prices"]):
    print(f"  {name:<9}: {used:6.2f} of {cap:5.0f} h used, shadow price {sp:6.3f} per hour")
best = np.argmax(lp["shadow_prices"])
extra = opt.linprog_inequality(-profit, hours, available + 10 * np.eye(4)[best])
print(f"10 more hours on machine {best}: profit rises by {-extra['fun'] + lp['fun']:.2f} (shadow price x 10 = {10 * lp['shadow_prices'][best]:.2f})")"""),
            md(r"""
The optimal plan uses the machines whose shadow prices are positive to capacity; machines with slack have a
zero shadow price - more time on them is worth nothing. Buying time on the machine with the largest shadow
price raises the profit by exactly its shadow price per hour (as long as the same constraints stay active),
which the re-solved LP confirms.
"""),
        ],
        [
            code(r"""A = np.diag([1.0, 20.0])
f = lambda x: 0.5 * x @ A @ x                          # noqa: E731
g = lambda x: A @ x                                    # noqa: E731
x = np.array([20.0, 1.0]); k = 0
while np.linalg.norm(g(x), np.inf) > 1e-8 and k < 10000:
    p = -g(x); alpha = 1.0
    while f(x + alpha * p) > f(x) + 1e-4 * alpha * (g(x) @ p):
        alpha *= 0.5
    x = x + alpha * p; k += 1
exact_step = opt.steepest_descent(f, [20.0, 1.0], g, tol=1e-8, exact_quadratic_A=A)
print(f"backtracking: {k} iterations; exact line search: {exact_step.iterations}")"""),
            md(r"""
Backtracking accepts the first step in 1, 1/2, 1/4, ... that decreases f sufficiently; on this quadratic the
accepted steps are often far from the exact minimiser along the line, yet it needs no more iterations (fewer,
in fact: the inexact steps happen to break the zigzag's rhythm) - steepest descent is slow because of its
direction, not its step length. Better line searches cannot fix a
poor direction; curvature information can.
"""),
        ],
    ]


@solutions("12_initial_value_problems", imports=["from engnumeric import ode, optimize as opt"])
def _():
    return [
        [
            code(r"""g = 9.81
def landing_range(angle_deg, k_drag, v0=50.0):
    a = np.radians(angle_deg)
    rhs = lambda t, y: np.array([y[2], y[3], -k_drag * np.hypot(y[2], y[3]) * y[2], -g - k_drag * np.hypot(y[2], y[3]) * y[3]])
    s = ode.dopri45(rhs, (0, 60), [0, 0, v0 * np.cos(a), v0 * np.sin(a)], rtol=1e-10, atol=1e-12, events=[lambda t, y: y[1] if t > 1e-3 else 1.0])
    return s["event"]["y"][0]
for k in (0.0, 0.005, 0.01, 0.02, 0.05):
    best = opt.brent_minimize(lambda a: -landing_range(a, k), 20.0, 60.0, tol=1e-6)
    print(f"drag k = {k:5.3f} 1/m: best angle {best.x:6.3f} deg, range {landing_range(best.x, k):7.2f} m ({best.iterations} Brent iterations)")"""),
            md(r"""
The event-located range is a smooth function of the launch angle, so Brent's minimiser finds the optimum in a
dozen or so range evaluations (each an adaptive integration). Without drag the answer is 45 degrees and
v₀²/g; as drag grows the best angle falls - to about 35 degrees at k = 0.02 - because a flatter, shorter flight
loses less speed.
"""),
        ],
        [
            code(r"""e = 0.99
T = 2 * np.pi
y0 = np.array([1 - e, 0.0, 0.0, np.sqrt((1 + e) / (1 - e))])
kep = lambda t, y: np.r_[y[2:], -y[:2] / np.linalg.norm(y[:2]) ** 3]      # noqa: E731
H = lambda q, p: 0.5 * p @ p - 1 / np.linalg.norm(q)                     # noqa: E731
dp = ode.dopri45(kep, (0, 10 * T), y0, rtol=1e-6, atol=1e-9)
n_eval = dp["evaluations"]
sv = ode.stormer_verlet(lambda q: -q / np.linalg.norm(q) ** 3, y0[:2], y0[2:], 10 * T / n_eval, n_eval)
print(f"Dormand-Prince: {n_eval} evaluations; position error after 10 orbits {np.linalg.norm(dp['y'][-1, :2] - y0[:2]):.2e}; energy error {abs(H(dp['y'][-1, :2], dp['y'][-1, 2:]) - H(y0[:2], y0[2:])):.2e}")
print(f"Verlet, same number of force evaluations (h = {10 * T / n_eval:.1e}): position error {np.linalg.norm(sv['q'][-1] - y0[:2]):.2e}; energy error {abs(H(sv['q'][-1], sv['p'][-1]) - H(y0[:2], y0[2:])):.2e}")"""),
            md(r"""
At e = 0.99 the orbit spends almost all its time far out and whips through periapsis at 0.01 of the apoapsis
distance. The adaptive method puts its steps where they are needed: after ten orbits its position error of
0.4 (on an orbit 2 units across) is mostly a phase drift along the orbit. The fixed-step Verlet integrator
with the same budget uses one step everywhere, and at periapsis that step is far too coarse: the orbit is
destroyed, and even the energy error is enormous. The bounded-energy property of symplectic methods holds
only when the step resolves the fastest time scale; symplecticity does not replace adaptivity. Long-time
integrators for eccentric orbits combine both, by regularising the equations or with time transformations
that preserve the structure.
"""),
        ],
        [
            code(r"""def heun_euler(f, t_span, y0, tol):
    t, y = t_span[0], np.array(y0, float); h = 1e-3
    ts, steps, rejected = [t], 0, 0
    while t < t_span[1]:
        h = min(h, t_span[1] - t)
        k1 = f(t, y); k2 = f(t + h, y + h * k1)
        y_heun = y + h / 2 * (k1 + k2); err = np.linalg.norm(h / 2 * (k2 - k1)) / (1 + np.linalg.norm(y))
        if err <= tol:
            t, y = t + h, y_heun; ts.append(t); steps += 1
        else:
            rejected += 1
        h *= min(4.0, max(0.2, 0.9 * (tol / max(err, 1e-300)) ** 0.5))
    return y, steps, rejected, np.array(ts)
e = 0.9; y0 = [1 - e, 0.0, 0.0, np.sqrt((1 + e) / (1 - e))]
kep = lambda t, y: np.r_[y[2:], -y[:2] / np.linalg.norm(y[:2]) ** 3]      # noqa: E731
for tol in (1e-4, 1e-6):
    y_end, n, rej, ts = heun_euler(kep, (0, 2 * np.pi), y0, tol)
    print(f"tol {tol:.0e}: {n} steps ({rej} rejected), orbit-closure error {np.max(np.abs(y_end - y0)):.1e}; step size varies from {np.diff(ts).min():.1e} to {np.diff(ts).max():.1e}")"""),
            md(r"""
The difference between Heun's second-order solution and Euler's first-order one estimates Euler's local error,
and the controller h_new = 0.9 h (tol/err)^(1/2) aims every step at the tolerance. The steps adapt to the orbit
as Dormand-Prince's do, but a second-order pair needs roughly ten times as many steps for each hundredfold
tightening of the tolerance, and its global error is poor: 609 steps leave an orbit-closure error of order
one, where Dormand-Prince reaches 4×10⁻² with 47 steps - the reason high-order pairs dominate.
"""),
        ],
    ]


@solutions("13_stiffness_and_stability", imports=["from scipy import integrate as sint", "from engnumeric import ode"])
def _():
    return [
        [
            code(r"""mu = 100.0                                              # mu = 1000 needs millions of explicit steps; 100 shows the same effect
vdp = lambda t, y: np.array([y[1], mu * (1 - y[0] ** 2) * y[1] - y[0]])       # noqa: E731
jac = lambda t, y: np.array([[0.0, 1.0], [-2 * mu * y[0] * y[1] - 1, mu * (1 - y[0] ** 2)]])   # noqa: E731
T_end = 2 * (3 - 2 * np.log(2)) * mu                      # about two periods
dp = ode.dopri45(vdp, (0, T_end), [2.0, 0.0], rtol=1e-6, atol=1e-8)
bdf_ref = sint.solve_ivp(vdp, (0, T_end), [2.0, 0.0], method="BDF", jac=jac, rtol=1e-6, atol=1e-8)
bd = ode.bdf(vdp, (0, T_end), [2.0, 0.0], 0.02, 2, jac=jac)
print(f"Dormand-Prince (explicit, adaptive): {dp['accepted']} steps")
print(f"SciPy BDF (implicit, variable step and order): {len(bdf_ref.t) - 1} steps")
print(f"our fixed-step BDF2, h = 0.02: {len(bd['t']) - 1} steps; y1 at the end {bd['y'][-1, 0]:.4f} vs SciPy {bdf_ref.y[0, -1]:.4f}")
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.plot(dp["t"], dp["y"][:, 0], lw=1, label="solution")
ax.plot(bdf_ref.t, bdf_ref.y[0], "C3|", ms=12, label="SciPy BDF steps")
ax.set_xlabel("t"); ax.legend(); plt.show()"""),
            md(r"""
The Van der Pol relaxation oscillator creeps along slow branches and jumps quickly between them. On the slow
branches it is stiff (a fast eigenvalue about −μ(y₁² − 1)), so the explicit solver's steps are pinned at its
stability limit even though the solution barely changes: about 18 000 steps. A variable-step BDF code takes
large steps on the slow branches and small ones only in the jumps - about 1400 steps. A fixed-step implicit
method is stable everywhere but must use the small step the jumps need throughout, and even 16 000 steps of
h = 0.02 are not small enough here: the jumps are slightly mistimed, and after two periods the phase error
is visible (y₁ = −1.91 against −1.15). Adaptivity and implicitness are both required.
"""),
        ],
        [
            code(r"""nx = 50; dx = 1 / nx
Lap = (np.diag(-2 * np.ones(nx - 1)) + np.diag(np.ones(nx - 2), 1) + np.diag(np.ones(nx - 2), -1)) / dx**2
x = np.linspace(dx, 1 - dx, nx - 1)
u0 = np.where((x > 0.4) & (x < 0.6), 1.0, 0.0)
f = lambda t, u: Lap @ u                              # noqa: E731
h = 0.02
tz = ode.trapezoidal(f, (0, 0.2), u0, h, jac=lambda t, u: Lap)
b2 = ode.bdf(f, (0, 0.2), u0, h, 2, jac=lambda t, u: Lap)
for name, s in (("trapezoidal", tz), ("BDF2", b2)):
    osc = [np.sum(np.abs(np.diff(np.sign(np.diff(u))))) / 2 for u in s["y"][1:6]]
    print(f"{name:<12}: number of local extrema in the first five steps {[int(o) for o in osc]}; min value {s['y'][1:6].min():+.3f}")
print(f"|R(h lambda)| for the fastest mode (h lambda = {h * np.linalg.eigvalsh(Lap).min():.0f}): trapezoid {abs((1 + h * np.linalg.eigvalsh(Lap).min() / 2) / (1 - h * np.linalg.eigvalsh(Lap).min() / 2)):.3f}")"""),
            md(r"""
With h|λ_max| ≈ 200 the trapezoidal rule's amplification factor for the fastest modes is nearly −1: the sharp
edges of the hot band excite those modes, and they flip sign every step: the profile carries five to nine
spurious extrema and negative temperatures (down to −0.2) step after step. BDF2's amplification tends to zero
as hλ → −∞ (its characteristic roots vanish), so the high modes are damped at once: after a couple of steps the
profile has a single maximum and stays non-negative.
"""),
        ],
        [
            code(r"""rob = lambda t, y: np.array([-0.04 * y[0] + 1e4 * y[1] * y[2], 0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1] ** 2, 3e7 * y[1] ** 2])   # noqa: E731
rjac = lambda y: np.array([[-0.04, 1e4 * y[2], 1e4 * y[1]], [0.04, -1e4 * y[2] - 6e7 * y[1], -1e4 * y[1]], [0.0, 6e7 * y[1], 0.0]])   # noqa: E731
h = 0.01; n = 4000
ys = [np.array([1.0, 0.0, 0.0])]
y = ys[0].copy()                                       # first step: backward Euler
for _ in range(20):
    G = y - ys[0] - h * rob(0, y); y = y - np.linalg.solve(np.eye(3) - h * rjac(y), G)
ys.append(y)
for k in range(1, n):
    rhs = 4 / 3 * ys[-1] - 1 / 3 * ys[-2]; y = ys[-1].copy()
    for _ in range(20):
        G = y - rhs - 2 / 3 * h * rob(0, y)
        dy = np.linalg.solve(np.eye(3) - 2 / 3 * h * rjac(y), -G); y = y + dy
        if np.max(np.abs(dy)) < 1e-14:
            break
    ys.append(y)
ref = sint.solve_ivp(rob, (0, 40), [1.0, 0.0, 0.0], method="Radau", rtol=1e-10, atol=1e-14).y[:, -1]
print("by hand y(40):", ys[-1]); print("SciPy Radau:  ", ref)"""),
            md(r"""
BDF2 needs two past values, so the first step is backward Euler; every later step solves y − (4/3)yₙ + (1/3)yₙ₋₁
− (2/3)h f(y) = 0 by Newton's method with the analytic Jacobian. The hand-written version agrees with SciPy's
Radau solution at t = 40 to about four digits - the accuracy of a second-order method with h = 0.01 (and of
its first-order start).
"""),
        ],
    ]


@solutions("14_boundary_value_problems_and_spectral_methods", imports=["from engnumeric import bvp, ode, roots"])
def _():
    return [
        [
            code(r"""sigma_sb, eps_r, h, T_inf, T_b = 5.67e-8, 0.9, 25.0, 300.0, 600.0
L, k, D = 0.1, 200.0, 0.006
A, Per = np.pi * D**2 / 4, np.pi * D
def rhs(x, y, rad=True):
    q = h * (y[0] - T_inf) + (eps_r * sigma_sb * (y[0] ** 4 - T_inf**4) if rad else 0.0)
    return np.array([y[1], Per / (k * A) * q])
def tip_mismatch(slope, rad=True):
    s = ode.dopri45(lambda x, y: rhs(x, y, rad), (0, L), [T_b, slope], rtol=1e-11, atol=1e-11)
    T, dT = s["y"][-1]
    q_tip = h * (T - T_inf) + (eps_r * sigma_sb * (T**4 - T_inf**4) if rad else 0.0)
    return k * dT + q_tip                               # -k T'(L) = q_tip  <=>  k T' + q = 0
for rad in (True, False):
    r = roots.secant(lambda s: tip_mismatch(s, rad), -2000.0, -3000.0)
    print(f"{'convection + radiation' if rad else 'convection only':<24}: T'(0) = {r.x:9.2f} K/m, base heat flow Q = {-k * A * r.x:.3f} W ({r.iterations} secant iterations)")"""),
            md(r"""
The physical tip condition balances conduction into the tip face against convection and radiation from it.
Shooting on the unknown base slope, with the secant method adjusting it until the tip condition is met,
solves the nonlinear problem in a handful of integrations. Radiation increases the heat the fin carries away
from its base by a large fraction at a 600 K base temperature - ignoring it would badly under-predict the
fin's duty.
"""),
        ],
        [
            code(r"""lams = np.r_[np.linspace(0.1, 3.4, 34), np.linspace(3.42, 3.51, 10)]
lower, upper, guess_l, guess_u = [], [], None, None
xg = np.linspace(0, 1, 201)
for lam in lams:
    rl = bvp.nonlinear_fd(lambda x, y, yp, lam=lam: -lam * np.exp(y), 0, 1, 0, 0, 200, y0=guess_l)
    lower.append(rl["y"].max() if rl["converged"] else np.nan); guess_l = rl["y"] if rl["converged"] else guess_l
for lam in lams[::-1]:
    ru = bvp.nonlinear_fd(lambda x, y, yp, lam=lam: -lam * np.exp(y), 0, 1, 0, 0, 200, y0=guess_u if guess_u is not None else 1.3 * np.sin(np.pi * xg))
    upper.append(ru["y"].max() if ru["converged"] else np.nan); guess_u = ru["y"] if ru["converged"] else guess_u
upper = upper[::-1]
plt.plot(lams, lower, "o-", ms=3, label="lower branch"); plt.plot(lams, upper, "s-", ms=3, label="upper branch")
plt.xlabel("lambda"); plt.ylabel("max y"); plt.legend(); plt.show()
print(f"branches meet near lambda = {lams[np.nanargmin(np.abs(np.array(upper) - np.array(lower)))]:.3f} (turning point 3.5138)")"""),
            md(r"""
Continuation in λ - each solution starts the next - traces both branches, which approach each other and merge
at the turning point λ* ≈ 3.5138 (the critical ignition parameter). There the Jacobian of the discrete
equations becomes singular - the two solutions coalesce - so Newton converges ever more slowly and needs ever
better starting values as λ → λ*, and beyond it no solution exists. Following the curve around the fold needs
pseudo-arclength continuation, which parametrises the branch by its arclength instead of λ.
"""),
        ],
        [
            code(r"""def cheb(N):
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.r_[2.0, np.ones(N - 1), 2.0] * (-1.0) ** np.arange(N + 1)
    dX = x[:, None] - x[None, :]
    D = np.outer(c, 1 / c) / (dX + np.eye(N + 1))
    return D - np.diag(D.sum(axis=1)), x
N = 16
D, x = cheb(N)
A = D @ D
A[[0, -1], :] = 0; A[0, 0] = A[-1, -1] = 1
rhs = np.exp(4 * x); rhs[[0, -1]] = 0
u = np.linalg.solve(A, rhs)
exact = (np.exp(4 * x) - x * np.sinh(4) - np.cosh(4)) / 16
xs, us = bvp.spectral_bvp(lambda s: 0 * s, lambda s: 0 * s, lambda s: np.exp(4 * s), (0.0, 0.0), N)
print(f"by hand: max error {np.max(np.abs(u - exact)):.1e}; library: {np.max(np.abs(us - exact)):.1e}; D matrices agree: {np.allclose(D, bvp.cheb(N)[0])}")"""),
            md(r"""
The off-diagonal entries of D come from differentiating the Lagrange polynomials at the Chebyshev points, and
the diagonal from the fact that D applied to a constant must give zero (negative row sums) - Trefethen's
numerically stable trick. Squaring D, replacing the first and last rows by the boundary conditions and solving
gives the 10⁻¹¹ accuracy of the library.
"""),
        ],
    ]


@solutions("15_parabolic_and_hyperbolic_pdes", imports=["from engnumeric import pde"])
def _():
    return [
        [
            code(r"""Lr, U, Dm = 10_000.0, 0.5, 20.0
nr = 1000; dxr = Lr / nr; xr = (np.arange(nr) + 0.5) * dxr
dt = 0.8 * min(dxr / U, dxr**2 / (2 * Dm)); T_end = 3 * 3600.0
nu = U * dt / dxr
D_num = U * dxr * (1 - nu) / 2
peaks = {}
for sch in ("upwind", "van-leer"):
    c = np.exp(-((xr - 1000) / 100) ** 2)
    for _ in range(int(T_end / dt)):
        c = pde.advect(c, U, dxr, dt, 1, sch)
        c[1:-1] += Dm * dt / dxr**2 * (c[2:] - 2 * c[1:-1] + c[:-2])
    peaks[sch] = c.max()
peak = lambda D: 100 / np.sqrt(2) / np.sqrt(100**2 / 2 + 2 * D * T_end)     # noqa: E731
print(f"Courant number {nu:.2f}; numerical dispersion of upwind U dx (1 - nu)/2 = {D_num:.2f} m^2/s (physical {Dm})")
print(f"peak: analytic {peak(Dm):.4f}; van Leer {peaks['van-leer']:.4f}; upwind {peaks['upwind']:.4f}; analytic with D + D_num {peak(Dm + D_num):.4f}")"""),
            md(r"""
First-order upwind behaves like the exact advection of a solution with extra diffusion U Δx(1 − ν)/2 - its
modified equation. Here that adds about 2.3 m²/s to the physical 20 m²/s, and the upwind peak matches the
analytic peak for the *combined* dispersion almost exactly, while the flux-limited scheme matches the true
one. A calibration of the river's dispersion coefficient with the upwind scheme would come out about 10 % too
low - the numerical error would be absorbed into a physical parameter.
"""),
        ],
        [
            code(r"""N_modes = 2000
kk = np.arange(1, N_modes + 1)
bk = 2 / (kk * np.pi) * (np.cos(0.4 * kk * np.pi) - np.cos(0.6 * kk * np.pi))   # sine coefficients of the hot band
exact = lambda x, t: (bk[:, None] * np.exp(-((kk * np.pi) ** 2)[:, None] * t) * np.sin(np.outer(kk * np.pi, x))).sum(axis=0)   # noqa: E731
nx, T = 100, 0.01
x = np.linspace(0, 1, nx + 1)
u0 = np.where((x > 0.4) & (x < 0.6), 1.0, 0.0)
u0[np.isclose(x, 0.4) | np.isclose(x, 0.6)] = 0.5       # the mean value at the jumps: no O(dx) sampling error
def cn(nt, rannacher):
    dt = T / nt; u = u0.copy(); steps = nt
    if rannacher:                                        # two backward-Euler half steps replace the first CN step
        u = pde.heat_1d(u, 1.0, 1.0, dt, nx, 2, theta=1.0)["u"]; steps = nt - 1
    return pde.heat_1d(u, 1.0, 1.0, steps * dt, nx, steps, theta=0.5)["u"]
fine = pde.heat_1d(u0, 1.0, 1.0, T, nx, 20000, theta=0.5)["u"]     # same grid, tiny time step: isolates the time error
print(f"spatial error of the grid (fine time step vs the exact series): {np.max(np.abs(fine - exact(x, T))):.1e}")
for nt in (2, 4, 8, 16, 32):
    e_cn, e_r = np.max(np.abs(cn(nt, False) - fine)), np.max(np.abs(cn(nt, True) - fine))
    print(f"nt = {nt:2d} (r = {T / nt * nx**2:5.1f}): time error Crank-Nicolson {e_cn:.2e}, with Rannacher start {e_r:.2e}")"""),
            md(r"""
Two details make the comparison fair: the jump nodes take the mean value ½ (otherwise sampling the step
function costs an O(Δx) error that swamps everything), and the time error is measured against the same grid
with a tiny time step. With r of 10 to 50, Crank-Nicolson's highest modes are multiplied by nearly −1 each
step, the jumps survive as a sawtooth, and the error stays large until the step is small enough that r is of
order one. Two backward-Euler half steps at the start (Rannacher's trick) damp those modes once -
L-stability where it is needed - after which Crank-Nicolson's second order is recovered: the error falls about
fourfold per halving from the largest step on, and is thirty times smaller than plain Crank-Nicolson's at
r = 50.
"""),
        ],
        [
            code(r"""def lax_wendroff(u, nu, steps, limiter=None):
    for _ in range(steps):
        du = np.roll(u, -1) - u
        if limiter is None:
            phi = 1.0
        else:
            dum = u - np.roll(u, 1)
            with np.errstate(divide="ignore", invalid="ignore"):
                r = np.where(du != 0, dum / np.where(du != 0, du, 1), 0.0)
            phi = np.maximum.reduce([np.zeros_like(r), np.minimum(2 * r, 1), np.minimum(r, 2)])   # superbee
        flux = u + 0.5 * (1 - nu) * phi * du
        u = u - nu * (flux - np.roll(flux, 1))
    return u
for n in (50, 100, 200):
    xg = np.arange(n) / n; u = np.sin(2 * np.pi * xg)
    e = np.max(np.abs(lax_wendroff(u, 0.5, 2 * n) - u))
    print(f"n = {n:3d}: Lax-Wendroff error after one period {e:.2e}")
sq = np.where((np.arange(200) / 200 > 0.25) & (np.arange(200) / 200 < 0.5), 1.0, 0.0)
print(f"square wave: LW total variation {pde.total_variation(lax_wendroff(sq, 0.5, 400)):.2f}, superbee {pde.total_variation(lax_wendroff(sq, 0.5, 400, 'superbee')):.2f} (initial 2.00)")
print("matches the library:", np.allclose(lax_wendroff(sq, 0.5, 400, "superbee"), pde.advect(sq, 1.0, 1 / 200, 0.5 / 200, 400, "superbee")))"""),
            md(r"""
Written in flux form, Lax-Wendroff is upwind plus an anti-diffusive correction ½(1 − ν)Δu; its error falls
fourfold per refinement (second order). Multiplying the correction by a limiter φ(r) of the smoothness ratio
turns it into a TVD scheme: on the square wave the unlimited scheme's total variation grows (oscillations),
the superbee version's does not.
"""),
        ],
    ]


@solutions("16_elliptic_pdes_and_finite_elements", imports=["from engnumeric import fem, iterative as it"])
def _():
    return [
        [
            code(r"""def boundary_nodes(tris):
    edges = {}
    for t in tris:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            key = (min(a, b), max(a, b)); edges[key] = edges.get(key, 0) + 1
    return np.unique([n for e, c in edges.items() if c == 1 for n in e])
def torsion_J(pts, tris):
    r = fem.poisson_p1(pts, tris, lambda x, y: 2.0 + 0 * x, lambda x, y: 0 * x, boundary_nodes(tris))
    J = 0.0
    for t in tris:
        xy = pts[list(t)]
        area = 0.5 * abs(np.linalg.det(np.column_stack([np.ones(3), xy])))
        J += 2 * area * r["u"][list(t)].mean()
    return J
a, b = 2.0, 1.0
for n in (8, 16, 32):
    pts, tris = fem.unit_square_mesh(n)
    J = torsion_J(pts * [a, b], tris)
    print(f"{2 * n * n:5d} triangles: J = {J:.5f} = {J / (a * b**3):.4f} a b^3 (series 0.2287 a b^3)")
pts, tris = fem.unit_square_mesh(32); P = pts * [a, b]
cent = P[tris].mean(axis=1)
keep = ~((np.abs(cent[:, 0] - 1.0) < 0.125) & (cent[:, 1] > 1 - 0.25))           # a square keyway, 0.25 x 0.25, in the top face
used = np.unique(tris[keep]); remap = -np.ones(len(P), int); remap[used] = np.arange(len(used))
Jk = torsion_J(P[used], remap[tris[keep]])
print(f"with the keyway: J = {Jk:.5f}, a loss of {100 * (1 - Jk / J):.1f} % for {100 * 0.25**2 / (a * b):.1f} % of the area removed")"""),
            md(r"""
The torsion constant of the 2:1 rectangle converges from below to 0.2287 a b³ (Saint-Venant's series). The
keyway costs about seven times as much torsional stiffness as the area it removes: Prandtl's stress function
is largest along the middle of the section, and a notch cut into the long side intrudes on it, while the shear
stress concentrates at the notch's re-entrant corners (the reason keyways have rounded roots). Finding the
boundary nodes from the edges that belong to only one triangle makes the code work for any mesh.
"""),
        ],
        [
            code(r"""def beam_KM(ne, L=1.0, lumped=False):
    Le = L / ne; n = ne + 1
    K = np.zeros((2 * n, 2 * n)); M = np.zeros((2 * n, 2 * n))
    ke = np.array([[12, 6 * Le, -12, 6 * Le], [6 * Le, 4 * Le**2, -6 * Le, 2 * Le**2], [-12, -6 * Le, 12, -6 * Le], [6 * Le, 2 * Le**2, -6 * Le, 4 * Le**2]]) / Le**3
    me = Le / 420 * np.array([[156, 22 * Le, 54, -13 * Le], [22 * Le, 4 * Le**2, 13 * Le, -3 * Le**2], [54, 13 * Le, 156, -22 * Le], [-13 * Le, -3 * Le**2, -22 * Le, 4 * Le**2]])
    if lumped:                                         # HRZ lumping: diagonal of the consistent matrix, scaled to the element mass
        d = np.diag(me); me = np.diag(d * Le / (d[0] + d[2]))
    for e in range(ne):
        idx = [2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3]
        K[np.ix_(idx, idx)] += ke; M[np.ix_(idx, idx)] += me
    free = slice(2, None)                              # clamped at node 0
    K, M = K[free, free], M[free, free]
    Lm = np.linalg.cholesky(M); Li = np.linalg.inv(Lm)
    return np.sqrt(np.sort(np.linalg.eigvalsh(Li @ K @ Li.T)))[:2]
exact = np.array([1.8751040687, 4.6940911330]) ** 2
for ne in (2, 4, 8):
    c, l = beam_KM(ne), beam_KM(ne, lumped=True)
    print(f"{ne} elements: consistent {np.round(c / exact - 1, 6)}, lumped {np.round(l / exact - 1, 6)}  (relative errors, modes 1-2)")"""),
            md(r"""
The consistent mass matrix, built from the same shape functions as the stiffness, gives a Rayleigh-Ritz
approximation: every frequency converges from above. A lumped (diagonal) mass matrix under-represents the
inertia of the element's interior motion and typically lowers the frequencies - here it converges from below.
Lumping is cheaper (a diagonal M makes explicit time integration trivial) and the two errors bracket the exact
frequency.
"""),
        ],
        [
            code(r"""n_el = 4; h = 1 / n_el; n = n_el + 1
K = np.zeros((n, n)); F = np.zeros(n)
for e in range(n_el):
    idx = [e, e + 1]
    K[np.ix_(idx, idx)] += np.array([[1, -1], [-1, 1]]) / h     # integral of N_i' N_j'
    F[idx] += h / 2                                              # integral of N_i * 1
Ki, Fi = K[1:-1, 1:-1], F[1:-1]                                  # u(0) = u(1) = 0
u = np.r_[0.0, np.linalg.solve(Ki, Fi), 0.0]
x = np.linspace(0, 1, n)
print("K (interior) =\n", Ki, "\nF =", Fi)
print("nodal values:", u, "\nexact x(1-x)/2:", x * (1 - x) / 2)"""),
            md(r"""
Each element contributes (1/h)[[1, −1], [−1, 1]] to the stiffness and h/2 to each of its two nodes' loads;
eliminating the Dirichlet nodes leaves the familiar tridiagonal system. The nodal values equal the exact
solution x(1 − x)/2: in one dimension the Green's function of −u″ is piecewise linear, so it lies in the
finite-element space and the nodal values are exact for any load integrated exactly.
"""),
        ],
    ]


@solutions(
    "17_project_designing_a_cooling_fin",
    imports=["from engnumeric import bvp, optimize as opt, datasets"],
    setup=r"""fin = pd.read_csv(datasets.path("fin_temperatures.csv"), comment="#")
fin = fin[fin.T_C > -100].copy(); fin.loc[fin.T_C > 200, "T_C"] -= 273.15
x_obs, T_obs = fin.x_mm.to_numpy() / 1000, fin.T_C.to_numpy()
k0, D0, L0, T_inf, T_b = 200.0, 0.006, 0.100, 20.0, 80.0

def fin_T(x, h, k=k0, D=D0, L=L0):
    m = np.sqrt(4 * h / (k * D)); r = h / (m * k)
    return T_inf + (T_b - T_inf) * (np.cosh(m * (L - x)) + r * np.sinh(m * (L - x))) / (np.cosh(m * L) + r * np.sinh(m * L))

def Q_fin(D, L, h, k=k0):
    m = np.sqrt(4 * h / (k * D)); r = h / (m * k)
    return np.sqrt(h * np.pi * D * k * np.pi * D**2 / 4) * (T_b - T_inf) * (np.sinh(m * L) + r * np.cosh(m * L)) / (np.cosh(m * L) + r * np.sinh(m * L))

Dref, Lref = 0.006, 0.1
var = lambda z: (Dref * np.exp(z[0]), Lref * np.exp(z[1]))
mass = lambda z: var(z)[0] ** 2 * var(z)[1] / (Dref**2 * Lref)""",
)
def _():
    return [
        [
            code(r"""res = lambda p: fin_T(x_obs, p[0], p[1]) - T_obs                      # noqa: E731
def jac(p):
    r0 = res(p)
    return np.column_stack([(res(p + dp) - r0) / dp[j] for j, dp in enumerate((np.array([1e-4 * p[0], 0]), np.array([0, 1e-4 * p[1]])))])
fit = opt.levenberg_marquardt(res, [20.0, 150.0], jac, tol=1e-10)
J = jac(fit.x); r = res(fit.x)
cov = r @ r / (len(r) - 2) * np.linalg.inv(J.T @ J); se = np.sqrt(np.diag(cov))
print(f"h = {fit.x[0]:.2f} +/- {se[0]:.2f} W/(m^2 K), k = {fit.x[1]:.1f} +/- {se[1]:.1f} W/(m K); correlation {cov[0, 1] / (se[0] * se[1]):+.4f}")
sv = np.linalg.svd(J / np.abs(fit.x), compute_uv=False)                  # sensitivities to relative changes
print(f"singular values of the scaled Jacobian: {sv}; ratio {sv[1] / sv[0]:.1e}")
print(f"ratio h/k = {fit.x[0] / fit.x[1]:.5f} (true {25 / 200:.5f}): the combination is well determined")"""),
            md(r"""
Separately, h and k are poorly determined and almost perfectly correlated: the temperature profile depends
mainly on m² = 4h/(kD) - on the ratio h/k - and only weakly (through the tip condition, h/(mk)) on anything
else. The scaled Jacobian has one large and one tiny singular value, the signature of a single identifiable
combination. That is why the project took k from the material data sheet and estimated only h: the data
determine h/k well, and a known k turns that into h.
"""),
        ],
        [
            code(r"""h_fit = 24.99
h_of_D = lambda D: h_fit * (D / 0.006) ** -0.4         # noqa: E731
designs = {}
for label, hf in (("constant h", lambda D: h_fit), ("h = 25 (D/6 mm)^-0.4", h_of_D)):
    cons = [lambda z, hf=hf: 1 - Q_fin(*var(z), hf(var(z)[0])) / 5.0, lambda z: var(z)[1] / 0.2 - 1, lambda z: 1 - var(z)[0] / 0.003]
    r = opt.augmented_lagrangian(mass, [0.0, 0.0], ineq=cons, mu=10.0)
    D, L = var(r["x"]); designs[label] = (D, L, mass(r["x"]))
    print(f"{label:<22}: D = {D * 1000:6.2f} mm, L = {L * 1000:6.1f} mm, h = {hf(D):5.2f}, mass {mass(r['x']):.3f} x tested fin")"""),
            md(r"""
A thicker cylinder in cross-flow has a lower heat transfer coefficient (Hilpert-type correlations give roughly
h ∝ D^(−0.4) at these Reynolds numbers), so enlarging the diameter pays off less than the constant-h model
assumed. The optimiser responds with a longer, somewhat thinner fin and needs more material. The geometric
dependence of h is the largest uncertainty in the design - exactly the caveat of the project's report.
"""),
        ],
        [
            code(r"""def Q_fd(D, L, h, n=400):
    m2 = 4 * h / (k0 * D)
    x, th = bvp.linear_fd(lambda s: 0 * s, lambda s: m2 + 0 * s, lambda s: 0 * s, 0.0, L, (T_b - T_inf, None), n, robin=(None, (h, k0, 0.0)))
    dx = L / n
    dth0 = (-3 * th[0] + 4 * th[1] - th[2]) / (2 * dx)       # second-order one-sided difference
    return -k0 * np.pi * D**2 / 4 * dth0
h_fit = 24.99
print(f"tested fin: Q analytic {Q_fin(0.006, 0.1, h_fit):.6f} W, finite differences {Q_fd(0.006, 0.1, h_fit):.6f} W")
out = {}
for label, Qf in (("analytic", lambda D, L: Q_fin(D, L, h_fit)), ("finite differences", lambda D, L: Q_fd(D, L, h_fit))):
    cons = [lambda z, Qf=Qf: 1 - Qf(*var(z)) / 5.0, lambda z: var(z)[1] / 0.2 - 1, lambda z: 1 - var(z)[0] / 0.003]
    r = opt.augmented_lagrangian(mass, [0.0, 0.0], ineq=cons, mu=10.0)
    out[label] = np.array(var(r["x"]))
    print(f"{label:<18}: D = {out[label][0] * 1000:.4f} mm, L = {out[label][1] * 1000:.3f} mm")
print(f"relative differences: {np.round(100 * (out['finite differences'] / out['analytic'] - 1), 4)} %")"""),
            md(r"""
With a second-order one-sided difference for the base gradient, the finite-difference heat flow agrees with the
analytic value to about 2×10⁻⁶ relative at 400 intervals, and the optimum moves by far less than 0.1 %. The
numerical model can replace the formula - which is what makes it possible to optimise fins (tapered, radiating,
with temperature-dependent properties) for which no formula exists.
"""),
        ],
    ]


if __name__ == "__main__":
    write_all(only=[a for a in sys.argv[1:] if not a.startswith("--")])
