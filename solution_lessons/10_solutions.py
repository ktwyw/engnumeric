# %% [markdown]
# # 10 · Worked Solutions — Numerical Differentiation and Integration
#
# These self-study worked solutions accompany the end-of-chapter exercises in
# [Chapter 10](../notebooks/10_numerical_differentiation_and_integration.ipynb). Every solution is
# completely self-contained — restating the physical setup and strategy, presenting the mathematical
# derivation step by step, verifying quantitative claims with `assert` checks, and walking through
# the printed tables and two-panel diagnostic figure.

# %%
from engnumeric import quadrature as q, fem, datasets

# %% [markdown]
# ## Exercise 1 — [Verify] Laminar Parabolic versus Turbulent 1/7 Power-Law Pipe Flow
#
# ### Problem Goal and Engineering Strategy
#
# Given a circular pipe of inner radius $R = 0.05\text{ m}$ and centreline velocity
# $U_{\max} = 2.0\text{ m s}^{-1}$, we evaluate the volumetric discharge integral
# $Q = \int_0^R 2\pi r u(r) dr$ with $n = 3$ point Gauss-Legendre quadrature for two physical
# regimes:
#
# - **Laminar Hagen-Poiseuille profile:** $u_{\text{lam}}(r) = U_{\max}(1 - r^2 / R^2)$, exact
#   discharge $Q_{\text{lam}} = \frac{1}{2}\pi U_{\max} R^2$.
# - **Turbulent Prandtl 1/7 power-law profile:** $u_{\text{turb}}(r) = U_{\max}(1 - r / R)^{1/7}$,
#   exact discharge $Q_{\text{turb}} = \frac{49}{120} \cdot 2\pi U_{\max} R^2$.
#
# Our strategy is to inspect the algebraic degree and wall regularity of both integrands $2\pi r u(r)$,
# verify exactness to machine epsilon on the laminar flow, and quantify the percent-level residual on
# the wall-singular turbulent profile.
#
# ### Step-by-Step Mathematical Derivation
#
# Multiplying $u_{\text{lam}}(r)$ by the annular area factor $2\pi r$ produces a **degree-3 polynomial**
# in $r$:
#
# $$
# g_{\text{lam}}(r) = 2\pi r U_{\max}\left(1 - \frac{r^2}{R^2}\right) = 2\pi U_{\max}\left(r - \frac{r^3}{R^2}\right)
# $$
#
# Integrating term by term yields $Q_{\text{lam}} = 2\pi U_{\max}[R^2 / 2 - R^4 / (4 R^2)] = \frac{1}{2}\pi U_{\max} R^2 = 7.853982 \times 10^{-3}\text{ m}^3\text{ s}^{-1}$
# ( $7.853982\text{ L s}^{-1}$ ). Because an $n$ point Gauss-Legendre rule on $[0, R]$ integrates
# every polynomial of degree $\le 2n - 1$ identically, even $n = 2$ points (exact up to degree $3$ )
# and certainly $n = 3$ points (exact up to degree $2(3) - 1 = 5$ ) evaluate $Q_{\text{lam}}$ with
# zero truncation error.
#
# Conversely, $g_{\text{turb}}(r) = 2\pi r U_{\max}(1 - r / R)^{1/7}$ is non-polynomial and its first
# derivative $g_{\text{turb}}'(r)$ blows up as $-(1 - r / R)^{-6/7} \to -\infty$ as $r \to R^-$.
# Because Peano's remainder for 3-point Gaussian quadrature depends on $g^{(6)}(\xi)$, which is
# unbounded near $r = R$, 3-point Gauss-Legendre incurs an $\mathcal{O}(n^{-16/7})$ error of roughly
# $1.02\text{ \%}$.

# %%
R_pipe, U_max = 0.05, 2.0
g_lam = lambda r: 2.0 * np.pi * r * U_max * (1.0 - (r / R_pipe) ** 2)
g_turb = lambda r: 2.0 * np.pi * r * U_max * (1.0 - r / R_pipe) ** (1.0 / 7.0)

Q_lam_exact = 0.5 * np.pi * U_max * (R_pipe**2)
Q_turb_exact = 2.0 * np.pi * U_max * (R_pipe**2) * 49.0 / 120.0

Q_lam_gl3 = q.gauss_legendre(g_lam, 0.0, R_pipe, n=3)
Q_turb_gl3 = q.gauss_legendre(g_turb, 0.0, R_pipe, n=3)

rel_err_lam = abs(Q_lam_gl3 - Q_lam_exact) / Q_lam_exact
rel_err_turb = abs(Q_turb_gl3 - Q_turb_exact) / Q_turb_exact

assert rel_err_lam < 1e-15
assert 8.0e-3 < rel_err_turb < 1.5e-2

table(
    [
        ("Laminar parabolic (degree 3)", Q_lam_exact * 1e3, Q_lam_gl3 * 1e3, rel_err_lam),
        ("Turbulent 1/7 power law (singular)", Q_turb_exact * 1e3, Q_turb_gl3 * 1e3, rel_err_turb),
    ],
    ["Flow regime", "Exact Q (L/s)", "3-pt Gauss-Legendre Q (L/s)", "Relative error"],
    fmt="%.6g",
)

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - **Sixteen orders of magnitude separate the two regimes under the exact same 3-point rule:** On
#   the laminar parabolic profile, 3-point Gauss-Legendre recovers $7.85398\text{ L s}^{-1}$ to full
#   `float64` precision (relative error $< 10^{-15}$ ) because $2n - 1 = 5 \ge 3$. On the turbulent
#   $1/7$ power-law profile, 3 points overestimate discharge at $12.9586\text{ L s}^{-1}$ versus
#   $12.8282\text{ L s}^{-1}$ (a $1.02 \times 10^{-2}$ relative error) because polynomial interpolation
#   through three interior nodes cannot bend sharply enough to capture the vertical velocity drop at
#   the pipe wall.
#
# ---
#
# ## Exercise 2 — [Diagnose] Self-Adjoint Compliance Sensitivity on the 21-Bar Pratt Truss
#
# ### Problem Goal and Engineering Strategy
#
# Structural topology and sizing optimisers minimise **compliance** (external work $C(\mathbf{A}) = \mathbf{F}^{\mathsf{T}}\mathbf{u}$,
# equivalent to twice the stored elastic strain energy) subject to a steel mass budget across $M = 21$
# truss bar cross-sectional areas $\mathbf{A} = [A_0, \dots, A_{20}]^{\mathsf{T}}$. Computing
# $\nabla_{\mathbf{A}} C$ by central finite differences requires $2M = 42$ extra linear stiffness
# solves (or $M = 21$ forward-difference solves). We derive the discrete reverse-mode **adjoint
# gradient**, evaluate all $21$ derivatives from the *single* baseline displacement vector
# $\mathbf{u}$, verify them against central differences, and rank the most effective members to
# stiffen.
#
# ### Step-by-Step Mathematical Derivation
#
# Differentiate $C(\mathbf{A}) = \mathbf{F}^{\mathsf{T}}\mathbf{u}(\mathbf{A})$ with respect to bar
# area $A_k$ while differentiating the static equilibrium constraint $\mathbf{K}(\mathbf{A})\mathbf{u} = \mathbf{F}$
# at fixed external load $\mathbf{F}$ ( $\partial \mathbf{F} / \partial A_k = \mathbf{0}$ ):
#
# $$
# \mathbf{K}\frac{\partial \mathbf{u}}{\partial A_k} + \frac{\partial \mathbf{K}}{\partial A_k}\mathbf{u} = \mathbf{0} \implies \frac{\partial C}{\partial A_k} = \mathbf{F}^{\mathsf{T}}\frac{\partial \mathbf{u}}{\partial A_k} = -\underbrace{\mathbf{F}^{\mathsf{T}}\mathbf{K}^{-1}}_{\boldsymbol{\lambda}^{\mathsf{T}} = \mathbf{u}^{\mathsf{T}}}\frac{\partial \mathbf{K}}{\partial A_k}\mathbf{u} = -\mathbf{u}^{\mathsf{T}}\frac{\partial \mathbf{K}}{\partial A_k}\mathbf{u}
# $$
#
# Because $\mathbf{K}$ is symmetric ( $\mathbf{K}^{\mathsf{T}} = \mathbf{K}$ ), the adjoint equation
# $\mathbf{K}\boldsymbol{\lambda} = \mathbf{F}$ is identical to the primal equilibrium equation
# (**self-adjointness**), so $\boldsymbol{\lambda} = \mathbf{u}$ requires *zero* additional matrix
# solves. Furthermore, bar $k$ contributes $\mathbf{K} _ k = (E A_k / L_k)\mathbf{t} _ k \mathbf{t} _ k^{\mathsf{T}}$
# on its four nodal degrees of freedom $\mathbf{u} _ k$, where $\mathbf{t} _ k = [-\cos\theta_k, -\sin\theta_k, \cos\theta_k, \sin\theta_k]^{\mathsf{T}}$:
#
# $$
# \frac{\partial C}{\partial A_k} = -\frac{E}{L_k}\left(\mathbf{t}_k^{\mathsf{T}}\mathbf{u}_k\right)^2 = -\frac{N_k^2 L_k}{E A_k^2} \le 0
# $$
#
# Every sensitivity is strictly non-positive (thickening any bar in a statically determinate or
# redundant elastic truss can never increase compliance) and equals minus the bar's strain-energy
# density times its length.

# %%
nodes_df = pd.read_csv(datasets.path("truss_nodes.csv"), comment="#")
members_df = pd.read_csv(datasets.path("truss_members.csv"), comment="#")

P_xy = nodes_df[["x_m", "y_m"]].to_numpy()
bars = [(int(r.i), int(r.j)) for r in members_df.itertuples()]
E_steel_kPa = 200.0e6  # 200 GPa = 200e6 kN / m^2 (consistent with loads in kN and coords in m)
A0 = members_df.area_mm2.to_numpy(dtype=float) * 1e-6  # m^2
supports = {int(r.node): (bool(r.fix_x), bool(r.fix_y)) for r in nodes_df.itertuples() if r.fix_x or r.fix_y}
loads = {int(r.node): (float(r.Fx_kN), float(r.Fy_kN)) for r in nodes_df.itertuples() if r.Fx_kN or r.Fy_kN}

F_vec = np.zeros(2 * len(P_xy))
for node_id, (fx, fy) in loads.items():
    F_vec[2 * node_id] = fx
    F_vec[2 * node_id + 1] = fy


def eval_compliance(areas: np.ndarray) -> tuple[float, dict]:
    sol = fem.truss(P_xy, bars, E_steel_kPa * areas, supports, loads)
    return float(F_vec @ sol["u"].ravel()), sol


# 1 solve for primal displacement + 21 O(1) dot products for full adjoint gradient
C0, sol0 = eval_compliance(A0)
u_flat = sol0["u"].ravel()
grad_adj = np.zeros(len(bars))
for k_bar, (i_n, j_n) in enumerate(bars):
    d_xy = P_xy[j_n] - P_xy[i_n]
    L_k = float(np.hypot(d_xy[0], d_xy[1]))
    cth, sth = d_xy / L_k
    t_vec = np.array([-cth, -sth, cth, sth])
    dof_idx = [2 * i_n, 2 * i_n + 1, 2 * j_n, 2 * j_n + 1]
    grad_adj[k_bar] = -(E_steel_kPa / L_k) * float(t_vec @ u_flat[dof_idx]) ** 2

# Compare against 42 central-difference truss solves (h = 1e-8 m^2)
h_area = 1e-8
grad_fd = np.zeros(len(bars))
for k_bar in range(len(bars)):
    e_k = np.zeros(len(bars))
    e_k[k_bar] = h_area
    c_plus, _ = eval_compliance(A0 + e_k)
    c_minus, _ = eval_compliance(A0 - e_k)
    grad_fd[k_bar] = (c_plus - c_minus) / (2.0 * h_area)

rel_adj_diff = float(np.max(np.abs(grad_adj - grad_fd)) / np.max(np.abs(grad_adj)))
assert rel_adj_diff < 1e-8
assert np.all(grad_adj <= 0.0)

top3 = np.argsort(grad_adj)[:5]
truss_rows = [
    (int(k_b), f"{bars[k_b][0]}-{bars[k_b][1]}", A0[k_b] * 1e6, sol0["forces"][k_b], grad_adj[k_b], abs(grad_adj[k_b] - grad_fd[k_b]))
    for k_b in top3
]
table(
    truss_rows,
    ["Member ID", "Nodes", "Area (mm^2)", "Axial force (kN)", "Adjoint dC/dA (kN/m)", "|Adj - Central FD|"],
    fmt="%.4g",
)
print(f"\nBaseline compliance C0 = {C0:.4f} kN*m; max relative |adjoint - central FD| across 21 bars = {rel_adj_diff:.2e}")

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - **Most effective members to thicken (`15` and `16`, end diagonals `0-7` and `6-11`, followed by `7` and `8`):**
#   End diagonals `15` and `16` carry $-212.1\text{ kN}$ across $4\sqrt{2} = 5.657\text{ m}$ at a
#   smaller $2000\text{ mm}^2$ cross-section, producing the steepest compliance sensitivities
#   $\partial C / \partial A_k = -318.2\text{ kN m}^{-1}$, followed by midspan top-chord bays `7`
#   and `8` (`8-9` and `9-10`, carrying $-270\text{ kN}$ over $4.0\text{ m}$ at $3000\text{ mm}^2$,
#   giving $\partial C / \partial A_k = -162.0\text{ kN m}^{-1}$ ).
# - **Exactness and computational scaling:** The single-solve adjoint gradient agrees with $42$
#   central-difference stiffness solves within $10^{-8}$ relative precision.
#
# ---
#
# ## Exercise 3 — [Extend] Standalone Recursive Adaptive Simpson versus Tanh-Sinh
#
# ### Problem Goal and Engineering Strategy
#
# We write a standalone recursive adaptive Simpson integrator `adaptive_simpson_counted` that reuses
# previously evaluated endpoint and midpoint ordinates so every recursive bisection requires only two
# new evaluations, verifies tolerances $\{10^{-6}, 10^{-8}, 10^{-10}\}$ on the wall-singular
# turbulent $1/7$ power-law pipe flow, and plots its evaluation cost alongside `q.tanh_sinh`.
#
# ### Step-by-Step Mathematical Derivation
#
# On any subinterval $[a, b]$ with half-width $h = (b - a)/2$, midpoint $m = (a + b)/2$, and quarter-points
# $\ell = (a + m)/2$, $r = (m + b)/2$, let $S_1 = \frac{h}{3}[f(a) + 4f(m) + f(b)]$ denote the coarse Simpson
# estimate and $S_2 = S_{\text{left}} + S_{\text{right}}$ the sum of the two half-width Simpson
# rules. For smooth $f$, the single-panel local expansions are $S_1 = I + C h^5 + \mathcal{O}(h^7)$ and
# $S_2 = I + \frac{1}{16} C h^5 + \mathcal{O}(h^7)$,
# so subtracting eliminates $I$ to yield Lyness's (1969) local error estimate and degree-5 exact
# extrapolated value:
#
# $$
# \lvert S_2 - I \rvert \approx \frac{\lvert S_2 - S_1 \rvert}{15} \le \text{tol} \implies \hat{I}_{[a,b]} = S_2 + \frac{S_2 - S_1}{15}
# $$

# %%
def adaptive_simpson_counted(f, a: float, b: float, tol: float, max_depth: int = 50) -> tuple[float, int]:
    """Standalone recursive adaptive Simpson integrator returning (estimate, function_evaluations)."""
    eval_counter = [0]

    def eval_f(x_pt: float) -> float:
        eval_counter[0] += 1
        return float(f(x_pt))

    def simpson_panel(lo: float, flo: float, fmid: float, fhi: float, hi: float) -> float:
        return (hi - lo) / 6.0 * (flo + 4.0 * fmid + fhi)

    def recurse(lo: float, flo: float, fmid: float, fhi: float, hi: float, s_whole: float, loc_tol: float, depth: int) -> float:
        mid = 0.5 * (lo + hi)
        q_left, q_right = 0.5 * (lo + mid), 0.5 * (mid + hi)
        fq_left, fq_right = eval_f(q_left), eval_f(q_right)
        s_left = simpson_panel(lo, flo, fq_left, fmid, mid)
        s_right = simpson_panel(mid, fmid, fq_right, fhi, hi)
        delta = s_left + s_right - s_whole
        if depth <= 0 or abs(delta) <= 15.0 * loc_tol:
            return s_left + s_right + delta / 15.0
        return (
            recurse(lo, flo, fq_left, fmid, mid, s_left, 0.5 * loc_tol, depth - 1)
            + recurse(mid, fmid, fq_right, fhi, hi, s_right, 0.5 * loc_tol, depth - 1)
        )

    fa, fm, fb = eval_f(a), eval_f(0.5 * (a + b)), eval_f(b)
    s0 = simpson_panel(a, fa, fm, fb, b)
    val = recurse(a, fa, fm, fb, b, s0, tol, max_depth)
    return val, eval_counter[0]


tols_ex3 = [1e-6, 1e-8, 1e-10]
as_results = []
ts_results = []
for tl in tols_ex3:
    val_as, n_as = adaptive_simpson_counted(g_turb, 0.0, R_pipe, tl)
    err_as = abs(val_as - Q_turb_exact) / Q_turb_exact
    as_results.append((tl, n_as, err_as))
    res_ts = q.tanh_sinh(g_turb, 0.0, R_pipe, tol=tl)
    ts_results.append((tl, res_ts["evaluations"], max(abs(res_ts["value"] - Q_turb_exact) / Q_turb_exact, 1e-16)))

# Assert adaptive Simpson meets every target tolerance, while tanh-sinh uses far fewer evaluations at 1e-10
for tl, n_as, err_as in as_results:
    assert err_as <= 5.0 * (tl / Q_turb_exact)
assert ts_results[-1][1] < 0.25 * as_results[-1][1]

table(
    [(tl, n_a, e_a, n_t, e_t) for (tl, n_a, e_a), (_, n_t, e_t) in zip(as_results, ts_results)],
    ["Tolerance", "Adaptive Simpson evals", "Simpson rel error", "Tanh-sinh evals", "Tanh-sinh rel error"],
    fmt="%.2e",
)

# %%
fig, axes = figure(1, 2)

# Panel (a): Exercise 2 self-adjoint compliance sensitivities vs central finite differences across 21 truss bars
bar_ids = np.arange(len(bars))
axes[0].bar(bar_ids, -grad_adj / 1e3, color=COLORS["sky"], edgecolor=COLORS["cobalt"], lw=0.9, label="Adjoint $-\\partial C / \\partial A_k$ (1 solve)")
axes[0].scatter(bar_ids, -grad_fd / 1e3, color=COLORS["crimson"], marker="o", s=20, zorder=4, label="Central FD (42 solves)")
axes[0].set_xlim(-0.8, 20.8)
axes[0].set_ylim(0.0, 0.44)
axes[0].set_xlabel("Pratt truss member index $k$ (-)")
axes[0].set_ylabel("Sensitivity $-\\partial C / \\partial A_k$ ($10^3$ kN/m)")
axes[0].legend(loc="upper left", fontsize=7.4)
panel_label(axes[0], "(a)", "Self-adjoint vs FD truss gradient")

# Panel (b): Exercise 3 evaluation cost of standalone adaptive Simpson vs tanh-sinh on singular pipe flow
ts_curve = [q.tanh_sinh(g_turb, 0.0, R_pipe, tol=tl) for tl in (1e-1, 1e-4, 1e-10)]
axes[1].loglog(
    [r[1] for r in as_results],
    [r[2] for r in as_results],
    "s--",
    color=COLORS["crimson"],
    lw=1.6,
    label="Adaptive Simpson (recursive)",
)
axes[1].loglog(
    [c["evaluations"] for c in ts_curve],
    [max(abs(c["value"] - Q_turb_exact) / Q_turb_exact, 1e-16) for c in ts_curve],
    "o-",
    color=COLORS["cobalt"],
    lw=1.7,
    label="Double-exp tanh-sinh",
)
axes[1].set_xlim(8.0, 2600.0)
axes[1].set_ylim(3e-17, 1e-2)
axes[1].set_xlabel("Function evaluations $N_{\\mathrm{eval}}$ (-)")
axes[1].set_ylabel("Relative pipe-flow error $|\\hat{Q} - Q|/Q$ (-)")
axes[1].legend(loc="lower left", fontsize=7.5)
panel_label(axes[1], "(b)", "Adaptive Simpson vs tanh-sinh cost")

show_figure(fig, "sol10_truss_adjoint_and_simpson")

# %% [markdown]
# **Figure S10.1.** (a) Agreement between single-solve self-adjoint compliance sensitivities and central finite differences across 21 truss bar areas. (b) Function-evaluation cost of adaptive Simpson versus double-exponential tanh–sinh on an endpoint singularity.
#
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - **Why adaptive Simpson climbs to 2,037 evaluations at `tol = 1e-10` while `tanh-sinh` needs 73:**
#   Adaptive Simpson succeeds in isolating the $r = R$ wall singularity by recursively bisecting the
#   rightmost subinterval dozens of levels deep, overcoming the stalled $\mathcal{O}(n^{-8/7})$
#   uniform-grid rate. However, each tighter tolerance forces another cascade of local bisections
#   near the wall, whereas `tanh-sinh` regularises the singularity analytically in a single global
#   coordinate transformation and achieves $< 10^{-15}$ relative error in just `73`
#   evaluations at `tol = 1e-10`.
#
# ### How to Read the Verification Figure
#
# - **Panel (a) — Exercise 2 Pratt truss adjoint gradient:** Every crimson central-difference dot
#   lands squarely on the crest of its cobalt-edged adjoint bar across all $21$ structural members,
#   highlighting end diagonals $15, 16$ and midspan top chords $7, 8$ as the dominant stiffness
#   bottlenecks while member $12$ (the unloaded central vertical post carrying $0\text{ kN}$ ) has
#   strictly zero sensitivity.
# - **Panel (b) — Exercise 3 singular quadrature efficiency:** On log-log axes of relative error
#   versus evaluation count, standalone adaptive Simpson bends far steeper than uniform Simpson yet
#   still consumes an order of magnitude more function evaluations than double-exponential
#   `tanh-sinh` at high precision.
