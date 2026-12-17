# %% [markdown]
# # 04 · Worked Solutions — Linear Systems: Direct Methods, Structure, and Conditioning
#
# These self-study worked solutions accompany the three end-of-chapter exercises in
# [Chapter 04](../notebooks/04_linear_systems_direct_methods.ipynb). Every walkthrough states the
# physical and computational goal, derives the governing operation counts or algebraic bounds step by
# step, verifies the numerical implementation with explicit `assert` statements, and interprets the
# printed tables and verification plots.

# %%
from engnumeric import linalg as la, fem, datasets

nodes = pd.read_csv(datasets.path("truss_nodes.csv"), comment="#")
members = pd.read_csv(datasets.path("truss_members.csv"), comment="#")
P_nodes = nodes[["x_m", "y_m"]].to_numpy()
EA_all = 200e6 * members.area_mm2.to_numpy() * 1e-6
fixed_dofs = [0, 1, 13]  # node 0 x and y, node 6 y
free_dofs = [idx for idx in range(2 * len(P_nodes)) if idx not in fixed_dofs]


def assemble_reduced_stiffness(ea_vec: np.ndarray, skip: tuple[int, ...] = ()) -> np.ndarray:
    """Assemble the 21 x 21 free-DOF Pratt truss stiffness matrix K_ff."""
    K = np.zeros((2 * len(P_nodes), 2 * len(P_nodes)))
    for k, (i, j) in enumerate(zip(members.i.astype(int), members.j.astype(int))):
        if k in skip:
            continue
        d = P_nodes[j] - P_nodes[i]
        L_bar = float(np.hypot(*d))
        c, s = d / L_bar
        t = np.array([-c, -s, c, s])
        idx = [2 * i, 2 * i + 1, 2 * j, 2 * j + 1]
        K[np.ix_(idx, idx)] += (ea_vec[k] / L_bar) * np.outer(t, t)
    return K[np.ix_(free_dofs, free_dofs)]


F_full = np.zeros(2 * len(P_nodes))
for row in nodes.itertuples():
    F_full[2 * int(row.node) + 1] += float(row.Fy_kN)
F_free = F_full[free_dofs]

# %% [markdown]
# ## Exercise 1 — [Verify] Flop and Memory Scaling of Factor Reuse and Banded Elimination
#
# ### Problem Goal and Engineering Strategy
#
# We wish to quantify two structural-analysis economies: (1) reusing one dense $\mathbf{L}\mathbf{U}$
# factorisation across $m = 100$ load combinations for $n \in \{100, 200, 400\}$, finding the exact
# dimension $n^{\ast}$ where 100 triangular solve pairs fall below the cost of one factorisation; and
# (2) exploiting narrow nodal bandwidth $p = q = 40$ on a $10^4$ node plane truss ( $n = 20{,}000$
# unknowns), coupled with a direct numerical verification of `linalg.banded_solve` against
# `linalg.solve` on a $400 \times 400$ pentadiagonal SPD stiffness system.
#
# ### Step-by-Step Mathematical Derivation
#
# **1. Factorisation versus multiple triangular-solve pairs.**
# Dense $\mathbf{L}\mathbf{U}$ factorisation requires $W_{\text{LU}}(n) = \frac{2}{3}n^3$ leading-order
# flops, whereas solving $m$ right-hand sides from stored factors requires $m$ forward and $m$ back
# substitutions, or $W_{\text{solve}}(n, m) = 2 m n^2$ flops. Setting $W_{\text{LU}}(n^{\ast}) = W_{\text{solve}}(n^{\ast}, m)$
# yields the exact crossover size:
#
# $$
# \frac{2}{3}(n^{\ast})^3 = 2 m (n^{\ast})^2 \implies n^{\ast} = 3 m
# $$
#
# For $m = 100$ load combinations, $n^{\ast} = 300$: below $n = 300$, 100 triangular solves exceed
# one factorisation (though still $100\times$ cheaper than 100 re-factorisations); above $n = 300$,
# solving all 100 load cases costs less than the single factorisation they share.
#
# **2. Dense versus banded elimination on 20,000 unknowns.**
# When $a_{ij} = 0$ for $i - j > p$ or $j - i > q$, unpivoted elimination on an SPD matrix touches
# at most $p$ rows below pivot $k$, doing $2q$ multiply-adds per row, plus $(2q + 2p)$ flops in
# substitution:
#
# $$
# W_{\text{band}}(n, p, q) \approx 2 n p q, \qquad \frac{W_{\text{LU}}}{W_{\text{band}}} = \frac{\frac{2}{3}n^3}{2 n p q} = \frac{n^2}{3 p q}
# $$
#
# At $n = 20{,}000$ and $p = q = 40$, $W_{\text{LU}} = 5.333 \times 10^{12}$ flops versus
# $W_{\text{band}} = 6.400 \times 10^{7}$ flops — a speedup factor of
# $20{,}000^2 / (3 \times 1600) = 83{,}333\times$. In IEEE 754 `float64` (8 bytes per number),
# dense storage consumes $8 n^2 = 3.20\text{ GB}$, whereas storing only the $p + q + 1 = 81$
# diagonals consumes $8 n (p + q + 1) = 12.96\text{ MB}$ ( $247\times$ smaller).

# %%
n_crossover = 3 * 100
cost_rows = []
for n_val in (100, 200, 300, 400):
    w_lu = 2.0 * (n_val**3) / 3.0
    w_100 = 100.0 * 2.0 * (n_val**2)
    cost_rows.append((n_val, w_lu, w_100, w_100 / w_lu))

n_big, bw = 20_000, 40
flops_dense = 2.0 * (n_big**3) / 3.0
flops_band = 2.0 * n_big * (bw**2)
mem_dense_gb = n_big * n_big * 8.0 / 1e9
mem_band_mb = n_big * (2 * bw + 1) * 8.0 / 1e6

# Numerical verification of banded_solve on a 400 x 400 pentadiagonal (p = q = 2) SPD beam-like system
n_penta = 400
A_penta = (
    6.0 * np.eye(n_penta)
    - 2.0 * (np.eye(n_penta, k=1) + np.eye(n_penta, k=-1))
    + 0.5 * (np.eye(n_penta, k=2) + np.eye(n_penta, k=-2))
)
b_penta = np.sin(np.linspace(0.0, np.pi, n_penta))
x_band = la.banded_solve(A_penta, b_penta, lower=2, upper=2)
x_dense = la.solve(A_penta, b_penta)

assert n_crossover == 300
assert np.isclose(flops_dense / flops_band, (n_big**2) / (3.0 * bw**2), rtol=1e-12)
assert np.allclose(x_band, x_dense, rtol=1e-12, atol=1e-12)

table(cost_rows, ["Dimension n", "LU flops (2n^3/3)", "100 solves (200n^2)", "Ratio solves / LU"], fmt="%.3e")
print(
    f"\n20,000-DOF truss (half-bandwidth 40): dense LU = {flops_dense:.2e} flops ({mem_dense_gb:.2f} GB) vs "
    f"banded LU = {flops_band:.2e} flops ({mem_band_mb:.2f} MB) -> {flops_dense / flops_band:,.0f}x fewer flops.\n"
    f"Pentadiagonal 400x400 numerical check: max |banded_solve - solve| = {np.max(np.abs(x_band - x_dense)):.2e}"
)

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - **Exact crossover at n = 300:** The `Ratio solves / LU` column drops cleanly from `3.000` at
#   $n = 100$ to `1.000` at $n = 300$ and `0.750` at $n = 400$, confirming $W_{\text{solve}} / W_{\text{LU}} = 300 / n$.
# - **Why bandwidth ordering transforms feasibility:** On $20{,}000$ unknowns, $5.33 \times 10^{12}$
#   dense flops require minutes of sustained CPU execution and $3.20\text{ GB}$ of RAM, whereas
#   $6.40 \times 10^{7}$ banded flops execute in milliseconds inside $13\text{ MB}$ of L3 cache — and
#   `linalg.banded_solve` reproduces dense partial-pivoted elimination to $10^{-14}$ on the
#   pentadiagonal SPD test.
#
# ---
#
# ## Exercise 2 — [Diagnose] Mechanism Detection and Near-Singular Conditioning in a Damaged Pratt Truss
#
# ### Problem Goal and Engineering Strategy
#
# We remove each of the 6 inclined web members (end posts 15, 16 and diagonals 17, 18, 19, 20) from
# the 24 m Pratt truss one at a time, inspect the $\mathbf{L}\mathbf{U}$ pivot ratios of the resulting
# $21 \times 21$ stiffness matrix, and then replace member removal with a $10^{-8}$ stiffness loss on
# the first inclined bar to examine `linalg.condest`, Rigal–Gaches backward error, LAPACK agreement,
# and physical breakdown of small-displacement theory.
#
# ### Step-by-Step Mathematical Derivation
#
# Maxwell's rule for a planar pin-jointed truss with $m = 12$ joints, $n_b = 21$ bars, and $r = 3$
# support reaction components gives degree of static indeterminacy
#
# $$
# d_s = n_b + r - 2m = 21 + 3 - 2(12) = 0
# $$
#
# Because $d_s = 0$ and the intact truss is stable, every single bar is **statically essential**:
# removing any one of the 6 inclined shear-transferring web bars drops $n_b$ to $20 < 21$ free DOFs,
# allowing the affected bay to shear freely as a four-bar parallelogram mechanism ( $\det \mathbf{K} _ {ff} = 0$ ).
# Under partial pivoting, Gaussian elimination pushes the zero eigenvalue into the final pivot,
# yielding $\min_k \lvert u_{kk} \rvert / \max_k \lvert u_{kk} \rvert \sim \mathcal{O}(u) < 10^{-15}$.
#
# When bar $e_0$ is weakened by $\alpha = 10^{-8}$ instead of zeroed, the shear mode retains a tiny
# restoring eigenvalue $\lambda_{\min} \propto \alpha (E A / L)$, inflating the condition number to
# $\kappa_1(\mathbf{K} _ {ff}) \propto \alpha^{-1} \sim 10^{10}$. Because $\mathbf{P}\mathbf{A} = \mathbf{L}\mathbf{U}$
# is backward stable, $\eta(\hat{\mathbf{u}}) \sim 10^{-16}$ and `la.solve` matches LAPACK to within
# $\kappa_1 u \sim 10^{-7}$, while the linearised displacement explodes as $\alpha^{-1}$.

# %%
inclined_bars = [
    k
    for k, (i, j) in enumerate(zip(members.i.astype(int), members.j.astype(int)))
    if abs(P_nodes[i, 0] - P_nodes[j, 0]) > 1e-9 and abs(P_nodes[i, 1] - P_nodes[j, 1]) > 1e-9
]

K_intact = assemble_reduced_stiffness(EA_all)
piv_intact = np.abs(np.diag(la.lu(K_intact)["U"]))
ratio_intact = float(piv_intact.min() / piv_intact.max())

damage_rows = [("Intact (none removed)", "-", ratio_intact, "Stiff (SPD)")]
pivot_ratios_removed = []
for k in inclined_bars:
    K_rem = assemble_reduced_stiffness(EA_all, skip=(k,))
    piv = np.abs(np.diag(la.lu(K_rem)["U"]))
    p_ratio = float(piv.min() / piv.max())
    pivot_ratios_removed.append(p_ratio)
    state = "Singular (mechanism)" if p_ratio < 1e-12 else "Stiff"
    damage_rows.append((f"Remove bar {k}", f"{int(members.i[k])}-{int(members.j[k])}", p_ratio, state))

EA_soft = EA_all.copy()
EA_soft[inclined_bars[0]] *= 1e-8
K_soft = assemble_reduced_stiffness(EA_soft)
u_soft = la.solve(K_soft, F_free)
u_lapack = np.linalg.solve(K_soft, F_free)
cond_soft = la.condest(K_soft)
bwd_soft = la.backward_error(K_soft, u_soft, F_free)
rel_diff_lapack = float(np.max(np.abs(u_soft - u_lapack)) / np.max(np.abs(u_lapack)))
midspan_soft_m = abs(float(u_soft[free_dofs.index(7)]))

assert len(inclined_bars) == 6
assert ratio_intact > 1e-3
assert all(r < 1e-14 for r in pivot_ratios_removed)
assert cond_soft > 1e9 and bwd_soft < 1e-15 and rel_diff_lapack < 1e-6

table(damage_rows, ["Case", "End nodes", "min|u_kk| / max|u_kk|", "Structural status"], fmt="%.2e")
print(
    f"\nSoftened bar {inclined_bars[0]} (1e-8 stiffness): condest = {cond_soft:.2e}, backward error = {bwd_soft:.2e},\n"
    f"relative difference vs LAPACK = {rel_diff_lapack:.2e}, linear midspan |u_3y| = {midspan_soft_m / 1000.0:.1f} km"
)

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - **Mechanism signature in `min|u_kk| / max|u_kk|`:** Removing any of bars `15..20` collapses the
#   pivot ratio from `6.95e-02` (intact) down to `< 10^{-15}` (`1.11e-16` to `9.49e-16`), flagging panel shear instability
#   without ever computing an eigendecomposition.
# - **Numerical validity versus physical validity:** With bar `15` softened by $10^{-8}$, `condest`
#   reaches $1.12 \times 10^{10}$, Rigal–Gaches backward error stays at $1.49 \times 10^{-17}$, and our
#   LU solver matches LAPACK to $1.79 \times 10^{-8}$ ( $\sim 8$ digits, consistent with $\kappa_1 u$ ).
#   Yet the predicted midspan deflection of $\sim 212.1\text{ km}$ on a $24\text{ m}$ bridge warns the
#   engineer that linear small-strain kinematics ( $\delta_e = \mathbf{t} _ e^{\mathsf{T}}\mathbf{u} _ e$ )
#   ceased to hold metres earlier.
#
# ---
#
# ## Exercise 3 — [Extend] Column-Oriented Cholesky Solver for the Pratt Truss Stiffness Matrix
#
# ### Problem Goal and Engineering Strategy
#
# We implement `cholesky_scratch(A)` and `cholesky_solve_scratch(L, b)` directly from equation (4.3)
# in pure NumPy, test positive-definiteness rejection on a symmetric indefinite matrix, solve the
# intact $21 \times 21$ Pratt truss system, and generate a two-panel diagnostic figure comparing
# $\mathbf{K} _ {ff}$'s Cholesky sparsity/pivot profile and softening sensitivity curve.
#
# ### Step-by-Step Mathematical Derivation
#
# Equating column $j$ of $\mathbf{A} = \mathbf{L}\mathbf{L}^{\mathsf{T}}$ on and below the diagonal
# ( $i \ge j$ ) gives $a_{ij} = \sum_{s=0}^{j} \ell_{is}\ell_{js} = \sum_{s=0}^{j-1} \ell_{is}\ell_{js} + \ell_{ij}\ell_{jj}$.
# At $i = j$, positivity of $d_j = a_{jj} - \sum_{s=0}^{j-1} \ell_{js}^2 > 0$ is necessary and
# sufficient for all leading principal minors of symmetric $\mathbf{A}$ to be positive; taking
# $\ell_{jj} = \sqrt{d_j}$ and vectorising over rows $i = j + 1, \dots, n - 1$ via
# $\mathbf{L} _ {j+1:, j} = (\mathbf{A} _ {j+1:, j} - \mathbf{L} _ {j+1:, :j}\mathbf{L} _ {j, :j}^{\mathsf{T}}) / \ell_{jj}$
# completes column $j$. Solving $\mathbf{L}\mathbf{y} = \mathbf{b}$ and $\mathbf{L}^{\mathsf{T}}\mathbf{x} = \mathbf{y}$
# then yields $\mathbf{x} = \mathbf{A}^{-1}\mathbf{b}$.

# %%
def cholesky_scratch(A: np.ndarray) -> np.ndarray:
    """Pure-NumPy column-by-column Cholesky factorisation A = L L^T."""
    A_arr = np.asarray(A, dtype=float)
    n = A_arr.shape[0]
    L = np.zeros_like(A_arr)
    for j in range(n):
        d = A_arr[j, j] - float(L[j, :j] @ L[j, :j])
        if d <= 0.0:
            raise ValueError(f"Matrix is not positive definite at column {j} (d = {d:.3e})")
        L[j, j] = np.sqrt(d)
        L[j + 1 :, j] = (A_arr[j + 1 :, j] - L[j + 1 :, :j] @ L[j, :j]) / L[j, j]
    return L


def cholesky_solve_scratch(L: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Two-pass triangular solve L y = b, L^T x = y without external helpers."""
    n = len(b)
    y = np.zeros(n, dtype=float)
    for i in range(n):
        y[i] = (b[i] - L[i, :i] @ y[:i]) / L[i, i]
    x = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - L[i + 1 :, i] @ x[i + 1 :]) / L[i, i]
    return x


# 1. Confirm ValueError on an indefinite symmetric matrix
raised_indef = False
try:
    cholesky_scratch(np.array([[2.0, 3.0], [3.0, 2.0]]))
except ValueError:
    raised_indef = True
assert raised_indef

# 2. Factor and solve the 21 x 21 Pratt truss stiffness matrix
L_my = cholesky_scratch(K_intact)
u_my = cholesky_solve_scratch(L_my, F_free)
L_lib = la.cholesky(K_intact)
u_np = np.linalg.solve(K_intact, F_free)

assert np.allclose(L_my, L_lib, rtol=1e-14, atol=1e-14)
assert np.allclose(u_my, u_np, rtol=1e-13, atol=1e-13)

print(
    f"Max |L_scratch - la.cholesky| = {np.max(np.abs(L_my - L_lib)):.2e}\n"
    f"Max |u_scratch - np.linalg.solve| = {np.max(np.abs(u_my - u_np)):.2e}\n"
    f"Midspan vertical deflection from scratch Cholesky: {1000.0 * u_my[free_dofs.index(7)]:.4f} mm"
)

# %%
fig, axes = figure(1, 2)

# Panel (a): Scaling of condest(K) and midspan deflection as end-post stiffness factor alpha -> 0
alphas = np.logspace(0, -8, 17)
conds_alpha, defl_alpha = [], []
for al in alphas:
    ea_tmp = EA_all.copy()
    ea_tmp[inclined_bars[0]] *= al
    K_tmp = assemble_reduced_stiffness(ea_tmp)
    conds_alpha.append(la.condest(K_tmp))
    u_tmp = cholesky_solve_scratch(cholesky_scratch(K_tmp), F_free)
    defl_alpha.append(abs(1000.0 * u_tmp[free_dofs.index(7)]))

axes[0].loglog(1.0 / alphas, conds_alpha, "o-", color=COLORS["cobalt"], ms=4.2, label="$\\kappa_{\\mathrm{est}}(\\mathbf{K}_{ff})$ (-)")
axes[0].loglog(1.0 / alphas, defl_alpha, "s--", color=COLORS["crimson"], ms=4.2, label="Midspan $|u_{3y}|$ (mm)")
slope_triangle(axes[0], 1e2, 4e4, 1.0, width_decades=1.2, label="slope $1$", above=True)
axes[0].set_xlabel("End-post softening ratio $1 / \\alpha$ (-)")
axes[0].set_ylabel("Condition number (-) or deflection (mm)")
axes[0].legend(loc="lower right", fontsize=7.6)
panel_label(axes[0], "(a)", "Near-mechanism conditioning scaling")

# Panel (b): Diagonal pivots of scratch Cholesky L_jj vs LU |U_jj| across the 21 truss DOFs
dof_idx = np.arange(1, len(free_dofs) + 1)
axes[1].semilogy(dof_idx, np.diag(L_my) ** 2, "o-", color=COLORS["cobalt"], ms=4.4, label="Cholesky $L_{jj}^2$ (kN/m)")
axes[1].semilogy(dof_idx, piv_intact, "s--", color=COLORS["coral"], ms=4.0, label="Pivoted LU $|U_{jj}|$ (kN/m)")
axes[1].set_xlabel("Reduced free-DOF index $j$ (-)")
axes[1].set_ylabel("Pivot stiffness magnitude (kN/m)")
axes[1].set_xlim(0.3, 21.7)
axes[1].legend(loc="lower left", fontsize=7.6)
panel_label(axes[1], "(b)", "Cholesky vs LU stiffness pivots")

show_figure(fig, "sol04_truss_conditioning_and_cholesky")

# %% [markdown]
# **Figure S4.1.** (a) Power-law scaling of stiffness condition estimate $\kappa _ {\text{est}}(\mathbf{K} _ {ff})$ and midspan deflection $\lvert u _ {3y}\rvert$ as end-post softening approaches a kinematic mechanism. (b) Diagonal stiffness pivot magnitudes $L _ {jj}^2$ from Cholesky versus $\lvert U _ {jj}\rvert$ from partial-pivoting LU across the 21 free truss degrees of freedom.
#
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# Our standalone `cholesky_scratch` reproduces `linalg.cholesky` to machine precision
# ( $\le 10^{-14}\text{ kN}^{1/2}\text{/m}^{1/2}$ ), recovers the exact $-21.7368\text{ mm}$ midspan
# deflection of the intact bridge, and remains positive definite even down to $\alpha = 10^{-8}$
# before exact removal ( $\alpha = 0$ ) triggers singularity.
#
# ### How to Read the Verification Figure
#
# - **Panel (a) — Near-mechanism conditioning and deflection scaling (Exercise 2):** Plotting both
#   $\kappa _ {\text{est}}(\mathbf{K} _ {ff})$ and midspan deflection $\lvert u _ {3y} \rvert$ against the
#   reciprocal stiffness loss $1 / \alpha$ on log–log axes confirms exact $\mathcal{O}(\alpha^{-1})$
#   power-law growth (slope $1$ ), linking loss of shear bracing directly to matrix ill-conditioning.
# - **Panel (b) — Intact Pratt truss Cholesky versus LU pivots (Exercise 3):** Every squared Cholesky
#   diagonal entry $L_{jj}^2 > 0$ stays bounded within two orders of magnitude ( $10^4$ to $4 \times 10^5\text{ kN/m}$ ),
#   confirming uniform elastic stiffness across all 21 free translational degrees of freedom.
