# %% [markdown]
# # 05 · Worked Solutions — Iterative Methods, Krylov Subspaces, and Geometric Multigrid
#
# These self-study worked solutions accompany the three end-of-chapter exercises in
# [Chapter 05](../notebooks/05_iterative_methods_and_multigrid.ipynb). Every exercise presents the
# physical and numerical strategy, derives the governing scaling or operator identities, executes
# verified Python code with explicit `assert` checks, and interprets the printed benchmarks and
# diagnostic figure.

# %%
from engnumeric import iterative as it, linalg as la

# %% [markdown]
# ## Exercise 1 — [Verify] 2D Poisson SOR Relaxation Sensitivity and Asymptotic Grid Scaling
#
# ### Problem Goal and Engineering Strategy
#
# On the two-dimensional five-point Laplacian `iterative.poisson2d(m)` with $\mathbf{b} = \mathbf{1}$
# and tolerance `1e-6`, we evaluate `iterative.sor` across $\omega \in \{1.0, 1.5, 1.8, 1.9\}$ and
# Young's optimal $\omega_{\text{opt}}(h)$ for $m \in \{7, 15, 31\}$ ( $m + 1 \in \{8, 16, 32\}$,
# exact factor-of-2 mesh halvings), verifying $\mathcal{O}(h^{-2})$ scaling for Gauss–Seidel versus
# $\mathcal{O}(h^{-1})$ scaling for optimal SOR.
#
# ### Step-by-Step Mathematical Derivation
#
# The 2D five-point Laplacian on an $m \times m$ interior grid is consistently ordered (red-black
# bipartite graph) and shares the exact 1D Jacobi spectral radius $\rho(\mathbf{G} _ J) = \cos(\pi h)$
# with $h = 1 / (m + 1)$. Expanding for small $h$ gives:
#
# $$
# \rho_{GS} = \cos^2(\pi h) \approx 1 - \pi^2 h^2 \implies k_{GS} \propto \frac{1}{-\ln\rho_{GS}} \approx \frac{1}{\pi^2 h^2} = \frac{(m + 1)^2}{\pi^2}
# $$
#
# whereas Young's optimal factor $\omega_{\text{opt}} = 2 / (1 + \sin(\pi h))$ yields
#
# $$
# \rho_{\text{SOR}}(\omega_{\text{opt}}) = \frac{1 - \sin(\pi h)}{1 + \sin(\pi h)} \approx 1 - 2\pi h \implies k_{\text{SOR}} \propto \frac{1}{2\pi h} = \frac{m + 1}{2\pi}
# $$
#
# Consequently, each halving of $h$ ( $m = 7 \to 15 \to 31$ ) multiplies $k_{GS}$ by $4$ and
# $k _ {\text{SOR}}(\omega _ {\text{opt}})$ by $2$. If $\omega$ is frozen at a constant $\omega_0 > \omega _ {\text{opt}}(h)$
# on a coarse grid, all eigenvalues of $\mathbf{G} _ {\text{SOR}}(\omega_0)$ become complex of modulus
# $\omega_0 - 1$ (e.g., $\rho = 0.90$ at $\omega_0 = 1.9$ even when $m = 7$ only needs $\omega _ {\text{opt}} = 1.446$ );
# conversely, once $h$ becomes fine enough that $\omega_0 < \omega _ {\text{opt}}(h)$, the spectral
# radius reverts toward $1 - \mathcal{O}(h^2)$ scaling.

# %%
sor_rows = []
gs_counts, opt_counts = [], []
for m_val in (7, 15, 31):
    A_p2 = it.poisson2d(m_val)
    b_p2 = np.ones(m_val * m_val)
    h_val = 1.0 / (m_val + 1)
    w_star = it.optimal_omega(np.cos(np.pi * h_val))
    c_fixed = [it.sor(A_p2, b_p2, w, tol=1e-6, maxiter=20000).iterations for w in (1.0, 1.5, 1.8, 1.9)]
    c_opt = it.sor(A_p2, b_p2, w_star, tol=1e-6, maxiter=20000).iterations
    gs_counts.append(c_fixed[0])
    opt_counts.append(c_opt)
    sor_rows.append((m_val, m_val * m_val, *c_fixed, w_star, c_opt))

gs_ratios = np.array(gs_counts[1:], dtype=float) / np.array(gs_counts[:-1], dtype=float)
opt_ratios = np.array(opt_counts[1:], dtype=float) / np.array(opt_counts[:-1], dtype=float)

assert np.all((gs_ratios > 3.5) & (gs_ratios < 4.3))
assert np.all((opt_ratios > 1.8) & (opt_ratios < 2.3))
assert sor_rows[0][5] > 2 * sor_rows[0][7]  # omega=1.9 over-relaxes coarse m=7 grid badly

table(
    sor_rows,
    ["m", "N=m^2", "w=1.0 (GS)", "w=1.5", "w=1.8", "w=1.9", "w_opt", "Iters(w_opt)"],
    fmt="%.4g",
)
print(f"\nRefinement ratios (m = 7 -> 15 -> 31): Gauss-Seidel {np.round(gs_ratios, 2).tolist()} (~4x), optimal SOR {np.round(opt_ratios, 2).tolist()} (~2x)")

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - **Exact quadratic versus linear refinement ratios:** Gauss–Seidel climbs from
#   `88` to `354` to `1414` sweeps (ratios `4.02` and `3.99`), whereas Young's optimal SOR climbs
#   linearly from `23` to `47` to `94` sweeps (ratios `2.04` and `2.00` — cutting sweeps $15\times$ on
#   the $31 \times 31$ grid).
# - **Why fixed omega misfires across scales:** On $m = 7$ ( $\omega_{\text{opt}} = 1.446$ ), guessing
#   $\omega = 1.9$ forces underdamped oscillatory eigenvalues of modulus $\omega - 1 = 0.90$, taking
#   `141` sweeps (worse than Gauss–Seidel's `88`). On $m = 31$ ( $\omega_{\text{opt}} = 1.821$ ),
#   $\omega = 1.5$ is under-relaxed (`465` sweeps vs `94`).
#
# ---
#
# ## Exercise 2 — [Diagnose] Heterogeneous Composite Conductivity Jump Under CG, IC(0)-PCG, and Multigrid
#
# ### Problem Goal and Engineering Strategy
#
# We discretise $-\nabla \cdot (k(x)\nabla T) = 1$ conservatively on an $m = 31$ interior grid where
# face conductivity jumps $100\times$ across the vertical interface $x = 0.5$ ( $k = 1$ on the left,
# $k = 100$ on the right), comparing matrix condition number, plain CG, `IC(0)` preconditioned
# CG, and constant-coefficient `iterative.multigrid`.
#
# ### Step-by-Step Mathematical Derivation
#
# Integrating $-\partial_x(k \partial_x T) - \partial_y(k \partial_y T) = f$ over control volume
# $(x_i, y_j)$ gives flux balance across left/right faces $x_{i \mp 1/2}$ with face conductivities
# $k_{i-1/2}, k_{i+1/2}$:
#
# $$
# \frac{(k_{i-1/2} + k_{i+1/2} + 2 k_i) T_{i,j} - k_{i-1/2} T_{i-1,j} - k_{i+1/2} T_{i+1,j} - k_i (T_{i,j-1} + T_{i,j+1})}{h^2} = f_{i,j}
# $$
#
# This discrete operator $\mathbf{A} _ {\text{comp}}$ is symmetric positive definite, yet the $100\times$
# jump in $k(x)$ stretches its eigenvalue ratio by two orders of magnitude relative to `poisson2d(31)`,
# slowing plain CG via equation (5.3). Zero-fill Incomplete Cholesky factors the actual spatially
# varying entries of $\mathbf{A} _ {\text{comp}}$, rescaling the jump automatically. By contrast,
# `iterative.multigrid(b, h)` applies the hardcoded constant-coefficient stencil $-\nabla^2 u = b$
# (`_apply_poisson`), solving a *completely different PDE* ( $k \equiv 1$ everywhere) that misses the
# $100\times$ shallower temperature gradient on the high-conductivity half and leaves an $\mathcal{O}(1)$
# residual when substituted into $\mathbf{A} _ {\text{comp}}$.

# %%
m_comp = 31
h_comp = 1.0 / (m_comp + 1)
kx_faces = np.where(np.arange(m_comp + 1) * h_comp < 0.5, 1.0, 100.0)

A_comp = np.zeros((m_comp * m_comp, m_comp * m_comp))
for i in range(m_comp):
    for j in range(m_comp):
        row = i * m_comp + j
        kl, kr = kx_faces[i], kx_faces[i + 1]
        kc = 1.0 if (i + 1) * h_comp < 0.5 else 100.0
        A_comp[row, row] = kl + kr + 2.0 * kc
        if i > 0:
            A_comp[row, (i - 1) * m_comp + j] = -kl
        if i < m_comp - 1:
            A_comp[row, (i + 1) * m_comp + j] = -kr
        if j > 0:
            A_comp[row, i * m_comp + (j - 1)] = -kc
        if j < m_comp - 1:
            A_comp[row, i * m_comp + (j + 1)] = -kc
A_comp /= h_comp**2

b_comp = np.ones(m_comp * m_comp)
cond_homog = float(np.linalg.cond(it.poisson2d(m_comp)))
cond_comp = float(np.linalg.cond(A_comp))

cg_comp = it.conjugate_gradient(A_comp, b_comp, tol=1e-8, maxiter=5000)
ic_comp = it.conjugate_gradient(A_comp, b_comp, M=it.ic_preconditioner(A_comp), tol=1e-8, maxiter=5000)
u_mg_const = it.multigrid(b_comp.reshape(m_comp, m_comp), h_comp, tol=1e-10).x.ravel()
mg_true_rel_res = float(np.linalg.norm(A_comp @ u_mg_const - b_comp) / np.linalg.norm(b_comp))

assert cond_comp > 40.0 * cond_homog
assert ic_comp.iterations < 0.30 * cg_comp.iterations
assert mg_true_rel_res > 1.0
assert np.allclose(cg_comp.x, ic_comp.x, rtol=1e-6, atol=1e-8)

print(
    f"Condition number (m=31): homogeneous = {cond_homog:.1f} vs 100x composite = {cond_comp:.2e}\n"
    f"Plain CG: {cg_comp.iterations} iterations | IC(0)-PCG: {ic_comp.iterations} iterations ({cg_comp.iterations / ic_comp.iterations:.1f}x speedup)\n"
    f"Constant-coefficient multigrid evaluated in composite operator: relative residual = {mg_true_rel_res:.2f}"
)

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - **Conditioning inflation and IC(0) recovery:** Jumping $k$ from $1$ to $100$ inflates
#   $\kappa_2(\mathbf{A})$ from `414.3` to `1.67e+04`, pushing plain CG to `477` steps. Because
#   `ic_preconditioner(A_comp)` captures both the diagonal scaling jump and nearest-neighbour coupling
#   across $x = 0.5$, it converges in just `36` steps ( $13.2\times$ fewer).
# - **Why constant-coefficient geometric multigrid gives `relative residual = 70.45`:** `it.multigrid`
#   converged to $10^{-10}$ on $-\nabla^2 u = 1$, predicting comparable curvature on both halves of the
#   plate; plugging that profile into $-\nabla \cdot (k\nabla T)$ multiplies the right-half curvature
#   by $k = 100$, producing a $70.5\times$ flux mismatch. Handling heterogeneous composites with
#   multigrid requires Galerkin coarse operators $\mathbf{A} _ {2h} = \mathbf{R}\mathbf{A} _ h\mathbf{P}$
#   with flux-preserving interpolation, or Algebraic Multigrid (AMG).
#
# ---
#
# ## Exercise 3 — [Extend] Two-Grid Defect-Correction Cycle from Scratch in 1D
#
# ### Problem Goal and Engineering Strategy
#
# We implement `two_grid_1d(u, f, n, sweeps=3, weight=2/3)` in pure NumPy for $-u'' = f$ on
# $n = 2^k - 1$ interior grid points, measure per-cycle maximum-norm error contraction against the
# exact discrete solution across $n \in \{31, 63, 127\}$, and plot our composite PCG and two-grid
# results in a two-panel verification figure.
#
# ### Step-by-Step Mathematical Derivation
#
# On interior nodes $x_j = j h$ ( $j = 1, \dots, n$, $h = 1 / (n + 1)$, $n = 2 m_c + 1$ ), the discrete
# 1D operator is $(\mathbf{A} _ h u) _ j = (-u_{j-1} + 2 u_j - u_{j+1}) / h^2$ with diagonal $2 / h^2$.
# One two-grid cycle executes five linear maps:
#
# 1. **Pre-smoothing (3 sweeps, weight 2/3):** $u \leftarrow u + \frac{\omega h^2}{2}(f - \mathbf{A} _ h u)$.
# 2. **Fine-grid residual:** $r_h = f - \mathbf{A} _ h u$.
# 3. **Full-weighting restriction to coarse nodes:**
#    $(r_{2h}) _ i = \frac{1}{4}(r_h) _ {2i-1} + \frac{1}{2}(r_h) _ {2i} + \frac{1}{4}(r_h) _ {2i+1}$.
# 4. **Exact coarse-grid defect solve:** $\mathbf{A} _ {2h} e_{2h} = r_{2h}$.
# 5. **Linear prolongation and post-smoothing:** Copy coarse nodes $(e_h) _ {2i} = (e_{2h}) _ i$, average
#    midpoints $(e_h) _ {2i-1} = \frac{1}{2}((e_{2h}) _ {i-1} + (e_{2h}) _ i)$ using zero boundary pads,
#    update $u \leftarrow u + e_h$, and apply $\nu = 3$ post-smoothing sweeps.

# %%
def two_grid_1d(u: np.ndarray, f: np.ndarray, n: int, sweeps: int = 3, weight: float = 2.0 / 3.0) -> np.ndarray:
    """Pure-NumPy 1D two-grid defect-correction cycle on n = 2*m_c + 1 interior nodes."""
    h = 1.0 / (n + 1)
    A_fine = (2.0 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)) / (h**2)
    diag_val = 2.0 / (h**2)
    u_curr = u.copy()
    for _ in range(sweeps):
        u_curr = u_curr + weight * (f - A_fine @ u_curr) / diag_val
    r_fine = f - A_fine @ u_curr
    n_coarse = (n - 1) // 2
    r_coarse = 0.25 * r_fine[0:-2:2] + 0.5 * r_fine[1:-1:2] + 0.25 * r_fine[2::2]
    A_coarse = (2.0 * np.eye(n_coarse) - np.eye(n_coarse, k=1) - np.eye(n_coarse, k=-1)) / ((2.0 * h) ** 2)
    e_coarse = np.linalg.solve(A_coarse, r_coarse)
    e_fine = np.zeros(n)
    e_fine[1::2] = e_coarse
    e_fine[0::2] = 0.5 * (np.r_[0.0, e_coarse] + np.r_[e_coarse, 0.0])
    u_curr = u_curr + e_fine
    for _ in range(sweeps):
        u_curr = u_curr + weight * (f - A_fine @ u_curr) / diag_val
    return u_curr


tg_rows = []
tg_err_curves = {}
for n_tg in (31, 63, 127):
    f_tg = R(n_tg).normal(size=n_tg)
    A_tg = la.poisson1d(n_tg) * ((n_tg + 1) ** 2)
    u_exact = np.linalg.solve(A_tg, f_tg)
    u_iter = np.zeros(n_tg)
    errs = [float(np.max(np.abs(u_iter - u_exact)))]
    for _ in range(8):
        u_iter = two_grid_1d(u_iter, f_tg, n_tg, sweeps=3, weight=2.0 / 3.0)
        errs.append(float(np.max(np.abs(u_iter - u_exact))))
    tg_err_curves[n_tg] = errs
    asymp_rate = (errs[5] / errs[1]) ** 0.25
    tg_rows.append((n_tg, asymp_rate, errs[-1]))

assert all(row[1] < 0.05 for row in tg_rows)
assert all(row[2] < 1e-13 for row in tg_rows)

table(tg_rows, ["Fine interior nodes n", "Asymptotic error factor / cycle", "Error after 8 cycles"], fmt="%.3e")

# %%
fig, axes = figure(1, 2)

# Panel (a): Exercise 2 composite plate mid-line temperature profile (IC(0)-PCG vs wrong constant-k MG)
x_comp = np.arange(1, m_comp + 1) * h_comp
mid_j = m_comp // 2
T_true_mid = ic_comp.x.reshape(m_comp, m_comp)[:, mid_j]
T_wrong_mid = u_mg_const.reshape(m_comp, m_comp)[:, mid_j]

axes[0].plot(x_comp, T_true_mid, "o-", color=COLORS["cobalt"], ms=3.8, label="Composite IC(0)-PCG ($k=1 \\to 100$)")
axes[0].plot(x_comp, T_wrong_mid, "--", color=COLORS["crimson"], lw=1.7, label="Homogeneous MG ($k \\equiv 1$)")
axes[0].axvline(0.5, color=COLORS["plum"], ls=":", lw=1.2, label="Interface $x = 0.5$ m")
axes[0].set_xlabel("Cross-interface coordinate $x$ (m)")
axes[0].set_ylabel("Mid-plate temperature rise $T(x, 0.5)$ (K)")
axes[0].set_xlim(0.0, 1.0)
axes[0].set_ylim(-0.004, 0.106)
axes[0].legend(loc="upper right", fontsize=7.3)
panel_label(axes[0], "(a)", "Composite jump vs homogeneous MG")

# Panel (b): Exercise 3 scratch 1D two-grid convergence across n = 31, 63, 127
for (n_tg, rate_tg, _), col, mk in zip(tg_rows, (COLORS["indigo"], COLORS["cerulean"], COLORS["crimson"]), ("o-", "s--", "^-.")):
    axes[1].semilogy(
        range(len(tg_err_curves[n_tg])),
        tg_err_curves[n_tg],
        mk,
        color=col,
        ms=4.3,
        label=f"$n = {n_tg}$ (factor {rate_tg:.3f})",
    )
axes[1].set_xlabel("Two-grid cycle index $k$ (-)")
axes[1].set_ylabel("Max nodal error $\\|\\mathbf{u}_k - \\mathbf{u}^{\\ast}\\|_\\infty$ (-)")
axes[1].set_xlim(0, 8)
axes[1].set_ylim(1e-16, 1.0)
axes[1].legend(loc="upper right", fontsize=7.6)
panel_label(axes[1], "(b)", "Scratch 1D two-grid error decay")

show_figure(fig, "sol05_composite_jump_and_twogrid")

# %% [markdown]
# **Figure S5.1.** (a) Mid-plate steady temperature profile across a $100\times$ conductivity jump comparing composite `IC(0)`-PCG against constant-coefficient homogeneous multigrid. (b) Grid-independent error contraction of the scratch 1D two-grid defect-correction cycle across $n \in \{31, 63, 127\}$.
#
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# Across $n = 31, 63, 127$, the asymptotic two-grid error contraction factor remains locked at
# $0.030$ to $0.035$ per cycle — gaining roughly $1.5$ decimal digits per cycle and reaching machine
# precision ( $\le 1.05 \times 10^{-14}$ ) within 8 cycles regardless of grid density.
#
# ### How to Read the Verification Figure
#
# - **Panel (a) — Composite jump mid-line profile (Exercise 2):** Across the $x = 0.5\text{ m}$
#   interface (plum dotted vertical line), the true composite profile solved by `IC(0)` PCG
#   (cobalt circles) exhibits the required $100:1$ slope discontinuity
#   ( $k_{-} \partial_x T_{-} = k_{+} \partial_x T_{+}$ ) and flattens over the high-conductivity right
#   half, whereas constant-coefficient multigrid (crimson dashed) produces a symmetric parabola that
#   ignores the material jump completely.
# - **Panel (b) — Scratch 1D two-grid convergence (Exercise 3):** The three semi-log error trajectories
#   for $n = 31, 63, 127$ run parallel with slope $-1.52$ to $-1.46$ decades per cycle,
#   demonstrating exact grid-independent two-grid contraction.
