# %% [markdown]
# # 05 · Iterative Methods, Krylov Subspaces, and Geometric Multigrid
#
# Direct factorisation of an $N \times N$ sparse system from a two- or three-dimensional partial
# differential equation fills in empty bands inside the matrix envelope, driving memory and operation
# counts far beyond dense-hardware limits on fine meshes. Iterative methods take the opposite view:
# they never modify $\mathbf{A}$, touching it only through sparse matrix-vector products
# $\mathbf{v} \mapsto \mathbf{A}\mathbf{v}$ costing $\mathcal{O}(N)$ flops. This chapter progresses
# from classical stationary splittings (Jacobi, Gauss–Seidel, and Young's optimal SOR) to Krylov
# subspace accelerators (Preconditioned Conjugate Gradients, restarted GMRES, and BiCGSTAB) and
# finally to $\mathcal{O}(N)$ geometric multigrid V-cycles, culminating in steady two-dimensional
# heat conduction across a cooled electronics baseplate.
#
# **Prerequisites:** Direct linear solvers, matrix norms, and condition numbers (Chapter 04).
#
# **Estimated time:** 75 min.

# %%
from engnumeric import iterative as it, linalg as la

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Predict stationary solver convergence from spectral radii:** Form the iteration matrix
#    $\mathbf{G}$ for Jacobi, Gauss–Seidel, and SOR from the splitting $\mathbf{A} = \mathbf{D} - \mathbf{L} - \mathbf{U}$,
#    relate asymptotic error decay to $\rho(\mathbf{G}) < 1$, and select Young's optimal relaxation
#    factor $\omega_{\text{opt}}$ to cut 1D/2D Poisson iteration growth from $\mathcal{O}(h^{-2})$
#    to $\mathcal{O}(h^{-1})$.
# 2. **Accelerate symmetric positive-definite solves with Preconditioned Conjugate Gradients (PCG):**
#    Explain why CG error decays with $\sqrt{\kappa}$ rather than $\kappa$, and apply incomplete
#    Cholesky $\mathrm{IC}(0)$ preconditioning to cluster eigenvalues without fill-in.
# 3. **Choose nonsymmetric Krylov solvers appropriately:** Contrast monotone residual minimisation
#    and linear memory growth in $\mathrm{GMRES}(m)$ against constant-memory short recurrences and
#    non-monotone residuals in BiCGSTAB on convection–diffusion systems.
# 4. **Achieve optimal O(N) complexity with geometric multigrid:** Combine high-frequency
#    weighted-Jacobi smoothing with coarse-grid residual restriction and prolongation to solve
#    two-dimensional elliptic conduction problems in a grid-independent number of V-cycles.
#
# ### Engineering Context
#
# Consider a $1\text{ m} \times 1\text{ m}$ aluminium cold plate ( $k = 150\text{ W/(m K)}$ ) with
# perimeter channels held at ambient reference temperature ( $T - T_0 = 0\text{ K}$ ) while two power
# modules inject localised heat fluxes $q(x, y)$. Discretising $-\nabla \cdot (k\nabla T) = q$ on an
# $m \times m$ interior grid ( $N = m^2$ unknowns, grid spacing $h = 1 / (m + 1)$ ) produces the
# five-point discrete Laplacian:
#
# - **Why direct solvers hit a wall in 2D and 3D:** On a modest $m = 1000$ grid ( $N = 10^6$ unknowns,
#   half-bandwidth $m = 1000$ ), banded elimination requires $2 N m^2 = 2 \times 10^{12}$ flops and
#   $8\text{ GB}$ of factor storage; in 3D ( $100^3 = 10^6$ nodes, bandwidth $10^4$ ), banded storage
#   alone exceeds $80\text{ GB}$.
# - **Scale separation of error modes:** Local relaxation damps grid-scale sawtooth oscillations in two
#   or three sweeps yet barely moves smooth plate-wide thermal profiles, motivating coarse-grid
#   hierarchy corrections.
#
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Stationary Splittings, Spectral Radius, and Young's Optimal SOR
#
# Decompose $\mathbf{A} = \mathbf{D} - \mathbf{L} - \mathbf{U}$ into its diagonal $\mathbf{D}$,
# strictly lower part $-\mathbf{L}$, and strictly upper part $-\mathbf{U}$. Any linear fixed-point
# splitting $\mathbf{M}\mathbf{x}^{(k+1)} = \mathbf{N}\mathbf{x}^{(k)} + \mathbf{b}$ with
# $\mathbf{A} = \mathbf{M} - \mathbf{N}$ updates iterates via $\mathbf{x}^{(k+1)} = \mathbf{G}\mathbf{x}^{(k)} + \mathbf{c}$,
# so the error $\mathbf{e}^{(k)} = \mathbf{x}^{(k)} - \mathbf{x}^{\ast}$ satisfies
# $\mathbf{e}^{(k)} = \mathbf{G}^k \mathbf{e}^{(0)}$ with iteration matrices
#
# $$
# \mathbf{G}_J = \mathbf{D}^{-1}(\mathbf{L} + \mathbf{U}), \qquad \mathbf{G}_{GS} = (\mathbf{D} - \mathbf{L})^{-1}\mathbf{U}, \qquad \mathbf{G}_{\text{SOR}}(\omega) = (\mathbf{D} - \omega\mathbf{L})^{-1}\bigl[(1 - \omega)\mathbf{D} + \omega\mathbf{U}\bigr] \tag{5.1}
# $$
#
# Iteration (5.1) converges from every $\mathbf{x}^{(0)}$ if and only if its spectral radius
# $\rho(\mathbf{G}) = \max_i \lvert \lambda_i(\mathbf{G}) \rvert < 1$. On the 1D and 2D model
# Poisson grids with spacing $h = 1 / (m + 1)$, $\rho(\mathbf{G} _ J) = \cos(\pi h) \approx 1 - \frac{1}{2}\pi^2 h^2$
# and $\rho(\mathbf{G} _ {GS}) = \rho(\mathbf{G} _ J)^2 \approx 1 - \pi^2 h^2$. By Young's theorem for
# consistently ordered matrices, choosing the optimal over-relaxation factor
#
# $$
# \omega_{\text{opt}} = \frac{2}{1 + \sqrt{1 - \rho(\mathbf{G}_J)^2}} = \frac{2}{1 + \sin(\pi h)}, \qquad \rho\bigl(\mathbf{G}_{\text{SOR}}(\omega_{\text{opt}})\bigr) = \omega_{\text{opt}} - 1 \approx 1 - 2\pi h \tag{5.2}
# $$
#
# lifts the asymptotic decay rate from $\mathcal{O}(h^2)$ to $\mathcal{O}(h)$, halving the exponent
# of iteration growth as the mesh is refined.
#
# ### Krylov Subspaces, Preconditioned CG, GMRES, and BiCGSTAB
#
# Given initial residual $\mathbf{r} _ 0 = \mathbf{b} - \mathbf{A}\mathbf{x} _ 0$, step $k$ of a Krylov
# method searches the affine subspace $\mathbf{x} _ 0 + \mathcal{K} _ k(\mathbf{A}, \mathbf{r} _ 0)$ where
# $\mathcal{K} _ k = \operatorname{span}\{\mathbf{r} _ 0, \mathbf{A}\mathbf{r} _ 0, \dots, \mathbf{A}^{k-1}\mathbf{r} _ 0\}$:
#
# - **Preconditioned Conjugate Gradients (SPD matrices):** Minimises the energy norm
#   $\lVert \mathbf{e} _ k \rVert _ {\mathbf{A}} = (\mathbf{e} _ k^{\mathsf{T}}\mathbf{A}\mathbf{e} _ k)^{1/2}$
#   using a three-term recurrence. With preconditioner $\mathbf{M} \approx \mathbf{A}$ and effective
#   condition number $\kappa = \kappa_2(\mathbf{M}^{-1/2}\mathbf{A}\mathbf{M}^{-1/2})$, Chebyshev
#   polynomial bounds guarantee
#
# $$
# \frac{\lVert \mathbf{e}_k \rVert_{\mathbf{A}}}{\lVert \mathbf{e}_0 \rVert_{\mathbf{A}}} \le 2\left(\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}\right)^k \tag{5.3}
# $$
#
# - **GMRES(m) and BiCGSTAB (nonsymmetric matrices):** GMRES builds an orthonormal basis
#   $\mathbf{V} _ k$ of $\mathcal{K} _ k$ via Arnoldi's modified Gram–Schmidt process
#   ( $\mathbf{A}\mathbf{V} _ k = \mathbf{V} _ {k+1}\tilde{\mathbf{H}} _ k$ ) and minimises the Euclidean
#   residual $\lVert \mathbf{b} - \mathbf{A}\mathbf{x} _ k \rVert_2 = \lVert \beta\mathbf{e} _ 1 - \tilde{\mathbf{H}} _ k\mathbf{y} \rVert_2$,
#   guaranteeing monotone residual decrease at $\mathcal{O}(m N)$ storage per restart cycle of length
#   $m$. BiCGSTAB replaces the growing Arnoldi basis with two matrix-vector products and fixed
#   storage per step, trading monotone decay for constant memory.
#
# ### Two-Grid and Multigrid V-Cycle Defect Correction
#
# On $-\nabla^2 u = f$ with spacing $h$, weighted Jacobi with $\omega = \frac{2}{3}$ (1D) or
# $\omega = \frac{4}{5}$ (2D) damps oscillatory Fourier modes ( $\theta \in [\pi/2, \pi]$ ) strongly in
# $\nu_1 \approx 2$ sweeps, leaving a smooth residual $r_h = f_h - \mathbf{A} _ h u_h$. Restricting
# $r_h$ to spacing $2h$ via full weighting $r_{2h} = \mathcal{I} _ h^{2h} r_h$, solving the coarse
# defect equation $\mathbf{A} _ {2h} e_{2h} = r_{2h}$ recursively, prolongating via linear/bilinear
# interpolation $u_h \leftarrow u_h + \mathcal{I} _ {2h}^h e_{2h}$, and applying $\nu_2$ post-smoothing
# sweeps forms one **V-cycle**:
#
# $$
# W_{\text{V-cycle}}(N) \le C\left(N + \frac{N}{2^d} + \frac{N}{4^d} + \cdots\right) = \frac{C}{1 - 2^{-d}}N = \mathcal{O}(N) \quad \left(\frac{4}{3}C N \text{ in 2D}\right) \tag{5.4}
# $$
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $\mathbf{D}, -\mathbf{L}, -\mathbf{U}$ | Diagonal, strictly lower, and strictly upper parts of $\mathbf{A}$ | Matrix units |
# | $\mathbf{G}, \rho(\mathbf{G})$ | Stationary iteration matrix and its spectral radius $\max \lvert \lambda_i \rvert$ | Dimensionless; converges iff $\rho(\mathbf{G}) < 1$ |
# | $\omega, \omega_{\text{opt}}$ | SOR relaxation parameter and Young's optimal value | Dimensionless, $\omega \in (0, 2)$ for SPD $\mathbf{A}$ |
# | $\mathcal{K} _ k(\mathbf{A}, \mathbf{r} _ 0)$ | Dimension $k$ Krylov subspace generated by $\mathbf{A}$ and $\mathbf{r} _ 0$ | Subspace of $\mathbb{R}^N$ |
# | $\mathcal{I} _ h^{2h}, \mathcal{I} _ {2h}^h$ | Full-weighting restriction and linear/bilinear prolongation operators | Grid transfer maps between $h$ and $2h$ |
# | $k_{\text{plate}}, q, T$ | Plate thermal conductivity, volumetric heat source, and temperature rise | $\text{W/(m K)}, \text{ W/m}^3, \text{ K}$ |
#
# ### Worked Arithmetic Example
#
# Consider a 1D Poisson grid with $m = 30$ interior nodes ( $h = 1 / 31 \approx 0.032258$ ). How many
# sweeps do Jacobi, Gauss–Seidel, and optimal SOR require to reduce the error by $10^{-8}$?
#
# 1. **Spectral radii from equation (5.2):**
#    $\rho_J = \cos(\pi / 31) = 0.994869$, $\rho_{GS} = \rho_J^2 = 0.989764$, and
#    $\omega_{\text{opt}} = 2 / (1 + \sin(\pi / 31)) = 1.816236$, giving
#    $\rho_{\text{SOR}} = \omega_{\text{opt}} - 1 = 0.816236$.
# 2. **Predicted asymptotic sweep counts:** $k \approx \ln(10^{-8}) / \ln\rho$ gives
#    - Jacobi: $-18.4207 / \ln(0.994869) \approx 3581$ sweeps.
#    - Gauss–Seidel: $-18.4207 / \ln(0.989764) \approx 1791$ sweeps (exactly half of Jacobi).
#    - Optimal SOR: $-18.4207 / \ln(0.816236) \approx 91$ sweeps (nearly $40\times$ faster than Jacobi).

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# Preconditioned Conjugate Gradients maintains four vectors ( $\mathbf{x}$, residual $\mathbf{r}$,
# preconditioned residual $\mathbf{z} = \mathbf{M}^{-1}\mathbf{r}$, and $\mathbf{A}$ conjugate search
# direction $\mathbf{p}$ ) using one matrix-vector product $\mathbf{A}\mathbf{p}$ and one
# preconditioner solve per step. Below we write `scratch_pcg` in pure NumPy and verify exact iterate
# equivalence against `iterative.conjugate_gradient` on the 2D five-point Laplacian.

# %%
def scratch_pcg(A: np.ndarray, b: np.ndarray, M_inv=None, tol: float = 1e-10, maxiter: int = 2000) -> tuple[np.ndarray, list[float]]:
    """Pure-NumPy Preconditioned Conjugate Gradients for SPD systems."""
    x = np.zeros_like(b, dtype=float)
    r = b - A @ x
    z = M_inv(r) if M_inv is not None else r.copy()
    p = z.copy()
    rz = float(r @ z)
    nb = float(np.linalg.norm(b)) or 1.0
    residuals = [float(np.linalg.norm(r)) / nb]
    for _ in range(maxiter):
        Ap = A @ p
        alpha = rz / float(p @ Ap)
        x = x + alpha * p
        r = r - alpha * Ap
        rel_res = float(np.linalg.norm(r)) / nb
        residuals.append(rel_res)
        if rel_res < tol:
            break
        z = M_inv(r) if M_inv is not None else r
        rz_new = float(r @ z)
        p = z + (rz_new / rz) * p
        rz = rz_new
    return x, residuals


m_demo = 20
P2_demo = it.poisson2d(m_demo)
b2_demo = R(1).normal(size=m_demo * m_demo)
M_ic_demo = it.ic_preconditioner(P2_demo)

x_pcg_s, res_pcg_s = scratch_pcg(P2_demo, b2_demo, M_inv=M_ic_demo, tol=1e-10)
ref_pcg = it.conjugate_gradient(P2_demo, b2_demo, M=M_ic_demo, tol=1e-10)

assert len(res_pcg_s) - 1 == ref_pcg.iterations
assert np.allclose(x_pcg_s, ref_pcg.x, rtol=1e-13, atol=1e-13)
assert np.allclose(res_pcg_s, ref_pcg.residuals, rtol=1e-13, atol=1e-13)
print(f"2D Poisson (400 DOFs) IC(0)-PCG converged in {ref_pcg.iterations} steps; max |scratch - library| = {np.max(np.abs(x_pcg_s - ref_pcg.x)):.2e}")

# %% [markdown]
# > **Numerical Watch-Outs:**
# > - **Applying CG to nonsymmetric or indefinite matrices:** When $\mathbf{A} \neq \mathbf{A}^{\mathsf{T}}$
# >   or $\mathbf{A}$ has negative eigenvalues, $\mathbf{p}^{\mathsf{T}}\mathbf{A}\mathbf{p}$ can
# >   vanish or change sign, causing division by zero or silent divergence. Switch to GMRES or
# >   BiCGSTAB for nonsymmetric convection–diffusion systems.
# > - **Diagonal preconditioning on constant-diagonal matrices:** On standard constant-coefficient
# >   Poisson grids, $\mathbf{D} = c \mathbf{I}$ is already a scalar multiple of the identity, so
# >   Jacobi preconditioning leaves every eigenvalue ratio unchanged and saves zero iterations.
# > - **Restarted GMRES stagnation and BiCGSTAB recursive-residual drift:** Truncating the
# >   Arnoldi basis too aggressively in `GMRES(m)` discards Krylov directions and stalls, while
# >   large intermediate spikes in BiCGSTAB can cause the recursively updated residual
# >   $\mathbf{r} _ k = \mathbf{s} _ k - \omega_k\mathbf{t} _ k$ to drift from the true residual
# >   $\mathbf{b} - \mathbf{A}\mathbf{x} _ k$. Always verify $\lVert \mathbf{b} - \mathbf{A}\hat{\mathbf{x}} \rVert_2$
# >   after termination on strongly advective systems.
#
# ## 4. Library Workflow and Publication Visuals
#
# ### Stationary Splittings, Preconditioned CG, and Nonsymmetric Convection–Diffusion
#
# We first benchmark Jacobi, Gauss–Seidel, and Young's optimal SOR on the $n = 30$ 1D Poisson
# problem against our hand-calculated spectral radii; then compare unpreconditioned CG,
# Jacobi-preconditioned CG, and `IC(0)` preconditioned CG on a $30 \times 30$ 2D Poisson
# grid ( $900$ unknowns); and finally test full GMRES, restarted $\mathrm{GMRES}(20)$, and BiCGSTAB
# on a 1D convection–diffusion operator $\mathbf{C} = \mathbf{A} _ {\text{diff}} + \mathrm{Pe} _ {\text{half}}(\mathbf{S} _ {+} - \mathbf{S} _ {-})$.

# %%
n1d = 30
A1d = la.poisson1d(n1d)
b1d = np.ones(n1d)
h1d = 1.0 / (n1d + 1)

rho_J = it.spectral_radius(it.iteration_matrix(A1d, "jacobi"))
rho_GS = it.spectral_radius(it.iteration_matrix(A1d, "gauss-seidel"))
w_opt = it.optimal_omega(rho_J)
rho_SOR = it.spectral_radius(it.iteration_matrix(A1d, "sor", w_opt))

res_J = it.jacobi(A1d, b1d, tol=1e-8)
res_GS = it.gauss_seidel(A1d, b1d, tol=1e-8)
res_SOR = it.sor(A1d, b1d, w_opt, tol=1e-8)

assert np.isclose(rho_J, np.cos(np.pi * h1d), rtol=1e-12)
assert np.isclose(rho_GS, rho_J**2, rtol=1e-12)
assert np.isclose(rho_SOR, w_opt - 1.0, rtol=1e-6)
assert res_SOR.iterations < res_GS.iterations / 10

m2d = 30
P2 = it.poisson2d(m2d)
b2 = R(1).normal(size=m2d * m2d)
kappa_P2 = float(np.linalg.cond(P2))
cg_plain = it.conjugate_gradient(P2, b2, tol=1e-8)
cg_jac = it.conjugate_gradient(P2, b2, M=it.jacobi_preconditioner(P2), tol=1e-8)
cg_ic = it.conjugate_gradient(P2, b2, M=it.ic_preconditioner(P2), tol=1e-8)

assert cg_plain.iterations == cg_jac.iterations
assert cg_ic.iterations < 0.45 * cg_plain.iterations

nc = 100
C_adv = la.poisson1d(nc) + 0.2 * (np.eye(nc, k=1) - np.eye(nc, k=-1))
b_adv = np.ones(nc)
gm_full = it.gmres(C_adv, b_adv, restart=nc, tol=1e-10)
gm_20 = it.gmres(C_adv, b_adv, restart=20, tol=1e-10, maxiter=5000)
bicg = it.bicgstab(C_adv, b_adv, tol=1e-10)
assert np.all(np.diff(gm_full.residuals) <= 1e-15)
assert np.linalg.norm(gm_full.x - bicg.x) / np.linalg.norm(gm_full.x) < 1e-8

solver_rows = [
    ("1D Poisson (n=30) Jacobi", rho_J, res_J.iterations, res_J.residuals[-1]),
    ("1D Poisson (n=30) Gauss-Seidel", rho_GS, res_GS.iterations, res_GS.residuals[-1]),
    (f"1D Poisson (n=30) SOR (w={w_opt:.3f})", rho_SOR, res_SOR.iterations, res_SOR.residuals[-1]),
    ("2D Poisson (900 DOFs) CG / Jacobi-PCG", (np.sqrt(kappa_P2) - 1) / (np.sqrt(kappa_P2) + 1), cg_plain.iterations, cg_plain.residuals[-1]),
    ("2D Poisson (900 DOFs) IC(0)-PCG", np.nan, cg_ic.iterations, cg_ic.residuals[-1]),
    ("1D Conv-Diff (Pe=0.2) Full GMRES", np.nan, gm_full.iterations, gm_full.residuals[-1]),
    ("1D Conv-Diff (Pe=0.2) GMRES(20)", np.nan, gm_20.iterations, gm_20.residuals[-1]),
    ("1D Conv-Diff (Pe=0.2) BiCGSTAB", np.nan, bicg.iterations, bicg.residuals[-1]),
]
table(solver_rows, ["Problem and Solver", "Asymptotic factor", "Iterations", "Final rel. residual"], fmt="%.5g")

# %% [markdown]
# #### How to Read the Iterative Solver Benchmark Table
#
# - **Stationary spectral radii match observed counts:** On 1D Poisson, squaring $\rho_J = 0.99487$ to
#   $\rho_{GS} = 0.98976$ cuts sweeps almost in half (`3564` to `1783`), while Young's optimal SOR
#   ( $\rho = 0.81624$ ) finishes in `115` sweeps.
# - **Why `CG` and `Jacobi-PCG` tie at `95` iterations while `IC(0)-PCG` drops to `33`:** Because
#   `poisson2d(30)` has constant diagonal $4$, diagonal scaling leaves all eigenvalue ratios intact;
#   zero-fill Incomplete Cholesky approximates the inverse Laplacian factors and cuts iterations by
#   nearly two-thirds.
# - **Restart penalty on convection–diffusion:** At `Pe = 0.2`, `Full GMRES`
#   converges monotonically in `100` Arnoldi steps, whereas truncating the Krylov basis every 20
#   steps (`GMRES(20)`) requires `269` steps; short-recurrence `BiCGSTAB` converges to the same
#   solution (`rel diff < 1e-9`) in `115` steps (230 matvecs) with fixed memory.

# %%
fig, axes = figure(1, 2)

# Panel (a): Stationary convergence on 1D Poisson vs Krylov PCG on 2D Poisson
axes[0].semilogy(res_J.residuals, "-", color=COLORS["muted"], lw=1.4, label=f"1D Jacobi ({res_J.iterations})")
axes[0].semilogy(res_GS.residuals, "--", color=COLORS["cerulean"], lw=1.5, label=f"1D Gauss-Seidel ({res_GS.iterations})")
axes[0].semilogy(res_SOR.residuals, "-", color=COLORS["cobalt"], lw=1.8, label=f"1D Optimal SOR ({res_SOR.iterations})")
axes[0].semilogy(cg_plain.residuals, "-.", color=COLORS["coral"], lw=1.6, label=f"2D CG, 900 DOFs ({cg_plain.iterations})")
axes[0].semilogy(cg_ic.residuals, "-", color=COLORS["crimson"], lw=1.9, label=f"2D IC(0)-PCG ({cg_ic.iterations})")
axes[0].set_xlabel("Iteration count $k$ (-)")
axes[0].set_ylabel("Relative residual $\\|\\mathbf{r}_k\\|_2 / \\|\\mathbf{b}\\|_2$ (-)")
axes[0].set_xlim(0, 420)
axes[0].set_ylim(1e-9, 2.5)
axes[0].legend(loc="lower right", fontsize=7.3)
panel_label(axes[0], "(a)", "Stationary vs preconditioned CG")

# Panel (b): Monotone GMRES vs restarted GMRES(20) vs erratic short-recurrence BiCGSTAB
axes[1].semilogy(gm_full.residuals, "-", color=COLORS["cobalt"], lw=1.9, label=f"Full GMRES ({gm_full.iterations})")
axes[1].semilogy(gm_20.residuals, "--", color=COLORS["plum"], lw=1.6, label=f"GMRES(20) ({gm_20.iterations})")
axes[1].semilogy(bicg.residuals, "-", color=COLORS["crimson"], lw=1.3, alpha=0.88, label=f"BiCGSTAB ({bicg.iterations})")
axes[1].set_xlabel("Iteration / Arnoldi step $k$ (-)")
axes[1].set_ylabel("Relative residual $\\|\\mathbf{r}_k\\|_2 / \\|\\mathbf{b}\\|_2$ (-)")
axes[1].set_xlim(0, 290)
axes[1].set_ylim(1e-11, 5.0)
axes[1].legend(loc="upper right", fontsize=7.6)
panel_label(axes[1], "(b)", "Nonsymmetric convection-diffusion")

show_figure(fig, "ch05_stationary_and_krylov_convergence")

# %% [markdown]
# **Figure 5.1.** (a) Residual histories comparing Jacobi, Gauss–Seidel, Young's optimal SOR, unpreconditioned CG, and `IC(0)`-preconditioned CG. (b) Restarted GMRES and BiCGSTAB convergence on a nonsymmetric advection–diffusion discretisation.
#
# ### Geometric Multigrid Optimal Complexity and Steady Conduction in a Heated Plate
#
# Next we test `iterative.multigrid` across four nested two-dimensional meshes
# $m \in \{15, 31, 63, 127\}$ (from $225$ up to $16{,}129$ interior unknowns) to verify grid-independent
# V-cycle convergence, and solve $-\nabla^2 T = q(x, y) / k_{\text{plate}}$ for our
# $1\text{ m} \times 1\text{ m}$ aluminium baseplate ( $k_{\text{plate}} = 150\text{ W/(m K)}$,
# $m = 63$, $N = 3{,}969$ unknowns) carrying two square heat sources of $5 \times 10^4\text{ W/m}^3$
# and $8 \times 10^4\text{ W/m}^3$.

# %%
mg_meshes = (15, 31, 63, 127)
mg_histories = {}
mg_rows = []
for m_grid in mg_meshes:
    h_g = 1.0 / (m_grid + 1)
    r_mg = it.multigrid(np.ones((m_grid, m_grid)), h_g, tol=1e-10)
    avg_factor = (r_mg.residuals[-1] / r_mg.residuals[1]) ** (1.0 / max(1, len(r_mg.residuals) - 2))
    mg_histories[m_grid] = r_mg.residuals
    mg_rows.append((m_grid, m_grid * m_grid, r_mg.iterations, avg_factor, r_mg.residuals[-1]))

assert all(row[2] <= 14 for row in mg_rows)
assert max(row[2] for row in mg_rows) - min(row[2] for row in mg_rows) <= 2

m_plate = 63
h_plate = 1.0 / (m_plate + 1)
g_plate = np.arange(1, m_plate + 1) * h_plate
Xp, Yp = np.meshgrid(g_plate, g_plate, indexing="ij")
q_vol = (
    np.where((np.abs(Xp - 0.30) < 0.10) & (np.abs(Yp - 0.60) < 0.10), 5.0e4, 0.0)
    + np.where((np.abs(Xp - 0.70) < 0.08) & (np.abs(Yp - 0.30) < 0.08), 8.0e4, 0.0)
)
k_plate = 150.0  # W / (m K)
plate_sol = it.multigrid(q_vol / k_plate, h_plate, tol=1e-10)
assert plate_sol.converged and plate_sol.iterations <= 16
assert 4.0 < float(plate_sol.x.max()) < 6.0

table(mg_rows, ["Grid m", "Unknowns N = m^2", "V-cycles to 1e-10", "Avg reduction / cycle", "Final rel. residual"], fmt="%.4g")
print(f"\nHeated aluminium plate ({m_plate * m_plate} DOFs): converged in {plate_sol.iterations} V-cycles; peak temperature rise = {plate_sol.x.max():.2f} K")

# %%
fig, axes = figure(1, 2)

# Panel (a): Grid-independent multigrid V-cycle convergence from 225 to 16,129 unknowns
cols_mg = palette(len(mg_meshes))
markers_mg = ("o-", "s--", "^-.", "D:")
for (m_grid, _, n_cyc, _, _), col, mk in zip(mg_rows, cols_mg, markers_mg):
    axes[0].semilogy(
        mg_histories[m_grid],
        mk,
        color=col,
        ms=4.3,
        label=f"$m = {m_grid}$ ($N = {m_grid * m_grid}$, {n_cyc} cycles)",
    )
axes[0].set_xlabel("Multigrid V-cycle index $k$ (-)")
axes[0].set_ylabel("Relative residual $\\|\\mathbf{r}_k\\|_2 / \\|\\mathbf{f}\\|_2$ (-)")
axes[0].set_xlim(0, 14)
axes[0].set_ylim(1e-11, 2.0)
axes[0].legend(loc="upper right", fontsize=7.4)
panel_label(axes[0], "(a)", "Grid-independent V-cycle convergence")

# Panel (b): Steady 2D temperature rise field T - T_0 (K) in the 1 m x 1 m cooled plate
cf = axes[1].contourf(Xp, Yp, plate_sol.x, levels=22, cmap=JOSEY_CMAP)
axes[1].contour(Xp, Yp, plate_sol.x, levels=8, colors=COLORS["ink"], linewidths=0.45, alpha=0.45)
cbar = fig.colorbar(cf, ax=axes[1], pad=0.02, fraction=0.046)
cbar.set_label("Temperature rise $T - T_0$ (K)")
axes[1].set_xlabel("Plate coordinate $x$ (m)")
axes[1].set_ylabel("Plate coordinate $y$ (m)")
axes[1].set_xlim(h_plate, 1.0 - h_plate)
axes[1].set_ylim(h_plate, 1.0 - h_plate)
axes[1].set_aspect("equal", adjustable="box")
panel_label(axes[1], "(b)", "Steady conduction in heated cold plate")

show_figure(fig, "ch05_multigrid_scaling_and_heated_plate")

# %% [markdown]
# **Figure 5.2.** (a) Grid-independent residual contraction of geometric multigrid V-cycles across $15^2$ to $127^2$ interior unknowns. (b) Steady two-dimensional temperature distribution in a dual-source heated plate solved by `iterative.multigrid`.
#
# ### How to Read Figures 5.1 and 5.2
#
# - **Figure 5.1(a) — Stationary splittings versus Preconditioned CG:** On semi-log axes, stationary
#   methods trace straight lines with slopes $\log_{10}\rho(\mathbf{G})$: Jacobi and Gauss–Seidel
#   crawl downward near slope zero, whereas Young's optimal SOR drops steeply to $10^{-8}$ at iteration
#   115. On the 900-unknown 2D Poisson problem, `IC(0)` preconditioned CG (crimson) outpaces
#   unpreconditioned CG (coral dash-dot) nearly three-fold.
# - **Figure 5.1(b) — Nonsymmetric Krylov histories:** Full GMRES (cobalt) decreases monotonically at
#   every step because each iterate minimises $\lVert \mathbf{r} _ k \rVert_2$ over an expanding
#   subspace. Restarted $\mathrm{GMRES}(20)$ (plum dashed) exhibits kinked plateaus every 20 steps
#   where basis truncation discards directional history. BiCGSTAB (crimson) oscillates locally — spikes
#   are normal because it enforces Petrov–Galerkin biorthogonality rather than norm minimisation —
#   before plunging to $10^{-10}$ at step 115.
# - **Figure 5.2(a) — Grid-independent multigrid scaling:** Increasing unknowns $71\times$ from
#   $N = 225$ to $N = 16{,}129$ leaves the V-cycle convergence lines nearly superimposed at a reduction
#   factor of $\approx 0.16$ per cycle (13–14 cycles to $10^{-10}$ ), proving $\mathcal{O}(N)$ total
#   work.
# - **Figure 5.2(b) — Steady temperature distribution in the aluminium cold plate:** Computed on the
#   $63 \times 63$ interior grid via `iterative.multigrid`, the two asymmetric heat modules create
#   distinct thermal plumes peaking at $4.88\text{ K}$ above the cooled $0\text{ K}$ edges, with
#   smooth diffusive coupling between quadrants resolved in 14 V-cycles.
#
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Practical Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical / Algorithmic Cause | Numerical Consequence | Preventive Action / Diagnostic Check |
# | :--- | :--- | :--- | :--- |
# | **SOR instability (omega >= 2)** | Setting over-relaxation parameter outside $(0, 2)$ | $\rho(\mathbf{G} _ {\text{SOR}}) \ge \lvert \omega - 1 \rvert \ge 1$; iterates blow up exponentially | Keep $\omega \in [1, 2)$ and estimate $\rho_J$ coarsely before applying Young's formula (5.2) |
# | **IC(0) pivot breakdown** | Applying zero-fill Incomplete Cholesky to general SPD matrices that are not M-matrices | Dropped off-diagonal fill subtracts too much from a diagonal pivot ( $L_{kk}^2 \le 0$ ) | Add a small diagonal shift $\mathbf{A} + \alpha \operatorname{diag}(\mathbf{A})$ or use modified IC / algebraic multigrid |
# | **BiCGSTAB shadow-residual breakdown** | $\hat{\mathbf{r}} _ 0^{\mathsf{T}}\mathbf{r} _ k \approx 0$ or $\omega_k \approx 0$ on strongly skew-symmetric advection | Iteration terminates early with `message="breakdown"` or stagnates | Switch to preconditioned $\mathrm{GMRES}(m)$ with larger restart window $m$ or BiCGSTAB( $\ell$ ) |
# | **Constant-coefficient geometric MG on jumping media** | Using uniform Laplacian coarse operators when conductivity $k(\mathbf{x})$ jumps $100\times$ across material interfaces | Coarse correction violates flux continuity $k_{-} \partial_n T_{-} = k_{+} \partial_n T_{+}$, leaving $\mathcal{O}(1)$ error | Use Galerkin coarse operators $\mathbf{A} _ {2h} = \mathcal{I} _ h^{2h}\mathbf{A} _ h\mathcal{I} _ {2h}^h$ or Algebraic Multigrid (AMG) |
#
# ### Key Takeaways
#
# - **Spectral radius governs stationary solvers:** Jacobi and Gauss–Seidel require $\mathcal{O}(h^{-2})$
#   sweeps on second-order elliptic PDEs; Young's optimal SOR improves this to $\mathcal{O}(h^{-1})$
#   but requires tuning $\omega_{\text{opt}}$.
# - **CG turns condition number into its square root automatically:** Without user-tuned relaxation parameters,
#   CG matches optimal SOR's $\mathcal{O}(h^{-1})$ scaling on 2D Poisson, and $\mathrm{IC}(0)$
#   preconditioning compresses the spectrum further.
# - **Multigrid achieves textbook O(N) optimality:** Pairing local high-frequency
#   smoothing with coarse-grid smooth-error elimination delivers grid-independent convergence rates.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: If you refine a 2D Poisson mesh by halving h (quadrupling the number of unknowns N), by what factors do the iteration counts of Gauss-Seidel, unpreconditioned CG, and geometric multigrid change?</strong></summary>
#
# Halving $h$ quadruples $1 / h^2$: Gauss–Seidel's spectral radius satisfies $1 - \rho_{GS} \propto h^2$,
# so its iteration count **quadruples** ( $4\times$ more iterations, $16\times$ more total work). For
# unpreconditioned CG, $\kappa(\mathbf{A}) \propto h^{-2}$ so $\sqrt{\kappa} \propto h^{-1}$ and the
# iteration count **doubles** ( $2\times$ more iterations, $8\times$ more work). For geometric
# multigrid, the V-cycle reduction factor is independent of $h$, so the cycle count stays **constant**
# ( $1\times$ cycles, $4\times$ work — strictly proportional to $N$ ).
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: Why does weighted Jacobi with weight 2/3 in 1D (or 4/5 in 2D) work better as a multigrid smoother than pure Jacobi with weight 1?</strong></summary>
#
# Pure Jacobi ( $\omega = 1$ ) maps the highest-frequency Nyquist grid mode $\theta = \pi$ to eigenvalue
# $\lambda(\pi) = \cos(\pi) = -1$: it flips the sign of the most oscillatory checkerboard error at
# every sweep without damping its amplitude at all. Under-relaxing with $\omega = 2/3$ in 1D shifts
# eigenvalues on the entire oscillatory half-spectrum $\theta \in [\pi/2, \pi]$ inside $[-1/3, +1/3]$,
# damping every high-frequency component by at least a factor of $3$ per sweep so restriction onto the
# $2h$ grid suffers minimal aliasing.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: Why does full GMRES guarantee a non-increasing residual norm at every step, whereas BiCGSTAB's residual norm often spikes upward before converging?</strong></summary>
#
# At step $k$, full GMRES solves a least-squares problem that explicitly minimises
# $\lVert \mathbf{b} - \mathbf{A}\mathbf{x} \rVert_2$ over $\mathbf{x} _ 0 + \mathcal{K} _ k$; because
# $\mathcal{K} _ k \subseteq \mathcal{K} _ {k+1}$, the minimum over a larger nested space can never exceed
# the previous minimum. BiCGSTAB avoids storing the full orthonormal basis $\mathbf{V} _ k$ by enforcing
# short-recurrence biorthogonality against a shadow vector $\hat{\mathbf{r}} _ 0$ combined with a local
# 1D minimal-residual step, which loses global norm monotonicity in exchange for $\mathcal{O}(N)$
# fixed memory.
# </details>
#
# ## 6. Exercises and References
#
# Complete worked solutions with verification assertions and diagnostic plots are available in
# [Worked Solutions](../solutions/05_solutions.ipynb).
#
# 1. **[Verify] 2D Poisson SOR relaxation sensitivity and asymptotic grid scaling:**
#    On the 2D five-point Poisson matrix `iterative.poisson2d(m)` with $\mathbf{b} = \mathbf{1}$ and
#    stopping tolerance `tol = 1e-6`, measure `iterative.sor` iteration counts at fixed
#    $\omega \in \{1.0, 1.5, 1.8, 1.9\}$ alongside Young's optimal
#    $\omega_{\text{opt}} = 2 / (1 + \sqrt{1 - \cos^2(\pi h)})$ across grids $m \in \{7, 15, 31\}$
#    ( $h = 1 / (m + 1)$ ). Confirm quantitatively that doubling $m + 1$ roughly quadruples Gauss–Seidel
#    ( $\omega = 1.0$ ) iterations while only doubling optimal-SOR iterations, and explain why no single
#    fixed $\omega$ remains optimal across meshes.
# 2. **[Diagnose] Heterogeneous composite conductivity jump (100x contrast) under CG, IC(0)-PCG, and constant-coefficient multigrid:**
#    Assemble the conservative finite-volume 2D steady conduction matrix $-\nabla \cdot (k(x)\nabla T) = 1$
#    on an $m = 31$ interior grid where thermal conductivity jumps from $k = 1$ for $x < 0.5$ to
#    $k = 100$ for $x \ge 0.5$. Compare matrix condition number, unpreconditioned CG iterations, and
#    `ic_preconditioner` CG iterations (`tol = 1e-8`). Then pass the right-hand side directly to
#    `iterative.multigrid` (whose internal stencil assumes constant $k = 1$ ) and evaluate the relative
#    residual $\lVert \mathbf{A} _ {\text{comp}}\mathbf{u} _ {\text{mg}} - \mathbf{b} \rVert_2 / \lVert \mathbf{b} \rVert_2$,
#    explaining why constant-coefficient geometric multigrid fails on jumping coefficients and how
#    operator-dependent or algebraic multigrid fixes it.
# 3. **[Extend] Two-grid defect-correction cycle from scratch in 1D:**
#    Implement a standalone pure-NumPy function `two_grid_1d(u, f, n, sweeps=3, weight=2/3)` for the
#    1D Poisson equation $-u'' = f$ on $n = 2^k - 1$ interior nodes using weighted-Jacobi smoothing,
#    full-weighting restriction $\frac{1}{4}[1, 2, 1]$, an exact coarse solve at spacing $2h$, and
#    linear prolongation. Verify on seeded random right-hand sides across $n \in \{31, 63, 127\}$
#    that the asymptotic error-reduction factor per cycle stays below $0.05$ independently of $n$.
#
# ### References
#
# - Briggs, W. L., Henson, V. E., & McCormick, S. F. (2000). *A Multigrid Tutorial* (2nd ed., Chs. 1–3).
#   SIAM.
# - Hestenes, M. R., & Stiefel, E. (1952). Methods of conjugate gradients for solving linear systems.
#   *Journal of Research of the National Bureau of Standards*, 49(6), 409–436.
# - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed., Chs. 4, 6, 7, and 10).
#   SIAM.
# - Saad, Y., & Schultz, M. H. (1986). GMRES: A generalized minimal residual algorithm for solving
#   nonsymmetric linear systems. *SIAM Journal on Scientific and Statistical Computing*, 7(3), 856–869.
# - van der Vorst, H. A. (1992). Bi-CGSTAB: A fast and smoothly converging variant of Bi-CG for the
#   solution of nonsymmetric linear systems. *SIAM Journal on Scientific and Statistical Computing*,
#   13(2), 631–644.
