# %% [markdown]
# # 16 · Elliptic PDEs and the Finite Element Method
#
# When transient thermal, diffusive, or elastic waves die out, the equilibrium state satisfies an
# **elliptic** boundary-value problem such as Laplace's or Poisson's equation ( $-\nabla^2 u = f$ )
# or the fourth-order Euler-Bernoulli beam equation ( $(EI w'')'' = q$ ). Every interior point in an
# elliptic domain depends simultaneously on every boundary datum. Finite differences discretise the
# strong differential operator directly on Cartesian grids, where geometric multigrid solves the
# resulting sparse equations in optimal $O(N_{\text{dof}})$ work. Engineering components, however,
# rarely fit rectangles: drive shafts carry keyways, structures join beams at arbitrary angles, and
# flux boundary conditions act across curved surfaces. The **finite element method (FEM)** replaces
# the strong PDE by an integral weak form over unstructured element meshes, lowering derivative
# continuity requirements, incorporating flux boundary conditions naturally, and guaranteeing best
# approximation in the physical energy norm.
#
# **Prerequisites:** Direct and iterative sparse solvers including multigrid (Chapters 04 and 05),
# symmetric generalised eigenproblems (Chapter 06), Gauss quadrature (Chapter 10), and 1D BVPs
# (Chapter 14).
#
# **Estimated time:** 90 min.

# %%
from engnumeric import fem, pde

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Solve 2D Laplace and Poisson equations on structured grids** and verify why geometric
#    multigrid V-cycles achieve grid-independent $O(1)$ iteration counts whereas optimal successive
#    over-relaxation (SOR) requires $O(n)$ sweeps as mesh spacing $h = 1 / (n + 1)$ shrinks.
# 2. **Derive the 1D Galerkin weak form** via integration by parts, assemble linear ( $P_1$ ) and
#    quadratic ( $P_2$ ) Lagrange elements by Gauss quadrature, and verify $O(h^{p+1})$ convergence
#    in $L_2$, $O(h^p)$ convergence in the $H^1$ energy seminorm, and 1D nodal superconvergence.
# 3. **Formulate** $C^1$ Hermite cubic Euler-Bernoulli beam elements carrying nodal deflection and
#    rotation degrees of freedom, verifying exact polynomial-load nodal deflections and fourth-order
#    vibration frequency convergence from consistent mass matrices.
# 4. **Assemble 2D linear triangular elements** ( $P_1$ ) element by element, verify Irons' linear
#    patch test to machine rounding, and compute Saint-Venant Prandtl torsional rigidity of
#    prismatic shafts.
#
# ### Engineering Context
#
# - **2D steady heat conduction in electronics plates:** Determining steady thermal gradients across
#   a heat spreader with prescribed edge temperatures reduces to Laplace's equation, serving as a
#   strict Tier-1 benchmark for iterative elliptic solvers.
# - **Cantilever structural deflection and modal resonance:** Machine shafts, turbine blades, and
#   heat-sink pin fins bend as fourth-order beams whose natural frequencies must clear external
#   fan or motor excitation margins.
# - **Saint-Venant torsion of non-circular shafts:** Circular shafts twist without warping, so
#   polar moment of inertia sets their torsional stiffness. Square, rectangular, I-section, and
#   keyway-notched shafts warp axially; their true torsional constant $J$ is governed by Poisson's
#   equation for Prandtl's stress function over the 2D cross-section.
#
# ## 2. Physical Principles and Mathematical Formulation
#
# ### 2D Laplace and Poisson Equations on Structured Grids
#
# On the unit square $\Omega = (0, 1)^2$ with $n \times n$ interior nodes spaced by
# $h = 1 / (n + 1)$, the five-point central-difference stencil approximates $-\nabla^2 u = f(x, y)$
# to $O(h^2)$ accuracy:
#
# $$
# \frac{4 u_{i,j} - u_{i-1,j} - u_{i+1,j} - u_{i,j-1} - u_{i,j+1}}{h^2} = f_{i,j}, \qquad 1 \le i, j \le n \tag{16.1}
# $$
#
# Known Dirichlet values on the four boundary edges shift to the right-hand side. For the benchmark
# Laplace problem ( $f \equiv 0$ ) with sinusoidal top heating $u(x, 1) = \sin(\pi x)$ and $u = 0$ on
# the remaining three edges, separation of variables yields the exact analytical solution
# $u_{\text{exact}}(x, y) = \sin(\pi x)\sinh(\pi y) / \sinh\pi$. Stationary relaxation damps
# oscillatory grid errors quickly but stalls on smooth modes: even with Young's optimal relaxation
# factor $\omega_{\text{opt}} = 2 / (1 + \sin(\pi h))$, SOR requires $O(1 / h) = O(n)$ sweeps,
# whereas geometric multigrid restricts smooth residuals onto coarser grids $2h, 4h, \dots$ and
# converges in a constant dozen V-cycles regardless of $n$.
#
# ### The 1D Galerkin Weak Form and Lagrange Finite Elements
#
# Consider the self-adjoint 1D reaction-diffusion BVP on $[a, b]$:
#
# $$
# -\frac{d}{dx}\left(k(x)\frac{du}{dx}\right) + c(x) u(x) = f(x), \qquad x \in (a, b) \tag{16.2}
# $$
#
# Multiplying equation (16.2) by any smooth test function $v(x)$ that vanishes at Dirichlet
# endpoints and integrating by parts over $[a, b]$ transfers one derivative from $u$ onto $v$:
#
# $$
# \int_a^b \left(k(x) u'(x) v'(x) + c(x) u(x) v(x)\right) dx - \Bigl[k(x) u'(x) v(x)\Bigr]_a^b = \int_a^b f(x) v(x) dx \tag{16.3}
# $$
#
# Equation (16.3) offers two structural advantages over finite differences: (1) only first
# derivatives appear, so continuous piecewise polynomials ( $H^1$ ) are admissible without needing
# continuous second derivatives; and (2) boundary fluxes $k u'$ appear explicitly in the boundary
# bracket ( **natural** Neumann and Robin conditions), whereas fixed values $u = g$ restrict the
# trial space ( **essential** Dirichlet conditions).
#
# Partitioning $[a, b]$ into $n_e$ elements $[x_e, x_{e+1}]$ of Jacobian half-length
# $J_e = (x_{e+1} - x_e) / 2$ mapped to $\xi \in [-1, 1]$ and expanding
# $u_h(x) = \sum_{j=1}^N U_j \phi_j(x)$ in degree $p$ Lagrange basis functions ( $p = 1$ linear hat
# functions; $p = 2$ quadratic three-node elements) reduces (16.3) to the SPD linear system
# $\mathbf{K}\mathbf{U} = \mathbf{F}$ assembled by summing small $(p + 1) \times (p + 1)$ element
# matrices via Gauss quadrature. Measuring accuracy in the $L_2$ norm and $H^1$ energy seminorm,
#
# $$
# \lVert u - u_h \rVert_{L_2} = \left(\int_a^b (u - u_h)^2 dx\right)^{1/2} = O(h^{p+1}), \qquad \lvert u - u_h \rvert_{H^1} = \left(\int_a^b (u' - u_h')^2 dx\right)^{1/2} = O(h^p) \tag{16.4}
# $$
#
# linear elements achieve $O(h^2)$ in $L_2$ and $O(h)$ in $H^1$, while quadratic elements achieve
# $O(h^3)$ in $L_2$ and $O(h^2)$ in $H^1$.
#
# ### Hermite Cubic Euler-Bernoulli Beams and 2D Linear Triangles
#
# Multiplying the fourth-order beam equation $(EI w'')'' = q(x)$ by a test deflection $v(x)$ and
# integrating by parts twice produces $\int EI w'' v'' dx = \int q v dx$, which demands continuous
# slopes $w' \in C^0$ ( $w \in H^2$ ). Each two-node beam element of length $L_e$ therefore carries
# **four** degrees of freedom $[w_i, \theta_i, w_{i+1}, \theta_{i+1}]^{\mathsf{T}}$ (with
# $\theta = w'$ ) interpolated by Hermite cubics, yielding the exact element stiffness and consistent
# mass matrices:
#
# $$
# \mathbf{k}_e = \frac{EI}{L_e^3}\begin{bmatrix} 12 & 6 L_e & -12 & 6 L_e \\ 6 L_e & 4 L_e^2 & -6 L_e & 2 L_e^2 \\ -12 & -6 L_e & 12 & -6 L_e \\ 6 L_e & 2 L_e^2 & -6 L_e & 4 L_e^2 \end{bmatrix}, \qquad \mathbf{m}_e = \frac{\rho A L_e}{420}\begin{bmatrix} 156 & 22 L_e & 54 & -13 L_e \\ 22 L_e & 4 L_e^2 & 13 L_e & -3 L_e^2 \\ 54 & 13 L_e & 156 & -22 L_e \\ -13 L_e & -3 L_e^2 & -22 L_e & 4 L_e^2 \end{bmatrix} \tag{16.5}
# $$
#
# In two dimensions, a linear triangle $T_e$ with vertices $(x_1, y_1), (x_2, y_2), (x_3, y_3)$
# represents $u_h(x, y) = \alpha_0 + \alpha_1 x + \alpha_2 y = \sum_{a=1}^3 U_a N_a(x, y)$. Inverting
# the $3 \times 3$ vertex geometry matrix $\mathbf{M} _e = [\mathbf{1}, \mathbf{x} _e, \mathbf{y} _e]$
# yields the $2 \times 3$ constant-gradient matrix $\mathbf{B} _e = [\nabla N_1, \nabla N_2, \nabla N_3]$
# from rows $1$ and $2$ of $\mathbf{M}_e^{-1}$, triangle area
# $\lvert T_e \rvert = \frac{1}{2}\lvert \det \mathbf{M} _e \rvert$, and element stiffness
# $\mathbf{K} _e = \kappa \lvert T_e \rvert \mathbf{B} _e^{\mathsf{T}}\mathbf{B} _e$.
#
# For **Saint-Venant torsion** of a prismatic shaft of shear modulus $G$ twisted by angle
# $\vartheta$ per unit length, normalized Prandtl stress function $\phi(x, y)$ (scaled by
# $G\vartheta$ ) satisfies Poisson's equation with homogeneous boundary data:
#
# $$
# -\nabla^2 \phi = 2 \quad \text{in } \Omega, \qquad \phi = 0 \quad \text{on } \partial\Omega, \qquad J = 2 \iint_\Omega \phi(x, y) dx dy, \qquad T_{\text{torque}} = G \vartheta J \tag{16.6}
# $$
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $u_h(x), \phi_j(x), p$ | Galerkin finite-element approximation, Lagrange basis, and polynomial degree | Solution units; $p \in \{1, 2\}$ |
# | $\lVert e \rVert_{L_2}, \lvert e \rvert_{H^1}$ | Integrated $L_2$ displacement/temperature error and $H^1$ gradient energy seminorm | Solution units; units / $\text{m}$ |
# | $EI, \rho A, w(x), \theta(x)$ | Beam flexural rigidity, mass per unit length, transverse deflection, and slope $w'$ | $\text{N m}^2$, $\text{kg/m}$, $\text{m}$, $\text{rad}$ |
# | $\mathbf{B} _e, \lvert T_e \rvert$ | $2 \times 3$ linear-triangle shape-function gradient matrix and triangle area | $\text{m}^{-1}$, $\text{m}^2$ |
# | $\phi(x, y), J, G, \vartheta$ | Unit-twist Prandtl stress function, torsional constant, shear modulus, twist rate | $\text{m}^2$, $\text{m}^4$, $\text{Pa}$, $\text{rad/m}$ |
#
# ### Worked Arithmetic Example
#
# Let us verify by hand the $3 \times 3$ element stiffness matrix $\mathbf{K}_e$ (with $\kappa = 1$ )
# of the reference right triangle $T_e$ having vertices $(0, 0)$, $(1, 0)$, and $(0, 1)$:
#
# 1. **Area and barycentric shape functions:**
#    $\det \mathbf{M}_e = 1 \cdot 1 - 0 = 1$, so $\lvert T_e \rvert = 1 / 2$. By inspection,
#    $N_1(x, y) = 1 - x - y$, $N_2(x, y) = x$, and $N_3(x, y) = y$.
# 2. **Constant gradient matrix:**
#    Collecting $\nabla N_a$ as columns gives
#    $\mathbf{B}_e = \begin{bmatrix} -1 & 1 & 0 \\ -1 & 0 & 1 \end{bmatrix}$.
# 3. **Element stiffness matrix:**
#    Multiplying $\mathbf{K} _e = \lvert T_e \rvert \mathbf{B} _e^{\mathsf{T}}\mathbf{B} _e$ gives
#    $\mathbf{K}_e = \frac{1}{2}\begin{bmatrix} 2 & -1 & -1 \\ -1 & 1 & 0 \\ -1 & 0 & 1 \end{bmatrix}$.
#    Notice that $\mathbf{K}_e$ is symmetric positive semi-definite and every row sums to
#    $2 - 1 - 1 = 0$, confirming that a constant temperature field has zero thermal gradient energy.

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# Below we implement 2D $P_1$ triangle stiffness assembly and **Irons' linear patch test** in pure
# NumPy: on any valid finite-element mesh, when $-\nabla^2 u = 0$ and the exact linear field
# $u_{\text{lin}}(x, y) = 1 + 2x - 3y$ is imposed on the boundary nodes, the interior finite-element
# solution must reproduce $u_{\text{lin}}$ to machine precision at every interior node.

# %%
def scratch_p1_element_stiffness(xy_tri: np.ndarray, kappa: float = 1.0) -> tuple[np.ndarray, float]:
    """Compute 3x3 linear-triangle stiffness matrix and area from vertex coordinates (3, 2)."""
    M_geo = np.column_stack([np.ones(3), xy_tri])
    area = 0.5 * abs(float(np.linalg.det(M_geo)))
    B_grad = np.linalg.inv(M_geo)[1:, :]
    return kappa * area * (B_grad.T @ B_grad), area


def scratch_p1_laplace(points: np.ndarray, triangles: np.ndarray, g_bnd_fn, bnd_idx: np.ndarray) -> np.ndarray:
    """Pure-NumPy 2D P1 Galerkin Laplace solver (-div grad u = 0) with Dirichlet elimination."""
    n_pts = len(points)
    K_glob = np.zeros((n_pts, n_pts), dtype=float)
    for tri in triangles:
        Ke, _ = scratch_p1_element_stiffness(points[list(tri)])
        K_glob[np.ix_(tri, tri)] += Ke
    u_sol = np.zeros(n_pts, dtype=float)
    u_sol[bnd_idx] = g_bnd_fn(points[bnd_idx, 0], points[bnd_idx, 1])
    free_idx = np.setdiff1d(np.arange(n_pts), bnd_idx)
    rhs_free = -K_glob[np.ix_(free_idx, bnd_idx)] @ u_sol[bnd_idx]
    u_sol[free_idx] = np.linalg.solve(K_glob[np.ix_(free_idx, free_idx)], rhs_free)
    return u_sol


Ke_ref, area_ref = scratch_p1_element_stiffness(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
Ke_hand = 0.5 * np.array([[2.0, -1.0, -1.0], [-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]])

pts_p, tris_p = fem.unit_square_mesh(8)
bnd_p = np.where(
    np.isclose(pts_p[:, 0], 0.0) | np.isclose(pts_p[:, 0], 1.0) | np.isclose(pts_p[:, 1], 0.0) | np.isclose(pts_p[:, 1], 1.0)
)[0]
u_lin_fn = lambda x, y: 1.0 + 2.0 * x - 3.0 * y  # noqa: E731

u_patch_scratch = scratch_p1_laplace(pts_p, tris_p, u_lin_fn, bnd_p)
u_patch_lib = fem.poisson_p1(pts_p, tris_p, lambda x, y: 0.0 * x, u_lin_fn, bnd_p)["u"]
u_patch_exact = u_lin_fn(pts_p[:, 0], pts_p[:, 1])

assert np.allclose(Ke_ref, Ke_hand, atol=1e-15)
assert np.max(np.abs(Ke_ref.sum(axis=1))) < 1e-15
assert np.max(np.abs(u_patch_scratch - u_patch_exact)) < 1e-13
assert np.allclose(u_patch_scratch, u_patch_lib, atol=1e-12)
print(
    f"Reference triangle row-sum residual: {np.max(np.abs(Ke_ref.sum(axis=1))):.2e}.\n"
    f"2D P1 linear patch-test error (128 triangles): scratch = {np.max(np.abs(u_patch_scratch - u_patch_exact)):.2e}, "
    f"fem.poisson_p1 = {np.max(np.abs(u_patch_lib - u_patch_exact)):.2e}."
)

# %% [markdown]
# > **Numerical Watch-Outs:**
# > - **Always run the linear patch test on new finite-element code:**
# >   Subtle bugs in Jacobian determinants, local-to-global connectivity, or quadrature weights
# >   often produce plausible-looking contour plots while failing to reproduce $1 + 2x - 3y$
# >   exactly. Passing the patch test to $10^{-13}$ is the necessary consistency check for $P_1$
# >   elements.
# > - **Variational stiffness bounds and monotonic convergence direction:**
# >   Conforming Galerkin subspaces $V_h \subset V$ restrict allowed deformations, making the
# >   discrete model slightly *stiffer* than the continuum. Consequently, displacement/stress-function
# >   integrals such as torsional constant $J_h$ converge monotonically **from below**
# >   ( $J_h < J_{\text{exact}}$ ), whereas consistent-mass natural frequencies $\omega_h$ satisfy
# >   the Rayleigh-Ritz principle and converge monotonically **from above**
# >   ( $\omega_h > \omega_{\text{exact}}$ ).
# > - **Symmetric Dirichlet elimination preserves SPD solvers:**
# >   Zeroing a Dirichlet row of $\mathbf{K}$ without subtracting the corresponding column times
# >   $u_{\text{bnd}}$ from $\mathbf{F}$ and zeroing that column destroys matrix symmetry, causing
# >   preconditioned conjugate gradients (`fem.poisson_p1`) or Cholesky factorisation to fail.
#
# ## 4. Library Workflow and Publication Visuals
#
# ### 2D Laplace Multigrid Scaling, 1D Lagrange Elements, and Hermite Beams
#
# We first benchmark `pde.laplace_2d` (multigrid V-cycles versus optimal SOR sweeps) across
# $n \in \{7, 15, 31, 63\}$ interior points per side against the exact separable plate temperature
# $\sin(\pi x)\sinh(\pi y) / \sinh\pi$. Next, we measure $L_2$, $H^1$, and nodal convergence of
# `fem.solve_1d` on $-u'' = \pi^2\sin(\pi x)$ for $P_1$ and $P_2$ elements across
# $n_e \in \{4, 8, 16, 32\}$, and verify Hermite cubic cantilever deflection (`fem.beam`) and
# vibration frequencies (`fem.beam_modes`).

# %%
bc_lap = lambda x, y: np.where(np.isclose(y, 1.0), np.sin(np.pi * x), 0.0)  # noqa: E731
lap_ns = [7, 15, 31, 63]
mg_iters, sor_iters, lap_errs = [], [], []
for n_int in lap_ns:
    res_mg = pde.laplace_2d(bc_lap, n_int, method="multigrid", tol=1e-10)
    res_sor = pde.laplace_2d(bc_lap, n_int, method="sor", tol=1e-10)
    gx = res_mg["x"]
    Xg, Yg = np.meshgrid(gx, gx, indexing="ij")
    u_ex_lap = np.sin(np.pi * Xg) * np.sinh(np.pi * Yg) / np.sinh(np.pi)
    mg_iters.append(res_mg["iterations"])
    sor_iters.append(res_sor["iterations"])
    lap_errs.append(float(np.max(np.abs(res_mg["u"] - u_ex_lap))))

assert max(mg_iters) <= 13
assert sor_iters[-1] > 18 * mg_iters[-1]

# 1D Lagrange P1 and P2 convergence in L2, H1, and nodal max norm
ex_1d = lambda x: np.sin(np.pi * x)  # noqa: E731
dex_1d = lambda x: np.pi * np.cos(np.pi * x)  # noqa: E731
nes_1d = [4, 8, 16, 32]
fem1d_rows = []
err_1d_store = {1: {"L2": [], "H1": []}, 2: {"L2": [], "H1": []}}
for p_ord in (1, 2):
    for ne_v in nes_1d:
        v_nodes = np.linspace(0.0, 1.0, ne_v + 1)
        X_all, U_all = fem.solve_1d(v_nodes, f=lambda x: (np.pi**2) * np.sin(np.pi * x), order=p_ord)
        er = fem.errors_1d(v_nodes, X_all, U_all, ex_1d, dex_1d, order=p_ord)
        nodal_e = float(np.max(np.abs(U_all - ex_1d(X_all))))
        err_1d_store[p_ord]["L2"].append(er["L2"])
        err_1d_store[p_ord]["H1"].append(er["H1"])
        fem1d_rows.append((p_ord, ne_v, er["L2"], er["H1"], nodal_e))

rate_p1_l2 = np.log2(err_1d_store[1]["L2"][-2] / err_1d_store[1]["L2"][-1])
rate_p1_h1 = np.log2(err_1d_store[1]["H1"][-2] / err_1d_store[1]["H1"][-1])
rate_p2_l2 = np.log2(err_1d_store[2]["L2"][-2] / err_1d_store[2]["L2"][-1])
rate_p2_h1 = np.log2(err_1d_store[2]["H1"][-2] / err_1d_store[2]["H1"][-1])

assert 1.98 < rate_p1_l2 < 2.02 and 0.98 < rate_p1_h1 < 1.02
assert 2.98 < rate_p2_l2 < 3.02 and 1.98 < rate_p2_h1 < 2.02

# Hermite cubic cantilever beam deflection and natural frequencies
EI_b, L_b, rhoA_b, q_load = 2.0e4, 3.0, 20.0, -1000.0
beam_stat = fem.beam(np.linspace(0.0, L_b, 4), EI_b, q=lambda x: q_load + 0.0 * x, supports={0: "clamped"})
w_tip_exact = q_load * L_b**4 / (8.0 * EI_b)
beam_vib = fem.beam_modes(np.linspace(0.0, L_b, 21), EI_b, rhoA_b, {0: "clamped"}, n_modes=3)
exact_freqs = (np.array([1.87510407, 4.69409113, 7.85475744]) ** 2) / (2.0 * np.pi * L_b**2) * np.sqrt(EI_b / rhoA_b)

assert np.isclose(beam_stat["w"][-1], w_tip_exact, rtol=1e-12)
assert np.max(np.abs(beam_vib["frequency_hz"] - exact_freqs) / exact_freqs) < 2e-4

table(
    fem1d_rows,
    ["Order p", "Elements ne", "L2 error", "H1 seminorm error", "Max nodal error"],
    fmt="%.3e",
)
print(
    f"\nObserved 1D FEM rates (ne=16->32): P1 L2={rate_p1_l2:.2f}, H1={rate_p1_h1:.2f}; "
    f"P2 L2={rate_p2_l2:.2f}, H1={rate_p2_h1:.2f}.\n"
    f"3-element Hermite cantilever tip deflection: {beam_stat['w'][-1]*1e3:.4f} mm (exact {w_tip_exact*1e3:.4f} mm).\n"
    f"20-element cantilever modes (Hz): {np.round(beam_vib['frequency_hz'], 4)} vs exact {np.round(exact_freqs, 4)}."
)

# %% [markdown]
# #### How to Read the 1D Finite-Element Convergence Table
#
# - **Asymptotic polynomial rates:** Doubling `Elements ne` divides `P1` errors by $4$ in `L2` and
#   $2$ in `H1`, and divides `P2` errors by $8$ in `L2` and $4$ in `H1`, confirming equation (16.4)
#   to three significant digits.
# - **1D nodal superconvergence** (`Max nodal error` $\ll$ `L2 error`): For $P_1$ elements at
#   `ne = 32`, the integrated `L2 error` is `5.57e-4` (limited by straight-line chord sag between
#   nodes), yet `Max nodal error` is `4.31e-10` (three-point Gauss load-quadrature precision).
#   Because the exact 1D Green's function of $-u''$ is piecewise linear with its kink at node $x_i$,
#   it belongs to the $P_1$ test space identically, making nodal values exact whenever $\int f \phi_i dx$
#   is integrated exactly.

# %%
fig, axes = figure(1, 2)

# Panel (a): Multigrid O(1) V-cycles vs Optimal SOR O(n) iteration scaling on 2D Laplace
axes[0].plot(lap_ns, sor_iters, "s-", color=COLORS["crimson"], lw=1.8, label="Optimal SOR sweeps ($O(n)$)")
axes[0].plot(lap_ns, mg_iters, "o-", color=COLORS["cobalt"], lw=1.9, label="Multigrid V-cycles ($O(1)$)")
axes[0].set_xlabel("Interior grid points per side $n$")
axes[0].set_ylabel("Iterations to residual $< 10^{-10}$")
axes[0].set_xlim(3, 67)
axes[0].set_ylim(0, 265)
axes[0].legend(loc="upper left", fontsize=7.6)
panel_label(axes[0], "(a)", "2D Laplace: Multigrid vs optimal SOR")

# Panel (b): Log-log 1D FEM L2 and H1 convergence for P1 and P2 Lagrange elements
hs_1d = 1.0 / np.array(nes_1d, dtype=float)
axes[1].loglog(hs_1d, err_1d_store[1]["H1"], "s--", color=COLORS["cerulean"], label="$P_1$ energy $|e|_{H^1}$")
axes[1].loglog(hs_1d, err_1d_store[1]["L2"], "o-", color=COLORS["cobalt"], label="$P_1$ value $\\|e\\|_{L_2}$")
axes[1].loglog(hs_1d, err_1d_store[2]["H1"], "^--", color=COLORS["coral"], label="$P_2$ energy $|e|_{H^1}$")
axes[1].loglog(hs_1d, err_1d_store[2]["L2"], "D-", color=COLORS["crimson"], label="$P_2$ value $\\|e\\|_{L_2}$")
slope_triangle(axes[1], 0.055, 0.17, 1.0, width_decades=0.33, label="$O(h)$", above=True, color=COLORS["cerulean"])
slope_triangle(axes[1], 0.055, 2.0e-3, 2.0, width_decades=0.33, label="$O(h^2)$", above=True, color=COLORS["cobalt"])
slope_triangle(axes[1], 0.055, 1.5e-5, 3.0, width_decades=0.33, label="$O(h^3)$", above=False, color=COLORS["crimson"])
axes[1].xaxis.set_minor_formatter(plt.NullFormatter())
axes[1].set_xlabel("Element size $h = 1 / n_e$ (-)")
axes[1].set_ylabel("Integrated norm error (-)")
axes[1].set_xlim(0.022, 0.32)
axes[1].set_ylim(2e-6, 0.9)
axes[1].legend(loc="lower right", fontsize=7.2)
panel_label(axes[1], "(b)", "1D Lagrange FEM convergence orders")

show_figure(fig, "ch16_laplace_multigrid_and_1d_fem")

# %% [markdown]
# **Figure 16.1.** (a) Iteration scaling of 2D structured Laplace solvers showing $\mathcal{O}(1)$ multigrid V-cycles against $\mathcal{O}(n)$ optimal SOR. (b) Optimal $L^2$ and $H^1$ seminorm mesh-convergence slopes for 1D linear $P_1$ and quadratic $P_2$ Lagrange finite elements.
#
# ### 2D Linear-Triangle Convergence and Saint-Venant Torsion of a Square Steel Shaft
#
# Finally, we verify $O(h^2)$ nodal convergence of `fem.poisson_p1` on
# $-\nabla^2 u = 2\pi^2\sin(\pi x)\sin(\pi y)$ over the unit square across $n \in \{4, 8, 16, 32\}$
# (from $32$ up to $2{,}048$ triangles), and apply `fem.poisson_p1` to compute the Prandtl stress
# function $\phi(x, y)$ and torsional constant $J$ of a $a = 40\text{ mm}$ square steel drive shaft
# ( $G = 80\text{ GPa}$, twist rate $\vartheta = 0.01\text{ rad/m}$ ), comparing against
# Saint-Venant's exact Fourier-series value $J_{\text{exact}} / a^4 = 0.140577$.

# %%
def square_boundary_nodes(pts_arr: np.ndarray, side: float = 1.0) -> np.ndarray:
    return np.where(
        np.isclose(pts_arr[:, 0], 0.0)
        | np.isclose(pts_arr[:, 0], side)
        | np.isclose(pts_arr[:, 1], 0.0)
        | np.isclose(pts_arr[:, 1], side)
    )[0]


ex_2d = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)  # noqa: E731
a_shaft, G_steel, twist_rate = 0.04, 80e9, 0.01
J_coeff_exact = 0.140577
J_exact_m4 = J_coeff_exact * a_shaft**4

p1_2d_rows = []
last_torsion_sol = None
for n_m in (8, 16, 32):
    pts_u, tris_u = fem.unit_square_mesh(n_m)
    bnd_u = square_boundary_nodes(pts_u, 1.0)
    sol_s = fem.poisson_p1(pts_u, tris_u, lambda x, y: 2.0 * (np.pi**2) * ex_2d(x, y), lambda x, y: 0.0 * x, bnd_u)
    nod_err_2d = float(np.max(np.abs(sol_s["u"] - ex_2d(pts_u[:, 0], pts_u[:, 1]))))

    pts_sh = pts_u * a_shaft
    sol_tor = fem.poisson_p1(pts_sh, tris_u, lambda x, y: 2.0 + 0.0 * x, lambda x, y: 0.0 * x, bnd_u)
    tri_area = 0.5 * (a_shaft / n_m) ** 2
    J_fem = 2.0 * float(sum(tri_area * sol_tor["u"][list(t)].mean() for t in tris_u))
    p1_2d_rows.append((n_m, 2 * n_m * n_m, nod_err_2d, J_fem / a_shaft**4, G_steel * twist_rate * J_fem))
    last_torsion_sol = (pts_sh, tris_u, sol_tor["u"])

p1_2d_arr = np.array(p1_2d_rows)
order_2d_p1 = np.log2(p1_2d_arr[-2, 2] / p1_2d_arr[-1, 2])

# Verify O(h^2) nodal rate and monotonic convergence of J_h from below toward 0.140577 a^4
assert 1.96 < order_2d_p1 < 2.04
assert p1_2d_arr[0, 3] < p1_2d_arr[1, 3] < p1_2d_arr[2, 3] < J_coeff_exact
assert abs(p1_2d_arr[2, 3] - J_coeff_exact) / J_coeff_exact < 4e-3

table(
    p1_2d_rows,
    ["Grid n", "Triangles", "2D Sine Nodal Error", "Torsion J / a^4 (-)", "Shaft Torque (N m)"],
    fmt="%.5f",
)
print(
    f"\n2D P1 nodal convergence order (512->2048 triangles): {order_2d_p1:.3f}.\n"
    f"Saint-Venant exact J / a^4 = {J_coeff_exact:.5f} -> exact torque = {G_steel * twist_rate * J_exact_m4:.2f} N m "
    f"(circular shaft of equal area a^2 would carry {(a_shaft**4 / (2 * np.pi)) * G_steel * twist_rate:.2f} N m)."
)

# %% [markdown]
# #### How to Read the 2D Triangle and Shaft Torsion Table
#
# - **Monotonic lower-bound convergence of** $J / a^4$: Across $128 \to 512 \to 2{,}048$ triangles,
#   `Torsion J / a^4` climbs monotonically (`0.13369` $\to$ `0.13881` $\to$ `0.14013`) from below
#   toward Saint-Venant's `0.14058`, cutting the discrepancy by a factor of $3.9$ at each mesh
#   doubling.
# - **Warping penalty of corners:** A circular shaft of identical cross-sectional area $A = a^2$ has
#   polar moment $I_p = A^2 / (2\pi) \approx 0.15915 a^4$ (`325.95 N m`), whereas the square shaft
#   carries only $0.14058 a^4$ (`287.90 N m` — $11.7\text{ \%}$ less torque per unit twist) because
#   its four corners carry zero shear stress and contribute minimal torsional resistance.

# %%
fig, axes = figure(1, 2)

# Panel (a): Prandtl stress function contours and coarse mesh skeleton on 40 mm square shaft
pts_sh, tris_sh, phi_sh = last_torsion_sol
pts_mm = pts_sh * 1e3
phi_norm = phi_sh / (a_shaft**2)
tcf = axes[0].tricontourf(pts_mm[:, 0], pts_mm[:, 1], tris_sh, phi_norm, levels=14, cmap=JOSEY_CMAP)
pts_c, tris_c = fem.unit_square_mesh(8)
axes[0].triplot(pts_c[:, 0] * 40.0, pts_c[:, 1] * 40.0, tris_c, color=COLORS["ink"], lw=0.35, alpha=0.35)
cbar = fig.colorbar(tcf, ax=axes[0], pad=0.02, fraction=0.046)
cbar.set_label("$\\phi(x, y) / a^2$ (-)", fontsize=8.5)
axes[0].set_aspect("equal")
axes[0].set_xlabel("Cross-section $x$ (mm)")
axes[0].set_ylabel("Cross-section $y$ (mm)")
axes[0].set_xlim(0.0, 40.0)
axes[0].set_ylim(0.0, 40.0)
panel_label(axes[0], "(a)", "Prandtl torsion stress function")

# Panel (b): Hermite cubic cantilever vibration mode shapes 1-3
cols_m = [COLORS["cobalt"], COLORS["plum"], COLORS["crimson"]]
styles_m = ["-", "--", "-."]
for j_m, (col, ls) in enumerate(zip(cols_m, styles_m)):
    w_m = beam_vib["w_modes"][:, j_m]
    w_norm = w_m / np.max(np.abs(w_m)) * np.sign(w_m[-1])
    axes[1].plot(
        beam_vib["x"],
        w_norm,
        ls=ls,
        color=col,
        lw=1.8,
        label=f"Mode {j_m + 1} ({beam_vib['frequency_hz'][j_m]:.2f} Hz)",
    )
axes[1].axhline(0.0, color=COLORS["muted"], ls=":", lw=0.9)
axes[1].set_xlabel("Axial beam coordinate $x$ (m)")
axes[1].set_ylabel("Normalised deflection $w_m(x) / w_{m,\\max}$ (-)")
axes[1].set_xlim(0.0, L_b)
axes[1].set_ylim(-1.15, 1.32)
axes[1].legend(loc="upper left", fontsize=7.4)
panel_label(axes[1], "(b)", "Hermite cantilever bending modes")

show_figure(fig, "ch16_p1_poisson_and_shaft_torsion")

# %% [markdown]
# **Figure 16.2.** (a) Prandtl stress-function contours for Saint-Venant torsion of a square steel shaft computed on a 2D $P_1$ triangular Galerkin mesh against the exact Fourier series. (b) First three transverse bending vibration modes of a cantilevered Euler–Bernoulli beam from Hermite cubic elements.
#
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a) — Algorithmic scaling of elliptic solvers:**
#   Refining the 2D Laplace grid from $n = 7$ to $n = 63$ ( $64$ to $3{,}969$ unknowns) causes even
#   optimally tuned SOR sweeps (crimson squares) to climb linearly from $27$ to $238$, whereas
#   geometric multigrid (cobalt circles) plateaus flat at $11$ to $12$ V-cycles.
# - **Figure 1(b) — 1D Galerkin norm convergence:**
#   Every finite-element curve aligns with its theoretical power-law triangle: $P_1$ achieves slope
#   $1$ in the $H^1$ energy seminorm and slope $2$ in $L_2$; upgrading to $P_2$ quadratics tilts the
#   slopes to $2$ in $H^1$ and $3$ in $L_2$, reaching $10^{-5}$ at $n_e = 32$.
# - **Figure 2(a) — Computed 2D $P_1$ Prandtl torsion field ( $2{,}048$ triangles, $8 \times 8$ mesh
#   overlay shown for clarity):**
#   $\phi(x, y) / a^2$ rises to a smooth dome of $0.0736$ at the shaft centre $(20, 20)\text{ mm}$
#   and vanishes along the perimeter. Because shear stress magnitude equals $\lvert\nabla\phi\rvert$
#   (contour crowding), maximum shear occurs at the **midpoints of the flat sides** $(20, 0)$ and
#   $(20, 40)\text{ mm}$, while the four outer corners remain stress-free.
# - **Figure 2(b) —** $C^1$ Hermite beam eigenmodes:
#   All three cantilever modes satisfy both zero deflection $w(0) = 0$ and zero slope $w'(0) = 0$ at
#   the clamped left support while matching analytical natural frequencies within $0.01\text{ \%}$.
#
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Practical Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical / Mathematical Cause | Observable Symptom | Preventive Action / Diagnostic Check |
# | :--- | :--- | :--- | :--- |
# | **Using** $C^0$ linear elements directly on $w^{(4)}$ beams | $\int EI w'' v'' dx$ exhibits Dirac-delta jumps at $C^0$ kinks | Singular or inconsistent bending stiffness matrix | Use $C^1$ Hermite cubics (`fem.beam`) or mixed Timoshenko shear-rotation formulations |
# | **Under-integrated element quadrature** | Using 1-point quadrature on $P_2$ stiffness $\int k (\phi')^2 dx$ | Spurious zero-energy hourglass modes make $\mathbf{K}$ rank-deficient | Use Gauss rules exact for degree $2(p - 1)$ on stiffness and $2p$ on mass (`_G3` in `fem.solve_1d`) |
# | **Sliver triangles with** $\theta_{\max} \to 180^\circ$ | $\det \mathbf{M}_e \to 0$ inflates gradient norm $\lVert \mathbf{B}_e \rVert$ | Ill-conditioned $\mathbf{K}$ and degraded $H^1$ gradient accuracy | Maintain bounded triangle aspect ratios and avoid obtuse angles approaching $180^\circ$ |
# | **Re-entrant keyway corner stress underestimated on coarse mesh** | Exact shear stress $\lvert\nabla\phi\rvert$ is singular at sharp inward $270^\circ$ corners | Peak element shear keeps climbing as mesh is refined while $J$ already converged | Fillet re-entrant keyway roots physically and refine elements locally around the fillet |
#
# ### Key Takeaways
#
# - **Multigrid solves structured elliptic PDEs in** $O(N_{\text{dof}})$ optimal complexity:
#   Pairing local high-frequency smoothing with recursive coarse-grid correction eliminates the low-mode
#   bottleneck of Jacobi, Gauss-Seidel, and SOR.
# - **The weak form unifies geometry, variable properties, and boundary fluxes:**
#   Integration by parts lowers derivative order and embeds Neumann/Robin fluxes directly into the
#   load vector and boundary stiffness.
# - **Element basis continuity must match weak-form derivative order:**
#   Second-order Poisson problems require $C^0$ Lagrange elements ( $P_1, P_2$ ); fourth-order
#   Euler-Bernoulli beams require $C^1$ Hermite cubics carrying both deflection and rotation.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: Why is a homogeneous Neumann condition u'(L) = 0 called a natural boundary condition in the finite element method, requiring zero modification to the assembled matrix K?</strong></summary>
#
# In the integrated-by-parts weak form (16.3), the right-hand boundary enters solely through the
# boundary flux term $-k(L) u'(L) v(L)$. When $u'(L) = 0$, that boundary term equals zero
# identically; leaving node $x_N = L$ unconstrained in the test space $V_h$ therefore enforces
# $k(L) u'(L) = 0$ weakly in the limit $h \to 0$ without altering a single entry of $\mathbf{K}$ or
# $\mathbf{F}$.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: Why does the finite-element torsional constant Jₕ of a square or rectangular shaft always approach the exact Saint-Venant value from below?</strong></summary>
#
# Solving $-\nabla^2 \phi = 2$ with $\phi = 0$ on $\partial\Omega$ minimises the Dirichlet energy
# functional $\mathcal{E}(v) = \iint_\Omega (\frac{1}{2}\lvert\nabla v\rvert^2 - 2v) dx dy$, whose
# minimum value equals $-\frac{1}{2}\iint 2\phi dx dy = -J / 2$. Because the piecewise-linear trial
# space $V_h$ is a strict subspace of $H_0^1(\Omega)$, $\min_{V_h} \mathcal{E}(v_h) \ge \min_{H_0^1} \mathcal{E}(v)$,
# meaning $-J_h / 2 \ge -J_{\text{exact}} / 2$, or $J_h \le J_{\text{exact}}$ on every conforming mesh.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: Why cannot C0 piecewise-linear hat functions be used directly in the standard Euler-Bernoulli beam weak form integral of EI w'' v'' dx?</strong></summary>
#
# Piecewise-linear functions have discontinuous slopes $w'$ at element nodes, so their second
# derivatives $w''$ vanish inside elements and blow up as Dirac delta distributions at the nodes,
# making $\int (w'')^2 dx$ infinite. Hermite cubic elements include nodal rotations $\theta_i = w'(x_i)$
# as explicit degrees of freedom so that both $w$ and $w'$ are continuous across every node,
# ensuring square-integrable curvature $w'' \in L_2$.
# </details>
#
# ## 6. Exercises and References
#
# Complete worked solutions with verification assertions and diagnostic plots are available in
# [Worked Solutions](../solutions/16_solutions.ipynb).
#
# 1. **[Verify] Torsion of a 2:1 rectangular shaft and stiffness loss from a machined keyway:**
#    Write a mesh-agnostic boundary-node detector (identifying edges belonging to exactly one
#    triangle) and compute the torsional constant $J$ of a $2:1$ rectangular shaft ( $a = 2.0$,
#    $b = 1.0$ ) using `fem.poisson_p1` across $n \in \{8, 16, 32\}$. Verify monotonic convergence
#    from below toward Saint-Venant's analytical series $J_{\text{rect}} \approx 0.22868 a b^3$.
#    Next, on the $n = 32$ mesh, machine a $0.25 \times 0.25$ square keyway notch into the middle of
#    the top long face (removing elements with centroid $\lvert x_c - 1.0 \rvert < 0.125$ and
#    $y_c > 0.75$ and compacting active nodes) and verify that removing just $3.125\text{ \%}$ of
#    cross-sectional area costs over $20\text{ \%}$ of the shaft's torsional stiffness.
# 2. **[Diagnose] Consistent versus HRZ lumped mass matrices in cantilever beam vibration:**
#    Assemble the Hermite cubic cantilever beam ( $L = 1$, $EI = 1$, $\rho A = 1$ ) across
#    $n_e \in \{2, 4, 8\}$ elements using (i) the consistent mass matrix (16.5) and (ii) the
#    Hinton-Rock-Zienkiewicz (HRZ) diagonal lumped mass matrix (scaling the diagonal entries of
#    $\mathbf{m}_e$ proportionally so translational entries sum to the element mass $\rho A L_e$ ).
#    Compare the first two natural frequencies against the exact roots
#    $\beta_1 L = 1.87510407$ and $\beta_2 L = 4.69409113$, verifying that consistent mass converges
#    from above at $O(h^4)$ while HRZ lumped mass converges from below, bracketing the true
#    frequencies.
# 3. **[Extend] From-scratch 1D linear-element assembly and Green's-function nodal exactness:**
#    Assemble the global stiffness matrix $\mathbf{K}$ and load vector $\mathbf{F}$ for
#    $-u''(x) = 1$ on $[0, 1]$ with $u(0) = u(1) = 0$ across $n_e = 4$ uniform linear elements in
#    pure NumPy without calling `engnumeric.fem`. Print the $3 \times 3$ interior matrix and load
#    vector explicitly, verify machine-precision agreement at all five nodes with the exact parabola
#    $u(x) = x(1 - x) / 2$, and prove algebraically using the piecewise-linear 1D Green's function
#    why nodal errors vanish even though $u(x)$ is quadratic.
#
# ### References
#
# - Briggs, W. L., Henson, V. E., & McCormick, S. F. (2000). *A Multigrid Tutorial* (2nd ed.). SIAM.
# - Hughes, T. J. R. (2000). *The Finite Element Method: Linear Static and Dynamic Finite Element
#   Analysis* (Chs. 1–4 and 7). Dover.
# - Strang, G., & Fix, G. J. (2008). *An Analysis of the Finite Element Method* (2nd ed.).
#   Wellesley-Cambridge Press.
# - Timoshenko, S. P., & Goodier, J. N. (1970). *Theory of Elasticity* (3rd ed., Ch. 11).
#   McGraw-Hill.
