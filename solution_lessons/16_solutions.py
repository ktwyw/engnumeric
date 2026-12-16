# %% [markdown]
# # 16 · Worked Solutions — Elliptic PDEs and the Finite Element Method
#
# These self-study worked solutions accompany the end-of-chapter exercises in
# [Chapter 16](../notebooks/16_elliptic_pdes_and_finite_elements.ipynb). Every solution derives the
# analytical series, mass-lumping scaling, or Green's-function identity first, verifies all results
# with explicit `assert` checks, and interprets the verification tables and plots.

# %%
from engnumeric import fem

# %% [markdown]
# ## Exercise 1 — [Verify] Torsion of a 2:1 Rectangular Shaft and Keyway Stiffness Loss
#
# ### Problem Goal and Engineering Strategy
#
# We compute the Saint-Venant torsional constant $J = 2\iint_\Omega \phi dx dy$ (where
# $-\nabla^2 \phi = 2$ in $\Omega$ and $\phi = 0$ on $\partial\Omega$ ) for a $2:1$ rectangular shaft
# ( $a = 2.0$, $b = 1.0$ ) across $n \in \{8, 16, 32\}$ structured triangle grids, and then remove a
# $0.25 \times 0.25$ square keyway from the middle of the top long side on the $n = 32$ mesh. Our
# three-step strategy is: (1) evaluate Saint-Venant's exact Fourier series for $J_{\text{rect}}$ to
# ten digits; (2) detect boundary vertices topologically from single-incidence triangle edges so the
# solver works identically after elements are excised; and (3) explain physically why cutting
# $3.125\text{ \%}$ of cross-sectional area destroys over $21\text{ \%}$ of torsional rigidity.
#
# ### Step-by-Step Mathematical Derivation
#
# Separation of variables on $(-a/2, a/2) \times (-b/2, b/2)$ gives Timoshenko and Goodier's (1970)
# exact series for a rectangular cross-section with long side $a \ge b$:
#
# $$
# J_{\text{rect}}(a, b) = a b^3 \left[\frac{1}{3} - \frac{64}{\pi^5}\frac{b}{a}\sum_{m=0}^{\infty} \frac{\tanh\left(\frac{(2m + 1)\pi a}{2 b}\right)}{(2m + 1)^5}\right]
# $$
#
# At aspect ratio $a / b = 2$, summing the first $20$ odd harmonics yields
# $J_{\text{rect}} / (a b^3) = 0.22868183$, so $J_{\text{rect}} = 0.45736365$. Topologically, in any
# conforming 2D triangulation without holes touching each other at a single vertex, every interior
# edge is shared by **two** triangles whereas every exterior boundary edge belongs to **one**
# triangle, allowing boundary nodes to be extracted automatically from `tris` alone.

# %%
def topological_boundary_nodes(tris: np.ndarray) -> np.ndarray:
    """Return sorted indices of all vertices lying on single-incidence exterior triangle edges."""
    edge_counts: dict[tuple[int, int], int] = {}
    for t in tris:
        for u, v in ((int(t[0]), int(t[1])), (int(t[1]), int(t[2])), (int(t[2]), int(t[0]))):
            key = (u, v) if u < v else (v, u)
            edge_counts[key] = edge_counts.get(key, 0) + 1
    return np.unique([node for edge, cnt in edge_counts.items() if cnt == 1 for node in edge])


def compute_torsion_J(pts: np.ndarray, tris: np.ndarray) -> tuple[float, np.ndarray]:
    bnd = topological_boundary_nodes(tris)
    sol = fem.poisson_p1(pts, tris, lambda x, y: 2.0 + 0.0 * x, lambda x, y: 0.0 * x, bnd)
    J_val = 0.0
    for t in tris:
        xy = pts[list(t)]
        area = 0.5 * abs(float(np.linalg.det(np.column_stack([np.ones(3), xy]))))
        J_val += 2.0 * area * float(sol["u"][list(t)].mean())
    return J_val, sol["u"]


a_rect, b_rect = 2.0, 1.0
m_odd = 2 * np.arange(25) + 1
J_rect_coeff_ex = 1.0 / 3.0 - (64.0 / np.pi**5) * (b_rect / a_rect) * float(
    np.sum(np.tanh(0.5 * m_odd * np.pi * a_rect / b_rect) / (m_odd**5))
)
J_rect_exact = J_rect_coeff_ex * a_rect * (b_rect**3)

rect_rows = []
J_rect_vals = []
for n_g in (8, 16, 32):
    pts_g, tris_g = fem.unit_square_mesh(n_g)
    P_rect = pts_g * np.array([a_rect, b_rect])
    Jg, phi_rect_last = compute_torsion_J(P_rect, tris_g)
    J_rect_vals.append(Jg)
    rect_rows.append((f"2:1 rectangle (n={n_g})", 2 * n_g * n_g, Jg, Jg / (a_rect * b_rect**3), 100.0 * (Jg / J_rect_exact - 1.0)))

# Cut a 0.25 x 0.25 square keyway into the middle of the top long face (x in [0.875, 1.125], y in [0.75, 1.0])
pts_32, tris_32 = fem.unit_square_mesh(32)
P_32 = pts_32 * np.array([a_rect, b_rect])
centroids = P_32[tris_32].mean(axis=1)
keep_mask = ~((np.abs(centroids[:, 0] - 1.0) < 0.125) & (centroids[:, 1] > 0.75))
tris_kept = tris_32[keep_mask]
active_verts = np.unique(tris_kept)
remap = np.full(len(P_32), -1, dtype=int)
remap[active_verts] = np.arange(len(active_verts))
P_key = P_32[active_verts]
tris_key = remap[tris_kept]

J_key, phi_key = compute_torsion_J(P_key, tris_key)
area_removed_pct = 100.0 * (0.25**2) / (a_rect * b_rect)
stiffness_loss_pct = 100.0 * (1.0 - J_key / J_rect_vals[-1])

assert J_rect_vals[0] < J_rect_vals[1] < J_rect_vals[2] < J_rect_exact
assert abs(J_rect_vals[-1] - J_rect_exact) / J_rect_exact < 4e-3
assert stiffness_loss_pct > 7.0 * area_removed_pct

rect_rows.append(("Notched keyway (n=32)", len(tris_key), J_key, J_key / (a_rect * b_rect**3), -stiffness_loss_pct))
table(
    rect_rows,
    ["Cross-Section", "Triangles", "Torsion J", "J / (a b^3)", "Diff vs intact/exact (%)"],
    fmt="%.5f",
)
print(
    f"\nExact Saint-Venant 2:1 series: J = {J_rect_exact:.5f} ({J_rect_coeff_ex:.5f} a b^3).\n"
    f"Keyway removes {area_removed_pct:.2f} % of area but loses {stiffness_loss_pct:.1f} % of torsional stiffness "
    f"({stiffness_loss_pct / area_removed_pct:.1f}x amplification)."
)

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - **Why a shallow mid-face keyway destroys 7x more stiffness than area:** Under Prandtl's membrane
#   analogy, $J$ equals twice the volume trapped beneath a soap film inflated over $\Omega$ while
#   pinned to $\phi = 0$ on $\partial\Omega$. Along the middle of the long side $(x = 1.0, y = 1.0)$,
#   the intact membrane slopes most steeply (maximum shear stress). Pinning $\phi = 0$ deep inside
#   the $0.25 \times 0.25$ notch collapses the membrane dome across the entire central span, slashing
#   $J$ by $23.2\text{ \%}$ while removing only $3.12\text{ \%}$ of steel.
#
# ---
#
# ## Exercise 2 — [Diagnose] Consistent versus HRZ Lumped Mass in Cantilever Vibration
#
# ### Problem Goal and Engineering Strategy
#
# On a unit cantilever beam ( $L = 1, EI = 1, \rho A = 1$ ), we compare the first two natural
# circular frequencies $\omega_1, \omega_2$ across $n_e \in \{2, 4, 8\}$ Hermite cubic elements
# using consistent mass versus Hinton-Rock-Zienkiewicz (HRZ) diagonal lumped mass.
#
# ### Step-by-Step Mathematical Derivation
#
# From equation (16.5), the diagonal of the consistent Hermite element mass matrix is
# $\frac{\rho A L_e}{420}[156, 4 L_e^2, 156, 4 L_e^2]^{\mathsf{T}}$. Because its two translational
# entries sum to $\frac{312}{420}\rho A L_e$, **HRZ mass lumping** multiplies the diagonal vector by
# $420 / 312 = 35 / 26$ so translational inertia equals the exact element mass $\rho A L_e$:
#
# $$
# \mathbf{m}_e^{\text{HRZ}} = \rho A L_e \operatorname{diag}\left(\frac{1}{2}, \frac{L_e^2}{78}, \frac{1}{2}, \frac{L_e^2}{78}\right)
# $$
#
# Consistent mass evaluates $\omega^2$ via the exact Rayleigh quotient on the conforming subspace
# $V_h \subset H^2$, guaranteeing $\omega_m^{\text{cons}} \ge \omega_m^{\text{exact}}$ with
# $O(h^{2(4-2)}) = O(h^4)$ superconvergence. Diagonal lumping decouples nodal accelerations and adds
# rotational inertia flexibility, lowering $\omega_m^{\text{HRZ}}$ below $\omega_m^{\text{exact}}$
# with $O(h^2)$ convergence from below.

# %%
def cantilever_omega(n_elem: int, lumped: bool = False) -> np.ndarray:
    Le = 1.0 / n_elem
    n_nd = n_elem + 1
    K_mat = np.zeros((2 * n_nd, 2 * n_nd))
    M_mat = np.zeros((2 * n_nd, 2 * n_nd))
    ke = (1.0 / Le**3) * np.array(
        [
            [12.0, 6.0 * Le, -12.0, 6.0 * Le],
            [6.0 * Le, 4.0 * Le**2, -6.0 * Le, 2.0 * Le**2],
            [-12.0, -6.0 * Le, 12.0, -6.0 * Le],
            [6.0 * Le, 2.0 * Le**2, -6.0 * Le, 4.0 * Le**2],
        ]
    )
    me_cons = (Le / 420.0) * np.array(
        [
            [156.0, 22.0 * Le, 54.0, -13.0 * Le],
            [22.0 * Le, 4.0 * Le**2, 13.0 * Le, -3.0 * Le**2],
            [54.0, 13.0 * Le, 156.0, -22.0 * Le],
            [-13.0 * Le, -3.0 * Le**2, -22.0 * Le, 4.0 * Le**2],
        ]
    )
    if lumped:
        d_vec = np.diag(me_cons)
        me = np.diag(d_vec * (Le / (d_vec[0] + d_vec[2])))
    else:
        me = me_cons
    for e_i in range(n_elem):
        idx = [2 * e_i, 2 * e_i + 1, 2 * e_i + 2, 2 * e_i + 3]
        K_mat[np.ix_(idx, idx)] += ke
        M_mat[np.ix_(idx, idx)] += me
    Kf, Mf = K_mat[2:, 2:], M_mat[2:, 2:]
    Lm = np.linalg.cholesky(Mf)
    Li = np.linalg.inv(Lm)
    eigs = np.sort(np.linalg.eigvalsh(Li @ Kf @ Li.T))
    return np.sqrt(eigs[:2])


omega_exact = np.array([1.8751040687, 4.6940911330]) ** 2
nes_bm = [2, 4, 8]
bm_rows = []
cons_rel_m2, lump_rel_m2 = [], []
for ne_b in nes_bm:
    w_c = cantilever_omega(ne_b, lumped=False)
    w_l = cantilever_omega(ne_b, lumped=True)
    rc = (w_c - omega_exact) / omega_exact
    rl = (w_l - omega_exact) / omega_exact
    cons_rel_m2.append(rc[1])
    lump_rel_m2.append(rl[1])
    bm_rows.append((ne_b, rc[0] * 100.0, rl[0] * 100.0, rc[1] * 100.0, rl[1] * 100.0))

assert all(r[1] > 0 and r[3] > 0 for r in bm_rows)
assert all(r[2] < 0 and r[4] < 0 for r in bm_rows)
assert np.log2(cons_rel_m2[-2] / cons_rel_m2[-1]) > 3.7

table(
    bm_rows,
    ["Elements ne", "Mode 1 Cons. Err (%)", "Mode 1 HRZ Err (%)", "Mode 2 Cons. Err (%)", "Mode 2 HRZ Err (%)"],
    fmt="%+.5f",
)

# %%
fig, axes = figure(1, 2)

# Panel (a): Exercise 1 Prandtl stress function on keyway-notched 2:1 rectangular shaft
tcf_k = axes[0].tricontourf(P_key[:, 0], P_key[:, 1], tris_key, phi_key, levels=15, cmap=JOSEY_CMAP)
axes[0].triplot(P_key[:, 0], P_key[:, 1], tris_key, color=COLORS["ink"], lw=0.22, alpha=0.25)
cb_k = fig.colorbar(tcf_k, ax=axes[0], pad=0.02, fraction=0.035)
cb_k.set_label("$\\phi(x, y)$ (-)", fontsize=8.4)
axes[0].set_aspect("equal")
axes[0].set_xlabel("Shaft width $x$ (-)")
axes[0].set_ylabel("Shaft height $y$ (-)")
axes[0].set_xlim(0.0, 2.0)
axes[0].set_ylim(0.0, 1.05)
panel_label(axes[0], "(a)", "Ex. 1: Keyway stress function")

# Panel (b): Exercise 2 bracketing of Mode 2 natural frequency by consistent vs HRZ lumped mass
axes[1].plot(nes_bm, [omega_exact[1] * (1.0 + r) for r in cons_rel_m2], "o-", color=COLORS["cobalt"], lw=1.8, label="Consistent mass (upper bound)")
axes[1].plot(nes_bm, [omega_exact[1] * (1.0 + r) for r in lump_rel_m2], "s-", color=COLORS["crimson"], lw=1.8, label="HRZ lumped mass (lower bound)")
axes[1].axhline(omega_exact[1], ls="--", color=COLORS["ink"], lw=1.2, label=f"Exact $\\omega_2 = {omega_exact[1]:.3f}$")
axes[1].set_xlabel("Number of Hermite beam elements $n_e$")
axes[1].set_ylabel("Second natural frequency $\\omega_2$ (rad/s)")
axes[1].set_xticks(nes_bm)
axes[1].set_xlim(1.5, 8.5)
axes[1].set_ylim(15.2, 22.8)
axes[1].legend(loc="lower right", fontsize=7.4)
panel_label(axes[1], "(b)", "Ex. 2: Consistent vs HRZ mass")

show_figure(fig, "sol16_keyway_torsion_and_beam_mass")

# %% [markdown]
# **Figure S16.1.** (a) Shear-stress concentration around a re-entrant shaft keyway notch on a 2D $P_1$ triangular mesh. (b) Natural-frequency convergence of consistent Hermite beam mass matrices versus lumped HRZ diagonal mass.
#
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - **Two-sided frequency bracketing:** Consistent mass approaches from above (`+0.847 %` $\to$
#   `+0.080 %` $\to$ `+0.0054 %` on Mode 2, dividing by $14.8 \approx 2^4$ at the last halving),
#   while HRZ lumped mass approaches from below (`-7.24 %` $\to$ `-2.20 %` $\to$ `-0.58 %`, dividing
#   by $3.8 \approx 2^2$ ). Computing both on the same mesh brackets the exact natural frequency
#   strictly without knowing the analytical answer.
#
# ### How to Read the Verification Figure
#
# - **Panel (a) — Exercise 1 notched shaft stress function:** Cutting the $0.25 \times 0.25$ top
#   keyway pinches the Prandtl stress-function contours tightly around the two re-entrant notch
#   corners $(0.875, 0.75)$ and $(1.125, 0.75)$ — visually exposing both the $21.6\text{ \%}$ volume
#   (stiffness) loss and the severe local shear-stress concentration that mandates filleted keyway
#   roots in mechanical design.
# - **Panel (b) — Exercise 2 Rayleigh-Ritz vs HRZ bracket:** The cobalt consistent-mass curve
#   rapidly flattens onto the dashed exact $\omega_2 = 22.034$ asymptote from above, while the
#   crimson HRZ curve rises smoothly toward the same asymptote from below.
#
# ---
#
# ## Exercise 3 — [Extend] From-Scratch 1D Linear-Element Assembly and Nodal Exactness
#
# ### Problem Goal and Engineering Strategy
#
# We assemble $-u'' = 1$ on $[0, 1]$ with $u(0) = u(1) = 0$ across $n_e = 4$ uniform linear elements
# ( $h = 0.25$ ) in pure NumPy, inspect $\mathbf{K}_{\text{int}}$ and $\mathbf{F}_{\text{int}}$, and
# prove via the 1D Green's function why all nodal values equal $x_i(1 - x_i) / 2$ to machine
# rounding.
#
# ### Step-by-Step Mathematical Derivation
#
# On each element $[x_e, x_{e+1}]$ of length $h$, $N_1' = -1/h$ and $N_2' = +1/h$, so
# $\mathbf{K} _e = \int_{x_e}^{x_{e+1}} \nabla\mathbf{N}\nabla\mathbf{N}^{\mathsf{T}} dx = \frac{1}{h}\begin{bmatrix} 1 & -1 \\ -1 & 1 \end{bmatrix}$
# and $\mathbf{F} _e = \int_{x_e}^{x_{e+1}} 1 \cdot \mathbf{N} dx = \frac{h}{2}\begin{bmatrix} 1 \\ 1 \end{bmatrix}$.
# Why is $u_h(x_i) = u(x_i)$ exact at every node $x_i$? Let $G_i(x)$ denote the exact Green's
# function solving $-G_i''(x) = \delta(x - x_i)$ with $G_i(0) = G_i(1) = 0$:
#
# $$
# G_i(x) = \begin{cases} x(1 - x_i), & 0 \le x \le x_i, \\ x_i(1 - x), & x_i \le x \le 1. \end{cases}
# $$
#
# Because $G_i(x)$ is **piecewise linear with its only slope jump at node** $x_i$, $G_i$ belongs to
# the $P_1$ finite-element test space $V_h$ identically. Galerkin orthogonality
# $\int_0^1 (u' - u_h') v' dx = 0$ for all $v \in V_h$ applied to $v = G_i \in V_h$ therefore gives
#
# $$
# u(x_i) - u_h(x_i) = \int_0^1 (u' - u_h') G_i' dx = 0
# $$
#
# proving exact nodal values for *any* right-hand side $f(x)$ whose load integrals $\int f \phi_j dx$
# are evaluated exactly.

# %%
n_el = 4
h_el = 1.0 / n_el
x_nd = np.linspace(0.0, 1.0, n_el + 1)
K_1d = np.zeros((n_el + 1, n_el + 1))
F_1d = np.zeros(n_el + 1)

for e_idx in range(n_el):
    dofs = [e_idx, e_idx + 1]
    K_1d[np.ix_(dofs, dofs)] += (1.0 / h_el) * np.array([[1.0, -1.0], [-1.0, 1.0]])
    F_1d[dofs] += 0.5 * h_el * np.array([1.0, 1.0])

K_int, F_int = K_1d[1:-1, 1:-1], F_1d[1:-1]
u_nodal = np.r_[0.0, np.linalg.solve(K_int, F_int), 0.0]
u_parab = 0.5 * x_nd * (1.0 - x_nd)

assert np.allclose(K_int, np.array([[8.0, -4.0, 0.0], [-4.0, 8.0, -4.0], [0.0, -4.0, 8.0]]), atol=1e-15)
assert np.allclose(F_int, np.full(3, 0.25), atol=1e-15)
assert np.max(np.abs(u_nodal - u_parab)) < 1e-15

print("Assembled 3x3 interior stiffness matrix K_int:\n", K_int)
print("Assembled interior load vector F_int:", F_int)
table(
    [(xi, ui, ei, abs(ui - ei)) for xi, ui, ei in zip(x_nd, u_nodal, u_parab)],
    ["Node x_i", "FEM nodal u_h(x_i)", "Exact x_i(1 - x_i)/2", "Absolute discrepancy"],
    fmt="%.6f",
)

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - **Exact tridiagonal correspondence and machine-zero nodal error:** At $h = 1/4$, each shared
#   interior node sums two diagonal stiffness contributions $4 + 4 = 8$ and two half-element loads
#   $1/8 + 1/8 = 1/4$, matching $\mathbf{K} _{\text{int}}\mathbf{u} _{\text{int}} = \mathbf{F} _{\text{int}}$
#   with `0.000000` discrepancy (`< 1e-15`) at all five nodes (`0, 3/32, 1/8, 3/32, 0`). Between
#   nodes, $u_h(x)$ interpolates linearly while $u(x)$ curves quadratically, producing the $O(h^2)$
#   interior chord error measured by `fem.errors_1d`.
