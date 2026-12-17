# %% [markdown]
# # 04 · Linear Systems: Direct Methods, Structure, and Conditioning
#
# Solving a linear algebraic system $\mathbf{A}\mathbf{x} = \mathbf{b}$ sits inside the inner loop of
# structural mechanics, circuit analysis, implicit differential-equation integrators, Newton solvers,
# and spline interpolation. In exact arithmetic, Cramer's rule or matrix inversion writes the
# solution in a single line; in finite-precision computation on engineering-scale models, operation
# counts, pivot growth, matrix symmetry, sparsity, and problem conditioning govern whether an
# answer arrives in milliseconds with 15 trustworthy digits or collapses into rounding noise. This
# chapter develops Gaussian elimination as matrix factorisation, analyses partial and complete
# pivoting, exploits symmetric and banded structure, separates backward stability from condition
# numbers, and applies the direct stiffness method to a 24 m steel Pratt truss bridge.
#
# **Prerequisites:** Matrix-vector algebra and IEEE 754 floating-point error analysis (Chapter 01).
#
# **Estimated time:** 75 min.

# %%
from scipy import linalg as sla
from engnumeric import linalg as la, fem, datasets

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Factor dense matrices once and solve multiple load cases cheaply:** Express Gaussian
#    elimination as $\mathbf{P}\mathbf{A} = \mathbf{L}\mathbf{U}$ (partial pivoting) or
#    $\mathbf{P}\mathbf{A}\mathbf{Q} = \mathbf{L}\mathbf{U}$ (complete pivoting), contrast the
#    $\frac{2}{3}n^3$ factorisation cost against the $2n^2$ forward- and back-substitution cost, and
#    compute determinants from pivot products and permutation parity.
# 2. **Diagnose pivot failure and element growth:** Demonstrate why unpivoted elimination loses
#    catastrophic accuracy near tiny pivots, bound multipliers under partial pivoting, and measure
#    Wilkinson's worst-case $2^{n-1}$ growth factor against typical random and structural matrices.
# 3. **Exploit symmetry, definiteness, and band structure:** Cut arithmetic in half on symmetric
#    positive-definite systems via Cholesky factorisation $\mathbf{A} = \mathbf{L}\mathbf{L}^{\mathsf{T}}$,
#    classify indefinite matrices via $\mathbf{A} = \mathbf{L}\mathbf{D}\mathbf{L}^{\mathsf{T}}$ and
#    Sylvester's law of inertia, and reduce tridiagonal solves to $8n$ flops with the Thomas
#    algorithm.
# 4. **Separate algorithmic stability from physical ill-conditioning:** Estimate $\kappa_1(\mathbf{A})$
#    in $\mathcal{O}(n^2)$ operations using the Hager–Higham $1$ norm estimator (`linalg.condest`),
#    evaluate Rigal–Gaches normwise backward error, and interpret why backward-stable solvers still
#    lose forward accuracy on ill-conditioned Hilbert matrices and near-mechanism structures.
#
# ### Engineering Context
#
# Consider a 24 m six-bay steel Pratt truss footbridge carrying pedestrian deck loads across 12
# pin-connected joints (24 translational degrees of freedom, reduced to 21 free unknowns once pin
# and roller supports remove the three planar rigid-body motions):
#
# - **Multiple load combinations on one structure:** Bridge design codes require checking dead load,
#   pedestrian crowd load, asymmetric half-span load, wind load, and thermal expansion on the *same*
#   stiffness matrix $\mathbf{K}$. Re-running full elimination for every load vector wastes orders of
#   magnitude in compute time compared with storing one Cholesky or $\mathbf{L}\mathbf{U}$ factor.
# - **Structural definiteness as physical stability:** A properly supported elastic structure stores
#   strictly positive strain energy $\frac{1}{2}\mathbf{u}^{\mathsf{T}}\mathbf{K}\mathbf{u} > 0$ for
#   every nonzero displacement $\mathbf{u}$, making $\mathbf{K}$ symmetric positive definite (SPD).
#   If a damaged web member or missing support creates a kinematic mechanism, Cholesky fails at a
#   non-positive pivot — serving as an immediate mechanical stability diagnostic.
# - **Banded connectivity:** Numbering bridge joints sequentially from left abutment to right
#   abutment restricts nonzero stiffness couplings to adjacent bays, confining all entries within a
#   narrow band around the main diagonal.
#
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Direct Stiffness Equilibrium of a Plane Truss
#
# For a planar truss of $m$ joints and $n_b$ two-force elastic bars, bar $e$ connecting node $i$ to
# node $j$ has length $L_e = \sqrt{(x_j - x_i)^2 + (y_j - y_i)^2}$, direction cosines
# $c_e = (x_j - x_i)/L_e$ and $s_e = (y_j - y_i)/L_e$, axial rigidity $E_e A_e$, and first-order
# elongation $\delta_e = \mathbf{t} _ e^{\mathsf{T}}\mathbf{u} _ e$, where
# $\mathbf{t} _ e = [-c_e, -s_e, c_e, s_e]^{\mathsf{T}}$ maps the four nodal displacements
# $\mathbf{u} _ e = [u_{ix}, u_{iy}, u_{jx}, u_{jy}]^{\mathsf{T}}$ onto the bar axis. Hooke's law gives
# bar tension $N_e = (E_e A_e / L_e)\delta_e$, and enforcing force balance at all free degrees of
# freedom yields the global stiffness system
#
# $$
# \mathbf{K}\mathbf{u} = \mathbf{f}, \qquad \mathbf{K} = \sum_{e=1}^{n_b} \mathbf{R}_e^{\mathsf{T}}\left(\frac{E_e A_e}{L_e}\mathbf{t}_e\mathbf{t}_e^{\mathsf{T}}\right)\mathbf{R}_e \tag{4.1}
# $$
#
# where $\mathbf{R} _ e$ restricts global nodal displacements to bar $e$. Once essential boundary
# supports fix rigid-body translations and rotation, the free-DOF submatrix $\mathbf{K} _ {ff}$ satisfies
# $\mathbf{v}^{\mathsf{T}}\mathbf{K} _ {ff}\mathbf{v} = \sum_e (E_e A_e / L_e)(\mathbf{t} _ e^{\mathsf{T}}\mathbf{v} _ e)^2 > 0$
# for every $\mathbf{v} \neq \mathbf{0}$, proving symmetry and positive definiteness from virtual work.
#
# ### Doolittle LU Factorisation, Pivoting, and Growth Factor
#
# Gaussian elimination zeros entries below diagonal $k$ at step $k = 1, \dots, n-1$ using multipliers
# $\ell_{ik} = u_{ik}^{(k)} / u_{kk}^{(k)}$. Recording each multiplier in unit lower-triangular
# $\mathbf{L}$ ( $\ell_{kk} = 1$ ) and the reduced upper-triangular system in $\mathbf{U}$, while
# permuting rows by $\mathbf{P}$ to place the largest column entry
# $\lvert u_{pk}^{(k)} \rvert = \max_{i \ge k} \lvert u_{ik}^{(k)} \rvert$ on the pivot (partial
# pivoting), or permuting both rows and columns by $\mathbf{P}$ and $\mathbf{Q}$ across the active
# trailing submatrix (complete pivoting), yields
#
# $$
# \mathbf{P}\mathbf{A} = \mathbf{L}\mathbf{U} \quad (\lvert \ell_{ik} \rvert \le 1), \qquad \mathbf{P}\mathbf{A}\mathbf{Q} = \mathbf{L}\mathbf{U}, \qquad \rho(\mathbf{A}) = \frac{\max_{i,j} \lvert u_{ij} \rvert}{\max_{i,j} \lvert a_{ij} \rvert} \tag{4.2}
# $$
#
# Eliminating an $n \times n$ dense matrix requires
# $\sum_{k=1}^{n-1} 2(n - k)^2 \approx \frac{2}{3}n^3$ floating-point operations (flops). Solving
# $\mathbf{A}\mathbf{x} = \mathbf{b}$ from stored factors solves $\mathbf{L}\mathbf{y} = \mathbf{P}\mathbf{b}$
# by forward substitution ( $n^2$ flops) and $\mathbf{U}\mathbf{z} = \mathbf{y}$,
# $\mathbf{x} = \mathbf{Q}\mathbf{z}$ by back substitution ( $n^2$ flops) — $2n^2$ flops in total.
# Moreover, $\det(\mathbf{A}) = \operatorname{sgn}(\mathbf{P})\operatorname{sgn}(\mathbf{Q})\prod_{k=1}^{n} u_{kk}$.
#
# ### Cholesky, Symmetric Indefinite Factorisation, and Thomas Algorithm
#
# When $\mathbf{A} = \mathbf{A}^{\mathsf{T}}$ is positive definite, pivoting is unnecessary and
# symmetry halves the operation count to $\frac{1}{3}n^3$ flops via Cholesky's column recurrence:
#
# $$
# \ell_{jj} = \sqrt{a_{jj} - \sum_{s=1}^{j-1} \ell_{js}^2}, \qquad \ell_{ij} = \frac{1}{\ell_{jj}}\left(a_{ij} - \sum_{s=1}^{j-1} \ell_{is}\ell_{js}\right) \quad (i > j) \tag{4.3}
# $$
#
# For symmetric indefinite matrices with nonzero leading principal minors, avoiding square roots
# yields $\mathbf{A} = \mathbf{L}\mathbf{D}\mathbf{L}^{\mathsf{T}}$ with diagonal
# $\mathbf{D} = \operatorname{diag}(d_1, \dots, d_n)$. By **Sylvester's law of inertia**, congruence
# by nonsingular $\mathbf{L}$ preserves the counts of positive, negative, and zero eigenvalues:
# $(n_{+}, n_{-}, n_0)$ of $\mathbf{D}$ equals $(n_{+}, n_{-}, n_0)$ of $\mathbf{A}$.
#
# When $\mathbf{A}$ is tridiagonal with subdiagonal $a_i$, main diagonal $b_i$, and superdiagonal
# $c_i$, elimination touches only one entry per column and collapses to the **Thomas algorithm**
# ( $8n$ flops, zero fill-in outside the three diagonals):
#
# $$
# w_i = \frac{a_i}{\tilde{b}_{i-1}}, \quad \tilde{b}_i = b_i - w_i c_{i-1}, \quad \tilde{d}_i = d_i - w_i \tilde{d}_{i-1} \quad (i = 2, \dots, n), \qquad x_n = \frac{\tilde{d}_n}{\tilde{b}_n}, \quad x_i = \frac{\tilde{d}_i - c_i x_{i+1}}{\tilde{b}_i} \tag{4.4}
# $$
#
# ### Perturbation Theory, Condition Number, and Backward Error
#
# If $(\mathbf{A} + \delta\mathbf{A})\hat{\mathbf{x}} = \mathbf{b} + \delta\mathbf{b}$ with small
# relative perturbations, the Rigal–Gaches normwise backward error $\eta(\hat{\mathbf{x}})$ measures
# the smallest relative perturbation to $(\mathbf{A}, \mathbf{b})$ for which $\hat{\mathbf{x}}$ is an
# exact solution, and the condition number $\kappa_p(\mathbf{A}) = \lVert \mathbf{A} \rVert_p \lVert \mathbf{A}^{-1} \rVert_p$
# bounds the resulting forward error:
#
# $$
# \eta(\hat{\mathbf{x}}) = \frac{\lVert \mathbf{b} - \mathbf{A}\hat{\mathbf{x}} \rVert_{\infty}}{\lVert \mathbf{A} \rVert_{\infty}\lVert \hat{\mathbf{x}} \rVert_{\infty} + \lVert \mathbf{b} \rVert_{\infty}}, \qquad \frac{\lVert \hat{\mathbf{x}} - \mathbf{x} \rVert_p}{\lVert \mathbf{x} \rVert_p} \lesssim 2\kappa_p(\mathbf{A})\eta(\hat{\mathbf{x}}) \tag{4.5}
# $$
#
# Wilkinson's backward-error analysis of Gaussian elimination shows that $\hat{\mathbf{x}}$ satisfies
# $(\mathbf{A} + \delta\mathbf{A})\hat{\mathbf{x}} = \mathbf{b}$ with
# $\lVert \delta\mathbf{A} \rVert_{\infty} / \lVert \mathbf{A} \rVert_{\infty} \le c_n \rho(\mathbf{A}) u$,
# where $u = 2^{-53} \approx 1.11 \times 10^{-16}$ is unit roundoff. Thus partial pivoting keeps
# $\eta(\hat{\mathbf{x}}) \sim \mathcal{O}(u)$ whenever growth $\rho(\mathbf{A})$ is modest, while
# $\log_{10}\kappa(\mathbf{A})$ counts the decimal digits inevitably lost to problem sensitivity.
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $\mathbf{A}, \mathbf{K}$ | Coefficient matrix and assembled structural stiffness matrix | Matrix units; $\text{kN/m}$ for truss $\mathbf{K}$ |
# | $\mathbf{L}, \mathbf{U}, \mathbf{P}, \mathbf{Q}$ | Lower/upper triangular factors and row/column permutation matrices | $\mathbf{L}, \mathbf{U} \in \mathbb{R}^{n \times n}$; $\mathbf{P}, \mathbf{Q}$ orthogonal |
# | $\rho(\mathbf{A})$ | Pivot growth factor $\max \lvert u_{ij} \rvert / \max \lvert a_{ij} \rvert$ | Dimensionless, $\rho \ge 1$ |
# | $\kappa_p(\mathbf{A})$ | Matrix condition number $\lVert \mathbf{A} \rVert_p \lVert \mathbf{A}^{-1} \rVert_p$ in $p$ norm | Dimensionless, $\kappa_p \ge 1$ |
# | $\eta(\hat{\mathbf{x}})$ | Rigal–Gaches normwise relative backward error | Dimensionless, $\mathcal{O}(u)$ for stable solvers |
# | $E_e, A_e, L_e, N_e$ | Young's modulus, cross-sectional area, bar length, and axial tension | $\text{GPa}, \text{ mm}^2, \text{ m}, \text{ kN}$ ( $N_e > 0$ tension) |
#
# ### Worked Arithmetic Example
#
# We verify two calculations by hand before touching code:
#
# 1. **Why tiny pivots destroy unpivoted elimination in IEEE 754 arithmetic:**
#    Solve the $2 \times 2$ linear system $10^{-20} x_1 + x_2 = 1$ and $x_1 + x_2 = 2$.
#    The exact solution is $x_1 = 1 / (1 - 10^{-20}) \approx 1.0000000000000000$,
#    $x_2 = (1 - 2 \times 10^{-20}) / (1 - 10^{-20}) \approx 1.0000000000000000$, and the matrix is
#    well-conditioned ( $\kappa_{\infty} = 2 \times 2 = 4$ ). Without pivoting, the multiplier is
#    $\ell_{21} = 1 / 10^{-20} = 10^{20}$. In 53-bit double precision ( $u \approx 1.11 \times 10^{-16}$ ),
#    $u_{22} = \operatorname{fl}(1 - 10^{20}) = -10^{20}$ and
#    $y_2 = \operatorname{fl}(2 - 10^{20}) = -10^{20}$ (the original entries $a_{22} = 1$ and $b_2 = 2$
#    are completely swamped). Back substitution then computes $\hat{x} _ 2 = (-10^{20})/(-10^{20}) = 1$
#    and $\hat{x} _ 1 = (1 - 1 \cdot \hat{x} _ 2)/10^{-20} = 0 / 10^{-20} = 0$ — 100 % relative error on
#    $x_1$. Swapping the two rows first gives multiplier $\ell_{21} = 10^{-20}$,
#    $u_{22} = \operatorname{fl}(1 - 10^{-20}) = 1$, $y_2 = \operatorname{fl}(1 - 2 \times 10^{-20}) = 1$,
#    $\hat{x} _ 2 = 1$, and $\hat{x} _ 1 = 2 - 1 = 1$, recovering full precision.
# 2. **Method-of-sections hand check on the 24 m Pratt truss:**
#    Our six-bay bridge spans $6 \times 4\text{ m} = 24\text{ m}$ with depth $h = 4\text{ m}$ and
#    carries five $60\text{ kN}$ downward loads at interior bottom nodes $x = 4, 8, 12, 16, 20\text{ m}$
#    (total load $300\text{ kN}$ ). By symmetry, vertical support reactions at $x = 0$ and $x = 24\text{ m}$
#    are $R_0 = R_6 = 150\text{ kN}$. Cutting a vertical section at midspan $x = 12\text{ m}$ gives
#    bending moment
#    $M_{\text{mid}} = 150(12) - 60(8) - 60(4) = 1800 - 480 - 240 = 1080\text{ kN m}$. Taking moments
#    about the bottom midspan joint (node 3) isolates the top-chord panels meeting at node 9, which
#    must carry axial compression $N_{\text{top}} = -M_{\text{mid}} / h = -1080 / 4 = -270.0\text{ kN}$.
#    Simultaneously, vertical equilibrium at unloaded top midspan joint 9, where only horizontal
#    top-chord bars 7 (`8-9`) and 8 (`9-10`) and vertical bar 12 (`3-9`) meet, forces bar 12 to be a
#    strict zero-force member ( $N_{12} = 0.0\text{ kN}$ ).

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# Below we write Doolittle partial-pivoting factorisation $\mathbf{P}\mathbf{A} = \mathbf{L}\mathbf{U}$,
# triangular substitution, and the $\mathcal{O}(n)$ Thomas tridiagonal solver directly in NumPy so
# that row-index permutations, multiplier swaps in $\mathbf{L} _ {:, :k}$, and rank-one trailing updates
# $\mathbf{U} _ {k+1:, k:} \leftarrow \mathbf{U} _ {k+1:, k:} - \boldsymbol{\ell} _ k \mathbf{u} _ k^{\mathsf{T}}$
# map one-to-one with equations (4.2) and (4.4).

# %%
def scratch_lu_partial(A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy Doolittle PA = LU with partial pivoting."""
    U = np.array(A, dtype=float)
    n = U.shape[0]
    L = np.eye(n)
    p = np.arange(n)
    for k in range(n - 1):
        piv = k + int(np.argmax(np.abs(U[k:, k])))
        if piv != k:
            U[[k, piv], :] = U[[piv, k], :]
            L[[k, piv], :k] = L[[piv, k], :k]
            p[[k, piv]] = p[[piv, k]]
        L[k + 1 :, k] = U[k + 1 :, k] / U[k, k]
        U[k + 1 :, k:] -= np.outer(L[k + 1 :, k], U[k, k:])
        U[k + 1 :, k] = 0.0
    return L, U, p


def scratch_lu_solve(L: np.ndarray, U: np.ndarray, p: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Forward and back substitution using stored PA = LU factors."""
    n = len(b)
    bp = np.asarray(b, dtype=float)[p]
    y = np.zeros(n)
    for i in range(n):
        y[i] = bp[i] - L[i, :i] @ y[:i]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - U[i, i + 1 :] @ x[i + 1 :]) / U[i, i]
    return x


def scratch_thomas(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    """O(n) tridiagonal Thomas algorithm matching equation (4.4)."""
    b_tilde = np.array(b, dtype=float)
    d_tilde = np.array(d, dtype=float)
    n = len(b_tilde)
    for i in range(1, n):
        w = a[i] / b_tilde[i - 1]
        b_tilde[i] -= w * c[i - 1]
        d_tilde[i] -= w * d_tilde[i - 1]
    x = np.empty(n)
    x[-1] = d_tilde[-1] / b_tilde[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (d_tilde[i] - c[i] * x[i + 1]) / b_tilde[i]
    return x


A_demo = np.array([[2.0, 1.0, 1.0], [4.0, -6.0, 0.0], [-2.0, 7.0, 2.0]])
b_demo = np.array([5.0, -2.0, 9.0])
L_s, U_s, p_s = scratch_lu_partial(A_demo)
x_s = scratch_lu_solve(L_s, U_s, p_s, b_demo)
fact_ref = la.lu(A_demo)

assert np.allclose(L_s, fact_ref["L"], atol=1e-14)
assert np.allclose(U_s, fact_ref["U"], atol=1e-14)
assert np.allclose(A_demo[p_s], L_s @ U_s, atol=1e-14)
assert np.allclose(x_s, [1.0, 1.0, 2.0], atol=1e-14)

n_tri = 1000
a_tri, b_tri, c_tri, d_tri = np.r_[0.0, -np.ones(n_tri - 1)], 2.0 * np.ones(n_tri), np.r_[-np.ones(n_tri - 1), 0.0], np.ones(n_tri)
x_tri_s = scratch_thomas(a_tri, b_tri, c_tri, d_tri)
x_tri_lib = la.thomas(a_tri, b_tri, c_tri, d_tri)
assert np.allclose(x_tri_s, x_tri_lib, rtol=1e-13, atol=1e-13)
assert np.isclose(x_tri_lib[500], 501 * 500 / 2.0, rtol=1e-12)

print(f"PA = LU reconstruction error: {np.max(np.abs(A_demo[p_s] - L_s @ U_s)):.2e} | det(A) = {la.det(A_demo):.1f}")
print(f"Thomas n = 1000 midpoint x[500] = {x_tri_lib[500]:.1f} (exact {501 * 500 / 2.0:.1f}); max |scratch - linalg| = {np.max(np.abs(x_tri_s - x_tri_lib)):.2e}")

# %% [markdown]
# > **Numerical Watch-Outs:**
# > - **Never form explicit matrix inverses to solve linear systems:** Computing
# >   $\mathbf{A}^{-1}$ via $n$ triangular solves costs $2n^3$ flops ( $3\times$ the cost of $\mathbf{L}\mathbf{U}$ ),
# >   destroys band sparsity completely (the inverse of a tridiagonal matrix is dense), and typically
# >   yields a larger backward residual than `lu_solve` or `cholesky_solve`.
# > - **Forgetting to permute previously computed columns of L:** During partial pivoting
# >   at step $k$, swapping rows $k$ and $p$ of $\mathbf{U}$ requires swapping `L[[k, p], :k]` over
# >   columns $0, \dots, k-1$ only, leaving $\mathbf{L}$'s unit diagonal intact. Swapping full rows of
# >   $\mathbf{L}$ corrupts the unit lower-triangular structure.
# > - **Small residual does not imply small forward error:** A backward-stable solver guarantees
# >   $\lVert \mathbf{b} - \mathbf{A}\hat{\mathbf{x}} \rVert / (\lVert \mathbf{A} \rVert \lVert \hat{\mathbf{x}} \rVert) \sim \mathcal{O}(u)$,
# >   even when $\kappa(\mathbf{A}) \approx 10^{16}$ leaves zero correct digits in $\hat{\mathbf{x}}$.
# >   Always pair residual checks with `linalg.condest(A)`.
#
# ## 4. Library Workflow and Publication Visuals
#
# ### Pivoting, Symmetric Inertia, and Hilbert Matrix Conditioning
#
# We first verify our $2 \times 2$ small-pivot hand calculation, compare partial versus complete
# pivoting on Wilkinson's worst-case matrix (`la.wilkinson_growth_matrix`) alongside typical random
# dense matrices, confirm Cholesky and $\mathbf{L}\mathbf{D}\mathbf{L}^{\mathsf{T}}$ Sylvester inertia
# on symmetric definite and indefinite systems, and benchmark forward error, backward error, and
# Hager–Higham $1$ norm condition estimates across Hilbert matrices $H_{ij} = 1 / (i + j - 1)$.

# %%
A_eps = np.array([[1e-20, 1.0], [1.0, 1.0]])
b_eps = np.array([1.0, 2.0])
x_nopiv = la.solve(A_eps, b_eps, pivoting="none")
x_part = la.solve(A_eps, b_eps, pivoting="partial")
assert np.allclose(x_nopiv, [0.0, 1.0], atol=1e-12)
assert np.allclose(x_part, [1.0, 1.0], atol=1e-15)

g0 = R(0)
M_sym = g0.normal(size=(6, 6))
S_spd = M_sym @ M_sym.T + 6.0 * np.eye(6)
L_chol = la.cholesky(S_spd)
assert np.allclose(L_chol, sla.cholesky(S_spd, lower=True), atol=1e-13)

S_indef = M_sym + M_sym.T
Ld, d_diag = la.ldlt(S_indef)
eigs_indef = np.linalg.eigvalsh(S_indef)
assert np.allclose(Ld @ np.diag(d_diag) @ Ld.T, S_indef, atol=1e-12)
assert int(np.sum(d_diag > 0)) == int(np.sum(eigs_indef > 0))
assert int(np.sum(d_diag < 0)) == int(np.sum(eigs_indef < 0))

print(
    f"Small-pivot 2x2 test: unpivoted x = {x_nopiv.tolist()} (catastrophic loss) vs partial pivoting x = {x_part.tolist()}\n"
    f"Sylvester inertia on indefinite 6x6 matrix: D signs (+{int(np.sum(d_diag > 0))}, -{int(np.sum(d_diag < 0))}) "
    f"match eigenvalues (+{int(np.sum(eigs_indef > 0))}, -{int(np.sum(eigs_indef < 0))})\n"
)

hilb_ns = list(range(2, 13))
hilb_rows = []
for n in hilb_ns:
    H = la.hilbert(n)
    b_h = H @ np.ones(n)
    x_h = la.solve(H, b_h)
    k_exact = la.cond(H, 1)
    k_est = la.condest(H)
    fwd_err = float(np.max(np.abs(x_h - 1.0)))
    bwd_err = la.backward_error(H, x_h, b_h)
    hilb_rows.append((n, k_exact, k_est, fwd_err, bwd_err))

assert all(row[4] < 1e-15 for row in hilb_rows)
assert all(0.25 <= row[2] / row[1] <= 1.05 for row in hilb_rows[:9])

table(
    [r for r in hilb_rows if r[0] in (2, 4, 6, 8, 10, 12)],
    ["n", "Exact cond_1(H)", "Hager-Higham condest", "Max forward error", "Backward error"],
    fmt="%.2e",
)

# %% [markdown]
# #### How to Read the Hilbert Conditioning Table
#
# Compare the last four columns across increasing dimension $n$:
#
# - **`Exact cond_1(H)` versus `Hager-Higham condest`:** Without ever forming $\mathbf{H}^{-1}$,
#   `la.condest` tracks $\kappa_1(\mathbf{H} _ n)$ across 16 orders of magnitude using at most five
#   $\mathcal{O}(n^2)$ forward/adjoint triangular solves (until $n = 12$, where $\kappa_1 > 1/u$ makes
#   even `la.inverse` affected by double-precision singular-value saturation).
# - **`Backward error` versus `Max forward error`:** In every row, `Backward error` remains pinned at
#   machine precision ( $\le 10^{-16}$, e.g. $9.06 \times 10^{-17}$ at $n = 6$ ), proving that Doolittle $\mathbf{P}\mathbf{A} = \mathbf{L}\mathbf{U}$
#   delivered the exact solution to $(\mathbf{H} _ n + \delta\mathbf{H})\hat{\mathbf{x}} = \mathbf{b}$
#   with $\lVert \delta\mathbf{H} \rVert / \lVert \mathbf{H} _ n \rVert \lesssim 10^{-16}$. Meanwhile,
#   `Max forward error` grows linearly with $\kappa_1 u$, losing roughly $\log_{10}\kappa_1$ digits
#   until $\mathcal{O}(1)$ error appears at $n = 12$.

# %%
fig, axes = figure(1, 2)

# Panel (a): Wilkinson worst-case growth factor vs complete pivoting and typical random matrices
n_growth = np.arange(4, 34, 2)
g_part_wilk = [la.lu(la.wilkinson_growth_matrix(int(n)), "partial")["growth"] for n in n_growth]
g_comp_wilk = [la.lu(la.wilkinson_growth_matrix(int(n)), "complete")["growth"] for n in n_growth]
g_part_rand = [la.lu(R(100 + int(n)).normal(size=(int(n), int(n))), "partial")["growth"] for n in n_growth]

assert np.isclose(g_part_wilk[5], 2.0 ** (n_growth[5] - 1), rtol=1e-12)

axes[0].semilogy(n_growth, 2.0 ** (n_growth - 1), "-", color=COLORS["crimson"], lw=1.4, label="Exact $2^{n-1}$ bound")
axes[0].semilogy(n_growth, g_part_wilk, "o", color=COLORS["crimson"], ms=4.5, label="Wilkinson (partial)")
axes[0].semilogy(n_growth, g_part_rand, "s-", color=COLORS["cobalt"], ms=4.2, label="Random dense (partial)")
axes[0].semilogy(n_growth, g_comp_wilk, "^--", color=COLORS["plum"], ms=4.5, label="Wilkinson (complete)")
axes[0].set_xlabel("Matrix dimension $n$ (-)")
axes[0].set_ylabel("Growth factor $\\rho = \\max|u_{ij}| / \\max|a_{ij}|$ (-)")
axes[0].set_xlim(2.5, 34.5)
axes[0].set_ylim(0.7, 5e11)
axes[0].legend(loc="upper left", fontsize=7.6)
panel_label(axes[0], "(a)", "Pivot growth factor scaling")

# Panel (b): Hilbert forward error, backward error, and condest * u upper bound
ns_arr = np.array([r[0] for r in hilb_rows])
kest_arr = np.array([r[2] for r in hilb_rows])
fwd_arr = np.array([max(r[3], 1e-17) for r in hilb_rows])
bwd_arr = np.array([max(r[4], 1e-18) for r in hilb_rows])
u_mach = np.finfo(float).eps / 2.0

axes[1].semilogy(ns_arr, np.minimum(2.0, kest_arr * u_mach), "--", color=COLORS["muted"], lw=1.5, label="Bound $\\kappa_{\\mathrm{est}}(\\mathbf{H}_n) u$")
axes[1].semilogy(ns_arr, fwd_arr, "o-", color=COLORS["crimson"], ms=4.6, label="Forward error $\\|\\hat{\\mathbf{x}} - \\mathbf{1}\\|_\\infty$")
axes[1].semilogy(ns_arr, bwd_arr, "s-", color=COLORS["cobalt"], ms=4.4, label="Backward error $\\eta(\\hat{\\mathbf{x}})$")
axes[1].set_xlabel("Hilbert matrix order $n$ (-)")
axes[1].set_ylabel("Dimensionless relative error (-)")
axes[1].set_xlim(1.5, 12.5)
axes[1].set_ylim(2e-19, 80.0)
axes[1].legend(loc="upper left", fontsize=7.4)
panel_label(axes[1], "(b)", "Hilbert forward vs backward error")

show_figure(fig, "ch04_growth_and_hilbert_conditioning")

# %% [markdown]
# **Figure 4.1.** (a) Exponential $2^{n-1}$ element growth under partial pivoting on Wilkinson's worst-case matrix versus bounded complete pivoting. (b) Divergence between forward error $\kappa(\mathbf{H} _ n) u$ and $\mathcal{O}(u)$ Rigal–Gaches backward error on Hilbert systems.
#
# ### Engineering Case Study: Six-Bay Steel Pratt Truss Bridge
#
# Next we load `truss_nodes.csv` (12 joints across $x \in [0, 24]\text{ m}$, $y \in \{0, 4\}\text{ m}$,
# pinned at node 0, roller-supported vertically at node 6, loaded by $-60\text{ kN}$ vertically at
# interior bottom nodes $1..5$ ) and `truss_members.csv` (21 steel bars with Young's modulus
# $E = 200\text{ GPa}$, $A = 3000\text{ mm}^2$ on chords and $2000\text{ mm}^2$ on verticals and
# diagonals). Solving with `fem.truss` assembles equation (4.1) and factors the $21 \times 21$ free-DOF
# system via `linalg.solve`.

# %%
nodes = pd.read_csv(datasets.path("truss_nodes.csv"), comment="#")
members = pd.read_csv(datasets.path("truss_members.csv"), comment="#")

EA_kN = 200e6 * members.area_mm2.to_numpy() * 1e-6  # 200 GPa = 200e6 kN/m^2, area in m^2 -> kN
supports = {int(r.node): (int(r.fix_x), int(r.fix_y)) for r in nodes.itertuples() if r.fix_x or r.fix_y}
loads = {int(r.node): (float(r.Fx_kN), float(r.Fy_kN)) for r in nodes.itertuples() if r.Fx_kN or r.Fy_kN}
bars = list(zip(members.i.astype(int), members.j.astype(int)))
coords = nodes[["x_m", "y_m"]].to_numpy()

truss_sol = fem.truss(coords, bars, EA_kN, supports, loads)
u_disp = truss_sol["u"]
bar_forces = truss_sol["forces"]
reactions = truss_sol["reactions"]

midspan_dy_mm = 1000.0 * u_disp[3, 1]
assert np.isclose(reactions[0], 0.0, atol=1e-11)
assert np.isclose(reactions[1], 150.0, atol=1e-10) and np.isclose(reactions[13], 150.0, atol=1e-10)
assert np.isclose(bar_forces[7], -270.0, atol=1e-10) and np.isclose(bar_forces[8], -270.0, atol=1e-10)
assert np.isclose(bar_forces[12], 0.0, atol=1e-11)

role_labels = (
    ["Bottom chord"] * 6
    + ["Top chord"] * 4
    + ["Vertical"] * 5
    + ["End post"] * 2
    + ["Diagonal"] * 4
)
member_rows = [
    (int(m), f"{i}-{j}", role, float(area), float(fk), float(1e3 * fk / area))
    for m, (i, j), role, area, fk in zip(members.member, bars, role_labels, members.area_mm2, bar_forces)
    if m in (0, 2, 7, 10, 12, 15, 17, 18)
]
table(
    member_rows,
    ["Member", "Nodes", "Role", "Area (mm^2)", "Force N_e (kN)", "Axial stress (MPa)"],
    fmt="%.2f",
)
print(
    f"\nSupport vertical reactions: R_0y = {reactions[1]:.1f} kN, R_6y = {reactions[13]:.1f} kN (total 300.0 kN)\n"
    f"Midspan vertical deflection u_3y = {midspan_dy_mm:.2f} mm (L / |u_3y| = {24000.0 / abs(midspan_dy_mm):.0f})"
)

# %% [markdown]
# #### How to Read the Pratt Truss Member Table
#
# Every sign and magnitude in the member table reflects classical Pratt bridge mechanics:
#
# - **Sign convention (`Force N_e` and `Axial stress`):** Positive values indicate **tension** and
#   negative values indicate **compression** ( $\sigma_e = N_e / A_e$, where $1\text{ kN}/\text{mm}^2 = 10^3\text{ MPa}$ ).
#   All stresses remain within $\pm 106\text{ MPa}$, well below structural steel yield ( $\sim 250\text{ MPa}$ ),
#   and the midspan deflection ( $-21.74\text{ mm}$, or $\text{span}/1104$ ) satisfies typical footbridge
#   serviceability limits.
# - **Verification against our hand calculation:** Top-chord midspan panel `7 (8-9)` carries exactly
#   `-270.00 kN` ( $-M_{\text{mid}} / h = -1080 / 4\text{ kN}$ ), midspan vertical `12 (3-9)` carries
#   `0.00 kN` (zero-force member), interior Pratt diagonals `17 (7-2)` and `18 (8-3)` carry pure
#   tension (`+127.28 kN` and `+42.43 kN`, resisting shear without buckling risk on the longest bars),
#   and inclined end posts `15 (0-7)` carry compression (`-212.13 kN` $= -150\sqrt{2}\text{ kN}$ ).

# %%
fig, axes = figure(1, 2)

# Panel (a): Undeformed and 50x deformed bridge geometry colour-coded by tension/compression
scale_def = 50.0
P_def = coords + scale_def * u_disp
shown_lbls = set()
for (i, j), fk in zip(bars, bar_forces):
    axes[0].plot(coords[[i, j], 0], coords[[i, j], 1], "--", color=COLORS["ice"], lw=1.1, zorder=1)
    if abs(fk) < 1e-8:
        col, lbl = COLORS["muted"], "Zero-force ($N_e = 0$)"
    elif fk > 0:
        col, lbl = COLORS["crimson"], "Tension ($N_e > 0$)"
    else:
        col, lbl = COLORS["cobalt"], "Compression ($N_e < 0$)"
    use_lbl = lbl if lbl not in shown_lbls else None
    shown_lbls.add(lbl)
    axes[0].plot(P_def[[i, j], 0], P_def[[i, j], 1], "-", color=col, lw=1.1 + abs(fk) / 110.0, zorder=3, label=use_lbl)

axes[0].scatter(P_def[:, 0], P_def[:, 1], color=COLORS["ink"], s=16, zorder=4)
axes[0].set_xlabel("Spanwise position $x$ (m)")
axes[0].set_ylabel("Elevation $y$ (m)")
axes[0].set_xlim(-1.2, 25.2)
axes[0].set_ylim(-3.8, 6.4)
axes[0].legend(loc="lower center", ncol=2, fontsize=7.2)
panel_label(axes[0], "(a)", "Deformed shape (50x displacement)")

# Panel (b): Member axial forces across all 21 bars vs -270 kN midspan top-chord hand check
m_ids = members.member.to_numpy()
bar_cols = [COLORS["muted"] if abs(fk) < 1e-8 else (COLORS["crimson"] if fk > 0 else COLORS["cobalt"]) for fk in bar_forces]
axes[1].bar(m_ids, bar_forces, color=bar_cols, width=0.72, edgecolor=COLORS["ink"], lw=0.45)
axes[1].axhline(0.0, color=COLORS["ink"], lw=0.8)
axes[1].axhline(-270.0, color=COLORS["plum"], ls="--", lw=1.2, label="Hand check $-M_{\\mathrm{mid}}/h = -270$ kN")
axes[1].text(2.5, 255.0, "Bottom", fontsize=7.4, color=COLORS["crimson"], ha="center")
axes[1].text(7.5, 255.0, "Top", fontsize=7.4, color=COLORS["cobalt"], ha="center")
axes[1].text(12.0, 255.0, "Vert", fontsize=7.4, color=COLORS["muted"], ha="center")
axes[1].text(18.0, 255.0, "End / Diag", fontsize=7.4, color=COLORS["ink"], ha="center")
axes[1].set_xlabel("Member index $e$ (-)")
axes[1].set_ylabel("Axial bar force $N_e$ (kN)")
axes[1].set_xlim(-0.8, 20.8)
axes[1].set_ylim(-345.0, 305.0)
axes[1].legend(loc="lower right", fontsize=7.4)
panel_label(axes[1], "(b)", "Axial forces across 21 truss bars")

show_figure(fig, "ch04_pratt_truss_stiffness")

# %% [markdown]
# **Figure 4.2.** (a) Undeformed and $50\times$ magnified deformed geometry of the six-bay steel Pratt truss bridge (`truss_nodes.csv`, `truss_members.csv`, synthetic data). (b) Tension and compression axial member forces across all 21 bars from the direct-stiffness pivoted LU solve.
#
# ### How to Read Figures 4.1 and 4.2
#
# - **Figure 4.1(a) — Pivot growth factor scaling:** On Wilkinson's contrived matrix (unit diagonal,
#   $-1$ below, $+1$ in the last column), partial pivoting swaps no rows and hits the theoretical
#   upper bound $\rho(n) = 2^{n-1}$ identically (crimson circles on the crimson line, reaching
#   $\sim 2 \times 10^9$ by $n = 32$ ). Complete pivoting (plum triangles) bounds $\rho < 4$, while on
#   random Gaussian matrices (cobalt squares) partial pivoting exhibits mild sublinear growth
#   ( $\rho < 6$ ), explaining why partial pivoting is the universal workhorse in LAPACK.
# - **Figure 4.1(b) — Forward versus backward error on Hilbert matrices:** Cobalt squares confirm that
#   Rigal–Gaches backward error stays at $\mathcal{O}(10^{-16})$ across all $n \in [2, 12]$. Crimson
#   circles show the actual relative forward error climbing in lockstep with the grey dashed bound
#   $\kappa _ {\text{est}}(\mathbf{H} _ n) u$ computed via Hager–Higham `condest`: once $n = 12$, every
#   significant digit is lost to problem conditioning despite a backward-stable factorisation.
# - **Figure 4.2(a) — Direct-stiffness truss deformation (50x exaggerated):** Pale ice dashed
#   lines show the 24 m undeformed frame; solid crimson (tension), cobalt (compression), and grey
#   (zero-force) segments trace the loaded configuration with line thickness scaled by $\lvert N_e \rvert$.
#   Node 0 remains pinned at $(0, 0)\text{ m}$, while roller node 6 slides slightly outward as the
#   bottom chord stretches in tension.
# - **Figure 4.2(b) — Member force distribution:** Bars $0..5$ (bottom chord) arch upward in tension to
#   $+240\text{ kN}$; bars $6..9$ (top chord) peak at $-270.0\text{ kN}$ on the plum dashed hand-check
#   line; vertical bar $12$ sits identically at zero; end posts $15, 16$ carry $-212.1\text{ kN}$
#   compression; and interior diagonals $17..20$ stay purely tensile.
#
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Practical Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical / Algorithmic Cause | Numerical Consequence | Preventive Action / Diagnostic Check |
# | :--- | :--- | :--- | :--- |
# | **Unpivoted small-pivot swamping** | Zero or $\mathcal{O}(10^{-20})$ entry lands on pivot $u_{kk}$ during elimination | Multiplier $\ell_{ik} \gg 1$ flushes trailing matrix rows out of 53-bit mantissa | Always enable partial pivoting (`linalg.lu(A, "partial")`) unless $\mathbf{A}$ is proven SPD or strictly diagonally dominant |
# | **Unconstrained rigid-body modes** | Missing pin/roller support or disconnected bar assembly in $\mathbf{K}$ | $\mathbf{K}$ has zero eigenvalues; Cholesky raises `ValueError`, LU produces $\mathcal{O}(u)$ pivot | Check support count ( $r \ge 3$ in 2D without mechanisms) and inspect `cholesky` failure pivot index |
# | **Re-factoring inside a load/time loop** | Calling `solve(A, b_m)` from scratch for $M$ load cases on fixed $\mathbf{A}$ | Total work scales as $\frac{2}{3}M n^3$ instead of $\frac{2}{3}n^3 + 2M n^2$ | Call `fact = linalg.lu(A)` or `L = linalg.cholesky(A)` once outside the loop, then reuse `lu_solve` / `cholesky_solve` |
# | **Trusting small residuals on ill-conditioned systems** | Judging accuracy solely from $\lVert \mathbf{b} - \mathbf{A}\hat{\mathbf{x}} \rVert$ when $\kappa(\mathbf{A}) \sim 10^{14}$ | Forward solution $\hat{\mathbf{x}}$ has only $16 - 14 = 2$ valid digits despite $10^{-16}$ residual | Compute `linalg.condest(A)` alongside `backward_error`; rescale variables or reformulate physical model |
#
# ### Key Takeaways
#
# - **Elimination is reusable matrix factorisation:** Computing $\mathbf{P}\mathbf{A} = \mathbf{L}\mathbf{U}$
#   costs $\frac{2}{3}n^3$ flops once; every subsequent load vector costs $2n^2$ flops.
# - **Structure dictates the optimal direct solver:** Symmetric positive-definite systems take half
#   the flops and memory via Cholesky ( $\frac{1}{3}n^3$, no pivoting), $\mathbf{L}\mathbf{D}\mathbf{L}^{\mathsf{T}}$
#   reveals eigenvalue inertia without computing eigenvalues, and tridiagonal Thomas elimination runs
#   in $8n$ flops.
# - **Stability and conditioning play distinct roles:** Partial pivoting controls element growth so
#   backward error stays $\eta(\hat{\mathbf{x}}) \sim \mathcal{O}(u)$, whereas forward error obeys
#   $\lVert \hat{\mathbf{x}} - \mathbf{x} \rVert / \lVert \mathbf{x} \rVert \lesssim \kappa(\mathbf{A})\eta(\hat{\mathbf{x}})$.
# - **Hager–Higham `condest` makes conditioning checks affordable:** Estimating $\kappa_1(\mathbf{A})$
#   from stored $\mathbf{L}\mathbf{U}$ factors costs $\mathcal{O}(n^2)$ flops rather than $\mathcal{O}(n^3)$
#   matrix inversion.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: A thermal simulator solves 500 transient steps using a constant 1200 x 1200 dense conductance matrix. Roughly what speedup does storing one LU factorisation achieve over calling full Gaussian elimination at every step?</strong></summary>
#
# One LU factorisation costs $\frac{2}{3}n^3 \approx 1.15 \times 10^9$ flops, and 500 forward/back
# substitutions cost $500 \times 2n^2 = 1.44 \times 10^9$ flops, for $2.59 \times 10^9$ flops total.
# Re-factoring at all 500 steps would cost $500 \times \frac{2}{3}n^3 \approx 5.76 \times 10^{11}$
# flops — roughly $220$ times more floating-point work. If the conductance matrix is symmetric
# positive definite, storing one Cholesky factor halves the setup cost further.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: Suppose linalg.cholesky(K) raises a ValueError at pivot index j = 8 on a structural stiffness matrix K, whereas linalg.ldlt(K) succeeds with two negative entries in D. What does this tell you physically about the structure?</strong></summary>
#
# By Sylvester's law of inertia, two negative entries in $\mathbf{D}$ mean $\mathbf{K}$ possesses two
# negative eigenvalues (assuming $\mathbf{K}$ is symmetric and nonsingular). Physically, the tangent
# stiffness is indefinite — the structure has either passed two buckling/snap-through critical points
# or was assembled with unphysical negative element stiffnesses — so its potential energy is a saddle
# rather than a stable local minimum.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: You solve A x = b in IEEE 754 double precision and measure a Rigal-Gaches backward error of 2e-16 and linalg.condest(A) = 5e11. How many significant decimal digits can you trust in x?</strong></summary>
#
# From equation (4.5), the relative forward error is bounded by roughly
# $\kappa_1(\mathbf{A})\eta(\hat{\mathbf{x}}) \approx (5 \times 10^{11})(2 \times 10^{-16}) = 10^{-4}$.
# Losing $\log_{10}(5 \times 10^{11}) \approx 11.7$ digits out of double precision's $\sim 15.9$
# decimal digits leaves roughly $4$ trustworthy significant digits in $\hat{\mathbf{x}}$. The tiny
# $2 \times 10^{-16}$ backward error confirms the solver itself worked stably; improving accuracy
# requires better scaling, higher working precision, or extended-precision iterative refinement.
# </details>
#
# ## 6. Exercises and References
#
# Complete worked solutions with verification assertions and diagnostic figures are available in
# [Worked Solutions](../solutions/04_solutions.ipynb).
#
# 1. **[Verify] Flop and memory scaling of factor reuse and banded elimination:**
#    Compute the exact asymptotic operation counts of dense $\mathbf{L}\mathbf{U}$ factorisation
#    ( $\frac{2}{3}n^3$ ) versus $m = 100$ right-hand-side triangular solves ( $100 \times 2n^2$ ) across
#    $n \in \{100, 200, 400\}$, and determine the crossover dimension $n^{\ast}$ above which 100 load
#    cases cost fewer flops than the single factorisation they reuse. Then, for a large plane truss of
#    $10^4$ nodes ( $n = 20{,}000$ DOFs) numbered with half-bandwidth $p = q = 40$, compare dense
#    elimination against banded elimination ( $2n p q$ flops, $n(p + q + 1)$ stored doubles) in both
#    work and memory, and verify `linalg.banded_solve` numerically on a $400 \times 400$ pentadiagonal
#    SPD stiffness matrix against `linalg.solve`.
# 2. **[Diagnose] Mechanism detection and near-singular conditioning in a damaged Pratt truss:**
#    Remove each of the 6 inclined web members (the 2 end posts and 4 interior diagonals) of the 24 m
#    Pratt truss one at a time, factor the resulting $21 \times 21$ free-DOF stiffness matrix
#    $\mathbf{K} _ {ff}$ with `linalg.lu`, and verify from the pivot ratio
#    $\min_k \lvert u_{kk} \rvert / \max_k \lvert u_{kk} \rvert < 10^{-12}$ why removing *any* single
#    bar converts this statically determinate truss into a kinematic mechanism. Next, weaken one
#    diagonal by a factor of $10^{-8}$ instead of removing it completely: report `linalg.condest`,
#    Rigal–Gaches backward error, relative discrepancy against `numpy.linalg.solve`, and the predicted
#    midspan deflection, explaining why the linear solver succeeds numerically while the linear
#    small-displacement structural model fails physically.
# 3. **[Extend] Column-oriented Cholesky solver for the Pratt truss stiffness matrix:**
#    Implement a standalone pure-NumPy function `cholesky_scratch(A)` and companion solver
#    `cholesky_solve_scratch(L, b)` following equation (4.3) with zero calls to `engnumeric` or
#    `scipy`. Verify that `cholesky_scratch` raises `ValueError` on an indefinite symmetric matrix,
#    then apply it to the intact $21 \times 21$ Pratt truss reduced stiffness matrix $\mathbf{K} _ {ff}$
#    and assert machine-precision agreement with `linalg.cholesky` and `fem.truss`.
#
# ### References
#
# - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed., Chs. 3 and 4). Johns
#   Hopkins University Press.
# - Hager, W. W. (1984). Condition estimates. *SIAM Journal on Scientific and Statistical Computing*,
#   5(2), 311–316.
# - Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms* (2nd ed., Chs. 9, 10, and
#   15). SIAM.
# - Trefethen, L. N., & Bau, D. (1997). *Numerical Linear Algebra* (Lectures 20–23). SIAM.
# - Wilkinson, J. H. (1961). Error analysis of direct methods of matrix inversion. *Journal of the
#   ACM*, 8(3), 281–330.
