# %% [markdown]
# # 06 · Eigenvalue Problems and the Singular Value Decomposition
#
# Whereas $\mathbf{A}\mathbf{x} = \mathbf{b}$ asks for a system's forced response to an external load,
# the eigenvalue problem $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$ and generalised problem
# $\mathbf{K}\mathbf{v} = \lambda\mathbf{M}\mathbf{v}$ reveal a system's intrinsic natural frequencies,
# buckling loads, stability growth rates, and principal axes. By the Abel–Ruffini theorem, no closed
# radical formula exists for polynomial roots of degree $n \ge 5$, so every eigenvalue algorithm is
# inherently iterative — yet modern orthogonal similarity transformations extract all $n$ eigenvalues
# to machine precision in $\mathcal{O}(n^3)$ operations. Extending spectral geometry from square
# operators to arbitrary $m \times n$ rectangular data matrices yields the Singular Value
# Decomposition (SVD), the mathematical foundation of $2$ norm conditioning, Eckart–Young low-rank
# field compression, pseudoinverses, and Principal Component Analysis (PCA).
#
# **Prerequisites:** Direct matrix factorisations, orthogonal reflections/rotations, and conditioning
# (Chapter 04).
#
# **Estimated time:** 75 min.

# %%
from engnumeric import eigen, linalg as la

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Predict single-vector iteration rates:** Apply power iteration, shifted inverse iteration
#    (reusing one $\mathbf{L}\mathbf{U}$ factorisation), and Rayleigh-quotient iteration, verifying
#    linear versus cubic convergence rates analytically and numerically.
# 2. **Explain the practical shifted QR algorithm and cyclic Jacobi rotations:** Reduce dense matrices
#    to upper Hessenberg form $\mathbf{A} = \mathbf{Q}\mathbf{H}\mathbf{Q}^{\ast}$ in $\mathcal{O}(n^3)$
#    flops, apply $\mathcal{O}(n^2)$ Wilkinson-shifted Givens QR steps with deflation, and bound
#    spectra a priori with Gershgorin discs.
# 3. **Solve generalised structural vibration problems:** Transform $\mathbf{K}\mathbf{v} = \omega^2\mathbf{M}\mathbf{v}$
#    into a standard symmetric eigenproblem $\mathbf{M}^{-1/2}\mathbf{K}\mathbf{M}^{-1/2}\mathbf{w} = \omega^2\mathbf{w}$
#    to extract natural frequencies and mass-orthogonal sway modes of a multi-storey building.
# 4. **Use the SVD for conditioning, optimal low-rank compression, and PCA:** Compute the thin SVD via
#    one-sided Hestenes–Jacobi column orthogonalisation, verify the Eckart–Young theorem
#    $\lVert \mathbf{A} - \mathbf{A} _ k \rVert_2 = \sigma _ {k+1}$, and separate latent physical signals
#    from sensor noise via PCA.
#
# ### Engineering Context
#
# Two engineering applications anchor the algorithms in this chapter:
#
# - **Seismic modal analysis of a four-storey shear frame:** Under horizontal ground motion, a
#   multi-storey steel frame with rigid floor slabs and flexible columns obeys
#   $\mathbf{M}\ddot{\mathbf{u}} + \mathbf{K}\mathbf{u} = \mathbf{0}$. Harmonic solutions
#   $\mathbf{u}(t) = \mathbf{v}\cos(\omega t)$ satisfy $\mathbf{K}\mathbf{v} = \omega^2\mathbf{M}\mathbf{v}$:
#   the eigenvalues $\lambda_j = \omega_j^2$ determine whether fundamental sway frequencies
#   $f_j = \omega_j / (2\pi)$ overlap energetic earthquake bands ( $0.5\text{ to }3\text{ Hz}$ ), while
#   mode shapes $\mathbf{v} _ j$ dictate inter-storey drift demands.
# - **Field compression and multi-sensor monitoring:** Spatial simulation snapshots and sensor arrays
#   generate rectangular matrices $\mathbf{X} \in \mathbb{R}^{m \times n}$ whose singular values rank
#   coherent physical modes directly above incoherent measurement noise.
#
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Gershgorin Discs, Power, Inverse, and Rayleigh-Quotient Iteration
#
# Every eigenvalue $\lambda$ of $\mathbf{A} \in \mathbb{C}^{n \times n}$ lies inside the union of the
# $n$ **Gershgorin discs** centred on the diagonal entries $a_{ii}$ with deleted absolute row-sum
# radii $R_i = \sum_{j \neq i} \lvert a_{ij} \rvert$. To compute an isolated eigenpair iteratively,
# suppose $\mathbf{A}$ has eigenvalues ordered $\lvert \lambda_1 \rvert > \lvert \lambda_2 \rvert \ge \dots \ge \lvert \lambda_n \rvert$:
#
# - **Power iteration** repeatedly normalises $\mathbf{x}^{(k)} = \mathbf{A}\mathbf{x}^{(k-1)} / \lVert \mathbf{A}\mathbf{x}^{(k-1)} \rVert_2$
#   and evaluates the Rayleigh quotient $\mu_k = (\mathbf{x}^{(k)})^{\mathsf{T}}\mathbf{A}\mathbf{x}^{(k)}$.
#   Eigenvector error decays as $\lvert \lambda_2 / \lambda_1 \rvert^k$; when $\mathbf{A} = \mathbf{A}^{\mathsf{T}}$,
#   orthogonality of eigenvectors squares the eigenvalue error rate to $\lvert \lambda_2 / \lambda_1 \rvert^{2k}$.
# - **Shifted inverse iteration** applies power iteration to $(\mathbf{A} - \sigma\mathbf{I})^{-1}$,
#   whose eigenvalues are $(\lambda_i - \sigma)^{-1}$, converging to the eigenvalue $\lambda_J$
#   nearest $\sigma$ at linear rate $\lvert \lambda_J - \sigma \rvert / \min_{i \neq J}\lvert \lambda_i - \sigma \rvert$
#   while reusing a single $\mathbf{L}\mathbf{U}$ factorisation of $\mathbf{A} - \sigma\mathbf{I}$.
# - **Rayleigh-quotient iteration (RQI)** updates the shift dynamically to the latest Rayleigh
#   quotient $\sigma_k = \mu_k$, achieving **cubic convergence** on symmetric matrices:
#
# $$
# \mu_k = \frac{(\mathbf{x}^{(k)})^{\mathsf{T}}\mathbf{A}\mathbf{x}^{(k)}}{(\mathbf{x}^{(k)})^{\mathsf{T}}\mathbf{x}^{(k)}}, \qquad (\mathbf{A} - \mu_k \mathbf{I})\mathbf{y}^{(k+1)} = \mathbf{x}^{(k)}, \qquad \lvert \mu_{k+1} - \lambda_J \rvert = \mathcal{O}\bigl(\lvert \mu_k - \lambda_J \rvert^3\bigr) \tag{6.1}
# $$
#
# ### Hessenberg Reduction, Wilkinson-Shifted QR, and Cyclic Jacobi
#
# Computing all eigenvalues via the plain recurrence $\mathbf{A} _ k = \mathbf{Q} _ k\mathbf{R} _ k$,
# $\mathbf{A} _ {k+1} = \mathbf{R} _ k\mathbf{Q} _ k = \mathbf{Q} _ k^{\ast}\mathbf{A} _ k\mathbf{Q} _ k$
# preserves spectra by unitary similarity but would cost $\mathcal{O}(n^3)$ per step and converge
# slowly when $\lvert \lambda_{i+1} / \lambda_i \rvert \approx 1$. Practical QR eigensolvers combine
# three enhancements:
#
# 1. **Pre-reduction to upper Hessenberg form:** $n - 2$ Householder reflections compute
#    $\mathbf{H} = \mathbf{Q} _ 0^{\ast}\mathbf{A}\mathbf{Q} _ 0$ with $h _ {ij} = 0$ for $i > j + 1$ in
#    $\frac{10}{3}n^3$ flops once; each subsequent Givens QR sweep on $\mathbf{H}$ preserves
#    Hessenberg structure in $\mathcal{O}(n^2)$ flops.
# 2. **Wilkinson shift:** Shifting by $\mu_k$, the eigenvalue of the trailing $2 \times 2$ block
#    $[h _ {m-1,m-1},\ h _ {m-1,m};\ h _ {m,m-1},\ h _ {m,m}]$ closer to $h _ {m,m}$,
#    drives the subdiagonal entry $h _ {m,m-1} \to 0$ quadratically (cubically for symmetric tridiagonal
#    matrices):
#
# $$
# \mathbf{H}_k - \mu_k \mathbf{I} = \mathbf{Q}_k\mathbf{R}_k, \qquad \mathbf{H}_{k+1} = \mathbf{R}_k\mathbf{Q}_k + \mu_k \mathbf{I} \tag{6.2}
# $$
#
# 3. **Deflation:** As soon as $\lvert h_{m,m-1} \rvert \le u(\lvert h_{m-1,m-1} \rvert + \lvert h_{m,m} \rvert)$,
#    $h_{m,m}$ is accepted as an eigenvalue and active size drops from $m$ to $m - 1$.
#
# For real symmetric $\mathbf{S} = \mathbf{S}^{\mathsf{T}}$, **cyclic Jacobi** applies plane rotations
# $\mathbf{J}(p, q, \theta)$ chosen so $(\mathbf{J}^{\mathsf{T}}\mathbf{S}\mathbf{J}) _ {pq} = 0$,
# reducing $\operatorname{off}(\mathbf{S}) ^2 = \sum _ {i \neq j} s _ {ij}^2$ strictly at every rotation
# and quadratically per full sweep while accumulating orthonormal eigenvectors directly.
#
# ### The Singular Value Decomposition, Eckart–Young Theorem, and PCA
#
# Every real matrix $\mathbf{A} \in \mathbb{R}^{m \times n}$ of rank $r \le \min(m, n)$ admits the
# thin Singular Value Decomposition (computed in `eigen.svd` via Hestenes one-sided Jacobi column
# orthogonalisation of $\mathbf{A}\mathbf{V} = \mathbf{U}\boldsymbol{\Sigma}$ ):
#
# $$
# \mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^{\mathsf{T}} = \sum_{j=1}^{\min(m,n)} \sigma_j \mathbf{u}_j \mathbf{v}_j^{\mathsf{T}}, \qquad \sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_{\min(m,n)} \ge 0 \tag{6.3}
# $$
#
# where $\mathbf{U}^{\mathsf{T}}\mathbf{U} = \mathbf{I}$ and $\mathbf{V}^{\mathsf{T}}\mathbf{V} = \mathbf{I}$.
# Equation (6.3) yields the $2$ norm condition number $\kappa_2(\mathbf{A}) = \sigma_1 / \sigma_{\min}$
# and the **Eckart–Young–Mirsky theorem**: the truncated sum
# $\mathbf{A} _ k = \sum _ {j=1}^{k} \sigma_j \mathbf{u} _ j \mathbf{v} _ j^{\mathsf{T}}$ is the best rank $k$
# approximation to $\mathbf{A}$ in both $2$ and Frobenius norms:
#
# $$
# \min_{\operatorname{rank}(\mathbf{B}) \le k} \lVert \mathbf{A} - \mathbf{B} \rVert_2 = \lVert \mathbf{A} - \mathbf{A}_k \rVert_2 = \sigma_{k+1}, \qquad \min_{\operatorname{rank}(\mathbf{B}) \le k} \lVert \mathbf{A} - \mathbf{B} \rVert_F = \sqrt{\sum_{j=k+1}^{\min(m,n)} \sigma_j^2} \tag{6.4}
# $$
#
# For $N_{\text{obs}}$ observations of $p$ sensors $\mathbf{X} \in \mathbb{R}^{N_{\text{obs}} \times p}$
# centred by column mean $\bar{\mathbf{x}}$, the SVD $\mathbf{X} - \mathbf{1}\bar{\mathbf{x}}^{\mathsf{T}} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^{\mathsf{T}}$
# diagonalises the sample covariance $\mathbf{C} = \frac{1}{N_{\text{obs}} - 1}\mathbf{V}\boldsymbol{\Sigma}^2\mathbf{V}^{\mathsf{T}}$
# without squaring $\kappa_2(\mathbf{X})$, giving principal loading directions $\mathbf{V}$ and
# explained variances $\sigma_j^2 / (N_{\text{obs}} - 1)$.
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $\lambda_j, \mathbf{v} _ j$ | Eigenvalue and associated eigenvector of $\mathbf{A}$ or $(\mathbf{K}, \mathbf{M})$ | Matrix units; $\omega_j^2$ in $\text{rad}^2/\text{s}^2$ for vibration |
# | $\mu_k, \sigma$ | Rayleigh quotient estimate and spectral shift | Same units as $\lambda$ |
# | $\mathbf{H}$ | Upper Hessenberg matrix ( $h_{ij} = 0$ for $i > j + 1$ ) | Unitarily similar to $\mathbf{A}$ |
# | $\sigma_j, \mathbf{u} _ j, \mathbf{v} _ j$ | Singular values and left/right singular vectors of $\mathbf{A}$ | $\sigma_1 \ge \dots \ge 0$; orthonormal columns |
# | $\mathbf{M}, \mathbf{K}, f_j$ | Floor mass matrix, storey stiffness matrix, and natural frequency $\omega_j / (2\pi)$ | $\text{kg}, \text{ N/m}, \text{ Hz}$ |
#
# ### Worked Arithmetic Example
#
# Compute by hand the Wilkinson shift and one Rayleigh-quotient error contraction on the symmetric
# $2 \times 2$ trailing block $\mathbf{B} = [3,\ 0.1;\ 0.1,\ 2]$:
#
# 1. **Exact eigenvalues and Wilkinson shift:**
#    Trace $\operatorname{tr}(\mathbf{B}) = 5$, determinant $\det(\mathbf{B}) = 6 - 0.01 = 5.99$,
#    and discriminant $\sqrt{(5/2)^2 - 5.99} = \sqrt{6.25 - 5.99} = \sqrt{0.26} \approx 0.50990195$.
#    Thus $\lambda_1 = 2.5 + 0.50990195 = 3.00990195$ and $\lambda_2 = 2.5 - 0.50990195 = 1.99009805$.
#    Because $b_{22} = 2$ is closer to $\lambda_2$ than to $\lambda_1$, Wilkinson's shift selects
#    $\mu = 1.99009805$, annihilating the subdiagonal entry in **one** shifted QR step on a $2 \times 2$
#    block (whereas Rayleigh shift $\mu = b_{22} = 2$ reduces $0.1$ to $\sim 0.1^3 = 10^{-3}$ ).
# 2. **Power versus inverse iteration convergence ratios:**
#    On spectrum $\{10, 9, 5, 3, 2, 1, -1, -4\}$, symmetric power iteration for $\lambda_1 = 10$ reduces Rayleigh-quotient error by
#    $(9 / 10)^2 = 0.81$ per step ( $\sim 160$ steps for 14 digits). Shifted inverse iteration at
#    $\sigma = 2.9$ targets $\lambda_4 = 3$ with nearest competitor $\lambda_5 = 2$, contracting
#    eigenvector error by $\lvert 3 - 2.9 \rvert / \lvert 2 - 2.9 \rvert = 0.1 / 0.9 = 1/9$ (and
#    symmetric Rayleigh error by $(1/9)^2 \approx 0.0123$ — nearly two digits per step).

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# Below we implement Wilkinson's $2 \times 2$ shift selection and one $\mathcal{O}(n^2)$ Givens QR
# similarity sweep on an upper Hessenberg matrix in pure NumPy, verifying step-for-step agreement
# with `eigen`.

# %%
def scratch_wilkinson_shift(B2: np.ndarray) -> float:
    """Eigenvalue of a real 2x2 trailing block B2 closer to B2[1, 1]."""
    a, b, c, d = float(B2[0, 0]), float(B2[0, 1]), float(B2[1, 0]), float(B2[1, 1])
    half_tr = 0.5 * (a + d)
    disc = np.sqrt(max(0.0, half_tr**2 - (a * d - b * c)))
    l1, l2 = half_tr + disc, half_tr - disc
    return l1 if abs(l1 - d) < abs(l2 - d) else l2


def scratch_hessenberg_qr_step(H: np.ndarray, mu: float) -> np.ndarray:
    """One O(n^2) Givens QR similarity step H <- R Q + mu I on upper Hessenberg H."""
    n = H.shape[0]
    R_mat = H - mu * np.eye(n)
    rotations = []
    for k in range(n - 1):
        a, b = R_mat[k, k], R_mat[k + 1, k]
        r = float(np.hypot(a, b))
        c, s = (1.0, 0.0) if r == 0.0 else (a / r, b / r)
        G = np.array([[c, s], [-s, c]])
        R_mat[k : k + 2, k:] = G @ R_mat[k : k + 2, k:]
        rotations.append((k, G))
    for k, G in rotations:
        R_mat[: k + 2, k : k + 2] = R_mat[: k + 2, k : k + 2] @ G.T
    return R_mat + mu * np.eye(n)


g3 = R(3)
Q8, _ = np.linalg.qr(g3.normal(size=(8, 8)))
S8 = Q8 @ np.diag([10.0, 9.0, 5.0, 3.0, 2.0, 1.0, -1.0, -4.0]) @ Q8.T

H8, Qh8 = eigen.hessenberg(S8)
mu_w1 = scratch_wilkinson_shift(H8[-2:, -2:])
H8_step1 = scratch_hessenberg_qr_step(H8, mu_w1)
assert np.allclose(H8_step1, eigen._givens_qr_step(H8.astype(complex), mu_w1).real, atol=1e-14)

H_curr = H8.copy()
sub_trace = [abs(float(H_curr[-1, -2]))]
for _ in range(3):
    mu_w = scratch_wilkinson_shift(H_curr[-2:, -2:])
    H_curr = scratch_hessenberg_qr_step(H_curr, mu_w)
    sub_trace.append(abs(float(H_curr[-1, -2])))

assert np.allclose(Qh8 @ H8 @ Qh8.T, S8, atol=1e-13)
assert np.max(np.abs(np.tril(H_curr, -2))) < 1e-14
assert np.allclose(np.sort(np.linalg.eigvalsh(H_curr)), np.sort(np.linalg.eigvalsh(S8)), atol=1e-13)
assert sub_trace[-1] < 1e-14

print(
    "Wilkinson-shifted Givens QR trailing subdiagonal |H[-1,-2]| over 3 sweeps: "
    + " -> ".join(f"{v:.2e}" for v in sub_trace)
)

# %% [markdown]
# > **Numerical Watch-Outs:**
# > - **Stopping power/inverse iteration on Rayleigh-quotient stagnation alone:** If $\mathbf{A}$ has
# >   opposite-sign dominant eigenvalues $+\lambda$ and $-\lambda$, $\mathbf{A}\mathbf{x}$ oscillates
# >   between two subspaces while the Rayleigh quotient can stall at a mixture value that is *not* an
# >   eigenvalue. Always verify the eigen-residual $\lVert \mathbf{A}\mathbf{x} - \mu\mathbf{x} \rVert_2$
# >   alongside $\lvert \mu_{k+1} - \mu_k \rvert$, just as `eigen.power_iteration` does.
# > - **Forming the Gram matrix A^T A to compute singular values:** Computing eigenvalues
# >   of $\mathbf{A}^{\mathsf{T}}\mathbf{A}$ squares all singular values to $\sigma_j^2$, flushing any
# >   singular value below $\sqrt{u} \sigma_1 \approx 10^{-8}\sigma_1$ into rounding noise. One-sided
# >   Jacobi (`eigen.svd`) works directly on columns of $\mathbf{A}$ without squaring $\kappa_2(\mathbf{A})$.
# > - **Near-singular shifted matrices at RQI convergence:** As $\mu_k \to \lambda_J$,
# >   $\mathbf{A} - \mu_k\mathbf{I}$ becomes conditioned like $\lvert \mu_k - \lambda_J \rvert^{-1}$;
# >   backward-stable Gaussian elimination ensures the rounding error points almost purely along the
# >   desired eigenvector $\mathbf{v} _ J$, so normalising $\mathbf{y}^{(k+1)}$ remains completely accurate.
#
# ## 4. Library Workflow and Publication Visuals
#
# ### Iteration Convergence, Shifted QR, Cyclic Jacobi, and Four-Storey Shear Building Modes
#
# We compare power iteration, shifted inverse iteration ( $\sigma = 2.9$ ), and Rayleigh-quotient
# iteration on `S8`, benchmark Wilkinson-shifted QR against unshifted QR and cyclic Jacobi, and solve
# the generalised vibration problem $\mathbf{K}\mathbf{v} = \omega^2\mathbf{M}\mathbf{v}$ for a
# four-storey shear building with floor masses
# $\mathbf{m} = [2.0, 2.0, 2.0, 1.5] \times 10^5\text{ kg}$ and inter-storey shear stiffnesses
# $\mathbf{k} = [4.0, 4.0, 3.0, 2.0] \times 10^8\text{ N/m}$.

# %%
pw_res = eigen.power_iteration(S8, tol=1e-14)
inv_res = eigen.inverse_iteration(S8, shift=2.9, tol=1e-14)
rqi_res = eigen.rayleigh_quotient_iteration(S8, x0=Q8[:, 3] + 0.25 * Q8[:, 4], tol=1e-14)

assert np.isclose(pw_res.x[0], 10.0, atol=1e-12)
assert np.isclose(inv_res.x[0], 3.0, atol=1e-12)
assert np.isclose(rqi_res.x[0], 3.0, atol=1e-13) and rqi_res.iterations <= 6

A10 = R(14).normal(size=(10, 10))
qr_res = eigen.qr_algorithm(A10, shift="wilkinson")
ref_eigs10 = np.linalg.eigvals(A10)
max_eig_dist = max(float(np.min(np.abs(ref_eigs10 - v))) for v in qr_res["eigenvalues"])
assert max_eig_dist < 1e-12

G5 = Q8[:5, :5] @ np.diag([5.0, 4.0, 3.0, 2.0, 1.0]) @ np.linalg.inv(Q8[:5, :5])
iters_unshifted = eigen.qr_algorithm(G5, shift="none")["iterations"]
iters_wilk = eigen.qr_algorithm(G5, shift="wilkinson")["iterations"]
assert iters_wilk < iters_unshifted / 10

jac_sym = eigen.jacobi_eigen(S8)
discs_S8 = eigen.gershgorin(S8)
assert np.allclose(jac_sym["eigenvalues"], [-4.0, -1.0, 1.0, 2.0, 3.0, 5.0, 9.0, 10.0], atol=1e-13)
for ev in jac_sym["eigenvalues"]:
    assert any(abs(ev - c_d) <= r_d + 1e-12 for c_d, r_d in discs_S8)

# Four-storey shear building modal analysis
m_floor = np.array([2.0, 2.0, 2.0, 1.5]) * 1e5  # kg
k_story = np.array([4.0, 4.0, 3.0, 2.0]) * 1e8  # N/m
n_fl = len(m_floor)
K_bldg = np.zeros((n_fl, n_fl))
for i in range(n_fl):
    K_bldg[i, i] += k_story[i]
    if i + 1 < n_fl:
        K_bldg[i, i] += k_story[i + 1]
        K_bldg[i, i + 1] = K_bldg[i + 1, i] = -k_story[i + 1]

Minv_half = np.diag(1.0 / np.sqrt(m_floor))
modal_jac = eigen.jacobi_eigen(Minv_half @ K_bldg @ Minv_half)
omega_rad = np.sqrt(modal_jac["eigenvalues"])
freq_hz = omega_rad / (2.0 * np.pi)
mode_shapes = Minv_half @ modal_jac["eigenvectors"]  # M-orthonormal: V^T M V = I

assert np.allclose(mode_shapes.T @ np.diag(m_floor) @ mode_shapes, np.eye(n_fl), atol=1e-12)
assert np.allclose(mode_shapes.T @ K_bldg @ mode_shapes, np.diag(modal_jac["eigenvalues"]), rtol=1e-12)

mode_rows = [
    (j + 1, float(freq_hz[j]), float(1.0 / freq_hz[j]), *(mode_shapes[:, j] / np.max(np.abs(mode_shapes[:, j]))))
    for j in range(n_fl)
]
table(mode_rows, ["Mode", "Freq f_j (Hz)", "Period T_j (s)", "Floor 1", "Floor 2", "Floor 3", "Roof (Floor 4)"], fmt="%.3f")
print(
    f"\nQR iterations on [5,4,3,2,1] spectrum: unshifted = {iters_unshifted}, Wilkinson-shifted = {iters_wilk} "
    f"| 10x10 nonsymmetric max |QR - LAPACK| = {max_eig_dist:.2e}"
)

# %% [markdown]
# #### How to Read the Four-Storey Shear Building Modal Table
#
# - **`Freq f_j (Hz)` and `Period T_j (s)`:** Fundamental sway occurs at `2.496 Hz` (period `0.401 s`),
#   sitting directly inside the `1–3 Hz` acceleration amplification plateau of stiff-soil earthquake
#   response spectra; higher modes rise to `6.266 Hz`, `9.342 Hz`, and `12.422 Hz`.
# - **Sign changes across `Floor 1 .. Roof`:** Mode 1 displaces every floor in phase (`+0.298` to
#   `+1.000` at the lighter roof); Mode 2 exhibits one nodal zero-crossing between Floor 3 and Floor 4 (Roof);
#   Mode 3 exhibits two sign reversals; and Mode 4 alternates sign at every storey — the classical
#   Sturm oscillation property of symmetric tridiagonal spring–mass chains.

# %%
fig, axes = figure(1, 2)

# Panel (a): Power, shifted inverse, and cubic RQI eigenvalue error decay
err_pw = np.maximum(np.abs(np.array(pw_res.history) - 10.0), 1e-16)
err_inv = np.maximum(np.abs(np.array(inv_res.history) - 3.0), 1e-16)
err_rqi = np.maximum(np.abs(np.array(rqi_res.history) - 3.0), 1e-16)

axes[0].semilogy(range(min(45, len(err_pw))), err_pw[:45], "-", color=COLORS["muted"], lw=1.7, label=f"Power ($0.81^k$, {pw_res.iterations} steps)")
axes[0].semilogy(range(len(err_inv)), err_inv, "s--", color=COLORS["cobalt"], ms=4.2, label=f"Inverse, $\\sigma=2.9$ ({inv_res.iterations} steps)")
axes[0].semilogy(range(len(err_rqi)), err_rqi, "o-", color=COLORS["crimson"], ms=4.8, label=f"Rayleigh quotient ({rqi_res.iterations} steps)")
axes[0].set_xlabel("Iteration index $k$ (-)")
axes[0].set_ylabel("Eigenvalue error $|\\mu_k - \\lambda|$ (-)")
axes[0].set_xlim(0, 32)
axes[0].set_ylim(3e-17, 300.0)
axes[0].legend(loc="upper right", fontsize=7.4)
panel_label(axes[0], "(a)", "Linear vs cubic vector iteration")

# Panel (b): Normalised horizontal sway mode shapes of the four-storey shear building
floors = np.arange(n_fl + 1)
cols_mode = palette(n_fl)
mks_mode = ("o-", "s--", "^-.", "D:")
axes[1].axvline(0.0, color=COLORS["ice"], lw=1.2)
for j in range(n_fl):
    v_norm = mode_shapes[:, j] / np.max(np.abs(mode_shapes[:, j]))
    if v_norm[-1] < 0:
        v_norm = -v_norm
    axes[1].plot(np.r_[0.0, v_norm], floors, mks_mode[j], color=cols_mode[j], ms=4.6, label=f"Mode {j + 1} ({freq_hz[j]:.2f} Hz)")
axes[1].set_xlabel("Normalised floor sway displacement (-)")
axes[1].set_ylabel("Floor level (-)")
axes[1].set_yticks(floors, ["Ground", "1", "2", "3", "4 (Roof)"])
axes[1].set_xlim(-1.22, 1.22)
axes[1].set_ylim(-0.18, 5.25)
axes[1].legend(loc="upper left", ncol=2, fontsize=7.1)
panel_label(axes[1], "(b)", "Shear building sway mode shapes")

show_figure(fig, "ch06_eigen_convergence_and_building_modes")

# %% [markdown]
# **Figure 6.1.** (a) Linear power/inverse iteration versus cubic Rayleigh-quotient eigenvalue convergence on a symmetric stiffness matrix. (b) First four lateral sway mode shapes of a four-storey shear building.
#
# ### The SVD: Eckart–Young Field Compression and Multi-Sensor PCA
#
# Finally we apply `eigen.svd` to two rectangular benchmarks: (1) a smooth but non-separable
# $60 \times 80$ two-dimensional physical field
# $F(x, y) = \bigl[1 + 10((x - 0.5)^2 + (y - 0.4)^2)\bigr]^{-1} + \exp\bigl[-((x - 0.3)^2 + (y - 0.7)^2 + 1.4(x - 0.3)(y - 0.7))/0.02\bigr]$,
# verifying Eckart–Young equality $\lVert \mathbf{F} - \mathbf{F} _ k \rVert_2 = \sigma_{k+1}$ across
# truncation ranks $k$; and (2) a 500-sample, 6-channel sensor array driven by two underlying harmonic
# oscillations ( $\sin t$ and $0.4\cos 3t$ ) corrupted by Gaussian noise ( $\sigma = 0.05$ ), extracting
# variance ratios via `eigen.pca`.

# %%
xg = np.linspace(0.0, 1.0, 60)
yg = np.linspace(0.0, 1.0, 80)
Xg, Yg = np.meshgrid(xg, yg, indexing="ij")
F_field = 1.0 / (1.0 + 10.0 * ((Xg - 0.5) ** 2 + (Yg - 0.4) ** 2)) + np.exp(
    -((Xg - 0.3) ** 2 + (Yg - 0.7) ** 2 + 1.4 * (Xg - 0.3) * (Yg - 0.7)) / 0.02
)

U_f, s_f, Vt_f = eigen.svd(F_field)
assert np.allclose(U_f @ np.diag(s_f) @ Vt_f, F_field, atol=1e-12)

ranks_test = [1, 2, 4, 8, 12, 16, 20]
ey_errors = []
for k_r in ranks_test:
    Fk = eigen.low_rank(F_field, k_r)
    err2 = float(np.linalg.norm(F_field - Fk, 2))
    ey_errors.append(err2)
    assert np.isclose(err2, s_f[k_r], rtol=1e-10, atol=1e-13)

# Multi-sensor PCA benchmark: 6 sensors measuring 2 latent vibration modes + noise
g_pca = R(21)
t_sens = np.linspace(0.0, 10.0, 500)
latent_true = np.column_stack([np.sin(t_sens), 0.4 * np.cos(3.0 * t_sens)])
mixing_mat = g_pca.normal(size=(2, 6))
X_sens = latent_true @ mixing_mat + 0.05 * g_pca.normal(size=(500, 6))
pca_res = eigen.pca(X_sens)

two_comp_var = float(pca_res["explained_ratio"][:2].sum())
assert two_comp_var > 0.99
assert float(pca_res["explained_ratio"][2:].max()) < 0.005

svd_rows = [
    (k_r, k_r * (60 + 80 + 1), 100.0 * k_r * 141 / F_field.size, err, float(s_f[k_r]))
    for k_r, err in zip((1, 4, 8, 12, 16), [ey_errors[ranks_test.index(k)] for k in (1, 4, 8, 12, 16)])
]
table(
    svd_rows,
    ["Rank k", "Stored floats", "Storage (% of 4800)", "||F - F_k||_2", "Next singular value s_{k+1}"],
    fmt="%.3e",
)
print(
    f"\nHilbert H_6 2-norm condition number via eigen.cond2: {eigen.cond2(la.hilbert(6)):.4e} (NumPy: {np.linalg.cond(la.hilbert(6)):.4e})\n"
    f"6-sensor PCA explained variance ratios: {np.round(pca_res['explained_ratio'], 4).tolist()} "
    f"(first 2 PCs capture {100.0 * two_comp_var:.2f} %)"
)

# %%
fig, axes = figure(1, 2)

# Panel (a): Singular value spectrum of F_field and exact Eckart-Young rank-k 2-norm errors
axes[0].semilogy(np.arange(1, 26), s_f[:25], "-", color=COLORS["cobalt"], lw=1.7, label="Singular values $\\sigma_j$")
axes[0].semilogy(
    np.array(ranks_test) + 1,
    ey_errors,
    "o",
    color=COLORS["crimson"],
    ms=5.2,
    label="Measured $\\|\\mathbf{F} - \\mathbf{F}_k\\|_2$ at $j = k+1$",
)
axes[0].set_xlabel("Singular value index $j$ (-)")
axes[0].set_ylabel("Singular value or $2$-norm error (-)")
axes[0].set_xlim(0.5, 25.5)
axes[0].set_ylim(1e-13, 1e2)
axes[0].legend(loc="upper right", fontsize=7.4)
panel_label(axes[0], "(a)", "Eckart-Young low-rank field compression")

# Panel (b): 6-sensor PCA explained-variance scree profile (signal subspace vs noise floor)
pc_idx = np.arange(1, 7)
pct_var = 100.0 * pca_res["explained_ratio"]
cum_var = np.cumsum(pct_var)
bar_colors = [COLORS["cobalt"] if j < 2 else COLORS["muted"] for j in range(6)]
axes[1].bar(pc_idx, pct_var, color=bar_colors, width=0.58, edgecolor=COLORS["ink"], lw=0.5, label="Individual PC variance (%)")
axes[1].plot(pc_idx, cum_var, "o--", color=COLORS["crimson"], ms=4.5, lw=1.6, label="Cumulative variance (%)")
axes[1].set_xlabel("Principal component index $j$ (-)")
axes[1].set_ylabel("Explained variance (% of total)")
axes[1].set_xticks(pc_idx)
axes[1].set_ylim(0.0, 108.0)
axes[1].legend(loc="center right", fontsize=7.5)
panel_label(axes[1], "(b)", "Six-sensor PCA variance separation")

show_figure(fig, "ch06_svd_eckart_young_and_sensor_pca")

# %% [markdown]
# **Figure 6.2.** (a) Singular-value spectrum and exact Eckart–Young spectral 2-norm truncation error $\lVert \mathbf{F} - \mathbf{F} _ k \rVert_2 = \sigma _ {k+1}$ for low-rank field reconstructions. (b) Principal-component variance separation across a correlated six-sensor structural array.
#
# ### How to Read Figures 6.1 and 6.2
#
# - **Figure 6.1(a) — Single-vector eigenvalue iteration rates:** Symmetric power iteration (grey solid)
#   descends linearly on semi-log axes at $(9/10)^2 = 0.81$ per step. Fixing a shift $\sigma = 2.9$
#   near $\lambda = 3$ (cobalt squares) accelerates linear decay to $(0.1/0.9)^2 \approx 0.0123$ per
#   step (9 steps to $10^{-14}$ ), while updating $\sigma_k = \mu_k$ in Rayleigh-quotient iteration
#   (crimson circles) curves downward cubically (`5.9e-2 -> 2.4e-4 -> 1.5e-11 -> 1.3e-15` in 4 steps).
# - **Figure 6.1(b) — Four-storey shear building sway modes:** Each curve connects the fixed ground node
#   ( $u_0 = 0$ ) to the four mass-orthogonal floor displacements normalised to unit peak amplitude,
#   showing fundamental in-phase drift at $2.50\text{ Hz}$ and higher-mode nodal reversals up to
#   $12.42\text{ Hz}$.
# - **Figure 6.2(a) — Eckart–Young low-rank compression:** The solid cobalt curve plots the decaying
#   singular values $\sigma_1, \dots, \sigma _ {25}$ of the $60 \times 80$ field $\mathbf{F}$; every
#   measured $2$ norm truncation error $\lVert \mathbf{F} - \mathbf{F} _ k \rVert_2$ (crimson circles
#   plotted at index $j = k + 1$ ) lands directly on $\sigma _ {k+1}$, delivering $1.6 \times 10^{-6}$
#   accuracy at rank $16$ using $47\text{ \%}$ of the original array floats.
# - **Figure 6.2(b) — Six-sensor PCA scree and cumulative variance:** PCs 1 and 2 (cobalt bars) capture
#   $93.8\text{ \%}$ and $6.0\text{ \%}$ ( $99.8\text{ \%}$ cumulative, crimson dashed curve), cleanly
#   isolating the two physical harmonic drivers from the four $\approx 0.05\text{--}0.06\text{ \%}$ noise-floor
#   components (grey bars).
#
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Practical Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical / Algorithmic Cause | Numerical Consequence | Preventive Action / Diagnostic Check |
# | :--- | :--- | :--- | :--- |
# | **Unshifted QR stagnation on equal-modulus pairs** | Real matrix has complex-conjugate pair $\lambda = r e^{\pm i\theta}$ or $\pm\lambda$ | Unshifted real QR never splits equal-modulus eigenvalues into $1 \times 1$ blocks | Use Wilkinson shifts in complex arithmetic (`eigen.qr_algorithm`) or Francis double-shift real Schur form |
# | **RQI jumping to the wrong mode** | Starting vector $\mathbf{x} _ 0$ is far from target mode, so initial $\mu_0$ lands near a different $\lambda_m$ | Cubic attraction locks rapidly onto $\lambda_m$ instead of desired $\lambda_J$ | Run 2–3 fixed-shift inverse iterations at target $\sigma$ before switching on dynamic Rayleigh shifts |
# | **Normal-matrix PCA (`X.T @ X`) loss of small singular modes** | Computing `eig(X.T @ X)` instead of `svd(X - mu)` | Condition number squares ( $\kappa^2$ ), corrupting minor variance components below $\sqrt{u}\sigma_1$ | Always compute PCA directly from the thin SVD of the mean-centred data matrix (`eigen.pca`) |
# | **Forgetting mass-matrix rescaling on mode shapes** | Plotting eigenvectors $\mathbf{w}$ of $\mathbf{M}^{-1/2}\mathbf{K}\mathbf{M}^{-1/2}$ directly as physical displacements | Mode amplitudes at light roof floors are underestimated by $\sqrt{m_i}$ | Transform back via $\mathbf{v} = \mathbf{M}^{-1/2}\mathbf{w}$ (or $\mathbf{L} _ M^{-\mathsf{T}}\mathbf{w}$ for general Cholesky $\mathbf{M} = \mathbf{L} _ M\mathbf{L} _ M^{\mathsf{T}}$ ) |
#
# ### Key Takeaways
#
# - **Shifts turn slow linear iteration into rapid convergence:** Fixed-shift inverse iteration targets
#   any interior frequency with one $\mathbf{L}\mathbf{U}$ factorisation; dynamic Rayleigh shifts and
#   Wilkinson QR shifts achieve quadratic-to-cubic deflation after $\mathcal{O}(n^3)$ Hessenberg
#   pre-reduction.
# - **Symmetry guarantees real spectra and orthogonal modes:** Symmetric and generalised SPD structural
#   systems admit complete bases of real natural frequencies and $\mathbf{M}$ orthogonal mode shapes.
# - **The SVD is the universal diagnostic for rank and data geometry:** Singular values determine
#   $\kappa_2(\mathbf{A})$, constructive rank $k$ optimal compression error $\sigma_{k+1}$, and
#   noise-separated principal components.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: Why do eigensolvers reduce a dense n x n matrix to upper Hessenberg form before running QR iterations instead of applying QR directly to the dense matrix?</strong></summary>
#
# One QR factorisation of a dense $n \times n$ matrix costs $\mathcal{O}(n^3)$ flops, and finding all
# $n$ eigenvalues requires $\mathcal{O}(n)$ QR iterations, which would total $\mathcal{O}(n^4)$ flops.
# Householder reduction to upper Hessenberg form costs $\frac{10}{3}n^3$ flops *once*, preserves all
# eigenvalues by orthogonal similarity, and is invariant under QR steps — each Hessenberg QR step
# requires only $n - 1$ Givens rotations costing $\mathcal{O}(n^2)$ flops, keeping the entire
# $n$ eigenvalue solve at $\mathcal{O}(n^3)$.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: Suppose a 100 × 100 matrix A has singular values σⱼ = 2⁻⁽ʲ⁻¹⁾ for j = 1, 2, …, 100. What is its 2-norm condition number, and what rank k is required for a 2-norm low-rank approximation error below 10⁻⁶?</strong></summary>
#
# Here $\sigma_1 = 2^0 = 1$ and $\sigma_{100} = 2^{-99} \approx 1.58 \times 10^{-30}$, so
# $\kappa_2(\mathbf{A}) = \sigma_1 / \sigma_{100} = 2^{99} \approx 6.34 \times 10^{29}$ (numerically
# rank-deficient in double precision). By the Eckart–Young theorem, the rank $k$ approximation error
# in the $2$ norm equals the $(k + 1)\text{-th}$ singular value $\sigma _ {k+1} = 2^{-k}$. Solving
# $2^{-k} < 10^{-6}$ gives $k > 6 / \log_{10} 2 \approx 19.93$, so rank $k = 20$ suffices
# ( $2^{-20} \approx 9.54 \times 10^{-7}$ ).
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: When solving the structural vibration problem K v = ω² M v with non-uniform floor masses M = diag(m₁, …, mₙ), are the physical mode shapes vᵢ orthogonal in the standard Euclidean dot product vᵢᵀ vⱼ?</strong></summary>
#
# No. The eigenvectors $\mathbf{w} _ i$ of the symmetrised matrix $\mathbf{M}^{-1/2}\mathbf{K}\mathbf{M}^{-1/2}$
# satisfy standard Euclidean orthonormality $\mathbf{w} _ i^{\mathsf{T}}\mathbf{w} _ j = \delta_{ij}$.
# Since physical displacements are $\mathbf{v} _ i = \mathbf{M}^{-1/2}\mathbf{w} _ i$, substituting
# $\mathbf{w} _ i = \mathbf{M}^{1/2}\mathbf{v} _ i$ yields **mass orthonormality**
# $\mathbf{v} _ i^{\mathsf{T}}\mathbf{M}\mathbf{v} _ j = \delta_{ij}$ and stiffness orthogonality
# $\mathbf{v} _ i^{\mathsf{T}}\mathbf{K}\mathbf{v} _ j = \omega_i^2 \delta_{ij}$, whereas
# $\mathbf{v} _ i^{\mathsf{T}}\mathbf{v} _ j \neq 0$ whenever floor masses differ.
# </details>
#
# ## 6. Exercises and References
#
# Complete worked solutions with verification assertions and diagnostic plots are available in
# [Worked Solutions](../solutions/06_solutions.ipynb).
#
# 1. **[Verify] Tuned mass damper frequency splitting on the four-storey shear building:**
#    Attach a rooftop tuned mass damper (5th degree of freedom connected to Floor 4) with mass
#    $m_d = 0.05 m_4 = 7.5 \times 10^3\text{ kg}$ and spring stiffness $k_d = m_d (2\pi f_1)^2$ tuned
#    to the bare building's first natural frequency $f_1 \approx 2.496\text{ Hz}$. Assemble the
#    $5 \times 5$ mass and stiffness matrices, compute all five natural frequencies and mode shapes via
#    `eigen.jacobi_eigen`, verify quantitatively that $f_1$ splits into a pair of frequencies
#    straddling $f_1$ ( $f_{\text{low}} < f_1 < f_{\text{high}}$ ) while higher modes shift by less than
#    $1\text{ \%}$, and interpret the in-phase and anti-phase damper motion.
# 2. **[Diagnose] SVD signal-versus-noise threshold and optimal rank truncation on a noisy 2D field:**
#    Add zero-mean Gaussian noise of standard deviation $\sigma_{\text{noise}} = 0.01$ (`R(1).normal`)
#    to the chapter's $60 \times 80$ smooth field $\mathbf{F}$. Compute the singular values of
#    $\mathbf{F} _ {\text{noisy}}$ via `eigen.svd`, use the random-matrix spectral-norm threshold
#    $\tau = \sigma_{\text{noise}}(\sqrt{60} + \sqrt{80})$ to select the signal rank $k^{\ast}$, and
#    verify that `eigen.low_rank(F_noisy, k_star)` reduces the root-mean-square error against the
#    noiseless field $\mathbf{F}$ by more than $50\text{ \%}$ compared with the raw noisy data.
# 3. **[Extend] Generalised shifted inverse iteration for targeted structural modes:**
#    Implement a standalone function `generalised_inverse_iteration(K, M, shift_omega2, tol=1e-13)`
#    that factors $\mathbf{K} - \sigma\mathbf{M}$ once with `linalg.lu`, iterates
#    $(\mathbf{K} - \sigma\mathbf{M})\mathbf{y} = \mathbf{M}\mathbf{x}$ via `linalg.lu_solve`,
#    normalises in the mass inner product $\mathbf{x} \leftarrow \mathbf{y} / (\mathbf{y}^{\mathsf{T}}\mathbf{M}\mathbf{y})^{1/2}$,
#    and returns the generalised Rayleigh quotient
#    $\lambda = (\mathbf{x}^{\mathsf{T}}\mathbf{K}\mathbf{x}) / (\mathbf{x}^{\mathsf{T}}\mathbf{M}\mathbf{x})$.
#    Target the building's second mode using shift $\sigma = (2\pi \times 6.0\text{ Hz})^2$ and assert
#    agreement with `eigen.jacobi_eigen` to $10^{-12}\text{ Hz}$.
#
# ### References
#
# - Eckart, C., & Young, G. (1936). The approximation of one matrix by another of lower rank.
#   *Psychometrika*, 1(3), 211–218.
# - Francis, J. G. F. (1961). The QR transformation: A unitary analogue to the LR transformation.
#   *The Computer Journal*, 4(3), 265–271.
# - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed., Chs. 7 and 8). Johns
#   Hopkins University Press.
# - Parlett, B. N. (1998). *The Symmetric Eigenvalue Problem*. SIAM.
# - Trefethen, L. N., & Bau, D. (1997). *Numerical Linear Algebra* (Lectures 4, 5, and 24–31). SIAM.
