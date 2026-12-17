# %% [markdown]
# # 06 · Worked Solutions — Eigenvalue Problems and the Singular Value Decomposition
#
# These self-study worked solutions accompany the three end-of-chapter exercises in
# [Chapter 06](../notebooks/06_eigenvalues_and_the_svd.ipynb). Each solution sets out the physical
# motivation, derives the coupled algebraic equations, executes verified Python computations with
# explicit `assert` checks, and walks through the numerical tables and diagnostic verification figure.

# %%
from engnumeric import eigen, linalg as la

m_floor = np.array([2.0, 2.0, 2.0, 1.5]) * 1e5
k_story = np.array([4.0, 4.0, 3.0, 2.0]) * 1e8


def assemble_chain_stiffness(springs: np.ndarray) -> np.ndarray:
    """Assemble tridiagonal stiffness matrix of a serial spring-mass shear chain."""
    n = len(springs)
    K = np.zeros((n, n))
    for i in range(n):
        K[i, i] += springs[i]
        if i + 1 < n:
            K[i, i] += springs[i + 1]
            K[i, i + 1] = K[i + 1, i] = -springs[i + 1]
    return K


def solve_chain_modes(masses: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return natural frequencies (Hz) and M-orthonormal mode shapes via cyclic Jacobi."""
    Mh = np.diag(1.0 / np.sqrt(masses))
    ev = eigen.jacobi_eigen(Mh @ K @ Mh)
    return np.sqrt(ev["eigenvalues"]) / (2.0 * np.pi), Mh @ ev["eigenvectors"]

# %% [markdown]
# ## Exercise 1 — [Verify] Tuned Mass Damper Frequency Splitting on the Four-Storey Shear Building
#
# ### Problem Goal and Engineering Strategy
#
# We mount a tuned mass damper (TMD) on Floor 4 with mass $m_d = 0.05 m_4 = 7.5 \times 10^3\text{ kg}$
# and spring stiffness $k_d = m_d \omega_1^2$ matched to the bare building's fundamental angular
# frequency $\omega_1 = 2\pi f_1$, solve the enlarged $5 \times 5$ generalised eigenproblem, and
# examine how resonant modal coupling splits $f_1$ into an in-phase/anti-phase doublet while leaving
# modes $2..4$ nearly unperturbed.
#
# ### Step-by-Step Mathematical Derivation
#
# Projecting the building onto its mass-normalised fundamental mode $\boldsymbol{\phi} _ 1$
# ( $\boldsymbol{\phi} _ 1^{\mathsf{T}}\mathbf{M}\boldsymbol{\phi} _ 1 = 1$, roof amplitude $\phi _ {1,4}$ )
# reduces the coupled building-plus-TMD system near $\omega_1$ to an effective two-oscillator system
# with effective mass ratio $\mu _ {\text{eff}} = m_d \phi _ {1,4}^2$:
#
# $$
# \det\begin{bmatrix} \omega_1^2 + \mu_{\text{eff}}\omega_1^2 - \omega^2 & -\sqrt{\mu_{\text{eff}}}\omega_1^2 \\ -\sqrt{\mu_{\text{eff}}}\omega_1^2 & \omega_1^2 - \omega^2 \end{bmatrix} = 0 \implies \frac{\omega_{\pm}}{\omega_1} \approx 1 \pm \frac{1}{2}\sqrt{\mu_{\text{eff}}}
# $$
#
# Here $\phi _ {1,4}^2 m_d \approx 0.021$, predicting a symmetric split of $\pm \frac{1}{2}\sqrt{0.021} \approx \pm 7.2\text{ \%}$
# around $f_1 = 2.496\text{ Hz}$ (to $\approx 2.32\text{ Hz}$ and $2.68\text{ Hz}$ ), with the lighter
# TMD mass undergoing several times the roof's horizontal excursion so a dashpot attached across $k_d$
# dissipates wind or seismic energy efficiently.

# %%
K4 = assemble_chain_stiffness(k_story)
f_bare, S_bare = solve_chain_modes(m_floor, K4)

m_tmd = 0.05 * m_floor[-1]
k_tmd = m_tmd * ((2.0 * np.pi * f_bare[0]) ** 2)
M5 = np.r_[m_floor, m_tmd]
K5 = assemble_chain_stiffness(np.r_[k_story, k_tmd])
f_tmd, S_tmd = solve_chain_modes(M5, K5)

# Verify frequency splitting around f_bare[0] and < 1 % perturbation of higher modes
assert f_tmd[0] < 0.95 * f_bare[0] and f_tmd[1] > 1.05 * f_bare[0]
assert np.all(np.abs(f_tmd[2:] - f_bare[1:]) / f_bare[1:] < 0.005)
amp_ratio_mode1 = abs(S_tmd[4, 0] / S_tmd[3, 0])
amp_ratio_mode2 = abs(S_tmd[4, 1] / S_tmd[3, 1])
assert amp_ratio_mode1 > 4.0 and amp_ratio_mode2 > 4.0

tmd_rows = [
    ("Bare 4-storey", f_bare[0], np.nan, f_bare[1], f_bare[2], f_bare[3]),
    ("With rooftop TMD", f_tmd[0], f_tmd[1], f_tmd[2], f_tmd[3], f_tmd[4]),
]
table(tmd_rows, ["Configuration", "Mode 1a (Hz)", "Mode 1b (Hz)", "Mode 2 (Hz)", "Mode 3 (Hz)", "Mode 4 (Hz)"], fmt="%.3f")
print(
    f"\nDamper-to-roof displacement magnification: {amp_ratio_mode1:.2f}x (in-phase {f_tmd[0]:.3f} Hz) "
    f"and {amp_ratio_mode2:.2f}x (anti-phase {f_tmd[1]:.3f} Hz)"
)

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# Adding a TMD weighing only $1.0\text{ \%}$ of the total building mass splits the single `2.496 Hz`
# resonance into `2.320 Hz` (damper moving $7.38\times$ the roof amplitude in phase) and `2.678 Hz`
# (damper moving $6.60\times$ the roof amplitude in anti-phase), while modes $2..4$ (`6.266, 9.342, 12.422 Hz`)
# shift by at most `0.013 Hz` because their frequencies lie far off TMD resonance.
#
# ---
#
# ## Exercise 2 — [Diagnose] SVD Signal-versus-Noise Threshold and Optimal Rank Truncation
#
# ### Problem Goal and Engineering Strategy
#
# We corrupt the chapter's $60 \times 80$ field $\mathbf{F}$ with independent Gaussian noise
# $\mathbf{E} \sim \mathcal{N}(0, \sigma_{\text{noise}}^2)$ ( $\sigma_{\text{noise}} = 0.01$ ), inspect
# the singular value knee where exponentially decaying signal modes hit the random-matrix noise floor,
# truncate at the Marchenko–Pastur threshold $\tau = \sigma_{\text{noise}}(\sqrt{m} + \sqrt{n})$, and
# quantify RMS denoising gain.
#
# ### Step-by-Step Mathematical Derivation
#
# By Weyl's perturbation inequality for singular values,
# $\lvert \sigma_j(\mathbf{F} + \mathbf{E}) - \sigma_j(\mathbf{F}) \rvert \le \lVert \mathbf{E} \rVert_2$.
# For an $m \times n$ matrix of independent $\mathcal{N}(0, \sigma_{\text{noise}}^2)$ entries, the
# Marchenko–Pastur / Gordon upper bound places the largest pure-noise singular value near
#
# $$
# \lVert \mathbf{E} \rVert_2 \approx \sigma_{\text{noise}}\bigl(\sqrt{m} + \sqrt{n}\bigr)
# $$
#
# Any singular triplet with $\sigma_j(\mathbf{F} _ {\text{noisy}}) > \tau$ carries dominant physical
# signal, whereas components $j > k^{\ast}$ are dominated by isotropic noise. Discarding those
# $r - k^{\ast}$ noisy subspaces removes $(m n - k^{\ast}(m + n - k^{\ast})) / (m n)$ of the noise
# variance while incurring only $\mathcal{O}(\sigma _ {k^{\ast}+1}^2)$ signal truncation bias.

# %%
xg = np.linspace(0.0, 1.0, 60)
yg = np.linspace(0.0, 1.0, 80)
Xg, Yg = np.meshgrid(xg, yg, indexing="ij")
F_clean = 1.0 / (1.0 + 10.0 * ((Xg - 0.5) ** 2 + (Yg - 0.4) ** 2)) + np.exp(
    -((Xg - 0.3) ** 2 + (Yg - 0.7) ** 2 + 1.4 * (Xg - 0.3) * (Yg - 0.7)) / 0.02
)
sigma_noise = 0.01
F_noisy = F_clean + sigma_noise * R(1).normal(size=F_clean.shape)

_, s_clean, _ = eigen.svd(F_clean)
_, s_noisy, _ = eigen.svd(F_noisy)
tau_mp = sigma_noise * (np.sqrt(60.0) + np.sqrt(80.0))
k_star = int(np.sum(s_noisy > tau_mp))
F_denoised = eigen.low_rank(F_noisy, k_star)

rms_raw = float(np.sqrt(np.mean((F_noisy - F_clean) ** 2)))
rms_svd = float(np.sqrt(np.mean((F_denoised - F_clean) ** 2)))

assert 4 <= k_star <= 9
assert rms_svd < 0.50 * rms_raw

print(
    f"Marchenko-Pastur noise threshold tau = {tau_mp:.4f} -> selected rank k* = {k_star}\n"
    f"RMS error vs clean truth: raw noisy field = {rms_raw:.5f}, rank-{k_star} SVD = {rms_svd:.5f} "
    f"({100.0 * (1.0 - rms_svd / rms_raw):.1f} % noise reduction)"
)

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# At $\sigma_{\text{noise}} = 0.01$, the spectral noise threshold $\tau = 0.01(\sqrt{60} + \sqrt{80}) = 0.1669$
# selects $k^{\ast} = 7$ coherent spatial modes and rejects the remaining 53 noise-dominated modes,
# cutting the RMS field error from `0.01000` down to `0.00451` ( $54.9\text{ \%}$ RMS reduction).
#
# ---
#
# ## Exercise 3 — [Extend] Generalised Shifted Inverse Iteration for Targeted Structural Modes
#
# ### Problem Goal and Engineering Strategy
#
# We write `generalised_inverse_iteration(K, M, shift_omega2, tol=1e-13)` in pure NumPy + `linalg.lu`
# without forming $\mathbf{M}^{-1/2}$, extract the bare building's second mode near $6.0\text{ Hz}$
# using a single LU factorisation, and display our TMD splitting and noisy-field singular spectrum in
# a two-panel verification figure.
#
# ### Step-by-Step Mathematical Derivation
#
# Rewriting $\mathbf{K}\mathbf{v} = \lambda\mathbf{M}\mathbf{v}$ as
# $(\mathbf{K} - \sigma\mathbf{M})\mathbf{v} = (\lambda - \sigma)\mathbf{M}\mathbf{v}$ gives the
# inverse operator $(\mathbf{K} - \sigma\mathbf{M})^{-1}\mathbf{M}\mathbf{v} = (\lambda - \sigma)^{-1}\mathbf{v}$.
# Factoring $\mathbf{P}(\mathbf{K} - \sigma\mathbf{M}) = \mathbf{L}\mathbf{U}$ once, each step computes
# $\mathbf{y} = (\mathbf{K} - \sigma\mathbf{M})^{-1}(\mathbf{M}\mathbf{x})$, normalises
# $\mathbf{x} \leftarrow \mathbf{y} / \sqrt{\mathbf{y}^{\mathsf{T}}\mathbf{M}\mathbf{y}}$, and evaluates
# the generalised Rayleigh quotient $\mu = \mathbf{x}^{\mathsf{T}}\mathbf{K}\mathbf{x}$, converging at
# squared linear rate $\lvert \lambda_2 - \sigma \rvert^2 / \min_{j \neq 2}\lvert \lambda_j - \sigma \rvert^2$.

# %%
def generalised_inverse_iteration(K: np.ndarray, M: np.ndarray, shift_omega2: float, tol: float = 1e-13, maxiter: int = 100) -> dict:
    """Target the generalised eigenpair (lambda, x) of K x = lambda M x nearest shift_omega2."""
    fact = la.lu(K - shift_omega2 * M)
    x = np.ones(K.shape[0], dtype=float)
    x /= np.sqrt(float(x @ M @ x))
    lam = float(x @ K @ x)
    for k in range(1, maxiter + 1):
        y = la.lu_solve(fact, M @ x)
        x_new = y / np.sqrt(float(y @ M @ y))
        lam_new = float(x_new @ K @ x_new)
        res_norm = float(np.linalg.norm(K @ x_new - lam_new * (M @ x_new)) / np.linalg.norm(K @ x_new))
        if abs(lam_new - lam) <= tol * abs(lam_new) and res_norm <= 10.0 * tol:
            return {"omega2": lam_new, "freq_hz": np.sqrt(lam_new) / (2.0 * np.pi), "mode": x_new, "iterations": k}
        x, lam = x_new, lam_new
    raise RuntimeError("Generalised inverse iteration did not converge")


M4_mat = np.diag(m_floor)
sigma_6hz = (2.0 * np.pi * 6.0) ** 2
gii_res = generalised_inverse_iteration(K4, M4_mat, sigma_6hz)

assert abs(gii_res["freq_hz"] - f_bare[1]) < 1e-12
cos_align = abs(float(gii_res["mode"] @ M4_mat @ S_bare[:, 1]))
assert np.isclose(cos_align, 1.0, atol=1e-12)

print(
    f"Generalised inverse iteration (shift 6.0 Hz): f_2 = {gii_res['freq_hz']:.12f} Hz in {gii_res['iterations']} solves\n"
    f"Cyclic Jacobi reference:                     f_2 = {f_bare[1]:.12f} Hz (|diff| = {abs(gii_res['freq_hz'] - f_bare[1]):.2e} Hz)"
)

# %%
fig, axes = figure(1, 2)

# Panel (a): Exercise 1 split fundamental modes with rooftop TMD vs bare mode 1
lvls_5 = np.arange(6)
v_bare1 = S_bare[:, 0] / np.max(np.abs(S_bare[:, 0]))
if v_bare1[-1] < 0:
    v_bare1 = -v_bare1
axes[0].axvline(0.0, color=COLORS["ice"], lw=1.2)
axes[0].plot(np.r_[0.0, v_bare1], np.arange(5), "o--", color=COLORS["muted"], ms=4.5, label=f"Bare Mode 1 ({f_bare[0]:.2f} Hz)")
for j, (col, mk, tag) in enumerate(((COLORS["cobalt"], "s-", "In-phase"), (COLORS["crimson"], "^-", "Anti-phase"))):
    v5 = S_tmd[:, j] / S_tmd[3, j]  # normalise to unit Roof (Floor 4) displacement
    axes[0].plot(np.r_[0.0, v5], lvls_5, mk, color=col, ms=4.5, label=f"{tag} ({f_tmd[j]:.2f} Hz)")
axes[0].set_xlabel("Displacement relative to Roof (-)")
axes[0].set_ylabel("Structural level (-)")
axes[0].set_yticks(lvls_5, ["Ground", "1", "2", "3", "4 (Roof)", "TMD"])
axes[0].set_xlim(-7.6, 8.0)
axes[0].legend(loc="lower left", fontsize=7.3)
panel_label(axes[0], "(a)", "TMD resonance splitting (5-DOF)")

# Panel (b): Exercise 2 clean vs noisy singular values and Marchenko-Pastur cutoff
j_idx = np.arange(1, 41)
axes[1].semilogy(j_idx, s_clean[:40], "-", color=COLORS["cobalt"], lw=1.6, label="Clean field $\\sigma_j(\\mathbf{F})$")
axes[1].semilogy(j_idx, s_noisy[:40], "o", color=COLORS["crimson"], ms=3.8, label="Noisy field $\\sigma_j(\\mathbf{F} + \\mathbf{E})$")
axes[1].axhline(tau_mp, color=COLORS["plum"], ls="--", lw=1.4, label=f"Noise bound $\\tau = {tau_mp:.3f}$ ($k^{{\\ast}}={k_star}$)")
axes[1].set_xlabel("Singular value index $j$ (-)")
axes[1].set_ylabel("Singular value magnitude (-)")
axes[1].set_xlim(0.5, 40.5)
axes[1].set_ylim(1e-8, 1e2)
axes[1].legend(loc="upper right", fontsize=7.3)
panel_label(axes[1], "(b)", "SVD denoising spectral knee")

show_figure(fig, "sol06_tmd_modes_and_svd_denoising")

# %% [markdown]
# **Figure S6.1.** (a) Resonance peak splitting when a tuned mass damper is coupled to the four-storey shear building (5-DOF eigenproblem). (b) Singular-value knee and Marchenko–Pastur threshold isolating the rank-7 coherent signal structure from additive noise.
#
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# Shifted inverse iteration at $6.0\text{ Hz}$ locks onto `f_2 = 6.266355 Hz` in `13` triangular
# solves from a single $4 \times 4$ LU factorisation, agreeing with cyclic Jacobi to `< 1e-14 Hz`
# and achieving unit mass-inner-product alignment (`1.000000000000`) with the reference mode shape.
#
# ### How to Read the Verification Figure
#
# - **Panel (a) — Rooftop TMD frequency splitting (Exercise 1):** Normalising displacements to unit
#   Floor 4 (Roof) motion highlights how the rooftop absorber whips to $+7.38\times$ roof motion in the
#   `2.32 Hz` lower split mode (cobalt squares) and $-6.60\times$ roof motion in the `2.68 Hz` upper
#   split mode (crimson triangles), drawing kinetic energy out of the primary structure.
# - **Panel (b) — Noisy SVD plateau and Marchenko–Pastur threshold (Exercise 2):** Clean singular
#   values (cobalt curve) plunge exponentially past $10^{-8}$, whereas noisy singular values (crimson
#   circles) hit a flat random-matrix plateau just below the plum dashed threshold $\tau = 0.167$ at
#   $k^{\ast} = 7$, explaining visually why truncating at $k^{\ast} = 7$ strips noise while preserving
#   the coherent field.
