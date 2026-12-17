# %% [markdown]
# # 08 · Least Squares, Parameter Estimation, and Uncertainty Quantification
#
# Experimental measurements contain random sensor noise and outnumber the physical constants of a
# constitutive law or kinetic mechanism, turning exact interpolation into an overdetermined inverse
# problem: choose model parameters $\boldsymbol{\theta} \in \mathbb{R}^p$ that minimise the sum of
# squared weighted residuals across $m > p$ observations. When parameters enter linearly, the geometry
# is orthogonal projection onto $\operatorname{range}(\mathbf{A})$, and numerical conditioning decides
# between Cholesky normal equations, Householder QR, and the SVD. When parameters enter nonlinearly —
# inside power-law plasticity or coupled differential equations — iterative linearisation leads to
# Gauss–Newton and Levenberg–Marquardt, while the sensitivity Jacobian at the optimum delivers
# parameter standard errors, correlations, and pre-experiment identifiability diagnostics.
#
# **Prerequisites:** Direct factorisations and conditioning (Chapter 04); Singular Value Decomposition
# (Chapter 06).
#
# **Estimated time:** 75 min.

# %%
import matplotlib.ticker as mticker
from scipy import optimize as sopt
from engnumeric import linalg as la, eigen, optimize as opt, ode, datasets

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Select linear least-squares solvers by conditioning and residual size:** Explain why normal
#    equations square the condition number to $\kappa_2(\mathbf{A})^2$ and fail on high-degree
#    Vandermonde fits, whereas Householder QR and thin SVD achieve backward-stable $\mathcal{O}(\kappa_2 u)$
#    accuracy on low-residual data.
# 2. **Fit nonlinear constitutive laws stably from poor initial guesses:** Contrast undamped
#    Gauss–Newton steps against scale-invariant Levenberg–Marquardt trust-region damping on a
#    Ramberg–Osgood steel tensile test (`stress_strain.csv`).
# 3. **Quantify parameter uncertainties, correlations, and ODE sensitivities:** Compute asymptotic
#    covariance matrices $\mathbf{C} _ {\hat{\boldsymbol{\theta}}} = s^2(\mathbf{J}^{\mathsf{T}}\mathbf{J})^{-1}$
#    and embed a Runge–Kutta ODE solver inside Levenberg–Marquardt to identify consecutive batch
#    reaction rate constants (`reaction_kinetics.csv`).
# 4. **Account for heteroscedastic measurement noise via Weighted Least Squares (WLS):** Weight each
#    residual by $1 / \sigma_i$ to achieve minimum-variance Gauss–Markov parameter estimates and
#    verify theoretical standard errors via Monte Carlo simulation.
#
# ### Engineering Context
#
# Two laboratory parameter-estimation workflows motivate every method in this chapter:
#
# - **Elastoplastic tensile coupon calibration (`stress_strain.csv`):** Structural alloys transition
#   smoothly from Hookean elasticity ( $\varepsilon_e = \sigma / E$ ) into power-law work hardening
#   ( $\varepsilon_p = 0.002(\sigma / \sigma_y)^n$ ). Because extensometer error is proportional to
#   measured strain across three decades ( $10^{-4}$ to $10^{-1}$ ), unweighted residuals would ignore
#   the yield knee completely; relative weighting and nonlinear least squares recover the $0.2\text{ \%}$
#   offset yield strength $\sigma_y$ and hardening exponent $n$ together with their trade-off
#   correlation.
# - **Batch reactor kinetic identification (`reaction_kinetics.csv`):** Estimating rate constants
#   $(k_1, k_2)$ of $A \xrightarrow{k_1} B \xrightarrow{k_2} C$ from concentration time series
#   requires integrating the reactor ODEs on every trial parameter vector and checking that all
#   measured species make the sensitivity Jacobian full rank.
#
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Linear Least Squares: Normal Equations, Householder QR, and SVD
#
# For $\mathbf{A} \in \mathbb{R}^{m \times n}$ ( $m \ge n$, full column rank $n$ ) and data
# $\mathbf{b} \in \mathbb{R}^m$, minimising $\lVert \mathbf{A}\mathbf{x} - \mathbf{b} \rVert_2^2$
# requires the residual $\mathbf{r} = \mathbf{b} - \mathbf{A}\mathbf{x}$ to be orthogonal to
# $\operatorname{range}(\mathbf{A})$, giving three algebraically equivalent factorisations with
# sharply different finite-precision behaviour:
#
# 1. **Normal equations via Cholesky:** Costs $m n^2 + \frac{1}{3}n^3$ flops to solve
#    $\mathbf{A}^{\mathsf{T}}\mathbf{A}\mathbf{x} = \mathbf{A}^{\mathsf{T}}\mathbf{b}$. Forming
#    $\mathbf{A}^{\mathsf{T}}\mathbf{A}$ explicitly squares the $2$ norm condition number:
#    $\kappa_2(\mathbf{A}^{\mathsf{T}}\mathbf{A}) = \kappa_2(\mathbf{A})^2$. Whenever
#    $\kappa_2(\mathbf{A}) \gtrsim u^{-1/2} \approx 10^8$, $\operatorname{fl}(\mathbf{A}^{\mathsf{T}}\mathbf{A})$
#    loses positive definiteness and Cholesky breaks down.
# 2. **Householder thin or full QR:** Costs $2 m n^2 - \frac{2}{3}n^3$ flops; orthogonal invariance of the
#    Euclidean norm ( $\lVert \mathbf{Q}^{\mathsf{T}}(\mathbf{A}\mathbf{x} - \mathbf{b}) \rVert_2 = \lVert \mathbf{A}\mathbf{x} - \mathbf{b} \rVert_2$ )
#    splits $\mathbf{A} = \mathbf{Q}[\mathbf{R} _ 1;\ \mathbf{0}]$ and
#    $\mathbf{Q}^{\mathsf{T}}\mathbf{b} = [\mathbf{c} _ 1;\ \mathbf{c} _ 2]$, yielding
#
# $$
# \lVert \mathbf{A}\mathbf{x} - \mathbf{b} \rVert_2^2 = \lVert \mathbf{R}_1\mathbf{x} - \mathbf{c}_1 \rVert_2^2 + \lVert \mathbf{c}_2 \rVert_2^2 \implies \mathbf{R}_1\mathbf{x}^{\ast} = \mathbf{c}_1, \qquad \lVert \mathbf{r}^{\ast} \rVert_2 = \lVert \mathbf{c}_2 \rVert_2 \tag{8.1}
# $$
#
# 3. **Thin Singular Value Decomposition:** Factoring $\mathbf{A} = \mathbf{U} _ 1\boldsymbol{\Sigma} _ 1\mathbf{V}^{\mathsf{T}}$ gives
#    $\mathbf{x}^{\ast} = \mathbf{V}\boldsymbol{\Sigma} _ 1^{-1}\mathbf{U} _ 1^{\mathsf{T}}\mathbf{b} = \sum _ {j=1}^{n} \frac{\mathbf{u} _ j^{\mathsf{T}}\mathbf{b}}{\sigma_j}\mathbf{v} _ j$,
#    permitting truncated regularisation (`eigen.pinv`) when small singular values reveal collinearity.
#
# Perturbation analysis of $\mathbf{x}^{\ast}$ shows that relative sensitivity scales as
# $\kappa_2(\mathbf{A}) + \kappa_2(\mathbf{A})^2 \frac{\lVert \mathbf{r}^{\ast} \rVert_2}{\lVert \mathbf{A} \rVert_2 \lVert \mathbf{x}^{\ast} \rVert_2}$:
# on consistent or low-noise models ( $\lVert \mathbf{r}^{\ast} \rVert_2 \approx 0$ ), QR and SVD lose
# only $\log_{10}\kappa_2(\mathbf{A})$ digits instead of normal equations' $2\log_{10}\kappa_2(\mathbf{A})$.
#
# ### Weighted Least Squares and Gauss–Markov Covariance
#
# When observations have independent zero-mean errors $\varepsilon_i$ with unequal variances
# $\operatorname{Var}(\varepsilon_i) = \sigma_i^2$ ( $\mathbf{W} = \operatorname{diag}(\sigma_1^{-2}, \dots, \sigma_m^{-2})$ ),
# maximum-likelihood / minimum-variance estimation minimises
# $\sum_{i=1}^{m} (( \mathbf{a} _ i^{\mathsf{T}}\mathbf{x} - b_i ) / \sigma_i)^2 = \lVert \mathbf{W}^{1/2}\mathbf{A}\mathbf{x} - \mathbf{W}^{1/2}\mathbf{b} \rVert_2^2$.
# Solving via QR on $\tilde{\mathbf{A}} = \mathbf{W}^{1/2}\mathbf{A}$ and
# $\tilde{\mathbf{b}} = \mathbf{W}^{1/2}\mathbf{b}$ yields the exact **Gauss–Markov estimator** with
# covariance
#
# $$
# \hat{\mathbf{x}}_{\text{WLS}} = (\mathbf{A}^{\mathsf{T}}\mathbf{W}\mathbf{A})^{-1}\mathbf{A}^{\mathsf{T}}\mathbf{W}\mathbf{b}, \qquad \operatorname{Cov}(\hat{\mathbf{x}}_{\text{WLS}}) = (\tilde{\mathbf{A}}^{\mathsf{T}}\tilde{\mathbf{A}})^{-1} = (\mathbf{A}^{\mathsf{T}}\mathbf{W}\mathbf{A})^{-1} \tag{8.2}
# $$
#
# ### Nonlinear Least Squares: Gauss–Newton, Levenberg–Marquardt, and Asymptotic Covariance
#
# To minimise $\Phi(\boldsymbol{\theta}) = \frac{1}{2}\lVert \mathbf{r}(\boldsymbol{\theta}) \rVert_2^2$
# with Jacobian $J_{ij}(\boldsymbol{\theta}) = \partial r_i / \partial \theta_j \in \mathbb{R}^{m \times p}$,
# the gradient and exact Hessian are $\nabla\Phi = \mathbf{J}^{\mathsf{T}}\mathbf{r}$ and
# $\nabla^2\Phi = \mathbf{J}^{\mathsf{T}}\mathbf{J} + \sum_{i=1}^{m} r_i \nabla^2 r_i$. Dropping the
# second-order residual-curvature sum yields **Gauss–Newton** ( $\min_{\mathbf{p}} \lVert \mathbf{J}\mathbf{p} + \mathbf{r} \rVert_2$
# via QR); adding Marquardt's diagonal scaling penalty $\lambda \operatorname{diag}(\mathbf{J}^{\mathsf{T}}\mathbf{J})$
# yields **Levenberg–Marquardt**:
#
# $$
# \bigl[\mathbf{J}(\boldsymbol{\theta}_k)^{\mathsf{T}}\mathbf{J}(\boldsymbol{\theta}_k) + \lambda_k \operatorname{diag}\bigl(\mathbf{J}(\boldsymbol{\theta}_k)^{\mathsf{T}}\mathbf{J}(\boldsymbol{\theta}_k)\bigr)\bigr]\mathbf{p}_k = -\mathbf{J}(\boldsymbol{\theta}_k)^{\mathsf{T}}\mathbf{r}(\boldsymbol{\theta}_k) \tag{8.3}
# $$
#
# Decreasing $\lambda_k$ after accepted steps recovers fast Gauss–Newton steps near $\hat{\boldsymbol{\theta}}$;
# increasing $\lambda_k$ after rejected steps rotates $\mathbf{p} _ k$ toward diagonally scaled steepest
# descent. At convergence on $m - p$ residual degrees of freedom, linearising around
# $\hat{\boldsymbol{\theta}}$ yields residual variance $s^2$ and parameter covariance matrix
# $\mathbf{C} _ {\hat{\boldsymbol{\theta}}}$:
#
# $$
# s^2 = \frac{\lVert \mathbf{r}(\hat{\boldsymbol{\theta}}) \rVert_2^2}{m - p}, \qquad \mathbf{C}_{\hat{\boldsymbol{\theta}}} = s^2\bigl(\mathbf{J}(\hat{\boldsymbol{\theta}})^{\mathsf{T}}\mathbf{J}(\hat{\boldsymbol{\theta}})\bigr)^{-1}, \qquad \mathrm{SE}(\hat{\theta}_j) = \sqrt{(\mathbf{C}_{\hat{\boldsymbol{\theta}}})_{jj}} \tag{8.4}
# $$
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $\mathbf{A}, \mathbf{J}(\boldsymbol{\theta})$ | Linear design matrix and nonlinear residual sensitivity Jacobian $\partial\mathbf{r}/\partial\boldsymbol{\theta}$ | Response / parameter units |
# | $\mathbf{r}, s^2$ | Residual vector and unbiased residual variance $\lVert\mathbf{r}\rVert_2^2 / (m - p)$ | Squared residual units |
# | $\lambda_k$ | Dimensionless Marquardt trust-region damping multiplier | $\lambda_k > 0$ |
# | $\mathbf{W}$ | Diagonal inverse-variance weight matrix $\operatorname{diag}(\sigma_1^{-2}, \dots, \sigma_m^{-2})$ | Inverse squared response units |
# | $\sigma_y, n, E$ | Ramberg–Osgood $0.2\text{ \%}$ yield stress, hardening exponent, and Young's modulus | $\text{MPa}, -, \text{ MPa}$ |
# | $k_1, k_2$ | First-order batch kinetic rate constants for $A \to B \to C$ | $\text{min}^{-1}$ |
#
# ### Worked Arithmetic Example
#
# Consider fitting a constant $\theta$ to two independent measurements $b_1 = 2.0 \pm 0.1$ and
# $b_2 = 2.6 \pm 1.0$ ( $\mathbf{A} = [1, 1]^{\mathsf{T}}$, $\sigma_1 = 0.1, \sigma_2 = 1.0$ ):
#
# 1. **Ordinary least squares (ignoring unequal precision):**
#    $\hat{\theta} _ {\text{OLS}} = \frac{1}{2}(b_1 + b_2) = 2.30$, with true variance
#    $\operatorname{Var}(\hat{\theta} _ {\text{OLS}}) = \frac{1}{4}(\sigma_1^2 + \sigma_2^2) = \frac{1}{4}(0.01 + 1.00) = 0.2525$
#    ( $\mathrm{SD} = 0.5025$, corrupted by noisy sensor 2).
# 2. **Weighted least squares from equation (8.2):**
#    Weights are $w_1 = 100$ and $w_2 = 1$, giving
#    $\hat{\theta} _ {\text{WLS}} = (100 \times 2.0 + 1 \times 2.6) / (100 + 1) = 202.6 / 101 \approx 2.0059$,
#    with Gauss–Markov variance
#    $\operatorname{Var}(\hat{\theta} _ {\text{WLS}}) = (w_1 + w_2)^{-1} = 1 / 101 \approx 0.00990$
#    ( $\mathrm{SD} = 0.0995$ — a $5\times$ reduction in standard error).

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# Householder QR least squares reflects each column $\mathbf{x} = \mathbf{R} _ {k:, k}$ onto
# $\alpha\mathbf{e} _ 1$ with $\alpha = -\operatorname{sgn}(x_0)\lVert \mathbf{x} \rVert_2$ (choosing the
# opposite sign of $x_0$ so $v_0 = x_0 - \alpha$ avoids catastrophic cancellation), applies
# $\mathbf{I} - 2\mathbf{v}\mathbf{v}^{\mathsf{T}}$ directly to $\mathbf{b}$ without even forming full
# $\mathbf{Q}$, and back-substitutes $\mathbf{R} _ 1\mathbf{x} = \mathbf{c} _ 1$. Below we implement
# `scratch_householder_lstsq` in pure NumPy and verify it against `linalg.lstsq_qr`.

# %%
def scratch_householder_lstsq(A: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
    """Matrix-Q-free Householder QR least-squares solver matching equation (8.1)."""
    R_mat = np.array(A, dtype=float)
    rhs = np.array(b, dtype=float)
    m, n = R_mat.shape
    for k in range(n):
        x_col = R_mat[k:, k]
        nx = float(np.linalg.norm(x_col))
        if nx == 0.0:
            continue
        alpha = -np.copysign(nx, x_col[0]) if x_col[0] != 0.0 else -nx
        v = x_col.copy()
        v[0] -= alpha
        v /= float(np.linalg.norm(v))
        R_mat[k:, k:] -= 2.0 * np.outer(v, v @ R_mat[k:, k:])
        rhs[k:] -= 2.0 * v * float(v @ rhs[k:])
    x_sol = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x_sol[i] = (rhs[i] - R_mat[i, i + 1 : n] @ x_sol[i + 1 :]) / R_mat[i, i]
    res_norm = float(np.linalg.norm(rhs[n:])) if m > n else 0.0
    return x_sol, res_norm


g_demo = R(8)
A_ls = g_demo.normal(size=(30, 6))
b_ls = g_demo.normal(size=30)
x_hh_s, r_hh_s = scratch_householder_lstsq(A_ls, b_ls)
ref_hh = la.lstsq_qr(A_ls, b_ls)

# Compare Classical vs Modified Gram-Schmidt vs Householder orthogonality on Hilbert(7)
H7 = la.hilbert(7)
Q_cgs, _ = la.gram_schmidt(H7, modified=False)
Q_mgs, _ = la.gram_schmidt(H7, modified=True)
Q_hh, _ = la.householder_qr(H7)
orth_cgs = float(np.linalg.norm(Q_cgs.T @ Q_cgs - np.eye(7)))
orth_mgs = float(np.linalg.norm(Q_mgs.T @ Q_mgs - np.eye(7)))
orth_hh = float(np.linalg.norm(Q_hh.T @ Q_hh - np.eye(7)))

assert np.allclose(x_hh_s, ref_hh["x"], rtol=1e-14, atol=1e-14)
assert np.isclose(r_hh_s, ref_hh["residual_norm"], rtol=1e-14)
assert orth_hh < 1e-14 < orth_mgs < orth_cgs

print(f"Max |scratch_householder_lstsq - linalg.lstsq_qr| = {np.max(np.abs(x_hh_s - ref_hh['x'])):.2e}")
print(f"Hilbert(7) orthogonality loss ||Q^T Q - I||: CGS = {orth_cgs:.2e}, MGS = {orth_mgs:.2e}, Householder = {orth_hh:.2e}")

# %% [markdown]
# > **Numerical Watch-Outs:**
# > - **Normal equations square the condition number irreversibly:** Even before calling Cholesky,
# >   rounding during matrix multiplication $\mathbf{A}^{\mathsf{T}}\mathbf{A}$ destroys information
# >   associated with singular values $\sigma_j < \sqrt{u}\sigma_1$. Default to Householder QR
# >   (`linalg.lstsq_qr`) for general full-rank regressions and SVD when collinearity is suspected.
# > - **Classical Gram–Schmidt loses orthogonality quadratically with condition number:** On `hilbert(7)` above, classical
# >   Gram–Schmidt loses orthogonality completely ( $\mathcal{O}(1)$ error), modified Gram–Schmidt
# >   drifts as $\kappa u \sim 10^{-8}$, and Householder reflections preserve $\mathbf{Q}^{\mathsf{T}}\mathbf{Q} = \mathbf{I}$
# >   to $10^{-15}$ unconditionally.
# > - **Finite-difference step noise inside ODE-embedded fits:** When $\mathbf{r}(\boldsymbol{\theta})$
# >   calls an adaptive ODE integrator, variable time-stepping creates jagged $\mathcal{O}(\text{rtol})$
# >   steps in $\mathbf{r}(\boldsymbol{\theta})$ that corrupt finite-difference Jacobians. Either use a
# >   fixed-step RK4 grid (`ode.solve_fixed`) or set ODE tolerances at least $10^3\times$ tighter than
# >   the finite-difference step $h_{\text{FD}}$.
#
# ## 4. Library Workflow and Publication Visuals
#
# ### Vandermonde Conditioning and Ramberg–Osgood Tensile Fitting
#
# We first benchmark normal equations (`la.lstsq_normal`), Householder QR (`la.lstsq_qr`), and SVD
# (`eigen.svd`) on noiseless polynomial Vandermonde systems $V_{ij} = x_i^{d-j}$ ( $50$ points on
# $[0, 1]$ ) across degrees $d = 2, \dots, 14$. Next we load `stress_strain.csv` ( $E = 200\text{ GPa}$,
# 24 stress levels from $20$ to $480\text{ MPa}$ ), fit the two-parameter Ramberg–Osgood model
# $\varepsilon(\sigma) = \sigma / E + 0.002(\sigma / \sigma_y)^n$ using relative residuals via both
# `optimize.gauss_newton` and `optimize.levenberg_marquardt` (from the distant start
# $[150\text{ MPa}, 3.0]$ ), verify against `scipy.optimize.least_squares`, and extract parameter
# standard errors and correlation from equation (8.4).

# %%
x_v = np.linspace(0.0, 1.0, 50)
degs_v = list(range(2, 15))
kappas_v, err_ne_v, err_qr_v, err_svd_v = [], [], [], []
vand_table_rows = []

for idx_d, deg in enumerate(degs_v):
    V = np.vander(x_v, deg + 1)
    c_true = R(100 + idx_d).normal(size=deg + 1)
    y_v = V @ c_true
    U_v, s_v, Vt_v = eigen.svd(V)
    kap = float(s_v[0] / s_v[-1])
    kappas_v.append(kap)
    e_qr = float(np.max(np.abs(la.lstsq_qr(V, y_v)["x"] - c_true)))
    e_sv = float(np.max(np.abs(Vt_v.T @ ((U_v.T @ y_v) / s_v) - c_true)))
    err_qr_v.append(e_qr)
    err_svd_v.append(e_sv)
    try:
        e_ne = float(np.max(np.abs(la.lstsq_normal(V, y_v) - c_true)))
        ne_str = f"{e_ne:.2e}"
    except ValueError:
        e_ne = np.nan
        ne_str = "Cholesky breakdown"
    err_ne_v.append(e_ne)
    if deg in (3, 8, 10, 12, 14):
        vand_table_rows.append((deg, f"{kap:.2e}", ne_str, f"{e_qr:.2e}", f"{e_sv:.2e}"))

assert np.isnan(err_ne_v[-1])  # Cholesky fails once kappa^2 > 1 / u
assert err_qr_v[-1] < 1e-3 and err_svd_v[-1] < 1e-3

# Ramberg-Osgood steel coupon calibration
ss_df = pd.read_csv(datasets.path("stress_strain.csv"), comment="#")
sig_mpa = ss_df.stress_MPa.to_numpy()
eps_obs = ss_df.strain.to_numpy()
E_mpa = 200e3

ro_model = lambda p: sig_mpa / E_mpa + 0.002 * ((sig_mpa / p[0]) ** p[1])  # noqa: E731
ro_resid = lambda p: (ro_model(p) - eps_obs) / eps_obs  # noqa: E731
ro_jac = lambda p: np.column_stack(  # noqa: E731
    [
        (-0.002 * p[1] / p[0] * ((sig_mpa / p[0]) ** p[1])) / eps_obs,
        (0.002 * ((sig_mpa / p[0]) ** p[1]) * np.log(sig_mpa / p[0])) / eps_obs,
    ]
)

gn_ro = opt.gauss_newton(ro_resid, [300.0, 8.0], ro_jac)
lm_ro = opt.levenberg_marquardt(ro_resid, [150.0, 3.0], ro_jac)
sp_ro = sopt.least_squares(ro_resid, [300.0, 8.0], jac=ro_jac)

J_ro = ro_jac(lm_ro.x)
r_ro = ro_resid(lm_ro.x)
s2_ro = float((r_ro @ r_ro) / (len(r_ro) - 2))
cov_ro = s2_ro * np.linalg.inv(J_ro.T @ J_ro)
se_ro = np.sqrt(np.diag(cov_ro))
corr_ro = float(cov_ro[0, 1] / (se_ro[0] * se_ro[1]))

assert np.allclose(gn_ro.x, lm_ro.x, rtol=1e-9)
assert np.allclose(lm_ro.x, sp_ro.x, rtol=1e-7)
assert abs(lm_ro.x[0] - 350.0) < 3.0 * se_ro[0] and abs(lm_ro.x[1] - 12.0) < 3.0 * se_ro[1]

table(vand_table_rows, ["Degree d", "cond_2(V)", "Normal equations err", "Householder QR err", "Thin SVD err"])
print(
    f"\nRamberg-Osgood fit (true: sigma_y = 350 MPa, n = 12):\n"
    f"  Gauss-Newton from (300, 8):        sigma_y = {gn_ro.x[0]:.2f} MPa, n = {gn_ro.x[1]:.3f} ({gn_ro.iterations} steps)\n"
    f"  Levenberg-Marquardt from (150, 3): sigma_y = {lm_ro.x[0]:.2f} +/- {se_ro[0]:.2f} MPa, "
    f"n = {lm_ro.x[1]:.3f} +/- {se_ro[1]:.3f} ({lm_ro.iterations} steps, corr = {corr_ro:+.3f})"
)

# %%
fig, axes = figure(1, 2)

# Panel (a): Vandermonde forward coefficient error across Normal Equations, QR, and SVD
u_eps = np.finfo(float).eps / 2.0
kap_arr = np.array(kappas_v)
axes[0].semilogy(degs_v, np.minimum(10.0, (kap_arr**2) * u_eps), ":", color=COLORS["muted"], lw=1.2, label="Scale $\\kappa_2(\\mathbf{V})^2 u$")
axes[0].semilogy(degs_v, kap_arr * u_eps, "--", color=COLORS["muted"], lw=1.2, label="Scale $\\kappa_2(\\mathbf{V}) u$")
valid_ne = [i for i, v in enumerate(err_ne_v) if not np.isnan(v)]
axes[0].semilogy([degs_v[i] for i in valid_ne], [err_ne_v[i] for i in valid_ne], "s-", color=COLORS["crimson"], ms=4.5, label="Normal eqs. (Cholesky)")
axes[0].semilogy(degs_v, err_qr_v, "o-", color=COLORS["cobalt"], ms=4.4, label="Householder QR")
axes[0].semilogy(degs_v, err_svd_v, "^--", color=COLORS["cerulean"], ms=4.2, label="Thin SVD")
axes[0].set_xlabel("Monomial polynomial degree $d$ (-)")
axes[0].set_ylabel("Max coefficient error $\\|\\hat{\\mathbf{c}} - \\mathbf{c}\\|_\\infty$ (-)")
axes[0].set_xlim(1.5, 14.5)
axes[0].set_ylim(1e-16, 20.0)
axes[0].legend(loc="upper left", fontsize=7.0)
panel_label(axes[0], "(a)", "Normal equations vs QR and SVD")

# Panel (b): Ramberg-Osgood tensile curve fit on log-log axes
sig_fine = np.linspace(18.0, 500.0, 250)
eps_fit = sig_fine / E_mpa + 0.002 * ((sig_fine / lm_ro.x[0]) ** lm_ro.x[1])
axes[1].loglog(sig_fine, sig_fine / E_mpa, "--", color=COLORS["muted"], lw=1.3, label="Hookean elastic $\\sigma / E$")
axes[1].loglog(sig_fine, eps_fit, "-", color=COLORS["cobalt"], lw=1.9, label=f"LM fit ($\\hat{{\\sigma}}_y={lm_ro.x[0]:.1f}$ MPa, $\\hat{{n}}={lm_ro.x[1]:.2f}$)")
axes[1].loglog(sig_mpa, eps_obs, "o", color=COLORS["crimson"], ms=4.3, label="Tensile coupon data")
axes[1].axvline(lm_ro.x[0], color=COLORS["plum"], ls=":", lw=1.1, label="0.2 % offset yield $\\hat{\\sigma}_y$")
axes[1].set_xticks([20, 50, 100, 200, 500])
axes[1].xaxis.set_major_formatter(mticker.ScalarFormatter())
axes[1].xaxis.set_minor_formatter(mticker.NullFormatter())
axes[1].set_xlabel("Engineering axial stress $\\sigma$ (MPa)")
axes[1].set_ylabel("Total axial strain $\\varepsilon$ (-)")
axes[1].legend(loc="upper left", fontsize=7.1)
panel_label(axes[1], "(b)", "Ramberg-Osgood elastoplastic fit")

show_figure(fig, "ch08_vandermonde_stability_and_ramberg_osgood")

# %% [markdown]
# **Figure 8.1.** (a) Loss of precision in normal equations at $\kappa(\mathbf{V})^2 \approx 10^{16}$ versus backward-stable Householder QR and SVD least squares. (b) Ramberg–Osgood elastoplastic parameter fit to uniaxial tensile data (`stress_strain.csv`, synthetic data).
#
# ### ODE-Embedded Kinetic Estimation and Weighted Least Squares Verification
#
# Next we load `reaction_kinetics.csv` (21 timestamps $t \in [0, 20]\text{ min}$ for consecutive
# first-order batch reactions $A \xrightarrow{k_1} B \xrightarrow{k_2} C$ ), integrate the ODE system
# $\dot{C} _ A = -k_1 C_A$, $\dot{C} _ B = k_1 C_A - k_2 C_B$, $\dot{C} _ C = k_2 C_B$ with fixed-step RK4
# inside `optimize.levenberg_marquardt`, and finally verify Weighted Least Squares across $2{,}000$
# heteroscedastic linear regression campaigns ( $\sigma(x) = 0.1 + 0.2 x$ ).

# %%
kin_df = pd.read_csv(datasets.path("reaction_kinetics.csv"), comment="#")
t_kin = kin_df.t_min.to_numpy()
C_obs = kin_df[["CA", "CB", "CC"]].to_numpy()


def simulate_batch_kinetics(k_vec: np.ndarray, stride: int = 20) -> np.ndarray:
    """Integrate A -> B -> C on [0, 20] min with h = 0.05 min fixed-step RK4."""
    rhs = lambda _t, c: np.array([-k_vec[0] * c[0], k_vec[0] * c[0] - k_vec[1] * c[1], k_vec[1] * c[1]])  # noqa: E731
    sol = ode.solve_fixed(rhs, (0.0, 20.0), [1.0, 0.0, 0.0], 0.05, "rk4")
    return sol["y"][::stride]


res_kin = lambda k_vec: (simulate_batch_kinetics(k_vec) - C_obs).ravel()  # noqa: E731


def jac_kin(k_vec: np.ndarray, h_fd: float = 1e-6) -> np.ndarray:
    r0 = res_kin(k_vec)
    return np.column_stack([(res_kin(k_vec + h_fd * np.eye(2)[j]) - r0) / h_fd for j in range(2)])


fit_kin = opt.levenberg_marquardt(res_kin, [0.30, 0.10], jac_kin, tol=1e-8)
Jk_opt = jac_kin(fit_kin.x)
rk_opt = res_kin(fit_kin.x)
cov_kin = float((rk_opt @ rk_opt) / (rk_opt.size - 2)) * np.linalg.inv(Jk_opt.T @ Jk_opt)
se_kin = np.sqrt(np.diag(cov_kin))

assert fit_kin.converged
assert abs(fit_kin.x[0] - 0.80) < 3.5 * se_kin[0]
assert abs(fit_kin.x[1] - 0.25) < 3.5 * se_kin[1]

# Heteroscedastic Weighted Least Squares 2,000-trial Monte Carlo verification
x_w = np.linspace(0.0, 10.0, 40)
sig_w = 0.1 + 0.2 * x_w
A_w = np.column_stack([np.ones_like(x_w), x_w])
Aw_scaled = A_w / sig_w[:, None]
cov_wls_theory = np.linalg.inv(Aw_scaled.T @ Aw_scaled)
se_wls_theory = np.sqrt(np.diag(cov_wls_theory))

ols_mc = np.empty((2000, 2))
wls_mc = np.empty((2000, 2))
for trial in range(2000):
    y_mc = 2.0 + 0.5 * x_w + sig_w * R(500 + trial).normal(size=x_w.size)
    ols_mc[trial] = la.lstsq_qr(A_w, y_mc)["x"]
    wls_mc[trial] = la.lstsq_qr(Aw_scaled, y_mc / sig_w)["x"]

assert wls_mc[:, 0].std() < 0.45 * ols_mc[:, 0].std()
assert np.allclose(wls_mc.std(axis=0, ddof=1), se_wls_theory, rtol=0.05)

wls_rows = [
    ("Intercept beta_0 (true 2.0)", float(ols_mc[:, 0].mean()), float(ols_mc[:, 0].std(ddof=1)), float(wls_mc[:, 0].std(ddof=1)), float(se_wls_theory[0])),
    ("Slope beta_1 (true 0.5)", float(ols_mc[:, 1].mean()), float(ols_mc[:, 1].std(ddof=1)), float(wls_mc[:, 1].std(ddof=1)), float(se_wls_theory[1])),
]
print(
    f"Batch reactor ODE fit (true k1 = 0.800, k2 = 0.250 /min, {fit_kin.iterations} LM steps):\n"
    f"  k1 = {fit_kin.x[0]:.4f} +/- {se_kin[0]:.4f} /min | k2 = {fit_kin.x[1]:.4f} +/- {se_kin[1]:.4f} /min "
    f"(residual SD = {np.sqrt((rk_opt @ rk_opt) / (rk_opt.size - 2)):.4f} mol/L)\n"
)
table(wls_rows, ["Parameter", "OLS MC mean", "OLS MC SD", "WLS MC SD", "Gauss-Markov SE"], fmt="%.4f")

# %% [markdown]
# #### How to Read the ODE Kinetics and Weighted Least Squares Results
#
# - **ODE-embedded recovery:** Starting far away at `(0.30, 0.10) /min`, Levenberg–Marquardt converges
#   in 18 iterations to `k1 = 0.7995 +/- 0.0097 /min` and `k2 = 0.2491 +/- 0.0017 /min`, with residual
#   standard deviation `0.0087 mol/L` matching the `0.01 mol/L` synthetic assay noise documented in
#   `reaction_kinetics.csv`.
# - **Gauss–Markov variance reduction (`0.2404` vs `0.0717` on the intercept):** Because measurement error
#   grows $21\times$ from $\sigma(0) = 0.1$ to $\sigma(10) = 2.1$, unweighted OLS lets noisy large $x$
#   points lever the regression line wildly around its centroid, inflating intercept standard deviation
#   more than three-fold compared with WLS (`0.0717`, matching theoretical $(\mathbf{A}^{\mathsf{T}}\mathbf{W}\mathbf{A}) _ {00}^{-1/2} = 0.0729$ ).

# %%
fig, axes = figure(1, 2)

# Panel (a): Batch reactor A -> B -> C experimental data vs fitted RK4 trajectories
t_dense_kin = np.linspace(0.0, 20.0, 401)
C_dense_fit = simulate_batch_kinetics(fit_kin.x, stride=1)
sp_cols = (COLORS["cobalt"], COLORS["crimson"], COLORS["plum"])
sp_mks = ("o", "s", "^")
sp_names = ("Reactant $C_A$", "Intermediate $C_B$", "Product $C_C$")
for j in range(3):
    axes[0].plot(t_dense_kin, C_dense_fit[:, j], "-", color=sp_cols[j], lw=1.8, label=f"{sp_names[j]} (ODE fit)")
    axes[0].plot(t_kin, C_obs[:, j], sp_mks[j], color=sp_cols[j], ms=4.2, alpha=0.85)
axes[0].set_xlabel("Reaction time $t$ (min)")
axes[0].set_ylabel("Molar concentration $C_i$ (mol/L)")
axes[0].set_xlim(-0.5, 20.6)
axes[0].set_ylim(-0.04, 1.08)
axes[0].legend(loc="center right", fontsize=7.4)
panel_label(axes[0], "(a)", "ODE-embedded reaction kinetics fit")

# Panel (b): Heteroscedastic 2000-trial Monte Carlo intercept distributions (OLS vs WLS)
bins_w = np.linspace(0.85, 3.15, 42)
z_grid = np.linspace(0.85, 3.15, 300)
gm_pdf = np.exp(-0.5 * ((z_grid - 2.0) / se_wls_theory[0]) ** 2) / (np.sqrt(2.0 * np.pi) * se_wls_theory[0])

axes[1].hist(ols_mc[:, 0], bins=bins_w, density=True, color=COLORS["crimson"], alpha=0.45, edgecolor=COLORS["crimson"], lw=0.7, label=f"OLS (SD = {ols_mc[:, 0].std():.3f})")
axes[1].hist(wls_mc[:, 0], bins=bins_w, density=True, color=COLORS["cobalt"], alpha=0.55, edgecolor=COLORS["cobalt"], lw=0.7, label=f"WLS (SD = {wls_mc[:, 0].std():.3f})")
axes[1].plot(z_grid, gm_pdf, "-", color=COLORS["ink"], lw=1.6, label="Gauss-Markov density")
axes[1].set_xlabel("Estimated intercept $\\hat{\\beta}_0$ (-)")
axes[1].set_ylabel("Probability density (-)")
axes[1].set_xlim(1.05, 3.35)
axes[1].set_ylim(0.0, 6.2)
axes[1].legend(loc="upper right", fontsize=7.4)
panel_label(axes[1], "(b)", "Weighted vs ordinary LS (2000 trials)")

show_figure(fig, "ch08_kinetics_ode_fit_and_weighted_ls")

# %% [markdown]
# **Figure 8.2.** (a) Levenberg–Marquardt ODE-embedded rate-constant fit and concentration trajectories for consecutive batch kinetics $A \to B \to C$ (`reaction_kinetics.csv`, synthetic data). (b) Empirical parameter variance reduction of heteroscedastic WLS over OLS across 2,000 Monte Carlo trials.
#
# ### How to Read Figures 8.1 and 8.2
#
# - **Figure 8.1(a) — Vandermonde linear least-squares stability:** Normal equations (crimson squares)
#   track the steep $\kappa_2(\mathbf{V})^2 u$ dotted curve until $\mathbf{V}^{\mathsf{T}}\mathbf{V}$
#   loses numerical positive definiteness after degree 13 (at degree 14, `Cholesky breakdown`). Householder QR
#   (cobalt circles) and thin SVD (cerulean triangles) hug the much lower $\kappa_2(\mathbf{V}) u$
#   dashed bound all the way to degree 14, preserving 5–8 extra digits of accuracy.
# - **Figure 8.1(b) — Ramberg–Osgood tensile test on log–log axes:** Below $\sigma = 240\text{ MPa}$,
#   experimental coupons (crimson circles) follow the dashed Hookean line $\varepsilon = \sigma / E$
#   (slope 1); above the plum dotted yield stress $\hat{\sigma} _ y = 349.4\text{ MPa}$, plastic strain
#   turns sharply upward with slope $\hat{n} = 11.90$, captured across three strain decades by the
#   relative-residual Levenberg–Marquardt curve (cobalt solid).
# - **Figure 8.2(a) — ODE-embedded batch kinetics fit:** Markers show noisy laboratory samples from
#   `reaction_kinetics.csv`; solid curves trace the continuous fixed-step RK4 integration at the
#   fitted rate constants, capturing the transient peak of intermediate $C_B$ near
#   $t_{\max} = \ln(k_1 / k_2) / (k_1 - k_2) \approx 2.11\text{ min}$.
# - **Figure 8.2(b) — Heteroscedastic WLS efficiency:** Across $2{,}000$ synthetic experiments, the
#   cobalt WLS histogram concentrates tightly around $\beta_0 = 2.0$ and matches the black theoretical
#   Gauss–Markov normal curve, whereas unweighted OLS spreads into the wide crimson distribution.
#
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Practical Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical / Algorithmic Cause | Numerical Consequence | Preventive Action / Diagnostic Check |
# | :--- | :--- | :--- | :--- |
# | **Cholesky failure in `A.T @ A`** | Fitting high-degree monomials or collinear predictors via normal equations | $\kappa_2(\mathbf{A})^2 > u^{-1}$ makes $\mathbf{A}^{\mathsf{T}}\mathbf{A}$ numerically indefinite | Shift/scale predictors to $[-1, 1]$, use orthogonal Chebyshev/Legendre bases, and solve via `linalg.lstsq_qr` |
# | **Unweighted residuals on multi-decade data** | Minimising $\sum (\varepsilon_{\text{model}} - \varepsilon_i)^2$ when $\varepsilon_i \in [10^{-4}, 10^{-1}]$ has proportional noise | Fit ignores low-strain elastic/yield regime completely, biassing $\sigma_y$ and $E$ | Weight each residual by $1 / \sigma_i$ (yielding relative residuals $(\varepsilon_{\text{model}} - \varepsilon_i)/\varepsilon_i$ for constant-% error) |
# | **Undamped Gauss–Newton divergence** | Far from optimum or on large-residual problems, $\mathbf{J}^{\mathsf{T}}\mathbf{J}$ is nearly singular or omits $\sum r_i \nabla^2 r_i$ | Linearised step overshoots into unphysical negative parameters ( $\sigma_y < 0$ or $k_1 < 0$ ) | Use Levenberg–Marquardt (`optimize.levenberg_marquardt`) and parameterise strictly positive constants as $\theta = e^{\eta}$ if needed |
# | **Structural unidentifiability** | Missing key intermediate measurements (e.g. measuring only $C_A$ in $A \to B \to C$ ) | Sensitivity Jacobian $\mathbf{J}$ has zero or tiny singular value; $\mathbf{J}^{\mathsf{T}}\mathbf{J}$ is singular | Inspect singular values of $\mathbf{J}(\boldsymbol{\theta} _ 0)$ before running experiments to verify parameter identifiability |
#
# ### Key Takeaways
#
# - **Orthogonal factorisations protect linear regressions:** Householder QR and thin SVD avoid the
#   $\kappa^2$ conditioning penalty of normal equations at only twice the arithmetic cost.
# - **Levenberg–Marquardt bridges global safety and local speed:** Diagonal Marquardt damping
#   stabilises poor starting guesses while transitioning smoothly into Gauss–Newton near the minimum.
# - **A point estimate without its Jacobian covariance is incomplete:** $(\mathbf{J}^{\mathsf{T}}\mathbf{J})^{-1}$
#   reveals standard errors, parameter trade-offs, and unidentifiable experimental designs.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: You fit a linear model with design matrix condition number κ₂(A) = 10⁹ in IEEE 754 double precision (u ≈ 10⁻¹⁶) on nearly noiseless data. What happens with normal equations versus Householder QR?</strong></summary>
#
# Forming $\mathbf{A}^{\mathsf{T}}\mathbf{A}$ squares the condition number to
# $\kappa_2(\mathbf{A}^{\mathsf{T}}\mathbf{A}) = 10^{18} > u^{-1}$: rounding wipes out positive
# definiteness so Cholesky fails (or returns zero valid digits). On nearly noiseless data where the
# optimal residual $\lVert \mathbf{r}^{\ast} \rVert_2$ is tiny, Householder QR avoids squaring
# $\kappa_2(\mathbf{A})$ and delivers $\approx 16 - 9 = 7$ accurate significant digits.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: In Levenberg-Marquardt equation (8.3), why do we damp by λ diag(Jᵀ J) rather than λ I when parameters carry disparate physical units like σᵧ = 350 MPa and n = 12?</strong></summary>
#
# Columns of $\mathbf{J}$ carry reciprocal parameter units ( $1/\text{MPa}$ versus dimensionless), so
# diagonal entries of $\mathbf{J}^{\mathsf{T}}\mathbf{J}$ can differ by $10^6$ or more. Adding
# $\lambda\mathbf{I}$ damps small-magnitude columns heavily while leaving large-magnitude columns
# nearly undamped, making steps depend on arbitrary unit choices (MPa vs Pa). Scaling by
# $\operatorname{diag}(\mathbf{J}^{\mathsf{T}}\mathbf{J})$ makes the damping **unit-invariant**,
# constraining steps inside an ellipsoid scaled to each parameter's sensitivity.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: Two fitted kinetic parameters return correlation ρ₁₂ = −0.992 from their Jacobian covariance matrix. What does this imply physically and how could you redesign the experiment?</strong></summary>
#
# A correlation of $-0.992$ means the sum-of-squares objective forms a long, narrow valley in
# $(\theta_1, \theta_2)$ space: increasing $\theta_1$ while decreasing $\theta_2$ leaves model
# predictions almost unchanged across the sampled timestamps, inflating individual standard errors.
# To break the collinearity, inspect the singular vectors of $\mathbf{J}$ and add measurements in the
# regime (e.g., shorter times, a second temperature, or an unmeasured intermediate species) where
# $\partial \mathbf{r}/\partial\theta_1$ and $\partial \mathbf{r}/\partial\theta_2$ decouple.
# </details>
#
# ## 6. Exercises and References
#
# Complete worked solutions with verification assertions and diagnostic figures are available in
# [Worked Solutions](../solutions/08_solutions.ipynb).
#
# 1. **[Verify] Three-parameter Ramberg–Osgood fit with Young's modulus free and collinearity diagnosis:**
#    Refit `stress_strain.csv` treating Young's modulus $E$ (in $\text{GPa}$ ) as a third unknown
#    parameter alongside $(\sigma_y, n)$ using relative residuals and `optimize.levenberg_marquardt`
#    from `[300.0, 8.0, 180.0]`. Report the $3 \times 3$ covariance standard errors and correlation
#    matrix, explaining why relative weighting pins down $E$ to within $\pm 0.6\text{ GPa}$ while
#    $(\sigma_y, n)$ remain strongly correlated ( $\rho > 0.85$ ). Then repeat the 3-parameter fit after
#    discarding the low-stress elastic points ( $\sigma < 300\text{ MPa}$ ) and verify how much the
#    standard error on $E$ inflates.
# 2. **[Diagnose] Experimental identifiability of consecutive A -> B -> C kinetics from partial species measurements via Jacobian SVD:**
#    At the true rate constants $\mathbf{k} _ {\text{true}} = [0.80, 0.25]\text{ min}^{-1}$ of the batch
#    reactor model, evaluate the finite-difference sensitivity Jacobian $\mathbf{J}(\mathbf{k} _ {\text{true}})$
#    under three sensor setups: (i) measuring reactant $C_A(t)$ alone, (ii) measuring final product
#    $C_C(t)$ alone, and (iii) measuring all three species $(C_A, C_B, C_C)$. Compute the singular
#    values $(\sigma_1, \sigma_2)$ and condition ratio $\sigma_1 / \sigma_2$ of $\mathbf{J}$ for each
#    campaign, prove analytically why $k_2$ is strictly unidentifiable from $C_A(t)$, and explain why
#    measuring intermediate $C_B(t)$ improves conditioning over $C_C(t)$ alone.
# 3. **[Extend] Levenberg–Marquardt solver from scratch with adaptive Marquardt damping:**
#    Implement a standalone pure-NumPy function `levenberg_marquardt_scratch(residual, x0, jac, lam0=1e-3, tol=1e-10)`
#    solving equation (8.3) with `numpy.linalg.solve`, shrinking $\lambda \leftarrow \lambda / 3$ upon
#    strict cost reduction $\lVert \mathbf{r} _ {\text{new}} \rVert_2^2 < \lVert \mathbf{r} \rVert_2^2$
#    and growing $\lambda \leftarrow 4\lambda$ upon step rejection. Apply it to the two-parameter
#    Ramberg–Osgood problem from the distant initial guess $[150.0\text{ MPa}, 3.0]$ (verifying first
#    what happens to undamped Gauss–Newton from the same start) and assert machine-precision agreement
#    with `optimize.levenberg_marquardt`.
#
# ### References
#
# - Bates, D. M., & Watts, D. G. (1988). *Nonlinear Regression Analysis and Its Applications* (Chs. 2
#   and 3). Wiley.
# - Björck, Å. (1996). *Numerical Methods for Least Squares Problems* (Chs. 1, 2, and 9). SIAM.
# - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed., Ch. 5). Johns Hopkins
#   University Press.
# - Marquardt, D. W. (1963). An algorithm for least-squares estimation of nonlinear parameters.
#   *Journal of the Society for Industrial and Applied Mathematics*, 11(2), 431–441.
# - Nocedal, J., & Wright, S. J. (2006). *Numerical Optimization* (2nd ed., Ch. 10). Springer.
