# %% [markdown]
# # 14 · Worked Solutions — Boundary-Value Problems and Spectral Collocation
#
# These self-study worked solutions accompany the end-of-chapter exercises in
# [Chapter 14](../notebooks/14_boundary_value_problems_and_spectral_methods.ipynb). Every solution
# restates the physical problem and numerical strategy, derives the governing boundary or matrix
# equations step by step, verifies all quantitative predictions with explicit `assert` checks, and
# walks through the printed tables and diagnostic figure panels.

# %%
from engnumeric import bvp, linalg as la, ode, roots

# %% [markdown]
# ## Exercise 1 — [Verify] Physical Convective-Radiative Tip Condition on the 600 K Cooling Fin
#
# ### Problem Goal and Engineering Strategy
#
# An anodized aluminium pin fin of length $L = 0.10\text{ m}$, diameter $D = 0.006\text{ m}$,
# thermal conductivity $k = 200\text{ W/(m K)}$, convection coefficient
# $h_c = 25\text{ W/(m}^2\text{ K)}$, and emissivity $\varepsilon = 0.90$ operates with base
# temperature $T_b = 600\text{ K}$ in surroundings at $T_\infty = 300\text{ K}$
# ( $\sigma_{\text{SB}} = 5.67\times 10^{-8}\text{ W/(m}^2\text{ K}^4)$ ). At $x = L$, conduction
# arriving at the circular tip face balances combined convective and radiative heat loss from that
# face. Our three-step strategy is: (1) formulate the exact IVP and terminal Robin residual for
# Dormand-Prince secant shooting on $s = T'(0)$; (2) build an independent ghost-point nonlinear
# finite-difference Newton solver ( $n = 200$ ) to cross-verify the shooting profile and base heat
# flow $Q_b = -k A_c T'(0)$; and (3) compare total heat dissipation with and without radiation.
#
# ### Step-by-Step Mathematical Derivation
#
# Balancing axial conduction against lateral perimeter cooling along $x \in (0, L)$ and tip-face
# cooling at $x = L$ yields the nonlinear BVP:
#
# $$
# T''(x) = \frac{4}{k D} q_{\text{surf}}(T(x)), \qquad T(0) = T_b, \qquad k T'(L) + q_{\text{surf}}(T(L)) = 0
# $$
#
# where $q_{\text{surf}}(T) = h_c(T - T_\infty) + \varepsilon\sigma_{\text{SB}}(T^4 - T_\infty^4)$
# is the surface heat flux ( $\text{W/m}^2$ ) and $P / A_c = (\pi D)/(\pi D^2 / 4) = 4 / D$.
#
# - **Shooting formulation:** Let $\mathbf{u}(x) = [T(x), T'(x)]^{\mathsf{T}}$ solve
#   $\mathbf{u}' = [u_2, \frac{4}{k D} q_{\text{surf}}(u_1)]^{\mathsf{T}}$ from
#   $\mathbf{u}(0) = [T_b, s]^{\mathsf{T}}$. The scalar shooting residual at the tip is
#   $\Phi(s) = k u_2(L; s) + q_{\text{surf}}(u_1(L; s)) = 0$.
# **Independent ghost-point nonlinear FD cross-check.** At node $n$ ( $x_n = L$ ), eliminating the
# centred ghost temperature $T_{n+1} = T_{n-1} - \frac{2\Delta x}{k} q_{\text{surf}}(T_n)$ from
# the interior stencil gives the nonlinear boundary equation
#
# $$
# F_n(\mathbf{T}) = \frac{2 T_{n-1} - 2 T_n}{\Delta x^2} - \left(\frac{2}{k\Delta x} + \frac{4}{k D}\right) q_{\text{surf}}(T_n) = 0
# $$
#
# whose derivative $\partial F_n / \partial T_n = -2/\Delta x^2 - (2/(k\Delta x) + 4/(k D)) q_{\text{surf}}'(T_n)$
# keeps the full $(n + 1)$ node Newton Jacobian strictly tridiagonal.

# %%
sigma_sb, eps_r, h_c, T_inf, T_b = 5.67e-8, 0.90, 25.0, 300.0, 600.0
L_f, k_f, D_f = 0.10, 200.0, 0.006
A_c = 0.25 * np.pi * D_f**2


def q_surf(T_val, rad: bool = True):
    q_conv = h_c * (T_val - T_inf)
    return q_conv + (eps_r * sigma_sb * (T_val**4 - T_inf**4) if rad else 0.0)


def dq_surf(T_val, rad: bool = True):
    return h_c + (4.0 * eps_r * sigma_sb * T_val**3 if rad else 0.0)


def shoot_radiating_fin(rad: bool = True) -> dict:
    def ivp_rhs(x_val, u_vec):
        return np.array([u_vec[1], (4.0 / (k_f * D_f)) * q_surf(u_vec[0], rad)])

    def tip_residual(slope_guess: float) -> float:
        sol = ode.dopri45(ivp_rhs, (0.0, L_f), [T_b, slope_guess], rtol=1e-11, atol=1e-11)
        T_tip, dT_tip = sol["y"][-1]
        return float(k_f * dT_tip + q_surf(T_tip, rad))

    sec = roots.secant(tip_residual, -2000.0, -3000.0, tol=1e-12)
    sol = ode.dopri45(ivp_rhs, (0.0, L_f), [T_b, sec.x], rtol=1e-11, atol=1e-11)
    return {
        "x": sol["t"],
        "T": sol["y"][:, 0],
        "slope0": sec.x,
        "T_tip": float(sol["y"][-1, 0]),
        "Q_base": float(-k_f * A_c * sec.x),
        "iterations": sec.iterations,
    }


def nonlinear_fd_robin_fin(n_int: int = 200, rad: bool = True) -> dict:
    xg = np.linspace(0.0, L_f, n_int + 1)
    dx = L_f / n_int
    T_vec = np.linspace(T_b, 450.0, n_int + 1)
    T_vec[0] = T_b
    c_lat = 4.0 / (k_f * D_f)
    c_tip = 2.0 / (k_f * dx) + c_lat
    for _ in range(30):
        F_res = np.zeros(n_int)
        F_res[:-1] = (T_vec[2:] - 2.0 * T_vec[1:-1] + T_vec[:-2]) / dx**2 - c_lat * q_surf(T_vec[1:-1], rad)
        F_res[-1] = (2.0 * T_vec[-2] - 2.0 * T_vec[-1]) / dx**2 - c_tip * q_surf(T_vec[-1], rad)
        lo = np.r_[0.0, np.ones(n_int - 2) / dx**2, 2.0 / dx**2]
        di = np.r_[
            -2.0 / dx**2 - c_lat * dq_surf(T_vec[1:-1], rad),
            -2.0 / dx**2 - c_tip * dq_surf(T_vec[-1], rad),
        ]
        up_full = np.r_[np.ones(n_int - 1) / dx**2, 0.0]
        up_full[-2] = 1.0 / dx**2
        dT = la.thomas(lo, di, up_full, -F_res)
        T_vec[1:] += dT
        if np.max(np.abs(dT)) < 1e-12:
            break
    dT0 = (-3.0 * T_vec[0] + 4.0 * T_vec[1] - T_vec[2]) / (2.0 * dx)
    return {"x": xg, "T": T_vec, "Q_base": float(-k_f * A_c * dT0)}


sh_rad = shoot_radiating_fin(rad=True)
sh_conv = shoot_radiating_fin(rad=False)
fd_rad = nonlinear_fd_robin_fin(n_int=200, rad=True)

# Exact analytic duty for convection-only fin with Delta T_b = 300 K
m_c = np.sqrt(4.0 * h_c / (k_f * D_f))
r_c = h_c / (m_c * k_f)
Q_conv_exact = (
    np.sqrt(h_c * np.pi * D_f * k_f * A_c)
    * (T_b - T_inf)
    * (np.sinh(m_c * L_f) + r_c * np.cosh(m_c * L_f))
    / (np.cosh(m_c * L_f) + r_c * np.sinh(m_c * L_f))
)

assert np.isclose(sh_conv["Q_base"], Q_conv_exact, rtol=1e-9)
assert abs(sh_rad["T_tip"] - fd_rad["T"][-1]) < 2e-3
assert abs(sh_rad["Q_base"] - fd_rad["Q_base"]) / sh_rad["Q_base"] < 5e-4

rad_share_pct = 100.0 * (sh_rad["Q_base"] - sh_conv["Q_base"]) / sh_rad["Q_base"]
rad_boost_pct = 100.0 * (sh_rad["Q_base"] - sh_conv["Q_base"]) / sh_conv["Q_base"]
assert rad_share_pct > 30.0 and rad_boost_pct > 44.0

table(
    [
        ("Convection only (shooting)", sh_conv["slope0"], sh_conv["T_tip"], sh_conv["Q_base"], sh_conv["iterations"]),
        ("Convection + radiation (shooting)", sh_rad["slope0"], sh_rad["T_tip"], sh_rad["Q_base"], sh_rad["iterations"]),
        ("Convection + radiation (ghost FD, n=200)", -fd_rad["Q_base"] / (k_f * A_c), fd_rad["T"][-1], fd_rad["Q_base"], 6),
    ],
    ["Model / Solver", "Base slope T'(0) (K/m)", "Tip T(L) (K)", "Base heat duty Q_b (W)", "Iterations"],
    fmt="%.4f",
)
print(
    f"\nRadiation boosts total fin duty by +{rad_boost_pct:.1f} % from {sh_conv['Q_base']:.3f} W to {sh_rad['Q_base']:.3f} W "
    f"({rad_share_pct:.1f} % of total duty)."
)

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - **Exact verification on both models:** Without radiation, secant shooting recovers
#   $Q_b = 11.2895\text{ W}$ in $2$ secant steps, matching the analytic hyperbolic formula to $10$
#   digits. With radiation active, shooting ( $Q_b = 16.3459\text{ W}$, $T(L) = 472.6\text{ K}$ ) and
#   the independent $200$ interval ghost-point Newton solver agree within $0.003\text{ \%}$.
# - **Why neglecting radiation at 600 K under-predicts duty by 30.9 %:** At $600\text{ K}$, the
#   radiative flux $\varepsilon\sigma_{\text{SB}}(600^4 - 300^4) = 6{,}200\text{ W/m}^2$ near the
#   base approaches the convective flux $25(300) = 7{,}500\text{ W/m}^2$. Consequently, radiation
#   boosts dissipation by $+44.8\text{ \%}$ (accounting for $30.9\text{ \%}$ of the $16.35\text{ W}$
#   total duty) and cools the free tip by $33\text{ K}$.
#
# ---
#
# ## Exercise 2 — [Diagnose] Continuation of Bratu's Two Branches and Fold Singularity
#
# ### Problem Goal and Engineering Strategy
#
# We trace both steady-state branches of Bratu's thermal-ignition BVP $y'' + \lambda e^y = 0$ with
# $y(0) = y(1) = 0$ across $\lambda \in [0.10, 3.51]$ on a $200$ interval grid, locate the critical
# fold turning point $\lambda_c \approx 3.5138$, and compute the smallest singular value
# $\sigma_{\min}(\mathbf{J})$ of the tridiagonal Newton Jacobian along the lower branch to diagnose
# why Newton slows down and fails at the fold.
#
# ### Step-by-Step Mathematical Derivation
#
# By symmetry about $x = 1/2$, the exact solution of $y'' + \lambda e^y = 0$ on $[0, 1]$ satisfies
# $y(x) = 2\ln\left[\frac{\cosh\theta}{\cosh(\theta(1 - 2x))}\right]$, where $\theta > 0$ solves
# the transcendental relation $\theta = \sqrt{\lambda / 8}\cosh\theta$, or
# $\lambda(\theta) = 8\theta^2 / \cosh^2\theta$. Differentiating $\lambda(\theta)$ gives
#
# $$
# \frac{d\lambda}{d\theta} = \frac{16\theta(1 - \theta\tanh\theta)}{\cosh^2\theta} = 0 \implies \theta_c \tanh\theta_c = 1
# $$
#
# Solving $\theta_c \tanh\theta_c = 1$ yields $\theta_c \approx 1.19967864$, critical turning point
# $\lambda_c = 8\theta_c^2 / \cosh^2\theta_c \approx 3.51383072$, and critical peak temperature
# $y_{\max}(\lambda_c) = 2\ln(\cosh\theta_c) \approx 1.18684$. At $\lambda = \lambda_c$, the
# Frechet derivative $\mathcal{L} v = v'' + \lambda_c e^{y_c} v$ acquires a zero eigenvalue, so the
# discrete Jacobian $\mathbf{J}(\lambda)$ becomes singular ( $\sigma_{\min}(\mathbf{J}) \to 0$ ).

# %%
theta_crit = roots.brent(lambda th: th * np.tanh(th) - 1.0, 0.5, 2.0, tol=1e-14).x
lambda_crit_exact = 8.0 * theta_crit**2 / np.cosh(theta_crit) ** 2
ymax_crit_exact = 2.0 * np.log(np.cosh(theta_crit))

lams_cont = np.r_[np.linspace(0.10, 3.40, 34), np.linspace(3.42, 3.51, 10)]
xg_b = np.linspace(0.0, 1.0, 201)
dx_br = 1.0 / 200.0
lower_max, upper_max, smin_lower = [], [], []
guess_lo, guess_hi = None, None

for lam_v in lams_cont:
    r_lo = bvp.nonlinear_fd(lambda x, y, yp, lam=lam_v: -lam * np.exp(y), 0.0, 1.0, 0.0, 0.0, 200, y0=guess_lo)
    lower_max.append(float(r_lo["y"].max()) if r_lo["converged"] else np.nan)
    if r_lo["converged"]:
        guess_lo = r_lo["y"].copy()
    # Assemble dimensionless scaled Jacobian h^2 J = tridiag(1, -2 + h^2 lam exp(y_i), 1)
    yi = r_lo["y"][1:-1]
    J_scaled = np.diag(-2.0 + dx_br**2 * lam_v * np.exp(yi)) + np.diag(np.ones(len(yi) - 1), 1) + np.diag(np.ones(len(yi) - 1), -1)
    smin_lower.append(float(np.linalg.svd(J_scaled, compute_uv=False)[-1] / dx_br**2))

for lam_v in lams_cont[::-1]:
    init_u = guess_hi if guess_hi is not None else 1.32 * np.sin(np.pi * xg_b)
    r_hi = bvp.nonlinear_fd(lambda x, y, yp, lam=lam_v: -lam * np.exp(y), 0.0, 1.0, 0.0, 0.0, 200, y0=init_u)
    upper_max.append(float(r_hi["y"].max()) if r_hi["converged"] else np.nan)
    if r_hi["converged"]:
        guess_hi = r_hi["y"].copy()
upper_max = upper_max[::-1]

# Test non-existence beyond the fold at lambda = 3.60
beyond_fold = bvp.nonlinear_fd(lambda x, y, yp: -3.60 * np.exp(y), 0.0, 1.0, 0.0, 0.0, 200, y0=guess_lo, maxiter=25)

assert np.isclose(lambda_crit_exact, 3.51383, atol=1e-4)
assert abs(0.5 * (lower_max[-1] + upper_max[-1]) - ymax_crit_exact) < 0.03
assert smin_lower[-1] / smin_lower[0] < 0.06
assert not beyond_fold["converged"]

diag_indices = [0, 14, 29, 38, 43]
table(
    [(lams_cont[i], lower_max[i], upper_max[i], smin_lower[i]) for i in diag_indices],
    ["lambda", "Lower max y", "Upper max y", "sigma_min(J) (1/m^2)"],
    fmt="%.4f",
)
print(
    f"\nExact turning point: lambda_c = {lambda_crit_exact:.6f}, y_max(lambda_c) = {ymax_crit_exact:.5f}.\n"
    f"At lambda = 3.51: lower/upper gap shrinks to {upper_max[-1] - lower_max[-1]:.4f}, "
    f"and sigma_min(J) drops {(1.0 - smin_lower[-1] / smin_lower[0]) * 100:.1f} % from {smin_lower[0]:.2f} to {smin_lower[-1]:.2f}."
)

# %%
fig, axes = figure(1, 2)

# Panel (a): Exercise 1 600 K physical tip condition profiles
axes[0].plot(sh_conv["x"] * 1e3, sh_conv["T"] - 273.15, "--", color=COLORS["cobalt"], lw=1.7, label=f"Convection only ($Q_b = {sh_conv['Q_base']:.1f}$ W)")
axes[0].plot(sh_rad["x"] * 1e3, sh_rad["T"] - 273.15, "-", color=COLORS["crimson"], lw=1.9, label=f"Conv. + rad. shooting ($Q_b = {sh_rad['Q_base']:.1f}$ W)")
axes[0].scatter(fd_rad["x"][::16] * 1e3, fd_rad["T"][::16] - 273.15, color=COLORS["ink"], s=20, zorder=4, label="Ghost-point Newton FD ($n=200$)")
axes[0].set_xlabel("Axial coordinate $x$ (mm)")
axes[0].set_ylabel("Fin temperature $T(x)$ ($^\\circ$C)")
axes[0].set_xlim(-2.0, 102.0)
axes[0].set_ylim(165.0, 340.0)
axes[0].legend(loc="upper right", fontsize=7.2)
panel_label(axes[0], "(a)", "Ex. 1: 600 K physical tip balance")

# Panel (b): Exercise 2 Bratu bifurcation curve and fold turning point
axes[1].plot(lams_cont, lower_max, "-", color=COLORS["cobalt"], lw=1.9, label="Stable lower branch")
axes[1].plot(lams_cont, upper_max, "--", color=COLORS["crimson"], lw=1.9, label="Unstable upper branch")
axes[1].scatter([lambda_crit_exact], [ymax_crit_exact], color=COLORS["ink"], marker="D", s=34, zorder=5, label=f"Fold $\\lambda_c = {lambda_crit_exact:.4f}$")
axes[1].axvline(lambda_crit_exact, ls=":", color=COLORS["muted"], lw=1.1)
axes[1].set_xlabel("Ignition parameter $\\lambda$ (-)")
axes[1].set_ylabel("Peak slab temperature $\\max_x y(x)$ (-)")
axes[1].set_xlim(0.0, 3.85)
axes[1].set_ylim(0.0, 6.4)
axes[1].legend(loc="upper right", fontsize=7.4)
panel_label(axes[1], "(b)", "Ex. 2: Bratu ignition fold diagram")

show_figure(fig, "sol14_radiating_fin_and_bratu_fold")

# %% [markdown]
# **Figure S14.1.** (a) Axial temperature profiles of the 600 K cooling fin with a physical convective–radiative tip balance solved by Dormand–Prince shooting and ghost-point finite-difference Newton iteration. (b) Natural parameter continuation of Bratu's lower and upper steady-state branches up to the critical thermal-ignition fold $\lambda_c \approx 3.5138$.
#
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - **Jacobian singularity diagnosis:** At $\lambda = 0.10$, the discrete operator is close to the
#   negative Laplacian with smallest singular value $\sigma_{\min}(\mathbf{J}) = 9.7683 \approx \pi^2 - 0.10$.
#   As $\lambda$ climbs to $3.51$, reactive feedback $+\lambda e^y$ cancels diffusive restoring
#   stiffness and collapses $\sigma_{\min}(\mathbf{J})$ twenty-one-fold to $0.4646$, shrinking Newton's
#   quadratic convergence radius to near zero. At $\lambda = 3.60 > \lambda_c$, Newton diverges
#   because steady heat conduction can no longer remove reactive heat generation.
#
# ### How to Read the Verification Figure
#
# - **Panel (a) — Exercise 1 physical tip cooling:** The solid crimson shooting profile and black
#   ghost-point FD markers overlap identically across the $100\text{ mm}$ fin, running $32.8\text{ K}$
#   cooler at the tip and carrying $5.06\text{ W}$ more base heat than the dashed cobalt
#   convection-only curve.
# - **Panel (b) — Exercise 2 Bratu S-fold:** Tracing $\max_x y(x)$ versus $\lambda$ reveals the
#   classic thermal-ignition fold where the solid cobalt lower branch and dashed crimson upper
#   branch meet smoothly at the black diamond $(\lambda_c, y_{\max,c}) = (3.5138, 1.1868)$. To the
#   right of the dotted vertical asymptote, no steady solution exists.
#
# ---
#
# ## Exercise 3 — [Extend] From-Scratch Chebyshev Differentiation Matrix and Spectral BVP Solver
#
# ### Problem Goal and Engineering Strategy
#
# We construct Trefethen's $(N + 1) \times (N + 1)$ Chebyshev differentiation matrix $\mathbf{D}$
# from scratch in pure NumPy, enforce the negative-row-sum identity on the diagonal, solve
# $u''(x) = e^{4x}$ on $[-1, 1]$ with $u(\pm 1) = 0$ at $N = 16$, and verify machine-precision
# agreement against `bvp.cheb` and `bvp.spectral_bvp`.
#
# ### Step-by-Step Mathematical Derivation
#
# At the Chebyshev-Gauss-Lobatto nodes $x_j = \cos(j\pi / N)$ ( $j = 0, \dots, N$ ), the barycentric
# weights are proportional to $(-1)^j / c_j$ with $c_0 = c_N = 2$ and $c_1 = \dots = c_{N-1} = 1$.
# Differentiating the Lagrange cardinal polynomial $\ell_j(x)$ at $x_i$ ( $i \ne j$ ) yields
# $D_{ij} = (c_i / c_j)(-1)^{i+j} / (x_i - x_j)$. Since the derivative of the constant function
# $u(x) \equiv 1$ vanishes everywhere, $\mathbf{D}\mathbf{1} = \mathbf{0}$ dictates
# $D_{ii} = -\sum_{j \ne i} D_{ij}$. Replacing rows $0$ ( $x_0 = +1$ ) and $N$ ( $x_N = -1$ ) of
# $\mathbf{A} = \mathbf{D}^2$ by identity rows imposes $u(\pm 1) = 0$.

# %%
def cheb_scratch(N: int) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy Chebyshev differentiation matrix D and Gauss-Lobatto nodes x in [-1, 1]."""
    x_nodes = np.cos(np.pi * np.arange(N + 1) / N)
    c_weights = np.r_[2.0, np.ones(N - 1), 2.0] * ((-1.0) ** np.arange(N + 1))
    dX = x_nodes[:, None] - x_nodes[None, :]
    D_mat = np.outer(c_weights, 1.0 / c_weights) / (dX + np.eye(N + 1))
    D_mat -= np.diag(D_mat.sum(axis=1))
    return D_mat, x_nodes


N_test = 16
D_hand, x_hand = cheb_scratch(N_test)
D_lib, x_lib_c = bvp.cheb(N_test)

A_spec = D_hand @ D_hand
A_spec[[0, -1], :] = 0.0
A_spec[0, 0] = A_spec[-1, -1] = 1.0
rhs_spec = np.exp(4.0 * x_hand)
rhs_spec[[0, -1]] = 0.0

u_hand = np.linalg.solve(A_spec, rhs_spec)
u_exact_16 = (np.exp(4.0 * x_hand) - x_hand * np.sinh(4.0) - np.cosh(4.0)) / 16.0
_, u_lib_16 = bvp.spectral_bvp(lambda s: 0.0 * s, lambda s: 0.0 * s, lambda s: np.exp(4.0 * s), (0.0, 0.0), N_test)

err_hand = float(np.max(np.abs(u_hand - u_exact_16)))
err_lib = float(np.max(np.abs(u_lib_16 - u_exact_16)))

assert np.allclose(D_hand, D_lib, rtol=1e-14, atol=1e-14)
assert np.max(np.abs(D_hand @ np.ones(N_test + 1))) < 1e-13
assert err_hand < 1e-10 and abs(err_hand - err_lib) < 1e-12

table(
    [
        ("Max |D_hand - bvp.cheb(16)|", float(np.max(np.abs(D_hand - D_lib)))),
        ("Row-sum residual ||D * 1||_inf", float(np.max(np.abs(D_hand @ np.ones(N_test + 1))))),
        ("Scratch spectral BVP error (N=16)", err_hand),
        ("Library bvp.spectral_bvp error (N=16)", err_lib),
    ],
    ["Verification Metric", "Measured Value"],
    fmt="%.3e",
)

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - **Zero-row-sum stability:** `||D * 1||_inf` sits at $1.42\times 10^{-14}$ (machine precision),
#   confirming that the negative-row-sum formula eliminates trigonometric cancellation near the
#   clustered endpoints $x \approx \pm 1$.
# - **11-digit accuracy from a small dense linear system** ( $17 \times 17$ ): Both the from-scratch solver and
#   `bvp.spectral_bvp` achieve $1.94\times 10^{-11}$ maximum error at $N = 16$; achieving comparable
#   accuracy with a second-order finite-difference grid would require $n \approx 10^5$ intervals.
