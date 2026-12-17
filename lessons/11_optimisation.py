# %% [markdown]
# # 11 · Optimisation
#
# Quantitative engineering design is constrained mathematical optimisation: sizing the lightest
# column that resists yielding and buckling, scheduling plant capacities to maximise net margin, or
# calibrating nonlinear constitutive parameters against test records. Every smooth local algorithm
# builds a tractable local model of the objective (and constraints) around the current iterate and
# chooses how far to trust that model, while global evolutionary algorithms trade derivative speed
# for population diversity across multimodal landscapes. This chapter progresses from steepest
# descent and its Kantorovich condition-number bottleneck to modified-Cholesky Newton, dogleg trust
# regions, nonlinear conjugate gradients, and BFGS / L-BFGS quasi-Newton updates; develops
# Karush-Kuhn-Tucker (KKT) optimality, augmented Lagrangians, and sequential quadratic programming
# (SQP) on a minimum-weight tubular steel column; and concludes with Mehrotra's primal-dual
# interior-point method for linear programming and differential evolution on the multimodal Rastrigin
# benchmark.
#
# **Prerequisites:** Newton's method for nonlinear systems (Chapter 03), Cholesky and QR
# factorisations (Chapters 04 and 08), and numerical/automatic gradients (Chapter 10).
#
# **Estimated time:** 90 min.

# %%
from scipy import optimize as sopt
from engnumeric import optimize as opt

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Explain steepest descent's zigzag contraction** via the Hessian condition number $\kappa$ and
#    enforce global convergence using Armijo backtracking and strong Wolfe curvature line searches.
# 2. **Compare curvature-informed unconstrained solvers** — modified-Cholesky Newton, dogleg trust
#    regions, Polak-Ribiere+ conjugate gradients, rank-two BFGS, two-loop limited-memory L-BFGS, and
#    derivative-free Nelder-Mead — by iteration cost, memory footprint, and convergence rate.
# 3. **Formulate and verify KKT optimality conditions** (stationarity, feasibility, dual
#    non-negativity, complementary slackness), contrasting quadratic penalties against
#    Powell-Hestenes-Rockafellar augmented Lagrangians and equality SQP, and scale physical design
#    variables logarithmically to prevent solver breakdown.
# 4. **Solve linear programs via Mehrotra's primal-dual interior-point method** to extract resource
#    shadow prices, and apply population-based Differential Evolution when local gradient solvers
#    trap in non-convex local minima.
#
# ### Engineering Context
#
# Consider designing a $L = 5.0\text{ m}$ free-top tubular steel support column (effective buckling
# length factor $K = 2$, Young's modulus $E = 210\text{ GPa}$, density $\rho = 7850\text{ kg m}^{-3}$,
# allowable compressive stress $\sigma_{\text{allow}} = 250\text{ MPa}$ ) carrying an axial service
# load $P = 10\text{ kN}$:
#
# - **Competing structural failure modes:** Shrinking mean radius $R$ and wall thickness $t$ reduces
#   mass $m = 2\pi \rho L R t$, yet four physical inequalities oppose weight reduction: compressive
#   yield $P / (2\pi R t) \le \sigma_{\text{allow}}$, overall Euler column buckling
#   $P \le \pi^2 E I / (K L)^2$ with thin-wall second moment $I = \pi R^3 t$, thin-shell local
#   crippling $R / t \le 50$, and corrosion/fabrication minimum wall gauge $t \ge 2.0\text{ mm}$.
# - **Active constraints and shadow prices:** Structural optima rarely sit in the unconstrained
#   interior; instead, two or more failure boundaries intersect at a KKT vertex where Lagrange
#   multipliers quantify the exact weight penalty paid per unit tightening of each code limit.
# - **Variable scaling:** In raw SI metres, $R \approx 0.04\text{ m}$ and $t = 0.002\text{ m}$ differ
#   by an order of magnitude and admit non-physical negative trial steps where $1 / (R^3 t)$
#   explodes, causing standard SQP packages to fail unless variables are nondimensionalised
#   logarithmically.
#
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Line Searches, Steepest-Descent Zigzag, and Curvature Methods
#
# Given a smooth objective $f : \mathbb{R}^n \to \mathbb{R}$ with gradient
# $\mathbf{g} _ k = \nabla f(\mathbf{x} _ k)$ and Hessian $\mathbf{H} _ k = \nabla^2 f(\mathbf{x} _ k)$, a
# line-search method steps along a descent direction $\mathbf{p} _ k$ ( $\mathbf{g} _ k^{\mathsf{T}}\mathbf{p} _ k < 0$ )
# via $\mathbf{x} _ {k+1} = \mathbf{x} _ k + \alpha_k \mathbf{p} _ k$. Global convergence requires step
# length $\alpha_k > 0$ to satisfy the **strong Wolfe conditions** ( $0 < c_1 < c_2 < 1$ ):
#
# $$
# f(\mathbf{x}_k + \alpha_k \mathbf{p}_k) \le f(\mathbf{x}_k) + c_1 \alpha_k \mathbf{g}_k^{\mathsf{T}}\mathbf{p}_k, \qquad \bigl\lvert \nabla f(\mathbf{x}_k + \alpha_k \mathbf{p}_k)^{\mathsf{T}}\mathbf{p}_k \bigr\rvert \le -c_2 \mathbf{g}_k^{\mathsf{T}}\mathbf{p}_k \tag{11.1}
# $$
#
# On a strictly convex quadratic $f(\mathbf{x}) = \frac{1}{2}\mathbf{x}^{\mathsf{T}}\mathbf{A}\mathbf{x}$
# whose symmetric positive-definite Hessian $\mathbf{A}$ has condition number
# $\kappa = \lambda_{\max} / \lambda_{\min}$, **steepest descent** ( $\mathbf{p} _ k = -\mathbf{g} _ k$ )
# with exact step $\alpha_k = (\mathbf{g} _ k^{\mathsf{T}}\mathbf{g} _ k) / (\mathbf{g} _ k^{\mathsf{T}}\mathbf{A}\mathbf{g} _ k)$
# obeys the Kantorovich linear contraction bound:
#
# $$
# f(\mathbf{x}_{k+1}) \le \left(\frac{\kappa - 1}{\kappa + 1}\right)^2 f(\mathbf{x}_k) \tag{11.2}
# $$
#
# Because successive exact-line-search gradients are orthogonal ( $\mathbf{g} _ {k+1}^{\mathsf{T}}\mathbf{g} _ k = 0$ ),
# iterates zigzag across narrow valleys whenever $\kappa \gg 1$. Curvature-aware methods realign
# $\mathbf{p} _ k$ along the valley floor:
#
# - **Modified Newton and Dogleg Trust Region:** Newton solves $(\mathbf{H} _ k + \tau_k \mathbf{I})\mathbf{p} _ k = -\mathbf{g} _ k$
#   (choosing $\tau_k \ge 0$ so Cholesky factorisation succeeds) for local quadratic convergence. A
#   **dogleg trust region** instead minimises the quadratic model $m_k(\mathbf{p}) = f_k + \mathbf{g} _ k^{\mathsf{T}}\mathbf{p} + \frac{1}{2}\mathbf{p}^{\mathsf{T}}\mathbf{B} _ k\mathbf{p}$
#   inside $\lVert \mathbf{p} \rVert_2 \le \Delta_k$ along the piecewise-linear path connecting the
#   Cauchy steepest-descent point $\mathbf{p} _ U$ to the Newton point $\mathbf{p} _ B$, expanding or
#   shrinking $\Delta_k$ according to the actual-to-predicted reduction ratio $\rho_k$.
# - **BFGS and Two-Loop L-BFGS Quasi-Newton:** Defining step $\mathbf{s} _ k = \mathbf{x} _ {k+1} - \mathbf{x} _ k$
#   and gradient difference $\mathbf{y} _ k = \mathbf{g} _ {k+1} - \mathbf{g} _ k$, the rank-two **BFGS**
#   formula updates an inverse-Hessian approximation $\mathbf{H} _ k \approx (\nabla^2 f)^{-1}$
#   satisfying the secant equation $\mathbf{H} _ {k+1}\mathbf{y} _ k = \mathbf{s} _ k$:
#
# $$
# \mathbf{H}_{k+1} = \left(\mathbf{I} - \rho_k \mathbf{s}_k \mathbf{y}_k^{\mathsf{T}}\right)\mathbf{H}_k\left(\mathbf{I} - \rho_k \mathbf{y}_k \mathbf{s}_k^{\mathsf{T}}\right) + \rho_k \mathbf{s}_k \mathbf{s}_k^{\mathsf{T}}, \qquad \rho_k = \frac{1}{\mathbf{s}_k^{\mathsf{T}}\mathbf{y}_k} \tag{11.3}
# $$
#
#   Notice that the strong Wolfe curvature inequality (11.1) guarantees $\mathbf{s} _ k^{\mathsf{T}}\mathbf{y} _ k \ge (c_2 - 1)\alpha_k \mathbf{g} _ k^{\mathsf{T}}\mathbf{p} _ k > 0$,
#   keeping $\mathbf{H} _ {k+1}$ strictly positive definite and yielding superlinear convergence
#   without second derivatives. **L-BFGS** discards dense $n \times n$ matrices and applies the last
#   $m \approx 7$ pairs $\{(\mathbf{s} _ j, \mathbf{y} _ j)\}$ implicitly in $4mn$ flops via Nocedal's
#   two-loop recursion.
#
# ### KKT Conditions, Augmented Lagrangian, and Equality SQP
#
# For the general nonlinear program $\min_{\mathbf{x}} f(\mathbf{x})$ subject to equality constraints
# $h_i(\mathbf{x}) = 0$ ( $i = 1, \dots, m_e$ ) and inequalities $g_j(\mathbf{x}) \le 0$
# ( $j = 1, \dots, m_i$ ), define the Lagrangian $\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu}) = f(\mathbf{x}) + \sum_i \lambda_i h_i(\mathbf{x}) + \sum_j \nu_j g_j(\mathbf{x})$.
# Under constraint qualification, any local minimiser $\mathbf{x}^{\ast}$ satisfies the four **KKT
# conditions**:
#
# $$
# \nabla_{\mathbf{x}}\mathcal{L}(\mathbf{x}^{\ast}, \boldsymbol{\lambda}^{\ast}, \boldsymbol{\nu}^{\ast}) = \mathbf{0}, \qquad h_i(\mathbf{x}^{\ast}) = 0, \qquad g_j(\mathbf{x}^{\ast}) \le 0, \qquad \nu_j^{\ast} \ge 0, \quad \nu_j^{\ast} g_j(\mathbf{x}^{\ast}) = 0 \tag{11.4}
# $$
#
# A pure quadratic penalty $f + \frac{\mu}{2}(\sum h_i^2 + \sum \max(0, g_j)^2)$ attains feasibility
# only in the limit $\mu \to \infty$, where the subproblem Hessian condition number blows up as
# $\mathcal{O}(\mu)$. The **Powell-Hestenes-Rockafellar augmented Lagrangian** embeds explicit
# multiplier estimates $(\boldsymbol{\lambda}^{(k)}, \boldsymbol{\nu}^{(k)})$ inside a smooth penalty
# at *fixed, moderate* $\mu$:
#
# $$
# \mathcal{L}_A(\mathbf{x}; \boldsymbol{\lambda}, \boldsymbol{\nu}, \mu) = f(\mathbf{x}) + \sum_{i=1}^{m_e}\left(\lambda_i h_i + \frac{\mu}{2}h_i^2\right) + \frac{1}{2\mu}\sum_{j=1}^{m_i}\Bigl(\max\bigl(0, \nu_j + \mu g_j(\mathbf{x})\bigr)^2 - \nu_j^2\Bigr) \tag{11.5}
# $$
#
# Updating $\lambda_i \leftarrow \lambda_i + \mu h_i(\mathbf{x})$ and
# $\nu_j \leftarrow \max(0, \nu_j + \mu g_j(\mathbf{x}))$ after each BFGS inner solve drives
# violations to zero without sending $\mu \to \infty$. For smooth equality constraints
# $\mathbf{c}(\mathbf{x}) = \mathbf{0}$ with Jacobian $\mathbf{A}(\mathbf{x}) = \nabla \mathbf{c}$,
# **Sequential Quadratic Programming (SQP)** applies Newton's method directly to the KKT system
# $\nabla f + \mathbf{A}^{\mathsf{T}}\boldsymbol{\lambda} = \mathbf{0}, \mathbf{c}(\mathbf{x}) = \mathbf{0}$,
# solving the saddle-point linear system at each step for quadratic convergence:
#
# $$
# \begin{bmatrix} \nabla_{\mathbf{x}\mathbf{x}}^2 \mathcal{L} & \mathbf{A}^{\mathsf{T}} \\ \mathbf{A} & \mathbf{0} \end{bmatrix} \begin{bmatrix} \mathbf{p}_k \\ \boldsymbol{\lambda}_{k+1} \end{bmatrix} = -\begin{bmatrix} \nabla f(\mathbf{x}_k) \\ \mathbf{c}(\mathbf{x}_k) \end{bmatrix} \tag{11.6}
# $$
#
# ### Primal-Dual Interior-Point Linear Programming
#
# Standard-form linear programming minimises $\mathbf{c}^{\mathsf{T}}\mathbf{x}$ subject to
# $\mathbf{A}\mathbf{x} = \mathbf{b}, \mathbf{x} \ge \mathbf{0}$, paired with its dual
# $\max \mathbf{b}^{\mathsf{T}}\mathbf{y}$ subject to $\mathbf{A}^{\mathsf{T}}\mathbf{y} + \mathbf{s} = \mathbf{c}, \mathbf{s} \ge \mathbf{0}$.
# **Mehrotra's predictor-corrector interior-point method** keeps $(\mathbf{x}, \mathbf{s}) > \mathbf{0}$
# strictly interior and takes damped Newton steps toward the perturbed centrality condition
# $x_j s_j = \sigma \mu$, where $\mu = \mathbf{x}^{\mathsf{T}}\mathbf{s} / n$ is the normalized
# duality gap and $\sigma = (\mu_{\text{aff}} / \mu)^3$ is chosen adaptively from an affine-scaling
# predictor step.
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $\mathbf{g} _ k, \mathbf{H} _ k, \kappa$ | Objective gradient, Hessian (or inverse-Hessian in BFGS), and condition number | Objective / variable units; $\kappa \ge 1$ |
# | $\mathbf{s} _ k, \mathbf{y} _ k, \Delta_k$ | Quasi-Newton step $\mathbf{x} _ {k+1} - \mathbf{x} _ k$, gradient change, and trust radius | Variable / gradient units |
# | $\boldsymbol{\lambda}^{\ast}, \boldsymbol{\nu}^{\ast}$ | Equality and inequality KKT Lagrange multipliers (constraint shadow sensitivities) | Objective per constraint unit; $\nu_j^{\ast} \ge 0$ |
# | $\mu, \sigma$ | Penalty / barrier parameter and Mehrotra centring ratio $(\mu_{\text{aff}} / \mu)^3$ | Positive scalars |
# | $R, t, P, L$ | Tubular column mean radius, wall thickness, axial load, and length | $\text{m}$, $\text{m}$, $\text{N}$, $\text{m}$ |
#
# ### Worked Arithmetic Example
#
# Solve the minimum-weight tubular steel column KKT optimum by hand before running the numerical
# optimiser. Given $P = 10^4\text{ N}$, $L = 5.0\text{ m}$, $E = 2.1 \times 10^{11}\text{ Pa}$,
# $\rho = 7850\text{ kg m}^{-3}$, $\sigma_{\text{allow}} = 2.5 \times 10^8\text{ Pa}$, reference
# dimensions $R_0 = 0.05\text{ m}, t_0 = 0.005\text{ m}$ (reference mass
# $w_0 = 2\pi \rho L R_0 t_0 = 61.6538\text{ kg}$ ), and log-scaled design variables
# $z_1 = \ln(R / R_0), z_2 = \ln(t / t_0)$:
#
# 1. **Identify active physical constraints:** Minimising normalised mass $w(\mathbf{z}) = R t / (R_0 t_0) = e^{z_1 + z_2}$
#    pushes both $R$ and $t$ downward. Because Euler buckling resistance $P_{\text{cr}} = \pi^3 E R^3 t / (4 L^2)$
#    scales as $R^3 t$ whereas mass scales as $R t$, structural efficiency strongly favours maximum
#    radius and minimum allowable thickness: $t^{\ast} = t_{\min} = 0.002000\text{ m}$ ( $2.000\text{ mm}$ ).
# 2. **Solve Euler buckling equality for optimal radius:** Setting $P_{\text{cr}}(R^{\ast}, t^{\ast}) = P$ gives
#    $R^{\ast} = [4 P L^2 / (\pi^3 E t^{\ast})]^{1/3} = [4(10^4)(25) / (\pi^3 \cdot 2.1 \times 10^{11} \cdot 0.002)]^{1/3} = 0.042504\text{ m}$
#    ( $42.50\text{ mm}$ ), yielding minimum column mass $m^{\ast} = 2\pi(7850)(5.0)(0.042504)(0.002) = 20.964\text{ kg}$
#    ( $w^{\ast} = m^{\ast} / w_0 = 0.34004$ ).
# 3. **Check inactive constraints:** Axial stress is $P / (2\pi R^{\ast} t^{\ast}) = 18.72\text{ MPa} \ll 250\text{ MPa}$
#    ( $g_{\text{stress}} = -0.925 < 0$ ), and wall slenderness is $R^{\ast} / t^{\ast} = 21.25 < 50$
#    ( $g_{\text{local}} = -0.575 < 0$ ).
# 4. **Analytical KKT multipliers:** At the optimum where $g_{\text{Euler}}(\mathbf{z}) = e^{-3 z_1 - z_2 + c_E} - 1 = 0$
#    and $g_{t}(\mathbf{z}) = 1 - e^{z_2 + c_t} = 0$, the gradients are $\nabla w = w^{\ast}[1, 1]^{\mathsf{T}}$,
#    $\nabla g_{\text{Euler}} = [-3, -1]^{\mathsf{T}}$, and $\nabla g_t = [0, -1]^{\mathsf{T}}$.
#    KKT stationarity $w^{\ast}[1, 1]^{\mathsf{T}} + \nu_{\text{Euler}}^{\ast}[-3, -1]^{\mathsf{T}} + \nu_t^{\ast}[0, -1]^{\mathsf{T}} = \mathbf{0}$
#    gives $\nu_{\text{Euler}}^{\ast} = w^{\ast} / 3 = 0.1133$ and $\nu_t^{\ast} = 2 w^{\ast} / 3 = 0.2267$,
#    both strictly positive as required by dual feasibility (11.4).
#
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# Two compact algorithms form the workhorses of large-scale unconstrained and equality-constrained
# smooth optimisation: (1) Nocedal's **two-loop L-BFGS recursion**, which computes the quasi-Newton
# search direction $\mathbf{p} _ k = -\mathbf{H} _ k \mathbf{g} _ k$ from the $m$ most recent $(\mathbf{s} _ j, \mathbf{y} _ j)$
# pairs using only vector inner products, and (2) one **equality SQP saddle-point step** solving
# equation (11.6). We implement both in pure NumPy below and verify them against `engnumeric.optimize`.

# %%
def scratch_lbfgs_direction(g: np.ndarray, S_hist: list[np.ndarray], Y_hist: list[np.ndarray]) -> np.ndarray:
    """Pure-NumPy two-loop recursion returning -H_k g_k from stored (s_j, y_j) pairs."""
    q_vec = g.copy()
    alphas = []
    for s_j, y_j in reversed(list(zip(S_hist, Y_hist))):
        alpha_j = float((s_j @ q_vec) / (y_j @ s_j))
        alphas.append(alpha_j)
        q_vec = q_vec - alpha_j * y_j
    gamma_k = float((S_hist[-1] @ Y_hist[-1]) / (Y_hist[-1] @ Y_hist[-1])) if S_hist else 1.0
    r_vec = gamma_k * q_vec
    for (s_j, y_j), alpha_j in zip(zip(S_hist, Y_hist), reversed(alphas)):
        beta_j = float((y_j @ r_vec) / (y_j @ s_j))
        r_vec = r_vec + s_j * (alpha_j - beta_j)
    return -r_vec


def scratch_sqp_equality(f_grad, hess_L, c_fn, c_jac, x0: np.ndarray, tol: float = 1e-11) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Pure-NumPy Newton-KKT equality SQP loop solving [[W, A^T], [A, 0]] [p, lam] = [-g, -c]."""
    x = np.asarray(x0, dtype=float).copy()
    A0 = np.atleast_2d(c_jac(x))
    lam = np.linalg.lstsq(A0.T, -f_grad(x), rcond=None)[0]
    steps = []
    for _ in range(50):
        g_val = f_grad(x)
        c_val = np.asarray(c_fn(x), dtype=float)
        A_mat = np.atleast_2d(c_jac(x))
        W_mat = hess_L(x, lam)
        n_v, m_c = len(x), len(c_val)
        kkt_mat = np.block([[W_mat, A_mat.T], [A_mat, np.zeros((m_c, m_c))]])
        sol = np.linalg.solve(kkt_mat, -np.r_[g_val, c_val])
        p_step, lam = sol[:n_v], sol[n_v:]
        x = x + p_step
        steps.append(float(np.linalg.norm(p_step)))
        if steps[-1] <= tol:
            break
    return x, lam, steps


# 1. Verify 2-step L-BFGS two-loop direction matches explicit dense L-BFGS matrix H_k @ (-g_k) identically
def explicit_lbfgs_matrix(S_hist: list[np.ndarray], Y_hist: list[np.ndarray], n_dim: int) -> np.ndarray:
    gamma = float((S_hist[-1] @ Y_hist[-1]) / (Y_hist[-1] @ Y_hist[-1])) if S_hist else 1.0
    H_mat = gamma * np.eye(n_dim)
    for s_j, y_j in zip(S_hist, Y_hist):
        rho_j = 1.0 / float(s_j @ y_j)
        V_j = np.eye(n_dim) - rho_j * np.outer(s_j, y_j)
        H_mat = V_j @ H_mat @ V_j.T + rho_j * np.outer(s_j, s_j)
    return H_mat


x_cur = np.array([-1.2, 1.0])
g_cur = opt.rosenbrock_grad(x_cur)
S_pair, Y_pair = [], []
for _ in range(3):
    H_dense = explicit_lbfgs_matrix(S_pair, Y_pair, 2)
    p_lbfgs = scratch_lbfgs_direction(g_cur, S_pair, Y_pair)
    p_dense = -H_dense @ g_cur
    assert np.allclose(p_lbfgs, p_dense, rtol=1e-13, atol=1e-13)
    a_step = opt.wolfe(opt.rosenbrock, opt.rosenbrock_grad, x_cur, p_lbfgs)
    s_vec = a_step * p_lbfgs
    x_next = x_cur + s_vec
    g_next = opt.rosenbrock_grad(x_next)
    y_vec = g_next - g_cur
    S_pair.append(s_vec)
    Y_pair.append(y_vec)
    H_after = explicit_lbfgs_matrix(S_pair, Y_pair, 2)
    assert np.allclose(H_after @ y_vec, s_vec, atol=1e-13)  # exact secant condition
    x_cur, g_cur = x_next, g_next
H_dense = explicit_lbfgs_matrix(S_pair, Y_pair, 2)
assert np.allclose(scratch_lbfgs_direction(g_cur, S_pair, Y_pair), -H_dense @ g_cur, rtol=1e-13, atol=1e-13)

# 2. Verify scratch equality SQP on min (x1 + x2) s.t. x1^2 + x2^2 - 2 = 0 (exact x* = (-1, -1), lam* = 0.5)
x_sqp_scr, lam_sqp_scr, hist_sqp_scr = scratch_sqp_equality(
    lambda x: np.array([1.0, 1.0]),
    lambda x, lam: 2.0 * lam[0] * np.eye(2),
    lambda x: np.array([x[0] ** 2 + x[1] ** 2 - 2.0]),
    lambda x: 2.0 * x.reshape(1, 2),
    np.array([-0.8, -1.3]),
)
sqp_lib = opt.sqp_equality(
    lambda x: x[0] + x[1],
    lambda x: np.array([1.0, 1.0]),
    lambda x, lam: 2.0 * lam[0] * np.eye(2),
    lambda x: np.array([x[0] ** 2 + x[1] ** 2 - 2.0]),
    lambda x: 2.0 * x.reshape(1, 2),
    [-0.8, -1.3],
)
assert np.allclose(x_sqp_scr, [-1.0, -1.0], atol=1e-12) and np.allclose(x_sqp_scr, sqp_lib["x"], atol=1e-12)
assert abs(lam_sqp_scr[0] - 0.5) < 1e-12

print(
    f"Two-loop L-BFGS vs dense rank-2 BFGS direction discrepancy: "
    f"{np.max(np.abs(scratch_lbfgs_direction(g_cur, S_pair, Y_pair) - (-H_dense @ g_cur))):.2e}\n"
    f"Equality SQP quadratic step norms: {[f'{s:.1e}' for s in hist_sqp_scr]} -> x* = {np.round(x_sqp_scr, 10)}, lambda* = {lam_sqp_scr[0]:.10f}"
)

# %% [markdown]
# > **Numerical Watch-Outs:**
# > - **Armijo backtracking alone can corrupt BFGS positive-definiteness:** Simple backtracking
# >   checks sufficient decrease $f(\mathbf{x} + \alpha\mathbf{p}) \le f(\mathbf{x}) + c_1 \alpha \mathbf{g}^{\mathsf{T}}\mathbf{p}$
# >   without checking slope flattening, permitting steps where $\mathbf{s} _ k^{\mathsf{T}}\mathbf{y} _ k \le 0$.
# >   Dividing by $\mathbf{s} _ k^{\mathsf{T}}\mathbf{y} _ k \le 0$ in equation (11.3) makes $\mathbf{H} _ {k+1}$
# >   indefinite or singular. Always pair BFGS/L-BFGS with a strong Wolfe line search and skip updates
# >   whenever $\mathbf{s} _ k^{\mathsf{T}}\mathbf{y} _ k \le 10^{-14}\lVert\mathbf{s} _ k\rVert\lVert\mathbf{y} _ k\rVert$.
# > - **Unscaled physical design variables crash constrained solvers:** In raw metres on our tubular
# >   column, finite-difference Jacobians mix $R \sim 10^{-2}$ and $t \sim 10^{-3}$ while trial
# >   steps easily cross $t \le 0$ where $1 / (R^3 t)$ changes sign or overflows — causing SciPy's
# >   `SLSQP` to fail outright in raw coordinates while converging in milliseconds under dimensionless
# >   logarithmic variables $z_1 = \ln(R / R_0), z_2 = \ln(t / t_0)$.
# > - **Initialising equality-SQP multipliers at zero:** If $f(\mathbf{x}) = x_1 + x_2$ is linear,
# >   $\nabla^2 f(\mathbf{x}) = \mathbf{0}$, so starting SQP at $\boldsymbol{\lambda} _ 0 = \mathbf{0}$
# >   makes the upper-left block $\nabla _ {\mathbf{x}\mathbf{x}}^2 \mathcal{L} = \mathbf{0}$ singular
# >   on the nullspace of $\mathbf{A}$. Estimate $\boldsymbol{\lambda} _ 0$ via least squares from
# >   $\mathbf{A}(\mathbf{x} _ 0)^{\mathsf{T}}\boldsymbol{\lambda} _ 0 \approx -\nabla f(\mathbf{x} _ 0)$
# >   before the first KKT solve.
#
# ## 4. Library Workflow and Publication Visuals
#
# ### Unconstrained Solvers on Quadratic and Rosenbrock Banana Valleys
#
# We first verify the exact Kantorovich contraction factor $((\kappa - 1)/(\kappa + 1))^2 = (19/21)^2 = 0.818594$
# on the $\kappa = 20$ elongated quadratic $f_Q(\mathbf{x}) = \frac{1}{2}(x_1^2 + 20 x_2^2)$ from
# $\mathbf{x} _ 0 = (20, 1)$, and then benchmark six unconstrained methods on Rosenbrock's curved
# valley $f_R(x_1, x_2) = (1 - x_1)^2 + 100(x_2 - x_1^2)^2$ starting at $\mathbf{x} _ 0 = (-1.2, 1.0)$.

# %%
A_quad = np.diag([1.0, 20.0])
f_quad = lambda x: 0.5 * float(x @ A_quad @ x)
sd_quad = opt.steepest_descent(f_quad, [20.0, 1.0], lambda x: A_quad @ x, tol=1e-8, exact_quadratic_A=A_quad)
q_hist = np.array(sd_quad.history)
q_vals = np.array([f_quad(pt) for pt in q_hist])
kantorovich_ratio = float(np.mean(q_vals[1:15] / q_vals[:14]))
assert abs(kantorovich_ratio - (19.0 / 21.0) ** 2) < 1e-3

x0_ros = [-1.2, 1.0]
ros_runs = {
    "Modified Newton": opt.newton(opt.rosenbrock, x0_ros, opt.rosenbrock_grad, opt.rosenbrock_hess),
    "Dogleg trust region": opt.trust_region(opt.rosenbrock, x0_ros, opt.rosenbrock_grad, opt.rosenbrock_hess),
    "BFGS quasi-Newton": opt.bfgs(opt.rosenbrock, x0_ros, opt.rosenbrock_grad),
    "L-BFGS (m = 7)": opt.lbfgs(opt.rosenbrock, x0_ros, opt.rosenbrock_grad, m=7),
    "Nonlinear CG (PR+)": opt.nonlinear_cg(opt.rosenbrock, x0_ros, opt.rosenbrock_grad, variant="PR+"),
    "Nelder-Mead simplex": opt.nelder_mead(opt.rosenbrock, x0_ros),
}

ros_rows = []
for name, res in ros_runs.items():
    err_x = float(np.linalg.norm(res.x - np.array([1.0, 1.0])))
    assert err_x < 1e-6
    ros_rows.append((name, res.iterations, float(opt.rosenbrock(res.x)), err_x))

table(
    ros_rows,
    ["Unconstrained solver", "Iterations", "Final f(x)", "Solution error ||x - x*||_2"],
    fmt="%.3e",
)
print(f"\nQuadratic (kappa=20) steepest descent: {sd_quad.iterations} iterations; empirical f_(k+1)/f_k = {kantorovich_ratio:.6f} vs (19/21)^2 = {(19/21)**2:.6f}")

# %% [markdown]
# #### How to Read the Rosenbrock Benchmark Table
#
# - **Second-order versus quasi-Newton versus derivative-free budgets:** `Modified Newton` and
#   `Dogleg trust region` evaluate exact $2 \times 2$ Hessians and reach $(1, 1)$ to $10^{-13}$ in
#   roughly $20\text{--}25$ steps. `BFGS` and `L-BFGS (m = 7)` use *only first derivatives*, taking
#   roughly $34\text{--}38$ iterations as they learn valley curvature on the fly before snapping in
#   superlinearly over the final five steps. `Nonlinear CG (PR+)` requires zero matrix storage and
#   finishes in $35$ iterations, while derivative-free `Nelder-Mead` crawls down the curved banana
#   trough in $129$ simplex iterations via reflections and contractions.

# %%
fig, axes = figure(1, 2)

# Panel (a): Solver trajectories along Rosenbrock's curved banana valley
xg_r = np.linspace(-1.45, 1.35, 260)
yg_r = np.linspace(-0.35, 1.35, 260)
XX_r, YY_r = np.meshgrid(xg_r, yg_r)
ZZ_r = (1.0 - XX_r) ** 2 + 100.0 * (YY_r - XX_r**2) ** 2
axes[0].contour(XX_r, YY_r, ZZ_r, levels=np.logspace(-0.8, 3.0, 14), colors=COLORS["muted"], linewidths=0.55, alpha=0.45)

traj_specs = [
    ("Modified Newton", COLORS["cobalt"], "o-", 3.2),
    ("Dogleg trust region", COLORS["cerulean"], "s--", 2.8),
    ("BFGS quasi-Newton", COLORS["crimson"], ".-", 3.2),
    ("Nonlinear CG (PR+)", COLORS["coral"], ":", 0.0),
]
for nm, col, style, msz in traj_specs:
    H_pts = np.array(ros_runs[nm].history)
    axes[0].plot(H_pts[:, 0], H_pts[:, 1], style, color=col, ms=msz, lw=1.35, label=f"{nm} ({ros_runs[nm].iterations})")
axes[0].scatter([1.0], [1.0], color=COLORS["ink"], marker="*", s=70, zorder=6, label="Minimum $(1, 1)$")
axes[0].set_xlim(-1.45, 1.35)
axes[0].set_ylim(-0.32, 1.48)
axes[0].set_xlabel("Design coordinate $x_1$ (-)")
axes[0].set_ylabel("Design coordinate $x_2$ (-)")
axes[0].legend(loc="upper center", frameon=True, facecolor="white", framealpha=0.92, edgecolor=COLORS["muted"], fontsize=6.7)
panel_label(axes[0], "(a)", "Trajectories on Rosenbrock valley")

# Panel (b): Semilogy gradient-norm convergence rates (quadratic vs superlinear vs linear)
for nm, col, ls in (
    ("Modified Newton", COLORS["cobalt"], "-"),
    ("Dogleg trust region", COLORS["cerulean"], "--"),
    ("BFGS quasi-Newton", COLORS["crimson"], "-"),
    ("L-BFGS (m = 7)", COLORS["plum"], "-."),
):
    g_norms = np.maximum(np.array(ros_runs[nm].residuals), 1e-16)
    axes[1].semilogy(np.arange(len(g_norms)), g_norms, ls=ls, color=col, lw=1.55, label=nm)
sd_gn = np.maximum(np.array(sd_quad.residuals[:75]), 1e-16)
axes[1].semilogy(np.arange(len(sd_gn)), sd_gn, ":", color=COLORS["coral"], lw=1.6, label="Steepest descent ($\\kappa = 20$)")
axes[1].set_xlim(0, 72)
axes[1].set_ylim(1e-14, 1e3)
axes[1].set_xlabel("Iteration $k$ (-)")
axes[1].set_ylabel("Gradient norm $\\|\\nabla f(\\mathbf{x}_k)\\|_2$ (-)")
axes[1].legend(loc="upper right", fontsize=7.0)
panel_label(axes[1], "(b)", "Quadratic, superlinear & linear rates")

show_figure(fig, "ch11_unconstrained_paths_and_rates")

# %% [markdown]
# **Figure 11.1.** (a) Optimization trajectories of Modified Newton, dogleg trust-region Newton, BFGS, and Polak–Ribière+ nonlinear CG along Rosenbrock's curved valley. (b) Linear, superlinear, and quadratic gradient-norm decay rates.
#
# ### Minimum-Weight Tubular Steel Column, Interior-Point LP, and Global Search
#
# Next we execute our full engineering design study on the $5.0\text{ m}$ tubular steel column using
# `opt.augmented_lagrangian` in dimensionless logarithmic coordinates, verify the analytical KKT
# solution $(R^{\ast} = 42.50\text{ mm}, t^{\ast} = 2.000\text{ mm}, m^{\ast} = 20.96\text{ kg})$
# and multipliers $(\nu_{\text{Euler}}^{\ast} = 0.1133, \nu_t^{\ast} = 0.2267)$ derived in Section 2,
# verify `opt.kkt_residual`, and demonstrate how SciPy's `SLSQP` agrees in log-scaled variables while
# diverging in raw SI metres. Finally, we solve the Wyndor Glass production linear program via
# Mehrotra's interior-point solver `opt.linprog_inequality` and compare global `opt.differential_evolution`
# against local `opt.bfgs` on the 4-D Rastrigin landscape containing $\sim 10^4$ local minima.

# %%
P_load, L_col, E_col, rho_col, s_allow = 10.0e3, 5.0, 210.0e9, 7850.0, 250.0e6
R0_ref, t0_ref = 0.05, 0.005
w0_ref = rho_col * L_col * 2.0 * np.pi * R0_ref * t0_ref

Rt_map = lambda z: (R0_ref * np.exp(z[0]), t0_ref * np.exp(z[1]))
weight_norm = lambda z: (2.0 * np.pi * rho_col * L_col * Rt_map(z)[0] * Rt_map(z)[1]) / w0_ref
col_ineq = [
    lambda z: P_load / (2.0 * np.pi * Rt_map(z)[0] * Rt_map(z)[1]) / s_allow - 1.0,
    lambda z: P_load / (np.pi**3 * E_col * (Rt_map(z)[0] ** 3) * Rt_map(z)[1] / (4.0 * L_col**2)) - 1.0,
    lambda z: (Rt_map(z)[0] / Rt_map(z)[1]) / 50.0 - 1.0,
    lambda z: 1.0 - Rt_map(z)[1] / 0.002,
]

al_col = opt.augmented_lagrangian(weight_norm, [0.0, 0.0], ineq=col_ineq, mu=10.0, tol=1e-10)
R_opt, t_opt = Rt_map(al_col["x"])
m_opt = weight_norm(al_col["x"]) * w0_ref

# Analytical closed-form KKT verification
t_exact = 0.002
R_exact = ((4.0 * P_load * L_col**2) / (np.pi**3 * E_col * t_exact)) ** (1.0 / 3.0)
w_exact = (R_exact * t_exact) / (R0_ref * t0_ref)
assert abs(R_opt - R_exact) / R_exact < 1e-6 and abs(t_opt - t_exact) / t_exact < 1e-6
assert abs(al_col["nu"][1] - w_exact / 3.0) < 1e-3 and abs(al_col["nu"][3] - 2.0 * w_exact / 3.0) < 1e-3

kkt_col = opt.kkt_residual(
    lambda z: opt.grad_fd(weight_norm, z),
    al_col["x"],
    ineq=col_ineq,
    ineq_grads=[lambda z, g=g: opt.grad_fd(g, z) for g in col_ineq],
    nu=al_col["nu"],
)
assert kkt_col < 1e-6

# Compare SciPy SLSQP in log-scaled variables vs raw SI metres
slsqp_scaled = sopt.minimize(
    weight_norm,
    [0.0, 0.0],
    constraints=[{"type": "ineq", "fun": lambda z, g=g: -g(z)} for g in col_ineq],
    method="SLSQP",
    options={"ftol": 1e-14},
)
assert np.allclose(Rt_map(slsqp_scaled.x), [R_opt, t_opt], rtol=1e-5)

raw_cons = [
    lambda v: P_load / (2.0 * np.pi * v[0] * v[1]) / s_allow - 1.0,
    lambda v: P_load / (np.pi**3 * E_col * (v[0] ** 3) * v[1] / (4.0 * L_col**2)) - 1.0,
    lambda v: (v[0] / v[1]) / 50.0 - 1.0,
    lambda v: 1.0 - v[1] / 0.002,
]
slsqp_raw = sopt.minimize(
    lambda v: 2.0 * np.pi * rho_col * L_col * v[0] * v[1],
    [0.05, 0.005],
    constraints=[{"type": "ineq", "fun": lambda v, g=g: -g(v)} for g in raw_cons],
    method="SLSQP",
)

col_names = ("Compressive yield", "Euler buckling (K=2)", "Local buckling R/t<=50", "Min thickness t>=2 mm")
table(
    [(nm, g(al_col["x"]), nu, "Active" if nu > 1e-5 else "Inactive") for nm, g, nu in zip(col_names, col_ineq, al_col["nu"])],
    ["Column constraint", "Residual g(z*) <= 0", "KKT multiplier nu*", "Status"],
    fmt="%.4f",
)

# Equality constraint violation comparison (Penalty vs Augmented Lagrangian vs SQP) + Interior-point LP + DE
f_circ = lambda x: x[0] + x[1]
h_circ = lambda x: x[0] ** 2 + x[1] ** 2 - 2.0
pen_circ = opt.penalty(f_circ, [0.5, 0.2], eq=[h_circ], outer=8)
al_circ = opt.augmented_lagrangian(f_circ, [0.5, 0.2], eq=[h_circ], mu=10.0, tol=1e-12)

lp_wyndor = opt.linprog_inequality([-3.0, -5.0], [[1, 0], [0, 2], [3, 2]], [4, 12, 18])
assert np.allclose(lp_wyndor["x"], [2.0, 6.0], atol=1e-6) and abs(-lp_wyndor["fun"] - 36.0) < 1e-6
assert np.allclose(lp_wyndor["shadow_prices"], [0.0, 1.5, 1.0], atol=1e-6)

de_rast = opt.differential_evolution(opt.rastrigin, [(-5.12, 5.12)] * 4, rng=R(0))
bfgs_rast = opt.bfgs(opt.rastrigin, [2.2, -1.1, 3.3, 0.7])
assert de_rast["fun"] < 1e-7 and opt.rastrigin(bfgs_rast.x) > 9.0

print(
    f"\nOptimal column: R* = {R_opt * 1e3:.2f} mm, t* = {t_opt * 1e3:.3f} mm, mass = {m_opt:.3f} kg (KKT residual = {kkt_col:.2e})\n"
    f"SciPy SLSQP in raw SI metres converged: {slsqp_raw.success} ({slsqp_raw.message})\n"
    f"Wyndor LP interior-point: x* = {np.round(lp_wyndor['x'], 4)}, max profit = {-lp_wyndor['fun']:.2f}, shadow prices = {np.round(lp_wyndor['shadow_prices'], 4)}\n"
    f"4-D Rastrigin: Differential Evolution f* = {de_rast['fun']:.2e} vs local BFGS trapped at f = {opt.rastrigin(bfgs_rast.x):.2f}"
)

# %%
fig, axes = figure(1, 2)

# Panel (a): Tubular steel column feasible design space in (R, t) millimetres
R_mm = np.linspace(18.0, 115.0, 300)
t_mm = np.linspace(1.0, 8.0, 260)
RR, TT = np.meshgrid(R_mm, t_mm)
MM_kg = 2.0 * np.pi * rho_col * L_col * (RR * 1e-3) * (TT * 1e-3)

t_yield_mm = 1e3 * P_load / (2.0 * np.pi * (R_mm * 1e-3) * s_allow)
t_euler_mm = 1e3 * (4.0 * P_load * L_col**2) / (np.pi**3 * E_col * (R_mm * 1e-3) ** 3)
t_local_mm = R_mm / 50.0
t_bound_mm = np.maximum.reduce([t_yield_mm, t_euler_mm, t_local_mm, np.full_like(R_mm, 2.0)])

axes[0].fill_between(R_mm, t_bound_mm, 8.0, where=(t_bound_mm <= 8.0), color=COLORS["ice"], alpha=0.65, label="Feasible design region")
cs_m = axes[0].contour(RR, TT, MM_kg, levels=[15, 25, 40, 60, 90], colors=COLORS["muted"], linewidths=0.65, linestyles=":")
axes[0].clabel(cs_m, fmt="%d kg", fontsize=7.0)
axes[0].plot(R_mm, t_euler_mm, "-", color=COLORS["cobalt"], lw=1.7, label="Euler buckling ($K = 2$)")
axes[0].axhline(2.0, color=COLORS["crimson"], ls="--", lw=1.6, label="Min gauge $t = 2$ mm")
axes[0].plot(R_mm, t_local_mm, "-.", color=COLORS["plum"], lw=1.4, label="Local buckling $R/t = 50$")
axes[0].plot(R_mm, t_yield_mm, ":", color=COLORS["coral"], lw=1.5, label="Yield $\\sigma_{\\mathrm{allow}} = 250$ MPa")
axes[0].scatter([R_opt * 1e3], [t_opt * 1e3], color=COLORS["ink"], marker="*", s=85, zorder=6, label=f"Optimum ({m_opt:.1f} kg)")
axes[0].set_xlim(20.0, 115.0)
axes[0].set_ylim(1.0, 7.5)
axes[0].set_xlabel("Column mean radius $R$ (mm)")
axes[0].set_ylabel("Wall thickness $t$ (mm)")
axes[0].legend(loc="upper right", fontsize=6.8)
panel_label(axes[0], "(a)", "Tubular column KKT design space")

# Panel (b): Constrained & interior-point convergence (Penalty vs Aug-Lag vs SQP vs Mehrotra LP)
pen_viols = [v for _, _, v in pen_circ["history"]]
axes[1].semilogy(np.arange(1, len(pen_viols) + 1), pen_viols, "s--", color=COLORS["crimson"], lw=1.55, label="Quadratic penalty ($\\mu \\times 10^k$)")
axes[1].semilogy(
    np.arange(1, len(al_circ["violation_history"]) + 1),
    np.maximum(al_circ["violation_history"], 1e-16),
    "o-",
    color=COLORS["cobalt"],
    lw=1.6,
    label="Augmented Lagrangian ($\\mu = 10$)",
)
axes[1].semilogy(
    np.arange(1, len(sqp_lib["step_history"]) + 1),
    np.maximum(sqp_lib["step_history"], 1e-16),
    "^-",
    color=COLORS["plum"],
    lw=1.7,
    label="Equality SQP step $\\|\\mathbf{p}_k\\|_2$",
)
axes[1].semilogy(
    np.arange(len(lp_wyndor["gap_history"])),
    np.maximum(lp_wyndor["gap_history"], 1e-16),
    "d-.",
    color=COLORS["cerulean"],
    lw=1.6,
    label="Mehrotra LP duality gap $\\mu_k$",
)
axes[1].set_xlim(0, 9.5)
axes[1].set_ylim(1e-15, 5e1)
axes[1].set_xlabel("Outer / interior-point iteration $k$ (-)")
axes[1].set_ylabel("Constraint violation or duality gap (-)")
axes[1].legend(loc="upper right", fontsize=6.9)
panel_label(axes[1], "(b)", "Constrained & interior-point rates")

show_figure(fig, "ch11_column_design_and_interior_point")

# %% [markdown]
# **Figure 11.2.** (a) Feasible region, active Euler-buckling and minimum-thickness ( $t = 2\text{ mm}$ ) boundaries, and KKT minimum-mass optimum for a tubular steel column. (b) Constraint-violation decay in augmented Lagrangian / equality SQP and superlinear duality-gap contraction in Mehrotra's primal–dual interior-point LP solver.
#
# ### How to Read Figures 11.1 and 11.2
#
# - **Figure 11.1(a) — Rosenbrock banana-valley trajectories (Tier 1 analytical test surface):**
#   Starting at $(-1.2, 1.0)$ on the steep left wall, every solver first drops into the parabolic
#   trough $x_2 \approx x_1^2$ and then tracks its gently sloping floor around to $(1, 1)$. Modified
#   Newton and dogleg trust-region steps hug the curved floor directly, whereas BFGS takes slightly
#   shorter exploratory chords while building curvature information from gradient differences.
# - **Figure 11.1(b) — Convergence-rate hierarchy:** On semi-log axes, steepest descent on the
#   $\kappa = 20$ quadratic decays along a straight line (linear rate), BFGS and L-BFGS curve
#   downward with accelerating slope (superlinear rate), and Modified Newton / Trust Region plunge
#   vertically at the end (quadratic rate, doubling accurate digits per step).
# - **Figure 11.2(a) — Tubular steel column design space:** Dotted hyperbolas show constant-mass
#   contours $m \propto R t$ decreasing toward the lower-left origin. The shaded blue feasible region
#   is bounded from below by the solid cobalt Euler buckling curve $t \propto R^{-3}$ at small radii,
#   the dashed crimson $t = 2\text{ mm}$ minimum-gauge line at intermediate radii, and the dash-dot
#   plum $R / t = 50$ local-buckling ray beyond $R = 100\text{ mm}$. The black star marks the global
#   minimum ( $20.96\text{ kg}$ ) wedged tightly at the intersection of Euler buckling and minimum wall
#   thickness, while the coral yield curve sits far outside the active envelope.
# - **Figure 11.2(b) — Constrained and interior-point convergence:** Quadratic penalty reduces
#   infeasibility by roughly one decade per $10\times$ penalty escalation ( $\mu$ reaching $10^7$ by step
#   8), whereas the augmented Lagrangian at fixed $\mu = 10$ drops to $1.1 \times 10^{-9}$ by outer update 5
#   (its finite-difference inner-BFGS floor), equality SQP converges quadratically in 5 steps
#   ( $3.8 \times 10^{-1} \to 5.5 \times 10^{-2} \to 1.4 \times 10^{-3} \to 1.8 \times 10^{-6} \to 3.3 \times 10^{-12}$ ),
#   and Mehrotra's predictor-corrector LP closes the duality gap by thirteen orders of magnitude in 6 steps.
#
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Practical Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical / Algorithmic Cause | Consequence in Design or Fit | Preventive Action / Diagnostic Check |
# | :--- | :--- | :--- | :--- |
# | **Poor variable scaling / negative physical trials** | Optimizing raw variables differing by $10^2\text{--}10^6$ or defined only on $(0, \infty)$ | Ill-conditioned Hessians ( $\kappa \gg 1$ ); `NaN` or sign flips outside physical domain | Nondimensionalise relative to nominal design values and map positive dimensions via $x_j = x_{j,0} e^{z_j}$ |
# | **Finite-difference gradient noise floor** | Supplying noisy $\sim 10^{-7}$ FD gradients to BFGS with `tol = 1e-12` | Line search stalls repeatedly when directional slope hits rounding noise | Supply analytic / AD / complex-step gradients, or set gradient tolerance commensurate with noise and detect two-step stalls |
# | **Quadratic penalty ill-conditioning** | Driving $\mu \to 10^{10}$ without Lagrange multipliers | Subproblem Hessian condition number grows $\propto \mu$, stalling inner BFGS early | Use `augmented_lagrangian` (exact at moderate $\mu \sim 10$ ) or SQP |
# | **Local gradient solver on multimodal surface** | Running BFGS/SLSQP from a single initial guess on corrugated / periodic objectives | Converges rapidly to whichever local basin contains $\mathbf{x} _ 0$ | Use `differential_evolution` or multi-start Latin-hypercube global exploration followed by local BFGS polish |
#
# ### Key Takeaways
#
# - **Curvature eliminates steepest descent's condition-number zigzag:** BFGS and two-loop L-BFGS
#   achieve superlinear convergence from first derivatives alone whenever strong Wolfe line searches
#   enforce $\mathbf{s} _ k^{\mathsf{T}}\mathbf{y} _ k > 0$.
# - **KKT multipliers are quantitative engineering sensitivities:** Active inequality multipliers
#   $\nu_j^{\ast} > 0$ and LP shadow prices tell the designer immediately which physical code limit
#   or plant bottleneck governs cost, while inactive constraints carry $\nu_j^{\ast} = 0$.
# - **Augmented Lagrangians avoid penalty ill-conditioning, and SQP gives Newton speed:** Embedding
#   multiplier updates achieves exact feasibility at finite $\mu$, while Newton on the KKT
#   saddle-point system converges quadratically.
# - **Problem formulation determines solver reliability:** Dimensionless logarithmic scaling turns a
#   divergent raw-unit structural NLP into a well-conditioned convex-like problem in $\mathbf{z}$.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: Why does L-BFGS scale to aerodynamic shape optimisations with 1,000,000 surface variables where standard BFGS runs out of memory?</strong></summary>
#
# Standard BFGS stores and updates a dense $n \times n$ inverse-Hessian matrix $\mathbf{H} _ k$; at
# $n = 10^6$, storing $10^{12}$ `float64` entries would require $8\text{ TB}$ of RAM and
# $\mathcal{O}(n^2) = 10^{12}$ operations per step. L-BFGS stores only the last $m \approx 7$ vector
# pairs $(\mathbf{s} _ j, \mathbf{y} _ j)$, consuming $2 m n \times 8\text{ bytes} \approx 112\text{ MB}$
# and $4 m n$ arithmetic operations per iteration via the two-loop recursion.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: At the optimal tubular steel column design, the yield-stress constraint has residual g = −0.925 and multiplier ν = 0.0000. How much weight is saved if we upgrade from 250 MPa steel to high-strength 500 MPa steel (same Young's modulus E = 210 GPa)?</strong></summary>
#
# **Zero kilograms.** Complementary slackness ( $\nu_{\text{stress}}^{\ast} = 0$ because
# $g_{\text{stress}} < 0$ is strictly inactive) shows that the slender column is governed entirely by
# elastic Euler stiffness ( $E$ ) and the $2\text{ mm}$ minimum wall gauge — its working stress is only
# $18.7\text{ MPa}$. Raising yield strength $\sigma_{\text{allow}}$ without raising Young's modulus
# $E$ leaves the active boundary and the $20.96\text{ kg}$ optimum completely unchanged.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: Why does the strong Wolfe curvature condition guarantee that the BFGS inverse-Hessian update stays symmetric positive definite?</strong></summary>
#
# For any nonzero vector $\mathbf{v} \neq \mathbf{0}$, equation (11.3) gives
# $\mathbf{v}^{\mathsf{T}}\mathbf{H} _ {k+1}\mathbf{v} = \mathbf{w}^{\mathsf{T}}\mathbf{H} _ k\mathbf{w} + (\mathbf{s} _ k^{\mathsf{T}}\mathbf{v})^2 / (\mathbf{s} _ k^{\mathsf{T}}\mathbf{y} _ k)$,
# where $\mathbf{w} = (\mathbf{I} - \rho_k \mathbf{y} _ k\mathbf{s} _ k^{\mathsf{T}})\mathbf{v}$. If
# $\mathbf{H} _ k \succ 0$ and $\mathbf{s} _ k^{\mathsf{T}}\mathbf{y} _ k > 0$, both terms are
# non-negative and cannot vanish simultaneously (since $\mathbf{s} _ k^{\mathsf{T}}\mathbf{v} = 0 \implies \mathbf{w} = \mathbf{v} \neq \mathbf{0}$ ).
# The Wolfe curvature condition $\nabla f(\mathbf{x} _ {k+1})^{\mathsf{T}}\mathbf{p} _ k \ge c_2 \nabla f(\mathbf{x} _ k)^{\mathsf{T}}\mathbf{p} _ k$
# with $c_2 < 1$ and $\mathbf{g} _ k^{\mathsf{T}}\mathbf{p} _ k < 0$ directly implies
# $\mathbf{s} _ k^{\mathsf{T}}\mathbf{y} _ k \ge (c_2 - 1)\alpha_k \mathbf{g} _ k^{\mathsf{T}}\mathbf{p} _ k > 0$.
# </details>
#
# ## 6. Exercises and References
#
# Complete worked solutions with verification assertions and diagnostic plots are available in
# [Worked Solutions](../solutions/11_solutions.ipynb).
#
# 1. **[Verify] Minimum-weight tubular column under a 5 Hz natural-frequency vibration constraint:**
#    When machinery operates near the $L = 5.0\text{ m}$ free-standing column, lateral resonance must
#    be prevented by requiring the fundamental cantilever bending frequency
#    $f_1(R, t) = \frac{1.8751^2}{2\pi L^2}\sqrt{\frac{E I}{\rho A}}$ (with $I = \pi R^3 t$ and
#    $A = 2\pi R t$ ) to satisfy $f_1 \ge 5.0\text{ Hz}$, added as a fifth normalised inequality
#    $g_5(\mathbf{z}) = 1 - f_1(\mathbf{z}) / 5.0 \le 0$. Re-optimise the column with
#    `optimize.augmented_lagrangian`, prove algebraically why $f_1$ depends only on $R$ (independent
#    of $t$ ), identify which constraints switch from active to inactive, and verify the new KKT
#    multipliers against their closed-form analytical values.
# 2. **[Diagnose] Multi-product workshop linear program and shadow-price capacity expansion:**
#    A precision machine shop manufactures three assemblies returning unit profits
#    $\mathbf{p} = [40, 55, 30]^{\mathsf{T}}$ across four workstations (lathe, mill, drill,
#    assembly) with weekly hour capacities $\mathbf{b} = [120, 100, 60, 150]^{\mathsf{T}}$ and unit
#    hour consumption matrix `[[2, 3, 1], [1, 2, 2], [1, 1, 0.5], [3, 2, 2]]`. Solve the linear
#    program via `optimize.linprog_inequality`, identify bottleneck versus slack workstations from
#    the dual shadow prices, and verify quantitatively by re-solving the perturbed LP that purchasing
#    $10$ overtime hours on the highest-shadow-price workstation raises maximum profit by exactly
#    $10$ times its shadow price.
# 3. **[Extend] Standalone Armijo-backtracking steepest descent versus exact-step Kantorovich zigzag:**
#    Implement a standalone steepest-descent loop with Armijo backtracking
#    ( $\alpha \in \{1, 0.5, 0.25, \dots\}$, $c_1 = 10^{-4}$ ) using zero calls to `engnumeric`, and
#    minimise $f(\mathbf{x}) = \frac{1}{2}(x_1^2 + 20 x_2^2)$ from $\mathbf{x} _ 0 = (20, 1)$ to
#    $\lVert \nabla f \rVert_\infty \le 10^{-8}$. Compare its iteration count and path against
#    exact-line-search `optimize.steepest_descent`, explaining mathematically why inexact
#    backtracking steps break the two-direction Kantorovich zigzag and converge in *fewer* iterations.
#
# ### References
#
# - Boyd, S., & Vandenberghe, L. (2004). *Convex Optimization* (Chs. 5 and 11). Cambridge University
#   Press.
# - Mehrotra, S. (1992). On the implementation of a primal-dual interior point method. *SIAM Journal
#   on Optimization*, 2(4), 575–601.
# - Nocedal, J., & Wright, S. J. (2006). *Numerical Optimization* (2nd ed., Chs. 3, 4, 6, 12, 17,
#   and 18). Springer.
# - Rockafellar, R. T. (1973). A dual approach to solving nonlinear programming problems by
#   unconstrained optimization. *Mathematical Programming*, 5(1), 354–373.
# - Storn, R., & Price, K. (1997). Differential evolution — A simple and efficient heuristic for
#   global optimization over continuous spaces. *Journal of Global Optimization*, 11(4), 341–359.
