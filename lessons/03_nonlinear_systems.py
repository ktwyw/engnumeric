# %% [markdown]
# # 03 · Systems of Nonlinear Equations
#
# Most coupled engineering models consist of simultaneous nonlinear equations $\mathbf{F}(\mathbf{x}) = \mathbf{0}$
# in $n$ unknowns $\mathbf{x} \in \mathbb{R}^n$: the loop-closure angles of a multi-bar kinematic
# mechanism, the large-displacement nodal equilibrium of a shallow truss or arch, the reaction
# extents of a multi-species chemical reformer, or the implicit stage equations of a stiff ODE
# integrator. In dimensions $n \ge 2$, the Intermediate Value Theorem no longer yields a simple
# sign-change bracket, so open linearisation methods become essential. Newton's method generalises
# directly — replacing the scalar derivative $f'(x_k)$ by the $n \times n$ Jacobian matrix
# $\mathbf{J}(\mathbf{x} _ k)$ and solving a linear system at every step — inheriting local quadratic
# convergence near regular roots alongside global sensitivity, $O(n^2)$ Jacobian evaluation cost, and
# $O(n^3)$ factorisation cost. This chapter develops multivariate Newton iteration with analytic and
# finite-difference Jacobians, Armijo backtracking line-search globalisation, Broyden's rank-one
# quasi-Newton inverse update, natural-parameter continuation on a Grashof four-bar linkage, and
# homotopy path following.
#
# **Prerequisites:** [Chapter 01](01_floating_point_and_error_analysis.ipynb) and
# [Chapter 02](02_roots_of_equations.ipynb), multivariable Taylor expansion, partial derivatives, and
# matrix-vector linear algebra.
#
# **Estimated time:** 75 min.

# %%
from scipy import optimize as sopt
from engnumeric import floating as fl, roots

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Formulate and execute multivariate Newton–Raphson iteration** using either exact analytical
#    Jacobians or $\sqrt{\varepsilon_{\text{mach}}}$ scaled forward-difference Jacobians, and verify
#    quadratic residual decay near nonsingular roots.
# 2. **Globalise Newton's method with an Armijo backtracking line search** on the squared-norm merit
#    function $\phi(\mathbf{x}) = \frac{1}{2}\lVert\mathbf{F}(\mathbf{x})\rVert_2^2$, proving that
#    the Newton step is always a strict descent direction whenever $\mathbf{J}(\mathbf{x})$ is
#    invertible.
# 3. **Derive and apply Broyden's rank-one quasi-Newton method** via the Sherman–Morrison inverse
#    update to achieve superlinear convergence at one $\mathbf{F}$ evaluation and $O(n^2)$ arithmetic
#    work per step.
# 4. **Track smooth solution branches and reach distant roots** using natural-parameter continuation
#    (applied to full-revolution kinematics of a Grashof four-bar linkage without assembly-branch
#    jumping) and global homotopy continuation $\mathbf{H}(\mathbf{x}, t) = \mathbf{0}$.
#
# ### Engineering Context
#
# - **Planar mechanism kinematics (four-bar linkage):** Industrial presses, windscreen wipers, and
#   aircraft landing-gear deployments rely on four-bar linkages whose coupler angle $\theta_3$ and
#   rocker angle $\theta_4$ satisfy two trigonometric vector loop-closure equations at each input
#   crank angle $\theta_2$. Because two distinct geometric assemblies ("open" and "crossed") satisfy
#   loop closure at every crank angle, restarting a solver from an arbitrary fixed guess risks
#   unphysical mid-cycle jumps from one assembly branch to the other; seeding each crank angle with
#   the preceding converged posture (natural-parameter continuation) locks the simulation smoothly
#   onto the physical branch.
# - **Saturating nonlinearities and chemical/structural stability:** Systems containing sigmoidal
#   saturation ( $\arctan$, Arrhenius rates, or snap-through arch softening) produce nearly singular
#   Jacobians far from equilibrium. Undamped full Newton steps shoot toward infinity, making
#   line-search damping and homotopy deformation indispensable in process and structural simulators.
#
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Multivariate Newton's Method and Finite-Difference Jacobians
#
# Given $\mathbf{F} : \mathbb{R}^n \to \mathbb{R}^n$ continuously differentiable with Jacobian matrix
# $J_{ij}(\mathbf{x}) = \partial F_i(\mathbf{x}) / \partial x_j$, first-order Taylor expansion around
# $\mathbf{x} _ k$ gives $\mathbf{F}(\mathbf{x} _ k + \Delta\mathbf{x} _ k) \approx \mathbf{F}(\mathbf{x} _ k) + \mathbf{J}(\mathbf{x} _ k)\Delta\mathbf{x} _ k$.
# Setting the linearised model to $\mathbf{0}$ yields the multivariate Newton system:
#
# $$
# \mathbf{J}(\mathbf{x}_k) \Delta\mathbf{x}_k = -\mathbf{F}(\mathbf{x}_k), \qquad \mathbf{x}_{k+1} = \mathbf{x}_k + \Delta\mathbf{x}_k \tag{3.1}
# $$
#
# Notice that we **never** compute $\mathbf{J}(\mathbf{x} _ k)^{-1}$ explicitly; instead we solve the
# $n \times n$ linear system (3.1) by Gaussian elimination ( $\frac{2}{3}n^3$ flops). If
# $\mathbf{F}(\mathbf{x}^{\ast}) = \mathbf{0}$, $\mathbf{J}(\mathbf{x}^{\ast})$ is nonsingular, and
# $\mathbf{J}$ is Lipschitz continuous near $\mathbf{x}^{\ast}$, then
# $\lVert\mathbf{x} _ {k+1} - \mathbf{x}^{\ast}\rVert \le C \lVert\mathbf{x} _ k - \mathbf{x}^{\ast}\rVert^2$
# (local quadratic convergence).
#
# When analytical partial derivatives are unavailable, column $j$ of $\mathbf{J}(\mathbf{x})$ is
# approximated by a forward finite difference along coordinate basis vector $\mathbf{e} _ j$:
#
# $$
# \mathbf{J}_{:,j}(\mathbf{x}) \approx \frac{\mathbf{F}(\mathbf{x} + h_j \mathbf{e}_j) - \mathbf{F}(\mathbf{x})}{h_j}, \qquad h_j = \sqrt{\varepsilon_{\text{mach}}}\max\bigl(1, \lvert x_j\rvert\bigr) \tag{3.2}
# $$
#
# Balancing $O(h_j)$ Taylor truncation error against $O(u / h_j)$ subtractive cancellation error
# selects $h_j \sim \sqrt{\varepsilon_{\text{mach}}} \approx 1.49 \times 10^{-8}$, costing $n$ extra
# $\mathbf{F}$ evaluations per step ( $n + 1$ total evaluations of $\mathbf{F}$ ) while preserving
# near-quadratic convergence until $\lVert\Delta\mathbf{x} _ k\rVert$ reaches machine precision.
#
# ### Globalisation via Armijo Backtracking Line Search
#
# Far from $\mathbf{x}^{\ast}$, a full unit step $\Delta\mathbf{x} _ k$ can increase the residual
# norm — as on $F(x) = \arctan x$ for $\lvert x_0\rvert > 1.39175$, where tangent overshoots double
# in magnitude at every step. Define the scalar merit function
# $\phi(\mathbf{x}) = \frac{1}{2}\lVert\mathbf{F}(\mathbf{x})\rVert_2^2 = \frac{1}{2}\mathbf{F}(\mathbf{x})^{\mathsf{T}}\mathbf{F}(\mathbf{x})$.
# Its directional derivative along the Newton direction $\Delta\mathbf{x} _ k = -\mathbf{J}(\mathbf{x} _ k)^{-1}\mathbf{F}(\mathbf{x} _ k)$
# is strictly negative whenever $\mathbf{F}(\mathbf{x} _ k) \neq \mathbf{0}$:
#
# $$
# \nabla\phi(\mathbf{x}_k)^{\mathsf{T}}\Delta\mathbf{x}_k = \mathbf{F}(\mathbf{x}_k)^{\mathsf{T}}\mathbf{J}(\mathbf{x}_k)\bigl[-\mathbf{J}(\mathbf{x}_k)^{-1}\mathbf{F}(\mathbf{x}_k)\bigr] = -\lVert\mathbf{F}(\mathbf{x}_k)\rVert_2^2 = -2\phi(\mathbf{x}_k) < 0 \tag{3.3}
# $$
#
# Thus $\Delta\mathbf{x} _ k$ is *always* a downhill direction for $\lVert\mathbf{F}\rVert_2^2$.
# **Armijo backtracking** tests $t = 1, \frac{1}{2}, \frac{1}{4}, \dots$ until sufficient decrease
# holds with constant $c_1 = 10^{-4}$:
#
# $$
# \lVert\mathbf{F}(\mathbf{x}_k + t \Delta\mathbf{x}_k)\rVert_2^2 \le (1 - c_1 t) \lVert\mathbf{F}(\mathbf{x}_k)\rVert_2^2 \tag{3.4}
# $$
#
# Near a nonsingular root, $t = 1$ is automatically accepted on the first trial, preserving full
# quadratic convergence without overhead.
#
# ### Broyden's Rank-One Quasi-Newton Update and Continuation
#
# Evaluating an $n \times n$ difference Jacobian ( $n$ calls to $\mathbf{F}$ ) and factoring it
# ( $\frac{2}{3}n^3$ flops) at every step is costly for large $n$. **Broyden's "good" method** (1965)
# updates an approximate Jacobian $\mathbf{A} _ k \to \mathbf{A} _ {k+1}$ using only the newly observed
# step $\mathbf{s} _ k = \mathbf{x} _ {k+1} - \mathbf{x} _ k$ and residual difference
# $\mathbf{y} _ k = \mathbf{F}(\mathbf{x} _ {k+1}) - \mathbf{F}(\mathbf{x} _ k)$ by enforcing the
# **secant equation** $\mathbf{A} _ {k+1}\mathbf{s} _ k = \mathbf{y} _ k$ while minimising the Frobenius
# change $\lVert\mathbf{A} _ {k+1} - \mathbf{A} _ k\rVert_F$:
#
# $$
# \mathbf{A}_{k+1} = \mathbf{A}_k + \frac{(\mathbf{y}_k - \mathbf{A}_k\mathbf{s}_k)\mathbf{s}_k^{\mathsf{T}}}{\mathbf{s}_k^{\mathsf{T}}\mathbf{s}_k} \implies \mathbf{B}_{k+1} = \mathbf{B}_k + \frac{(\mathbf{s}_k - \mathbf{B}_k\mathbf{y}_k) \mathbf{s}_k^{\mathsf{T}}\mathbf{B}_k}{\mathbf{s}_k^{\mathsf{T}}\mathbf{B}_k\mathbf{y}_k} \tag{3.5}
# $$
#
# where the right-hand identity applies the **Sherman–Morrison rank-one inverse formula** directly to
# $\mathbf{B} _ k = \mathbf{A} _ k^{-1}$. After one initial $n \times n$ matrix inversion at $k = 0$,
# every Broyden step $\mathbf{s} _ k = -\mathbf{B} _ k\mathbf{F}(\mathbf{x} _ k)$ requires **one** evaluation
# of $\mathbf{F}$, **zero** linear solves, and $O(n^2)$ work, converging superlinearly.
#
# Finally, for parametrised families $\mathbf{F}(\mathbf{x}; \lambda) = \mathbf{0}$ — such as planar
# four-bar loop closure with crank angle $\lambda = \theta_2$,
#
# $$
# \mathbf{F}_{\text{4bar}}(\theta_3, \theta_4; \theta_2) = \begin{bmatrix} a_2\cos\theta_2 + a_3\cos\theta_3 - a_4\cos\theta_4 - a_1 \\ a_2\sin\theta_2 + a_3\sin\theta_3 - a_4\sin\theta_4 \end{bmatrix} = \mathbf{0} \tag{3.6}
# $$
#
# **natural-parameter continuation** steps $\lambda_0, \lambda_1, \dots, \lambda_M$ and seeds Newton
# at $\lambda_{m}$ with $\mathbf{x}^{\ast}(\lambda_{m-1})$. For an isolated unparametrised problem
# $\mathbf{F}(\mathbf{x}) = \mathbf{0}$ from a poor guess $\mathbf{x} _ 0$, **fixed-point / Newton
# homotopy** embeds $\mathbf{x} _ 0$ as the exact $t = 0$ root of
#
# $$
# \mathbf{H}(\mathbf{x}, t) = \mathbf{F}(\mathbf{x}) - (1 - t)\mathbf{F}(\mathbf{x}_0) = \mathbf{0}, \qquad t \in [0, 1] \tag{3.7}
# $$
#
# and marches $t$ from $0$ to $1$ with Newton corrector steps.
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $\mathbf{x}, \mathbf{F}(\mathbf{x})$ | State vector in $\mathbb{R}^n$ and nonlinear residual vector in $\mathbb{R}^n$ | Physical state and residual units |
# | $\mathbf{J}(\mathbf{x})$ | Exact or finite-difference $n \times n$ Jacobian matrix $\partial F_i / \partial x_j$ | $[\mathbf{F}] / [\mathbf{x}]$ |
# | $\phi(\mathbf{x}), t$ | Merit function $\frac{1}{2}\lVert\mathbf{F}(\mathbf{x})\rVert_2^2$ and Armijo step length $t \in (0, 1]$ | $[\mathbf{F}]^2$; dimensionless $t$ |
# | $\mathbf{A} _ k, \mathbf{B} _ k$ | Broyden approximate Jacobian and inverse Jacobian $\mathbf{A} _ k^{-1}$ | $n \times n$ real matrices |
# | $a_1, a_2, a_3, a_4$ | Ground, crank, coupler, and rocker link lengths of planar four-bar mechanism | $\text{m}$ |
# | $\theta_2, \theta_3, \theta_4$ | Input crank, coupler, and output rocker angles measured from ground link | $\text{rad}$ or $\text{deg}$ |
#
# ### Worked Arithmetic Example
#
# Compute one exact multivariate Newton step by hand on the circle-exponential intersection
# $\mathbf{F}(x_1, x_2) = [x_1^2 + x_2^2 - 4,\ e^{x_1} + x_2 - 1]^{\mathsf{T}} = \mathbf{0}$ from
# $\mathbf{x} _ 0 = [1, -1]^{\mathsf{T}}$ (using $e^1 \approx 2.71828$ ):
#
# 1. **Residual and Jacobian at** $\mathbf{x} _ 0 = [1, -1]^{\mathsf{T}}$:
#    $\mathbf{F}(\mathbf{x} _ 0) = [1^2 + (-1)^2 - 4,\ e^1 - 1 - 1]^{\mathsf{T}} = [-2.00000,\ +0.71828]^{\mathsf{T}}$,
#    and Jacobian rows $J_{1,:}(\mathbf{x} _ 0) = [2 x_1,\ 2 x_2] = [2,\ -2]$ and $J_{2,:}(\mathbf{x} _ 0) = [e^{x_1},\ 1] = [2.71828,\ 1]$.
# 2. **Solve** $\mathbf{J}(\mathbf{x} _ 0)\Delta\mathbf{x} _ 0 = -\mathbf{F}(\mathbf{x} _ 0) = [2.00000,\ -0.71828]^{\mathsf{T}}$:
#    Determinant $\det\mathbf{J} = 2(1) - (-2)(2.71828) = 7.43656$. By Cramer's $2 \times 2$ rule,
#    $\Delta x_1 = [1(2.00000) - (-2)(-0.71828)] / 7.43656 = 0.56344 / 7.43656 \approx +0.075766$,
#    and $\Delta x_2 = [2(-0.71828) - 2.71828(2.00000)] / 7.43656 = -6.87313 / 7.43656 \approx -0.924234$.
# 3. **Updated iterate:**
#    $\mathbf{x} _ 1 = \mathbf{x} _ 0 + \Delta\mathbf{x} _ 0 \approx [1.075766,\ -1.924234]^{\mathsf{T}}$,
#    dropping $\lVert\mathbf{F}\rVert_2$ from $2.125$ to $0.860$ in a single linearised step toward
#    $\mathbf{x}^{\ast} \approx [1.004169,\ -1.729637]^{\mathsf{T}}$.

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# Let us write both **Armijo-globalised Newton's method** (`scratch_newton_armijo`) and **Broyden's
# Sherman–Morrison inverse-update method** (`scratch_broyden`) from scratch in pure NumPy and assert
# step-for-step agreement with `roots.newton_system` and `roots.broyden`. Notice in `scratch_broyden`
# that once `B0 = np.linalg.inv(J0)` is formed at startup, the loop body contains only matrix-vector
# products (`B @ fx`, `B @ df`, `dx @ B`) and one rank-one outer product `np.outer(...)`.

# %%
def scratch_newton_armijo(F, x0, J, tol: float = 1e-12, maxiter: int = 50) -> tuple[np.ndarray, int, list[float]]:
    """Multivariate Newton solver with Armijo backtracking on ||F||_2^2."""
    x = np.asarray(x0, dtype=float).copy()
    fx = np.asarray(F(x), dtype=float)
    res_hist = [float(np.linalg.norm(fx))]
    for k in range(1, maxiter + 1):
        dx = np.linalg.solve(J(x), -fx)
        t = 1.0
        phi0 = float(fx @ fx)
        while True:
            f_try = np.asarray(F(x + t * dx), dtype=float)
            if float(f_try @ f_try) <= (1.0 - 1e-4 * t) * phi0 or t < 1e-6:
                break
            t *= 0.5
        x = x + t * dx
        fx = np.asarray(F(x), dtype=float)
        res_hist.append(float(np.linalg.norm(fx)))
        if np.linalg.norm(t * dx) <= tol * max(1.0, np.linalg.norm(x)) or res_hist[-1] < 1e-300:
            return x, k, res_hist
    return x, maxiter, res_hist


def scratch_broyden(F, x0, tol: float = 1e-12, maxiter: int = 200) -> tuple[np.ndarray, int, list[float]]:
    """Broyden's good quasi-Newton method updating B_k = J_k^{-1} via Sherman-Morrison."""
    x = np.asarray(x0, dtype=float).copy()
    fx = np.asarray(F(x), dtype=float)
    B = np.linalg.inv(roots.jacobian_fd(F, x))
    res_hist = [float(np.linalg.norm(fx))]
    for k in range(1, maxiter + 1):
        dx = -B @ fx
        x_new = x + dx
        f_new = np.asarray(F(x_new), dtype=float)
        df = f_new - fx
        Bdf = B @ df
        denom = float(dx @ Bdf)
        if denom != 0.0:
            B = B + np.outer(dx - Bdf, dx @ B) / denom
        x, fx = x_new, f_new
        res_hist.append(float(np.linalg.norm(fx)))
        if np.linalg.norm(dx) <= tol * max(1.0, np.linalg.norm(x)):
            return x, k, res_hist
    return x, maxiter, res_hist


F_bench = lambda x: np.array([x[0] ** 2 + x[1] ** 2 - 4.0, np.exp(x[0]) + x[1] - 1.0])  # noqa: E731
J_bench = lambda x: np.array([[2.0 * x[0], 2.0 * x[1]], [np.exp(x[0]), 1.0]])  # noqa: E731
x0_bench = [1.0, -1.0]

xn_scr, itn_scr, rn_scr = scratch_newton_armijo(F_bench, x0_bench, J_bench)
res_nw_lib = roots.newton_system(F_bench, x0_bench, J_bench)

xb_scr, itb_scr, rb_scr = scratch_broyden(F_bench, x0_bench)
res_br_lib = roots.broyden(F_bench, x0_bench)

assert itn_scr == res_nw_lib.iterations and np.allclose(xn_scr, res_nw_lib.x, atol=1e-15)
assert itb_scr == res_br_lib.iterations and np.allclose(xb_scr, res_br_lib.x, atol=1e-15)
assert np.allclose(xn_scr, sopt.fsolve(F_bench, x0_bench, xtol=1e-13), atol=1e-12)

print(f"Newton (scratch vs library): {xn_scr} in {itn_scr} steps | residuals: {[f'{r:.1e}' for r in rn_scr]}")
print(f"Broyden (scratch vs library): {xb_scr} in {itb_scr} steps")

# %% [markdown]
# > **Numerical Watch-Outs:**
# > - **Local minima of** $\phi(\mathbf{x}) = \frac{1}{2}\lVert\mathbf{F}(\mathbf{x})\rVert_2^2$ **where**
# >   $\mathbf{F}(\mathbf{x}) \neq \mathbf{0}$: If a line-search solver approaches a manifold
# >   where $\mathbf{J}(\mathbf{x})$ becomes singular ( $\nabla\phi = \mathbf{J}^{\mathsf{T}}\mathbf{F} = \mathbf{0}$
# >   with $\mathbf{F} \neq \mathbf{0}$, as beyond a structural snap-through limit load), Armijo
# >   steps shrink to $t \to 0$ and stagnate at a non-root local minimum of $\phi$. Always check
# >   that $\lVert\mathbf{F}(\mathbf{x} _ {\text{final}})\rVert$ is near zero, not merely that
# >   $\lVert t \Delta\mathbf{x}\rVert$ stopped moving.
# > - **Finite-difference Jacobian step size on poorly scaled variables:** Using a fixed unscaled
# >   perturbation $h = 10^{-8}$ when $x_1 = 10^7\text{ Pa}$ and $x_2 = 10^{-6}\text{ m}$ causes
# >   complete underflow on $x_1 + h$ and coarse $1\text{ \%}$ truncation error on $x_2 + h$. Always
# >   scale componentwise via equation (3.2): $h_j = \sqrt{\varepsilon_{\text{mach}}}\max(1, \lvert x_j\rvert)$.
# > - **Unguarded Broyden far from the root:** Standard Broyden updates $\mathbf{B} _ k$ along one
# >   secant direction at a time; if a wild early step leaves the physical domain (e.g., negative
# >   concentrations in chemical equilibrium), $\mathbf{B} _ k$ absorbs corrupt secant information and
# >   may fail to recover without re-initialising $\mathbf{J}$ or adding a line search.
#
# ## 4. Library Workflow and Publication Visuals
#
# ### Newton versus Broyden Cost Accounting and Armijo Damping on Saturating Nonlinearity
#
# We first compare three solvers on $\mathbf{F}(x_1, x_2) = [x_1^2 + x_2^2 - 4,\ e^{x_1} + x_2 - 1]^{\mathsf{T}}$:
# Newton with analytic $\mathbf{J}$, Newton with forward-difference $\mathbf{J}$, and Broyden's
# quasi-Newton method, counting total vector evaluations of $\mathbf{F}$. Next, we test
# `line_search=False` versus `line_search=True` on the saturating scalar system
# $\mathbf{F} _ {\text{atan}}(x) = [\arctan x]$ from $x_0 = 2.0$.

# %%
res_nw_fd = roots.newton_system(F_bench, x0_bench, J=None)
p_nw = fl.observed_order(res_nw_lib.residuals[:-1])
p_br = fl.observed_order(res_br_lib.residuals[:-1])

# Evaluation count accounting (n = 2):
# Analytic-J Newton: 1 initial F + 1 F_try per step (when t=1 accepted) -> 1 + iterations F evals (+ iterations J evals)
# FD-J Newton (n=2): 1 initial F + per step (2 FD F evals + 1 F_try) -> 1 + 3 * iterations F evals
# Broyden (n=2): 1 initial F + 2 FD F evals for J0 + 1 F eval per step -> 3 + iterations F evals
evals_nw_an = 1 + np.arange(len(res_nw_lib.residuals))
evals_nw_fd = 1 + 3 * np.arange(len(res_nw_fd.residuals))
evals_br = np.r_[1, 3 + np.arange(1, len(res_br_lib.residuals))]

assert abs(p_nw[-1] - 2.0) < 0.08
assert 1.2 < float(np.mean(p_br)) < 2.0
assert evals_br[-1] < evals_nw_fd[-1]

comp_sys_rows = [
    ("Newton (analytic J)", res_nw_lib.iterations, int(evals_nw_an[-1]), res_nw_lib.iterations, res_nw_lib.residuals[-1]),
    ("Newton (difference J)", res_nw_fd.iterations, int(evals_nw_fd[-1]), 0, res_nw_fd.residuals[-1]),
    ("Broyden (rank-1 inverse)", res_br_lib.iterations, int(evals_br[-1]), 0, res_br_lib.residuals[-1]),
]
print("System solver cost comparison on [x1^2 + x2^2 - 4, exp(x1) + x2 - 1] = 0:")
table(comp_sys_rows, ["Solver", "Iterations", "F evaluations", "Analytic J evals", "Final ||F||_2"], fmt="%.3e")

F_atan = lambda x: np.array([np.arctan(x[0])])  # noqa: E731
J_atan = lambda x: np.array([[1.0 / (1.0 + x[0] ** 2)]])  # noqa: E731
res_undamped = roots.newton_system(F_atan, [2.0], J_atan, line_search=False, maxiter=10)
res_damped = roots.newton_system(F_atan, [2.0], J_atan, line_search=True, maxiter=30)

assert not res_undamped.converged
assert res_damped.converged and abs(res_damped.x[0]) < 1e-13
print(
    f"\narctan(x) = 0 from x0 = 2.0:\n"
    f"  Undamped Newton : converged={res_undamped.converged} ({res_undamped.message} at step {res_undamped.iterations})\n"
    f"  Armijo Newton   : converged={res_damped.converged} to x = {res_damped.x[0]:.3e} in {res_damped.iterations} steps"
)

# %% [markdown]
# #### How to Read the System-Solver Cost Table
#
# - **Quadratic versus superlinear trade-off:** Analytic-Jacobian and difference-Jacobian Newton
#   both finish in $5$ iterations, whereas Broyden takes $9$ iterations.
# - **Why Broyden wins when** $\mathbf{J}$ is not hand-coded: Difference-Jacobian Newton spends
#   $n + 1 = 3$ evaluations of $\mathbf{F}$ per step ( $16$ total evaluations for $n = 2$; for
#   $n = 100$ unknowns it would spend $101 \times 5 + 1 = 506$ evaluations ), whereas Broyden spends
#   $n = 2$ difference calls once at startup and just $1$ evaluation per step thereafter ( $12$ total
#   evaluations here; $\sim 110$ instead of $506$ at $n = 100$ ).

# %%
fig, axes = figure(1, 2)

# Panel (a): Residual norm vs cumulative F evaluations
axes[0].semilogy(evals_nw_an, np.maximum(res_nw_lib.residuals, 1e-17), "o-", color=COLORS["cobalt"], ms=4.5, label="Newton (analytic $\\mathbf{J}$)")
axes[0].semilogy(evals_nw_fd, np.maximum(res_nw_fd.residuals, 1e-17), "s--", color=COLORS["crimson"], ms=4.5, label="Newton (FD $\\mathbf{J}$)")
axes[0].semilogy(evals_br, np.maximum(res_br_lib.residuals, 1e-17), "^-", color=COLORS["cerulean"], ms=4.8, label="Broyden (Sherman-Morrison)")
axes[0].set_xlabel("Cumulative evaluations of $\\mathbf{F}(\\mathbf{x})$ (-)")
axes[0].set_ylabel("Residual norm $\\|\\mathbf{F}(\\mathbf{x}_k)\\|_2$ (-)")
axes[0].set_xlim(0.0, 24.0)
axes[0].set_ylim(1e-17, 10.0)
axes[0].legend(loc="upper right", fontsize=7.4)
panel_label(axes[0], "(a)", "Newton vs Broyden residual cost")

# Panel (b): Undamped blow-up vs Armijo line-search damping on arctan(x) = 0
x_und = [abs(float(v[0])) for v in res_undamped.history]
x_dmp = [max(abs(float(v[0])), 1e-16) for v in res_damped.history]
axes[1].semilogy(np.arange(len(x_und)), x_und, "o-", color=COLORS["crimson"], ms=4.5, label="Undamped Newton (diverges)")
axes[1].semilogy(np.arange(len(x_dmp)), x_dmp, "s-", color=COLORS["cobalt"], ms=4.5, label="Armijo backtracking Newton")
axes[1].axhline(1.39175, color=COLORS["muted"], ls=":", lw=1.1, label="Critical basin $|x_c| \\approx 1.392$")
axes[1].set_xlabel("Iteration $k$ (-)")
axes[1].set_ylabel("State magnitude $|x_k|$ (-)")
axes[1].set_xlim(-0.3, 11.5)
axes[1].set_ylim(1e-16, 1e35)
axes[1].legend(loc="lower right", fontsize=7.3)
panel_label(axes[1], "(b)", "Armijo globalisation on $\\arctan(x)$")

show_figure(fig, "ch03_newton_broyden_convergence")

# %% [markdown]
# **Figure 3.1.** (a) Nonlinear residual norm contraction versus cumulative evaluations of $\mathbf{F}(\mathbf{x})$ for analytic-Jacobian Newton, forward-difference Newton, and Broyden's rank-one secant update. (b) Globalisation of diverging undamped Newton steps on $\arctan(x) = 0$ via Armijo merit-function backtracking.
#
# ### Grashof Four-Bar Linkage Continuation and Global Homotopy Path Following
#
# Next we solve the planar four-bar loop-closure equations (3.6) with link lengths
# $a_1 = 4.0\text{ m}$ (ground), $a_2 = 2.0\text{ m}$ (crank), $a_3 = 5.0\text{ m}$ (coupler), and
# $a_4 = 4.5\text{ m}$ (rocker). Because shortest-plus-longest satisfies Grashof's inequality
# $s + l = 2.0 + 5.0 = 7.0 \le p + q = 4.0 + 4.5 = 8.5$ with shortest link as the crank, the crank
# rotates through a full $360^\circ$ while the rocker oscillates smoothly between two dead-centre
# angles. We trace *both* the open assembly ( $\theta_4 > 0$ ) and the crossed assembly ( $\theta_4 < 0$ )
# via natural-parameter continuation.
#
# Finally, we test global homotopy continuation `roots.homotopy` on the coupled saturating system
# $\mathbf{G}(x_1, x_2) = [\arctan x_1 + 0.2 x_2,\ \arctan x_2 - 0.2 x_1]^{\mathsf{T}} = \mathbf{0}$
# (unique root $\mathbf{x}^{\ast} = \mathbf{0}$ ) from distant starts $[2, 2]$ and $[3, -1]$ where
# undamped Newton diverges.

# %%
a1_link, a2_link, a3_link, a4_link = 4.0, 2.0, 5.0, 4.5


def fourbar_loop(angles, th2: float) -> np.ndarray:
    th3, th4 = angles
    return np.array(
        [
            a2_link * np.cos(th2) + a3_link * np.cos(th3) - a4_link * np.cos(th4) - a1_link,
            a2_link * np.sin(th2) + a3_link * np.sin(th3) - a4_link * np.sin(th4),
        ]
    )


th2_rad = np.linspace(0.0, 2.0 * np.pi, 73)
th2_deg = np.degrees(th2_rad)

guess_open = np.array([0.5, 1.5])
guess_cross = np.array([-0.5, -1.5])
branch_open, branch_cross = [], []
for th2 in th2_rad:
    ro = roots.newton_system(lambda v, t2=th2: fourbar_loop(v, t2), guess_open)
    rc = roots.newton_system(lambda v, t2=th2: fourbar_loop(v, t2), guess_cross)
    assert ro.converged and rc.converged
    guess_open, guess_cross = ro.x, rc.x
    branch_open.append(ro.x)
    branch_cross.append(rc.x)

open_deg = np.degrees(np.unwrap(np.array(branch_open), axis=0))
cross_deg = np.degrees(np.unwrap(np.array(branch_cross), axis=0))

# Analytical dead-centre rocker limits by cosine law on triangles (a1, a4, a3 + a2) and (a1, a4, a3 - a2)
# Because arccos is decreasing, extended reach (a3 + a2) yields the minimum rocker angle th4_lo_law,
# while folded reach (a3 - a2) yields the maximum rocker angle th4_hi_law.
th4_lo_law = float(np.degrees(np.arccos(((a3_link + a2_link) ** 2 - a1_link**2 - a4_link**2) / (2.0 * a1_link * a4_link))))
th4_hi_law = float(np.degrees(np.arccos(((a3_link - a2_link) ** 2 - a1_link**2 - a4_link**2) / (2.0 * a1_link * a4_link))))

assert np.isclose(open_deg[:, 1].max(), th4_hi_law, atol=0.1)
assert np.isclose(open_deg[:, 1].min(), th4_lo_law, atol=0.1)
assert np.allclose(open_deg[0], open_deg[-1], atol=1e-9)

print(
    f"Grashof four-bar rocker sweep (open branch): [{open_deg[:, 1].min():.2f}, {open_deg[:, 1].max():.2f}] deg "
    f"(exact cosine-law dead centres: [{th4_lo_law:.2f}, {th4_hi_law:.2f}] deg)"
)

G_hom = lambda x: np.array([np.arctan(x[0]) + 0.2 * x[1], np.arctan(x[1]) - 0.2 * x[0]])  # noqa: E731
hom_paths = {}
for x0_h in ([2.0, 2.0], [3.0, -1.0]):
    dir_res = roots.newton_system(G_hom, x0_h, line_search=False, maxiter=30)
    hom_res = roots.homotopy(G_hom, x0_h, steps=35)
    assert not dir_res.converged
    assert hom_res.converged and np.linalg.norm(hom_res.x) < 1e-11
    hom_paths[str(x0_h)] = np.array(hom_res.history)
    print(f"Start {x0_h}: undamped Newton -> {dir_res.message}; homotopy (35 steps) -> ||x|| = {np.linalg.norm(hom_res.x):.2e}")

# %%
fig, axes = figure(1, 2)

# Panel (a): Four-bar linkage open and crossed assembly branches over 0..360 deg crank rotation
axes[0].plot(th2_deg, open_deg[:, 1], "-", color=COLORS["cobalt"], lw=1.8, label="Rocker $\\theta_4$ (open)")
axes[0].plot(th2_deg, open_deg[:, 0], "--", color=COLORS["cerulean"], lw=1.5, label="Coupler $\\theta_3$ (open)")
axes[0].plot(th2_deg, cross_deg[:, 1], "-", color=COLORS["crimson"], lw=1.8, label="Rocker $\\theta_4$ (crossed)")
axes[0].plot(th2_deg, cross_deg[:, 0], "--", color=COLORS["coral"], lw=1.5, label="Coupler $\\theta_3$ (crossed)")
axes[0].set_xlabel("Input crank angle $\\theta_2$ (deg)")
axes[0].set_ylabel("Output link angle (deg)")
axes[0].set_xlim(0.0, 360.0)
axes[0].set_ylim(-158.0, 158.0)
axes[0].legend(loc="center left", bbox_to_anchor=(0.02, 0.40), fontsize=7.0)
panel_label(axes[0], "(a)", "Four-bar open vs crossed branches")

# Panel (b): Homotopy continuation trajectories in (x1, x2) phase space
p1 = hom_paths["[2.0, 2.0]"]
p2 = hom_paths["[3.0, -1.0]"]
axes[1].plot(p1[:, 0], p1[:, 1], "o-", color=COLORS["cobalt"], ms=3.2, lw=1.5, label="Homotopy from $(2, 2)$")
axes[1].plot(p2[:, 0], p2[:, 1], "s-", color=COLORS["crimson"], ms=3.2, lw=1.5, label="Homotopy from $(3, -1)$")
axes[1].scatter([0.0], [0.0], color=COLORS["ink"], marker="*", s=70, zorder=5, label="Exact root $(0, 0)$")
axes[1].set_xlabel("State variable $x_1$ (-)")
axes[1].set_ylabel("State variable $x_2$ (-)")
axes[1].set_xlim(-0.4, 3.3)
axes[1].set_ylim(-1.3, 2.3)
axes[1].legend(loc="upper left", fontsize=7.4)
panel_label(axes[1], "(b)", "Homotopy paths to root $(0, 0)$")

show_figure(fig, "ch03_fourbar_and_homotopy")

# %% [markdown]
# **Figure 3.2.** (a) Coupler and rocker angle branches of a Grashof planar four-bar linkage tracked by parameter continuation. (b) Homotopy continuation trajectories deforming a trivial starter system from $t = 0$ to the target nonlinear root at $t = 1$.
#
# ### How to Read Figures 3.1 and 3.2
#
# - **Figure 3.1(a) — Multivariate convergence versus** $\mathbf{F}$ evaluations: When analytical
#   derivatives are supplied (solid cobalt circles), Newton reaches machine precision in just $6$
#   function calls. When $\mathbf{J}$ must be differenced (dashed crimson squares, $16$ calls),
#   Broyden's Sherman–Morrison inverse update (solid cerulean triangles, $12$ calls) finishes with
#   $25\text{ \%}$ fewer $\mathbf{F}$ evaluations by avoiding $2$ extra finite-difference calls per step.
# - **Figure 3.1(b) — Globalisation on** $\arctan x = 0$: Because $x_0 = 2.0$ sits outside the local
#   attraction threshold $\lvert x_c\rvert \approx 1.392$, undamped Newton (crimson circles)
#   explodes past $10^{30}$ at step $7$ before overflowing at step $9$, whereas Armijo backtracking (cobalt
#   squares) halves early steps into the basin and then finishes quadratically.
# - **Figure 3.2(a) — Four-bar kinematic branches:** Natural-parameter continuation tracks both the
#   upper open assembly ( $\theta_4 \in [69.3^\circ, 139.2^\circ]$ ) and the symmetric lower crossed
#   assembly ( $\theta_4 \in [-139.2^\circ, -69.3^\circ]$ ) smoothly over a full $360^\circ$ crank
#   cycle with exact periodic closure at $\theta_2 = 360^\circ$.
# - **Figure 3.2(b) — Homotopy deformation trajectories:** Deforming $\mathbf{H}(\mathbf{x}, t) = \mathbf{0}$
#   across $35$ steps in $t \in [0, 1]$ guides both distant initial states along smooth curved paths
#   into the origin $(0, 0)$ without ever leaving Newton's local corrector radius.
#
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Practical Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical / Mathematical Cause | Observed Symptom | Preventive Action / Diagnostic Check |
# | :--- | :--- | :--- | :--- |
# | **Assembly branch jumping** | Restarting mechanism or power-flow solver from fixed $\mathbf{x} _ 0$ at every parameter value | Discontinuous spikes in $\theta_3(\theta_2), \theta_4(\theta_2)$ mid-cycle | Seed step $\lambda_m$ with converged $\mathbf{x}^{\ast}(\lambda_{m-1})$ (natural-parameter continuation) |
# | **Limit-point / snap-through singularity** | Load parameter reaches fold bifurcation where $\det\mathbf{J} = 0$ | Newton step $\Delta\mathbf{x} = -\mathbf{J}^{-1}\mathbf{F}$ blows up or jumps to distant inverted state | Switch from load control to displacement control or pseudo-arclength continuation |
# | **Domain violation in log/power kinetics** | Full Newton or Broyden step crosses $c_i \le 0$ in chemical equilibrium | `NaN` from $\ln(c_i)$ or solver trapped on artificial penalty plateau | Use damped line search enforcing positivity ( $c_i > 0$ ) or re-parametrise via log-concentrations |
# | **Explicit matrix inversion `inv(J) @ F`** | Computing $\mathbf{J}^{-1}$ at every Newton step instead of LU solve | $3\times$ higher flop count and degraded backward stability near ill-conditioned $\mathbf{J}$ | Always solve $\mathbf{J}\Delta\mathbf{x} = -\mathbf{F}$ via `np.linalg.solve` (LU with partial pivoting) |
#
# ### Key Takeaways
#
# - **Linearise, solve, damp:** Multivariate Newton solves $\mathbf{J}(\mathbf{x} _ k)\Delta\mathbf{x} _ k = -\mathbf{F}(\mathbf{x} _ k)$,
#   and Armijo backtracking on $\lVert\mathbf{F}\rVert_2^2$ prevents global divergence while
#   preserving local quadratic speed ( $t = 1$ ).
# - **Broyden trades quadratic order for** $O(n^2)$ single-evaluation steps: Updating
#   $\mathbf{B} _ k = \mathbf{J} _ k^{-1}$ by Sherman–Morrison eliminates $n$ finite-difference calls
#   and an $O(n^3)$ factorisation on every step after the first.
# - **Continuation turns hard global problems into chains of easy local steps:** Natural-parameter
#   continuation follows physical solution branches faithfully, and homotopy continuation reaches
#   isolated roots from arbitrary starting points.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: For a system of n = 50 coupled nonlinear equations without analytical derivatives, how many evaluations of F(x) do 8 steps of finite-difference Newton require compared with 14 steps of Broyden's method?</strong></summary>
#
# Each step of forward-difference Newton requires $1$ base evaluation $\mathbf{F}(\mathbf{x} _ k)$
# plus $n = 50$ perturbed evaluations for $\mathbf{J}(\mathbf{x} _ k)$ (assuming full step $t = 1$ is
# accepted, plus $1$ terminal residual evaluation), totalling $8 \times 51 + 1 = 409$ evaluations of
# $\mathbf{F}$. Broyden requires $1 + 50 = 51$ evaluations to form $\mathbf{J} _ 0$ at startup plus
# just $1$ evaluation per step across $14$ steps, totalling $51 + 14 = 65$ evaluations — more than
# $6$ times fewer calls to $\mathbf{F}$.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: Why is the Newton step Δx = −J(x)⁻¹ F(x) guaranteed to point downhill on the merit surface φ(x) = ½ ‖F(x)‖₂² whenever J(x) is nonsingular and F(x) is nonzero?</strong></summary>
#
# By the multivariable chain rule, the gradient of $\phi(\mathbf{x}) = \frac{1}{2}\mathbf{F}(\mathbf{x})^{\mathsf{T}}\mathbf{F}(\mathbf{x})$
# is $\nabla\phi(\mathbf{x}) = \mathbf{J}(\mathbf{x})^{\mathsf{T}}\mathbf{F}(\mathbf{x})$. Taking
# the inner product with $\Delta\mathbf{x} = -\mathbf{J}(\mathbf{x})^{-1}\mathbf{F}(\mathbf{x})$
# cancels $\mathbf{J}(\mathbf{x})$ identically:
# $\nabla\phi(\mathbf{x})^{\mathsf{T}}\Delta\mathbf{x} = -\mathbf{F}(\mathbf{x})^{\mathsf{T}}\mathbf{J}(\mathbf{x})\mathbf{J}(\mathbf{x})^{-1}\mathbf{F}(\mathbf{x}) = -\lVert\mathbf{F}(\mathbf{x})\rVert_2^2 < 0$,
# regardless of the condition number of $\mathbf{J}(\mathbf{x})$.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: What geometric condition causes a planar four-bar linkage's 2 × 2 Jacobian J(θ₃, θ₄) to become singular (det J = 0)?</strong></summary>
#
# Differentiating equation (3.6) with respect to $(\theta_3, \theta_4)$ gives
# $\mathbf{J} = [-a_3\sin\theta_3,\ a_4\sin\theta_4;\ a_3\cos\theta_3,\ -a_4\cos\theta_4]$,
# whose determinant is $\det\mathbf{J} = a_3 a_4 (\sin\theta_3\cos\theta_4 - \cos\theta_3\sin\theta_4) = a_3 a_4 \sin(\theta_3 - \theta_4)$.
# Thus $\det\mathbf{J} = 0$ occurs precisely when $\theta_3 = \theta_4$ or $\theta_3 = \theta_4 \pm \pi$
# — a kinematic **toggle / dead-centre singularity** where coupler and rocker become collinear and
# the open and crossed assembly branches meet.
# </details>
#
# ## 6. Exercises and References
#
# Complete worked solutions with verification assertions and diagnostic plots are available in
# [Worked Solutions](../solutions/03_solutions.ipynb).
#
# 1. **[Verify] Snap-through buckling of a shallow two-bar von Mises truss:**
#    Two elastic bars of axial stiffness $E A = 10^4\text{ kN}$ are pinned at supports $(-a, 0)$ and
#    $(+a, 0)$ ( $a = 1.0\text{ m}$ ) and meet at a shallow apex $(0, h_0)$ ( $h_0 = 0.2\text{ m}$ )
#    carrying downward vertical load $P$. Write the exact $2 \times 2$ finite-displacement nodal
#    equilibrium residual $\mathbf{F}(u, v; P) = \mathbf{0}$ using Green/engineering axial strain
#    $(L - L_0)/L_0$. Determine the exact limit-point load $P_{\max}$ by displacement control, then
#    run load-controlled continuation with `roots.newton_system` from $P = 0$ to $1.2 P_{\max}$,
#    monitoring $\det\mathbf{J}(u, v)$ to show how tangent-stiffness singularity triggers the
#    snap-through jump to the inverted configuration.
# 2. **[Diagnose] Coupled methane steam-reforming equilibrium: line-search Newton versus Broyden:**
#    At $P = 1\text{ bar}$ starting from $1\text{ mol }\mathrm{CH} _ 4$ and $3\text{ mol }\mathrm{H} _ 2\mathrm{O}$,
#    simultaneous water-gas shift ( $\mathrm{CO} + \mathrm{H} _ 2\mathrm{O} \rightleftharpoons \mathrm{CO} _ 2 + \mathrm{H} _ 2$,
#    $K_1 = 1.0$ ) and steam reforming ( $\mathrm{CH} _ 4 + \mathrm{H} _ 2\mathrm{O} \rightleftharpoons \mathrm{CO} + 3\mathrm{H} _ 2$,
#    $K_2 = 30.0$ ) define a $2 \times 2$ logarithmic equilibrium system in reaction extents
#    $(\xi_1, \xi_2)$. Solve from both an interior guess $[0.05, 0.30]$ and a boundary-adjacent
#    guess $[0.20, 0.50]$ using `roots.newton_system` and `roots.broyden`, compare total
#    $\mathbf{F}$ evaluations, and diagnose why unguarded Broyden fails from $[0.20, 0.50]$.
# 3. **[Extend] From-scratch Sherman–Morrison Broyden solver with secant-identity verification:**
#    Implement `my_broyden_good(F, x0, tol=1e-12)` in pure NumPy updating $\mathbf{B} _ k = \mathbf{A} _ k^{-1}$
#    via equation (3.5). At every iteration $k$, assert the inverse secant condition
#    $\lVert\mathbf{B} _ {k+1}\Delta\mathbf{F} _ k - \Delta\mathbf{x} _ k\rVert_2 < 10^{-12}\lVert\Delta\mathbf{x} _ k\rVert_2$,
#    verify exact iterate-by-iterate agreement with `roots.broyden` on the chapter's $2 \times 2$
#    benchmark, and test on a coupled $3 \times 3$ nonlinear system.
#
# ### References
#
# - Allgower, E. L., & Georg, K. (2003). *Introduction to Numerical Continuation Methods*. SIAM.
# - Broyden, C. G. (1965). A class of methods for solving nonlinear simultaneous equations.
#   *Mathematics of Computation*, 19(92), 577–593.
# - Dennis, J. E., & Schnabel, R. B. (1996). *Numerical Methods for Unconstrained Optimization and
#   Nonlinear Equations* (Chs. 5–8). SIAM.
# - Kelley, C. T. (2003). *Solving Nonlinear Equations with Newton's Method*. SIAM.
