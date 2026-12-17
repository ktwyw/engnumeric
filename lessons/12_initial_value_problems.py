# %% [markdown]
# # 12 · Initial-Value Problems
#
# Transient engineering dynamics — orbital mechanics, ballistic trajectories, multi-body structural
# vibration, electrical circuits, and batch chemical reactors — takes the universal state-space form
# $\mathbf{y}'(t) = \mathbf{f}(t, \mathbf{y}(t))$ subject to a known initial state
# $\mathbf{y}(t_0) = \mathbf{y} _ 0$. Advancing $\mathbf{y}$ accurately and economically requires
# matching the integrator to the physics: high-order Runge-Kutta tableaux with embedded error
# estimators and PI step control for multiscale trajectories, smooth Hermite dense interpolants for
# exact mid-step event detection, multistep predictors and correctors when right-hand-side
# evaluations are expensive, and symplectic geometric integrators when Hamiltonian energy and
# phase-space volume must survive thousands of periods without secular drift.
#
# **Prerequisites:** Root-finding by Brent's method (Chapter 02) and Taylor / quadrature truncation
# expansions (Chapter 10).
#
# **Estimated time:** 75 min.

# %%
from scipy import integrate as sint
from engnumeric import ode

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Represent Runge-Kutta integrators as Butcher tableaux** $(\mathbf{A}, \mathbf{b}, \mathbf{c})$,
#    verify algebraic order conditions up to fourth order, and measure empirical convergence slopes
#    on smooth nonlinear test problems.
# 2. **Explain embedded Runge-Kutta error estimation and PI step-size control** inside Dormand-Prince
#    5(4) (`dopri45`), relating local step adaptation to orbital curvature and tolerance scaling.
# 3. **Construct fourth-order cubic Hermite dense output** between solver steps at zero extra
#    derivative cost, and couple it with Brent root-finding to locate physical impact or switching
#    events to machine precision.
# 4. **Contrast linear multistep Adams-Bashforth-Moulton PECE against one-step RK4**, and prove by
#    long-time simulation why second-order symplectic Störmer-Verlet preserves bounded Hamiltonian
#    energy where fourth-order non-symplectic RK4 drifts secularly.
#
# ### Engineering Context
#
# Two classical dynamical systems expose complementary demands on an initial-value solver:
#
# - **Highly eccentric spacecraft orbits and long-duration astrodynamics:** On an elliptical Kepler
#   transfer orbit with eccentricity $e = 0.9$, radial distance swings nineteen-fold between
#   periapsis ( $r_{\min} = 1 - e = 0.1$ ) and apoapsis ( $r_{\max} = 1 + e = 1.9$ ), while gravitational
#   acceleration $\lVert \ddot{\mathbf{r}} \rVert = \mu / r^2$ varies by a factor of
#   $(1.9 / 0.1)^2 = 361$. A fixed step small enough to resolve the high-speed periapsis whip wastes
#   over $95\text{ \%}$ of its evaluations coasting slowly near apoapsis. Conversely, over hundreds
#   of revolutions at moderate eccentricity ( $e = 0.5$ ), even tiny non-conservative truncation errors
#   in standard Runge-Kutta schemes accumulate monotonically in total orbital energy, causing
#   artificial inward or outward spiral drift unless a symplectic scheme is employed.
# - **Aerodynamic ballistics with ground-impact termination:** A projectile experiencing quadratic
#   air drag $\mathbf{f} _ {\text{drag}} = -k _ {\text{drag}}\lVert\mathbf{v}\rVert\mathbf{v}$ terminates
#   at an unknown landing instant $t_{\text{hit}}$ where altitude $y(t_{\text{hit}}) = 0$. Clipping
#   at the nearest discrete grid step introduces an $\mathcal{O}(h)$ range error and makes the range
#   curve discontinuous with respect to launch angle, whereas root-finding on a continuous dense
#   output polynomial recovers $t_{\text{hit}}$ smoothly to $10^{-12}\text{ s}$.
#
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Runge-Kutta Butcher Tableaux and Algebraic Order Conditions
#
# An $s$ stage Runge-Kutta method advances $\mathbf{y} _ n \approx \mathbf{y}(t_n)$ across step $h$ by
# sampling the vector field $\mathbf{f}$ at $s$ internal stage times $t_n + c_i h$:
#
# $$
# \mathbf{k}_i = \mathbf{f}\left(t_n + c_i h, \mathbf{y}_n + h \sum_{j=1}^{s} a_{ij}\mathbf{k}_j\right), \quad i = 1, \dots, s, \qquad \mathbf{y}_{n+1} = \mathbf{y}_n + h \sum_{i=1}^{s} b_i \mathbf{k}_i \tag{12.1}
# $$
#
# When the stage matrix $\mathbf{A} = [a _ {ij}]$ is strictly lower triangular ( $a _ {ij} = 0$ for
# $j \ge i$ ), each stage $\mathbf{k} _ i$ depends only on previously computed stages and the method is
# **explicit**. Assuming the standard row-sum consistency convention $c_i = \sum _ {j=1}^{s} a _ {ij}$,
# matching the Taylor expansion of $\mathbf{y} _ {n+1}$ in equation (12.1) against the exact Taylor
# series $\mathbf{y}(t_n + h) = \mathbf{y}(t_n) + h\mathbf{f} + \frac{h^2}{2}\mathbf{f}' + \cdots$
# for arbitrary vector fields yields Butcher's rooted-tree order conditions (1 condition for order 1,
# 2 for order 2, 4 for order 3, and 8 for order 4):
#
# $$
# \underbrace{\sum_i b_i = 1}_{p = 1}, \qquad \underbrace{\sum_i b_i c_i = \frac{1}{2}}_{p = 2}, \qquad \underbrace{\sum_i b_i c_i^2 = \frac{1}{3}, \quad \sum_{i,j} b_i a_{ij} c_j = \frac{1}{6}}_{p = 3} \tag{12.2}
# $$
#
# Achieving fourth order ( $p = 4$, global error $\mathcal{O}(h^4)$ and local truncation error
# $\mathcal{O}(h^5)$ ) requires four additional algebraic identities:
# $\mathbf{b}^{\mathsf{T}}\mathbf{c}^3 = 1/4$, $\mathbf{b}^{\mathsf{T}}(\mathbf{c} \odot \mathbf{A}\mathbf{c}) = 1/8$,
# $\mathbf{b}^{\mathsf{T}}\mathbf{A}\mathbf{c}^2 = 1/12$, and $\mathbf{b}^{\mathsf{T}}\mathbf{A}^2\mathbf{c} = 1/24$.
#
# ### Embedded Dormand-Prince 5(4), PI Step Control, and Cubic Hermite Dense Output
#
# Rather than halving steps (Richardson doubling), modern adaptive codes use an **embedded pair**
# sharing the exact same stage evaluations $\mathbf{k} _ 1, \dots, \mathbf{k} _ s$ with two weight
# vectors $\mathbf{b}$ (order $p = 5$ ) and $\hat{\mathbf{b}}$ (order $\hat{p} = 4$ ). The
# **Dormand-Prince 5(4)** pair uses $s = 7$ stages designed with the First-Same-As-Last (FSAL)
# property ( $\mathbf{k} _ 7$ of an accepted step equals $\mathbf{k} _ 1$ of the next step, costing only
# $6$ new evaluations per step) and advances the fifth-order state $\mathbf{y} _ {n+1} = \mathbf{y} _ 5$
# (*local extrapolation*). Measuring the componentwise scaled difference against mixed tolerances
# $\text{sc} _ i = \text{atol} + \text{rtol}\max(\lvert y _ {n,i}\rvert, \lvert y _ {5,i}\rvert)$ defines
# the dimensionless error ratio and **PI step-size controller**:
#
# $$
# E_n = \sqrt{\frac{1}{d}\sum_{i=1}^{d}\left(\frac{y_{5,i} - y_{4,i}}{\text{sc}_i}\right)^2}, \qquad h_{n+1} = h_n \cdot \operatorname{clip}\left(0.9 E_n^{-0.7 / 5} E_{n-1}^{0.4 / 5}, 0.2, 5.0\right) \tag{12.3}
# $$
#
# Whenever $E_n \le 1$, the step is accepted; if $E_n > 1$, the step is rejected and retried with
# $h \leftarrow h \max(0.2, 0.9 E_n^{-1/5})$. Because both endpoint values $(\mathbf{y} _ n, \mathbf{y} _ {n+1})$
# and endpoint slopes $(\mathbf{f} _ n = \mathbf{k} _ 1, \mathbf{f} _ {n+1} = \mathbf{k} _ 7)$ are already
# known on every accepted step, the unique **cubic Hermite polynomial** in normalised step fraction
# $\theta = (t - t_n) / h_n \in [0, 1]$ provides a continuous $\mathcal{O}(h^4)$ **dense output**
# across $[t_n, t_{n+1}]$ at zero extra $\mathbf{f}$ evaluations:
#
# $$
# \mathbf{p}(t_n + \theta h_n) = (2\theta^3 - 3\theta^2 + 1)\mathbf{y}_n + (\theta^3 - 2\theta^2 + \theta)h_n\mathbf{f}_n + (-2\theta^3 + 3\theta^2)\mathbf{y}_{n+1} + (\theta^3 - \theta^2)h_n\mathbf{f}_{n+1} \tag{12.4}
# $$
#
# Whenever a scalar event indicator $g(t, \mathbf{y})$ changes sign across $[t_n, t_{n+1}]$, Brent's
# root-finder solves $g(t, \mathbf{p}(t)) = 0$ directly on $[t_n, t_{n+1}]$.
#
# ### Multistep Adams PECE and Symplectic Störmer-Verlet Integration
#
# **Linear multistep methods** reuse past slopes $\mathbf{f} _ n, \mathbf{f} _ {n-1}, \dots$ instead of
# computing internal stages. The fourth-order **Adams-Bashforth-Moulton PECE** scheme predicts
# $\mathbf{y} _ {n+1}^{[P]}$ explicitly from four past slopes and corrects $\mathbf{y} _ {n+1}$ using the
# predicted slope $\mathbf{f} _ {n+1}^{[P]} = \mathbf{f}(t _ {n+1}, \mathbf{y} _ {n+1}^{[P]})$, costing just
# $2$ evaluations per step:
#
# $$
# \mathbf{y}_{n+1}^{[P]} = \mathbf{y}_n + \frac{h}{24}\bigl(55\mathbf{f}_n - 59\mathbf{f}_{n-1} + 37\mathbf{f}_{n-2} - 9\mathbf{f}_{n-3}\bigr), \quad \mathbf{y}_{n+1} = \mathbf{y}_n + \frac{h}{24}\bigl(9\mathbf{f}_{n+1}^{[P]} + 19\mathbf{f}_n - 5\mathbf{f}_{n-1} + \mathbf{f}_{n-2}\bigr) \tag{12.5}
# $$
#
# Finally, for a separable conservative Hamiltonian $H(\mathbf{q}, \mathbf{p}) = \frac{1}{2m}\lVert\mathbf{p}\rVert^2 + V(\mathbf{q})$
# with conservative force $\mathbf{F}(\mathbf{q}) = -\nabla V(\mathbf{q})$, the second-order
# **Velocity Störmer-Verlet** (leapfrog) map updates half-step momentum, drifts position, and
# completes the momentum kick using only *one* force evaluation per step:
#
# $$
# \mathbf{p}_{n + 1/2} = \mathbf{p}_n + \frac{h}{2}\mathbf{F}(\mathbf{q}_n), \qquad \mathbf{q}_{n+1} = \mathbf{q}_n + \frac{h}{m}\mathbf{p}_{n + 1/2}, \qquad \mathbf{p}_{n+1} = \mathbf{p}_{n + 1/2} + \frac{h}{2}\mathbf{F}(\mathbf{q}_{n+1}) \tag{12.6}
# $$
#
# Each kick or drift shear preserves differential phase-space two-forms
# ( $d\mathbf{q} _ {n+1} \wedge d\mathbf{p} _ {n+1} = d\mathbf{q} _ n \wedge d\mathbf{p} _ n$, **symplecticity**)
# and is time-reversible. By backward error analysis (Hairer, Lubich, & Wanner, 2006), a symplectic
# map conserves a modified shadow Hamiltonian $\tilde{H} = H + \mathcal{O}(h^2)$ to exponentially
# high accuracy, bounding $\lvert H(\mathbf{q} _ n, \mathbf{p} _ n) - H(\mathbf{q} _ 0, \mathbf{p} _ 0) \rvert \le C h^2$
# without secular drift.
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $\mathbf{A}, \mathbf{b}, \mathbf{c}, s$ | Butcher stage matrix, quadrature weights, stage nodes, and stage count | Dimensionless; integer $s \ge 1$ |
# | $p, E_n, h_n$ | Global convergence order, RMS scaled embedded error, and step size | Integer $p \ge 1$; dimensionless; time units |
# | $\theta, \mathbf{p}(t)$ | Fractional step coordinate $(t - t_n) / h_n \in [0, 1]$ and cubic Hermite state | Dimensionless; state units |
# | $e, \mu, H(\mathbf{q}, \mathbf{p})$ | Orbital eccentricity, gravitational parameter, and total mechanical energy | $e \in [0, 1)$; $\text{m}^3\text{ s}^{-2}$; energy units |
# | $k_{\text{drag}}, g$ | Quadratic aerodynamic drag coefficient per unit mass and gravity | $\text{m}^{-1}$; $9.81\text{ m s}^{-2}$ |
#
# ### Worked Arithmetic Example
#
# Check two calculations by hand before running the integrators:
#
# 1. **Exact order verification of Kutta's 3-stage tableau (`rk3`):**
#    Kutta's third-order method uses $\mathbf{c} = [0, 1/2, 1]^{\mathsf{T}}$,
#    $\mathbf{b} = [1/6, 2/3, 1/6]^{\mathsf{T}}$, and nonzero entries $a_{21} = 1/2$, $a_{31} = -1$,
#    $a_{32} = 2$. First check row sums: $\mathbf{A}\mathbf{e} = [0, 1/2, -1 + 2]^{\mathsf{T}} = \mathbf{c}$.
#    Next evaluate equation (12.2):
#    - Order 1: $\sum b_i = 1/6 + 4/6 + 1/6 = 1$.
#    - Order 2: $\mathbf{b}^{\mathsf{T}}\mathbf{c} = (1/6)(0) + (2/3)(1/2) + (1/6)(1) = 1/2$.
#    - Order 3a: $\mathbf{b}^{\mathsf{T}}\mathbf{c}^2 = (2/3)(1/4) + (1/6)(1) = 1/6 + 1/6 = 1/3$.
#    - Order 3b: Since $\mathbf{A}\mathbf{c} = [0, 0, -1(0) + 2(1/2)]^{\mathsf{T}} = [0, 0, 1]^{\mathsf{T}}$,
#      $\mathbf{b}^{\mathsf{T}}\mathbf{A}\mathbf{c} = (1/6)(1) = 1/6$.
#    All four conditions up to $p = 3$ vanish identically. Checking the fourth-order tree
#    $\mathbf{b}^{\mathsf{T}}\mathbf{A}^2\mathbf{c}$ gives $\mathbf{A}(\mathbf{A}\mathbf{c}) = [0, 0, 0]^{\mathsf{T}} \implies 0 \neq 1/24$,
#    proving that Kutta's 3-stage tableau has exact order $p = 3$.
# 2. **Periapsis-to-apoapsis timescale ratio on the eccentric Kepler orbit** ( $e = 0.9$ ):
#    With unit semi-major axis $a = 1$ and $\mu = 1$ (orbital period $T = 2\pi\sqrt{a^3 / \mu} = 2\pi$ ),
#    the vis-viva energy integral $v^2 = \mu(2 / r - 1 / a)$ gives periapsis state
#    $r_{\min} = 1 - e = 0.1$, $v_{\max} = \sqrt{(1 + e)/(1 - e)} = \sqrt{19} \approx 4.3589$, and
#    apoapsis state $r_{\max} = 1 + e = 1.9$, $v_{\min} = \sqrt{1 / 19} \approx 0.2294$. Local angular
#    rate $\dot{\theta} = v / r$ scales as $(r_{\max} / r_{\min})^2 = 19^2 = 361$, explaining why an
#    adaptive fifth-order solver automatically compresses $h$ by roughly two orders of magnitude at
#    periapsis relative to apoapsis.
#
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# Below we implement a general explicit Butcher-tableau step `scratch_rk_step` and the cubic Hermite
# dense interpolant `scratch_hermite` in pure NumPy, and verify both against `engnumeric.ode`.

# %%
def scratch_rk_step(tab: ode.Tableau, f, t: float, y: np.ndarray, h: float) -> np.ndarray:
    """Pure-NumPy explicit s-stage Runge-Kutta step directly from Butcher tableau (A, b, c)."""
    s = len(tab.b)
    K = np.zeros((s, len(y)), dtype=float)
    for i in range(s):
        y_stage = y + h * (tab.A[i, :i] @ K[:i])
        K[i] = f(t + tab.c[i] * h, y_stage)
    return y + h * (tab.b @ K)


def scratch_hermite(t0: float, y0: np.ndarray, f0: np.ndarray, t1: float, y1: np.ndarray, f1: np.ndarray, t_eval: float) -> np.ndarray:
    """Fourth-order cubic Hermite dense output at t_eval in [t0, t1]."""
    h = t1 - t0
    th = (t_eval - t0) / h
    return (
        (2.0 * th**3 - 3.0 * th**2 + 1.0) * y0
        + (th**3 - 2.0 * th**2 + th) * h * f0
        + (-2.0 * th**3 + 3.0 * th**2) * y1
        + (th**3 - th**2) * h * f1
    )


# 1. Verify Butcher order conditions up to order 4 across Heun (2), Kutta RK3 (3), RK4 (4), and 3/8 rule (4)
oc_rows = []
for t_key in ("heun", "rk3", "rk4", "rk38"):
    tab_obj = ode.TABLEAUX[t_key]
    oc = ode.order_conditions(tab_obj)
    # Every condition <= tab_obj.order must vanish to machine precision
    for cond_name, val in oc.items():
        if cond_name[0].isdigit() and int(cond_name[0]) <= tab_obj.order:
            assert abs(val) < 1e-15
    oc_rows.append((tab_obj.name, tab_obj.order, oc["2: b.c = 1/2"], oc["3b: b.A c = 1/6"], oc["4d: b.A A c = 1/24"]))

# Verify hand-derived Kutta rk3 4d residual: 0 - 1/24 = -0.0416667
assert abs(ode.order_conditions(ode.TABLEAUX["rk3"])["4d: b.A A c = 1/24"] + 1.0 / 24.0) < 1e-15

# 2. Verify scratch_rk_step and scratch_hermite on y' = y cos(t), exact y(t) = exp(sin t)
f_scalar = lambda t, y: y * np.cos(t)
y_init = np.array([1.0])
h_demo = 0.1
y1_scr = scratch_rk_step(ode.TABLEAUX["rk4"], f_scalar, 0.0, y_init, h_demo)
y1_lib = ode.rk_step(ode.TABLEAUX["rk4"], f_scalar, 0.0, y_init, h_demo)
assert np.allclose(y1_scr, y1_lib, rtol=1e-15, atol=1e-15)

y_mid_herm = scratch_hermite(0.0, y_init, f_scalar(0.0, y_init), h_demo, y1_scr, f_scalar(h_demo, y1_scr), 0.5 * h_demo)
assert abs(y_mid_herm[0] - np.exp(np.sin(0.05))) < 5e-6  # O(h^4) = 1e-4 scaled by 1/384 Hermite constant

table(
    oc_rows,
    ["Runge-Kutta tableau", "Order p", "Residual 2 (b.c-1/2)", "Residual 3b (b.Ac-1/6)", "Residual 4d (b.A^2c-1/24)"],
    fmt="%.2e",
)

# %% [markdown]
# > **Numerical Watch-Outs:**
# > - **False event trigger at initial launch** ( $t = t_0$ ): When launching a projectile from ground
# >   level $y(0) = 0$ with $v _ {y,0} > 0$, a naive event function $g(t, \mathbf{y}) = y$ starts at
# >   $g(0, \mathbf{y} _ 0) = 0.0$, which can trigger an immediate zero-duration stop or miss a sign
# >   change due to floating-point zero sign. Guard launch boundaries explicitly (e.g., returning
# >   $+1.0$ while $t \le t _ {\text{guard}}$ or checking downward direction $\dot{y} < 0$ ).
# > - **Order degradation from low-order multistep startup:** A fourth-order Adams PECE formula
# >   started with three first-order forward Euler steps inherits an $\mathcal{O}(h^2)$ initial
# >   defect after step 1 that persists globally at $\mathcal{O}(h^2)$ regardless of subsequent
# >   fourth-order steps. Always generate the $k - 1$ starting values with a one-step method of local
# >   error at least $\mathcal{O}(h^p)$ (such as `rk4`).
# > - **Rejecting steps too aggressively or growing the step size unboundedly:** Without the safety factor
# >   $0.9$ and step-ratio clamps $[0.2, 5.0]$ in equation (12.3), an optimistic step after an
# >   inflection point where $E_n \approx 0$ leaps straight into an unstable or inaccurate region,
# >   causing oscillating accept-reject chatter that wastes half the solver's evaluations.
#
# ## 4. Library Workflow and Publication Visuals
#
# ### Empirical Convergence Slopes, Multistep Cost Parity, and Adaptive Kepler Orbits
#
# We first measure global convergence slopes at $t = 2.0$ on $y' = y\cos t, y(0) = 1$ (exact solution
# $y(t) = \exp(\sin t)$ ) across six dyadic steps $h \in \{0.2, 0.1, \dots, 0.00625\}$ for `euler`,
# `heun`, `rk3`, `rk4`, and fourth-order `adams_pc`. Next, we integrate one full revolution
# $t \in [0, 2\pi]$ of the eccentric $e = 0.9$ planar Kepler problem
# $\ddot{\mathbf{r}} = -\mathbf{r} / \lVert\mathbf{r}\rVert^3$ using `ode.dopri45` at
# $\text{rtol} = 10^{-9}, \text{atol} = 10^{-12}$, comparing evaluation counts and orbit-closure
# error against SciPy's `solve_ivp(..., method="RK45")`.

# %%
exact_y2 = float(np.exp(np.sin(2.0)))
hs_conv = np.array([0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625])
rk_errors = {}
slope_rows = []
for m_name, expected_p in (("euler", 1), ("heun", 2), ("rk3", 3), ("rk4", 4)):
    errs = np.array([abs(ode.solve_fixed(f_scalar, (0.0, 2.0), [1.0], float(h), m_name)["y"][-1, 0] - exact_y2) for h in hs_conv])
    rk_errors[m_name] = errs
    obs_p = float(np.log2(errs[-2] / errs[-1]))
    assert abs(obs_p - expected_p) < 0.06
    slope_rows.append((ode.TABLEAUX[m_name].name, expected_p, obs_p, errs[-1]))

# Equal-cost comparison: Adams PECE (2 evals/step at h = 0.025) vs RK4 (4 evals/step at h = 0.05)
err_adams_025 = abs(ode.adams_pc(f_scalar, (0.0, 2.0), [1.0], 0.025)["y"][-1, 0] - exact_y2)
err_rk4_050 = rk_errors["rk4"][2]
assert 0.5 < (err_adams_025 / err_rk4_050) < 2.0

table(slope_rows, ["Explicit method", "Theoretical order p", "Observed slope log2(e_2h/e_h)", "Error at h=0.00625"], fmt="%.3g")

# Eccentric e = 0.9 Kepler orbit with adaptive Dormand-Prince 5(4)
ecc_9 = 0.9
y0_kep9 = np.array([1.0 - ecc_9, 0.0, 0.0, np.sqrt((1.0 + ecc_9) / (1.0 - ecc_9))])
kepler_rhs = lambda t, y: np.r_[y[2:], -y[:2] / (np.linalg.norm(y[:2]) ** 3)]

sol_kep9 = ode.dopri45(kepler_rhs, (0.0, 2.0 * np.pi), y0_kep9, rtol=1e-9, atol=1e-12)
ref_kep9 = sint.solve_ivp(kepler_rhs, (0.0, 2.0 * np.pi), y0_kep9, method="RK45", rtol=1e-9, atol=1e-12)
h_kep9 = np.diff(sol_kep9["t"])
closure_err = float(np.max(np.abs(sol_kep9["y"][-1] - y0_kep9)))

assert closure_err < 5e-6
assert h_kep9.max() / h_kep9[-3] > 80.0

print(
    f"\nEqual-budget ~160 evals on [0, 2]: Adams PECE (h=0.025) err = {err_adams_025:.2e} vs RK4 (h=0.05) err = {err_rk4_050:.2e}\n"
    f"Kepler e=0.9 (rtol=1e-9): dopri45 {sol_kep9['accepted']} accepted ({sol_kep9['rejected']} rejected, {sol_kep9['evaluations']} evals), "
    f"closure error = {closure_err:.2e}, h_max/h_min = {h_kep9.max() / h_kep9.min():.0f} (SciPy RK45: {ref_kep9.nfev} evals)"
)

# %%
fig, axes = figure(1, 2)

# Panel (a): Measured log-log global convergence slopes for Euler, Heun, RK3, and RK4
conv_styles = [
    ("euler", COLORS["crimson"], "o-", "Forward Euler ($p = 1$)"),
    ("heun", COLORS["coral"], "s--", "Heun ($p = 2$)"),
    ("rk3", COLORS["cerulean"], "^-.", "Kutta RK3 ($p = 3$)"),
    ("rk4", COLORS["cobalt"], "d-", "Classical RK4 ($p = 4$)"),
]
for m_key, col, st, lbl in conv_styles:
    axes[0].loglog(hs_conv, rk_errors[m_key], st, color=col, lw=1.6, ms=4.5, label=lbl)
slope_triangle(axes[0], 1.5e-2, 2.0e-2, 1.0, width_decades=0.45, label="slope $1$", above=True, color=COLORS["crimson"])
slope_triangle(axes[0], 1.5e-2, 1.1e-10, 4.0, width_decades=0.35, label="slope $4$", above=False, color=COLORS["cobalt"])
axes[0].set_xlim(4e-3, 0.3)
axes[0].set_ylim(1e-13, 1.0)
axes[0].set_xlabel("Fixed step size $h$ (s)")
axes[0].set_ylabel("Global error $|y_N - e^{\\sin 2}|$ at $t = 2$ s (-)")
axes[0].legend(loc="lower right", fontsize=7.2)
panel_label(axes[0], "(a)", "Runge-Kutta convergence orders")

# Panel (b): Dormand-Prince PI step-size adaptation across one e = 0.9 Kepler period
t_mid_kep = 0.5 * (sol_kep9["t"][:-1] + sol_kep9["t"][1:])
axes[1].semilogy(t_mid_kep / np.pi, h_kep9, ".-", color=COLORS["cobalt"], ms=3.0, lw=1.35, label="Accepted step $h_n$ (dopri45)")
axes[1].axvline(1.0, color=COLORS["muted"], ls="--", lw=1.0, label="Apoapsis ($t = \\pi$, $r = 1.9$)")
axes[1].annotate(
    "Periapsis\n$r = 0.1$",
    xy=(0.02, max(float(h_kep9[2]), 3.5e-4)),
    xytext=(0.24, 3.0e-3),
    fontsize=7.6,
    color=COLORS["crimson"],
    arrowprops=dict(arrowstyle="->", color=COLORS["crimson"], lw=0.8),
)
axes[1].annotate(
    "Periapsis return\n$t = 2\\pi$",
    xy=(1.98, max(float(h_kep9[-3]), 3.5e-4)),
    xytext=(1.30, 3.0e-3),
    fontsize=7.6,
    color=COLORS["crimson"],
    arrowprops=dict(arrowstyle="->", color=COLORS["crimson"], lw=0.8),
)
axes[1].set_xlim(0.0, 2.0)
axes[1].set_ylim(1.5e-4, 0.35)
axes[1].set_xlabel("Orbital time $t / \\pi$ (half-periods)")
axes[1].set_ylabel("Adaptive step size $h_n$ (rad)")
axes[1].legend(loc="lower center", fontsize=7.4)
panel_label(axes[1], "(b)", "PI step adaptation on $e = 0.9$ orbit")

show_figure(fig, "ch12_rk_orders_and_kepler_adaptivity")

# %% [markdown]
# **Figure 12.1.** (a) Global truncation error slopes $\mathcal{O}(h^p)$ for explicit Euler, Heun, Kutta RK3, and classical RK4 integrators. (b) Automatic PI step-size contraction near periapsis on an eccentric $e = 0.9$ Kepler orbit under `ode.dopri45`.
#
# ### Projectile Event Location and Long-Time Symplectic Energy Conservation
#
# Next we launch a projectile at initial speed $v_0 = 50.0\text{ m s}^{-1}$ under gravity
# $g = 9.81\text{ m s}^{-2}$ and quadratic air drag $k_{\text{drag}} = 0.02\text{ m}^{-1}$, scanning
# launch angles $\alpha \in [20^\circ, 65^\circ]$ and locating ground impact $y(t_{\text{hit}}) = 0$
# directly on `dopri45`'s cubic Hermite dense output. Finally, we integrate $200$ full orbits
# ( $t \in [0, 400\pi]$, $n = 62{,}832$ fixed steps of $h = 0.02$ ) of a moderate-eccentricity
# ( $e = 0.5$ ) Kepler system using both fourth-order classical `rk4` and second-order symplectic
# `ode.stormer_verlet`, tracking the Hamiltonian energy defect
# $\lvert H(\mathbf{q} _ n, \mathbf{p} _ n) - H_0 \rvert$ where
# $H(\mathbf{q}, \mathbf{p}) = \frac{1}{2}\lVert\mathbf{p}\rVert^2 - 1 / \lVert\mathbf{q}\rVert$.

# %%
g_grav, k_drag0 = 9.81, 0.02


def projectile_rhs(t: float, y: np.ndarray) -> np.ndarray:
    spd = float(np.hypot(y[2], y[3]))
    return np.array([y[2], y[3], -k_drag0 * spd * y[2], -g_grav - k_drag0 * spd * y[3]])


def simulate_flight(angle_deg: float, v0: float = 50.0) -> dict:
    rad = np.radians(angle_deg)
    y0_p = [0.0, 0.0, v0 * np.cos(rad), v0 * np.sin(rad)]
    return ode.dopri45(
        projectile_rhs,
        (0.0, 30.0),
        y0_p,
        rtol=1e-10,
        atol=1e-12,
        events=[lambda t, y: y[1] if t > 0.01 else 1.0],
    )


angles_scan = np.arange(20.0, 65.5, 2.5)
flights_scan = [simulate_flight(float(a)) for a in angles_scan]
ranges_scan = np.array([fl["event"]["y"][0] for fl in flights_scan])
idx_best_ang = int(np.argmax(ranges_scan))

# Verify dense-output event lands strictly on y = 0 to machine precision and optimal angle drops below 45 deg
sol_45 = simulate_flight(45.0)
assert abs(sol_45["event"]["y"][1]) < 1e-12
assert 34.0 <= angles_scan[idx_best_ang] <= 38.0

# 200-orbit long-time Hamiltonian test: e = 0.5, period 2*pi, fixed step h = 0.02
y0_kep5 = np.array([0.5, 0.0, 0.0, np.sqrt(3.0)])
kepler_H = lambda q, p: 0.5 * np.sum(p * p, axis=-1) - 1.0 / np.linalg.norm(q, axis=-1)
E0_kep5 = float(kepler_H(y0_kep5[:2], y0_kep5[2:]))

h_symp, n_orbits = 0.02, 200
n_steps_symp = int(round(n_orbits * 2.0 * np.pi / h_symp))
sv_long = ode.stormer_verlet(lambda q: -q / (np.linalg.norm(q) ** 3), y0_kep5[:2], y0_kep5[2:], h_symp, n_steps_symp)
rk_long = ode.solve_fixed(kepler_rhs, (0.0, n_steps_symp * h_symp), y0_kep5, h_symp, "rk4")

orbits_t = np.arange(n_steps_symp + 1) * h_symp / (2.0 * np.pi)
dE_sv = np.abs(kepler_H(sv_long["q"], sv_long["p"]) - E0_kep5)
dE_rk = np.abs(kepler_H(rk_long["y"][:, :2], rk_long["y"][:, 2:]) - E0_kep5)

# Verify RK4 secular energy drift doubles linearly from 50 -> 100 -> 200 orbits, while Verlet's ceiling stays flat
i_50, i_100, i_200 = n_steps_symp // 4, n_steps_symp // 2, n_steps_symp
assert 1.90 < (dE_rk[i_100] / dE_rk[i_50]) < 2.10 and 1.90 < (dE_rk[i_200] / dE_rk[i_100]) < 2.10
assert dE_sv[:i_200 + 1].max() / dE_sv[:i_50 + 1].max() < 1.02

long_rows = [
    (50, dE_rk[i_50], float(dE_sv[: i_50 + 1].max())),
    (100, dE_rk[i_100], float(dE_sv[: i_100 + 1].max())),
    (200, dE_rk[i_200], float(dE_sv[: i_200 + 1].max())),
]
table(long_rows, ["Completed orbits", "RK4 |E(t) - E0| (secular drift)", "Stormer-Verlet max |E - E0| (bounded)"], fmt="%.3e")
print(
    f"\nQuadratic-drag projectile (v0=50 m/s, k=0.02 1/m): peak range {ranges_scan[idx_best_ang]:.2f} m near {angles_scan[idx_best_ang]:.1f} deg "
    f"(45 deg lands at t = {sol_45['event']['t']:.6f} s, x = {sol_45['event']['y'][0]:.3f} m, |y_hit| = {abs(sol_45['event']['y'][1]):.1e} m)"
)

# %% [markdown]
# #### How to Read the 200-Orbit Hamiltonian Energy Table
#
# - **Local accuracy versus geometric structure preservation:** At a single step of $h = 0.02$,
#   fourth-order `RK4` has a much smaller local truncation error than second-order `Stormer-Verlet`,
#   so at $50$ orbits RK4's cumulative energy defect ( $2.42 \times 10^{-6}$ ) is still smaller than
#   Verlet's shadow-Hamiltonian oscillation band ( $5.44 \times 10^{-4}$ ). Yet look at the *trend*
#   across rows: doubling elapsed time from $50 \to 100 \to 200$ orbits **doubles** RK4's energy loss
#   monotonically ( $2.42 \times 10^{-6} \to 4.85 \times 10^{-6} \to 9.70 \times 10^{-6}$ ), whereas
#   Verlet's maximum energy excursion remains frozen at $5.44 \times 10^{-4}$ across orbit 50, orbit
#   100, and orbit 200 alike (and requires only $1$ force evaluation per step against RK4's $4$ ).

# %%
fig, axes = figure(1, 2)

# Panel (a): Ballistic trajectories with quadratic drag and event-located range vs launch angle
for ang_show, col, ls in ((25.0, COLORS["cerulean"], "--"), (35.0, COLORS["cobalt"], "-"), (55.0, COLORS["crimson"], "-.")):
    fl_s = simulate_flight(ang_show)
    axes[0].plot(fl_s["y"][:, 0], fl_s["y"][:, 1], ls=ls, color=col, lw=1.65, label=f"$\\alpha = {ang_show:.0f}^\\circ$ ($R = {fl_s['event']['y'][0]:.1f}$ m)")
    axes[0].scatter([fl_s["event"]["y"][0]], [fl_s["event"]["y"][1]], color=col, s=30, zorder=5)
# Show scaled vacuum parabola fragment for reference
t_vac = np.linspace(0.0, 3.6, 120)
axes[0].plot(50.0 * np.cos(np.pi / 4) * t_vac, 50.0 * np.sin(np.pi / 4) * t_vac - 0.5 * g_grav * t_vac**2, ":", color=COLORS["muted"], lw=1.3, label="Vacuum $45^\\circ$ (to $254.8$ m)")
axes[0].axhline(0.0, color=COLORS["ink"], lw=0.75)
axes[0].set_xlim(0.0, 108.0)
axes[0].set_ylim(-2.0, 46.0)
axes[0].set_xlabel("Downrange distance $x$ (m)")
axes[0].set_ylabel("Altitude $y$ (m)")
axes[0].legend(loc="upper right", fontsize=7.0)
panel_label(axes[0], "(a)", "Quadratic-drag flights & ground events")

# Panel (b): 200-orbit Hamiltonian energy error (sampled at integer apoapsis/periapsis & envelope)
stride = 40
axes[1].semilogy(orbits_t[::stride], np.maximum(dE_sv[::stride], 1e-16), "-", color=COLORS["cobalt"], lw=1.0, alpha=0.85, label="Störmer-Verlet (order 2, symplectic)")
axes[1].semilogy(orbits_t[::stride], np.maximum(dE_rk[::stride], 1e-16), "--", color=COLORS["crimson"], lw=1.65, label="Classical RK4 (order 4, secular drift)")
axes[1].set_xlim(0.0, 200.0)
axes[1].set_ylim(1e-11, 1e-2)
axes[1].set_xlabel("Elapsed revolutions $t / (2\\pi)$ (orbits)")
axes[1].set_ylabel("Energy error $|H(\\mathbf{q}, \\mathbf{p}) - H_0|$ (-)")
axes[1].legend(loc="center right", fontsize=7.3)
panel_label(axes[1], "(b)", "Symplectic bound vs RK4 secular drift")

show_figure(fig, "ch12_projectile_events_and_symplectic")

# %% [markdown]
# **Figure 12.2.** (a) Quadratic-drag projectile trajectories with ground-impact zero-crossings located via cubic Hermite dense output and Brent root-finding. (b) Bounded oscillatory Hamiltonian energy error of symplectic Störmer–Verlet over 200 orbits versus secular RK4 energy drift.
#
# ### How to Read Figures 12.1 and 12.2
#
# - **Figure 12.1(a) — Global convergence orders (Tier 1 analytical ODE benchmark):** On log-log axes
#   of terminal error versus fixed step size $h$, `Forward Euler`, `Heun`, `Kutta RK3`, and
#   `Classical RK4` form four straight lines of slopes $1.00, 2.00, 3.00$, and $4.00$: halving $h$
#   divides RK4's error sixteen-fold until reaching $1.57 \times 10^{-11}$ at $h = 0.00625\text{ s}$.
# - **Figure 12.1(b) — PI step-size adaptation on the eccentric Kepler ellipse** ( $e = 0.9$ ): Starting at periapsis
#   ( $t = 0, r = 0.1$ ), `dopri45` takes sub-milliradian steps near periapsis ( $h \approx 8.3 \times 10^{-4}\text{ rad}$
#   after the initial $1.41 \times 10^{-5}\text{ rad}$ startup probe),
#   expands smoothly over two orders of magnitude to $h_{\max} = 0.0833\text{ rad}$ as the body coasts through
#   apoapsis ( $t = \pi, r = 1.9$, overall ratio $h_{\max}/h_{\min} = 5928$ ), and compresses symmetrically back down to
#   $\sim 8 \times 10^{-4}\text{ rad}$ as the body plunges into its return periapsis at $t = 2\pi$.
# - **Figure 12.2(a) — Asymmetric drag trajectories and exact ground events:** Unlike the symmetric
#   dotted vacuum parabola, quadratic aerodynamic drag steepens the descending branch of every flight
#   and penalises high, long-hang-time launches ( $55^\circ$ ), shifting maximum range downward to
#   $\alpha \approx 35^\circ$ ( $66.8\text{ m}$ ). Circular markers at $y = 0\text{ m}$ sit at the
#   exact root of the cubic Hermite dense interpolant between solver steps.
# - **Figure 12.2(b) — Symplectic bounded oscillation versus non-symplectic drift:** The cobalt
#   Störmer-Verlet band breathes periodically between periapsis and apoapsis within a strictly
#   horizontal ceiling ( $5.44 \times 10^{-4}$ ) across all $200$ orbits, whereas the dashed crimson
#   RK4 curve climbs monotonically upward ( $\propto t$ ), destined to overtake Verlet and eventually
#   unravel the orbit in long-time molecular or planetary integrations.
#
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Practical Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical / Algorithmic Cause | Consequence in Dynamic Simulation | Preventive Action / Diagnostic Check |
# | :--- | :--- | :--- | :--- |
# | **Discontinuous right-hand side inside a high-order step** | Valve slam, Coulomb friction sign flip, or `if t > t_switch` jump inside an RK stage | Embedded error estimator chatters with dozens of rejected steps; order drops to $p = 1$ | Stop integration at each switching surface using `events`, update discrete state, and restart cleanly |
# | **Pure relative tolerance near zero crossings** | Setting `atol = 0` when an oscillating state passes through $y_i = 0$ | Scale $\text{sc} _ i = \text{rtol}\lvert y_i \rvert \to 0$ forces $h \to 0$ and stalls integration | Always specify a positive physical floor `atol > 0` scaled to noise or machine precision below peak state magnitude |
# | **Non-symplectic RK4 on long conservative simulations** | Integrating N-body, molecular dynamics, or undamped vibration for $10^4\text{--}10^8$ steps with RK4 | Artificial numerical damping or energy injection causes secular phase/amplitude drift | Use symplectic Störmer-Verlet (or symplectic Gauss-Legendre implicit RK) on Hamiltonian systems |
# | **Variable naive step-changing in symplectic Verlet** | Feeding `stormer_verlet` a heuristic variable step $h(\mathbf{q})$ without symplectic time reparameterisation | Destroys time-reversibility and symplectic shadow-Hamiltonian conservation, restoring secular drift | Keep $h$ constant in Störmer-Verlet, or apply an explicit Poincaré / Sundman symplectic transformation |
#
# ### Key Takeaways
#
# - **Butcher tableaux unify explicit and implicit one-step integrators:** Matching rooted-tree
#   polynomial moments up to order $p$ guarantees $\mathcal{O}(h^p)$ global convergence on smooth
#   vector fields.
# - **Embedded pairs + PI control adapt step sizes to local dynamics:** Dormand-Prince 5(4) estimates
#   local error for free via FSAL stages and concentrates work automatically where curvature spikes.
# - **Dense output decouples solver steps from output/event grids:** Cubic Hermite interpolation
#   delivers continuous $\mathcal{O}(h^4)$ states everywhere inside $[t_n, t_{n+1}]$ without forcing
#   tiny steps onto output timestamps or root-finding events.
# - **Preserve geometric invariants on long conservative horizons:** Störmer-Verlet preserves
#   phase-space area and bounds total energy oscillation permanently at one force evaluation per step.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: Dormand-Prince 5(4) has 7 stages in its Butcher tableau, yet each accepted step after the first costs only 6 function evaluations. Why?</strong></summary>
#
# Dormand-Prince 5(4) satisfies the **First-Same-As-Last (FSAL)** property: row $7$ of its stage
# matrix $\mathbf{A}$ equals the fifth-order weight vector $\mathbf{b} _ 5$, and $c_7 = 1$. Therefore,
# stage $\mathbf{k} _ 7 = \mathbf{f}(t_n + h_n, \mathbf{y} _ 5)$ evaluates the slope at the accepted new
# state $(t_{n+1}, \mathbf{y} _ {n+1})$, which can be copied directly into $\mathbf{k} _ 1$ of step
# $n + 1$ without calling $\mathbf{f}$ again.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: Why should you locate ground impact via Brent root-finding on the Hermite dense output rather than shrinking h until a solver step lands near y = 0?</strong></summary>
#
# Shrinking $h$ repeatedly to step onto $y = 0$ requires $40\text{--}50$ full 6-stage ODE step
# evaluations per bisection cascade. By contrast, once a single natural adaptive step brackets the
# sign change $y_n > 0 > y_{n+1}$, evaluating the four-term cubic Hermite polynomial (12.4) inside
# Brent's method requires *zero* calls to the ODE right-hand side $\mathbf{f}$ and converges to
# $10^{-12}$ in roughly $8$ scalar polynomial evaluations.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: Why does quadratic aerodynamic drag shift the range-maximising launch angle below 45 degrees?</strong></summary>
#
# In vacuum, horizontal speed $v_x = v_0\cos\alpha$ is constant and flight duration is
# $2(v_0\sin\alpha)/g$, maximising their product $\propto \sin(2\alpha)$ symmetrically at $45^\circ$.
# Under quadratic air drag $\propto -\lVert\mathbf{v}\rVert\mathbf{v}$, a higher $45^\circ$ launch
# spends significantly longer aloft while air resistance continuously drains horizontal speed $v_x$.
# Launching on a flatter trajectory ( $\sim 35^\circ$ at $k_{\text{drag}} = 0.02\text{ m}^{-1}$ )
# starts with a larger initial horizontal velocity component and reaches the ground before drag
# erodes forward momentum.
# </details>
#
# ## 6. Exercises and References
#
# Complete worked solutions with verification assertions and diagnostic plots are available in
# [Worked Solutions](../solutions/12_solutions.ipynb).
#
# 1. **[Verify] Optimal ballistic launch angle across aerodynamic drag regimes:**
#    Wrap the dense-output event-located range calculation inside 1-D `optimize.brent_minimize` over
#    $\alpha \in [20^\circ, 60^\circ]$ (launch speed $v_0 = 50.0\text{ m s}^{-1}$ ) for five drag
#    coefficients $k_{\text{drag}} \in \{0.0, 0.005, 0.01, 0.02, 0.05\}\text{ m}^{-1}$. Verify that
#    $k_{\text{drag}} = 0$ recovers $\alpha^{\ast} = 45.000^\circ$ and $R^{\ast} = v_0^2 / g = 254.842\text{ m}$
#    to six significant figures, and tabulate how both $\alpha^{\ast}$ and $R^{\ast}$ decrease
#    monotonically as aerodynamic drag intensifies.
# 2. **[Diagnose] Extreme-eccentricity (e = 0.99) Kepler orbit — adaptive Dormand-Prince versus equal-budget Störmer-Verlet:**
#    Integrate $10$ orbital periods ( $t \in [0, 20\pi]$ ) of the highly eccentric $e = 0.99$ Kepler
#    orbit ( $r_{\min} = 0.01, r_{\max} = 1.99$ ) first with `ode.dopri45` at `rtol = 1e-6, atol = 1e-9`,
#    recording its total force evaluation count $N_{\text{eval}}$, and then with fixed-step
#    `ode.stormer_verlet` allocated the *exact same* number of force evaluations
#    ( $h = 20\pi / N_{\text{eval}}$ ). Compare terminal position and Hamiltonian energy errors, and
#    explain why fixed-step Störmer-Verlet ejects the body completely despite being symplectic.
# 3. **[Extend] Standalone embedded Heun-Euler 2(1) adaptive solver on the e = 0.9 Kepler orbit:**
#    Implement a standalone adaptive integrator `heun_euler_adaptive(f, t_span, y0, tol)` using zero
#    calls to `engnumeric`, advancing the second-order Heun solution
#    $\mathbf{y} _ {\text{Heun}} = \mathbf{y} + \frac{h}{2}(\mathbf{k} _ 1 + \mathbf{k} _ 2)$, estimating
#    relative local error via $\lVert \frac{h}{2}(\mathbf{k} _ 2 - \mathbf{k} _ 1) \rVert_2 / (1 + \lVert\mathbf{y}\rVert_2)$,
#    and updating $h \leftarrow h \cdot \operatorname{clip}(0.9(\text{tol} / \text{err})^{1/2}, 0.2, 4.0)$.
#    Run one period of the $e = 0.9$ Kepler orbit at $\text{tol} \in \{10^{-4}, 10^{-6}\}$ and
#    contrast its step growth and orbit-closure accuracy against fifth-order `ode.dopri45`.
#
# ### References
#
# - Butcher, J. C. (2016). *Numerical Methods for Ordinary Differential Equations* (3rd ed.). Wiley.
# - Dormand, J. R., & Prince, P. J. (1980). A family of embedded Runge-Kutta formulae. *Journal of
#   Computational and Applied Mathematics*, 6(1), 19–26.
# - Hairer, E., Lubich, C., & Wanner, G. (2006). *Geometric Numerical Integration:
#   Structure-Preserving Algorithms for Ordinary Differential Equations* (2nd ed.). Springer.
# - Hairer, E., Nørsett, S. P., & Wanner, G. (1993). *Solving Ordinary Differential Equations I:
#   Nonstiff Problems* (2nd ed.). Springer.
