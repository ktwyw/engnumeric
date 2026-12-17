# %% [markdown]
# # 03 · Worked Solutions — Systems of Nonlinear Equations
#
# These self-contained worked solutions accompany the end-of-chapter exercises in
# [Chapter 03](../notebooks/03_nonlinear_systems.ipynb). Every exercise states the physical system
# and numerical strategy, derives the governing nonlinear equilibrium equations step by step,
# verifies all results with quantitative `assert` checks, and interprets the printed tables and
# two-panel diagnostic figure.

# %%
from engnumeric import roots

# %% [markdown]
# ## Exercise 1 — [Verify] Snap-Through Buckling of a Shallow Two-Bar von Mises Truss
#
# ### Problem Goal and Engineering Strategy
#
# Consider a symmetric shallow two-bar von Mises truss pinned at $(-a, 0)$ and $(+a, 0)$ with
# $a = 1.0\text{ m}$, initial apex height $h_0 = 0.2\text{ m}$, initial bar length
# $L_0 = \sqrt{a^2 + h_0^2}$, and axial bar stiffness $E A = 10^4\text{ kN}$. Under downward apex
# load $P$, the apex displaces by $(u, v)$ to $\mathbf{x} _ {\text{apex}} = (u, h_0 + v)$. Our
# strategy is:
#
# 1. Formulate the exact geometric equilibrium residual $\mathbf{F}(u, v; P) = \mathbf{0}$.
# 2. Trace the complete S-shaped load-deflection curve $P(v)$ analytically by displacement control
#    ( $u = 0$ by symmetry) to locate the exact limit-point load $P_{\max}$.
# 3. Execute load-controlled continuation with `roots.newton_system` from $P = 0$ to $1.2 P_{\max}$,
#    verifying $\det\mathbf{J} \to 0$ at $P_{\max}$ and the dynamic snap-through jump to the distant
#    inverted tension configuration ( $v < -2 h_0 = -0.40\text{ m}$ ).
#
# ### Step-by-Step Mathematical Derivation
#
# Let $\mathbf{d} _ i = \mathbf{x} _ {\text{apex}} - \mathbf{s} _ i$ be the deformed bar vector from
# support $\mathbf{s} _ i \in \{(-a, 0), (+a, 0)\}$ with deformed length $L_i = \lVert\mathbf{d} _ i\rVert_2$
# and axial bar tension $N_i = E A (L_i - L_0) / L_0$. Summing internal restoring forces against the
# external load $[0, -P]^{\mathsf{T}}$ at the apex gives
#
# $$
# \mathbf{F}(u, v; P) = \begin{bmatrix} 0 \\ -P \end{bmatrix} - \sum_{i=1}^{2} E A \frac{L_i - L_0}{L_0}\frac{\mathbf{d}_i}{L_i} = \mathbf{0}
# $$
#
# Along the symmetric vertical path $u = 0$, $y = h_0 + v$ and $L(y) = \sqrt{a^2 + y^2}$, so vertical
# equilibrium yields the closed-form load-deflection curve
#
# $$
# P(y) = -2 E A \frac{\sqrt{a^2 + y^2} - L_0}{L_0}\frac{y}{\sqrt{a^2 + y^2}} = \frac{2 E A}{L_0} y\left(\frac{L_0}{\sqrt{a^2 + y^2}} - 1\right)
# $$
#
# Setting the tangent vertical stiffness $dP / dy = 0$ defines the limit point where
# $(a^2 + y_{\text{cr}}^2)^{3/2} = L_0 a^2$, or $L_{\text{cr}} = (L_0 a^2)^{1/3}$, at which the
# Jacobian $\mathbf{J} = \partial\mathbf{F} / \partial(u, v)$ becomes singular ( $\det\mathbf{J} = 0$ )
# and no nearby equilibrium exists for $P > P_{\max}$.

# %%
a_tr, h0_tr, EA_tr = 1.0, 0.2, 1.0e4
supports_tr = np.array([[-a_tr, 0.0], [a_tr, 0.0]])
L0_tr = float(np.hypot(a_tr, h0_tr))


def truss_residual(uv, P_load: float) -> np.ndarray:
    apex = np.array([0.0, h0_tr]) + np.asarray(uv, dtype=float)
    F_vec = np.array([0.0, -P_load], dtype=float)
    for sup in supports_tr:
        d = apex - sup
        L = float(np.linalg.norm(d))
        F_vec -= EA_tr * ((L - L0_tr) / L0_tr) * (d / L)
    return F_vec


# Analytical limit point from L_cr = (L0 * a^2)^(1/3)
L_cr_exact = (L0_tr * a_tr**2) ** (1.0 / 3.0)
y_cr_exact = float(np.sqrt(L_cr_exact**2 - a_tr**2))
v_cr_exact = y_cr_exact - h0_tr
P_max_exact = float((2.0 * EA_tr / L0_tr) * y_cr_exact * (L0_tr / L_cr_exact - 1.0))

v_disp = np.linspace(0.0, -2.25 * h0_tr, 400)
P_disp = np.array([truss_residual([0.0, vi], 0.0)[1] for vi in v_disp])
P_pre_max = float(P_disp[v_disp >= -h0_tr].max())
assert np.isclose(P_pre_max, P_max_exact, rtol=1e-4)

P_steps = np.linspace(0.0, 1.25 * P_max_exact, 22)
guess_uv = np.zeros(2)
cont_v, cont_P, cont_det = [], [], []
truss_rows = []
jumped = False

for P_cur in P_steps:
    res_t = roots.newton_system(lambda uv, Pc=P_cur: truss_residual(uv, Pc), guess_uv, maxiter=60)
    J_cur = roots.jacobian_fd(lambda uv, Pc=P_cur: truss_residual(uv, Pc), res_t.x)
    det_cur = float(np.linalg.det(J_cur))
    if res_t.converged and abs(res_t.x[1] - guess_uv[1]) > 0.15:
        status = "SNAP-THROUGH JUMP"
        jumped = True
    elif res_t.converged:
        status = "pre-buckled" if not jumped else "inverted tension"
    else:
        status = res_t.message
    cont_P.append(P_cur)
    cont_v.append(float(res_t.x[1]))
    cont_det.append(det_cur)
    if P_cur == 0.0 or status == "SNAP-THROUGH JUMP" or abs(P_cur - P_max_exact) < 5.0 or P_cur == P_steps[-1]:
        truss_rows.append((P_cur, res_t.x[1], det_cur, status))
    guess_uv = res_t.x

assert jumped
assert cont_v[-1] < -2.0 * h0_tr  # snapped past flat line y=0 into inverted configuration v < -0.4 m

print(f"Analytical snap-through limit load P_max = {P_max_exact:.3f} kN at v_cr = {v_cr_exact:.5f} m")
table(truss_rows, ["Load P (kN)", "Apex displacement v (m)", "det J ((kN/m)^2)", "Branch status"], fmt="%.4g")

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - As $P$ climbs toward $P_{\max} = 29.61\text{ kN}$, $\det\mathbf{J}$ drops by four orders of
#   magnitude toward zero as the arch flattens toward $v_{\text{cr}} = -0.0853\text{ m}$
#   ( $y_{\text{cr}} = 0.1147\text{ m}$ ).
# - Beyond $P_{\max} = 29.61\text{ kN}$, no equilibrium exists on the upper compression branch;
#   load-controlled Newton stalls on the local merit-function minimum just above $P_{\max}$ before
#   leaping dynamically across the unstable gap to $v \approx -0.437\text{ m}$
#   ( $y < -h_0$ ), where both bars carry stiff post-buckled **tension** and $\det\mathbf{J}$ jumps back
#   up to $2.2 \times 10^7\text{ (kN/m)}^2$.
#
# ---
#
# ## Exercise 2 — [Diagnose] Coupled Methane Steam-Reforming Equilibrium: Line-Search Newton versus Broyden
#
# ### Problem Goal and Engineering Strategy
#
# Starting with $1\text{ mol }\mathrm{CH} _ 4$ and $3\text{ mol }\mathrm{H} _ 2\mathrm{O}$ at
# $P = 1\text{ bar}$, let $\xi_1$ be the molar extent of water-gas shift
# ( $\mathrm{CO} + \mathrm{H} _ 2\mathrm{O} \rightleftharpoons \mathrm{CO} _ 2 + \mathrm{H} _ 2$, $K_1 = 1.0$ )
# and $\xi_2$ be the molar extent of steam reforming
# ( $\mathrm{CH} _ 4 + \mathrm{H} _ 2\mathrm{O} \rightleftharpoons \mathrm{CO} + 3\mathrm{H} _ 2$, $K_2 = 30.0$ ).
# We compare `roots.newton_system` (Armijo line search) against `roots.broyden` from both
# $\boldsymbol{\xi}^{(A)} = [0.05, 0.30]$ and $\boldsymbol{\xi}^{(B)} = [0.20, 0.50]$.
#
# ### Step-by-Step Mathematical Derivation
#
# By stoichiometry, the five species mole numbers are
# $n _ {\mathrm{CH} _ 4} = 1 - \xi_2$, $n _ {\mathrm{H} _ 2\mathrm{O}} = 3 - \xi_1 - \xi_2$,
# $n _ {\mathrm{CO}} = \xi_2 - \xi_1$, $n _ {\mathrm{CO} _ 2} = \xi_1$, and
# $n _ {\mathrm{H} _ 2} = 3\xi_2 + \xi_1$, with total gas moles $n _ {\text{tot}} = 4 + 2\xi_2$. Every
# mole fraction $y_i = n_i / n_{\text{tot}}$ must remain strictly positive, restricting $(\xi_1, \xi_2)$
# to the triangular domain $0 < \xi_1 < \xi_2 < 1$. Taking logarithms of the ideal-gas mass-action
# laws at $P / P^\circ = 1$ gives
#
# $$
# \mathbf{F}(\xi_1, \xi_2) = \begin{bmatrix}
# \ln(n_{\mathrm{CO}_2} n_{\mathrm{H}_2}) - \ln(n_{\mathrm{CO}} n_{\mathrm{H}_2\mathrm{O}}) - \ln K_1 \\
# \ln(n_{\mathrm{CO}} n_{\mathrm{H}_2}^3) - \ln(n_{\mathrm{CH}_4} n_{\mathrm{H}_2\mathrm{O}} n_{\text{tot}}^2) - \ln K_2
# \end{bmatrix} = \mathbf{0}
# $$
#
# Outside $0 < \xi_1 < \xi_2 < 1$, logarithms are undefined and standard process codes return a
# large penalty vector (e.g., $[10^3, 10^3]^{\mathsf{T}}$ ) so a backtracking line search halves
# $t \leftarrow t / 2$ until the trial step lands back inside the positive simplex. An unguarded
# solver without backtracking (`roots.broyden`) accepts the illegal step onto the flat penalty
# plateau, where $\Delta\mathbf{F} = \mathbf{0}$ stalls all subsequent updates.

# %%
K1_eq, K2_eq = 1.0, 30.0


def reforming_residual(xi) -> np.ndarray:
    x1, x2 = float(xi[0]), float(xi[1])
    n_sp = np.array([1.0 - x2, 3.0 - x2 - x1, x2 - x1, x1, 3.0 * x2 + x1])
    if np.any(n_sp <= 0.0):
        return np.array([1.0e3, 1.0e3])
    nt = float(n_sp.sum())
    return np.array(
        [
            np.log(n_sp[3] * n_sp[4]) - np.log(n_sp[2] * n_sp[1]) - np.log(K1_eq),
            np.log(n_sp[2] * (n_sp[4] ** 3)) - np.log(n_sp[0] * n_sp[1]) - 2.0 * np.log(nt) - np.log(K2_eq),
        ]
    )


starts_ex2 = {"Interior [0.05, 0.30]": [0.05, 0.30], "Boundary-near [0.20, 0.50]": [0.20, 0.50]}
chem_rows = []
chem_histories = {}

for lbl, x0_c in starts_ex2.items():
    # Count exact F calls using a counter wrapper
    cnt_nw = [0]
    def F_nw(z):
        cnt_nw[0] += 1
        return reforming_residual(z)

    cnt_br = [0]
    def F_br(z):
        cnt_br[0] += 1
        return reforming_residual(z)

    rnw = roots.newton_system(F_nw, x0_c)
    rbr = roots.broyden(F_br, x0_c)
    chem_histories[(lbl, "Newton")] = rnw.residuals
    chem_histories[(lbl, "Broyden")] = rbr.residuals
    chem_rows.append((lbl, "Newton (Armijo)", rnw.converged, rnw.iterations, cnt_nw[0], rnw.residuals[-1]))
    chem_rows.append((lbl, "Broyden (undamped)", rbr.converged, rbr.iterations, cnt_br[0], rbr.residuals[-1]))

assert chem_rows[0][2] and chem_rows[2][2]
assert chem_rows[1][2] and chem_rows[1][4] > 2 * chem_rows[0][4]
assert chem_rows[3][5] > 100.0  # Broyden trapped on penalty plateau from [0.20, 0.50]

table(chem_rows, ["Initial guess", "Solver", "Converged", "Iterations", "Exact F calls", "Final ||F||_2"], fmt="%.3e")

# %%
fig, axes = figure(1, 2)

# Panel (a): Exercise 1 — Two-bar von Mises truss snap-through equilibrium curve
axes[0].plot(-v_disp, P_disp, "-", color=COLORS["cobalt"], lw=1.8, label="Exact displacement-control path")
axes[0].plot(-np.array(cont_v), cont_P, "o--", color=COLORS["crimson"], ms=4.0, lw=1.3, label="Load-control Newton continuation")
axes[0].axhline(P_max_exact, color=COLORS["muted"], ls=":", lw=1.1, label=f"Limit load $P_{{\\max}} = {P_max_exact:.1f}$ kN")
axes[0].set_xlabel("Downward apex deflection $-v$ (m)")
axes[0].set_ylabel("Applied vertical load $P$ (kN)")
axes[0].set_xlim(-0.02, 0.47)
axes[0].set_ylim(-48.0, 56.0)
axes[0].legend(loc="lower left", fontsize=7.1)
panel_label(axes[0], "(a)", "Von Mises truss snap-through jump")

# Panel (b): Exercise 2 — Steam-reforming residual decay
axes[1].semilogy(
    np.maximum(chem_histories[("Interior [0.05, 0.30]", "Newton")], 1e-16),
    "o-",
    color=COLORS["cobalt"],
    ms=4.2,
    label="Newton $[0.05, 0.30]$",
)
axes[1].semilogy(
    np.maximum(chem_histories[("Boundary-near [0.20, 0.50]", "Newton")], 1e-16),
    "s--",
    color=COLORS["cerulean"],
    ms=4.2,
    label="Newton $[0.20, 0.50]$",
)
axes[1].semilogy(
    np.maximum(chem_histories[("Interior [0.05, 0.30]", "Broyden")], 1e-16),
    "-",
    color=COLORS["coral"],
    lw=1.5,
    label="Broyden $[0.05, 0.30]$",
)
axes[1].semilogy(
    np.maximum(chem_histories[("Boundary-near [0.20, 0.50]", "Broyden")][:40], 1e-16),
    ":",
    color=COLORS["crimson"],
    lw=1.8,
    label="Broyden $[0.20, 0.50]$ (stalls)",
)
axes[1].set_xlabel("Iteration $k$ (-)")
axes[1].set_ylabel("Equilibrium residual $\\|\\mathbf{F}(\\boldsymbol{\\xi}_k)\\|_2$ (-)")
axes[1].set_xlim(-1.0, 95.0)
axes[1].set_ylim(1e-16, 1e4)
axes[1].legend(loc="lower left", bbox_to_anchor=(0.14, 0.05), fontsize=7.1)
panel_label(axes[1], "(b)", "Steam-reforming solver robustness")

show_figure(fig, "sol03_truss_and_reforming")

# %% [markdown]
# **Figure S3.1.** (a) Load–deflection equilibrium curve and snap-through limit point of a shallow Von Mises two-bar truss. (b) Residual convergence of Armijo-damped Newton versus undamped Broyden on coupled steam-reforming chemical equilibrium.
#
# ### How to Read the Verification Figure
#
# - **Panel (a) — Exercise 1:** The solid cobalt curve shows the exact smooth displacement-controlled
#   equilibrium path rising to $P_{\max} = 29.6\text{ kN}$, dipping through negative tangent
#   stiffness to $-29.6\text{ kN}$ as the bars pass horizontal ( $-v = 0.20\text{ m}$ ) and snap
#   through $P = 0$ at $-v = 0.40\text{ m}$, then stiffening in tension. Load-controlled Newton
#   (crimson circles) follows the left limb up to $P_{\max}$ and leaps horizontally across the gap to
#   $-v \approx 0.437\text{ m}$.
# - **Panel (b) — Exercise 2:** Line-search Newton converges quadratically to $(\xi_1^{\ast}, \xi_2^{\ast}) \approx (0.333305, 0.987005)$
#   in $7$ steps from both initial guesses ( $37$ to $38$ $\mathbf{F}$ calls including finite-difference
#   Jacobians and early backtracking trials ). Unguarded Broyden meanders for $86$ iterations ( $90$
#   calls ) from $[0.05, 0.30]$ and jumps onto the $10^3$ penalty wall on step $1$ from $[0.20, 0.50]$,
#   proving that globalisation outweighs per-step Jacobian savings far from equilibrium.
#
# ---
#
# ## Exercise 3 — [Extend] From-Scratch Sherman–Morrison Broyden Solver with Secant-Identity Verification
#
# ### Problem Goal and Engineering Strategy
#
# We implement `my_broyden_good(F, x0, tol=1e-12)` from scratch using Sherman–Morrison rank-one
# updates of $\mathbf{B} _ k = \mathbf{A} _ k^{-1}$, asserting the inverse secant condition
# $\mathbf{B} _ {k+1}\Delta\mathbf{F} _ k = \Delta\mathbf{x} _ k$ at every step, and test it on both the
# $2 \times 2$ benchmark system and a $3 \times 3$ coupled nonlinear system.
#
# ### Step-by-Step Mathematical Derivation
#
# Let $\mathbf{s} _ k = \Delta\mathbf{x} _ k$ and $\mathbf{y} _ k = \Delta\mathbf{F} _ k$. Multiplying
# equation (3.5) on the right by $\mathbf{y} _ k$ proves the inverse secant condition algebraically:
#
# $$
# \mathbf{B}_{k+1}\mathbf{y}_k = \mathbf{B}_k\mathbf{y}_k + \frac{(\mathbf{s}_k - \mathbf{B}_k\mathbf{y}_k)\bigl(\mathbf{s}_k^{\mathsf{T}}\mathbf{B}_k\mathbf{y}_k\bigr)}{\mathbf{s}_k^{\mathsf{T}}\mathbf{B}_k\mathbf{y}_k} = \mathbf{B}_k\mathbf{y}_k + \mathbf{s}_k - \mathbf{B}_k\mathbf{y}_k = \mathbf{s}_k
# $$

# %%
def my_broyden_good(F, x0, tol: float = 1e-12, maxiter: int = 200) -> dict:
    x = np.asarray(x0, dtype=float).copy()
    fx = np.asarray(F(x), dtype=float)
    B = np.linalg.inv(roots.jacobian_fd(F, x))
    hist = [x.copy()]
    max_secant_err = 0.0
    for k in range(1, maxiter + 1):
        s = -B @ fx
        x_new = x + s
        f_new = np.asarray(F(x_new), dtype=float)
        y = f_new - fx
        By = B @ y
        denom = float(s @ By)
        if denom != 0.0:
            B = B + np.outer(s - By, s @ B) / denom
            sec_rel = float(np.linalg.norm(B @ y - s) / max(np.linalg.norm(s), 1e-30))
            max_secant_err = max(max_secant_err, sec_rel)
        x, fx = x_new, f_new
        hist.append(x.copy())
        if np.linalg.norm(s) <= tol * max(1.0, np.linalg.norm(x)):
            return {"x": x, "iterations": k, "history": hist, "max_secant_err": max_secant_err}
    return {"x": x, "iterations": maxiter, "history": hist, "max_secant_err": max_secant_err}


F2_test = lambda x: np.array([x[0] ** 2 + x[1] ** 2 - 4.0, np.exp(x[0]) + x[1] - 1.0])  # noqa: E731
mine_2 = my_broyden_good(F2_test, [1.0, -1.0])
lib_2 = roots.broyden(F2_test, [1.0, -1.0])

# Coupled 3 x 3 test system with known exact solution x* = [1, 2, 3]
F3_test = lambda x: np.array(
    [
        x[0] ** 2 + x[1] * x[2] - 7.0,
        np.exp(x[0] - 1.0) + x[1] ** 2 - x[2] - 2.0,
        x[0] * x[1] + x[2] ** 2 - 11.0,
    ]
)  # noqa: E731
mine_3 = my_broyden_good(F3_test, [0.8, 1.8, 2.7])
lib_3 = roots.broyden(F3_test, [0.8, 1.8, 2.7])

assert mine_2["iterations"] == lib_2.iterations
assert np.allclose(mine_2["x"], lib_2.x, atol=1e-15)
assert mine_2["max_secant_err"] < 1e-12
assert mine_3["max_secant_err"] < 1e-12
assert np.allclose(mine_3["x"], [1.0, 2.0, 3.0], atol=1e-12)

ex3_rows = [
    ("2x2 circle-exponential", mine_2["iterations"], lib_2.iterations, mine_2["max_secant_err"], np.linalg.norm(F2_test(mine_2["x"]))),
    ("3x3 coupled algebraic", mine_3["iterations"], lib_3.iterations, mine_3["max_secant_err"], np.linalg.norm(F3_test(mine_3["x"]))),
]
table(ex3_rows, ["System", "Hand steps", "Library steps", "Max secant rel err", "Final ||F||_2"], fmt="%.3e")

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - On both the $2 \times 2$ and $3 \times 3$ nonlinear systems, `my_broyden_good` matches
#   `roots.broyden` in iteration count ( $9$ steps on each ) and root coordinates to $15$ digits.
# - The inverse secant condition $\mathbf{B} _ {k+1}\Delta\mathbf{F} _ k = \Delta\mathbf{x} _ k$ holds to
#   $< 10^{-14}$ relative error at every step, confirming that the Sherman–Morrison rank-one inverse
#   update preserves secant consistency without ever solving a linear system inside the iteration.
