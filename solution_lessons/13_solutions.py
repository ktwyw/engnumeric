# %% [markdown]
# # 13 · Worked Solutions — Stiff Systems and Numerical Stability
#
# These self-study worked solutions accompany the end-of-chapter exercises in
# [Chapter 13](../notebooks/13_stiffness_and_stability.ipynb). Every solution is completely
# self-contained — restating the physical stiff benchmark and strategy, deriving the governing
# eigenvalue or stability-factor predictions step by step, verifying quantitative assertions in code,
# and walking through the printed tables and two-panel diagnostic figure.

# %%
from scipy import integrate as sint
from engnumeric import ode

# %% [markdown]
# ## Exercise 1 — [Verify] Stiff Van der Pol Relaxation Oscillator (mu = 100)
#
# ### Problem Goal and Engineering Strategy
#
# The nonlinear Van der Pol oscillator $y_1'' - \mu(1 - y_1^2)y_1' + y_1 = 0$ at damping/gain
# parameter $\mu = 100$ alternates between long quasi-steady slow branches ( $\lvert y_1 \rvert > 1$ )
# and abrupt $\mathcal{O}(\mu^{-1})$ jump cliffs where $y_1$ reverses sign. Over two asymptotic
# relaxation periods $T_{\text{end}} = 2(3 - 2\ln 2)\mu \approx 322.74\text{ s}$ from
# $\mathbf{y}(0) = [2, 0]^{\mathsf{T}}$, we compare explicit adaptive `ode.dopri45`, adaptive
# variable-order implicit SciPy `BDF`, and fixed-step `ode.bdf(..., h=0.02, order=2)`.
#
# ### Step-by-Step Mathematical Derivation
#
# Writing $y_1' = y_2$ and $y_2' = \mu(1 - y_1^2)y_2 - y_1$ yields the $2 \times 2$ state Jacobian:
#
# $$
# \mathbf{J}(y_1, y_2) = \begin{bmatrix} 0 & 1 \\ -2\mu y_1 y_2 - 1 & \mu(1 - y_1^2) \end{bmatrix}
# $$
#
# Along the slow outer manifolds where $1 < \lvert y_1 \rvert \le 2$ and $y_2 = \mathcal{O}(\mu^{-1})$,
# $\operatorname{tr}\mathbf{J} = \mu(1 - y_1^2)$ reaches $-3\mu = -300\text{ s}^{-1}$ while
# $\det\mathbf{J} \approx 1$, splitting the eigenvalues into one slow drift mode
# $\lambda_{\text{slow}} \approx -1 / [\mu(y_1^2 - 1)] \sim -0.003\text{ s}^{-1}$ and one strongly
# damped transverse mode $\lambda_{\text{fast}} \approx -\mu(y_1^2 - 1) \in [-300, 0)\text{ s}^{-1}$
# (stiffness ratio $\sim \mu^2 = 10^4$ ). Consequently:
#
# - **Explicit `dopri45`** is pinned at $h \lesssim 3.3 / 300 \approx 0.011\text{ s}$ along the flat
#   slow branches, burning $> 15{,}000$ steps where the waveform barely moves.
# - **Adaptive implicit `BDF`** takes multi-second steps ( $h \sim 2\text{--}5\text{ s}$ ) on the slow
#   branches and shrinks to $h \sim 10^{-4}\text{ s}$ *only* inside the four narrow jump cliffs where
#   $y_1$ crosses $\pm 1$ and $\operatorname{tr}\mathbf{J} > 0$ becomes genuinely fast and active.
# - **Fixed-step `BDF2`** ( $h = 0.02\text{ s}$ ) never blows up on the slow branches, yet
#   $h = 0.02\text{ s}$ is slightly too coarse to resolve the $\mathcal{O}(\mu^{-1}) = 0.01\text{ s}$
#   rapid jump cliffs accurately, accumulating a visible phase delay across four jumps.

# %%
mu_vdp = 100.0
vdp_rhs = lambda t, y: np.array([y[1], mu_vdp * (1.0 - y[0] ** 2) * y[1] - y[0]])
vdp_jac = lambda t, y: np.array([[0.0, 1.0], [-2.0 * mu_vdp * y[0] * y[1] - 1.0, mu_vdp * (1.0 - y[0] ** 2)]])
T_vdp = 2.0 * (3.0 - 2.0 * np.log(2.0)) * mu_vdp

dp_vdp = ode.dopri45(vdp_rhs, (0.0, T_vdp), [2.0, 0.0], rtol=1e-6, atol=1e-8)
bdf_adapt = sint.solve_ivp(vdp_rhs, (0.0, T_vdp), [2.0, 0.0], method="BDF", jac=vdp_jac, rtol=1e-6, atol=1e-8)
bdf_fixed = ode.bdf(vdp_rhs, (0.0, T_vdp), [2.0, 0.0], 0.02, order=2, jac=vdp_jac)

n_dp = dp_vdp["accepted"]
n_bdf_ad = len(bdf_adapt.t) - 1
n_bdf_fx = len(bdf_fixed["t"]) - 1

assert n_dp > 10 * n_bdf_ad
assert abs(dp_vdp["y"][-1, 0] - bdf_adapt.y[0, -1]) < 0.03

table(
    [
        ("Explicit adaptive dopri45", n_dp, float(np.diff(dp_vdp["t"]).max()), float(dp_vdp["y"][-1, 0])),
        ("Implicit adaptive SciPy BDF", n_bdf_ad, float(np.diff(bdf_adapt.t).max()), float(bdf_adapt.y[0, -1])),
        ("Implicit fixed-step BDF2 (h=0.02)", n_bdf_fx, 0.02, float(bdf_fixed["y"][-1, 0])),
    ],
    ["Van der Pol solver (mu=100, 2 periods)", "Accepted steps", "Largest step h_max (s)", "Terminal y1(T_end)"],
    fmt="%.4f",
)

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - **Why stiff relaxation oscillators demand *both* implicitness and step adaptivity:** Explicit
#   `dopri45` accurately tracks the jumps (matching adaptive BDF at $T_{\text{end}}$ to $10^{-2}$ ),
#   but its maximum step never exceeds $h_{\max} = 0.0521\text{ s}$ on a $323\text{ s}$ horizon,
#   consuming $18{,}913$ steps. Variable-step implicit `BDF` stretches up to
#   $h_{\max} = 3.85\text{ s}$ across the slow plateaus and finishes in $1{,}369$ steps
#   ( $13.8\times$ fewer steps). Conversely, fixed-step `BDF2` at $h = 0.02\text{ s}$ spends $16{,}137$
#   steps yet still under-resolves the four $\Delta t \sim 0.01\text{ s}$ cliff transitions, arriving
#   at $T_{\text{end}}$ noticeably out of phase ( $y_1 \approx 1.158$ versus $1.751$ ).
#
# ---
#
# ## Exercise 2 — [Diagnose] Trapezoidal Ringing versus BDF2 Damping on Discontinuous MOL Heat Data
#
# ### Problem Goal and Engineering Strategy
#
# Discretising $u_t = u_{xx}$ on $(0, 1)$ with $n_x = 50$ intervals ( $\Delta x = 0.02$ ) from a
# discontinuous hot-band initial condition $u_0(x) = \mathbf{1} _ {0.4 < x < 0.6}$, we step forward
# with $h = 0.02\text{ s}$ using A-stable `ode.trapezoidal` (Crank-Nicolson) and `ode.bdf(..., order=2)`,
# counting local spatial extrema and minimum nodal values to diagnose why Crank-Nicolson violates the
# physical maximum principle of heat diffusion.
#
# ### Step-by-Step Mathematical Derivation
#
# Expanding the discontinuous square pulse $u_0(x)$ in discrete sine eigenmodes $\sin(m\pi x)$
# populates high-wavenumber modes with slowly decaying Fourier amplitudes $\hat{u} _ m(0) = \mathcal{O}(m^{-1})$.
# For the fastest grid mode $m = 49$ ( $\lambda _ {49} = -9990.1\text{ s}^{-1}$ ), macro-step
# $h = 0.02\text{ s}$ sits at $z _ {49} = h\lambda _ {49} = -199.8$. Under the trapezoidal rule:
#
# $$
# R_{\text{trap}}(-199.8) = \frac{1 - 99.9}{1 + 99.9} = -0.9802
# $$
#
# Instead of vanishing as $e^{-199.8} \approx 10^{-87}$, the high-wavenumber sawtooth components
# retain $98\text{ \%}$ of their amplitude per step while reversing sign $(-1)^n$, creating spurious
# spikes and negative temperatures ( $u < 0$ from non-negative $u_0 \ge 0$ ). Under `BDF2`, solving
# $w^2 - \frac{4}{3}w + \frac{1}{3} - \frac{2}{3}z_{49} w^2 = 0$ gives
# $(134.2)w^2 - \frac{4}{3}w + \frac{1}{3} = 0$, whose complex-conjugate root modulus is
# $\lvert w \rvert = \sqrt{(1/3) / 134.2} = 0.0498$ — damping the $m = 49$ jump oscillation twenty-fold
# on every single step.

# %%
nx_mol = 50
dx_mol = 1.0 / nx_mol
Lap_mol = (np.diag(-2.0 * np.ones(nx_mol - 1)) + np.diag(np.ones(nx_mol - 2), 1) + np.diag(np.ones(nx_mol - 2), -1)) / (dx_mol**2)
x_mol = np.linspace(dx_mol, 1.0 - dx_mol, nx_mol - 1)
u0_band = np.where((x_mol > 0.4) & (x_mol < 0.6), 1.0, 0.0)

h_mol = 0.02
sol_tz_mol = ode.trapezoidal(lambda t, u: Lap_mol @ u, (0.0, 0.2), u0_band, h_mol, jac=lambda t, u: Lap_mol)
sol_b2_mol = ode.bdf(lambda t, u: Lap_mol @ u, (0.0, 0.2), u0_band, h_mol, order=2, jac=lambda t, u: Lap_mol)


def count_extrema(profile: np.ndarray) -> int:
    padded = np.r_[0.0, profile, 0.0]
    slopes = np.diff(padded)
    return int(np.sum(np.abs(np.diff(np.sign(slopes)))) // 2)


ext_tz = [count_extrema(u) for u in sol_tz_mol["y"][1:6]]
ext_b2 = [count_extrema(u) for u in sol_b2_mol["y"][1:6]]
min_tz = float(sol_tz_mol["y"][1:6].min())
min_b2 = float(sol_b2_mol["y"][1:6].min())

z_min_mol = h_mol * float(np.linalg.eigvalsh(Lap_mol).min())
R_trap_fast = (1.0 + 0.5 * z_min_mol) / (1.0 - 0.5 * z_min_mol)

assert max(ext_tz) >= 5 and min_tz < -0.15  # Trapezoidal rings with negative undershoots
assert ext_b2[-1] == 1 and min_b2 >= -1e-12  # BDF2 relaxes to unimodal and stays strictly non-negative

table(
    [
        ("Trapezoidal (Crank-Nicolson)", str(ext_tz), min_tz, abs(R_trap_fast)),
        ("BDF2 (stiffly decaying)", str(ext_b2), min_b2, float(np.sqrt((1.0 / 3.0) / (1.0 - (2.0 / 3.0) * z_min_mol)))),
    ],
    ["MOL integrator (h=0.02)", "Extrema count (steps 1..5)", "Min nodal u (steps 1..5)", "Fastest-mode |amp factor|"],
    fmt="%.4f",
)

# %%
fig, axes = figure(1, 2)

# Panel (a): Exercise 1 Van der Pol relaxation waveform and adaptive BDF step clustering
axes[0].plot(dp_vdp["t"], dp_vdp["y"][:, 0], "-", color=COLORS["cobalt"], lw=1.35, label="Relaxation state $y_1(t)$")
axes[0].plot(
    bdf_adapt.t,
    np.full_like(bdf_adapt.t, -2.42),
    "|",
    color=COLORS["crimson"],
    ms=7.0,
    mew=0.65,
    label=f"Adaptive BDF steps ({n_bdf_ad})",
)
axes[0].plot(bdf_fixed["t"][::40], bdf_fixed["y"][::40, 0], ":", color=COLORS["muted"], lw=1.2, label="Fixed BDF2 ($h = 0.02$ s)")
axes[0].set_xlim(0.0, T_vdp)
axes[0].set_ylim(-2.80, 3.65)
axes[0].set_xlabel("Time $t$ (s)")
axes[0].set_ylabel("Oscillator state $y_1(t)$ (-)")
axes[0].legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.92, edgecolor=COLORS["muted"], fontsize=6.7)
panel_label(axes[0], "(a)", "Van der Pol ($\\mu = 100$) & BDF steps")

# Panel (b): Exercise 2 MOL temperature snapshot at t = 0.06 s (step 3) from discontinuous hot band
x_full_m = np.r_[0.0, x_mol, 1.0]
axes[1].plot(x_full_m, np.r_[0.0, u0_band, 0.0], ":", color=COLORS["muted"], lw=1.2, label="Initial hot band $u_0(x)$")
axes[1].plot(
    x_full_m,
    np.r_[0.0, sol_tz_mol["y"][3], 0.0],
    "o--",
    color=COLORS["crimson"],
    ms=2.8,
    lw=1.45,
    label="Trapezoidal ($t = 0.06$ s, rings)",
)
axes[1].plot(
    x_full_m,
    np.r_[0.0, sol_b2_mol["y"][3], 0.0],
    "-",
    color=COLORS["cobalt"],
    lw=1.75,
    label="BDF2 ($t = 0.06$ s, monotone)",
)
axes[1].axhline(0.0, color=COLORS["ink"], lw=0.7)
axes[1].set_xlim(0.0, 1.0)
axes[1].set_ylim(-0.26, 1.32)
axes[1].set_xlabel("Slab position $x$ (-)")
axes[1].set_ylabel("Temperature $u(x, t)$ (-)")
axes[1].legend(loc="upper right", fontsize=6.9)
panel_label(axes[1], "(b)", "Crank-Nicolson ringing vs BDF2")

show_figure(fig, "sol13_vanderpol_and_mol_ringing")

# %% [markdown]
# **Figure S13.1.** (a) Relaxation oscillations of the stiff Van der Pol oscillator at $\mu = 100$ solved by explicit adaptive `dopri45`, adaptive implicit `BDF`, and fixed-step `BDF2`. (b) Elimination of Crank–Nicolson spatial sawtooth ringing on step-initial heat data by stiffly decaying `BDF2`.
#
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - **Violation of thermodynamic positivity under Trapezoidal (`min u = -0.1993`):** Even though heat
#   diffusion satisfies a strict maximum/minimum principle ( $0 \le u(x, t) \le 1$ ), Trapezoidal
#   carries $5$ to $9$ spatial extrema and dips down to $-0.1993$ because $\lvert R_{\text{trap}}(-199.8) \rvert = 0.9802$.
#   `BDF2` damps the high-frequency Fourier tail by $0.0498$ per step, relaxing immediately to a
#   smooth, strictly non-negative bell curve with a single central maximum (`Extrema = 1`).
#
# ### How to Read the Verification Figure
#
# - **Panel (a) — Exercise 1 Van der Pol step density:** Crimson tick marks along the bottom spine
#   show where SciPy's variable-step `BDF` places its time steps: sparse ticks along the four gently
#   curving outer plateaus ( $1 < \lvert y_1 \rvert \le 2$ ) condense into four solid crimson bands
#   right beneath the vertical jump cliffs. Meanwhile, the dotted grey fixed-step `BDF2` curve
#   gradually lags behind the cobalt reference after each cliff jump.
# - **Panel (b) — Exercise 2 MOL spatial profile** ( $t = 0.06\text{ s}$ ): At the third macro-step,
#   the dashed crimson `Trapezoidal` profile still exhibits sharp ears at $x = 0.4, 0.6$ and negative
#   undershoots on both flanks, whereas the solid cobalt `BDF2` curve captures physical Gaussian-like
#   thermal smoothing cleanly.
#
# ---
#
# ## Exercise 3 — [Extend] Standalone Fixed-Step BDF2 Newton Solver on Robertson's Kinetics
#
# ### Problem Goal and Engineering Strategy
#
# We write a standalone fixed-step `BDF2` integrator in pure NumPy with zero calls to `engnumeric`,
# taking one backward-Euler Newton startup step followed by $3{,}999$ Newton-solved BDF2 steps of
# $h = 0.01\text{ s}$ up to $t = 40\text{ s}$ on Robertson's three-species stiff kinetics, and verify
# both exact linear mass conservation and agreement with SciPy's `Radau` reference.
#
# ### Step-by-Step Mathematical Derivation
#
# Because $\mathbf{c}^{\mathsf{T}}\mathbf{f}(\mathbf{y}) = (-0.04 y_1 + 10^4 y_2 y_3) + (0.04 y_1 - 10^4 y_2 y_3 - 3 \times 10^7 y_2^2) + (3 \times 10^7 y_2^2) \equiv 0$
# for $\mathbf{c} = [1, 1, 1]^{\mathsf{T}}$, taking the inner product of $\mathbf{c}$ with the BDF2
# residual $\mathbf{y} _ {n+1} - \frac{4}{3}\mathbf{y} _ n + \frac{1}{3}\mathbf{y} _ {n-1} - \frac{2}{3}h\mathbf{f}(\mathbf{y} _ {n+1}) = \mathbf{0}$
# yields:
#
# $$
# \mathbf{c}^{\mathsf{T}}\mathbf{y}_{n+1} = \frac{4}{3}\mathbf{c}^{\mathsf{T}}\mathbf{y}_n - \frac{1}{3}\mathbf{c}^{\mathsf{T}}\mathbf{y}_{n-1}
# $$
#
# Since backward Euler on step 1 gives $\mathbf{c}^{\mathsf{T}}\mathbf{y} _ 1 = \mathbf{c}^{\mathsf{T}}\mathbf{y} _ 0 = 1$,
# induction guarantees $\mathbf{c}^{\mathsf{T}}\mathbf{y} _ n = \frac{4}{3}(1) - \frac{1}{3}(1) = 1$
# identically at every converged Newton step.

# %%
def standalone_bdf2_robertson(h: float = 0.01, n_steps: int = 4000) -> np.ndarray:
    """Standalone pure-NumPy BDF2 solver with analytical Newton Jacobian on Robertson's kinetics."""
    f_rob = lambda y: np.array(
        [
            -0.04 * y[0] + 1.0e4 * y[1] * y[2],
            0.04 * y[0] - 1.0e4 * y[1] * y[2] - 3.0e7 * (y[1] ** 2),
            3.0e7 * (y[1] ** 2),
        ]
    )
    j_rob = lambda y: np.array(
        [
            [-0.04, 1.0e4 * y[2], 1.0e4 * y[1]],
            [0.04, -1.0e4 * y[2] - 6.0e7 * y[1], -1.0e4 * y[1]],
            [0.0, 6.0e7 * y[1], 0.0],
        ]
    )
    I3 = np.eye(3)
    ys = np.empty((n_steps + 1, 3), dtype=float)
    ys[0] = [1.0, 0.0, 0.0]

    # Step 1: L-stable Backward Euler Newton solve
    y_cur = ys[0].copy()
    for _ in range(25):
        G = y_cur - ys[0] - h * f_rob(y_cur)
        dy = np.linalg.solve(I3 - h * j_rob(y_cur), -G)
        y_cur = y_cur + dy
        if float(np.max(np.abs(dy))) < 1e-14:
            break
    ys[1] = y_cur

    # Steps 2..n_steps: BDF2 Newton solve y - (4/3) y_n + (1/3) y_{n-1} - (2/3) h f(y) = 0
    for k in range(1, n_steps):
        rhs_hist = (4.0 / 3.0) * ys[k] - (1.0 / 3.0) * ys[k - 1]
        y_cur = ys[k].copy()
        for _ in range(25):
            G = y_cur - rhs_hist - (2.0 / 3.0) * h * f_rob(y_cur)
            dy = np.linalg.solve(I3 - (2.0 / 3.0) * h * j_rob(y_cur), -G)
            y_cur = y_cur + dy
            if float(np.max(np.abs(dy))) < 1e-14:
                break
        ys[k + 1] = y_cur
    return ys


ys_hand_rob = standalone_bdf2_robertson(0.01, 4000)
ref_radau_40 = sint.solve_ivp(
    lambda t, y: np.array([-0.04 * y[0] + 1e4 * y[1] * y[2], 0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1] ** 2, 3e7 * y[1] ** 2]),
    (0.0, 40.0),
    [1.0, 0.0, 0.0],
    method="Radau",
    rtol=1e-11,
    atol=1e-14,
).y[:, -1]

max_mass_err = float(np.max(np.abs(ys_hand_rob.sum(axis=1) - 1.0)))
max_radau_diff = float(np.max(np.abs(ys_hand_rob[-1] - ref_radau_40)))

assert max_mass_err < 1e-12
assert max_radau_diff < 1e-4

table(
    [(f"Species y_{j+1}(40 s)", ys_hand_rob[-1, j], ref_radau_40[j], abs(ys_hand_rob[-1, j] - ref_radau_40[j])) for j in range(3)],
    ["Observable", "Standalone BDF2 (h=0.01)", "SciPy Radau reference", "Absolute discrepancy"],
    fmt="%.7g",
)
print(f"\nMax linear mass-balance error across all 4000 steps: {max_mass_err:.2e}")

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - **Eight-digit accuracy across a nine-decade rate-constant span:** Our 35-line pure-NumPy BDF2
#   Newton loop integrates smoothly right across the sub-millisecond $y_2$ boundary layer at $t = 0$
#   and tracks the slow $40\text{ s}$ conversion within $1.04 \times 10^{-8}$ of SciPy's adaptive
#   fifth-order `Radau` solver while holding $y_1 + y_2 + y_3 = 1$ to $3.36 \times 10^{-13}$ at every
#   single step.
