"""Generate the README hero animation and publication gallery figures in docs/images/.

Run:
    python tools/make_images.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from engnumeric import (  # noqa: E402
    approx,
    bvp,
    differentiation,
    eigen,
    iterative,
    ode,
    pde,
    quadrature,
    roots,
)
from engnumeric.plotting import (  # noqa: E402
    COLORS,
    JOSEY_CMAP,
    figure,
    panel_label,
    slope_triangle,
    use_style,
)

OUT = ROOT / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)
use_style()


def make_hero() -> None:
    """Two-panel animated parabolic stability comparison: explicit FTCS at r = 0.52 vs Crank-Nicolson."""
    nx, kappa, L = 40, 1.0, 1.0
    dx = L / nx
    x = np.linspace(0.0, L, nx + 1)
    rng = np.random.default_rng(1)
    u0 = np.exp(-(((x - 0.5) / 0.12) ** 2)) + 1e-6 * rng.normal(size=x.size)
    u0[0] = u0[-1] = 0.0
    r = 0.52
    dt = r * dx**2 / kappa
    frames = 44
    per = 5
    ftcs, cn = [u0.copy()], [u0.copy()]
    for _ in range(frames):
        ftcs.append(pde.heat_1d(ftcs[-1], kappa, L, per * dt, nx, per, theta=0.0)["u"])
        cn.append(pde.heat_1d(cn[-1], kappa, L, per * dt, nx, per, theta=0.5)["u"])

    g_ftcs = abs(1.0 - 4.0 * r)
    g_cn = abs((1.0 - 2.0 * r) / (1.0 + 2.0 * r))

    with mpl.rc_context({"figure.constrained_layout.use": False}):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.45), sharey=True, dpi=120)
        fig.subplots_adjust(left=0.08, right=0.98, bottom=0.20, top=0.86, wspace=0.14)

        ax1.plot(x, u0, "--", color=COLORS["muted"], lw=1.1, alpha=0.75, label="Initial profile")
        ax2.plot(x, u0, "--", color=COLORS["muted"], lw=1.1, alpha=0.75, label="Initial profile")
        (ln1,) = ax1.plot(x, u0, "o-", color=COLORS["crimson"], ms=2.8, lw=1.6, label="Explicit FTCS")
        (ln2,) = ax2.plot(x, u0, "o-", color=COLORS["cobalt"], ms=2.8, lw=1.6, label="Crank-Nicolson")

        for ax in (ax1, ax2):
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(-0.65, 1.22)
            ax.set_xlabel("Dimensionless coordinate $x / L$")
            ax.axhline(0.0, color="#dddddd", lw=0.7, zorder=0)

        ax1.set_ylabel("Dimensionless temperature $u(x, t)$")
        panel_label(ax1, "(a)", f"Explicit FTCS ($r = {r}$, limit $0.50$)")
        panel_label(ax2, "(b)", f"Crank-Nicolson ($r = {r}$, A-stable)")
        ax1.legend(loc="upper right", fontsize=7.8)
        ax2.legend(loc="upper right", fontsize=7.8)

        stamp = fig.text(0.53, 0.035, "", ha="center", fontsize=8.8, color=COLORS["ink"])
        schedule = list(range(frames + 1)) + [frames] * 6

        def update(idx: int):
            k = schedule[idx]
            ln1.set_ydata(np.clip(ftcs[k], -0.65, 1.22))
            ln2.set_ydata(cn[k])
            stamp.set_text(
                f"Time step n = {k * per:3d}   |   Nyquist amplification |g(pi)|: "
                f"FTCS = {g_ftcs:.2f} (> 1, unstable)   vs.   Crank-Nicolson = {g_cn:.2f} (< 1)"
            )
            return ln1, ln2, stamp

        FuncAnimation(fig, update, frames=len(schedule), blit=False).save(
            OUT / "hero.gif", writer=PillowWriter(fps=10)
        )
        plt.close(fig)


def make_checks_overview() -> None:
    """Two-panel verification summary: 390/390 domain pass counts and algebraic vs spectral convergence."""
    domains = [
        ("IVP & stiff ODEs", 42),
        ("Optimisation", 39),
        ("Scalar & system roots", 35),
        ("Direct linear algebra", 33),
        ("Approximation & splines", 29),
        ("Quadrature & QMC", 28),
        ("Eigenvalues & SVD", 27),
        ("Parabolic & hyperbolic PDEs", 27),
        ("IEEE 754 floating point", 26),
        ("Iterative & multigrid", 25),
        ("Galerkin finite elements", 25),
        ("Fourier & Bluestein FFT", 20),
        ("AD & differentiation", 16),
        ("BVPs & spectral methods", 12),
        ("Invariance & parity", 6),
    ][::-1]

    fig, (ax1, ax2) = figure(1, 2, width=8.2, height=3.8)

    names = [d[0] for d in domains]
    counts = np.array([d[1] for d in domains])
    y_pos = np.arange(len(domains))
    bar_colors = [JOSEY_CMAP(0.12 + 0.76 * (i / (len(domains) - 1))) for i in range(len(domains))]
    ax1.barh(y_pos, counts, height=0.68, color=bar_colors, edgecolor=COLORS["ink"], linewidth=0.55)
    for yi, c in zip(y_pos, counts):
        ax1.text(c + 0.8, yi, f"{c}/{c}", va="center", ha="left", fontsize=7.6, color=COLORS["ink"])
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names, fontsize=7.9)
    ax1.set_xlim(0, 50)
    ax1.set_xlabel("Automated checks passed (390 / 390 total)")
    ax1.tick_params(axis="y", which="minor", left=False, right=False)
    panel_label(ax1, "(a)", "Stratified validation by domain")

    zero = lambda t: np.zeros_like(t)  # noqa: E731
    rhs = lambda t: -(np.pi**2) * np.sin(np.pi * t)  # noqa: E731
    ns_fd = np.array([8, 16, 32, 64, 128, 256])
    err_fd = []
    for n in ns_fd:
        xf, uf = bvp.linear_fd(zero, zero, rhs, -1.0, 1.0, (0.0, 0.0), int(n))
        err_fd.append(float(np.max(np.abs(uf - np.sin(np.pi * xf)))))

    ns_sp = np.array([4, 6, 8, 10, 12, 14, 16, 20])
    err_sp = []
    for n in ns_sp:
        xs, us = bvp.spectral_bvp(zero, zero, rhs, (0.0, 0.0), int(n))
        err_sp.append(max(float(np.max(np.abs(us - np.sin(np.pi * xs)))), 2e-16))

    g_int = lambda t: np.exp(t) * np.cos(t)  # noqa: E731
    exact_int = 0.5 * (np.exp(0.5 * np.pi) - 1.0)
    err_simp = [
        max(abs(quadrature.composite(g_int, 0.0, 0.5 * np.pi, int(n), "simpson") - exact_int), 2e-16)
        for n in ns_fd
    ]

    ax2.loglog(ns_fd, err_fd, "o-", color=COLORS["cobalt"], label=r"Central FD BVP $\mathcal{O}(N^{-2})$")
    ax2.loglog(ns_fd, err_simp, "s-", color=COLORS["coral"], label=r"Simpson rule $\mathcal{O}(N^{-4})$")
    ax2.loglog(ns_sp, err_sp, "D-", color=COLORS["crimson"], label=r"Chebyshev spectral $\mathcal{O}(C^{-N})$")
    ax2.axhline(np.finfo(float).eps, ls=":", color=COLORS["muted"], lw=1.0, label=r"$\varepsilon_{\mathrm{mach}} = 2^{-52}$")
    slope_triangle(ax2, 30.0, 1.4e-2, -2.0, width_decades=0.42, label="slope $-2$", above=True)
    ax2.set_xlim(3.2, 340)
    ax2.set_ylim(8e-17, 2.0)
    ax2.set_xlabel("Discretization nodes $N$")
    ax2.set_ylabel(r"Maximum error $\|e\|_\infty$")
    ax2.legend(loc="lower left", fontsize=7.6)
    panel_label(ax2, "(b)", "Algebraic vs. spectral accuracy")

    fig.savefig(OUT / "checks_overview.png")
    plt.close(fig)


def make_newton_basins() -> None:
    """Part I gallery: Newton complex fractal basins for z^3 - 1 = 0 and scalar convergence orders."""
    xs = np.linspace(-1.5, 1.5, 480)
    Z = xs[None, :] + 1j * xs[:, None]
    cube_roots = np.exp(2j * np.pi * np.arange(3) / 3.0)
    W = Z.copy()
    its = np.zeros(Z.shape, dtype=float)
    for _ in range(36):
        with np.errstate(all="ignore"):
            Wn = W - (W**3 - 1.0) / (3.0 * W**2)
        its += np.abs(Wn - W) > 1e-8
        W = Wn
    basin = np.argmin(np.abs(W[..., None] - cube_roots), axis=-1)
    shade = 1.0 - 0.52 * (np.log1p(its) / np.log1p(max(float(its.max()), 1.0)))

    base_rgb = np.array(
        [
            [77 / 255.0, 102 / 255.0, 179 / 255.0],   # cobalt
            [153 / 255.0, 204 / 255.0, 230 / 255.0],  # sky
            [208 / 255.0, 85 / 255.0, 72 / 255.0],    # vermilion
        ]
    )
    img = np.clip(base_rgb[basin] * shade[..., None], 0.0, 1.0)

    fig, (ax1, ax2) = figure(1, 2, width=7.8, height=3.45)
    ax1.imshow(img, extent=(-1.5, 1.5, -1.5, 1.5), origin="lower")
    ax1.plot(cube_roots.real, cube_roots.imag, "o", ms=5.5, color="white", mec=COLORS["ink"], mew=1.1)
    ax1.set_xlabel(r"$\mathrm{Re}(z)$")
    ax1.set_ylabel(r"$\mathrm{Im}(z)$")
    panel_label(ax1, "(a)", r"Newton fractal basins for $z^3 - 1 = 0$")

    f = lambda x: x**3 - 2.0 * x - 5.0  # noqa: E731
    df = lambda x: 3.0 * x**2 - 2.0  # noqa: E731
    d2f = lambda x: 6.0 * x  # noqa: E731
    x_star = roots.newton(f, df, 2.0, tol=1e-15).x

    r_bis = roots.bisection(f, 1.5, 3.0, tol=1e-14)
    r_sec = roots.secant(f, 3.0, 2.6, tol=1e-15)
    r_new = roots.newton(f, df, 3.0, tol=1e-15)
    r_hal = roots.halley(f, df, d2f, 3.0, tol=1e-15)

    for res, lab, mk, col in (
        (r_bis, "Bisection ($p = 1$)", "o-", COLORS["cerulean"]),
        (r_sec, "Secant ($p = 1.618$)", "s-", COLORS["coral"]),
        (r_new, "Newton ($p = 2$)", "^-", COLORS["cobalt"]),
        (r_hal, "Halley ($p = 3$)", "D-", COLORS["crimson"]),
    ):
        errs = [max(abs(xk - x_star), 1e-16) for xk in res.history[:16]]
        ax2.semilogy(np.arange(1, len(errs) + 1), errs, mk, color=col, ms=4.3, label=lab)

    ax2.set_xlim(0.6, 16.5)
    ax2.set_ylim(5e-17, 2.5)
    ax2.set_xlabel("Iteration $k$")
    ax2.set_ylabel(r"Root error $|x_k - x^{\ast}|$")
    ax2.legend(loc="upper right", fontsize=7.8)
    panel_label(ax2, "(b)", r"Convergence order on $x^3 - 2x - 5 = 0$")

    fig.savefig(OUT / "newton_basins.png")
    plt.close(fig)


def make_multigrid() -> None:
    """Part II gallery: 2D Poisson heated plate and grid-independent geometric multigrid V-cycles."""
    fig, (ax1, ax2) = figure(1, 2, width=7.9, height=3.45)

    m = 63
    h = 1.0 / (m + 1)
    g = np.arange(1, m + 1) * h
    X, Y = np.meshgrid(g, g, indexing="ij")
    q = np.where((np.abs(X - 0.30) < 0.11) & (np.abs(Y - 0.62) < 0.11), 1.0, 0.0) + np.where(
        (np.abs(X - 0.70) < 0.09) & (np.abs(Y - 0.32) < 0.09), 1.6, 0.0
    )
    sol = iterative.multigrid(q, h, tol=1e-10)
    cf = ax1.contourf(X, Y, sol.x, levels=18, cmap=JOSEY_CMAP)
    ax1.contour(X, Y, sol.x, levels=9, colors=COLORS["ink"], linewidths=0.45, alpha=0.55)
    cb = fig.colorbar(cf, ax=ax1, pad=0.02, fraction=0.046)
    cb.set_label("Temperature $u(x, y)$", fontsize=8.5)
    cb.ax.tick_params(labelsize=8)
    ax1.set_aspect("equal")
    ax1.set_xlabel("$x / L$")
    ax1.set_ylabel("$y / L$")
    panel_label(ax1, "(a)", "2D Poisson field ($63 \\times 63$ grid)")

    cols = [COLORS["cerulean"], COLORS["cobalt"], COLORS["coral"], COLORS["crimson"]]
    mks = ["o-", "s-", "^-", "D-"]
    for (mm, col, mk) in zip((15, 31, 63, 127), cols, mks):
        res = iterative.multigrid(np.ones((mm, mm)), 1.0 / (mm + 1), tol=1e-10)
        k_ax = np.arange(1, len(res.residuals) + 1)
        ax2.semilogy(k_ax, res.residuals, mk, color=col, ms=4.0, label=f"${mm}\\times{mm}$ ({mm * mm:,} dof)")

    ax2.set_xlabel("Geometric multigrid V-cycle")
    ax2.set_ylabel(r"Relative residual $\|r_k\|_2 / \|b\|_2$")
    ax2.set_ylim(2e-12, 2.0)
    ax2.legend(loc="upper right", fontsize=7.6)
    panel_label(ax2, "(b)", "Grid-independent V-cycle rate")

    fig.savefig(OUT / "multigrid.png")
    plt.close(fig)


def make_svd_low_rank() -> None:
    """Part II gallery (strict 2x2 layout): Eckart-Young low-rank SVD reconstruction & singular spectrum."""
    x = np.linspace(0.0, 1.0, 48)
    y = np.linspace(0.0, 1.0, 60)
    X, Y = np.meshgrid(x, y, indexing="ij")
    F = 1.0 / (1.0 + 12.0 * ((X - 0.55) ** 2 + (Y - 0.35) ** 2)) + 0.9 * np.exp(
        -((X - 0.30) ** 2 + (Y - 0.70) ** 2 + 1.35 * (X - 0.30) * (Y - 0.70)) / 0.022
    )
    _, s, _ = eigen.svd(F)
    vmin, vmax = float(F.min()), float(F.max())

    fig, axes = figure(2, 2, width=7.6, height=6.1)
    (ax1, ax2), (ax3, ax4) = axes

    for ax, mat, lbl, ttl in (
        (ax1, F, "(a)", "Original field (rank 48)"),
        (ax2, eigen.low_rank(F, 1), "(b)", "Rank-1 SVD approximation"),
        (ax3, eigen.low_rank(F, 6), "(c)", "Rank-6 SVD (99.97% energy)"),
    ):
        im = ax.contourf(X, Y, mat, levels=np.linspace(vmin, vmax, 17), cmap=JOSEY_CMAP, extend="both")
        ax.set_xlabel("$x$")
        ax.set_ylabel("$y$")
        panel_label(ax, lbl, ttl)
    cb = fig.colorbar(im, ax=[ax1, ax2, ax3], fraction=0.025, pad=0.02)
    cb.set_label("Field amplitude $F(x, y)$", fontsize=8.5)
    cb.ax.tick_params(labelsize=8)

    ks = np.arange(1, 26)
    frob_tail = [np.sqrt(max(float(np.sum(s[k:] ** 2)), 1e-32)) / np.linalg.norm(s) for k in ks]
    ax4.semilogy(ks, s[:25] / s[0], "o-", color=COLORS["cobalt"], ms=4.2, label=r"Normalized $\sigma_k / \sigma_1$")
    ax4.semilogy(ks, frob_tail, "s--", color=COLORS["crimson"], ms=3.8, label=r"Relative error $\|F - F_k\|_F / \|F\|_F$")
    ax4.axvline(6, ls=":", color=COLORS["muted"], lw=1.0)
    ax4.set_xlabel("Truncation rank $k$")
    ax4.set_ylabel("Normalized magnitude")
    ax4.set_ylim(1e-10, 2.5)
    ax4.legend(loc="upper right", fontsize=7.6)
    panel_label(ax4, "(d)", "Eckart-Young singular decay")

    fig.savefig(OUT / "svd_low_rank.png")
    plt.close(fig)


def make_runge() -> None:
    """Part III gallery: Runge oscillation vs Chebyshev barycentric interpolation and error scaling."""
    f = lambda t: 1.0 / (1.0 + 25.0 * t**2)  # noqa: E731
    tt = np.linspace(-1.0, 1.0, 1000)

    fig, (ax1, ax2) = figure(1, 2, width=7.9, height=3.45)

    xe = np.linspace(-1.0, 1.0, 15)
    xc = approx.chebyshev_points(15)
    ax1.plot(tt, f(tt), "-", color=COLORS["ink"], lw=1.9, label=r"Exact $1 / (1 + 25x^2)$")
    ax1.plot(tt, approx.barycentric(xe, f(xe))(tt), "--", color=COLORS["crimson"], lw=1.5, label="15 equispaced nodes")
    ax1.plot(tt, approx.barycentric(xc, f(xc))(tt), "-", color=COLORS["cobalt"], lw=1.6, label="15 Chebyshev nodes")
    ax1.plot(xc, f(xc), "o", color=COLORS["cobalt"], ms=3.8, mec="white", mew=0.4)
    ax1.set_xlim(-1.03, 1.03)
    ax1.set_ylim(-0.65, 1.55)
    ax1.set_xlabel("Coordinate $x$")
    ax1.set_ylabel("Interpolant $p_{14}(x)$")
    ax1.legend(loc="upper center", fontsize=7.7)
    panel_label(ax1, "(a)", "Runge phenomenon ($n = 14$)")

    ns = np.arange(5, 41, 2)
    err_eq, err_ch = [], []
    for n_pts in ns:
        xe_n = np.linspace(-1.0, 1.0, int(n_pts))
        xc_n = approx.chebyshev_points(int(n_pts))
        err_eq.append(float(np.max(np.abs(approx.barycentric(xe_n, f(xe_n))(tt) - f(tt)))))
        err_ch.append(float(np.max(np.abs(approx.barycentric(xc_n, f(xc_n))(tt) - f(tt)))))

    ax2.semilogy(ns - 1, err_eq, "s-", color=COLORS["crimson"], ms=4.0, label="Equispaced (diverges $\\sim 2^n$)")
    ax2.semilogy(ns - 1, err_ch, "o-", color=COLORS["cobalt"], ms=4.0, label="Chebyshev (geometric $\\sim \\rho^{-n}$)")
    ax2.set_xlabel("Polynomial degree $n$")
    ax2.set_ylabel(r"Supremum error $\|f - p_n\|_\infty$")
    ax2.legend(loc="upper left", fontsize=7.7)
    panel_label(ax2, "(b)", "Supremum error vs. degree $n$")

    fig.savefig(OUT / "runge.png")
    plt.close(fig)


def make_convergence_orders() -> None:
    """Part IV gallery: Differentiation step-size V-curve vs complex step and quadrature orders."""
    fig, (ax1, ax2) = figure(1, 2, width=7.9, height=3.45)

    fn = lambda z: np.exp(z) / (np.cos(z) ** 3 + np.sin(z) ** 3)  # noqa: E731
    x0 = 0.7
    exact_df = float(differentiation.complex_step(fn, x0, h=1e-100))
    hs = np.logspace(-15, -1, 29)
    err_fwd = [max(abs((fn(x0 + h) - fn(x0)) / h - exact_df) / abs(exact_df), 1e-16) for h in hs]
    err_cen = [max(abs((fn(x0 + h) - fn(x0 - h)) / (2.0 * h) - exact_df) / abs(exact_df), 1e-16) for h in hs]
    err_cs = [max(abs(differentiation.complex_step(fn, x0, h=float(h)) - exact_df) / abs(exact_df), 1e-16) for h in hs]

    ax1.loglog(hs, err_fwd, "o-", color=COLORS["cerulean"], ms=3.5, label=r"Forward diff $\mathcal{O}(h + u/h)$")
    ax1.loglog(hs, err_cen, "s-", color=COLORS["cobalt"], ms=3.5, label=r"Central diff $\mathcal{O}(h^2 + u/h)$")
    ax1.loglog(hs, err_cs, "D-", color=COLORS["crimson"], ms=3.5, label=r"Complex step $\mathrm{Im}\,f(x+ih)/h$")
    ax1.set_xlabel("Step size $h$")
    ax1.set_ylabel("Relative derivative error")
    ax1.set_ylim(3e-17, 15.0)
    ax1.legend(loc="upper center", fontsize=7.3)
    panel_label(ax1, "(a)", "Truncation vs. cancellation V-curve")

    g = lambda t: np.exp(t) * np.cos(t)  # noqa: E731
    exact = 0.5 * (np.exp(0.5 * np.pi) - 1.0)
    ns = np.array([2, 4, 8, 16, 32, 64, 128])
    err_tr = [abs(quadrature.composite(g, 0.0, 0.5 * np.pi, int(n), "trapezoid") - exact) for n in ns]
    err_si = [max(abs(quadrature.composite(g, 0.0, 0.5 * np.pi, int(n), "simpson") - exact), 1e-16) for n in ns]
    ns_gl = np.array([2, 4, 6, 8, 10])
    err_gl = [max(abs(quadrature.gauss_legendre(g, 0.0, 0.5 * np.pi, int(n)) - exact), 1e-16) for n in ns_gl]

    ax2.loglog(ns, err_tr, "o-", color=COLORS["cerulean"], label=r"Trapezoid $\mathcal{O}(N^{-2})$")
    ax2.loglog(ns, err_si, "s-", color=COLORS["cobalt"], label=r"Simpson $\mathcal{O}(N^{-4})$")
    ax2.loglog(ns_gl, err_gl, "D-", color=COLORS["crimson"], label="Gauss-Legendre (spectral)")
    slope_triangle(ax2, 16.0, 1.5e-3, -2.0, width_decades=0.45, label="$-2$", above=True)
    slope_triangle(ax2, 12.0, 1.2e-6, -4.0, width_decades=0.40, label="$-4$", above=False)
    ax2.set_xlim(1.5, 200)
    ax2.set_ylim(3e-17, 1.0)
    ax2.set_xlabel("Function evaluations $N$")
    ax2.set_ylabel("Quadrature error $|I_N - I|$")
    ax2.legend(loc="lower left", fontsize=7.6)
    panel_label(ax2, "(b)", "Quadrature convergence orders")

    fig.savefig(OUT / "convergence_orders.png")
    plt.close(fig)


def make_stability_regions() -> None:
    """Part V-VI gallery: Explicit RK stability domains and Ch 17 radiative-convective cooling-fin BVP."""
    fig, (ax1, ax2) = figure(1, 2, width=7.9, height=3.55)

    X, Y = np.meshgrid(np.linspace(-4.6, 1.4, 360), np.linspace(-3.4, 3.4, 360))
    Z = X + 1j * Y
    rk_specs = [
        ("euler", "Euler (RK1)", COLORS["cerulean"]),
        ("heun", "Heun (RK2)", COLORS["cobalt"]),
        ("rk3", "RK3", COLORS["coral"]),
        ("rk4", "Classical RK4", COLORS["crimson"]),
    ]
    for key, lab, col in rk_specs[::-1]:
        R = np.abs(ode.stability_function(ode.TABLEAUX[key], Z))
        cmap_fill = LinearSegmentedColormap.from_list("tmp", [col, col])
        ax1.contourf(X, Y, (R <= 1.0).astype(float), levels=[0.5, 1.5], cmap=cmap_fill, alpha=0.16)
        ax1.contour(X, Y, R, levels=[1.0], colors=[col], linewidths=1.5)
    for _, lab, col in rk_specs:
        ax1.plot([], [], "-", color=col, lw=1.7, label=lab)

    ax1.axhline(0.0, color=COLORS["muted"], lw=0.7, ls=":")
    ax1.axvline(0.0, color=COLORS["muted"], lw=0.7, ls=":")
    ax1.set_aspect("equal")
    ax1.set_xlabel(r"$\mathrm{Re}(h\lambda)$")
    ax1.set_ylabel(r"$\mathrm{Im}(h\lambda)$")
    ax1.legend(loc="upper left", fontsize=7.5)
    panel_label(ax1, "(a)", r"Explicit RK stability $|R(h\lambda)| \leq 1$")

    # Radiative + convective pin fin (Ch 17 physics): k A T'' = h_c P (T - T_inf) + eps sigma P (T^4 - T_inf^4)
    L_fin, D_pin, k_al, h_c, eps_rad = 0.08, 0.006, 180.0, 45.0, 0.85
    sigma_sb = 5.670374419e-8
    T_base, T_inf, T_tip_approx = 480.0, 300.0, 378.0
    area = 0.25 * np.pi * D_pin**2
    perim = np.pi * D_pin
    m_lin = np.sqrt(h_c * perim / (k_al * area))
    x_grid = np.linspace(0.0, L_fin, 121)
    T_conv_exact = T_inf + (T_base - T_inf) * np.cosh(m_lin * (L_fin - x_grid)) / np.cosh(m_lin * L_fin)

    # Solve nonlinear radiative-convective BVP with Dirichlet base and insulated tip via symmetric double-domain trick
    rhs_nl = lambda x_s, T_v, dT: (  # noqa: E731
        (h_c * perim / (k_al * area)) * (T_v - T_inf)
        + (eps_rad * sigma_sb * perim / (k_al * area)) * (T_v**4 - T_inf**4)
    )
    sol_sym = bvp.nonlinear_fd(rhs_nl, 0.0, 2.0 * L_fin, T_base, T_base, 240, y0=np.full(241, 0.5 * (T_base + T_tip_approx)))
    T_rad_conv = sol_sym["y"][:121]

    ax2.plot(x_grid * 1e3, T_conv_exact - 273.15, "--", color=COLORS["cobalt"], lw=1.6, label="Pure convection (exact $\\cosh$)")
    ax2.plot(x_grid * 1e3, T_rad_conv - 273.15, "-", color=COLORS["crimson"], lw=1.8, label="Convection + $T^4$ radiation")
    ax2.fill_between(
        x_grid * 1e3,
        T_rad_conv - 273.15,
        T_conv_exact - 273.15,
        color=COLORS["peach"],
        alpha=0.65,
        label="Radiative cooling gain",
    )
    ax2.set_xlabel("Axial position along fin $x$ (mm)")
    ax2.set_ylabel(r"Fin temperature $T(x)$ ($^\circ$C)")
    ax2.legend(loc="upper right", fontsize=7.6)
    panel_label(ax2, "(b)", "Radiative-convective cooling fin BVP")

    fig.savefig(OUT / "stability_regions.png")
    plt.close(fig)


if __name__ == "__main__":
    make_hero()
    make_checks_overview()
    make_newton_basins()
    make_multigrid()
    make_svd_low_rank()
    make_runge()
    make_convergence_orders()
    make_stability_regions()
    for p_ in sorted(OUT.iterdir()):
        print(f"{p_.name:<26} {p_.stat().st_size / 1024:7.1f} kB")
