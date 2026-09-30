"""README images: the hero animation and the gallery, all computed with engnumeric.
Run: python tools/make_images.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from engnumeric import approx, eigen, iterative, ode, pde, quadrature  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


# ---------------------------------------------------------------- hero: FTCS just past r = 1/2 vs Crank-Nicolson
def hero():
    nx, kappa, L = 40, 1.0, 1.0
    dx = L / nx
    x = np.linspace(0, L, nx + 1)
    u0 = np.exp(-(((x - 0.5) / 0.12) ** 2)) + 1e-6 * np.random.default_rng(1).normal(
        size=x.size
    )  # smooth data + tiny noise
    u0[0] = u0[-1] = 0.0
    r = 0.52
    dt = r * dx**2 / kappa
    frames = 48
    per = 5
    ftcs, cn = [u0.copy()], [u0.copy()]
    for _ in range(frames):
        ftcs.append(pde.heat_1d(ftcs[-1], kappa, L, per * dt, nx, per, theta=0.0)["u"])
        cn.append(pde.heat_1d(cn[-1], kappa, L, per * dt, nx, per, theta=0.5)["u"])
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True, dpi=80)
    lines = []
    for ax, title in zip(axes, (f"explicit FTCS, r = {r} (limit 0.5)", f"Crank-Nicolson, r = {r}")):
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.6, 1.2)
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.plot(x, u0, color="0.8", lw=1)
        (ln,) = ax.plot(x, u0, "o-", ms=3, lw=1.5)
        lines.append(ln)
    axes[0].set_ylabel("temperature")
    stamp = fig.text(0.5, 0.01, "", ha="center", fontsize=9)

    def update(k):
        lines[0].set_ydata(np.clip(ftcs[k], -0.6, 1.2))
        lines[1].set_ydata(cn[k])
        stamp.set_text(
            f"step {k * per}   |g| at the highest mode: FTCS {abs(1 - 4 * r):.2f}, Crank-Nicolson {abs((1 - 2 * r) / (1 + 2 * r)):.2f}"
        )
        return lines + [stamp]

    fig.tight_layout(rect=(0, 0.05, 1, 1))
    FuncAnimation(fig, update, frames=frames + 1, blit=True).save(OUT / "hero.gif", writer=PillowWriter(fps=10))
    plt.close(fig)


def newton_basins():
    xs = np.linspace(-1.6, 1.6, 500)
    Z = xs[None, :] + 1j * xs[:, None]
    roots = np.exp(2j * np.pi * np.arange(3) / 3)
    W, its = Z.copy(), np.zeros(Z.shape)
    for _ in range(40):
        with np.errstate(all="ignore"):
            Wn = W - (W**3 - 1) / (3 * W**2)
        its += np.abs(Wn - W) > 1e-8
        W = Wn
    basin = np.argmin(np.abs(W[..., None] - roots), axis=-1)
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.imshow(
        basin + 0.25 * np.log1p(its) / np.log1p(its.max()),
        extent=(-1.6, 1.6, -1.6, 1.6),
        origin="lower",
        cmap="viridis",
    )
    ax.set_title("Newton's basins for z³ = 1")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(OUT / "newton_basins.png")
    plt.close(fig)


def runge():
    f = lambda t: 1 / (1 + 25 * t**2)  # noqa: E731
    tt = np.linspace(-1, 1, 1000)
    fig, ax = plt.subplots(figsize=(5, 3.4))
    xe, xc = np.linspace(-1, 1, 15), approx.chebyshev_points(15)
    ax.plot(tt, f(tt), "k", lw=2, label="1/(1 + 25x²)")
    ax.plot(tt, approx.barycentric(xe, f(xe))(tt), label="15 equispaced points")
    ax.plot(tt, approx.barycentric(xc, f(xc))(tt), label="15 Chebyshev points")
    ax.set_ylim(-1, 2)
    ax.legend(fontsize=8)
    ax.set_title("Runge's phenomenon")
    fig.tight_layout()
    fig.savefig(OUT / "runge.png")
    plt.close(fig)


def convergence_orders():
    g = lambda x: np.exp(x) * np.cos(x)  # noqa: E731
    exact = (np.exp(np.pi / 2) - 1) / 2
    ns = np.array([2, 4, 8, 16, 32, 64, 128])
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for rule, lab in (("trapezoid", "trapezoid (h²)"), ("simpson", "Simpson (h⁴)")):
        ax.loglog(ns, [abs(quadrature.composite(g, 0, np.pi / 2, n, rule) - exact) for n in ns], "o-", label=lab)
    ax.loglog(
        ns[:4],
        [max(abs(quadrature.gauss_legendre(g, 0, np.pi / 2, n) - exact), 1e-17) for n in ns[:4]],
        "s-",
        label="Gauss-Legendre (spectral)",
    )
    ax.set_xlabel("points")
    ax.set_ylabel("error")
    ax.legend(fontsize=8)
    ax.set_title("orders of convergence")
    fig.tight_layout()
    fig.savefig(OUT / "convergence_orders.png")
    plt.close(fig)


def stability_regions():
    X, Y = np.meshgrid(np.linspace(-5, 2, 400), np.linspace(-3.5, 3.5, 400))
    Z = X + 1j * Y
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for i, name in enumerate(("euler", "heun", "rk3", "rk4")):
        R = np.abs(ode.stability_function(ode.TABLEAUX[name], Z))
        ax.contourf(X, Y, R <= 1, levels=[0.5, 1.5], colors=[f"C{i}"], alpha=0.25)
        ax.contour(X, Y, R, [1.0], colors=[f"C{i}"])
        ax.plot([], [], color=f"C{i}", label=name)
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_aspect("equal")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("stability regions of explicit RK")
    fig.tight_layout()
    fig.savefig(OUT / "stability_regions.png")
    plt.close(fig)


def svd_low_rank():
    x, y = np.linspace(0, 1, 90), np.linspace(0, 1, 120)
    X, Y = np.meshgrid(x, y, indexing="ij")
    F = 1 / (1 + 10 * ((X - 0.5) ** 2 + (Y - 0.4) ** 2)) + np.exp(
        -((X - 0.3) ** 2 + (Y - 0.7) ** 2 + 1.4 * (X - 0.3) * (Y - 0.7)) / 0.02
    )
    s = eigen.svd(F)[1]
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.8))
    for ax, k in zip(axes[:3], (1, 4, 12)):
        ax.imshow(eigen.low_rank(F, k).T, origin="lower", cmap="magma")
        ax.set_title(f"rank {k}")
        ax.axis("off")
    axes[3].semilogy(s[:30], "o", ms=3)
    axes[3].set_title("singular values")
    fig.tight_layout()
    fig.savefig(OUT / "svd_low_rank.png")
    plt.close(fig)


def multigrid():
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    m = 63
    h = 1 / (m + 1)
    g = np.arange(1, m + 1) * h
    X, Y = np.meshgrid(g, g, indexing="ij")
    q = np.where((np.abs(X - 0.3) < 0.1) & (np.abs(Y - 0.6) < 0.1), 1.0, 0.0) + np.where(
        (np.abs(X - 0.7) < 0.08) & (np.abs(Y - 0.3) < 0.08), 1.6, 0.0
    )
    r = iterative.multigrid(q, h, tol=1e-10)
    axes[0].contourf(X, Y, r.x, 30, cmap="inferno")
    axes[0].set_aspect("equal")
    axes[0].set_title("heated plate (Poisson)")
    axes[0].axis("off")
    for mm in (15, 31, 63, 127):
        res = iterative.multigrid(np.ones((mm, mm)), 1 / (mm + 1), tol=1e-10)
        axes[1].semilogy(res.residuals, "o-", ms=3, label=f"{mm * mm} unknowns")
    axes[1].set_xlabel("V-cycle")
    axes[1].set_ylabel("relative residual")
    axes[1].legend(fontsize=8)
    axes[1].set_title("multigrid: grid-independent rate")
    fig.tight_layout()
    fig.savefig(OUT / "multigrid.png")
    plt.close(fig)


if __name__ == "__main__":
    hero()
    newton_basins()
    runge()
    convergence_orders()
    stability_regions()
    svd_low_rank()
    multigrid()
    for p_ in sorted(OUT.iterdir()):
        print(f"{p_.name:<24} {p_.stat().st_size / 1024:7.1f} kB")
