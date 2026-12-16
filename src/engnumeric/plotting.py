"""Publication figure style shared across all notebooks, gallery scripts, and animations.

Follows the flagship visual design of ``engdoe``, ``engregress``, ``engbayesopt``, ``engstoch``,
``error-analysis``, and the Computational Rheology trilogy: boxed four-spine axes (1.0 pt), inward
major and minor ticks on all four sides, frameless legends, constrained layout, bold above-spine
``(a)``, ``(b)`` panel headers, at most two panels per row, and the 14-stop diverging palette
adapted from Josey, S. A. et al., Nature 636, 635-639 (2024),
https://doi.org/10.1038/s41586-024-08368-y.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap

JOSEY_RGB = (
    (128, 46, 128),   # 0  plum
    (89, 51, 115),    # 1  deep violet
    (77, 51, 153),    # 2  indigo
    (77, 102, 179),   # 3  cobalt blue
    (77, 153, 191),   # 4  cerulean
    (153, 204, 230),  # 5  sky blue
    (224, 236, 243),  # 6  pale ice
    (251, 229, 216),  # 7  pale peach
    (251, 204, 180),  # 8  soft apricot
    (245, 170, 137),  # 9  salmon peach
    (228, 128, 102),  # 10 warm coral
    (208, 85, 72),    # 11 vermilion
    (184, 37, 49),    # 12 crimson
    (153, 26, 38),    # 13 deep carmine
)

JOSEY_COLORS = tuple(f"#{r:02x}{g:02x}{b:02x}" for r, g, b in JOSEY_RGB)

JOSEY_CMAP = LinearSegmentedColormap.from_list(
    "josey2024",
    [(r / 255.0, g / 255.0, b / 255.0) for r, g, b in JOSEY_RGB],
    N=256,
)
if "josey2024" not in mpl.colormaps:
    mpl.colormaps.register(JOSEY_CMAP, name="josey2024")

COLORS = {
    "plum": JOSEY_COLORS[0],
    "violet": JOSEY_COLORS[1],
    "indigo": JOSEY_COLORS[2],
    "cobalt": JOSEY_COLORS[3],
    "cerulean": JOSEY_COLORS[4],
    "sky": JOSEY_COLORS[5],
    "ice": JOSEY_COLORS[6],
    "peach": JOSEY_COLORS[7],
    "apricot": JOSEY_COLORS[8],
    "salmon": JOSEY_COLORS[9],
    "coral": JOSEY_COLORS[10],
    "vermilion": JOSEY_COLORS[11],
    "crimson": JOSEY_COLORS[12],
    "carmine": JOSEY_COLORS[13],
    "ink": "#222222",
    "muted": "#666666",
}

LINE_CYCLE = (
    COLORS["cobalt"],
    COLORS["crimson"],
    COLORS["cerulean"],
    COLORS["coral"],
    COLORS["plum"],
    COLORS["carmine"],
    COLORS["indigo"],
    COLORS["vermilion"],
)

_ORDERED = {
    1: (COLORS["cobalt"],),
    2: (COLORS["cobalt"], COLORS["crimson"]),
    3: (COLORS["indigo"], COLORS["cerulean"], COLORS["crimson"]),
    4: (COLORS["indigo"], COLORS["cerulean"], COLORS["coral"], COLORS["carmine"]),
    5: (COLORS["plum"], COLORS["cobalt"], COLORS["cerulean"], COLORS["coral"], COLORS["carmine"]),
    6: (
        COLORS["plum"],
        COLORS["indigo"],
        COLORS["cerulean"],
        COLORS["salmon"],
        COLORS["vermilion"],
        COLORS["carmine"],
    ),
}

__all__ = [
    "COLORS",
    "JOSEY_CMAP",
    "JOSEY_COLORS",
    "JOSEY_RGB",
    "LINE_CYCLE",
    "figure",
    "palette",
    "panel_label",
    "set_plot_style",
    "slope_triangle",
    "use_style",
]


def palette(n: int) -> list[str]:
    """Return ``n`` high-contrast hex colors ordered cool-to-warm along the Josey 2024 colormap."""
    if n < 1:
        raise ValueError("n must be at least 1.")
    if n in _ORDERED:
        return list(_ORDERED[n])
    n_cool = n // 2
    n_warm = n - n_cool
    ts = np.concatenate([np.linspace(0.0, 0.35, n_cool), np.linspace(0.74, 1.0, n_warm)])
    return [mpl.colors.to_hex(JOSEY_CMAP(float(t))) for t in ts]


def use_style() -> None:
    """Configure Matplotlib with boxed axes, inward 4-side ticks, constrained layout, and Josey 2024 colors."""
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "figure.constrained_layout.use": True,
            "figure.constrained_layout.w_pad": 0.08,
            "figure.constrained_layout.h_pad": 0.08,
            "figure.constrained_layout.wspace": 0.04,
            "axes.prop_cycle": cycler(color=LINE_CYCLE),
            "image.cmap": "josey2024",
            "axes.grid": False,
            "font.size": 9.5,
            "axes.labelsize": 10,
            "axes.titlesize": 9.8,
            "axes.titlepad": 5.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.2,
            "legend.frameon": False,
            "legend.borderaxespad": 0.60,
            "legend.handlelength": 1.8,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.spines.left": True,
            "axes.spines.bottom": True,
            "axes.linewidth": 1.0,
            "lines.linewidth": 1.65,
            "lines.markersize": 5,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.major.size": 4,
            "ytick.major.size": 4,
            "xtick.minor.size": 2,
            "ytick.minor.size": 2,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "mathtext.fontset": "dejavusans",
        }
    )


set_plot_style = use_style


def panel_label(
    ax,
    text: str,
    title: str | None = None,
    x: float | None = None,
    y: float | None = None,
    *,
    inside: bool = False,
    **kw,
) -> None:
    """Place a bold panel label ``'(a)'`` (optionally with a concise title) above the top-left spine."""
    if inside:
        ha = kw.pop("ha", "left")
        va = kw.pop("va", "top")
        fontweight = kw.pop("fontweight", "bold")
        px = 0.03 if x is None else x
        py = 0.95 if y is None else y
        ax.text(px, py, text, transform=ax.transAxes, ha=ha, va=va, fontweight=fontweight, **kw)
        return
    for unused in ("ha", "va", "fontweight"):
        kw.pop(unused, None)
    header = f"{text}  {title}" if title else text
    ax.set_title(header, loc="left", pad=5.5, fontsize=9.8, fontweight="bold", color=COLORS["ink"], **kw)


def slope_triangle(
    ax,
    x0: float,
    y0: float,
    slope: float,
    width_decades: float = 0.45,
    label: str | None = None,
    above: bool = False,
    color: str = "#555555",
) -> None:
    """Draw a compact power-law slope triangle on log-log axes anchored at ``(x0, y0)``."""
    if x0 <= 0 or y0 <= 0 or width_decades <= 0:
        raise ValueError("Require x0 > 0, y0 > 0, and width_decades > 0 for log-log slope_triangle.")
    x1 = x0 * (10.0**width_decades)
    y1 = y0 * (10.0 ** (slope * width_decades))
    tx = float(np.sqrt(x0 * x1))
    if above:
        if slope >= 0.0:
            xs = [x0, x0, x1, x0]
            ys = [y0, y1, y1, y0]
            y_leg = y1
        else:
            xs = [x0, x1, x1, x0]
            ys = [y0, y0, y1, y0]
            y_leg = y0
        dy_pt, va = 4.0, "bottom"
    else:
        if slope >= 0.0:
            xs = [x0, x1, x1, x0]
            ys = [y0, y0, y1, y0]
            y_leg = y0
        else:
            xs = [x0, x0, x1, x0]
            ys = [y0, y1, y1, y0]
            y_leg = y1
        dy_pt, va = -4.0, "top"
    ax.plot(xs, ys, "-", color=color, lw=1.05, zorder=3)
    if label is not None:
        ax.annotate(
            label,
            xy=(tx, y_leg),
            xytext=(0.0, dy_pt),
            textcoords="offset points",
            color=color,
            fontsize=8.3,
            ha="center",
            va=va,
        )


def figure(nrows: int = 1, ncols: int = 1, width: float | None = None, height: float | None = None, **kw):
    """Return ``(fig, axes)`` in the book's standard publication size (at most 2 panels per row)."""
    if ncols > 2:
        raise ValueError("Never place more than two panels in a single row.")
    if width is None:
        width = 7.6 if ncols == 2 else 5.2
    if height is None:
        height = 3.3 * nrows
    return plt.subplots(nrows, ncols, figsize=(width, height), **kw)
