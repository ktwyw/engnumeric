"""Render the 24-tile visual Atlas of Numerical Methods (docs/images/methods_atlas.png) from engnumeric.datasets.METHODS_ATLAS.

Each tile displays its number (01-24), method name, chapter where it is derived and verified, and the
engnumeric function implementing it, colour-coded by the six parts of the book.

Run from the repository root:
    python tools/make_readme_map.py
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from engnumeric.datasets import METHODS_ATLAS  # noqa: E402
from engnumeric.plotting import COLORS, use_style  # noqa: E402

PARTS = {
    "I": ("Floating-Point & Roots", COLORS["indigo"]),
    "II": ("Linear & Spectral Algebra", COLORS["cobalt"]),
    "III": ("Approximation, LS & FFT", COLORS["cerulean"]),
    "IV": ("AD, Quadrature & Optimisation", COLORS["plum"]),
    "V": ("IVP, Stiff & Spectral ODEs", COLORS["vermilion"]),
    "VI": ("PDEs & Finite Elements", COLORS["crimson"]),
}

N_COLS, TILE_W, TILE_H, GAP = 4, 3.15, 1.20, 0.15


def make_map() -> Path:
    use_style()
    n_rows = -(-len(METHODS_ATLAS) // N_COLS)
    width = N_COLS * TILE_W + (N_COLS - 1) * GAP
    height = n_rows * TILE_H + (n_rows - 1) * GAP
    fig = plt.figure(figsize=(width, height + 0.72), layout="none")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(-0.08, width + 0.08)
    ax.set_ylim(-0.68, height + 0.08)
    ax.axis("off")

    for k, item in enumerate(METHODS_ATLAS):
        row, col = divmod(k, N_COLS)
        x0 = col * (TILE_W + GAP)
        y0 = height - (row + 1) * TILE_H - row * GAP
        colour = PARTS[item["part"]][1]
        ax.add_patch(
            FancyBboxPatch(
                (x0, y0),
                TILE_W,
                TILE_H,
                boxstyle="round,pad=0,rounding_size=0.07",
                facecolor=colour,
                alpha=0.09,
                edgecolor="none",
            )
        )
        ax.add_patch(
            FancyBboxPatch(
                (x0, y0),
                TILE_W,
                TILE_H,
                boxstyle="round,pad=0,rounding_size=0.07",
                facecolor="none",
                edgecolor=colour,
                linewidth=1.1,
            )
        )
        ax.add_patch(
            Rectangle((x0 + 0.025, y0 + 0.10), 0.07, TILE_H - 0.20, facecolor=colour, edgecolor="none")
        )
        ax.text(
            x0 + 0.18,
            y0 + TILE_H - 0.16,
            f"{item['id']:02d}",
            fontsize=15.5,
            fontweight="bold",
            color=colour,
            va="top",
            ha="left",
        )
        ax.text(
            x0 + 0.68,
            y0 + TILE_H - 0.16,
            "\n".join(textwrap.wrap(item["name"], 26)),
            fontsize=9.3,
            color=COLORS["ink"],
            va="top",
            ha="left",
            linespacing=1.24,
        )
        ax.text(
            x0 + 0.18,
            y0 + 0.13,
            f"Ch {int(item['chapter']):02d}",
            fontsize=7.7,
            color=colour,
            va="bottom",
            ha="left",
            fontweight="bold",
        )
        fn_label = item["module_fn"] + "()"
        ax.text(
            x0 + TILE_W - 0.11,
            y0 + 0.13,
            fn_label,
            fontsize=6.9 if len(fn_label) <= 28 else 6.1,
            color="#4A5568",
            va="bottom",
            ha="right",
            family="monospace",
        )

    # Two-row legend across the bottom so labels have generous breathing room
    part_items = list(PARTS.items())
    for row_idx, subset in enumerate((part_items[:3], part_items[3:])):
        y_leg = -0.22 - row_idx * 0.27
        for col_idx, (part_code, (part_name, colour)) in enumerate(subset):
            x_leg = col_idx * 4.45 + 0.10
            ax.add_patch(Rectangle((x_leg, y_leg - 0.07), 0.22, 0.15, facecolor=colour, edgecolor="none"))
            ax.text(
                x_leg + 0.30,
                y_leg,
                f"Part {part_code} · {part_name}",
                fontsize=8.5,
                color=COLORS["ink"],
                va="center",
                ha="left",
            )

    out = ROOT / "docs" / "images" / "methods_atlas.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)
    return out


if __name__ == "__main__":
    out_path = make_map()
    print(f"wrote {out_path.relative_to(ROOT).as_posix()}")
