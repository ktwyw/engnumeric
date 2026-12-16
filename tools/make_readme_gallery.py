"""Extract one figure from each of the 18 executed chapter notebooks into docs/images/gallery_00.png .. gallery_17.png.

The figures are copied directly from the stored executed notebooks so the README gallery always
displays the exact visuals computed in Chapters 00-17.

Run from the repository root:
    python tools/make_readme_gallery.py
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images"

# Chapter index -> zero-based figure index in that chapter notebook
CHOICE = {
    0: 0,
    1: 1,
    2: 1,
    3: 1,
    4: 1,
    5: 1,
    6: 1,
    7: 0,
    8: 1,
    9: 1,
    10: 0,
    11: 1,
    12: 1,
    13: 1,
    14: 1,
    15: 1,
    16: 1,
    17: 1,
}


def extract_figures(nb_path: Path) -> list[str]:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    return [
        out["data"]["image/png"]
        for cell in nb["cells"]
        for out in cell.get("outputs", [])
        if "image/png" in out.get("data", {})
    ]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for chapter, idx in CHOICE.items():
        matches = sorted((ROOT / "notebooks").glob(f"{chapter:02d}_*.ipynb"))
        if len(matches) != 1:
            raise RuntimeError(f"Expected 1 notebook for chapter {chapter:02d}, found {matches}")
        imgs = extract_figures(matches[0])
        target = OUT / f"gallery_{chapter:02d}.png"
        target.write_bytes(base64.b64decode(imgs[idx]))
        print(f"chapter {chapter:02d}: figure {idx + 1} of {len(imgs)} -> {target.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
