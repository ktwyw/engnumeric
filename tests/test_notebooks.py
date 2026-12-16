"""Checks of the 36 stored notebooks, numbered figure captions, TOC coverage, and bibliography completeness."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHAPTERS = sorted((ROOT / "notebooks").glob("[0-9][0-9]_*.ipynb"))
SOLUTIONS = sorted((ROOT / "solutions").glob("[0-9][0-9]_solutions.ipynb"))


def _cells(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["cells"]


def test_there_are_18_chapters_and_18_worked_solutions() -> None:
    assert [p.name[:2] for p in CHAPTERS] == [f"{n:02d}" for n in range(18)]
    assert [p.name[:2] for p in SOLUTIONS] == [f"{n:02d}" for n in range(18)]


@pytest.mark.parametrize("path", CHAPTERS + SOLUTIONS, ids=lambda p: f"{p.parent.name}/{p.stem[:14]}")
def test_notebook_is_stored_executed_and_free_of_errors(path: Path) -> None:
    for idx, cell in enumerate(_cells(path)):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        ast.parse(source, filename=f"{path.name}#cell-{idx}")
        assert cell.get("execution_count") is not None, f"Unexecuted code cell {idx} in {path.name}"
        for output in cell.get("outputs", []):
            assert output.get("output_type") != "error", f"Stored error output in {path.name} cell {idx}"
            assert output.get("name") != "stderr", f"Stored stderr output in {path.name} cell {idx}"


def _figures_and_captions(path: Path, prefix: str) -> tuple[int, list[str]]:
    cells = _cells(path)
    ch_num = int(path.name[:2])
    fig_idx = 0
    missing: list[str] = []
    for index, cell in enumerate(cells):
        if any("image/png" in output.get("data", {}) for output in cell.get("outputs", [])):
            fig_idx += 1
            expected = f"**Figure {prefix}{ch_num}.{fig_idx}.**"
            following = "".join(cells[index + 1]["source"]).lstrip() if index + 1 < len(cells) else ""
            if not following.startswith(expected):
                missing.append(f"cell {index} expected {expected!r}, got {following[:48]!r}")
    return fig_idx, missing


@pytest.mark.parametrize("path", CHAPTERS, ids=lambda p: p.stem[:16])
def test_chapter_has_numbered_figure_captions_and_three_exercises(path: Path) -> None:
    n_figs, missing = _figures_and_captions(path, "")
    md_text = "\n".join("".join(cell["source"]) for cell in _cells(path) if cell["cell_type"] == "markdown")
    assert n_figs >= 2, f"Expected >= 2 figures in {path.name}, found {n_figs}"
    assert not missing, f"Missing or out-of-sequence figure captions in {path.name}: {missing}"
    assert "## 6. Exercises" in md_text
    for tag in ("1. **[Verify]", "2. **[Diagnose]", "3. **[Extend]"):
        assert tag in md_text, f"Missing exercise {tag!r} in {path.name}"


@pytest.mark.parametrize("path", SOLUTIONS, ids=lambda p: p.stem)
def test_solution_figures_have_numbered_captions(path: Path) -> None:
    n_figs, missing = _figures_and_captions(path, "S")
    assert n_figs >= 1, f"Expected >= 1 figure in {path.name}, found {n_figs}"
    assert not missing, f"Missing or out-of-sequence solution figure captions in {path.name}: {missing}"


def test_every_notebook_and_reference_doc_is_in_myst_toc() -> None:
    toc = (ROOT / "myst.yml").read_text(encoding="utf-8")
    for path in CHAPTERS + SOLUTIONS:
        assert path.relative_to(ROOT).as_posix() in toc
    for doc_rel in ("docs/intro.md", "docs/atlas.md", "docs/syllabus.md", "docs/notation.md", "docs/THEORY.md", "docs/VALIDATION.md", "docs/references.md"):
        assert doc_rel in toc, f"Missing {doc_rel} in myst.yml TOC"


def test_every_chapter_reference_appears_in_bibliography() -> None:
    refs_md = (ROOT / "docs" / "references.md").read_text(encoding="utf-8")
    for path in CHAPTERS:
        md_text = "\n".join("".join(cell["source"]) for cell in _cells(path) if cell["cell_type"] == "markdown")
        assert "### References" in md_text, f"Missing '### References' section in {path.name}"
        sec = md_text.split("### References", 1)[1]
        bullets: list[str] = []
        cur = ""
        for ln in sec.splitlines():
            s = ln.strip()
            if not s:
                continue
            if s.startswith("- "):
                if cur:
                    bullets.append(cur)
                cur = s[2:].strip()
            else:
                cur += " " + s
        if cur:
            bullets.append(cur)
        assert len(bullets) >= 3, f"Expected >= 3 references in {path.name}"
        for b in bullets:
            m = re.match(r"([A-Za-zÀ-ÿ'\-]+).*?\((\d{4})\)", b)
            assert m is not None, f"Could not parse author/year in {path.name}: {b}"
            surname, yr = m.group(1), m.group(2)
            assert re.search(rf"\*\*{re.escape(surname)}.*?\({yr}\)", refs_md), (
                f"Reference {surname} ({yr}) cited in {path.name} is missing from docs/references.md"
            )
