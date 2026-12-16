# Contributing to `engnumeric`

Contributions that improve mathematical clarity, numerical stability, validation coverage, or pedagogical exposition are welcome via [GitHub Issues](https://github.com/ktwyw/engnumeric/issues) and Pull Requests.

## Architectural Principles

1. **Pure-NumPy Core (`src/engnumeric/`)**:
   - `pyproject.toml` declares `dependencies = ["numpy>=1.24"]`. Never import `scipy`, `matplotlib`, `cycler`, or `pandas` at top level in `src/engnumeric/` (except inside the lazy-loaded `src/engnumeric/plotting.py`).
2. **Modular Notebook Sources (`lessons/` and `solution_lessons/`)**:
   - Edit percent-format Python sources in `lessons/00_*.py .. 17_*.py` and `solution_lessons/00_solutions.py .. 17_solutions.py`, then rebuild and execute `.ipynb` files deterministically via `tools/build_notebooks.py` and `tools/check_notebooks.py --execute`. Never hand-edit `.ipynb` JSON directly.
3. **Falsifiable Verification**:
   - Every mathematical or algorithmic change must pass `pytest -q`, `python docs/validate.py --strict`, `python tools/build_notebooks.py --check`, `python tools/check_notebooks.py --execute`, `ruff check .`, and `jupyter-book build --html` (or `npx --yes mystmd build --html`).

## Local Verification Commands

```bash
pip install -e ".[dev,book]"
ruff check .
pytest -q
python docs/validate.py --strict
python tools/build_notebooks.py --check
python tools/check_notebooks.py --execute --jobs 4
python tools/make_readme_gallery.py
python tools/make_readme_map.py
python tools/prepare_myst_book.py
npx --yes mystmd build --html
python tools/build_notebooks.py
```
