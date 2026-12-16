# Changelog

All notable changes to `engnumeric` are documented in this file.

## [1.0.0] - 2026-12-16

### Added
- **Interactive MyST Companion Book (`myst.yml`, `.github/workflows/book.yml`)**:
  - Deployed 41-page Jupyter Book 2 online textbook configuration at `https://ktwyw.github.io/engnumeric/` covering front matter (`docs/intro.md`), Chapters 00–17, Worked Solutions 00–17, `docs/notation.md`, `docs/THEORY.md`, `docs/VALIDATION.md`, and `docs/references.md` (101 verified primary sources with DOIs/ISBNs).
  - Authored `docs/intro.md` with plain-language floating-point digit-loss diagnostics, a 7-concept glossary, a Mermaid problem-to-chapter decision flowchart, 4 structured self-study pathways, and verified Google Colab / local quick-start instructions.
- **Publication Plotting Module (`src/engnumeric/plotting.py`)**:
  - Lazy-loaded via `importlib.import_module` in `engnumeric.__init__` so pure-NumPy wheel installs remain strictly dependency-free (`dependencies = ["numpy>=1.24"]`).
  - Provides the 14-stop Josey et al. (*Nature* 2024) diverging palette, 4-spine boxed axes, 4-side inward ticks, `figure` (enforcing at most 2 panels per row), `panel_label`, and `slope_triangle`.
  - Regenerated all gallery figures and added `docs/images/checks_overview.png` via `tools/make_images.py`.
- **Modular 36-Notebook Self-Study Curriculum (`lessons/` + `solution_lessons/`, `tools/build_notebooks.py`, `tools/check_notebooks.py`)**:
  - Refactored monolithic builder scripts into 18 modular percent-format chapter sources (`lessons/00_*.py`–`17_*.py`) and 18 worked-solution tutorial sources (`solution_lessons/00_solutions.py`–`17_solutions.py`).
  - Expanded all 18 chapters to the 6-part *Learning by Computing* blueprint with engineering context, symbol/unit tables, hand-checked worked arithmetic examples, pre-library *Inside the Algorithm* pure-NumPy implementations with `assert` verification, two-panel `josey2024` figures, collapsible `<details>` self-check cards, and 54 graded `[Verify]` / `[Diagnose]` / `[Extend]` exercises with complete worked-solution tutorials.
- **Falsifiability, Invariance & Clean-Wheel CI Suite (`tests/test_falsifiability.py`, `docs/validate.py`, `.github/workflows/tests.yml`)**:
  - Added atomic falsifiability tests covering pure-NumPy import isolation, signed/zero ULP continuity, endpoint/odd-parity roots, square/tall/wide Householder QR, $37^\circ$ and $45^\circ$ coordinate-rotation invariance, $10^{\pm 6}$ unit-scale invariance, $10^4$-contrast $\operatorname{IC}(0)$ preconditioning speedup, 3-level BVP convergence orders, signed-velocity advection parity & TVD bounds, multi-pass `Var.backward()`, and complex Hessenberg reduction.
  - Expanded `docs/validate.py` (`--strict`, `--check`) to **370 / 370 automated checks** across 15 domains with domain summary tables and Markdown pipe escaping.
  - Upgraded `.github/workflows/tests.yml` with a clean-venv `minimal-wheel` job, 3-OS (`ubuntu-latest`, `macos-latest`, `windows-latest`) $\times$ Python 3.10–3.13 matrix, stratified `validation` drift check, 4-way sharded fresh-kernel `notebooks` execution, and `ruff` linting.
- **Metadata & Dual Licensing (`CITATION.cff`, `DATA_LICENSE.md`, `notebooks/README.md`, `solutions/README.md`)**:
  - Added `CITATION.cff`, CC BY 4.0 content/data license (`DATA_LICENSE.md`), and Google Colab launch tables for all 36 notebooks.

### Fixed
- `floating.py`: Fixed `ulp_distance(a, b)` across zero and opposite signs (`ulp_distance(-0.0, 0.0) == 0`), added linear $a = 0$ fallback in `quadratic_roots_stable`, $n < 2$ guard in `sample_variance_welford`, `exact == 0` guard in `relative_error`, and $f(x) = 0 \to \infty$ handling in `condition_number`.
- `roots.py`: Added exact endpoint-root returns (`fa == 0`, `fb == 0`) and `abs(b - a)` width handling in `bisection`, `regula_falsi`, and `brent`; zero-denominator/divergence guards in `halley` and `muller`; and degree-0 validation in `polynomial_roots`.
- `linalg.py` & `iterative.py`: Fixed `householder_qr` reflection step bound across square, tall, and wide matrices; zero-denominator guard in `backward_error`; non-positive pivot guard in `incomplete_cholesky`; and Lanczos/omega breakdown guards in `bicgstab`.
- `eigen.py`, `approx.py`, `fourier.py`, `quadrature.py`: Extended `hessenberg` to complex unitary similarity $\mathbf{Q}^{\ast}\mathbf{A}\mathbf{Q}$ for complex `qr_algorithm`; added $n = 1$ guards in `chebyshev_points`, `chebyshev_coefficients_fft`, and `clenshaw_curtis`, $n < 4$ validation for `"not-a-knot"` in `CubicSpline`, zero-variance guard in `pca`, and dimension check in `halton`.
- `differentiation.py`: Reset `v.grad = 0.0` across the reachable subgraph at the start of `Var.backward()` so repeated backward passes do not accumulate stale gradients, added `Var.__rpow__`, and guarded $0^0 = 1$ in `Dual.__pow__` and `Var.__pow__`.
- `ode.py`, `bvp.py`, `pde.py`, `optimize.py`: Filtered zero eigenvalues before `1 / eigs` in `is_a_stable`, enforced `max(1, round(...))` step counts in fixed-step ODE solvers, enforced Dirichlet endpoint values on custom `y0` and used scale-aware $\varepsilon^{1/3}\max(1, \lvert y\rvert)$ finite differences in `bvp.nonlinear_fd`, handled zero advection velocity $a = 0$ in `pde.advect`, and switched `bfgs`, `lbfgs`, `levenberg_marquardt`, and `brent_minimize` to scale-relative curvature/damping tolerances.

## [0.1.0] - 2026-09-30

- Initial pure-NumPy prototype of `engnumeric` with 15 solver modules, 18 course notebooks, and 18 solution notebooks.
