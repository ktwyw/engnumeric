# Changelog

All notable changes to `engnumeric` are documented in this file.

## [1.2.1] - 2026-12-17

### Fixed
- **1-to-1 Prose, Caption, and Stored-Output Numerical Audit (`lessons/00_*.py`–`17_*.py`, `solution_lessons/00_solutions.py`–`17_solutions.py`, `docs/THEORY.md`)**:
  - Reconciled every prose benchmark, formula, and figure caption with exact executed notebook outputs across all 36 notebooks: corrected Chapter 01 decimal-precision wording, Chapter 02 four-bar linkage initial guess and Pratt truss parameter summaries, Chapter 05 Jacobi/Gauss–Seidel/SOR/PCG iteration and residual narratives, Chapter 07 spline/B-spline/RBF captions, Chapter 08 FFT window-leakage and autocorrelation captions, Chapter 09 quadrature node/order wording, Chapter 11 constrained/DE optimization step counts and global minimum values, Chapter 12 Dormand–Prince/Adams/BDF/Radau step and function-evaluation counts, Chapter 14 Chebyshev spectral collocation error magnitudes, Chapter 15 heat-equation initial-condition and Burgers shock-formation wording, Chapter 16 beam/Poisson FEM assembly and convergence captions, and Chapter 17 cooling-fin parameter sensitivity and design trade-off reporting, alongside worked-solution captions and `docs/THEORY.md` check count (`400` automated checks).
  - Standardized all chapter figure reading guides (`### How to Read Figures X.1 and X.2` with bold `**Figure X.1(a)**`–`**Figure X.2(b)**` callouts) across Chapters `00`–`17`, removed academic-year labels and informal headings across `docs/intro.md`, `docs/syllabus.md`, `docs/notation.md`, and all 36 notebooks, and synchronized every stored notebook preamble banner to `engnumeric 1.2.1 ready`.
- **GitHub GFM + MyST Dual-Compatible Markdown & Inline Math (`docs/`, `lessons/`, `solution_lessons/`, `tools/check_notebooks.py`)**:
  - Replaced raw MyST admonition directives (`tip`, `note`, `important`) in `docs/intro.md` and `docs/notation.md` with GitHub/MyST-compatible `> [!TIP]`, `> [!NOTE]`, and `> [!IMPORTANT]` alerts, unindented list-nested `$$...$$` display math blocks in `docs/THEORY.md`, eliminated CommonMark `_` and `*...*` emphasis collisions across `$...$` inline math by padding punctuation-adjacent subscripts (` _ `), replaced inline `\begin{bmatrix}...\end{bmatrix}` environments with single-line or display math, and hardened `tools/check_notebooks.py` (including `docs/VALIDATION.md`).
- **Publication Figure Layout & Label Refinements (`lessons/`, `solution_lessons/`, `docs/images/gallery_*.png`)**:
  - Eliminated legend, annotation, title, and panel-badge overlaps across Chapters `00`, `01`, `06`, `07`, `10`, `12`, `13`, `15`, `16`, and `17` and Worked Solutions `01`, `02`, `06`, `07`, `12`, `13`, `15`, and `17`, and regenerated the synchronized `docs/images/gallery_*.png` chapter panels.

## [1.2.0] - 2026-12-16

### Added
- **24 Core Numerical Methods Atlas, 18-Week Syllabus & 18-Chapter Gallery (`docs/atlas.md`, `docs/syllabus.md`, `tools/make_readme_map.py`, `tools/make_readme_gallery.py`)**:
  - Added `datasets.atlas()` (`METHODS_ATLAS`) cataloging the 24 foundational algorithms across Parts I–VI with their primary literature citations, introducing chapters, and `engnumeric` call signatures, rendered visually in `docs/images/methods_atlas.png` and `docs/atlas.md`.
  - Authored `docs/syllabus.md` with a 15-week lecture + 3-week project semester plan, exercise mapping across all 54 graded problems, and software laboratory milestones; added both pages to `myst.yml`.
  - Extracted 18 chapter gallery panels (`docs/images/gallery_00.png`–`gallery_17.png`) directly from the executed notebooks and expanded `README.md` with concrete computed-vs-reference benchmark tables, chapter verification targets, repository layout, scope and limitations, and roadmap.
- **Numbered Figure Captions, Complete 118-Source Bibliography & Stored-Notebook Pytest Suite (`lessons/`, `solution_lessons/`, `docs/references.md`, `tests/test_notebooks.py`, `tests/test_validation.py`)**:
  - Added 54 sequential numbered bold figure captions (`**Figure 0.1.**`–`**Figure 17.2.**` and `**Figure S0.1.**`–`**Figure S17.1.**`) across all 36 notebooks and rebuilt all `.ipynb` outputs deterministically.
  - Completed `docs/references.md` to 118 primary sources so 100% of chapter bibliography citations resolve to verified archival papers or monographs (and corrected Bergman et al. 8th ed. publication year to 2017).
  - Added `tests/test_notebooks.py` and `tests/test_validation.py` (and renamed prototype test files to descriptive domain suites `test_algebra_and_roots.py`, `test_approx_and_calculus.py`, `test_diffeq_and_optimize.py`) so `pytest -q` runs all 400 validation checks and verifies notebook execution, zero stderr/error outputs, numbered captions, `myst.yml` TOC coverage, and bibliography completeness.
- **Solver Option Hardening, FD-Jacobian Nonlinear Least Squares & 400-Check Validation (`src/engnumeric/`, `docs/validate.py`, `docs/VALIDATION.md`)**:
  - Added `method="multigrid"` to `pde.laplace_2d`, upgraded `linalg.iterative_refinement` to portable 106-bit Dekker/Ogita–Rump–Oishi (`TwoProd` + `TwoSum`) double-double residual accumulation across Windows, macOS ARM64, and Linux, normalized hyphen/underscore scheme names across `pde.advect`, `pde.amplification`, `iterative.iteration_matrix`, and `roots.polynomial_roots`, and added explicit `ValueError` validation for unrecognized solver options across `linalg.lu`, `eigen.qr_algorithm`, `roots.polynomial_roots`, `optimize.nonlinear_cg`, `pde.laplace_2d`, `pde.burgers`, and `fem.solve_1d`.
  - Made `jac=None` optional in `optimize.gauss_newton` and `optimize.levenberg_marquardt` (defaulting to central-difference `roots.jacobian_fd`) and added optional analytical `grad=None` to `optimize.augmented_lagrangian`.
  - Expanded `docs/validate.py` and `docs/VALIDATION.md` from `390 / 390` to **`400 / 400` automated checks** across 15 domains and added root `requirements.txt`.

### Fixed
- `README.md` & `docs/notation.md`: Resolved CommonMark / GitHub MathJax `$` delimiter collisions, corrected `fem.errors_1d` 5-point Gauss quadrature documentation, fixed `linalg.lu` reference in `docs/notation.md`, removed conversational draft wording in `lessons/00_python_for_numerical_computing.py`, and extended `tools/check_notebooks.py` to scan standalone Markdown documentation files.

## [1.1.0] - 2026-12-16

### Added
- **Server-Side KaTeX Dropdowns & Online Book Typography (`tools/prepare_myst_book.py`, `.github/workflows/book.yml`)**:
  - Added `tools/prepare_myst_book.py` to convert all 54 HTML `<details>` self-check cards into native MyST `:::{dropdown}` directives during the Jupyter Book 2 HTML build, eliminating 155 unrendered `<span class="math-inline">` LaTeX spans across all 18 chapters on `https://ktwyw.github.io/engnumeric/` (`6,398` KaTeX expressions, `0` unrendered spans) while preserving native collapsible `<details>` in committed `.ipynb` notebooks for GitHub and Google Colab.
  - Polished mathematical Unicode typography across all `<summary>` question headers and added a `[...](...)` CommonMark link-inside-math guard to `tools/check_notebooks.py`.
- **Stiff, Multigrid, Spectral-SVD, PDE, 2D FEM & Optimization Solver Upgrades (`src/engnumeric/`)**:
  - `ode.radau_adaptive` & `ode.bdf`: Added adaptive step-size L-stable 3-stage order-5 Radau IIA with Hairer–Wanner `(I - h gamma_0 J)^-1`-filtered embedded companion error control (integrating stiff Robertson kinetics across $[0, 10^5] \text{ s}$ in `166` steps with exact mass conservation) and extended `ode.bdf` to the complete stable Gear `BDF1–6` family (with Dahlquist/Cryer zero-instability validation for `order >= 7`).
  - `pde.heat_1d(..., rannacher=False)` & `pde.laplace_2d(..., method="sor")`: Added Rannacher (1984) two-half-step Backward-Euler startup damping for rough initial/impulse data at large Fourier numbers while preserving $\mathcal{O}(\Delta t^2 + \Delta x^2)$ convergence, and upgraded 2D SOR to pre-evaluate spatial source terms once and check the true discrete Laplacian relative residual.
  - `iterative.fmg`, `iterative.gmres(..., M=None)` & `iterative.bicgstab(..., M=None)`: Added $\mathcal{O}(N)$ Full Multigrid nested iteration (`fmg`), explicit $n = 2^k - 1$ grid-hierarchy validation, and right-preconditioning `M` for nonsymmetric Krylov solvers (`gmres`, `bicgstab`).
  - `eigen.svd`: Implemented Drmač–Veselić thin-Householder-QR preconditioning when $m > \frac{5}{3}n$ without allocating an $m \times m$ dense $\mathbf{Q}$, accelerating tall/wide SVD, `pinv`, `cond2`, and `pca` by $10\times$ to $40\times$ while preserving Jacobi accuracy on tiny singular values.
  - `fem.poisson_p1` & `fem.errors_2d`: Added spatially varying callable conductivity `kappa(x, y)` in `poisson_p1` and 7-point degree-5 positive-weight Dunavant triangle quadrature in `errors_2d` for 2D $L^2$ and $H^1$ seminorm error verification.
  - `optimize`: Added `hess_fd` central-difference Hessian and made `grad=None` / `hess=None` optional across `newton`, `trust_region`, `nonlinear_cg`, and `lbfgs`, plus analytical `grad` propagation in `penalty`.
- **Pure-NumPy Dataset Loader & Provenance (`src/engnumeric/datasets.py`, `tools/make_course_data.py`)**:
  - Added dependency-free `datasets.load(name)` returning column-keyed NumPy arrays and metadata without `pandas`, and tagged all 8 bundled CSV headers with `[SYNTHETIC TEACHING DATASET]`.
- **Expanded Stratified Validation (`docs/validate.py`, `docs/VALIDATION.md`, `tests/test_falsifiability.py`)**:
  - Expanded automated verification from `370/370` to **`390 / 390` checks across 15 domains**, upgraded `docs/references.md` to 104 primary sources, and regenerated `docs/images/checks_overview.png`.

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
  - Added atomic falsifiability tests covering pure-NumPy import isolation, signed/zero ULP continuity, endpoint/odd-parity roots, square/tall/wide Householder QR, $37^\circ$ and $45^\circ$ coordinate-rotation invariance, $10^{\pm 6}$ unit-scale invariance, high-contrast $10^4$ `IC(0)` preconditioning speedup, 3-level BVP convergence orders, signed-velocity advection parity & TVD bounds, multi-pass `Var.backward()`, and complex Hessenberg reduction.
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
