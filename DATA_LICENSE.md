# Content, Figures, and Synthetic Course Data License (CC BY 4.0)

This repository uses a dual-license structure separating executable software from educational prose, figures, and bundled datasets:

1. **Software and Source Code (`src/engnumeric/*.py`, `tests/`, `tools/`, `lessons/`, `solution_lessons/`)**:
   Licensed under the **MIT License** (see [`LICENSE`](LICENSE)).

2. **Original Educational Text, Rendered Notebook Outputs, Figures, and Synthetic Course Datasets (`docs/`, `notebooks/*.ipynb`, `solutions/*.ipynb`, `src/engnumeric/data/*.csv`)**:
   © 2026 Yanwei Wang (School of Engineering, Nazarbayev University, Astana, Kazakhstan).
   Licensed under the **Creative Commons Attribution 4.0 International License (CC BY 4.0)**:
   https://creativecommons.org/licenses/by/4.0/

   You are free to share (copy and redistribute the material in any medium or format) and adapt (remix, transform, and build upon the material for any purpose, even commercially), provided that appropriate credit is given to **Yanwei Wang**, a link to the license is provided, and any changes made are indicated.

## Provenance of Bundled Datasets and Third-Party Benchmark Exclusions

- **Bundled CSV logs (`src/engnumeric/data/*.csv`)**: `fin_temperatures.csv`, `fin_transient.csv`, `gearbox_vibration.csv`, `power_curve.csv`, `reaction_kinetics.csv`, `stress_strain.csv`, `truss_members.csv`, and `truss_nodes.csv` are synthetic teaching datasets (`[SYNTHETIC TEACHING DATASET]`) generated deterministically by `tools/make_course_data.py` (`seed = 2026`) from closed-form physical equations and ODE simulations with documented sensor noise and deliberate engineering faults. No proprietary or unpublished experimental measurements are redistributed.
- **Published mathematical constants and quadrature weights**: Standard mathematical constants (such as the QUADPACK 7/15-point Gauss–Kronrod abscissae and weights in `src/engnumeric/quadrature.py`, Dormand–Prince 5(4) tableau coefficients in `src/engnumeric/ode.py`, and Saint-Venant torsion series constants cited in [`docs/references.md`](docs/references.md)) are mathematical facts credited to their primary literature sources; any third-party published benchmark numbers quoted strictly for numerical verification remain subject to the rights of their original authors/publishers and are **excluded** from the repository's CC BY 4.0 grant.
