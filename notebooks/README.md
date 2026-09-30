# Course notebooks

Eighteen executed notebooks on numerical methods in engineering, built on the working method the course
teaches: implement the algorithm, check it against a reference and an exact result, measure its convergence,
and find where it breaks. Every notebook states its learning objectives, prerequisites and study time,
rebuilds a key algorithm in plain Python ("Inside the algorithm", checked against the library), and ends with
exercises including an "Implement it yourself" task. Worked solutions are in [`../solutions`](../solutions).

| # | Notebook | Time | Before you start | Solutions |
|---|---|---|---|---|
| [00](00_python_for_numerical_computing.ipynb) | Python for numerical computing | 45 min | basic Python | [solutions](../solutions/00_solutions.ipynb) |
| [01](01_floating_point_and_error_analysis.ipynb) | Floating point and error analysis | 60 min | notebook 00 | [solutions](../solutions/01_solutions.ipynb) |
| [02](02_roots_of_equations.ipynb) | Roots of equations | 75 min | notebook 01 | [solutions](../solutions/02_solutions.ipynb) |
| [03](03_nonlinear_systems.ipynb) | Nonlinear systems | 60 min | notebook 02 | [solutions](../solutions/03_solutions.ipynb) |
| [04](04_linear_systems_direct_methods.ipynb) | Linear systems: direct methods and conditioning | 75 min | notebook 01 | [solutions](../solutions/04_solutions.ipynb) |
| [05](05_iterative_methods_and_multigrid.ipynb) | Iterative methods and multigrid | 75 min | notebook 04 | [solutions](../solutions/05_solutions.ipynb) |
| [06](06_eigenvalues_and_the_svd.ipynb) | Eigenvalue problems and the SVD | 75 min | notebook 04 | [solutions](../solutions/06_solutions.ipynb) |
| [07](07_interpolation_and_approximation.ipynb) | Interpolation and approximation | 75 min | notebook 04 | [solutions](../solutions/07_solutions.ipynb) |
| [08](08_least_squares_and_data_fitting.ipynb) | Least squares and data fitting | 75 min | notebooks 04 and 06 | [solutions](../solutions/08_solutions.ipynb) |
| [09](09_fourier_analysis_and_the_fft.ipynb) | Fourier analysis and the FFT | 75 min | notebook 06 | [solutions](../solutions/09_solutions.ipynb) |
| [10](10_numerical_differentiation_and_integration.ipynb) | Numerical differentiation and integration | 90 min | notebook 06 | [solutions](../solutions/10_solutions.ipynb) |
| [11](11_optimisation.ipynb) | Optimisation | 90 min | notebooks 03 and 08 | [solutions](../solutions/11_solutions.ipynb) |
| [12](12_initial_value_problems.ipynb) | Initial-value problems | 75 min | notebooks 02 and 10 | [solutions](../solutions/12_solutions.ipynb) |
| [13](13_stiffness_and_stability.ipynb) | Stiff systems and stability | 75 min | notebook 12 | [solutions](../solutions/13_solutions.ipynb) |
| [14](14_boundary_value_problems_and_spectral_methods.ipynb) | Boundary-value problems and spectral methods | 75 min | notebooks 04, 07 and 12 | [solutions](../solutions/14_solutions.ipynb) |
| [15](15_parabolic_and_hyperbolic_pdes.ipynb) | Parabolic and hyperbolic PDEs | 90 min | notebooks 09 and 13 | [solutions](../solutions/15_solutions.ipynb) |
| [16](16_elliptic_pdes_and_finite_elements.ipynb) | Elliptic PDEs and finite elements | 90 min | notebooks 05 and 14 | [solutions](../solutions/16_solutions.ipynb) |
| [17](17_project_designing_a_cooling_fin.ipynb) | Project: designing a cooling fin from test data | 2-3 h | notebooks 08, 11, 13, 14 and 16 | [solutions](../solutions/17_solutions.ipynb) |

**Suggested order:** foundations (00-01), equations and linear algebra (02-06), approximation and data (07-10),
optimisation (11), differential equations (12-16), and the project (17), which draws on all of them.

The notebooks are generated from `build_notebooks.py` (`python notebooks/build_notebooks.py` rebuilds and executes
them; pass notebook numbers to rebuild only some). They open in Google Colab, where the first cell installs
`engnumeric` from GitHub.
