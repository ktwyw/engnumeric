# The 24 Core Numerical Methods

Each entry below pairs a foundational numerical method or stability principle of the book with the chapter that derives it from scratch, the `engnumeric` function that implements it in pure NumPy, the governing conditioning or stability parameter, and the quantitative mathematical invariant verified in code. The structured catalog is stored in `engnumeric.datasets.METHODS_ATLAS` (`datasets.atlas()`).

![The 24 core numerical methods as tiles coloured by the six parts of the book](images/methods_atlas.png)

## Part I — Floating-Point Arithmetic, Roots, and Nonlinear Systems

| Entry | Chapter | Function | Governing Group | Mathematical Property Checked |
|---|:-:|---|---|---|
| 1. Observed order & Aitken acceleration | [00](../notebooks/00_python_for_numerical_computing.ipynb) | `floating.observed_order` | `p_k, q_h` | Three-point log-ratio recovers `p = 1, 1.618, 2, 3` without knowing `C` |
| 2. IEEE 754 ULP, Neumaier sum & Welford | [01](../notebooks/01_floating_point_and_error_analysis.ipynb) | `floating.neumaier_sum` | `u = 2^-53, kappa` | `2u` summation bound for `n = 10^6` and non-negative shifted variance |
| 3. Safeguarded Brent & Laguerre roots | [02](../notebooks/02_roots_of_equations.ipynb) | `roots.brent` | `p ~ 1.62 to 3` | Guaranteed bracket on Colebrook friction and polished Wilkinson roots |
| 4. Armijo Newton, Broyden & homotopy | [03](../notebooks/03_nonlinear_systems.ipynb) | `roots.newton_system` | `alpha in (0, 1]` | Monotone merit decrease and multi-branch four-bar linkage continuation |

## Part II — Direct, Iterative, and Spectral Linear Algebra

| Entry | Chapter | Function | Governing Group | Mathematical Property Checked |
|---|:-:|---|---|---|
| 5. Pivoted LU, Cholesky & Thomas solve | [04](../notebooks/04_linear_systems_direct_methods.ipynb) | `linalg.lu` | `kappa_1(A), rho_n` | `O(u)` Rigal–Gaches backward error, Hager–Higham `condest` & `O(n)` tridiagonal |
| 6. IC(0)-PCG, GMRES & BiCGSTAB Krylov | [05](../notebooks/05_iterative_methods_and_multigrid.ipynb) | `iterative.conjugate_gradient` | `sqrt(kappa_2)` | Monotone energy-norm contraction and `10^4`-contrast `IC(0)` preconditioning |
| 7. Geometric multigrid V-cycles & FMG | [05](../notebooks/05_iterative_methods_and_multigrid.ipynb) | `iterative.multigrid` | `rho_MG ~ 0.14` | Grid-independent `O(N)` Poisson contraction across `15^2` to `127^2` unknowns |
| 8. Hessenberg Wilkinson-shifted QR | [06](../notebooks/06_eigenvalues_and_the_svd.ipynb) | `eigen.qr_algorithm` | `\|H_{n,n-1}\| <= u` | `O(n^2)` Hessenberg QR steps with quadratic/cubic complex deflation |
| 9. QR-preconditioned Jacobi SVD & PCA | [06](../notebooks/06_eigenvalues_and_the_svd.ipynb) | `eigen.svd` | `sigma_1 / sigma_r` | High relative accuracy on tiny singular values and Eckart–Young tail |

## Part III — Approximation, Least Squares, and Fast Fourier Transforms

| Entry | Chapter | Function | Governing Group | Mathematical Property Checked |
|---|:-:|---|---|---|
| 10. Barycentric Chebyshev & Clenshaw | [07](../notebooks/07_interpolation_and_approximation.ipynb) | `approx.barycentric` | `Lambda_n ~ (2/pi) ln n` | Eliminates Runge blow-up with geometric `O(rho^-n)` convergence |
| 11. Cubic splines, PCHIP & Remez minimax | [07](../notebooks/07_interpolation_and_approximation.ipynb) | `approx.remez` | `O(h^4), \|\|f - p*\|\|_inf` | Monotone overshoot-free PCHIP and Chebyshev equioscillation |
| 12. Householder QR, WLS & Levenberg–Marquardt | [08](../notebooks/08_least_squares_and_data_fitting.ipynb) | `optimize.levenberg_marquardt` | `kappa(V) vs kappa^2` | Stable least-squares covariance and ODE-embedded kinetic inversion |
| 13. Cooley–Tukey & Bluestein chirp-z FFT | [09](../notebooks/09_fourier_analysis_and_the_fft.ipynb) | `fourier.fft` | `f_Nyq = f_s / 2` | Exact Parseval energy and `O(N log N)` DFT for prime and composite `N` |

## Part IV — Numerical Calculus, Automatic Differentiation, and Optimisation

| Entry | Chapter | Function | Governing Group | Mathematical Property Checked |
|---|:-:|---|---|---|
| 14. Complex-step & forward/reverse AD | [10](../notebooks/10_numerical_differentiation_and_integration.ipynb) | `differentiation.gradient_reverse` | `h = 10^-100, eps^2 = 0` | Zero subtractive cancellation and exact single-sweep reverse gradients |
| 15. Golub–Welsch Gauss, Kronrod & tanh–sinh | [10](../notebooks/10_numerical_differentiation_and_integration.ipynb) | `quadrature.tanh_sinh` | `deg <= 2n - 1` | Jacobi-matrix degree `2n - 1` exactness and double-exponential singular decay |
| 16. Dogleg trust-region, BFGS & L-BFGS | [11](../notebooks/11_optimisation.ipynb) | `optimize.lbfgs` | `s^T y > 0, Delta_k` | Wolfe SPD curvature and superlinear convergence on Rosenbrock valleys |
| 17. Augmented Lagrangian, SQP & Mehrotra LP | [11](../notebooks/11_optimisation.ipynb) | `optimize.linprog_ip` | `mu = x^T s / n -> 0` | Finite-penalty KKT stationarity and predictor–corrector LP optimality |

## Part V — Initial-Value, Stiff, and Boundary-Value Differential Equations

| Entry | Chapter | Function | Governing Group | Mathematical Property Checked |
|---|:-:|---|---|---|
| 18. Dormand–Prince 5(4) & event location | [12](../notebooks/12_initial_value_problems.ipynb) | `ode.dopri45` | `O(h^5), PI control` | FSAL 7-stage adaptive integration with `C^1` Hermite event zero-crossing |
| 19. Symplectic Störmer–Verlet integrator | [12](../notebooks/12_initial_value_problems.ipynb) | `ode.stormer_verlet` | `det(dPhi) = 1` | Bounded `O(h^2)` shadow-Hamiltonian energy error over 200+ Kepler orbits |
| 20. Gear BDF1–6 & adaptive Radau IIA | [13](../notebooks/13_stiffness_and_stability.ipynb) | `ode.radau_adaptive` | `\|R(-inf)\| = 0` | L-stable damping of `10^9`-stiff Robertson kinetics in 166 adaptive steps |
| 21. Ghost-point BVPs & Chebyshev spectral | [14](../notebooks/14_boundary_value_problems_and_spectral_methods.ipynb) | `bvp.spectral_bvp` | `O(h^2) vs O(C^-N)` | Machine-precision `N = 16` spectral collocation and Bratu bifurcation |

## Part VI — Partial Differential Equations, Finite Elements, and Synthesis

| Entry | Chapter | Function | Governing Group | Mathematical Property Checked |
|---|:-:|---|---|---|
| 22. Rannacher Crank–Nicolson & 2D ADI | [15](../notebooks/15_parabolic_and_hyperbolic_pdes.ipynb) | `pde.heat_1d` | `r = kappa dt / dx^2` | Unconditional `O(dt^2 + dx^2)` diffusion without Nyquist impulse ringing |
| 23. Sweby TVD limiters & Godunov Burgers | [15](../notebooks/15_parabolic_and_hyperbolic_pdes.ipynb) | `pde.advect` | `\|nu\| = \|a\| dt / dx <= 1` | `TV(u^{n+1}) <= TV(u^n)` monotonicity and exact Rankine–Hugoniot shocks |
| 24. Hermite beams & 2D P1 Galerkin FEM | [16](../notebooks/16_elliptic_pdes_and_finite_elements.ipynb) | `fem.poisson_p1` | `O(h^2) L2, O(h) H1` | Iron's linear patch test to `10^-15` and Dunavant quadrature convergence |
