# Stratified Validation Report

Generated deterministically by `python docs/validate.py` (`seed = 2026`) and verified in CI on every push.
Checks compare `engnumeric` (pure-NumPy core) against exact algebraic/analytical identities, `scipy`/`LAPACK`/`HiGHS`
reference solvers, theoretical asymptotic convergence orders, and physical invariance/conservation laws.

**400 / 400 automated verification checks pass across 15 domains.**

## Summary by Domain

| Domain | Checks Passed | Status |
|---|---:|:-:|
| Floating point | `26 / 26` | PASS |
| Roots of equations | `36 / 36` | PASS |
| Linear systems: direct methods | `33 / 33` | PASS |
| Iterative methods | `26 / 26` | PASS |
| Eigenvalues and the SVD | `27 / 27` | PASS |
| Interpolation and approximation | `29 / 29` | PASS |
| Quadrature | `28 / 28` | PASS |
| Differentiation | `16 / 16` | PASS |
| Initial-value problems | `42 / 42` | PASS |
| Boundary-value problems | `12 / 12` | PASS |
| Partial differential equations | `30 / 30` | PASS |
| Finite elements | `25 / 25` | PASS |
| Optimisation | `43 / 43` | PASS |
| Fourier analysis | `20 / 20` | PASS |
| Invariance, parity and preconditioning | `7 / 7` | PASS |

## Floating point

| Check | Reference | engnumeric | Expected | Result |
|---|---|---|---|:-:|
| machine epsilon of double found by halving | IEEE 754: 2^-52 | 2.220446049e-16 | 2.220446049e-16 | pass |
| machine epsilon of single | IEEE 754: 2^-23 | 1.192092896e-07 | 1.192092896e-07 | pass |
| unit roundoff u = eps/2 | definition | 1.110223025e-16 | 1.110223025e-16 | pass |
| -2.5 = -1.25 x 2^1: sign 1, exponent 1, fraction 2^50 | IEEE 754 layout | 3 | 3 | pass |
| compose inverts decompose | identity | 2.5 | 2.5 | pass |
| 0.1 is stored as 0.1000000000000000055511151231257827... | exact binary value | 5.551115123e-18 | 5.551115123e-18 | pass |
| smallest subnormal 2^-1074 is classified subnormal | IEEE 754 | 1 | 1 | pass |
| ulp(1) = eps | definition | 2.220446049e-16 | 2.220446049e-16 | pass |
| ulp(2^10) = 2^10 eps | scaling | 2.273736754e-13 | 2.273736754e-13 | pass |
| 0.1 + 0.2 is one ulp away from 0.3 | classic | 1 | 1 | pass |
| summing 10^6 copies of 0.1: naive error ~ 1e-6 | error ~ n u sum | 1 | 1 | pass |
| ... Kahan summation is correctly rounded | error bound 2u independent of n | 0 | 0 | pass |
| ... pairwise summation is 1000x better than naive | error ~ log2(n) u | 1 | 1 | pass |
| Kahan fails on [1, 1e100, 1, -1e100] | known limitation | 0 | 0 | pass |
| ... Neumaier's variant gets 2 | Neumaier 1974 | 2 | 2 | pass |
| x^2 + 1e8 x + 1: the naive formula loses the small root (relative error > 1 %) | cancellation | 1 | 1 | pass |
| ... the stable formula gets it to full precision | Vieta: x2 = c/q | -1e-08 | -1e-08 | pass |
| log-sum-exp of [1000, 1000] = 1000 + ln 2 without overflow | shift by the maximum | 1000.693147 | 1000.693147 | pass |
| softmax sums to 1 for huge inputs | identity | 1 | 1 | pass |
| variance of 1e9 + [4, 7, 13, 16]: textbook one-pass formula is wrong | cancellation (true 30) | 1 | 1 | pass |
| ... Welford's algorithm gives 30 | Welford 1962 | 30 | 30 | pass |
| condition number of sqrt is 1/2 | ∣x f'/f∣ | 0.5000000001 | 0.5 | pass |
| condition number of log near 1 is 1/∣log x∣ (large) | ∣x f'/f∣ | 1000.499917 | 1000.499917 | pass |
| condition number of exp at x = 50 is 50 | ∣x f'/f∣ | 50 | 50 | pass |
| Richardson turns an O(h) forward difference into O(h^2) | error 0.052 -> 0.0008 | 0.0008653257155 | 0 | pass |
| Aitken's delta^2 accelerates x = cos x: >100x smaller error from the same iterates | Aitken 1926 | 1 | 1 | pass |

## Roots of equations

| Check | Reference | engnumeric | Expected | Result |
|---|---|---|---|:-:|
| Newton's cubic x^3 - 2x - 5: root | Wallis/Newton; SciPy brentq | 2.094551482 | 2.094551482 | pass |
| bisection agrees | SciPy brentq | 2.094551482 | 2.094551482 | pass |
| bisection needs ceil(log2(1/tol)) iterations | (b - a)/2^k < tol | 40 | 40 | pass |
| bisection error halves per step on average (log2 error slope -1) | theory: linear, ratio 1/2 | -1.002527389 | -1 | pass |
| Brent agrees with SciPy's brentq | SciPy | 2.094551482 | 2.094551482 | pass |
| Brent needs fewer than 12 function iterations | superlinear | 1 | 1 | pass |
| regula falsi on x^10 - 1 stalls with one end fixed (> 100 iterations) | known weakness | 1 | 1 | pass |
| ... the Illinois modification converges in under 25 | Dowell & Jarratt 1971 | 1 | 1 | pass |
| ... to the root 1 | exact | 1 | 1 | pass |
| secant order is the golden ratio 1.618 | theory | 1.52705843 | 1.618033989 | pass |
| Newton order is 2 at a simple root | theory | 1.919437931 | 2 | pass |
| Halley order is 3 | theory | 2.989260997 | 3 | pass |
| Steffensen (no derivative) order is 2 | theory | 1.800565383 | 2 | pass |
| Newton at a double root converges only linearly, ratio 1/2 | theory: (m - 1)/m | 0.500423483 | 0.5 | pass |
| ... multiplicity m = 2 restores quadratic convergence (5 iterations) | modified Newton | 1 | 1 | pass |
| fixed point of cos x (Dottie number) | 0.7390851332151607 | 0.7390851332 | 0.7390851332 | pass |
| ... Aitken/Steffensen acceleration cuts the iterations by 10x | linear -> quadratic | 1 | 1 | pass |
| Mueller finds the complex root of z^2 + 1 from real starts | ∣root∣ = 1, root = +-i | 0 | 0 | pass |
| Horner value equals polyval | NumPy | 9.4652 | 9.4652 | pass |
| Horner derivative equals polyder | NumPy | 18.294 | 18.294 | pass |
| deflation of (x-1)(x-2)(x-3) by 3 leaves x^2 - 3x + 2 | synthetic division | 0 | 0 | pass |
| Laguerre with deflation and polishing: all 8 roots of a random polynomial | numpy.roots | 1.122643557e-15 | 0 | pass |
| Durand-Kerner: the same roots | numpy.roots | 1.127095112e-15 | 0 | pass |
| companion matrix eigenvalues are the roots | Frobenius | 0 | 0 | pass |
| Wilkinson's polynomial: coefficient of x^19 is -210 | exact | -210 | -210 | pass |
| ... condition number of the root 15 is about 5e13 | Wilkinson 1959 / Gautschi | 5.034796316e+13 | 5.4e+13 | pass |
| ... perturbing that coefficient by 2^-23 makes roots complex (imag parts ~ 2.8) | Wilkinson's classic | 2.812627299 | 2.81 | pass |
| ... backward error of computed roots is at the level of eps | backward stability | 2.438918474e-17 | 0 | pass |
| Newton for a circle and a parabola | SciPy fsolve | 0 | 0 | pass |
| ... with a finite-difference Jacobian | SciPy fsolve | 2.220446049e-16 | 0 | pass |
| ... quadratic convergence: residual order 2 | theory | 1.958152653 | 2 | pass |
| Broyden reaches the same solution | SciPy fsolve | 2.220446049e-16 | 0 | pass |
| ... superlinearly (order between 1 and 2) | Dennis & More 1974 | 1.160017734 | 1.5 | pass |
| Newton without line search diverges on atan x from x0 = 2 (and says so) | ∣x0∣ > 1.39 diverges | 1 | 1 | pass |
| ... homotopy continuation reaches the root 0 | continuation | 0 | 0 | pass |
| Durand-Kerner simultaneous iteration ('durand_kerner') recovers cubic roots {1, 2, 3} | Weierstrass iteration | 0 | 0 | pass |

## Linear systems: direct methods

| Check | Reference | engnumeric | Expected | Result |
|---|---|---|---|:-:|
| LU with partial pivoting solves a random 50 x 50 system | numpy.linalg.solve | 9.880984919e-15 | 0 | pass |
| PA = LU | identity | 3.108624469e-15 | 0 | pass |
| partial pivoting keeps multipliers ∣l_ij∣ <= 1 | by construction | 1 | 1 | pass |
| complete pivoting: PAQ = LU | identity | 1.776356839e-15 | 0 | pass |
| complete pivoting solves the system | numpy | 7.105427358e-15 | 0 | pass |
| elimination without pivoting fails on a zero pivot | exact | 1 | 1 | pass |
| tiny pivot 1e-20 without pivoting: x1 = 0 instead of 1 | Forsythe-Moler example | 0 | 0 | pass |
| ... with partial pivoting x1 = 1 | exact 1/(1 - 1e-20) | 1 | 1 | pass |
| Wilkinson's matrix: growth factor 2^(n-1) with partial pivoting (n = 30) | Wilkinson 1961 | 536870912 | 536870912 | pass |
| ... complete pivoting keeps the growth at 2 | Wilkinson's bound | 2 | 2 | pass |
| determinant from the LU pivots | numpy.linalg.det | -729.5992425 | -729.5992425 | pass |
| inverse by LU | numpy.linalg.inv | 1.33226763e-15 | 0 | pass |
| Cholesky factor | numpy.linalg.cholesky | 8.881784197e-16 | 0 | pass |
| Cholesky solve | SciPy cho_solve | 1.387778781e-17 | 0 | pass |
| Cholesky detects an indefinite matrix | positive-definiteness test | 1 | 1 | pass |
| LDL^T reconstructs a symmetric indefinite matrix | identity | 3.04645198e-12 | 0 | pass |
| ... the signs of D give the inertia (Sylvester) | numpy eigvalsh | 9 | 9 | pass |
| Thomas algorithm on the 1-D Laplacian | numpy.linalg.solve | 2.273736754e-13 | 0 | pass |
| banded elimination (bandwidth 2) | numpy.linalg.solve | 3.330669074e-16 | 0 | pass |
| 1-norm condition number | numpy.linalg.cond | 138.2644633 | 138.2644633 | pass |
| Hager-Higham estimate of cond_1 of the Hilbert matrix (n = 8) | exact 3.39e10 | 3.387279073e+10 | 3.387279238e+10 | pass |
| ... on 20 random matrices the estimate is within a factor 3 (never above) | Higham 1988 | 1 | 1 | pass |
| Hilbert n = 12: forward error ~ cond x eps is large (> 1e-4) | cond_2 = 1.7e16 | 1 | 1 | pass |
| ... but the backward error is at machine precision (LU is backward stable) | Wilkinson | 6.906376181e-17 | 0 | pass |
| iterative refinement never makes the forward error worse (Hilbert n = 8) | Skeel 1980 | 1 | 1 | pass |
| ... and improves it by >100x where extended precision exists | mixed-precision refinement | 1 | 1 | pass |
| Householder QR reconstructs A | identity | 3.774758284e-15 | 0 | pass |
| ... Q is orthogonal to machine precision | ∣∣Q^T Q - I∣∣ | 8.881784197e-16 | 0 | pass |
| Givens QR: same R up to signs | uniqueness of QR | 4.440892099e-15 | 0 | pass |
| classical Gram-Schmidt loses orthogonality (kappa = 1e7): loss > 1e-3 | ~ eps kappa^2 | 1 | 1 | pass |
| ... modified Gram-Schmidt keeps it to ~ eps kappa (< 1e-7) | Bjorck 1967 | 1 | 1 | pass |
| least squares by QR | numpy.linalg.lstsq | 4.024558464e-16 | 0 | pass |
| normal equations square the condition number: error >1000x that of QR (kappa = 1e7) | Golub 1965 | 1 | 1 | pass |

## Iterative methods

| Check | Reference | engnumeric | Expected | Result |
|---|---|---|---|:-:|
| Jacobi spectral radius for the 1-D Poisson matrix | cos(pi h), h = 1/(n+1) | 0.9948693234 | 0.9948693234 | pass |
| Gauss-Seidel spectral radius is rho_J^2 | Stein-Rosenberg / consistent ordering | 0.9897649706 | 0.9897649706 | pass |
| SOR at the optimal omega has spectral radius omega - 1 | Young 1950 | 0.8162528057 | 0.8162527563 | pass |
| optimal SOR needs >10x fewer iterations than Gauss-Seidel (n = 30) | O(n) vs O(n^2) | 1 | 1 | pass |
| Jacobi on a diagonally dominant system | numpy.linalg.solve | 8.855763345e-15 | 0 | pass |
| CG on the 1-D Poisson matrix (n = 50) terminates within n steps | finite termination | 1 | 1 | pass |
| ... with the right solution | numpy.linalg.solve | 2.50111043e-12 | 0 | pass |
| CG iterations within the bound 0.5 sqrt(kappa) ln(2/tol) (2-D Poisson) | Kaniel / Luenberger | 1 | 1 | pass |
| incomplete-Cholesky preconditioning cuts the CG iterations by more than 40 % | Meijerink & van der Vorst 1977 | 1 | 1 | pass |
| ... to the same solution | numpy.linalg.solve | 2.107166111e-08 | 0 | pass |
| IC(0) of a tridiagonal matrix is its exact Cholesky factor (no fill-in to drop) | numpy.linalg.cholesky | 0 | 0 | pass |
| full GMRES on a nonsymmetric convection-diffusion matrix | numpy.linalg.solve | 7.105427358e-15 | 0 | pass |
| ... terminates within n iterations | Saad & Schultz 1986 | 1 | 1 | pass |
| ... with a monotonically non-increasing residual | minimal residual property | 1 | 1 | pass |
| restarted GMRES(10) also converges (more iterations) | numpy.linalg.solve | 1.153432905e-09 | 0 | pass |
| BiCGSTAB on the same system | numpy.linalg.solve | 9.232614673e-13 | 0 | pass |
| multigrid V(2,2): convergence factor per cycle below 0.2 | Brandt; Trottenberg et al. | 1 | 1 | pass |
| ... and independent of the grid (n = 15, 31, 63) | h-independent convergence | 0.02160472359 | 0 | pass |
| multigrid solution equals the direct solution (2-D, n = 15) | numpy.linalg.solve | 1.358288482e-15 | 0 | pass |
| 5-point Laplacian by multigrid: discretisation error falls 4x per halving of h | second order | 4.00144626 | 4 | pass |
| 1-D multigrid converges to the exact parabola x(1 - x)/2 at the nodes | 2nd-order FD exact for quadratics | 1.186550858e-15 | 0 | pass |
| Full Multigrid (1 cycle/level) on 63x63 2-D Poisson reaches discretization accuracy | Briggs et al. 2000 | 3.239140112e-05 | 0 | pass |
| Full Multigrid (1-D, n = 63, 2 cycles/level) matches exact quadratic u = x(1-x)/2 | exact discrete | 9.175154689e-07 | 0 | pass |
| right-preconditioned GMRES accelerates badly scaled nonsymmetric system | iters_prec < 0.5 iters_unprec | 1 | 1 | pass |
| right-preconditioned BiCGSTAB matches direct LU solve to 10^-10 | van der Vorst 1992 | 2.497292156e-11 | 0 | pass |
| iteration_matrix accepts 'gauss_seidel' and matches 'gauss-seidel' identically | API normalization | 0 | 0 | pass |

## Eigenvalues and the SVD

| Check | Reference | engnumeric | Expected | Result |
|---|---|---|---|:-:|
| every eigenvalue lies in a Gershgorin disc | Gershgorin 1931 | 1 | 1 | pass |
| power iteration finds the dominant eigenvalue 10 | known spectrum | 10 | 10 | pass |
| ... Rayleigh-quotient error ratio per step tends to (lambda_2/lambda_1)^2 = 0.81 | symmetric case | 0.8146558435 | 0.81 | pass |
| inverse iteration finds the eigenvalue nearest the shift | numpy | 0.7013459416 | 0.7013459416 | pass |
| Rayleigh-quotient iteration converges to an eigenvalue | numpy | 3.108624469e-15 | 0 | pass |
| ... cubically (observed order at least 2.5 on the final steps) | Parlett | 1 | 1 | pass |
| Hessenberg reduction: A = Q H Q^T | similarity | 2.51014487e-15 | 0 | pass |
| ... H is zero below the subdiagonal and Q orthogonal | construction | 8.881784197e-16 | 0 | pass |
| shifted QR algorithm: all eigenvalues of a random nonsymmetric 20 x 20 (complex pairs included) | numpy.linalg.eigvals | 2.528214537e-14 | 0 | pass |
| ... fewer than 4 QR steps per eigenvalue on average | Wilkinson shift, quadratic convergence | 1 | 1 | pass |
| symmetric 20 x 20 by the QR algorithm | numpy.linalg.eigvalsh | 2.309263891e-14 | 0 | pass |
| unshifted QR converges, but linearly: >5x the steps of the shifted algorithm | ratios ∣lambda_{i+1}/lambda_i∣ | 1 | 1 | pass |
| ... to the same eigenvalues 1..5 | exact | 1.731947918e-14 | 0 | pass |
| Jacobi's method: eigenvalues | numpy.linalg.eigvalsh | 2.842170943e-14 | 0 | pass |
| ... orthonormal eigenvectors satisfying S V = V Lambda | definition | 1.509903313e-14 | 0 | pass |
| ... off-diagonal norm falls quadratically in the last sweeps | Henrici / Schonhage | 1 | 1 | pass |
| one-sided Jacobi SVD: singular values | numpy.linalg.svd | 5.329070518e-15 | 0 | pass |
| ... reconstructs A with orthonormal U and V | A = U S V^T | 9.325873407e-15 | 0 | pass |
| ... and a wide matrix (via the transpose) | numpy | 5.773159728e-15 | 0 | pass |
| 2-norm condition number from the SVD | numpy.linalg.cond | 14951058.64 | 14951058.64 | pass |
| pseudoinverse of a rank-3 10 x 7 matrix | numpy.linalg.pinv | 2.636779683e-16 | 0 | pass |
| Eckart-Young: ∣∣A - A_3∣∣_2 = sigma_4 | Eckart & Young 1936 | 4.278333537 | 4.278333537 | pass |
| PCA recovers the principal axis at 0.5 rad | construction | 0.001043600775 | 0 | pass |
| ... explained-variance ratio 9/10 | variances 9 and 1 | 0.9069698836 | 0.9 | pass |
| QR-preconditioned tall SVD (120x8) reconstructs A to machine precision | Drmac & Veselic 2008 | 1.114313058e-14 | 0 | pass |
| QR-preconditioned wide SVD (7x110) matches LAPACK singular values | scipy.linalg.svdvals | 7.105427358e-15 | 0 | pass |
| tall-matrix PCA preserves total sample covariance trace | sum(var) == tr(cov) | 37.55403717 | 37.55403717 | pass |

## Interpolation and approximation

| Check | Reference | engnumeric | Expected | Result |
|---|---|---|---|:-:|
| Newton divided differences reproduce a quartic from 5 points | uniqueness of the interpolant | 2.273736754e-13 | 0 | pass |
| barycentric form gives the same polynomial | Berrut & Trefethen 2004 | 4.547473509e-13 | 0 | pass |
| Runge's function: equispaced interpolation of degree 20 has error > 50 | Runge 1901 | 1 | 1 | pass |
| ... Chebyshev points of the same degree: error < 0.02 | Chebyshev | 1 | 1 | pass |
| ... Chebyshev error falls geometrically with rate rho = (1 + sqrt 26)/5 (Bernstein ellipse) | Trefethen, ATAP ch. 8 | 0.1987978104 | 0.1986901103 | pass |
| Lebesgue constant of 20 Chebyshev points below (2/pi) ln(n) + 1 | Rivlin | 1 | 1 | pass |
| Lebesgue constant of 20 equispaced points exceeds 1e3 | ~ 2^n / (e n ln n) | 1 | 1 | pass |
| Chebyshev series of exp: Clenshaw evaluation equals numpy.polynomial.chebyshev | chebval | 4.440892099e-16 | 0 | pass |
| ... coefficients are 2 I_k(1) (modified Bessel), to 1e-15 | exact: c_1 = 2 I_1(1) = 1.13031820798 | 1.130318208 | 1.130318208 | pass |
| ... 16 terms represent exp to machine precision | geometric decay | 3.330669074e-15 | 0 | pass |
| cubic spline, natural end conditions | SciPy CubicSpline | 4.440892099e-16 | 0 | pass |
| cubic spline, not-a-knot end conditions | SciPy CubicSpline | 4.440892099e-16 | 0 | pass |
| cubic spline, clamped end conditions | SciPy CubicSpline | 3.330669074e-16 | 0 | pass |
| cubic spline, periodic end conditions | SciPy CubicSpline | 3.330669074e-16 | 0 | pass |
| clamped spline error is O(h^4): falls 16x per halving | Hall & Meyer 1976 | 16.07633547 | 16 | pass |
| ... derivative of the spline also converges (error < 1e-4 at h = 0.075) | O(h^3) | 3.376808201e-06 | 0 | pass |
| exact integral of a spline | SciPy CubicSpline.integrate | 0.7624032967 | 0.7624032967 | pass |
| B-spline basis is a partition of unity | de Boor | 2.220446049e-16 | 0 | pass |
| B-spline curve by Cox-de Boor | SciPy BSpline | 2.775557562e-16 | 0 | pass |
| PCHIP | SciPy PchipInterpolator | 1.776356839e-15 | 0 | pass |
| ... monotone data give a monotone interpolant (no overshoot) | Fritsch & Carlson 1980 | 1 | 1 | pass |
| ... while the natural cubic spline overshoots the step | Gibbs-like oscillation | 1 | 1 | pass |
| Remez: best cubic approximation to x^4 on [-1, 1] has error 1/8 | Chebyshev: x^4 - T_4/8 | 0.125 | 0.125 | pass |
| ... for exp (degree 5) the error equioscillates: max ∣error∣ = ∣E∣ | Chebyshev alternation theorem | 4.520551087e-05 | 4.520551087e-05 | pass |
| ... minimax error is below the Chebyshev interpolant's, and within 1 + Lambda of it | near-best approximation | 1 | 1 | pass |
| RBF (multiquadric) interpolates the scattered data exactly | interpolation conditions | 6.848688283e-15 | 0 | pass |
| RBF (gaussian) interpolates the scattered data exactly | interpolation conditions | 5.846018114e-15 | 0 | pass |
| RBF (thin_plate) interpolates the scattered data exactly | interpolation conditions | 6.661338148e-16 | 0 | pass |
| thin-plate RBF reproduces a linear function everywhere (polynomial precision) | Duchon 1977 | 1.776356839e-15 | 0 | pass |

## Quadrature

| Check | Reference | engnumeric | Expected | Result |
|---|---|---|---|:-:|
| composite trapezoid rule is second order | error ratio 4 per halving | 3.999804707 | 4 | pass |
| composite Simpson is fourth order | error ratio 16 | 15.99442162 | 16 | pass |
| Simpson is exact for cubics | degree of precision 3 | 0 | 0 | pass |
| Romberg (8 levels) for the integral of e^x on [0, 1] | exact e - 1 | 1.718281828 | 1.718281828 | pass |
| Golub-Welsch Gauss-legendre nodes and weights (n = 12) | numpy leggauss | 3.093571166e-14 | 0 | pass |
| Golub-Welsch Gauss-hermite nodes and weights (n = 12) | numpy hermgauss | 2.529707281e-12 | 0 | pass |
| Golub-Welsch Gauss-laguerre nodes and weights (n = 12) | numpy laggauss | 1.396367143e-10 | 0 | pass |
| Gauss-Chebyshev nodes are cos((2k-1) pi / 2n), weights pi/n | closed form | 2.553512957e-15 | 0 | pass |
| 5-point Gauss-Legendre integrates x^8 exactly | degree 2n - 1 = 9 | 0.2222222222 | 0.2222222222 | pass |
| ... but not x^10 | degree 2n - 1 is sharp | 1 | 1 | pass |
| 3-point Gauss-Laguerre: integral of x^5 e^-x = 5! = 120 | exact | 120 | 120 | pass |
| Gauss-Kronrod 15 is exact for x^22 | degree 3n + 1 = 22 | 0.08695652174 | 0.08695652174 | pass |
| adaptive Gauss-Kronrod on a sharp peak | exact 100 (atan 70 + atan 30) | 309.3986915 | 309.3986915 | pass |
| ... the error estimate is honest (actual error below it) | QUADPACK strategy | 1 | 1 | pass |
| ... agrees with SciPy's QUADPACK | scipy.integrate.quad | 309.3986915 | 309.3986915 | pass |
| adaptive Simpson on sqrt(x) over [0, 1] | exact 2/3 | 0.6666666667 | 0.6666666667 | pass |
| Clenshaw-Curtis (n = 16) for e^x on [0, 1] | exact | 1.718281828 | 1.718281828 | pass |
| ... odd n works too | exact | 0.9092974268 | 0.9092974268 | pass |
| tanh-sinh: integral of log x on [0, 1] (endpoint singularity) | exact -1 | -1 | -1 | pass |
| tanh-sinh: integral of 1/sqrt(x) on [0, 1] | exact 2 | 2 | 2 | pass |
| tanh-sinh: quarter circle sqrt(1 - x^2) (infinite derivative at 1) | exact pi/4 | 0.7853981634 | 0.7853981634 | pass |
| ... where Gauss-Legendre with 20 points manages only 1e-5 | algebraic endpoint behaviour | 1 | 1 | pass |
| semi-infinite: integral of e^(-x^2) over [0, inf) | exact sqrt(pi)/2 | 0.8862269255 | 0.8862269255 | pass |
| tensor Gauss rule in 2-D: x^3 y^5 on [0,1] x [0,2] | exact 1/4 x 64/6 | 2.666666667 | 2.666666667 | pass |
| van der Corput sequence starts 1/2, 1/4, 3/4, 1/8 | radical inverse | 0 | 0 | pass |
| Monte Carlo error falls like 1/sqrt(N): 100x the points, 10x less error (5-D) | central limit theorem | 9.338917476 | 10 | pass |
| quasi-Monte Carlo error falls faster than 1/sqrt(N): >6x for 16x the points (MC: 4x) | Koksma-Hlawka: ~ (log N)^d / N | 1 | 1 | pass |
| ... and is below Monte Carlo's standard error at N = 2^14 | 5-D product integrand | 1 | 1 | pass |

## Differentiation

| Check | Reference | engnumeric | Expected | Result |
|---|---|---|---|:-:|
| Fornberg weights: 3-point second derivative [1, -2, 1] | classic stencil | 0 | 0 | pass |
| Fornberg weights: 5-point first derivative [1/12, -2/3, 0, 2/3, -1/12] | classic stencil | 0 | 0 | pass |
| Fornberg weights on an uneven stencil are exact for quadratics | polynomial exactness | 0.6 | 0.6 | pass |
| forward difference is first order | error ratio 2 per halving | 2.003340288 | 2 | pass |
| central difference is second order | error ratio 4 | 4.000015016 | 4 | pass |
| 5-point central difference is fourth order | error ratio 16 | 16.01429197 | 16 | pass |
| central difference: the best step is near eps^(1/3) ~ 6e-6 (truncation vs round-off) | optimal step | -5.5 | -5.217853258 | pass |
| ... and the best achievable error is ~ eps^(2/3), about 1e-11 | round-off floor | 1 | 1 | pass |
| Richardson extrapolation of central differences | exact cos(1) | 0.5403023059 | 0.5403023059 | pass |
| complex step on the Squire-Trapp function at h = 1e-20 | Squire & Trapp 1998: 4.05342789389862 | 4.053427894 | 4.053427894 | pass |
| ... accurate to 1e-14 for every step from 1e-150 to 1e-8 (no cancellation) | no subtraction | 2.191178536e-16 | 0 | pass |
| ... while central differences with h < 1e-12 lose all accuracy (>1e-4 relative) | cancellation | 1 | 1 | pass |
| forward-mode AD (dual numbers) on the same function | exact to rounding | 4.053427894 | 4.053427894 | pass |
| reverse-mode AD gradient of Rosenbrock's function | analytic gradient | 2.842170943e-14 | 0 | pass |
| ... forward-mode gives the same gradient | analytic gradient | 2.842170943e-14 | 0 | pass |
| forward-mode Jacobian of a 2 x 2 map | analytic [[2xy, x^2], [5, cos y]] | 0 | 0 | pass |

## Initial-value problems

| Check | Reference | engnumeric | Expected | Result |
|---|---|---|---|:-:|
| every tableau satisfies the Butcher order conditions up to its order | Butcher 1963 | 1.110223025e-16 | 0 | pass |
| ... and RK4 violates none of order 5's predecessors but is not order 5 (b.c^4 != 1/5) | order barrier | 1 | 1 | pass |
| euler: measured order | theory: 1 | 0.9991609046 | 1 | pass |
| heun: measured order | theory: 2 | 2.005638235 | 2 | pass |
| midpoint: measured order | theory: 2 | 1.969526058 | 2 | pass |
| ralston: measured order | theory: 2 | 2.02168111 | 2 | pass |
| rk3: measured order | theory: 3 | 2.990633327 | 3 | pass |
| rk4: measured order | theory: 4 | 4.005435421 | 4 | pass |
| rk38: measured order | theory: 4 | 3.961777857 | 4 | pass |
| backward_euler (implicit RK with Newton): measured order | theory: 1 | 1.003647164 | 1 | pass |
| implicit_midpoint (implicit RK with Newton): measured order | theory: 2 | 2.001599707 | 2 | pass |
| gauss4 (implicit RK with Newton): measured order | theory: 4 | 4.002469231 | 4 | pass |
| radau5 (implicit RK with Newton): measured order | theory: 5 | 5.014300605 | 5 | pass |
| BDF1: measured order | theory: 1 | 1.000402335 | 1 | pass |
| BDF2: measured order | theory: 2 | 2.000645057 | 2 | pass |
| BDF3: measured order | theory: 3 | 3.146225274 | 3 | pass |
| BDF4: measured order | theory: 4 | 4.076047618 | 4 | pass |
| Adams-Bashforth-Moulton PECE: measured order | theory: 4 | 4.065433336 | 4 | pass |
| implicit trapezoidal rule: measured order | theory: 2 | 2.00001856 | 2 | pass |
| RK4 stability function is the degree-4 Taylor polynomial of e^z | 1 + z + z^2/2 + z^3/6 + z^4/24 | 1.241267077e-16 | 0 | pass |
| RK4 is stable on the negative real axis down to z = -2.785 | classical value | -2.785293563 | -2.785293563 | pass |
| Gauss and Radau IIA methods are A-stable; explicit methods are not | Ehle 1969 | 1 | 1 | pass |
| Radau IIA and backward Euler are L-stable (R(-inf) = 0); Gauss is not (∣R(-inf)∣ = 1) | Hairer & Wanner | 1.600053423e-11 | 0 | pass |
| BDF2's boundary locus stays in the right half-plane (A-stable) | Dahlquist barrier: order 2 | 8.326672685e-17 | 0 | pass |
| BDF3's boundary locus enters the left half-plane (only A(alpha)-stable) | Dahlquist's second barrier | 1 | 1 | pass |
| stiff test y' = -1000 (y - cos t) - sin t: explicit Euler at h = 0.0025 (> 2/1000) blows up | stability limit h < 0.002 | 1 | 1 | pass |
| ... backward Euler at h = 0.05 tracks cos t | L-stable | 0.5402884301 | 0.5403023059 | pass |
| ... the adaptive explicit solver's steps are pinned at its stability limit 3.3/∣lambda∣ | stiffness: stability, not accuracy, sets h | 0.003275062864 | 0.0033 | pass |
| Robertson's stiff chemical kinetics to t = 40 by BDF2 (h = 0.01) | SciPy Radau (tight tolerances): y1 = 0.7158 | 0.7158270082 | 0.7158270687 | pass |
| ... the fast intermediate y2 = 9.185e-6 | SciPy Radau | 9.185532413e-06 | 9.185534765e-06 | pass |
| ... and mass is conserved (y1 + y2 + y3 = 1) | linear invariant | 1 | 1 | pass |
| Dormand-Prince on Lotka-Volterra agrees with SciPy to the requested tolerance (1e-9) | scipy solve_ivp | 2.091040063e-09 | 0 | pass |
| ... tolerance proportionality: slope of log(error) against log(tolerance) over 1e-4..1e-10 | PI step control (ideal slope 1) | 1.026292676 | 1 | pass |
| event location: a projectile launched at 20 m/s lands at t = 2 v0/g | exact 4.0775 s | 4.077471967 | 4.077471967 | pass |
| Kepler orbit (e = 0.5) for 50 periods: Stormer-Verlet energy error stays bounded | symplectic: no drift | 1 | 1 | pass |
| ... while Heun's method of the same order drifts linearly (10x from 5 to 50 periods) | non-symplectic drift | 11.7345068 | 10 | pass |
| ... ending >10x above Verlet's bounded error | Hairer, Lubich & Wanner | 1 | 1 | pass |
| symplectic Euler preserves phase-space area (det of the one-step map = 1) | symplecticity | 1 | 1 | pass |
| BDF5 fifth-order convergence ratio on y' = -y (32x per step halving) | order 5 -> 32 | 29.49027602 | 32 | pass |
| BDF6 sixth-order accuracy at h = 0.05 on y' = -y | Gear 1971 | 6.724059087e-10 | 0 | pass |
| adaptive Radau IIA on stiff Robertson kinetics over [0, 10^5] matches SciPy Radau | Hairer & Wanner IV.8 | 5.293716854e-13 | 0 | pass |
| ... adaptive Radau IIA conserves Robertson total mass to t = 10^5 in < 300 steps | y1 + y2 + y3 = 1 | 1 | 1 | pass |

## Boundary-value problems

| Check | Reference | engnumeric | Expected | Result |
|---|---|---|---|:-:|
| finite differences for y'' = -pi^2 sin(pi x) are second order | error ratio 4 | 4.003704493 | 4 | pass |
| Robin conditions by ghost points: y'' = 2, y'(0) = 0, y(1) + y'(1) = 6 gives y = x^2 + 3 exactly | exact for quadratics | 3.108624469e-15 | 0 | pass |
| Bratu's problem y'' + e^y = 0 by nonlinear FD and Newton (lower branch) | closed form via theta = sqrt 2 cosh(theta/4) | 3.55758427e-07 | 0 | pass |
| ... Newton converges quadratically (4-6 iterations) | theory | 1 | 1 | pass |
| ... the shooting method finds the same initial slope | closed form: y'(0) = theta tanh(theta/4) | 0.5493527288 | 0.5493527288 | pass |
| Sturm-Liouville -y'' = lambda y: FD eigenvalues equal (4/h^2) sin^2(m pi h/2) exactly | discrete spectrum | 1.080024958e-12 | 0 | pass |
| ... and approach (m pi)^2 with O(h^2) error (m = 1) | exact pi^2 | 9.866357859 | 9.869604401 | pass |
| Chebyshev collocation for u'' = e^(4x) on [-1, 1] with 17 points | Trefethen p13; LAPACK solve gives the same 2e-11 | 1.93485783e-11 | 0 | pass |
| ... while second-order FD on the same number of points errs by ~1e-2 | algebraic vs spectral | 1 | 1 | pass |
| Chebyshev differentiation matrix differentiates degree-5 polynomials exactly | exactness | 2.664535259e-15 | 0 | pass |
| fin with a fixed base and a convective tip (Dirichlet + Robin): converges to the exact fin solution | Incropera: cosh/sinh solution | 0.0006193583825 | 0 | pass |
| ... at second order | error ratio 4 | 3.999288155 | 4 | pass |

## Partial differential equations

| Check | Reference | engnumeric | Expected | Result |
|---|---|---|---|:-:|
| FTCS at r = 0.4 is stable and accurate | r <= 1/2 | 3.070929385e-05 | 0 | pass |
| FTCS at r = 0.6 amplifies 1e-8 noise by 1.42 per step (to > 10 in 66 steps) | von Neumann: ∣g∣ = ∣1 - 4r∣ = 1.42 | 1 | 1 | pass |
| Crank-Nicolson with dt proportional to dx is second order | error ratio 4 | 4.001908007 | 4 | pass |
| implicit Euler is first order in time | error ratio 2 | 1.973264025 | 2 | pass |
| implicit and Crank-Nicolson amplification factors satisfy ∣g∣ <= 1 for any r | unconditional stability | 1 | 1 | pass |
| ... but CN's g -> -1 for large r (the source of its oscillations) | (1 - 2r)/(1 + 2r) | -0.999900005 | -1 | pass |
| upwind damps a Fourier mode by exactly ∣g∣^n (linear scheme) | von Neumann | 0.4538046705 | 0.4538046705 | pass |
| upwind at Courant number 1 is an exact shift | characteristics on the grid | 1.314311348e-17 | 0 | pass |
| upwind is first order on a smooth wave | error ratio 2 | 1.952077052 | 2 | pass |
| Lax-Wendroff is second order | error ratio 4 | 3.998259731 | 4 | pass |
| flux limiters (minmod, superbee, van Leer, MC) and upwind are TVD on a square wave | Harten 1983; Sweby 1984 | 1 | 1 | pass |
| ... Lax-Wendroff is not: it oscillates and the total variation grows | Godunov's theorem | 1 | 1 | pass |
| ... superbee keeps the square wave sharper than minmod (L1 error) | compressive limiter | 1 | 1 | pass |
| finite-volume schemes conserve mass exactly | conservative form | 1.421085472e-14 | 0 | pass |
| wave equation at Courant number 1: exact on the grid after a full period | d'Alembert | 7.771561172e-16 | 0 | pass |
| ... at Courant number 1.05 the highest modes blow up | CFL condition | 1 | 1 | pass |
| ADI (Peaceman-Rachford): the discrete mode decays by exactly its amplification factor per step | ((1 - r lambda)/(1 + r lambda))^2 | 3.60822483e-16 | 0 | pass |
| ... close to the continuous decay exp(-2 pi^2 t) (spatial error ~ h^2) | exact PDE solution | 0.0002924928906 | 0 | pass |
| Laplace's equation: a harmonic boundary function is reproduced (multigrid) | discrete harmonic for quadratics | 2.312852132e-10 | 0 | pass |
| ... SOR with the optimal omega agrees | same discrete problem | 3.218556255e-10 | 0 | pass |
| Burgers shock (u_L = 1, u_R = 0) moves at the Rankine-Hugoniot speed 1/2 | s = (u_L + u_R)/2 | 0.55125 | 0.55 | pass |
| ... a rarefaction (u_L = 0, u_R = 1) fans out as u = (x - x0)/t | similarity solution | 0.01371271183 | 0 | pass |
| ... Godunov's method conserves the integral of u exactly (periodic) | conservation form | 0.5 | 0.5 | pass |
| Rannacher startup eliminates Crank-Nicolson negative undershoot on hot-spot impulse at r = 64 | Rannacher 1984 | 1 | 1 | pass |
| ... Rannacher-damped Crank-Nicolson retains second-order O(dt^2) temporal accuracy | error ratio ~ 4 | 3.874179706 | 4 | pass |
| inhomogeneous 2-D Poisson: SOR with residual stopping matches multigrid | same discrete solution | 7.831818527e-12 | 0 | pass |
| ... inhomogeneous 2-D SOR achieves true discrete residual below tolerance | ∣∣f + Lap U∣∣_2 < 10^-7 | 1.091738783e-08 | 0 | pass |
| 2-D Laplace Gauss-Seidel solver matches exact harmonic polynomial x^2 - y^2 | harmonic exactness | 3.318311736e-10 | 0 | pass |
| 2-D Laplace Jacobi solver matches multigrid discrete solution and requires ~2x GS sweeps | rho_GS = rho_J^2 | 1 | 1 | pass |
| advect accepts both 'van_leer' and 'van-leer' limiter names identically | API normalization | 0 | 0 | pass |

## Finite elements

| Check | Reference | engnumeric | Expected | Result |
|---|---|---|---|:-:|
| 1-D linear elements are exact at the nodes (-u'' = x^2) | Green's function argument | 6.938893904e-18 | 0 | pass |
| linear elements: L2 error O(h^2) | Aubin-Nitsche | 1.996357484 | 2 | pass |
| linear elements: H1 error O(h) | Cea's lemma | 0.9972196191 | 1 | pass |
| quadratic elements: L2 error O(h^3) | theory p + 1 | 2.99749906 | 3 | pass |
| quadratic elements: H1 error O(h^2) | theory p | 1.997616087 | 2 | pass |
| Neumann condition u'(1) = 1 with u(0) = 0 gives u = x | natural boundary condition | 0 | 0 | pass |
| Robin condition u'(1) + u(1) = 2 with u(0) = 0 gives u = x | exact | 0 | 0 | pass |
| variable conductivity k = 1 + x: u = ln(1 + x)/ln 2 | exact | 4.75469941e-06 | 0 | pass |
| cantilever with a tip load: deflection PL^3/3EI | beam theory | -2.25 | -2.25 | pass |
| cantilever under uniform load: tip deflection qL^4/8EI (3 elements, exact at nodes) | beam theory | -0.50625 | -0.50625 | pass |
| ... tip rotation qL^3/6EI | beam theory | -0.225 | -0.225 | pass |
| simply supported beam, uniform load: midspan deflection 5qL^4/384EI | beam theory | -0.052734375 | -0.052734375 | pass |
| ... reactions carry the total load | equilibrium | 300 | 300 | pass |
| three-bar truss: diagonal forces -1/sqrt(2), tie +1/2 | method of joints | 1.110223025e-16 | 0 | pass |
| ... vertical reactions sum to the load | equilibrium | 1 | 1 | pass |
| single bar: extension FL/EA | Hooke | 1.2 | 1.2 | pass |
| 2-D linear triangles for Poisson: nodal error O(h^2) | error ratio 4 | 4.00583578 | 4 | pass |
| patch test: a linear field is reproduced exactly | consistency of P1 elements | 1.705302566e-13 | 0 | pass |
| ... the stiffness matrix is symmetric with zero row sums (constants in its null space) | construction | 2.220446049e-16 | 0 | pass |
| cantilever natural frequencies: omega_n = (beta_n L)^2 sqrt(EI/rho A L^4), first three (20 elements) | 1.8751^2, 4.6941^2, 7.8548^2 | 1.636880971e-05 | 0 | pass |
| simply supported beam: omega_n = (n pi)^2 (20 elements) | exact | 3.402950146e-05 | 0 | pass |
| ... the frequency error of Hermite elements falls like h^4 (16x per halving) | consistent mass | 14.78036151 | 16 | pass |
| 2-D P1 FEM with variable conductivity kappa(x, y) passes linear patch test | exact linear field | 7.571721028e-14 | 0 | pass |
| 2-D P1 FEM Dunavant quadrature L2 error falls like h^2 (4x per halving) | Aubin-Nitsche O(h^2) | 3.937716801 | 4 | pass |
| 2-D P1 FEM Dunavant quadrature H1-seminorm error falls like h (2x per halving) | Cea's lemma O(h) | 1.984947559 | 2 | pass |

## Optimisation

| Check | Reference | engnumeric | Expected | Result |
|---|---|---|---|:-:|
| golden-section search | exact minimiser 2 | 2.000000009 | 2 | pass |
| ... the bracket shrinks by 0.618 per evaluation | log(tol/5)/log(0.618) | 42 | 42 | pass |
| Brent's parabolic minimiser (accuracy limited to ~sqrt(eps) by the flat minimum) | exact ln 4 | 1.386294361 | 1.386294361 | pass |
| ... in less than half the iterations of golden section | superlinear | 1 | 1 | pass |
| Wolfe line search: sufficient decrease and strong curvature conditions hold | Nocedal & Wright (3.7) | 1 | 1 | pass |
| steepest descent (exact steps, kappa = 10): f falls by ((kappa - 1)/(kappa + 1))^2 per step | Kantorovich bound 0.669 | 0.6694214876 | 0.6694214876 | pass |
| Newton (with line search) minimises Rosenbrock's function | (1, 1) | 0 | 0 | pass |
| ... converging quadratically at the end (observed order >= 1.8) | theory | 1 | 1 | pass |
| dogleg trust region reaches Rosenbrock's minimum (1, 1) | exact | 0 | 0 | pass |
| BFGS reaches Rosenbrock's minimum (1, 1) | exact | 4.440892099e-16 | 0 | pass |
| L-BFGS reaches Rosenbrock's minimum (1, 1) | exact | 3.762368195e-11 | 0 | pass |
| nonlinear CG (Polak-Ribiere+) reaches Rosenbrock's minimum (1, 1) | exact | 3.667089077e-09 | 0 | pass |
| nonlinear CG (Fletcher-Reeves) reaches Rosenbrock's minimum (1, 1) | exact | 8.123246298e-09 | 0 | pass |
| Nelder-Mead reaches Rosenbrock's minimum (1, 1) | exact | 3.702693707e-11 | 0 | pass |
| L-BFGS on the 100-dimensional Rosenbrock function | minimum at (1, ..., 1) | 2.338975902e-09 | 0 | pass |
| ... agrees with SciPy's L-BFGS-B | scipy.optimize.minimize | 6.397691467e-06 | 0 | pass |
| BFGS converges superlinearly (last gradient ratios -> 0) | Dennis-More | 1 | 1 | pass |
| Gauss-Newton exponential fit | scipy curve_fit | 2.067079841e-11 | 0 | pass |
| Levenberg-Marquardt from a poor start (a = 10, b = 1) | scipy curve_fit | 2.067057636e-11 | 0 | pass |
| quadratic penalty: violation falls like 1/mu (10x per outer step) | theory | 9.998875424 | 10 | pass |
| augmented Lagrangian: min x + y on x^2 + y^2 = 2 is (-1, -1) | exact | 1.57982849e-10 | 0 | pass |
| ... with multiplier 1/2 | KKT: 1 + 2 lambda x = 0 | 0.5 | 0.5 | pass |
| ... and a vanishing KKT residual | stationarity | 1.971255627e-10 | 0 | pass |
| augmented Lagrangian with an inequality: projection onto x + y <= 2 is (1, 1) | exact | 4.215126026e-10 | 0 | pass |
| ... active constraint with multiplier 2 | KKT | 1.999999999 | 2 | pass |
| SQP for the same equality-constrained problem | exact (-1, -1) | 2.220446049e-16 | 0 | pass |
| ... with the same multiplier 1/2 as the augmented Lagrangian | KKT | 0.5 | 0.5 | pass |
| ... converging quadratically (step order ~2) | Newton on the KKT system | 1.914575492 | 2 | pass |
| interior-point LP: Wyndor Glass problem, optimum (2, 6), z = 36 | Hillier & Lieberman | 2.51674237e-11 | 0 | pass |
| ... shadow prices (0, 1.5, 1) equal HiGHS's duals | scipy.optimize.linprog | 8.719469591e-12 | 0 | pass |
| ... duality gap falls superlinearly (> 50x per iteration at the end) | Mehrotra predictor-corrector | 1 | 1 | pass |
| random 15 x 25 LP: interior point matches HiGHS's optimal value | scipy.optimize.linprog | -17.21556203 | -17.21556203 | pass |
| differential evolution finds the global minimum of Rastrigin's function (3-D) | exact 0 at the origin | 9.876544027e-13 | 0 | pass |
| simulated annealing escapes the local minima of sin 3x + 0.1 (x - 1)^2 | global minimiser near 1.571 | 1.570737892 | 1.558385047 | pass |
| ... while BFGS from the same start stops in a local minimum | local method | 1 | 1 | pass |
| BFGS on a function with 1e-12 noise and an unreachable tolerance stops as 'stalled' instead of running to maxiter | stall detection | 1 | 1 | pass |
| ... at the minimiser to the accuracy the noise allows | exact (1, -2) | 1.716848518e-07 | 0 | pass |
| central-difference Hessian hess_fd matches exact Rosenbrock Hessian | O(h^2) central FD | 1.998680659e-06 | 0 | pass |
| derivative-free fallback trust-region minimizes Rosenbrock to [1, 1] | grad_fd + hess_fd | 4.188448477e-10 | 0 | pass |
| Gauss-Newton with jac=None finite-difference fallback recovers exact root [2, 4] | FD Jacobian QR | 0 | 0 | pass |
| Levenberg-Marquardt with jac=None finite-difference fallback minimizes Rosenbrock residual | FD Jacobian LM | 0 | 0 | pass |
| Augmented Lagrangian with analytic grad finds constrained minimum [1, 1] | x1 + x2 = 2 | 3.823839292e-10 | 0 | pass |
| Polak-Ribiere nonlinear CG ('PR') converges on anisotropic quadratic | exact minimum [1.5, -0.5] | 4.327019279e-09 | 0 | pass |

## Fourier analysis

| Check | Reference | engnumeric | Expected | Result |
|---|---|---|---|:-:|
| DFT from its definition | numpy.fft.fft | 2.361168498e-13 | 0 | pass |
| radix-2 Cooley-Tukey FFT (n = 64) | numpy.fft.fft | 7.324106878e-15 | 0 | pass |
| Bluestein's chirp-z FFT for n = 97 | numpy.fft.fft (relative) | 1.108927469e-15 | 0 | pass |
| Bluestein's chirp-z FFT for n = 100 | numpy.fft.fft (relative) | 1.25680684e-15 | 0 | pass |
| Bluestein's chirp-z FFT for n = 1000 | numpy.fft.fft (relative) | 1.236749951e-15 | 0 | pass |
| inverse FFT recovers the signal | identity | 1.023575053e-15 | 0 | pass |
| Parseval: sum ∣x∣^2 = sum ∣X∣^2 / n | Parseval | 108.1746624 | 108.1746624 | pass |
| frequency grid | numpy.fft.fftfreq | 0 | 0 | pass |
| amplitude spectrum: on-bin tones read their amplitudes exactly (2 at 50 Hz, 0.5 at 120 Hz) | coherent sampling | 1.054711873e-15 | 0 | pass |
| a tone between bins: the rectangular window under-reads by 36 % (scalloping loss) | sinc(1/2) = 2/pi | 0.6396805618 | 0.6366197724 | pass |
| ... the flat-top window reads it within 0.2 % | flat-top design | 1.997761475 | 2 | pass |
| ... Hann's leakage falls like 1/k^3 against the rectangular window's 1/k: ratio ~ k^2 (100x at 10.5 bins, 700x at 29.5) | sidelobe roll-off | 1 | 1 | pass |
| aliasing: 900 Hz sampled at 1 kHz appears at 100 Hz | folding | 100 | 100 | pass |
| ... and the spectrum shows it there | sampling theorem | 100 | 100 | pass |
| fast convolution by FFT | numpy.convolve | 1.065814104e-14 | 0 | pass |
| spectral derivative of exp(sin x) with 32 points | exact cos x exp(sin x), error ~1e-13 | 6.661338148e-15 | 0 | pass |
| ... second derivative | exact | 8.060219159e-14 | 0 | pass |
| periodic heat equation by Fourier modes: sin 3x decays as exp(-9 kappa t) | exact | 3.747002708e-16 | 0 | pass |
| Chebyshev coefficients by FFT equal those of the interpolant | numpy chebfit at the extrema | 7.02156432e-16 | 0 | pass |
| FFT operation count: n = 1024 needs 10 butterfly stages vs 1024^2 DFT multiply-adds | n log2 n | 10 | 10 | pass |

## Invariance, parity and preconditioning

| Check | Reference | engnumeric | Expected | Result |
|---|---|---|---|:-:|
| IEEE 754 ULP distance across zero (-subnormal to +subnormal) | exact bit lattice | 2 | 2 | pass |
| 2-D plane truss member forces invariant under 37 deg frame rotation | frame indifference | 7.105427358e-15 | 0 | pass |
| BFGS scale invariance under 10^6 objective rescaling | exact [1, 1] | 1.221263091e-10 | 0 | pass |
| IC(0) preconditioning speedup on 10^4-contrast heterogeneous diffusion | iters_IC < 0.25 iters_CG | 1 | 1 | pass |
| flux-limited advection signed-velocity reflection parity (+a vs -a) | exact reflection | 0 | 0 | pass |
| van Leer flux limiter is strictly TVD (TV(u^n) <= TV(u^0)) | Harten 1983 | 1 | 1 | pass |
| 24-entry METHODS_ATLAS resolves every module.function to a live callable | atlas integrity | 1 | 1 | pass |
