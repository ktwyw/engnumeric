# Theory notes

A compact map of the ideas behind each module, with the results the validation suite checks and where to read
more. The notebooks develop each topic in full.

## Errors, conditioning and stability (`floating`)

A double has a 53-bit significand; every operation is exact and then rounded, fl(x ∘ y) = (x ∘ y)(1 + δ) with
|δ| ≤ u = 2⁻⁵³. Two numbers separate every accuracy question: the **condition number** of the problem (how much
it amplifies relative perturbations of its data) and the **backward error** of the algorithm (the smallest
perturbation of the data for which the computed answer is exact). A backward-stable algorithm has backward
error O(u), and then forward error ≲ κ u. Cancellation, accumulation in sums (n u for naive summation, log n u
for pairwise, O(u) for Kahan's compensated summation) and the one-pass variance formula are the classic
instabilities; rewriting the formula, not raising the precision, is the cure.
*Higham, Accuracy and Stability of Numerical Algorithms (2002); Overton, Numerical Computing with IEEE Floating
Point Arithmetic (2001).*

## Roots and nonlinear systems (`roots`)

Bracketing methods converge unconditionally (bisection: one bit per evaluation; Brent: superlinear with a
bisection safeguard); open methods converge locally with order 1.618 (secant), 2 (Newton, Steffensen) or 3
(Halley), and only linearly at multiple roots. Polynomial roots can be ill conditioned in their coefficients
(Wilkinson); Laguerre with deflation and polishing, or the eigenvalues of the companion matrix, are the
standard methods. For systems, Newton's method solves J Δx = −F each step; a line search on ‖F‖² globalises it,
Broyden's rank-one update avoids the Jacobian, and homotopy continuation follows a path from an easy problem.
*Heath ch. 5; Kelley, Solving Nonlinear Equations with Newton's Method (2003).*

## Linear systems (`linalg`, `iterative`)

Gaussian elimination is PA = LU; partial pivoting bounds the multipliers and is backward stable in practice
(worst-case growth 2ⁿ⁻¹); symmetric positive-definite matrices factor as LLᵀ without pivoting. Householder QR
solves least squares stably (the normal equations square the condition number). Stationary iterations converge
iff ρ(G) < 1 - for the model Poisson problem ρ_J = cos πh, and SOR with Young's optimal ω reduces the iteration
count on an m × m grid from O(m²) to O(m). CG minimises the energy norm over Krylov spaces with error reduction
2((√κ − 1)/(√κ + 1))ᵏ; preconditioning clusters the spectrum; GMRES minimises the residual for nonsymmetric
systems. Multigrid smooths high frequencies and corrects smooth errors on coarser grids, at O(n) cost with a
grid-independent rate.
*Trefethen & Bau, Numerical Linear Algebra (1997); Golub & Van Loan, Matrix Computations (4th ed., 2013);
Saad, Iterative Methods for Sparse Linear Systems (2003); Briggs, Henson & McCormick, A Multigrid Tutorial (2000).*

## Eigenvalues and the SVD (`eigen`)

The power method converges at the rate |λ₂/λ₁|; inverse iteration at |λ − σ|/|λ′ − σ|; Rayleigh-quotient
iteration cubically for symmetric matrices. The QR algorithm - after reduction to Hessenberg form, with
Wilkinson shifts and deflation - costs O(n³) in total and about two to three iterations per eigenvalue.
Jacobi's method is slower but exceptionally accurate. The SVD gives the 2-norm condition number, the best rank-k
approximation (Eckart-Young) and principal components.
*Trefethen & Bau lectures 24-31; Demmel, Applied Numerical Linear Algebra (1997).*

## Approximation (`approx`, `fourier`)

Polynomial interpolation is stable in barycentric form; its quality is set by the Lebesgue constant, which
grows like 2ⁿ for equispaced points and like (2/π) log n for Chebyshev points - hence Runge's phenomenon and its
cure. Smooth functions have geometrically decaying Chebyshev coefficients. Cubic splines are O(h⁴) with correct
end conditions; PCHIP preserves monotonicity; the Remez exchange algorithm finds the equioscillating minimax
polynomial. The DFT is computed in O(n log n) by Cooley-Tukey for powers of two and by Bluestein's chirp-z
convolution for any length; finite records cause leakage (windows trade it against resolution) and sampling
folds frequencies above fs/2.
*Trefethen, Approximation Theory and Approximation Practice (2019); de Boor, A Practical Guide to Splines (2001);
Brigham, The Fast Fourier Transform (1988).*

## Differentiation and integration (`differentiation`, `quadrature`)

A difference formula of order p has truncation error O(hᵖ) and round-off O(ε/h), so its best step is about
ε^(1/(p+1)); Richardson extrapolation cancels error terms; the complex step and automatic differentiation avoid
cancellation entirely (forward mode costs one pass per input, reverse mode one pass per output). Gauss rules
integrate degree 2n − 1 exactly; their nodes and weights are the eigenvalues and first eigenvector components of
the Jacobi matrix (Golub-Welsch). Adaptive Gauss-Kronrod estimates the error from embedded rules; the tanh-sinh
substitution handles endpoint singularities; quasi-Monte Carlo beats Monte Carlo's N^(−1/2) for smooth
integrands.
*Davis & Rabinowitz, Methods of Numerical Integration (1984); Griewank & Walther, Evaluating Derivatives (2008).*

## Optimisation (`optimize`)

Steepest descent converges at ((κ − 1)/(κ + 1))² per step on quadratics; Newton's method quadratically with a
safeguarded Hessian; trust-region methods control the step by the agreement of model and function; BFGS and
L-BFGS are superlinear without second derivatives, their updates kept positive definite by the Wolfe
conditions. Constrained minima satisfy the KKT conditions; the augmented Lagrangian converges with a finite
penalty; SQP is Newton's method on the KKT system. Interior-point methods follow the central path of an LP,
and the dual variables are shadow prices.
*Nocedal & Wright, Numerical Optimization (2nd ed., 2006).*

## Differential equations (`ode`, `bvp`, `pde`, `fem`)

A Runge-Kutta method has order p when its tableau satisfies the order conditions; embedded pairs estimate the
local error for step-size control. Stability is governed by R(z) on y′ = λy: explicit methods have bounded
stability regions, so stiff problems need A-stable (and preferably L-stable) implicit methods - BDF, Radau IIA -
with Newton iterations; Dahlquist's barrier limits A-stable multistep methods to order 2. Symplectic integrators
conserve a modified energy over long times. Boundary-value problems are solved by finite differences, shooting or
spectral collocation (exponential convergence for smooth solutions). For PDEs, von Neumann analysis gives the
amplification factor of each Fourier mode: FTCS needs r ≤ ½, Crank-Nicolson is unconditionally stable but not
L-stable, the CFL condition limits explicit hyperbolic schemes, and Godunov's theorem forces nonlinear limiters
for oscillation-free second-order schemes. The finite element method solves the weak form; linear elements
converge at O(h) in energy and O(h²) in L2, and the patch test checks consistency.
*Hairer, Nørsett & Wanner, Solving ODEs I (1993) and Hairer & Wanner II (1996); Ascher & Petzold, Computer Methods
for ODEs and DAEs (1998); LeVeque, Finite Difference Methods for ODEs and PDEs (2007) and Finite Volume Methods for
Hyperbolic Problems (2002); Trefethen, Spectral Methods in MATLAB (2000); Hughes, The Finite Element Method (2000).*
