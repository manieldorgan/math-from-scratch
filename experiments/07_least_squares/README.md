# Least Squares: Normal Equations Against QR
**Author:** Daniel Morgan<br>
**Code:** [`least_squares.py`](../../src/numerics/linalg/least_squares.py), [`linear_systems.py`](../../src/numerics/linalg/linear_systems.py), [`run.py`](run.py), [`analyze.py`](analyze.py), [`make_figures.py`](make_figures.py), [`matrices.py`](../../src/numerics/linalg/matrices.py)

---
## 1. Summary
A *least squares problem* asks for the $x$ that minimizes $`\lVert Ax-b\rVert`$ when $A$ has more rows than columns. Here we present two ways to solve it, the *normal equations* with a Cholesky factorization and a QR factorization from [entry 06](../06_gram_schmidt/README.md), and ask how accurate each is as $A$ becomes ill-conditioned.

On random $100\times 20$ matrices with condition number $\kappa$ and a known solution, the error of the normal equations grows like $\kappa^2$ (fitted slope $1.94$): it is $`8.9\times 10^{-2}`$ at $\kappa=10^8$, and from $\kappa=10^{10}$ the Cholesky factorization fails on every matrix. The error of QR grows like $\kappa$ (fitted slope $0.96$), stays within a factor of $2$ of NumPy's Householder QR, and is still $`2.4\times 10^{-3}`$ at $\kappa=10^{15}$. Polynomial fitting shows the same pattern: at degree 10 the normal equations give 2 correct digits and QR gives 9, and from degree 14 the normal equations fail.

## 2. Background
Let $A$ have $m$ rows and $n\leq m$ linearly independent columns.

- **Normal equations.** Solve $A^tAx=A^tb$. The matrix $A^tA$ is symmetric positive definite, so we factor it as $LL^t$ with $L$ lower triangular, the *Cholesky factorization*, and solve two triangular systems by substitution.
- **QR.** Factor $A=QR$ with orthonormal $Q$ and upper triangular $R$, and solve $Rx=Q^tb$ by back substitution.

Polynomial fitting is the standard application: the columns of $A$ are the powers $1,t,t^2,\dots$ at the sample points, and $x$ holds the coefficients.

The Cholesky factorization and the triangular solves are implemented from scratch as Numba-compiled loops. The QR method uses this repo's reorthogonalized Gram–Schmidt. It needs a $Q$ that is orthogonal to rounding, and entry 06 showed that the modified version is not. The code uses `np.vander` to build the polynomial matrix. The baseline is NumPy's Householder `np.linalg.qr` followed by `np.linalg.solve`, and the experiment also uses `np.linalg.cond` and `np.polyfit`.

## 3. Correctness and convergence
> **Lemma 1.** A vector $x$ minimizes $`\lVert Ax-b\rVert`$ if and only if $A^tAx=A^tb$. If $A=QR$ with $Q^tQ=I$, this is equivalent to $Rx=Q^tb$.

**Proof.** For any $d$,

```math
\lVert A(x+d)-b\rVert^2=\lVert Ax-b\rVert^2+2\,d^tA^t(Ax-b)+\lVert Ad\rVert^2 .
```

If $A^t(Ax-b)=0$, the right side is at least $`\lVert Ax-b\rVert^2`$. If not, taking $d$ to be a small negative multiple of $A^t(Ax-b)$ makes it smaller. For the second claim, substituting $A=QR$ gives $R^tRx=R^tQ^tb$, and $R^t$ is invertible. $\square$

Both methods therefore compute the same $x$ in exact arithmetic. They differ in conditioning. The singular values of $A^tA$ are the squares of those of $A$, so its condition number is $\kappa^2$. We quote two consequences \[1, Lectures 18–19; 2\], with $\varepsilon$ the machine epsilon:

- **Normal equations.** The relative error of $x$ is of order $\kappa^2\varepsilon$. Once $\kappa^2\varepsilon$ approaches $1$, near $\kappa=10^8$, the computed $A^tA$ is no longer reliably positive definite, and the Cholesky factorization can fail.
- **QR.** When the residual $Ax-b$ is zero or small, the relative error of $x$ is of order $\kappa\,\varepsilon$, which is the sensitivity of the problem itself.

## 4. Evaluation
**Setup.** Every problem has a known solution $x$ and a right-hand side $b=Ax$, so the residual is zero. *Part 1* uses 10 random $100\times 20$ matrices for each $\kappa=10^0,\dots,10^{15}$, generated as in entry 06 with NumPy's `default_rng` seeded with 0, and a standard normal $x$. *Part 2* fits polynomials of degree 1 to 20 to data from the polynomial whose coefficients are all $1$, at 100 evenly spaced points in [0, 1]; it has no randomness. We report the relative error of $x$ in the 2-norm, as a median in Part 1. A run where the Cholesky factorization raises an error counts as a failure and is left out of the median. Slopes were fitted on logarithmic axes where the median error lies between $10^{-13}$ and $10^{-2}$.

**Check with a known answer.** The best line through $(0,0)$, $(1,1)$, and $(2,1)$ has intercept $1/6$ and slope $1/2$, from solving its $2\times 2$ normal equations by hand. Both methods return these values.

![Relative error of the solution for random matrices against condition number, and for polynomial fits against degree](results/error_plot.png)

**Figure 1.** Relative error of the solution, on logarithmic vertical axes. Left: the median over 10 random matrices against the condition number of $A$. Right: polynomial fits against the degree. The dashed and dotted lines are $\kappa^2\varepsilon$ and $\kappa\,\varepsilon$, with the first capped at $1$. The normal equations' curve ends where the Cholesky factorization fails.

**Table 1.** Part 1: median relative error over 10 random matrices, and the number of Cholesky failures out of 10.

| $\kappa$   | Normal equations        | QR                      | NumPy                   | Failures |
| ---------: | ----------------------: | ----------------------: | ----------------------: | -------: |
| $1$        | $`4.6\times 10^{-16}`$  | $`4.0\times 10^{-16}`$  | $`5.2\times 10^{-16}`$  | 0        |
| $10^{4}$   | $`2.1\times 10^{-9}`$   | $`9.1\times 10^{-14}`$  | $`1.1\times 10^{-13}`$  | 0        |
| $10^{6}$   | $`1.1\times 10^{-5}`$   | $`9.3\times 10^{-12}`$  | $`9.5\times 10^{-12}`$  | 0        |
| $10^{8}$   | $`8.9\times 10^{-2}`$   | $`6.5\times 10^{-10}`$  | $`7.3\times 10^{-10}`$  | 0        |
| $10^{9}$   | $3.4$                   | $`4.5\times 10^{-9}`$   | $`4.4\times 10^{-9}`$   | 6        |
| $10^{12}$  | failed                  | $`3.2\times 10^{-6}`$   | $`5.0\times 10^{-6}`$   | 10       |
| $10^{15}$  | failed                  | $`2.4\times 10^{-3}`$   | $`2.3\times 10^{-3}`$   | 10       |

The fitted slopes are $1.94$ for the normal equations, against a predicted $2$, and $0.96$ for QR and $0.97$ for NumPy, against $1$. At $\kappa=10^4$ the normal equations' error is $0.094$ times $\kappa^2\varepsilon$ and QR's is $0.041$ times $\kappa\,\varepsilon$. The normal equations lose two digits for every digit that QR loses, and they break down where predicted: at $\kappa=10^9$ six of ten factorizations fail and the other four give errors above $1$, and from $\kappa=10^{10}$ all ten fail. QR never fails and tracks the Householder baseline to within a factor of $2$ at every $\kappa$.

**Table 2.** Part 2: relative error of the fitted coefficients.

| Degree | $\kappa$                | Normal equations        | QR                      | NumPy                   |
| -----: | ----------------------: | ----------------------: | ----------------------: | ----------------------: |
| 5      | $`3.7\times 10^{3}`$    | $`1.8\times 10^{-10}`$  | $`1.2\times 10^{-13}`$  | $`2.8\times 10^{-13}`$  |
| 10     | $`2.1\times 10^{7}`$    | $`6.3\times 10^{-3}`$   | $`4.6\times 10^{-10}`$  | $`3.9\times 10^{-10}`$  |
| 12     | $`6.9\times 10^{8}`$    | $5.5$                   | $`3.0\times 10^{-9}`$   | $`1.8\times 10^{-8}`$   |
| 14     | $`2.3\times 10^{10}`$   | failed                  | $`1.8\times 10^{-7}`$   | $`1.3\times 10^{-7}`$   |
| 20     | $`8.6\times 10^{14}`$   | failed                  | $`3.6\times 10^{-2}`$   | $`2.5\times 10^{-2}`$   |

The condition number of the polynomial matrix grows by a factor of about $5.6$ per degree, so the same story plays out over 20 degrees. The normal equations are useless from degree 12 and fail from degree 14, while QR still gives 6 correct digits at degree 14. These are single runs and not medians, so the curves are rougher than in Part 1, and QR and NumPy differ by up to a factor of about $20$ in either direction.

**Assessment.** The normal equations are accurate only while $\kappa$ is well below $10^8$, and the cause is the same as for classical Gram–Schmidt in entry 06: an intermediate step squares the condition number. QR avoids that step and matches the accuracy of a standard library method.

## 5. Limitations
- Every test problem has a zero residual. When the residual is large, the sensitivity of the problem itself contains a $\kappa^2$ term \[1, Lecture 18\], so QR's advantage shrinks. We did not test this.
- The QR method relies on reorthogonalized Gram–Schmidt, which does twice the work of the modified version. Householder QR, or modified Gram–Schmidt applied to $A$ with $b$ appended as an extra column, are alternatives that are not implemented.
- Rank-deficient and nearly rank-deficient problems are not handled: there is no pivoting, regularization, or singular value decomposition.
- The polynomial fits use the powers of $t$, which are badly conditioned by nature. An orthogonal basis such as Chebyshev polynomials would avoid the problem at its source.
- We tested one matrix shape with 10 matrices per condition number, and Part 2 is a single run per degree.
- The error estimates of section 3 are quoted from \[1, 2\], not proved here.
- We did not measure running time. The normal equations are the cheaper method.

## References
\[1\] L. N. Trefethen and D. Bau III, _Numerical linear algebra_, SIAM, Philadelphia, 1997.

\[2\] N. J. Higham, _Accuracy and stability of numerical algorithms_, 2nd ed., SIAM, Philadelphia, 2002.