# The QR Algorithm with Shifting and Deflation
**Author:** Daniel Morgan<br>
**Course:** PIC16A<br>
**Quarter:** Fall 2026<br>
**Code:** [`eigenvalues.py`](../../src/numerics/linalg/eigenvalues.py), [`experiment.py`](experiment.py)

---
## 1. Summary
Here we present the *QR algorithm* for approximating the eigenvalues of a matrix with real entries, and improve its rate of convergence by adding *shifting* and *deflation*. Our scope is restricted to real square matrices with real eigenvalues.

Our test sample consisted of 51 $4\times 4$ matrices of the form $PDP^{-1}$, where $D$ is diagonal with eigenvalues sampled uniformly from $[1,10)\subseteq\mathbb{R}$ and $P$ has standard normal entries, resampled until its condition number is less than $1000$. The median number of steps to converge fell from $175$ (unshifted) to $71$ (shifted) and then to $10$ (shifted with deflation). The measured linear rates of convergence also match those predicted by theory: $0.9154$ measured against $0.9155$ predicted for the unshifted version, and $0.7078$ against $0.7078$ for the shifted version.

## 2. Background
For any $`A\in M_{n\times n}(\mathbb{R})`$ there exists a *QR factorization* $A=QR$, where $Q$ is an orthogonal matrix and $R$ is an upper-triangular matrix \[2, Theorem 7.1\]. The QR algorithm \[1; 2, Lectures 28–29\] uses QR factorizations to repeatedly form a new matrix that has the same eigenvalues as the original but is closer to being upper triangular. The eigenvalues of an upper-triangular matrix are its diagonal entries, so once the below-diagonal entries of the current matrix are all smaller than some tolerance in absolute value, we can read off approximate eigenvalues of the original matrix. We deal with three versions of the algorithm: *unshifted*, *shifted*, and *shifted with deflation*.

> **Algorithm 1.** Shifted QR with Deflation
>
> **Input:** $`A\in M_{n\times n}(\mathbb{R})`$, a tolerance $`\varepsilon\in\mathbb{R}_{>0}`$<br>
> **Output:** a list $\Lambda$ of approximate eigenvalues of $A$
>
> ```math
> \begin{array}{rl}
> 1 & \Lambda \leftarrow [\,] \\
> 2 & m\leftarrow n \\
> 3 & \textbf{while } m>1 \textbf{ do} \\
> 4 & \quad\quad \textbf{while } \text{max}_{j<m}(|A_{mj}|) > \varepsilon \textbf{ do} \\
> 5 & \quad\quad\quad\quad \mu\leftarrow A_{mm} \\
> 6 & \quad\quad\quad\quad \text{compute a QR factorization } A-\mu I=QR \\
> 7 & \quad\quad\quad\quad A\leftarrow RQ+\mu I \\
> 8 & \quad\quad \textbf{append } A_{mm} \textbf{ to } \Lambda \\
> 9 & \quad\quad m\leftarrow m-1 \\
> 10 & \quad\quad A\leftarrow A_{1:m,\,1:m} \\
> 11 & \textbf{append } A_{mm} \textbf{ to } \Lambda \\
> 12 & \textbf{return } \Lambda
> \end{array}
> ```

The other two versions are simplifications of this one. Define $`L\in M_{n\times n}(\mathbb{R})`$, the below-diagonal part of $A$, by

```math
L_{ij}=\begin{cases} A_{ij} & \text{if } i>j \\
0 & \text{if } i \leq j \end{cases}
```

so that $\lVert L\rVert$ measures how far $A$ is from an upper-triangular matrix, where $\lVert\cdot\rVert$ is the Frobenius norm \[2, Lecture 3\]. Running only the inner loop, with its condition replaced by $`\text{max}_{i,j}|L_{ij}|>\varepsilon`$ and taking $\Lambda\leftarrow\text{diag}(A)$ at the end gives the shifted version. From there, replacing $`\mu\leftarrow A_{mm}`$ with $\mu\leftarrow 0$ gives the unshifted version. To prevent an infinite loop, we count the total number of inner-loop steps and raise an error if a matrix has not converged within a step limit ($10,000$ in our code). Our code computes each QR factorization with NumPy's `np.linalg.qr`. The eigenvalue iteration is implemented from scratch, but the factorization is not.

## 3. Correctness and convergence
It is not immediately clear why the algorithm returns the eigenvalues of the original matrix. Lemma 1 shows that each step of the inner loop preserves the eigenvalues, and Lemma 2 shows that deflation does not lose any.

> **Lemma 1.** Let $`A\in M_{n\times n}(\mathbb{R})`$, $\mu\in\mathbb{R}$, and $A-\mu I=QR$ be a QR factorization. Then
> 1. $A-\mu I\sim RQ$, and
> 2. $A\sim RQ+\mu I$.
>
> In particular, $RQ+\mu I$ has the same eigenvalues as $A$.

**Proof.** Since $Q$ is orthogonal, $Q^t=Q^{-1}$. Multiplying both sides of $A-\mu I=QR$ on the left by $Q^t$ and on the right by $Q$ gives $Q^t(A-\mu I)Q=RQ$. Expanding,

```math
RQ=Q^tAQ-Q^t(\mu I)Q=Q^tAQ-\mu I (Q^tQ)=Q^tAQ-\mu I
```

since scalar multiples of the identity commute with matrices of the same size, so $RQ+\mu I=Q^tAQ$. Hence, $A-\mu I\sim RQ$ and $A\sim RQ+\mu I$, and similar matrices have the same eigenvalues. $\square$

Taking $\mu=0$ in lemma $1$ shows the unshifted step is valid, and taking $`\mu=A_{nn}`$ shows that the shifted step is valid.

> **Lemma 2.** Let $m\geq 2$ and let $`B\in M_{m\times m}(\mathbb{R})`$ satisfy $`B_{mj}=0`$ for all $`j<m`$. Then $B$ is block upper triangular,
>
> ```math
> B=\begin{pmatrix} B' & v \\ 0 & B_{mm} \end{pmatrix}
> ```
>
> where $`B'=B_{1:m-1,\,1:m-1}`$, $v\in\mathbb{R}^{m-1}$ is the last column of $B$ above the diagonal, and $0$ is a row of $m-1$ zeros. Moreover,
>
> ```math
> \det(B-\lambda I)=(B_{mm}-\lambda)\det(B'-\lambda I).
> ```
>
> In particular, the eigenvalues of $B$ are $`B_{mm}`$ together with the eigenvalues of $B'$, counted with multiplicity.

**Proof.** The last row of $B-\lambda I$ is $`[0,\dots,0,\,B_{mm}-\lambda]`$, so $B$ is block upper-triangular. Cofactor expansion along that row gives

```math
\det(B-\lambda I)=(B_{mm}-\lambda)\det(B'-\lambda I).
```

The roots of the left side are the eigenvalues of $B$, and the roots of the right side are $`B_{mm}`$ and the eigenvalues of $B'$. $\square$

Suppose that the inner loop ends with the last row exactly zero left of the diagonal, and call the matrix at that point $B$. By Lemma 1, $B$ has the same eigenvalues as the matrix the loop started with, and by Lemma 2 these are $`B_{mm}`$ together with the eigenvalues of $B'$. The algorithm records $`B_{mm}`$ and continues with $B'$, which is again real and square, so the same argument applies to it. By induction on $m$, after $n-1$ deflations $\Lambda$ holds $n-1$ eigenvalues of $A$, and the last is the single entry of the remaining $1\times 1$ matrix.

In practice the inner loop stops when the entries left of the diagonal in the last row are at most $\varepsilon$ in absolute value, not exactly zero, and deflation discards them. The output is therefore the exact set of eigenvalues of a matrix that differs from one orthogonally similar to $A$ by entries of size at most $\varepsilon$. How far this moves the eigenvalues depends on how well conditioned the eigenvectors of $A$ are: by the Bauer–Fike theorem \[7\], each eigenvalue moves by at most the condition number of the eigenvector matrix times the norm of the perturbation. This is why our tests use a tolerance proportional to that condition number.

**Convergence.** We quote the convergence rates and do not prove them. Order the eigenvalues so that $`|\lambda_1|>|\lambda_2|>\dots>|\lambda_n|`$. If the eigenvalues have distinct absolute values, then under typical conditions on the eigenvector matrix, the unshifted iterates converge to upper-triangular form \[6, Theorem 1\]; proofs for general matrices are given in \[4\]. The entry in row $i$, column $j$ with $`i>j`$ shrinks by a factor of about $`|\lambda_i/\lambda_j|`$ per step \[5, §11.3\], so convergence is linear and the slowest entry is governed by the largest ratio of consecutive eigenvalues, $`\max_j|\lambda_{j+1}/\lambda_j|`$. (The statement in \[5\] is for the QL variant, which is the mirror image of QR; \[2, Lecture 28\] gives the same rate for symmetric matrices.)

With a fixed shift $\mu$, a shifted step on $A$ is an unshifted step on $A-\mu I$: if $A-\mu I=QR$, then the new matrix minus $\mu I$ is $RQ$. The eigenvalues of $A-\mu I$ are $`\lambda_i-\mu`$, so the ratios become $`|\lambda_i-\mu|/|\lambda_j-\mu|`$, with the eigenvalues now ordered by $`|\lambda-\mu|`$ \[5, §11.3\]. A shift close to an eigenvalue makes every ratio involving that eigenvalue close to zero, which is why the last row converges quickly under the shift $`\mu=A_{mm}`$, typically quadratically \[6\].

## 4. Evaluation
**Setup.** We generated 51 test matrices of size $4\times 4$ with NumPy's `default_rng` seeded with 0. Each has the form $PDP^{-1}$, where $D$ is diagonal with eigenvalues drawn uniformly from $[1,10)$ and $P$ has standard normal entries, resampled until $`\mathrm{cond}(P)<1000`$. Every version was run with $\varepsilon=10^{-8}$ and a limit of 10,000 steps. On every matrix, all three versions agree with `np.linalg.eig` \[3\] to within the test tolerance $n\cdot\mathrm{cond}(V)\cdot\varepsilon$, where $V$ is NumPy's eigenvector matrix.

To record how close a run is to converging, we track $\lVert L\rVert$, the distance from $A$ to an upper-triangular matrix, after every step. In every version the eigenvalues have converged once $\lVert L\rVert$ is approximately zero. For the deflating version, $\lVert L\rVert$ includes the entries of rows already removed by deflation, so its curve is comparable with the other two.

**Step counts.** The table below summarizes the step counts over the sample. Its last row is a representative matrix, used for the figure: the matrix whose step-count ranks, summed over the three versions, lie closest to the median ranks.

| Convergence data                                        | Unshifted | Shifted | Shifted with deflation |
| :------------------------------------------------------ | --------: | ------: | ---------------------: |
| Median steps                                            |       175 |      71 |                     10 |
| Minimum steps                                           |        30 |      10 |                      8 |
| Maximum steps                                           |     3,057 |   1,168 |                     16 |
| Number of matrices that didn't converge in 10,000 steps |         0 |       0 |                      0 |
| Step count for representative matrix (index 12)         |       182 |      48 |                     10 |

Shifting with deflation is both faster and far more consistent, with a range of 8 to 16 steps against 30 to 3,057 for the unshifted version.

**Convergence curves.**

![Convergence curves of the representative matrix for each version](results/conv_plot.png)

**Figure 1.** $\lVert L\rVert$ against step count for the representative matrix, on a logarithmic vertical axis. The solid curves are the three versions, each ending at a marker labelled with its final step. The two dashed lines have the slopes predicted from the eigenvalues. Each is drawn a factor of 3 above its measured curve for visibility, so only its slope is meaningful. The dotted line is the per-entry tolerance $\varepsilon=10^{-8}$.

The representative matrix has eigenvalues $8.170$, $4.261$, $3.901$ and $3.028$. Both predicted rates were computed from eigenvalues given by `np.linalg.eigvals`, independently of our implementation.

For the unshifted version, the largest ratio of consecutive eigenvalues is $3.901/4.261$, which predicts a rate of $0.9155$ per step. The measured rate, the average factor by which $\lVert L\rVert$ shrinks per step between steps 50 and 150, is $0.9154$. The curve bends near step 10 because the fast-decaying entries die off there, leaving the $(3,2)$ entry (`A[2, 1]` in the code) to dominate.

For the shifted version, the shift settles at $\mu=3.028$ once the bottom-right entry has converged. The remaining shifted eigenvalues are $5.142$, $1.233$ and $0.873$, and their largest consecutive ratio predicts a rate of $0.7078$. The measured rate between steps 20 and 45 is also $0.7078$. Both measured curves are parallel to their dashed lines. We see that after the bottom-right entry converges, the shift stops changing and the remaining entries converge linearly, at the rate given by the shifted eigenvalues.

The shifted and deflating curves are identical through step 6 and first differ at step 7, where deflation moves the shift to the next eigenvalue. The deflating curve has no reference line because its convergence is not linear. The shift moves to a new eigenvalue after each deflation, so the curve steepens as it goes, and it ends at step 10 with $\lVert L\rVert\approx 3\times 10^{-11}$, below the tolerance.

**Assessment.** The objective was a faster rate of convergence, and it was met: a median of 10 steps against 175. The measured linear rates also agreed with theory. Shifting alone gave a smaller gain (a median of 71 against 175), since it speeds up only the first eigenvalue.

## 5. Limitations
- The algorithm and tests cover real eigenvalues only. A real matrix with complex eigenvalues does not converge to upper-triangular form under real QR steps, so the algorithm stops at the step limit and raises an error.
- The shifted versions can fail even when every eigenvalue is real. On the matrix `[[1, 2], [2, 1]]`, which has eigenvalues $3$ and $-1$, both shifted versions reach the 10,000-step limit, while the unshifted version converges in 19 steps.
- The tolerance is absolute, so it does not adjust to the scale of the matrix. If every below-diagonal entry is already smaller than $\varepsilon$, the algorithm returns the diagonal entries without taking a step, even when they are not close to the eigenvalues relative to the size of the matrix.
- The shifted versions always use the bottom-right entry of the current matrix as the shift. More robust choices, such as the Wilkinson shift, are not implemented.
- The implementation is not optimized. There is no reduction to Hessenberg form and no implicit shifting, so each step costs a full QR factorization. We compare the versions in steps, not running time, and `np.linalg.eig` is far faster in practice.
- The convergence rates are quoted from \[4, 5\], not proved here.
- We tested one matrix size ($4\times 4$) and one eigenvalue distribution (uniform on $[1,10)$).

## References
\[1\] Wikipedia contributors, _QR algorithm_, Wikipedia, [https://en.wikipedia.org/wiki/QR_algorithm](https://en.wikipedia.org/wiki/QR_algorithm) (accessed October 14, 2026).

\[2\] L. N. Trefethen and D. Bau III, _Numerical linear algebra_, SIAM, Philadelphia, 1997.

\[3\] NumPy Developers, _numpy.linalg.eig_, NumPy Reference, [https://numpy.org/doc/stable/reference/generated/numpy.linalg.eig.html](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eig.html) (accessed December 4, 2026).

\[4\] J. H. Wilkinson, _Convergence of the LR, QR, and related algorithms_, The Computer Journal 8 (1965), no. 1, 77–84.

\[5\] W. H. Press, S. A. Teukolsky, W. T. Vetterling, and B. P. Flannery, _Numerical recipes in Fortran 77: The art of scientific computing_, 2nd ed., Cambridge University Press, Cambridge, 1992.

\[6\] B. N. Parlett, _The QR algorithm_, Computing in Science & Engineering 2 (2000), no. 1, 38–42.

\[7\] F. L. Bauer and C. T. Fike, _Norms and exclusion theorems_, Numerische Mathematik 2 (1960), 137–141.
