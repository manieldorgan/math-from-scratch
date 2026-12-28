# Gram–Schmidt Orthogonalization and Loss of Orthogonality
**Author:** Daniel Morgan<br>
**Code:** [`gram_schmidt.py`](../../src/numerics/linalg/gram_schmidt.py), [`run.py`](run.py), [`analyze.py`](analyze.py), [`make_figures.py`](make_figures.py), [`matrices.py`](../../src/numerics/linalg/matrices.py)

---
## 1. Summary
*Gram–Schmidt orthogonalization* turns the columns of a matrix $A$ into orthonormal columns $Q$, which gives the QR factorization $A=QR$. Here we present three versions, *classical*, *modified*, and *reorthogonalized*, which agree in exact arithmetic, and ask how orthogonal the computed $Q$ is in floating point.

We tested $100\times 50$ matrices with condition numbers $\kappa$ from $1$ to $10^{15}$, measuring the 2-norm of $Q^tQ-I$. For classical Gram–Schmidt the loss grows like $\kappa^2$ (fitted slope $2.14$) and reaches $1.7$, a complete loss, at $\kappa=10^8$. For modified Gram–Schmidt it grows like $\kappa$ (fitted slope $0.97$) and reaches $`4.0\times 10^{-2}`$ at $\kappa=10^{15}$. The reorthogonalized version stays below $`1.2\times 10^{-15}`$ at every $\kappa$, which is as good as NumPy's Householder QR. In all versions the product $QR$ matches $A$ to within $`5.7\times 10^{-16}`$.

## 2. Background
Let $A$ have $m$ rows and $n\leq m$ linearly independent columns $`a_1,\dots,a_n`$. Gram–Schmidt builds the columns $`q_1,\dots,q_n`$ of $Q$ in order \[1, Lectures 7–8\]. For column $j$, it removes from $`a_j`$ its components along $`q_1,\dots,q_{j-1}`$, and normalizes what is left:

```math
v = a_j-\sum_{i \lt j} r_{ij}\,q_i, \qquad r_{jj}=\lVert v\rVert, \qquad q_j=v/r_{jj}.
```

The versions differ only in how the coefficients $`r_{ij}`$ are computed:

- **Classical.** $`r_{ij}=q_i^t a_j`$, computed from the original column for every $i$, and then subtracted.
- **Modified.** $`r_{ij}=q_i^t v`$, computed from the partly reduced column, and subtracted before the next coefficient is computed.
- **Reorthogonalized.** The classical step is applied twice, and the two sets of coefficients are added.

The loop over columns is compiled with Numba. The code calls no library factorization. The test matrices are built with `np.linalg.qr`, which also serves as the baseline, and the experiment uses `np.linalg.norm` and `np.polyfit`.

## 3. Correctness and convergence
> **Lemma 1.** In exact arithmetic, the classical and modified versions compute the same $Q$ and $R$, and $A=QR$ with $Q^tQ=I$.

**Proof.** By induction, suppose $`q_1,\dots,q_{j-1}`$ are orthonormal. In the modified version, the reduced column before step $i$ is $`v=a_j-\sum_{l \lt i}r_{lj}q_l`$, so $`q_i^tv=q_i^ta_j`$, because $`q_i^tq_l=0`$ for $l \lt i$. The coefficients therefore agree. The final $v$ is orthogonal to every earlier $`q_i`$, so $`q_j`$ extends the orthonormal set, and rearranging the definition of $v$ gives $`a_j=\sum_{i\leq j}r_{ij}q_i`$, which is column $j$ of $A=QR$. $\square$

The proof uses $`q_i^tq_l=0`$, which fails in floating point, and the versions respond differently. The classical coefficients are computed from $`a_j`$ and never see the errors already made, while the modified coefficients are computed from the current $v$ and correct for them. We quote the resulting bounds on the loss of orthogonality, with $\varepsilon$ the machine epsilon and $c$ a modest constant that depends on $m$ and $n$:

**Table 1.** Quoted bounds on $`\lVert Q^tQ-I\rVert`$.

| Version          | Bound                   | Valid while                  | Source  |
| :--------------- | :---------------------- | :--------------------------- | :------ |
| Classical        | $c\,\kappa^2\varepsilon$ | $\kappa^2\varepsilon$ is small | \[3\]   |
| Modified         | $c\,\kappa\,\varepsilon$ | $\kappa\,\varepsilon$ is small | \[2\]   |
| Reorthogonalized | $c\,\varepsilon$         | $\kappa\,\varepsilon$ is small | \[3\]   |

Classical Gram–Schmidt is therefore predicted to fail near $`\kappa=\varepsilon^{-1/2}\approx 10^8`$ and the modified version near $`\varepsilon^{-1}\approx 10^{16}`$. In every version the product $QR$ still equals $A$ to rounding, because each column is formed directly from the computed coefficients \[1, Lecture 9\].

## 4. Evaluation
**Setup.** For each $\kappa=10^0,10^1,\dots,10^{15}$ we generated 10 random $100\times 50$ matrices with NumPy's `default_rng` seeded with 0. Each has the form $USV^t$ with orthonormal $U$ and $V$ and singular values spaced evenly on a logarithmic scale from $1$ to $1/\kappa$. We report the median over the 10 matrices of the 2-norm of $Q^tQ-I$. Slopes were fitted by least squares on logarithmic axes, over the condition numbers whose median loss lies between $10^{-13}$ and $10^{-2}$.

**Check with a known answer.** The Läuchli matrix \[4\] has three nearly parallel columns: a first row of ones above $\delta$ times the identity, with $\delta=10^{-8}$. Working through classical Gram–Schmidt by hand in float64 gives second and third columns of $Q$ whose dot product is $1/2$ instead of $0$. The script gives $0.5$ for the classical version, and $`1.0\times 10^{-16}`$ and $`-3.7\times 10^{-17}`$ for the other two.

**Loss of orthogonality.**

![Median loss of orthogonality against condition number for three Gram–Schmidt versions and NumPy](results/orthogonality_plot.png)

**Figure 1.** Median loss of orthogonality against the condition number of $A$, on logarithmic axes. The dashed and dotted lines are $\kappa^2\varepsilon$ and $\kappa\varepsilon$, with the first capped at $1$.

**Table 2.** Median loss of orthogonality over 10 matrices.

| $\kappa$   | Classical               | Modified                | Reorthogonalized        | NumPy                   |
| ---------: | ----------------------: | ----------------------: | ----------------------: | ----------------------: |
| $1$        | $`7.0\times 10^{-16}`$  | $`6.3\times 10^{-16}`$  | $`6.1\times 10^{-16}`$  | $`1.6\times 10^{-15}`$  |
| $10^{2}$   | $`1.8\times 10^{-13}`$  | $`1.2\times 10^{-14}`$  | $`1.0\times 10^{-15}`$  | $`1.3\times 10^{-15}`$  |
| $10^{4}$   | $`1.9\times 10^{-9}`$   | $`8.1\times 10^{-13}`$  | $`1.2\times 10^{-15}`$  | $`1.4\times 10^{-15}`$  |
| $10^{6}$   | $`3.5\times 10^{-5}`$   | $`6.2\times 10^{-11}`$  | $`1.1\times 10^{-15}`$  | $`1.5\times 10^{-15}`$  |
| $10^{8}$   | $1.7$                   | $`7.2\times 10^{-9}`$   | $`1.0\times 10^{-15}`$  | $`1.4\times 10^{-15}`$  |
| $10^{12}$  | $17$                    | $`4.6\times 10^{-5}`$   | $`1.1\times 10^{-15}`$  | $`1.4\times 10^{-15}`$  |
| $10^{15}$  | $21$                    | $`4.0\times 10^{-2}`$   | $`1.1\times 10^{-15}`$  | $`1.5\times 10^{-15}`$  |

The three versions separate as predicted. The fitted slopes are $2.14$ for classical, against a predicted $2$, and $0.97$ for modified, against $1$. At $\kappa=10^4$ the classical loss is $0.087$ times $\kappa^2\varepsilon$ and the modified loss is $0.36$ times $\kappa\varepsilon$, so the constants are below $1$ here. The classical version reaches a loss above $1$ at $\kappa=10^8$, as predicted, and then levels off near $20$: a loss that large means some columns of $Q$ are nearly parallel. The modified version is still usable at $\kappa=10^8$, with a loss of $`7.2\times 10^{-9}`$, and degrades steadily up to $\kappa=10^{15}$.

The classical slope is somewhat above $2$ because its loss grows faster than $\kappa^2\varepsilon$ as it nears $1$: the ratio to $\kappa^2\varepsilon$ rises from about $0.08$ at $\kappa=10^2$ to $0.39$ at $\kappa=10^7$. The quoted bound holds only while $\kappa^2\varepsilon$ is small, so this is outside its range, and we did not investigate further.

The reorthogonalized version never exceeds $`1.2\times 10^{-15}`$, slightly below NumPy's Householder QR at $`1.6\times 10^{-15}`$. Finally, the largest value of $`\lVert A-QR\rVert`$ over every matrix is $`4.1\times 10^{-16}`$, $`4.2\times 10^{-16}`$, and $`5.7\times 10^{-16}`$ for the three versions: even the classical $Q$ at $\kappa=10^{15}$, which is nowhere near orthogonal, multiplies with its $R$ to give back $A$.

**Assessment.** The three versions cost one, one, and two passes per column, and lose orthogonality like $\kappa^2\varepsilon$, $\kappa\varepsilon$, and $\varepsilon$. Modified Gram–Schmidt is the better default at no extra cost, and a second classical pass buys full orthogonality.

## 5. Limitations
- Only exact rank deficiency is detected, when a column is reduced to exactly zero. Nearly dependent columns give an inaccurate $Q$ without an error, and there is no column pivoting.
- Householder QR is not implemented. It is the standard alternative: it reaches orthogonality of order $\varepsilon$ in a single pass, as the NumPy baseline shows, and would be a natural extension. Givens rotations are another.
- We tested one shape and one distribution of singular values, with 10 matrices per condition number.
- The bounds in Table 1 are quoted from \[2, 3\], not proved here, and the classical slope of $2.14$ is not fully explained.
- We did not measure running time. The reorthogonalized version does twice the work per column.
- The module handles real matrices with at least as many rows as columns.

## References
\[1\] L. N. Trefethen and D. Bau III, _Numerical linear algebra_, SIAM, Philadelphia, 1997.

\[2\] Å. Björck, _Solving linear least squares problems by Gram–Schmidt orthogonalization_, BIT 7 (1967), 1–21.

\[3\] L. Giraud, J. Langou, M. Rozložník, and J. van den Eshof, _Rounding error analysis of the classical Gram–Schmidt orthogonalization process_, Numerische Mathematik 101 (2005), 87–100.

\[4\] P. Läuchli, _Jordan-Elimination und Ausgleichung nach kleinsten Quadraten_, Numerische Mathematik 3 (1961), 226–240.