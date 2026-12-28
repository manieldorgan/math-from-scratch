# Label Propagation as Time Stepping on a Graph
**Author:** Daniel Morgan<br>
**Code:** [`graphs.py`](../../src/numerics/graphs.py), [`ode.py`](../../src/numerics/calc/ode.py), [`run.py`](run.py), [`analyze.py`](analyze.py), [`make_figures.py`](make_figures.py)

---
## 1. Summary
*Label propagation* spreads a few known labels over a graph by repeated averaging. Here we treat it as a time-stepping method for an ordinary differential equation, and ask how fast the solvers of [entry 04](../04_ode_solvers/README.md) reach its steady state.

On a 10-nearest-neighbor graph of 400 two-moons points with 5 labels per class, the classic iteration is forward Euler with step size $1$, and it needs $9,456$ steps to come within $10^{-6}$ of the steady state. No explicit method does better per evaluation of the right-hand side at the step sizes tested. Backward Euler needs $8$ steps at step size $4096$. Crank–Nicolson is best near step size $64$, with $219$ steps, and gets worse beyond it, reaching $14,003$ steps at $4096$. The measured error factor per step matches the prediction to six digits in every stable run except Crank–Nicolson at large steps, where the prediction is an overestimate. The steady state classifies every unlabeled point correctly in all 20 trials with 5 or more labels per class.

## 2. Background
Let $W$ be the symmetric weight matrix of a graph, $D$ the diagonal matrix of degrees, and $L=D-W$ the Laplacian. Split the nodes into labeled ones, with known values $y$, and unlabeled ones, with unknown values $u$, and write $`L_{UU}`$ and $`W_{UL}`$ for the corresponding blocks.

The label propagation iteration \[1\] replaces each unlabeled value with the weighted average of its neighbors and keeps the labels fixed. It converges to the *harmonic solution* \[2\], which satisfies $`L_{UU}u=b`$ with $`b=W_{UL}y`$. We study the ODE

```math
u' = -D_U^{-1}\left(L_{UU}u-b\right),
```

where $`D_U`$ holds the degrees of the unlabeled nodes.

The graph construction, the label propagation iteration, and the ODE's right-hand side are implemented from scratch, the last two as Numba-compiled loops over a sparse matrix. The implicit solvers use the constant Jacobian $`-D_U^{-1}L_{UU}`$ and this repo's LU factorization, computed once per run. The reference harmonic solution uses SciPy's `spsolve`, the nearest neighbors use `np.argpartition`, and the eigenvalues in the experiment use `np.linalg.eigvalsh`.

## 3. Correctness and convergence
> **Lemma 1.** Forward Euler with step size $1$ on the ODE above is the label propagation iteration, and the ODE's steady state is the harmonic solution.

**Proof.** One step gives $`u-D_U^{-1}(D_Uu-W_{UU}u-b)=D_U^{-1}(W_{UU}u+W_{UL}y)`$, the weighted average of each node's neighbors. The slope is zero exactly when $`L_{UU}u=b`$. $\square$

**Convergence rate.** Let $`A=D_U^{-1}L_{UU}`$ and let $`u_*`$ be the harmonic solution. The error $`e=u-u_*`$ satisfies $e'=-Ae$. If every connected component contains a label, $A$ has real, positive eigenvalues $`\mu_k`$, because it is similar to the symmetric positive definite matrix $`D_U^{-1/2}L_{UU}D_U^{-1/2}`$. By Lemma 2 of entry 04, each step multiplies the error in mode $k$ by the per-step factor $`R(h\mu_k)`$ of that entry's Table 1. The error therefore shrinks, in the long run, by

```math
\rho(h)=\max_k\,\lvert R(h\mu_k)\rvert
```

per step, and reaching a tolerance $\varepsilon$ from an initial error $`e_0`$ takes about $`\ln(\varepsilon/e_0)/\ln\rho(h)`$ steps. This estimate assumes that the slowest mode makes up the whole initial error, so it is approximate. It is too high when that mode has little weight in the error. Three predictions follow:

- **Explicit methods.** Forward Euler is stable only for $`h \lt 2/\mu_{\max}`$, and then $`\rho\approx 1-h\mu_{\min}`$. Higher order does not help, because the target is the steady state and not the path to it.
- **Backward Euler.** $`\rho=1/(1+h\mu_{\min})`$, which falls to zero as $h$ grows.
- **Crank–Nicolson.** Its factor tends to $-1$ for large $h\mu$, so the fastest mode becomes the slowest to decay. The best step size is near $`2/\sqrt{\mu_{\min}\mu_{\max}}`$, and $\rho$ returns to $1$ beyond it.

## 4. Evaluation
**Setup.** We drew 400 two-moons points with noise $0.1$ using NumPy's `default_rng` seeded with 0, and built a 10-nearest-neighbor graph with unit weights ($2,429$ edges). For the convergence study we labeled 5 random points per class as $\pm 1$, leaving 390 unlabeled, for which $`\mu_{\min}=1.467\times 10^{-3}`$ and $`\mu_{\max}=1.3565`$. Each solver started from zero and ran at ten step sizes from $0.25$ to $4096$, with a limit of $20,000$ steps and a Newton tolerance of $10^{-12}$. The error is the largest difference from the harmonic solution, and the measured rate is the average factor per step over the second half of each run.

**Checks with known answers.** After 50 steps, label propagation and forward Euler with $h=1$ differ by at most $`7.8\times 10^{-16}`$. The largest slope of the ODE at the harmonic solution is $`5.5\times 10^{-16}`$.

**Steps to the steady state.**

![Steps to reach an error of 1e-6 against step size for five solvers, measured and predicted](results/steps_plot.png)

**Figure 1.** Steps needed to reach an error of $10^{-6}$ against step size $h$, on logarithmic axes. Markers are measured and dashed lines are predicted from $\rho(h)$. Unstable runs and runs that hit the step limit are not drawn. Where the methods agree, the markers of the explicit methods lie underneath those of the implicit ones.

**Table 1.** Steps to reach an error of $10^{-6}$, with the predicted number in parentheses. Heun's method matches forward Euler to within 7 steps.

| $h$   | Forward Euler     | Runge–Kutta 4     | Backward Euler    | Crank–Nicolson     |
| ----: | ----------------: | ----------------: | ----------------: | -----------------: |
| 0.5   | 18,918 (18,822)   | 18,925 (18,829)   | 18,930 (18,836)   | 18,924 (18,829)    |
| 1     | 9,456 (9,408)     | 9,463 (9,415)     | 9,470 (9,422)     | 9,462 (9,415)      |
| 2     | unstable          | 4,732 (4,708)     | 4,739 (4,715)     | 4,732 (4,708)      |
| 16    | unstable          | unstable          | 599 (596)         | 592 (589)          |
| 64    | unstable          | unstable          | 155 (154)         | 219 (300)          |
| 256   | unstable          | unstable          | 44 (44)           | 876 (1,200)        |
| 4,096 | unstable          | unstable          | 8 (8)             | 14,003 (19,189)    |

At small step sizes every method needs the same number of steps, because all their factors are close to $`e^{-h\mu_{\min}}`$. The explicit methods then stop: forward Euler and Heun are unstable at $h=2$, above their limit of $`2/\mu_{\max}=1.47`$, and Runge–Kutta 4 is unstable at $h=4$. Counting evaluations of the right-hand side at each method's best tested step size, forward Euler needs $9,456$, against $18,926$ for Heun and $18,928$ for Runge–Kutta 4. Classic label propagation is therefore within a factor of $1.5$ of the best forward Euler can do, and no explicit method tested beats it.

Backward Euler follows its prediction at every step size, down to 8 steps. Crank–Nicolson has the predicted minimum, between $h=16$ and $h=256$ (the predicted best step size is $44.8$), and then needs more steps as $h$ grows.

**Measured against predicted rates.** In every stable run except four, the measured rate equals $\rho(h)$ to six digits. The exceptions are Crank–Nicolson at $h\geq 64$, where it converges faster than predicted: for example, a rate of $0.951110$ against $0.954963$ at $h=64$, and about 73 percent of the predicted steps at every such $h$. This is consistent with the starting error having little weight on the modes near $`\mu_{\max}`$, which are the slowest for Crank–Nicolson at large steps, but we did not confirm that cause.

**Accuracy.** Over 20 random label sets per size, classifying by the sign of the harmonic solution gave a mean accuracy on the unlabeled points of $0.940$ (standard error $0.013$) with 1 label per class, $0.978$ ($0.011$) with 2, and $1.000$ in every trial with 5, 10, 20, or 50. The worst single trials were $0.832$ and $0.831$ with 1 and 2 labels.

![Mean accuracy of the harmonic solution against the number of labels per class](results/accuracy_plot.png)

**Figure 2.** Mean accuracy on the unlabeled points against the number of labels per class. Bars show one standard error over 20 random label sets.

**Assessment.** Label propagation is slow for the reason entry 04 identified: it is an explicit method on a stiff problem. Its step size is capped by $`\mu_{\max}`$ while its convergence is set by $`\mu_{\min}`$, a ratio of about $900$ here. Backward Euler removes the cap and reaches the steady state in a handful of steps, and Crank–Nicolson is the wrong tool for this job at large steps.

## 5. Limitations
- The convergence study uses one graph, one label set, and one seed. Other graphs have different eigenvalues, and so different step counts.
- The module handles two classes and unit weights only.
- We count steps and not running time. An implicit step costs a dense solve of order $d^2$, after a factorization of order $d^3$, and the Jacobian is stored as a dense matrix. This does not scale to large graphs; a sparse iterative solver is left for a future entry.
- The predicted step counts are estimates based on the slowest mode. Most are within 1 percent, but Crank–Nicolson at large steps needed about 27 percent fewer steps than predicted.
- Newton's stopping rule cannot be met when the step size is so large that rounding error in $hf$ exceeds the tolerance. This happened at $h=10^9$ in testing, and not in the experiment.
- Two moons is an easy dataset. The very low label rates at which the harmonic solution degrades \[3\] were not reached.
- Poisson learning \[3\], nonlinear flows such as graph Allen–Cahn, and active learning are left for future entries.

## References
\[1\] X. Zhu and Z. Ghahramani, _Learning from labeled and unlabeled data with label propagation_, Technical Report CMU-CALD-02-107, Carnegie Mellon University, 2002.

\[2\] X. Zhu, Z. Ghahramani, and J. Lafferty, _Semi-supervised learning using Gaussian fields and harmonic functions_, Proceedings of the 20th International Conference on Machine Learning, 2003, 912–919.

\[3\] J. Calder, B. Cook, M. Thorpe, and D. Slepčev, _Poisson learning: Graph based semi-supervised learning at very low label rates_, Proceedings of the 37th International Conference on Machine Learning, 2020, 1306–1316.