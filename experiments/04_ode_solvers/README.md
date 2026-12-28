# Fixed-Step ODE Solvers and Stiffness on a Graph
**Author:** Daniel Morgan<br>
**Code:** [`ode.py`](../../src/numerics/calc/ode.py), [`run.py`](run.py), [`analyze.py`](analyze.py), [`make_figures.py`](make_figures.py)

---
## 1. Summary
Here we present six fixed-step methods for ordinary differential equations: forward Euler, Heun's method, the classic fourth-order Runge–Kutta method, backward Euler, Crank–Nicolson, and velocity Verlet. The experiment asks what limits the step size on a *stiff* problem, where the solution has both fast and slow parts.

The test problem is the heat equation $u'=-Lu$ on a path graph with 50 nodes, whose eigenvalues span a factor of about $1,000$. Because the problem is linear, each method multiplies each eigenmode by a known factor per step, and the measured factors match the formulas to within $`7.4\times 10^{-10}`$. The explicit methods become unstable when the step size $h$ times the largest eigenvalue exceeds $2.000$ (forward Euler and Heun) or $2.785$ (Runge–Kutta), against predicted limits of $2$ and $2.7853$. As a result, they need at least 200 steps (forward Euler and Heun) or 144 steps (Runge–Kutta) to reach $t=100$ stably, and with 128 steps their errors exceed $10^{24}$. Backward Euler and Crank–Nicolson are stable at every step size tested: with 16 steps backward Euler's error is $`1.4\times 10^{-3}`$, and with 32 steps Crank–Nicolson's is $`9.4\times 10^{-6}`$. For all five methods the measured error equals the error predicted from the per-step factors, to six digits wherever the error is above $10^{-11}$.

## 2. Background
An initial value problem asks for $y(t)$ given $y'=f(t,y)$ and $y(t_0)$. Each method below takes steps of size $h$ from $`y_k`$ at time $`t_k`$ to $`y_{k+1}`$ \[1, Chapters 5–8\]:

- **Forward Euler.** $`y_{k+1}=y_k+hf(t_k,y_k)`$.
- **Heun.** Average the slope at the start with the slope at the forward Euler prediction.
- **Runge–Kutta 4.** Combine four slopes, at the start, twice at the middle, and at the end of the step, with weights $1,2,2,1$ over $6$.
- **Backward Euler.** Solve $`y_{k+1}=y_k+hf(t_{k+1},y_{k+1})`$ for $`y_{k+1}`$.
- **Crank–Nicolson.** Solve $`y_{k+1}=y_k+\tfrac{h}{2}\left(f(t_k,y_k)+f(t_{k+1},y_{k+1})\right)`$ for $`y_{k+1}`$.
- **Velocity Verlet.** For a second-order problem $x''=a(t,x)$: half a step in velocity, a full step in position, and another half step in velocity with the new acceleration \[2\].

The first three are *explicit*: the new state is computed directly. Backward Euler and Crank–Nicolson are *implicit*: the new state appears on both sides, so each step solves a system of equations. When the slope depends only on $t$, the methods reduce to quadrature rules: forward and backward Euler to the left and right Riemann sums, Heun and Crank–Nicolson to the trapezoid rule, and Runge–Kutta 4 to Simpson's rule.

**The test problem.** Let $L$ be the Laplacian of a graph, the diagonal matrix of degrees minus the adjacency matrix. The *heat equation* on the graph is $u'=-Lu$: each node's value moves toward the values of its neighbors. For the path graph on $n$ nodes with unit weights, the eigenvalues and eigenvectors of $L$ are known in closed form \[3\]:

```math
\lambda_k = 2-2\cos\!\left(\frac{\pi k}{n}\right), \qquad (v_k)_i = \cos\!\left(\frac{\pi k\,(i+\tfrac{1}{2})}{n}\right), \qquad k=0,\dots,n-1.
```

We quote these, and the script checks them numerically.

**Implementation.** The methods are implemented from scratch. The time loops are compiled with Numba's `njit` \[4\] when the right-hand side is itself compiled, and run as plain Python otherwise. The implicit methods solve each step with Newton's method for systems, using a central difference Jacobian written inside the loop and NumPy's `np.linalg.solve` for each update. The tests compare against SciPy's `solve_ivp` \[5\]. The experiment uses `np.polyfit` for fitted orders and this repo's `newton` to locate one stability limit.

## 3. Correctness and convergence
**Per-step factors.** Apply each one-step method to $y'=-\lambda y$ with $\lambda \gt 0$, and write $z=h\lambda$.

> **Lemma 1.** One step multiplies $y$ by the factor $R(z)$ in Table 1.

**Table 1.** Per-step factor of each method for $y'=-\lambda y$, with $z=h\lambda$.

| Method         | $R(z)$                                                      | $`R(z)-e^{-z}`$, leading term | Stable for      |
| :------------- | :---------------------------------------------------------- | :---------------------------- | :-------------- |
| Forward Euler  | $1-z$                                                       | $`-\tfrac{z^2}{2}`$           | $z\leq 2$       |
| Heun           | $`1-z+\tfrac{z^2}{2}`$                                      | $`+\tfrac{z^3}{6}`$           | $z\leq 2$       |
| Runge–Kutta 4  | $`1-z+\tfrac{z^2}{2}-\tfrac{z^3}{6}+\tfrac{z^4}{24}`$       | $`+\tfrac{z^5}{120}`$         | $z\leq 2.7853$  |
| Backward Euler | $`\tfrac{1}{1+z}`$                                          | $`+\tfrac{z^2}{2}`$           | every $z$       |
| Crank–Nicolson | $`\tfrac{1-z/2}{1+z/2}`$                                    | $`-\tfrac{z^3}{12}`$          | every $z$       |

**Proof.** Forward Euler gives $y-zy$ directly. For Heun, the prediction is $(1-z)y$, and averaging the slopes $-\lambda y$ and $-\lambda(1-z)y$ gives $`y-\tfrac{z}{2}(2-z)y`$. For Runge–Kutta 4, the four slopes are $-\lambda y$ times $1$, $`1-\tfrac{z}{2}`$, $`1-\tfrac{z}{2}+\tfrac{z^2}{4}`$, and $`1-z+\tfrac{z^2}{2}-\tfrac{z^3}{4}`$, and their weighted sum gives the stated polynomial. Backward Euler solves $w=y-zw$, and Crank–Nicolson solves $`w=y-\tfrac{z}{2}(y+w)`$. $\square$

The exact solution is multiplied by $e^{-z}$ over one step. The third column of Table 1 compares each factor with the series for $e^{-z}$: an error of order $z^{p+1}$ per step gives a method of order $p$ after $t/h$ steps. That the same orders hold for nonlinear problems is quoted from \[1, Chapter 5\].

**Stability.** A mode decays under the method only if $`|R(z)|\leq 1`$. Solving this for each row gives the last column: forward Euler and Heun need $z\leq 2$, Runge–Kutta 4 needs $z$ below the root of $R(z)=1$ near $2.7853$, and the implicit methods are stable for every $z \gt 0$ \[1, Chapter 7\]. The two implicit methods differ for large $z$: backward Euler's factor tends to $0$, while Crank–Nicolson's tends to $-1$, so it barely damps the fastest modes.

**Linear systems.** For $u'=-Lu$ with $L$ symmetric, write the initial state as $`u_0=\sum_k c_k v_k`$.

> **Lemma 2.** After $n$ steps, each method gives $`u_n=\sum_k c_k\,R(h\lambda_k)^n\,v_k`$, where the implicit steps are solved exactly.

**Proof.** Applied to $u'=-Lu$, one step of each method is multiplication by $R(hL)$, the same polynomial or rational function with $hL$ in place of $z$. Since $`Lv_k=\lambda_k v_k`$, this multiplies $`v_k`$ by $`R(h\lambda_k)`$. $\square$

The exact solution is $`u(t)=\sum_k c_k e^{-\lambda_k t}v_k`$, so Lemma 2 predicts the entire numerical error. It also explains stiffness. Accuracy depends on the slow modes that are still present, but an explicit method must satisfy $`h\lambda_{\max}\leq 2`$ or $2.7853$ for the fastest mode, long after that mode has decayed away.

**Velocity Verlet.** Verlet's behavior comes from an exact conservation law.

> **Lemma 3.** For $x''=-\omega^2x$, velocity Verlet with step size $h$ conserves $`Q=v^2+\omega^2\left(1-\tfrac{h^2\omega^2}{4}\right)x^2`$ exactly.

**Proof.** Write $`\alpha=1-\tfrac{h^2\omega^2}{2}`$ and $`s=1-\tfrac{h^2\omega^2}{4}`$. Substituting the half step into the full step gives $x'=\alpha x+hv$ and $v'=\alpha v-h\omega^2 s\,x$. Then

```math
v'^2+\omega^2 s\,x'^2 = (\alpha^2+h^2\omega^2 s)\,v^2+\omega^2 s\,(\alpha^2+h^2\omega^2 s)\,x^2,
```

since the cross terms cancel, and $`\alpha^2+h^2\omega^2 s=1`$. $\square$

When $h\omega \lt 2$, $Q$ is a positive combination of $v^2$ and $x^2$, so the solution stays bounded; when $h\omega \gt 2$ it is not, and the solution can grow. For the wave equation $u''=-Lu$, Lemma 3 applies to each eigenmode with $`\omega^2=\lambda_k`$, so the stability limit is $`h \lt 2/\sqrt{\lambda_{\max}}`$. The true energy differs from the conserved one by $`\tfrac{h^2\lambda_k}{4}`$ times each mode's potential energy, which gives a bound on the relative energy error at every step: $z/(1-z)$ with $`z=h^2\lambda_{\max}/4`$. The energy error therefore oscillates and never drifts \[2\].

## 4. Evaluation
**Setup.** We used the path graph with 50 nodes, for which $`\lambda_{\max}=3.996053`$ and the smallest nonzero eigenvalue is $`3.946543\times 10^{-3}`$. The initial state is $1$ at one end of the path and $0$ elsewhere, which excites every eigenmode. Errors are the largest entry of the difference from the exact solution at $t=100$, for $16,32,\dots,4096$ steps. The implicit methods used a Newton tolerance of $10^{-13}$. Orders were fitted by least squares on logarithmic axes over the sizes with at least 256 steps and an error above $10^{-12}$. The experiment has no randomness.

**Checks with known answers.** The closed-form eigenpairs satisfy $`Lv_k=\lambda_k v_k`$ with a largest residual of $`1.6\times 10^{-14}`$, and the compiled right-hand side agrees exactly with multiplication by $-L$.

**Per-step factors and stability limits.** Taking one step and projecting onto the eigenvectors gives the measured factor of every mode. We did this for $h=0.5$, $5$, and $50$, covering $h\lambda$ from $`2\times 10^{-3}`$ to $200$.

![Size of the per-step factor against step size times eigenvalue for five methods, measured and predicted](results/factor_plot.png)

**Figure 1.** Size of the per-step factor against $h\lambda$, on logarithmic axes. Markers are measured from one step of each method on the path graph, one marker per eigenmode and step size. Curves are the formulas of Table 1. A method is stable where its curve is at or below the dotted line at $1$.

**Table 2.** Agreement of the measured factors with Table 1, and the stability limit in $`h\lambda_{\max}`$. The gap is relative to the larger of $1$ and the size of the predicted factor. The limit was found by scanning $`h\lambda_{\max}`$ from $1.5$ to $3.5$ in steps of $0.001$.

| Method         | Largest gap in factors    | Measured limit | Predicted limit |
| :------------- | ------------------------: | -------------: | --------------: |
| Forward Euler  | $`3.9\times 10^{-15}`$    | 2.000          | 2               |
| Heun           | $`3.1\times 10^{-13}`$    | 2.000          | 2               |
| Runge–Kutta 4  | $`7.4\times 10^{-10}`$    | 2.785          | 2.7853          |
| Backward Euler | $`5.4\times 10^{-15}`$    | none found     | none            |
| Crank–Nicolson | $`1.0\times 10^{-14}`$    | none found     | none            |

Every factor matches its formula, and each explicit method's limit matches to the resolution of the scan. The larger gaps for Heun and Runge–Kutta 4 are consistent with rounding: at $h=50$ their fastest modes grow by factors of up to about $10^4$ and $10^7$ in one step, and rounding error of that relative size reaches the coefficients of the slow modes.

**Error at a fixed time.**

![Largest error at t = 100 against the number of steps for five methods, measured and predicted](results/error_plot.png)

**Figure 2.** Largest error at $t=100$ against the number of steps $n$, on logarithmic axes. Markers are measured, and dashed lines are the errors predicted by Lemma 2. The vertical axis is cut off at $10^{3}$ and $10^{-15}$, so the explicit methods appear only from 256 steps. From there the forward Euler markers lie underneath the backward Euler ones.

**Table 3.** Largest error at $t=100$. The second column is $`h\lambda_{\max}`$.

| Steps | $`h\lambda_{\max}`$ | Forward Euler           | Heun                    | Runge–Kutta 4            | Backward Euler          | Crank–Nicolson          |
| ----: | ------------------: | ----------------------: | ----------------------: | -----------------------: | ----------------------: | ----------------------: |
| 16    | 24.975              | $`3.3\times 10^{20}`$   | $`3.3\times 10^{37}`$   | $`1.5\times 10^{64}`$    | $`1.4\times 10^{-3}`$   | $`1.0\times 10^{-2}`$   |
| 32    | 12.488              | $`1.2\times 10^{32}`$   | $`1.6\times 10^{56}`$   | $`5.1\times 10^{89}`$    | $`6.7\times 10^{-4}`$   | $`9.4\times 10^{-6}`$   |
| 128   | 3.122               | $`2.0\times 10^{39}`$   | $`3.9\times 10^{53}`$   | $`4.0\times 10^{24}`$    | $`1.7\times 10^{-4}`$   | $`5.4\times 10^{-7}`$   |
| 256   | 1.561               | $`8.2\times 10^{-5}`$   | $`2.7\times 10^{-7}`$   | $`3.3\times 10^{-12}`$   | $`8.3\times 10^{-5}`$   | $`1.3\times 10^{-7}`$   |
| 1,024 | 0.390               | $`2.1\times 10^{-5}`$   | $`1.7\times 10^{-8}`$   | $`1.3\times 10^{-14}`$   | $`2.1\times 10^{-5}`$   | $`8.4\times 10^{-9}`$   |
| 4,096 | 0.098               | $`5.1\times 10^{-6}`$   | $`1.0\times 10^{-9}`$   | $`9.7\times 10^{-17}`$   | $`5.2\times 10^{-6}`$   | $`5.2\times 10^{-10}`$  |

The explicit methods fail at every size where $`h\lambda_{\max}`$ is above their limit and work at every size below it. The limits predict a minimum of 200 steps for forward Euler and Heun and 144 for Runge–Kutta 4; among the sizes tested, 256 is the first that works. Nothing about accuracy requires so many steps: backward Euler with 16 steps already has an error of $`1.4\times 10^{-3}`$, and Crank–Nicolson with 32 steps is about as accurate as forward Euler with 2,048 ($`9.4\times 10^{-6}`$ against $`1.0\times 10^{-5}`$).

Three further predictions of Table 1 show up in the stable rows. Forward and backward Euler have nearly the same error, since their leading terms differ only in sign. Heun's error is twice Crank–Nicolson's ($2.02$ times at 256 steps), matching $z^3/6$ against $z^3/12$. And at 16 steps Crank–Nicolson is worse than backward Euler, because its factor for the fastest mode is $-0.85$, which has only decayed to about $0.08$ after 16 steps.

**Measured against predicted error.** The ratio of measured to predicted error is $1.000000$ for all five methods at every size from 16 to 128 steps, including the unstable runs, and for every method except Runge–Kutta 4 it stays within $`2\times 10^{-5}`$ of $1$ at all sizes. For Runge–Kutta 4 the ratio is $1.000049$ at 256 steps and then drifts, to $1.005$, $1.02$, $0.17$, and $0.02$. Those errors are below $10^{-12}$, where the comparison is limited by rounding in evaluating the prediction itself: Figure 2 shows the predicted curve leveling off near $`5\times 10^{-15}`$ while the measured error keeps falling.

**Table 4.** Fitted orders.

| Method         | Measured | Predicted |
| :------------- | -------: | --------: |
| Forward Euler  | 0.999    | 1         |
| Heun           | 2.003    | 2         |
| Runge–Kutta 4  | not fitted | 4       |
| Backward Euler | 1.001    | 1         |
| Crank–Nicolson | 2.000    | 2         |

Runge–Kutta 4 has only one stable size with an error above the fitting floor. Its errors do fall by factors of $16.1$, $16.2$, and $16.7$ at each doubling from 256 to 2,048 steps, close to the $2^4=16$ of a fourth-order method.

**Aside: the wave equation with velocity Verlet.** We solved $u''=-Lu$ on the same graph for 2,000 steps, starting at rest with one end displaced. The predicted stability limit is $`2/\sqrt{\lambda_{\max}}=1.00049`$.

**Table 5.** Velocity Verlet on the wave equation. The drift is the largest relative change in energy over the run, and the bound is $z/(1-z)$ from section 3. The modified energy is the sum of Lemma 3's conserved quantity over the modes.

| $h$   | Energy drift             | Bound                  | Drift in modified energy | Final energy over initial |
| ----: | -----------------------: | ---------------------: | -----------------------: | ------------------------: |
| 0.25  | $`2.9\times 10^{-2}`$    | $`6.7\times 10^{-2}`$  | $`5.6\times 10^{-15}`$   | 0.985                     |
| 0.5   | $`1.1\times 10^{-1}`$    | $`3.3\times 10^{-1}`$  | $`4.4\times 10^{-15}`$   | 0.941                     |
| 1.0   | $`3.8\times 10^{-1}`$    | $`1.0\times 10^{3}`$   | $`6.0\times 10^{-15}`$   | 1.000                     |
| 1.001 | $`1.3\times 10^{106}`$   | none                   | not conserved            | $`1.3\times 10^{106}`$    |

Below the limit, the energy error stays inside the bound and the modified energy is conserved to rounding, as Lemma 3 predicts. A step size $0.05$ percent above the limit is unstable: the fastest mode is predicted to grow by a factor of about $1.066$ per step, and the energy grows by $106$ orders of magnitude.

**Assessment.** On this problem the step size of the explicit methods is set by stability and not by accuracy, and the limit is the one their per-step factors predict. The implicit methods remove the limit. Between them, backward Euler is the safer choice at very large steps and Crank–Nicolson is more accurate once the fastest modes are damped.

## 5. Limitations
- The step size is fixed. Adaptive step size control and multistep methods are not implemented.
- By default, each Newton update builds a dense Jacobian from $2d$ evaluations of the right-hand side and solves a dense system, a cost of order $d^3$ for $d$ equations. A constant Jacobian can be supplied instead, as [entry 05](../05_label_propagation/README.md) does, but it is still stored and factored as a dense matrix, which is not practical for large graphs.
- We compare methods in steps and did not measure running time. An implicit step costs far more than an explicit one, so fewer steps does not by itself mean less work.
- The experiment uses one graph, one initial state, and a linear problem. Nonlinear problems appear only in the unit tests.
- Runge–Kutta 4's order could not be fitted here, because its errors are near the rounding level as soon as it is stable.
- An unstable explicit run returns its very large values and does not raise an error. Tests marked `xfail` record this for a stiff problem.
- The compiled path needs a right-hand side compiled with Numba, and extra arguments of types that Numba supports.
- Velocity Verlet requires an acceleration that does not depend on the velocity.
- The stability scan has a resolution of $0.001$ and stops at $3.5$; for the implicit methods, the factor measurements extend to $h\lambda=200$.
- The orders for nonlinear problems and the eigenpairs of the path graph are quoted from \[1, 3\], not proved here.

## References
\[1\] R. J. LeVeque, _Finite difference methods for ordinary and partial differential equations_, SIAM, Philadelphia, 2007.

\[2\] E. Hairer, C. Lubich, and G. Wanner, _Geometric numerical integration illustrated by the Störmer–Verlet method_, Acta Numerica 12 (2003), 399–450.

\[3\] G. Strang, _The discrete cosine transform_, SIAM Review 41 (1999), no. 1, 135–147.

\[4\] Numba Developers, _Numba documentation_, [https://numba.readthedocs.io/](https://numba.readthedocs.io/) (accessed December 27, 2026).

\[5\] SciPy Developers, _scipy.integrate.solve_ivp_, SciPy Reference, [https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html) (accessed December 27, 2026).