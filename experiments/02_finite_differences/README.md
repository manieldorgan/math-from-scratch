# Finite Differences and the Best Step Size in n Dimensions
**Author:** Daniel Morgan<br>
**Code:** [`differentiation.py`](../../src/numerics/calc/differentiation.py), [`run.py`](run.py), [`analyze.py`](analyze.py), [`make_figures.py`](make_figures.py)

---
## 1. Summary
Here we present *finite difference* approximations of derivatives: the forward, backward, and central differences in one variable, and the partial derivative, directional derivative, gradient, Jacobian, divergence, curl, Laplacian, and Hessian built from them. The experiment asks how the best step size and the smallest achievable error of the gradient change as the dimension $n$ grows.

We tested the gradient of $`f(x)=\sum_i e^{x_i}`$ at random points in the unit cube, for $n=1,2,4,\dots,1024$ and 55 step sizes between $10^{-10}$ and $10^{-1}$. The smallest relative error grew with $n$ for both methods: from $`9.09\times 10^{-9}`$ at $n=1$ to $`2.07\times 10^{-7}`$ at $n=1024$ for the forward difference, and from $`8.42\times 10^{-12}`$ to $`8.08\times 10^{-10}`$ for the central difference. The best step size grew as well, by factors of about $21$ and $10$. A model that balances truncation error against rounding error predicts growth like $n^{1/2}$ and $n^{2/3}$ for the smallest errors. The measured exponents were $0.448$ and $0.645$. The model's absolute level was too high: measured errors were between $0.40$ and $0.67$ of the predicted ones.

## 2. Background
Let $`f:ℝ^n\to ℝ`$, let $`e_i`$ be the $i$-th standard basis vector, and let $h \gt 0$ be a *step size*. The three difference quotients for the partial derivative $`\partial_i f(x)`$ are

```math
\frac{f(x+he_i)-f(x)}{h}, \qquad \frac{f(x)-f(x-he_i)}{h}, \qquad \frac{f(x+he_i)-f(x-he_i)}{2h},
```

called *forward*, *backward*, and *central* \[1, §5.7; 2, Chapter 1\]. Everything else in the module is assembled from these:

- The gradient applies a quotient to every coordinate. The one-sided methods evaluate $f$ at $n+1$ points, and the central method at $2n$ points. All of the points are passed to $f$ in a single call.
- The directional derivative along $v$ replaces $`e_i`$ with $v$, so it costs two function values in any dimension.
- For a vector field $`F:ℝ^n\to ℝ^m`$, column $j$ of the Jacobian is the quotient of $F$ along $`e_j`$. The divergence is the sum of the diagonal entries when $m=n$, and the curl is built from the off-diagonal entries when $m=n=3$.
- The Laplacian sums the central second difference $`(f(x+he_i)-2f(x)+f(x-he_i))/h^2`$ over $i$. The Hessian uses the same formula on its diagonal and a four-point formula for mixed partial derivatives.

The first differences divide by the step that was actually taken in float64, for example `(x[i] + h) - x[i]`, which removes the rounding error of the step itself \[1, §5.7\].

All of the difference formulas are implemented from scratch, with NumPy used for array arithmetic. A function passed to the module must accept a batch of points and return one value per point.

## 3. Correctness and convergence
**Truncation error.** The error of a difference quotient in exact arithmetic is called its *truncation error*.

> **Lemma 1.** Let $f$ have continuous third partial derivatives along coordinate $i$ on the segment from $`x-he_i`$ to $`x+he_i`$. Then there are points $\xi$ and $\eta$ on that segment with
>
> ```math
> \frac{f(x+he_i)-f(x)}{h}=\partial_i f(x)+\frac{h}{2}\,\partial_i^2 f(\xi)
> ```
>
> and
>
> ```math
> \frac{f(x+he_i)-f(x-he_i)}{2h}=\partial_i f(x)+\frac{h^2}{6}\,\partial_i^3 f(\eta).
> ```

**Proof.** Apply Taylor's theorem with the Lagrange remainder to $g(t)=f(x+te_i)$. For the first claim, $`g(h)=g(0)+hg'(0)+\tfrac{h^2}{2}g''(t_1)`$ for some $`t_1`$ between $0$ and $h$, and rearranging gives the result with $`\xi=x+t_1e_i`$. For the second, expand to third order in both directions:

```math
g(\pm h)=g(0)\pm hg'(0)+\frac{h^2}{2}g''(0)\pm\frac{h^3}{6}g'''(t_\pm).
```

Subtracting and dividing by $2h$ leaves $`g'(0)+\tfrac{h^2}{6}\cdot\tfrac{1}{2}(g'''(t_+)+g'''(t_-))`$. Since $g'''$ is continuous, the intermediate value theorem gives a point $`t_2`$ where $g'''$ equals this average, and $`\eta=x+t_2e_i`$. $\square$

So the forward difference converges at rate $O(h)$ and the central difference at rate $O(h^2)$. The backward difference is the forward difference with $h$ replaced by $-h$.

**Rounding error.** A correctly rounded value of $f$ has a relative error of at most $\varepsilon/2$, where $`\varepsilon=2^{-52}\approx 2.2\times 10^{-16}`$, so the difference of two such values has an error of at most about $\varepsilon|f(x)|$. The forward quotient divides this by $h$ and the central quotient by $2h$. We therefore model the rounding error in each gradient component as $`\varepsilon|f(x)|/(qh)`$, with $q=1$ for forward and $q=2$ for central. This is a modeling assumption and not a bound, because evaluating $f$ involves more than one rounding \[3, Chapter 4\].

**The best step size.** Shrinking $h$ reduces truncation error and increases rounding error, so there is a best step size \[1, §5.7\]. Write the relative truncation error of the whole gradient as $ch^p$, with $p=1$ for forward and $p=2$ for central, and the relative rounding error as $\rho/h$, where

```math
\rho=\frac{\varepsilon\sqrt{n}|f(x)|}{q\,\lVert\nabla f(x)\rVert}.
```

Treating the two errors as uncorrelated, the model for the relative error $E$ is

```math
E(h)^2=c^2h^{2p}+\frac{\rho^2}{h^2}.
```

Setting the derivative with respect to $h$ to zero gives the best step size $`h_*`$ and the smallest error $`E_*`$:

```math
h_*=\left(\frac{\rho^2}{pc^2}\right)^{1/(2p+2)}, \qquad E_*=c\,h_*^{\,p}\sqrt{1+p}.
```

Hence $`h_*`$ scales like $`\rho^{1/(p+1)}`$ and $`E_*`$ like $`\rho^{p/(p+1)}`$.

**What this predicts for dimension.** The dimension enters only through $\rho$. For our test function $`f(x)=\sum_i e^{x_i}`$, every partial derivative of every order is $`e^{x_i}`$, so by Lemma 1 the truncation error vector is $\tfrac{h}{2}\nabla f$ (forward) or $\tfrac{h^2}{6}\nabla f$ (central) to leading order. The relative truncation error is therefore $h/2$ or $h^2/6$ at every point and in every dimension. Meanwhile $|f|$ grows like $n$ and $\lVert\nabla f\rVert$ like $\sqrt{n}$, so $\rho$ grows like $n$; for points drawn uniformly from the unit cube, $\rho\approx 0.96\,\varepsilon n / q$ when $n$ is large. The predictions are:

**Table 1.** Predicted growth with dimension.

| Method  | $c$   | $p$ | Best step size | Smallest error |
| :------ | :---- | :-- | :------------- | :------------- |
| Forward | $1/2$ | $1$ | $n^{1/2}$      | $n^{1/2}$      |
| Central | $1/6$ | $2$ | $n^{1/3}$      | $n^{2/3}$      |

## 4. Evaluation
**Setup.** For each $n=2^k$ with $k=0,\dots,10$, we drew points uniformly from the unit cube with NumPy's `default_rng` seeded with 0. The number of points was $\max(5,\lceil 320/n\rceil)$, so that at least 320 gradient components are pooled at every size: 320 points at $n=1$, 10 at $n=32$, and 5 for $n\geq 64$. At each point we computed the forward and central gradients for 55 step sizes, logarithmically spaced from $10^{-10}$ to $10^{-1}$ (six per factor of 10). The relative error at a point is the 2-norm of the gradient error divided by the 2-norm of the exact gradient, and we pooled points by taking the root mean square. The *best step size* is the grid value with the smallest pooled error. The model value of $\rho$ is pooled over the same points.

**Check with a known answer.** For $`f(x)=\sum_i x_i^2`$ at the integer point $(1,\dots,8)$ with $h=1$, every value is exact in float64. Lemma 1 gives a central error of $0$ and a forward error of exactly $\tfrac{h}{2}\cdot 2=1$ in every component. The script reproduces both exactly.

**Error against step size.**

![Pooled relative gradient error against step size for three dimensions, with one panel per method](results/step_plot.png)

**Figure 1.** Pooled relative error of the gradient against step size $h$, on logarithmic axes, for $n=1$, $32$, and $1024$. The left panel is the forward difference and the right panel is the central difference. Solid curves are measured, and the dashed curve of the same color is the model of section 3.

To the right of each minimum, truncation error dominates. For $n=32$, the fitted slope of the error against $h$ is $1.000$ for the forward difference (for $h$ between $10^{-5}$ and $10^{-2}$) and $2.000$ for the central difference (for $h$ between $10^{-3}$ and $10^{-1}$), matching the orders $1$ and $2$ of Lemma 1. To the left of the minimum, rounding error dominates and the model predicts a slope of $-1$; we did not fit this branch.

**Growth with dimension.**

![Best step size and smallest relative error against dimension for both methods](results/dimension_plot.png)

**Figure 2.** Best step size (left) and smallest pooled relative error (right) against dimension $n$, on logarithmic axes. Markers are measured, and dashed lines are the model of section 3.

**Table 2.** Measured and model values at three dimensions.

| Method  | $n$    | Best $h$, measured     | Best $h$, model        | Smallest error, measured | Smallest error, model   |
| :------ | -----: | ---------------------: | ---------------------: | -----------------------: | ----------------------: |
| Forward | 1      | $`1.47\times 10^{-8}`$ | $`2.11\times 10^{-8}`$ | $`9.09\times 10^{-9}`$   | $`1.49\times 10^{-8}`$  |
| Forward | 32     | $`6.81\times 10^{-8}`$ | $`1.17\times 10^{-7}`$ | $`3.77\times 10^{-8}`$   | $`8.26\times 10^{-8}`$  |
| Forward | 1,024  | $`3.16\times 10^{-7}`$ | $`6.61\times 10^{-7}`$ | $`2.07\times 10^{-7}`$   | $`4.68\times 10^{-7}`$  |
| Central | 1      | $`4.64\times 10^{-6}`$ | $`7.78\times 10^{-6}`$ | $`8.42\times 10^{-12}`$  | $`1.75\times 10^{-11}`$ |
| Central | 32     | $`1.47\times 10^{-5}`$ | $`2.44\times 10^{-5}`$ | $`8.68\times 10^{-11}`$  | $`1.71\times 10^{-10}`$ |
| Central | 1,024  | $`4.64\times 10^{-5}`$ | $`7.74\times 10^{-5}`$ | $`8.08\times 10^{-10}`$  | $`1.73\times 10^{-9}`$  |

**Table 3.** Fitted exponents of growth with $n$, from least-squares lines through all 11 sizes on logarithmic axes.

| Quantity                | Measured | Predicted |
| :---------------------- | -------: | --------: |
| Forward, best step size | 0.448    | 0.500     |
| Forward, smallest error | 0.448    | 0.500     |
| Central, best step size | 0.322    | 0.333     |
| Central, smallest error | 0.645    | 0.667     |

Both quantities grow with dimension for both methods. From $n=1$ to $n=1024$ the smallest error grew by a factor of about $23$ for the forward difference and $96$ for the central difference, against model factors of about $31$ and $99$. The central exponents are within $0.03$ of the predictions. The forward exponents fall short by $0.05$.

The model's level is less accurate than its slope. Measured smallest errors were $0.40$ to $0.67$ of the model's for the forward difference, and $0.46$ to $0.54$ for the central difference, so the assumed rounding error of $`\varepsilon|f|`$ in each difference of function values is too pessimistic. For the central difference this ratio is nearly constant across $n$, which is why its exponent agrees well. For the forward difference the ratio varies between $0.40$ and $0.67$ with no clear trend. With only 5 points at each size from $n=64$ up, the fitted exponent is uncertain.

In practical terms, the forward difference gives about 8 correct digits at $n=1$ and fewer than 7 at $n=1024$, and the central difference gives about 11 and 9. The central difference stays more accurate at every size, by a factor of about $1,080$ at $n=1$ and $256$ at $n=1024$, at roughly twice the number of function values. A fixed step size tuned for $n=1$ is about 10 to 20 times smaller than the best one at $n=1024$.

**Aside: second derivatives.** Second differences lose more accuracy, because rounding error is divided by $h^2$. In one variable the central second difference has truncation error $\tfrac{h^2}{12}f''''$ and rounding error of roughly $`2\varepsilon|f|/h^2`$, so the best step size scales like $\varepsilon^{1/4}$ and the smallest error like $\varepsilon^{1/2}$, against $\varepsilon^{2/3}$ for the central first difference. We ran the same sweep on $e^x$ at 320 random points in the unit interval. The smallest pooled relative error was $`8.21\times 10^{-12}`$ (at $`h=4.64\times 10^{-6}`$) for the first derivative, and $`4.66\times 10^{-9}`$ (at $`h=2.15\times 10^{-4}`$) for the second derivative, about $570$ times larger. The rough model above gives $`1.22\times 10^{-8}`$ at $`h=2.70\times 10^{-4}`$.

**Assessment.** The question was how the best step size and the smallest gradient error change with dimension. Both grow, at rates close to those the model predicts, and the reason is that rounding error scales with $|f|$, which grows with $n$ for this function, while truncation error does not.

## 5. Limitations
- The step size is absolute and is the same for every coordinate. The default step is too small when $|x|$ is large: at $x=10^{10}$ it spans only 3 float64 spacings, and the default central derivative of $x^2$ is wrong in the third digit. A test marked `xfail` records this. A step too small to change $x$ at all raises an error.
- We tested one function, a sum of exponentials, and one distribution of points. The dimension effect comes from $|f|$ growing faster than $\lVert\nabla f\rVert$. A function whose size does not grow with $n$ would not show it, and we did not test one.
- The rounding model's constant is assumed and not derived, and it overestimates the measured error by a factor of about 1.5 to 2.5.
- The best step size is located on a grid whose neighboring values differ by a factor of about $1.47$, so its values and fitted exponents are coarse. For example, $n=4$ and $n=8$ share the same best step size.
- Sizes $n\geq 64$ use only 5 points, and we give no uncertainty estimate for the fitted exponents.
- The second-derivative aside covers one variable only. The Laplacian and Hessian were not tested across dimension. 
- Only the first-order one-sided and second-order central formulas are implemented. Higher-order formulas, Richardson extrapolation, the complex-step method, and automatic differentiation are more accurate and are not implemented.
- The directional derivative divides by $h$ and not by the step actually taken, the Hessian costs $2n^2+1$ function values, and the curl accepts 3 dimensions only.
- We compare cost in function values and did not measure running time.

## References
\[1\] W. H. Press, S. A. Teukolsky, W. T. Vetterling, and B. P. Flannery, _Numerical recipes in Fortran 77: The art of scientific computing_, 2nd ed., Cambridge University Press, Cambridge, 1992.

\[2\] R. J. LeVeque, _Finite difference methods for ordinary and partial differential equations_, SIAM, Philadelphia, 2007.

\[3\] N. J. Higham, _Accuracy and stability of numerical algorithms_, 2nd ed., SIAM, Philadelphia, 2002.

\[4\] SciPy Developers, _scipy.optimize.approx_fprime_, SciPy Reference, [https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.approx_fprime.html](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.approx_fprime.html) (accessed December 27, 2026).