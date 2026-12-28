# Quadrature Rules and When Higher Order Helps
**Author:** Daniel Morgan<br>
**Code:** [`quadrature.py`](../../src/numerics/calc/quadrature.py), [`run.py`](run.py), [`analyze.py`](analyze.py), [`make_figures.py`](make_figures.py)

---
## 1. Summary
Here we present rules for approximating a definite integral from equally spaced samples: the left, right, and midpoint Riemann sums, a *tangent rule* that adds a triangle to each rectangle of the left sum, the trapezoid rule, Simpson's rule, Romberg integration, and a Lebesgue sum. The experiment asks when a rule of higher order is actually more accurate.

We tested six rules on three integrands. On $e^x$ over [0, 1], which is smooth, the measured orders match theory ($1$ for left and right, $2$ for midpoint, tangent, and trapezoid, and $4$ for Simpson) to within $0.001$, and with 256 slices Simpson's error of $`2.2\times 10^{-12}`$ is about a million times smaller than the trapezoid rule's $`2.2\times 10^{-6}`$. On $\sqrt{x}$ over [0, 1], whose slope is infinite at $0$, the midpoint, trapezoid, and Simpson rules all fall to order $1.5$, and Simpson is only $2.5$ times more accurate than the trapezoid rule and less accurate than the midpoint rule. On $e^{\cos x}$ over a full period, the trapezoid rule converges faster than any power of the step: its error is $`1.3\times 10^{-6}`$ with 8 slices, where Simpson's is $`1.1\times 10^{-2}`$. In every case the measured errors agree with the predicted leading terms.

## 2. Background
Let $`I=\int_a^b f(x)\,dx`$, split [a, b] into $n$ slices of width $h=(b-a)/n$, and let $`x_i=a+ih`$. The rules are:

- **Riemann sums.** Sum $h\,f$ over one point per slice: the left end, the right end, or the midpoint.
- **Tangent rule.** On each slice, replace $f$ with its tangent line at the left end. This adds a triangle of area $`\tfrac{1}{2}f'(x_i)h^2`$ to each rectangle of the left sum, and it needs the derivative $f'$.
- **Trapezoid rule.** Join neighboring samples with straight lines. It is the average of the left and right sums.
- **Simpson's rule.** Fit a parabola through the samples of each pair of slices, which gives the weights $1,4,2,4,\dots,2,4,1$ times $h/3$ and needs $n$ even.
- **Romberg integration.** Compute trapezoid estimates with $1,2,4,\dots$ slices and combine them to cancel the error terms in turn \[1, §4.3\].
- **Lebesgue sum.** Slice the range of $f$ into bands and add, for each band, its lower value times the measure of the set where $f$ lies in the band.

Three relations connect them. If the slope in the tangent rule is replaced with the forward difference $`(f(x_{i+1})-f(x_i))/h`$, each triangle ends on the next sample and the rule becomes the trapezoid rule. If the tangent is taken at the midpoint of the slice, the triangles on its two halves cancel, which gives the midpoint rule. And Simpson's rule with $2n$ slices is $(2M+T)/3$, where $M$ and $T$ are the midpoint and trapezoid estimates with $n$ slices.

The Lebesgue sum has to estimate each measure by counting sample points, so numerically it is the midpoint sum with every sample rounded down to the bottom of its band. It is included to illustrate the definition and is not part of the experiment.

All of the rules are implemented from scratch. The code uses NumPy's `np.linspace` for the nodes, `np.sum` and `np.dot` for the sums, and `np.bincount` to count samples per band. Every function passed to the module must accept an array of points. The tests compare against SciPy's `trapezoid`, `simpson`, and `quad` \[5\]. The experiment uses `np.polyfit` for fitted orders and `math.lgamma` in a power series for Bessel functions.

## 3. Correctness and convergence
We write errors as the estimate minus the exact integral.

**Smooth integrands.** The error on one slice comes from Taylor's theorem.

> **Lemma 1.** Let $f$ have a continuous second derivative on a slice $[x,x+h]$ with midpoint $c$. Then there are points $`\xi_1,\xi_2,\xi_3`$ in the slice with
>
> ```math
> \int_x^{x+h} f(t)\,dt = h f(x) + \frac{h^2}{2}f'(\xi_1) = h f(x) + \frac{h^2}{2}f'(x) + \frac{h^3}{6}f''(\xi_2) = h f(c) + \frac{h^3}{24}f''(\xi_3).
> ```

**Proof.** By Taylor's theorem, $`f(x+t)=f(x)+t f'(\eta_t)`$ and $`f(x+t)=f(x)+t f'(x)+\tfrac{t^2}{2}f''(\zeta_t)`$ for points $`\eta_t,\zeta_t`$ in the slice. Integrate over $t$ from $0$ to $h$. Since $t$ and $t^2$ do not change sign, the mean value theorem for integrals replaces $`f'(\eta_t)`$ and $`f''(\zeta_t)`$ with single values, which gives the first two equalities. For the third, expand about $c$ and integrate over $t$ from $-h/2$ to $h/2$: the term $t f'(c)$ integrates to zero, and $`\int t^2/2\,dt=h^3/24`$. $\square$

Summing over the $n=(b-a)/h$ slices loses one power of $h$, and sums such as $`\sum_i f''(\xi_i)h`$ tend to $f'(b)-f'(a)$. With the corresponding results for the trapezoid and Simpson rules, which we quote \[1, §4.1–4.2; 2\], the leading errors are:

**Table 1.** Leading error of each rule for a smooth integrand, as estimate minus exact.

| Rule      | Order | Leading error                         |
| :-------- | :---- | :------------------------------------ |
| Left      | 1     | $`-\tfrac{h}{2}(f(b)-f(a))`$          |
| Right     | 1     | $`+\tfrac{h}{2}(f(b)-f(a))`$          |
| Midpoint  | 2     | $`-\tfrac{h^2}{24}(f'(b)-f'(a))`$     |
| Tangent   | 2     | $`-\tfrac{h^2}{6}(f'(b)-f'(a))`$      |
| Trapezoid | 2     | $`+\tfrac{h^2}{12}(f'(b)-f'(a))`$     |
| Simpson   | 4     | $`+\tfrac{h^4}{180}(f'''(b)-f'''(a))`$ |

The tangent rule therefore gains a full order over the left sum, but its error is twice the trapezoid rule's and four times the midpoint rule's. Romberg integration rests on the Euler–Maclaurin formula, which says the trapezoid error is a series in $h^2,h^4,\dots$ for a smooth integrand \[2\]; we quote this and do not prove it.

**An endpoint singularity.** These results need bounded derivatives. For $\sqrt{x}$ on [0, 1], an extension of the Euler–Maclaurin formula \[3\] gives the trapezoid error

```math
T_n - I = \zeta(-\tfrac{1}{2})\,h^{3/2} + \frac{h^2}{24} + \dots, \qquad \zeta(-\tfrac{1}{2})\approx -0.2079,
```

where $\zeta$ is the Riemann zeta function. We quote this. The other rules follow from it. The left and right sums differ from the trapezoid rule by $\mp h/2$, so they keep order $1$. The identities $`M_n=2T_{2n}-T_n`$ and $`S_n=(4T_n-T_{n/2})/3`$ give leading errors of $`(2^{-1/2}-1)\,\zeta(-\tfrac{1}{2})\,h^{3/2}`$ for the midpoint rule and $`\tfrac{1}{3}(4-2^{3/2})\,\zeta(-\tfrac{1}{2})\,h^{3/2}`$ for Simpson's rule. All three have order $1.5$: fitting parabolas does not help when the error comes from the endpoint.

**A periodic integrand.** For $`f(x)=e^{\cos x}`$ on $[0,2\pi]$, the Fourier series is $`f(x)=\sum_k I_k(1)e^{ikx}`$, where $`I_k`$ is the modified Bessel function \[4, §10.35\], and the exact integral is $`2\pi I_0(1)`$.

> **Lemma 2.** The trapezoid rule with $n$ slices on $[0,2\pi]$ gives $2\pi$ for $e^{ikx}$ when $n$ divides $k$, and $0$ otherwise.

**Proof.** The endpoint values agree, so the rule is $`\tfrac{2\pi}{n}\sum_{m=0}^{n-1}r^m`$ with $`r=e^{2\pi ik/n}`$. If $n$ divides $k$ then $r=1$ and the sum is $n$. Otherwise the geometric sum is $(r^n-1)/(r-1)=0$. $\square$

Applying the rule term by term, with $`I_{-k}=I_k`$,

```math
T_n - I = 4\pi\sum_{j\geq 1} I_{jn}(1) \approx 4\pi I_n(1) \approx \frac{4\pi}{2^n\,n!},
```

which shrinks faster than any power of $h$ \[2\]. Three consequences follow. The left and right sums equal the trapezoid rule, because $f(0)=f(2\pi)$. The tangent rule also equals it: its triangles add $h/2$ times the left sum of $f'$, and the terms of that sum cancel in pairs. Finally, $`M_n=2T_{2n}-T_n`$ gives a midpoint error of about $`-4\pi I_n(1)`$, and $`S_n=(4T_n-T_{n/2})/3`$ gives a Simpson error of about $`-\tfrac{4\pi}{3}I_{n/2}(1)`$. So Simpson's rule with $n$ slices is predicted to be about as accurate as the trapezoid rule with $n/2$.

## 4. Evaluation
**Setup.** For $e^x$ and $\sqrt{x}$ on [0, 1] we used $n=2^k$ slices with $k=1,\dots,16$. Orders were fitted by least squares on logarithmic axes, over the sizes with $n\geq 16$ and an error above $10^{-11}$, which keeps rounding error out of the fit. For $e^{\cos x}$ on $[0,2\pi]$ we used $n=2,4,\dots,24$. The exact integrals are $e-1$, $2/3$, and $`2\pi I_0(1)=7.954926521012846`$, the last computed from the power series of $`I_0`$ and not from any quadrature rule. The tangent rule is left out for $\sqrt{x}$, because the derivative is infinite at $0$. The experiment has no randomness.

**Check with a known answer.** For $x^2$ on [0, 1] with four slices, Table 1's trapezoid error is exact, because $f''$ is constant: $1/96$. Simpson's rule is exact for cubics. The script gives $0.010416666667$ and $0$.

**Smooth and singular integrands.**

![Absolute error against the number of slices for exp(x) and sqrt(x), with one panel per integrand](results/order_plot.png)

**Figure 1.** Absolute error against the number of slices $n$, on logarithmic axes, for $e^x$ (left) and $\sqrt{x}$ (right) on [0, 1]. In the left panel the left and right sums overlap. Simpson's curve levels off near $10^{-16}$ from $n=2048$, where rounding error takes over, and has a gap at $n=16384$, where the computed error is exactly zero.

**Table 2.** Results for $e^x$ on [0, 1]. The last column divides the error at $n=256$ by the leading term of Table 1.

| Rule      | Predicted order | Measured order | Error at $n=256$         | Ratio to leading term |
| :-------- | --------------: | -------------: | -----------------------: | --------------------: |
| Left      | 1               | 0.999          | $`-3.354\times 10^{-3}`$ | 0.999                 |
| Right     | 1               | 1.001          | $`3.358\times 10^{-3}`$  | 1.001                 |
| Midpoint  | 2               | 2.000          | $`-1.092\times 10^{-6}`$ | 1.000                 |
| Tangent   | 2               | 1.999          | $`-4.366\times 10^{-6}`$ | 0.999                 |
| Trapezoid | 2               | 2.000          | $`2.185\times 10^{-6}`$  | 1.000                 |
| Simpson   | 4               | 4.000          | $`2.223\times 10^{-12}`$ | 1.000                 |

Every order and every leading term matches. The tangent rule's error is $2.00$ times the trapezoid rule's with the opposite sign, and the midpoint rule's is $0.50$ times it with the opposite sign, as predicted.

**Table 3.** Results for $\sqrt{x}$ on [0, 1], in the same format, with the leading terms of section 3.

| Rule      | Predicted order | Measured order | Error at $n=256$         | Ratio to leading term |
| :-------- | --------------: | -------------: | -----------------------: | --------------------: |
| Left      | 1               | 1.010          | $`-2.003\times 10^{-3}`$ | 1.026                 |
| Right     | 1               | 0.990          | $`1.903\times 10^{-3}`$  | 0.974                 |
| Midpoint  | 1.5             | 1.491          | $`1.455\times 10^{-5}`$  | 0.979                 |
| Trapezoid | 1.5             | 1.495          | $`-5.012\times 10^{-5}`$ | 0.987                 |
| Simpson   | 1.5             | 1.500          | $`-1.982\times 10^{-5}`$ | 1.000                 |

Simpson's rule drops from order $4$ to order $1.5$, the same as the midpoint and trapezoid rules. Its error is $2.5$ times smaller than the trapezoid rule's, against a factor of about a million on $e^x$, and it is $1.4$ times larger than the midpoint rule's. The ratios differ from $1$ by up to $3$ percent because of the next term in the expansion. For example, the $h^2/24$ term predicts ratios of $0.987$ for the trapezoid rule and $0.979$ for the midpoint rule at $n=256$, as measured, and it cancels in Simpson's rule.

**A periodic integrand.**

![Absolute error against the number of slices for exp(cos(x)) over one period, measured and predicted](results/periodic_plot.png)

**Figure 2.** Absolute error against the number of slices $n$ for $e^{\cos x}$ on $[0,2\pi]$, on a logarithmic vertical axis. Open circles are the trapezoid rule, crosses are the midpoint rule, and filled circles are Simpson's rule. The lines are the predictions of section 3; those for the trapezoid and midpoint rules coincide. The axis is cut off at $10^{-17}$, and the predictions continue below it. Points where the computed error is exactly zero are not drawn.

**Table 4.** Measured and predicted errors for $e^{\cos x}$ on $[0,2\pi]$.

| $n$ | Trapezoid, measured      | Trapezoid, predicted     | Simpson, measured        | Simpson, predicted       |
| --: | -----------------------: | -----------------------: | -----------------------: | -----------------------: |
| 4   | $`3.440\times 10^{-2}`$  | $`3.440\times 10^{-2}`$  | $`-5.343\times 10^{-1}`$ | $`-5.343\times 10^{-1}`$ |
| 8   | $`1.252\times 10^{-6}`$  | $`1.252\times 10^{-6}`$  | $`-1.146\times 10^{-2}`$ | $`-1.146\times 10^{-2}`$ |
| 12  | $`6.527\times 10^{-12}`$ | $`6.529\times 10^{-12}`$ | $`-9.420\times 10^{-5}`$ | $`-9.420\times 10^{-5}`$ |
| 16  | $`-1.776\times 10^{-15}`$ | $`9.300\times 10^{-18}`$ | $`-4.172\times 10^{-7}`$ | $`-4.172\times 10^{-7}`$ |
| 24  | $0$                      | $`1.219\times 10^{-30}`$ | $`-2.178\times 10^{-12}`$ | $`-2.176\times 10^{-12}`$ |

The trapezoid rule follows the prediction to four digits down to $`6.5\times 10^{-12}`$ at $n=12$, and from $n=16$ it sits at the rounding level of about $10^{-15}$. Simpson's rule also follows its prediction, and it is far behind: at $n=8$ its error is about $9,000$ times the trapezoid rule's, and at $n=24$ it has only reached $`2.2\times 10^{-12}`$, one third of the trapezoid error at $n=12$, as predicted. The left, right, and tangent rules agree with the trapezoid rule to within $`2.7\times 10^{-15}`$ at every size.

**Aside: cost to reach a tolerance.** For $e^x$, we counted the sample points each rule needs to bring its error below a tolerance, using the smallest power of two for $n$ and the smallest number of levels for Romberg integration. The tangent rule's count includes its derivative samples.

**Table 5.** Sample points needed on $e^x$ over [0, 1].

| Rule      | Tolerance $10^{-4}$ | Tolerance $10^{-8}$ |
| :-------- | ------------------: | ------------------: |
| Left      | 16,384              | not reached         |
| Right     | 16,384              | not reached         |
| Midpoint  | 32                  | 4,096               |
| Tangent   | 128                 | 16,384              |
| Trapezoid | 65                  | 4,097               |
| Simpson   | 5                   | 33                  |
| Romberg   | 5                   | 9                   |

A rule of order $p$ should need about $10^{4/p}$ times as many points for a tolerance $10^4$ times smaller: $100$ for order $2$ and $10$ for order $4$. The measured factors are $128$ for the midpoint rule, $63$ for the trapezoid rule, and $6.6$ for Simpson's rule, which is consistent given that $n$ moves in factors of two. The left and right sums did not reach $10^{-8}$ with $65,536$ slices. The tangent rule costs four times as much as the midpoint rule at both tolerances.

**Assessment.** A higher-order rule is more accurate only when the integrand is as smooth as the rule assumes. With bounded derivatives, order decides everything. With a singular derivative at an endpoint, all the rules beyond the Riemann sums share one order. For a smooth periodic integrand over a full period, the trapezoid rule beats Simpson's rule at every size tested except $n=2$.

## 5. Limitations
- All rules use equally spaced nodes on a finite interval. Gaussian quadrature and adaptive rules are not implemented.
- Endpoint singularities are not handled. The trapezoid rule returns infinity for $x^{-1/2}$ on [0, 1], whose integral is $2$; a test marked `xfail` records this.
- The tangent rule needs the derivative, and it cannot be used when the derivative is infinite at a node.
- A function passed to the module must accept an array of points.
- The Lebesgue sum is implemented and tested, but was not part of the experiment.
- We tested one integrand of each kind. The orders for other singularities or other periodic functions were not measured.
- The trapezoid and Simpson errors of Table 1, the Euler–Maclaurin formula, and the expansion for $\sqrt{x}$ are quoted from \[1, 2, 3\], not proved here.
- The cost comparison uses powers of two for $n$, so each count can be up to twice the true minimum, and it counts sample points and not running time.
- Sums are not compensated, so errors level off at about $10^{-16}$ to $10^{-15}$.

**Planned extensions.** Two extensions are left for future entries:

- *Multiple integrals.* Applying a one-variable rule along each axis handles boxes in $ℝ^d$, at a cost of $n^d$ samples, which motivates Monte Carlo methods in higher dimensions.
- *Integrals over parameterized smooth manifolds.* A curve or surface given by a smooth map $r$ from a parameter domain $U$ can be integrated by pulling back to $U$: $`\int_M f\,dS=\int_U f(r(u))\sqrt{\det(J^{t}J)}\,du`$, where $J$ is the Jacobian of $r$. The Jacobian could come from this repo's finite difference module.

## References
\[1\] W. H. Press, S. A. Teukolsky, W. T. Vetterling, and B. P. Flannery, _Numerical recipes in Fortran 77: The art of scientific computing_, 2nd ed., Cambridge University Press, Cambridge, 1992.

\[2\] L. N. Trefethen and J. A. C. Weideman, _The exponentially convergent trapezoidal rule_, SIAM Review 56 (2014), no. 3, 385–458.

\[3\] I. Navot, _An extension of the Euler–Maclaurin summation formula to functions with a branch singularity_, Journal of Mathematics and Physics 40 (1961), 271–276.

\[4\] NIST Digital Library of Mathematical Functions, [https://dlmf.nist.gov/](https://dlmf.nist.gov/) (accessed December 27, 2026).

\[5\] SciPy Developers, _Integration (scipy.integrate)_, SciPy Reference, [https://docs.scipy.org/doc/scipy/reference/integrate.html](https://docs.scipy.org/doc/scipy/reference/integrate.html) (accessed December 27, 2026).