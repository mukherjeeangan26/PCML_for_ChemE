# The MAP estimate and the Laplace approximation

The **maximum a posteriori** (MAP) estimate maximizes the posterior. Since $$p(\mathcal D)$$ does not depend on $$\theta$$,
it is not needed. With a Gaussian prior $$p(\theta)=\mathcal N(0,\alpha^2 I)$$,

$$
\hat\theta_{MAP}\in\arg\min_\theta\ \Phi(\theta),\qquad
\Phi(\theta) = \frac{1}{2\beta^2}\sum_{i=1}^N\big\Vert y_i-f(t_i,\theta)\big\Vert ^2+\frac{\Vert \theta\Vert ^2}{2\alpha^2},
$$

i.e., regularized least squares. To obtain uncertainty, expand $$\Phi$$ to second order around the MAP, where its
gradient vanishes:

$$
\Phi(\theta)\approx\Phi(\hat\theta_{MAP})+\tfrac12(\theta-\hat\theta_{MAP})^\top\mathcal H\,(\theta-\hat\theta_{MAP}),
\qquad \mathcal H=\nabla^2_\theta\Phi(\hat\theta_{MAP}).
$$

Because $$p(\theta\mid\mathcal D)\propto e^{-\Phi(\theta)}$$, the posterior is approximated by a Gaussian centered at the
MAP with the **inverse Hessian as covariance** ([MacKay, 1992](../references.md)):

$$
\boxed{\ p(\theta\mid\mathcal D)\approx\mathcal N\big(\hat\theta_{MAP},\ \mathcal H^{-1}\big)\ }
$$

Predictive uncertainty follows by sampling $$\theta$$ from this Gaussian and solving the model, or by linearization,
$$\mathbb V[f(t,\theta)]\approx\nabla_\theta f^\top\mathcal H^{-1}\nabla_\theta f$$.

**Disadvantages.**

* **No measure of how far it is from the true posterior.** The approximation is built from the curvature at a single
  point. Skewed or multimodal posteriors are misrepresented: the Gaussian can be shifted and too narrow
  (Notebook 8.1, Part A), and nothing in the method signals it.
* **Hessians may be singular, ill-scaled and expensive.** Poorly informative data give near-zero eigenvalues and huge
  condition numbers (Notebook 8.1, Part B); storing and inverting $$\mathcal H$$ costs $$\mathcal O(p^2)$$ memory and
  $$\mathcal O(p^3)$$ work, impossible for large networks.
* **Physical bounds are ignored.** A Gaussian puts probability on negative rate constants.

*Can we instead choose a distribution and directly optimize how close it is to the true posterior?*

## Python implementation

The code is from Notebook 8.1, [`8_1_likelihood_to_laplace.ipynb`](https://github.com/mukherjeeangan26/PCML_for_ChemE/blob/main/notebooks/8_1_likelihood_to_laplace.ipynb) (Part A: a one-parameter model with an exact posterior; Part B: the CO-oxidation microkinetic model).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mukherjeeangan26/PCML_for_ChemE/blob/main/notebooks/8_1_likelihood_to_laplace.ipynb)

### Part A, step 4: MAP and the Laplace approximation

The MAP is found with a local optimizer started from the grid optimum, and the Hessian (here a second derivative) by automatic differentiation.

```python
Phi = lambda th: (y - th**3 * x) @ (y - th**3 * x) / (2 * beta**2) + th**2 / (2 * alpha**2)
Phi_j = lambda th: jnp.sum((jnp.asarray(y) - th**3 * jnp.asarray(x)) ** 2) / (2 * beta**2) + th**2 / (2 * alpha**2)
th_map = minimize(lambda t: Phi(t[0]), x0=[grid[np.argmin(NLL + nlprior(grid))]]).x[0]   # start from the grid optimum
H = float(jax.grad(jax.grad(Phi_j))(th_map))               # second derivative by automatic differentiation
sd_lap = 1 / np.sqrt(H)
laplace = np.exp(-(grid - th_map) ** 2 / (2 * sd_lap**2)) / np.sqrt(2 * np.pi * sd_lap**2)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].plot(grid, prior / prior.max(), "--", color="tab:purple", label="prior")
ax[0].plot(grid, lik / lik.max(), color="tab:green", label="likelihood")
ax[0].fill_between(grid, post / post.max(), color="tab:red", alpha=0.3, label="posterior")
ax[0].axvline(th_mle, color="k", ls=":", label="MLE")
ax[0].set(xlabel=r"$\theta$", ylabel="scaled density", title="Prior, likelihood, posterior")
ax[0].legend()
ax[1].fill_between(grid, post, color="0.6", alpha=0.6, label="exact posterior")
ax[1].plot(grid, post, "k")
ax[1].plot(grid, laplace, "r--", lw=2, label="Laplace")
ax[1].set(xlabel=r"$\theta$", ylabel="density", title="Laplace vs. exact posterior", xlim=(-0.4, 0.6))
ax[1].legend()
plt.tight_layout()
plt.show()
print(f"MAP = {th_map:.3f}")
print(f"exact posterior : mean = {mean_exact:.3f}, std = {sd_exact:.3f}, P(theta < 0.1) = {np.trapezoid(post[grid < 0.1], grid[grid < 0.1]):.2f}")
print(f"Laplace         : mean = {th_map:.3f}, std = {sd_lap:.3f}, P(theta < 0.1) = "
      f"{np.trapezoid(laplace[grid < 0.1], grid[grid < 0.1]):.2f}")
```

<figure><img src="../figures/notebooks/8_1_likelihood_to_laplace_1.png" alt=""><figcaption></figcaption></figure>

```
MAP = 0.216
exact posterior : mean = 0.159, std = 0.092, P(theta < 0.1) = 0.20
Laplace         : mean = 0.216, std = 0.033, P(theta < 0.1) = 0.00
```

**Observation.** Near $$\theta=0$$ the model $$\theta^3x$$ is flat, so the data cannot rule out small $$\theta$$: the exact
posterior has a long shoulder towards zero. The Laplace approximation only sees the curvature at the MAP; it is too
narrow and misses most of that probability. Nothing in the method tells us *how far* it is from the true posterior.
(Also note that $$\theta=0$$ is a second stationary point of $$\Phi$$: a local optimizer started at a poor guess can
return it as the "MAP", and the Laplace approximation would then be centered there.)

### B2. MAP and Laplace

With the prior $$\theta\sim\mathcal N(0,\alpha^2I)$$, $$\alpha=10$$ (as in Notebook 8.2),
$$\Phi(\theta)=\frac{1}{2}\Vert r(\theta)\Vert ^2+\frac{\Vert \theta\Vert ^2}{2\alpha^2}$$ with scaled residuals $$r$$. Its Hessian is computed
exactly by automatic differentiation.

```python
alpha_k = 10.0
Phi_k = jax.jit(lambda k: 0.5 * jnp.sum(residuals(k) ** 2) + jnp.sum(k**2) / (2 * alpha_k**2))


def map_fit(r_fun, k0):
    """MAP = least squares on the residuals augmented with the prior term k/alpha."""
    r_aug = jax.jit(lambda k: jnp.concatenate([r_fun(k), k / alpha_k]))
    j_aug = jax.jit(jax.jacfwd(r_aug))
    return least_squares(lambda k: np.asarray(r_aug(jnp.asarray(k))), k0,
                         jac=lambda k: np.asarray(j_aug(jnp.asarray(k))), method="lm", xtol=1e-14, ftol=1e-14).x


k_map = map_fit(residuals, mle.x)
H_k = np.asarray(jax.hessian(Phi_k)(jnp.asarray(k_map)))
Cov = np.linalg.inv(H_k)
sd = np.sqrt(np.diag(Cov))
corr = Cov / np.outer(sd, sd)
print("MAP          :", np.round(k_map, 4))
print("Laplace std  :", np.round(sd, 4))
print("eigenvalues of H:", np.round(np.linalg.eigvalsh(H_k), 1), f" condition number = {np.linalg.cond(H_k):.0f}")
print("correlation matrix:\n", np.round(corr, 2))
```

```
MAP          : [0.4965 0.2005 0.667  0.8088]
Laplace std  : [0.0131 0.0134 0.0518 0.1108]
eigenvalues of H: [   80.6   372.6  4595.2 69451.4]  condition number = 862
correlation matrix:
 [[1.   0.89 0.46 0.22]
 [0.89 1.   0.54 0.41]
 [0.46 0.54 1.   0.15]
 [0.22 0.41 0.15 1.  ]]
```

Propagate the Laplace Gaussian to predictions by sampling parameters and solving the ODEs:

```python
rng = np.random.default_rng(2027)
draws = rng.multivariate_normal(k_map, Cov, size=300)
t_plot = np.linspace(0, 10, 101)
sim_plot = jax.jit(jax.vmap(lambda k: simulate(k, t_grid=t_plot, n_sub=2)))
paths = np.asarray(sim_plot(jnp.asarray(draws)))
lo_b, hi_b = np.percentile(paths, [5, 95], axis=0)
truth = solve_ivp(rhs_np, (0, 10), x0, t_eval=t_plot, args=(k_true,), rtol=1e-9, atol=1e-11).y.T
names = [r"$\theta_{CO}$", r"$\theta_O$", r"$\theta_{CO_2}$", r"$\theta_S$"]
fig, ax = plt.subplots(1, 4, figsize=(15, 3.2), sharex=True)
for j in range(4):
    ax[j].fill_between(t_plot, lo_b[:, j], hi_b[:, j], alpha=0.3, label="Laplace 90% band")
    ax[j].plot(t_plot, truth[:, j], "k", lw=1.5, label="truth")
    ax[j].plot(t_obs[1:], Y[1:, j], ".", color="0.5", ms=4, label="data")
    ax[j].set(title=names[j], xlabel="t")
ax[0].legend(fontsize=8)
plt.tight_layout()
plt.show()
print("fraction of Laplace draws with a negative rate constant:", np.mean((draws <= 0).any(axis=1)))
```

<figure><img src="../figures/notebooks/8_1_likelihood_to_laplace_2.png" alt=""><figcaption></figcaption></figure>

```
fraction of Laplace draws with a negative rate constant: 0.0
```

### B3. When the Hessian becomes a problem

The Laplace approximation is only as good as the Hessian. Repeat the MAP + Hessian computation using only the data for
$$t\le 3$$ (a short experiment that barely informs the CO$$_2$$ desorption step, $$k_4$$):

```python
def map_hessian(mask):
    r = jax.jit(lambda k: ((simulate(k)[1:][mask] - Yd[mask]) / beta_k).ravel())
    phi = jax.jit(lambda k: 0.5 * jnp.sum(r(k) ** 2) + jnp.sum(k**2) / (2 * alpha_k**2))
    k_hat = map_fit(r, k_map)
    return k_hat, np.asarray(jax.hessian(phi)(jnp.asarray(k_hat)))


for label, mask in [("all data (t <= 10)", td <= 10), ("early data (t <= 3)", td <= 3)]:
    k_hat, Hm = map_hessian(np.asarray(mask))
    ev = np.linalg.eigvalsh(Hm)
    print(f"{label:22s}: MAP = {np.round(k_hat, 3)}")
    print(f"{'':22s}  eigenvalues of H = {np.array2string(ev, precision=3)}, condition number = {ev[-1] / ev[0]:.1e}")
    sd_m = np.sqrt(np.diag(np.linalg.inv(Hm)))
    neg = np.mean((np.random.default_rng(0).multivariate_normal(k_hat, np.linalg.inv(Hm), 2000) <= 0).any(axis=1))
    print(f"{'':22s}  Laplace std = {np.round(sd_m, 3)}; Gaussian draws with a negative rate constant: {100 * neg:.0f}%")
```

```
all data (t <= 10)    : MAP = [0.497 0.2   0.667 0.809]
                        eigenvalues of H = [   80.613   372.558  4595.151 69451.351], condition number = 8.6e+02
                        Laplace std = [0.013 0.013 0.052 0.111]; Gaussian draws with a negative rate constant: 0%
```

```
early data (t <= 3)   : MAP = [0.495 0.215 0.669 2.446]
                        eigenvalues of H = [4.923e-01 4.832e+01 3.129e+03 9.593e+03], condition number = 1.9e+04
                        Laplace std = [0.023 0.018 0.145 1.425]; Gaussian draws with a negative rate constant: 5%
```

With less informative data the smallest eigenvalue of $$\mathcal H$$ drops by more than two orders of magnitude and the
condition number grows to about $$10^4$$: the Hessian is close to singular and badly scaled. The Laplace standard
deviation of $$k_4$$ becomes larger than the estimate itself, and the Gaussian puts a sizable fraction of its mass on
physically impossible negative rate constants. (Shorten the record further and the optimization itself breaks down.)

### Summary: what the Laplace approximation can and cannot do

| | |
|---|---|
| **+** | needs only an optimizer and one Hessian; cheap for a few parameters |
| **−** | local: built from the curvature at one point; skewed or multimodal posteriors are misrepresented (Part A) |
| **−** | gives no measure of how far it is from the true posterior |
| **−** | the Hessian may be singular or ill-scaled (Part B3) and costs $$\mathcal O(p^2)$$ memory and $$\mathcal O(p^3)$$ work |
| **−** | a Gaussian ignores physical bounds (negative rate constants) |

**Can we instead choose a distribution and directly optimize how close it is to the true posterior?** That is
variational inference — Notebook 8.2.

### Exercises

1. In Part A, double the number of measurements. How do the exact posterior and the Laplace approximation change?
2. In Part A, set $$\alpha=0.05$$ (a strong prior). Where does the MAP move?
3. In Part B, compare the Laplace standard deviations with the variational posterior of Notebook 8.2.
