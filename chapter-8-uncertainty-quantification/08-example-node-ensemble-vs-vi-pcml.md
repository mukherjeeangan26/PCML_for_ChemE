# Example 8.3: Unconstrained neural ODE ensemble vs. VI-PCML

This page is the worked example of the chapter. All code is from the notebook [`8_3_node_ensemble_vs_vi_pcml.ipynb`](https://github.com/mukherjeeangan26/PCML_for_ChemE/blob/main/notebooks/8_3_node_ensemble_vs_vi_pcml.ipynb), which runs in Google Colab with one click:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mukherjeeangan26/PCML_for_ChemE/blob/main/notebooks/8_3_node_ensemble_vs_vi_pcml.ipynb)



**Goal.** Compare two ways of obtaining predictive uncertainty from the same noisy CO-oxidation data:

| | Unconstrained ML | Physics-constrained ML |
|---|---|---|
| Model | neural ODE $$\dot\theta=\mathrm{NN}(\theta)$$ | microkinetic model $$\dot\theta=S\,r(\theta;k)$$ |
| Uncertainty from | an **ensemble** of networks trained from different random initializations | the **variational posterior** of the rate constants (VI-PCML) |
| Physics | can fit the data but is not tied to the site balance | forward pass conserves sites exactly |

The VI part is the algorithm of Notebook 8.2 (mean-field Gaussian $$q$$, reparameterization, Adam with fresh samples),
written in a vectorized, full-batch form. Predictions are made beyond the measured window ($$t>10$$).

**Runtime:** about 2 min. **Tools:** JAX, NumPy, SciPy.

```python
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
plt.rcParams.update({"font.family": "serif", "axes.labelsize": 12, "axes.titlesize": 12,
                     "legend.fontsize": 9, "xtick.labelsize": 10, "ytick.labelsize": 10})
names = [r"$\theta_{CO}$", r"$\theta_O$", r"$\theta_{CO_2}$", r"$\theta_S$"]
colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
```

## 1. Data (same as Notebooks 8.1–8.2)

```python
S = np.array([[1, 0, -1, 0], [0, 2, -1, 0], [0, 0, 1, -1], [-1, -2, 1, 1]], dtype=float)
k_true = np.array([0.5, 0.2, 0.7, 0.8])
x0 = np.array([0.0, 0.0, 0.0, 1.0])
beta = 0.03


def truth(t):
    rhs = lambda _, c: S @ np.array([k_true[0] * c[3], k_true[1] * c[3] ** 2, k_true[2] * c[0] * c[1], k_true[3] * c[2]])
    return solve_ivp(rhs, (0, t[-1]), x0, t_eval=t, rtol=1e-9, atol=1e-11).y.T


t_obs = np.linspace(0.0, 10.0, 30)
Y = truth(t_obs) + beta * np.random.default_rng(2026).normal(size=(30, 4))
Y[0] = x0
t_pred = np.linspace(0.0, 15.0, 151)
Y_pred_true = truth(t_pred)
Yd = jnp.asarray(Y[1:])
```

## 2. A shared, differentiable RK4 integrator

```python
def integrate(rhs, params, t_grid, n_sub):
    def interval(c, h):
        def step(c, _):
            a = rhs(c, params); b = rhs(c + h * a / 2, params); d = rhs(c + h * b / 2, params); e = rhs(c + h * d, params)
            return c + h * (a + 2 * b + 2 * d + e) / 6, None
        c, _ = jax.lax.scan(step, c, None, length=n_sub)
        return c, c
    hs = jnp.diff(jnp.asarray(t_grid)) / n_sub
    _, path = jax.lax.scan(interval, jnp.asarray(x0), hs)
    return jnp.concatenate([jnp.asarray(x0)[None], path])


def adam_run(loss, params, iters, lr, key=None, stochastic=False):
    vg = jax.jit(jax.value_and_grad(loss))
    m = jax.tree_util.tree_map(jnp.zeros_like, params)
    v = jax.tree_util.tree_map(jnp.zeros_like, params)
    hist = []
    for it in range(1, iters + 1):
        if stochastic:
            key, sub = jax.random.split(key)
            val, g = vg(params, sub)                          # fresh samples at every iteration
        else:
            val, g = vg(params)
        hist.append(float(val))
        m = jax.tree_util.tree_map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
        v = jax.tree_util.tree_map(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)
        params = jax.tree_util.tree_map(
            lambda p, a, b: p - lr * (a / (1 - 0.9**it)) / (jnp.sqrt(b / (1 - 0.999**it)) + 1e-8), params, m, v)
    return params, np.array(hist)
```

## 3. Unconstrained ML: an ensemble of 20 neural ODEs

Each member is $$\dot\theta=W_2\tanh(W_1\theta+b_1)+b_2$$ (4 → 16 → 4) trained on the same data with the same optimizer;
only the random initialization differs. The spread of the ensemble is a common, heuristic measure of uncertainty.

```python
M = 20


def init_member(key):
    k1, k2 = jax.random.split(key)
    return {"W1": jax.random.normal(k1, (16, 4)) / 2, "b1": jnp.zeros(16),
            "W2": 0.1 * jax.random.normal(k2, (4, 16)) / 4, "b2": jnp.zeros(4)}


node_rhs = lambda c, p: p["W2"] @ jnp.tanh(p["W1"] @ c + p["b1"]) + p["b2"]
ensemble = jax.vmap(init_member)(jax.random.split(jax.random.PRNGKey(0), M))
node_fit = jax.vmap(lambda p: integrate(node_rhs, p, t_obs, 4)[1:])


def ensemble_loss(ps):
    # sum of the members' (independent) losses: members do not interact
    return jnp.sum(jnp.mean(((node_fit(ps) - Yd[None]) / beta) ** 2, axis=(1, 2)))


t0 = time.perf_counter()
ensemble, _ = adam_run(ensemble_loss, ensemble, 3000, 5e-3)
print(f"ensemble of {M} NODEs trained in {time.perf_counter() - t0:.0f} s")
node_paths = np.asarray(jax.vmap(lambda p: integrate(node_rhs, p, t_pred, 2))(ensemble))
```

```
ensemble of 20 NODEs trained in 11 s
```

## 4. Physics-constrained ML: VI-PCML

Mean-field Gaussian $$q(\theta\mid w)=\mathcal N(\mu,\mathrm{diag}(e^{2s}))$$ over the rate constants, prior
$$\mathcal N(0,\alpha^2I)$$, and the objective of Notebook 8.2 estimated with $$K=8$$ fresh samples per Adam iteration:

$$
\mathcal L(w)=\mathbb E_{\varepsilon}\left[\frac{1}{2\beta^2}\sum_{i}\big\Vert y_i-\hat y_i(\mu+e^{s}\odot\varepsilon)\big\Vert ^2
+\frac{\Vert \mu+e^s\odot\varepsilon\Vert ^2}{2\alpha^2}\right]-\sum_j s_j .
$$


```python
alpha, K = 10.0, 8
kin_rhs = lambda c, k: jnp.asarray(S) @ jnp.array([k[0] * c[3], k[1] * c[3] ** 2, k[2] * c[0] * c[1], k[3] * c[2]])
kin_fit = jax.vmap(lambda k: integrate(kin_rhs, k, t_obs, 4)[1:])


def vi_objective(w, key):
    eps = jax.random.normal(key, (K, 4))
    th = w["mu"] + jnp.exp(w["s"]) * eps                     # reparameterization
    nll = 0.5 * jnp.sum((kin_fit(th) - Yd[None]) ** 2, axis=(1, 2)) / beta**2
    return jnp.mean(nll + 0.5 * jnp.sum(th**2, axis=1) / alpha**2) - jnp.sum(w["s"])


w0 = {"mu": jnp.full(4, 0.5), "s": jnp.full(4, -2.0)}
t0 = time.perf_counter()
w_opt, vi_hist = adam_run(vi_objective, w0, 3000, 1e-2, key=jax.random.PRNGKey(42), stochastic=True)
mu, sd = np.asarray(w_opt["mu"]), np.exp(np.asarray(w_opt["s"]))
print(f"VI-PCML trained in {time.perf_counter() - t0:.0f} s")
print("posterior mean:", np.round(mu, 4), " std:", np.round(sd, 4), " (true:", k_true, ")")

draws = mu + sd * np.random.default_rng(2027).normal(size=(200, 4))
draws = draws[(draws > 0).all(axis=1)]                       # keep physically admissible draws (as in Notebook 8.2)
vi_paths = np.asarray(jax.vmap(lambda k: integrate(kin_rhs, k, t_pred, 2))(jnp.asarray(draws)))
```

```
VI-PCML trained in 7 s
posterior mean: [0.4971 0.2042 0.6674 0.8515]  std: [0.0068 0.0057 0.0421 0.0919]  (true: [0.5 0.2 0.7 0.8] )
```

## 5. Compare the predictive distributions

```python
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
for a_, (name, P) in zip(ax, [("Unconstrained NODE ensemble", node_paths), ("VI-PCML", vi_paths)]):
    lo_b, hi_b = np.percentile(P, [5, 95], axis=0)
    for j in range(4):
        a_.fill_between(t_pred, lo_b[:, j], hi_b[:, j], color=colors[j], alpha=0.3)
        a_.plot(t_pred, P.mean(0)[:, j], color=colors[j], lw=1.8, label=names[j])
        a_.plot(t_pred, Y_pred_true[:, j], "k:", lw=1.2)
        a_.plot(t_obs[1:], Y[1:, j], ".", color=colors[j], ms=3, alpha=0.5)
    a_.axvspan(10, 15, color="0.93", zorder=0)
    a_.set(title=name, xlabel="time", ylim=(-0.1, 1.1))
ax[0].set_ylabel("coverage")
ax[0].legend(ncol=2, fontsize=8)
plt.tight_layout()
plt.show()
print("bands: 5-95% of the ensemble / posterior samples; dotted: truth; shaded region: extrapolation (t > 10)")
```

<figure><img src="../figures/notebooks/8_3_node_ensemble_vs_vi_pcml_1.png" alt=""><figcaption></figcaption></figure>

```
bands: 5-95% of the ensemble / posterior samples; dotted: truth; shaded region: extrapolation (t > 10)
```

```python
inside, outside = t_pred <= 10, t_pred > 10
print(f"{'':30s}{'mean band width':>16s}{'band width t>10':>17s}{'truth inside band':>19s}{'max|sum-1|':>12s}")
for name, P in [("Unconstrained NODE ensemble", node_paths), ("VI-PCML", vi_paths)]:
    lo_b, hi_b = np.percentile(P, [5, 95], axis=0)
    width = hi_b - lo_b
    cover = np.mean((Y_pred_true >= lo_b) & (Y_pred_true <= hi_b))
    site = np.abs(P.sum(axis=2) - 1).max()
    print(f"{name:30s}{width[inside].mean():16.3f}{width[outside].mean():17.3f}{100 * cover:18.0f}%{site:12.1e}")
```

```
                               mean band width  band width t>10  truth inside band  max|sum-1|
Unconstrained NODE ensemble              0.004            0.028                26%     2.6e-01
VI-PCML                                  0.019            0.012               100%     2.1e-15
```

## 6. Takeaways

* The NODE ensemble fits the data, but nothing ties its members to the site balance: individual predictions create or
  destroy surface sites, and the ensemble drifts away from the truth when extrapolated. Its spread comes from random
  initialization, not from a probabilistic model of the data, and here it is **overconfident** — narrow bands that
  miss the truth most of the time.
* VI-PCML learns a **distribution over physically meaningful parameters**. Every predictive sample solves the
  site-balanced model, so the uncertainty is physically consistent; in this example its bands contain the truth and
  remain narrow beyond the training window.
* Physics helps twice: it reduces what must be learned (four rate constants instead of hundreds of weights), and it
  constrains every sample used to express uncertainty. How wide an ensemble is depends on architecture, training
  budget and initialization — another reason to prefer a probabilistic treatment.

## 7. Exercises

1. Train the ensemble with observations only up to $$t=5$$. How do the two predictive distributions change for $$t>5$$?
2. Replace the unconstrained NODEs by the stoichiometry-constrained NODEs of Notebook 7.1. Does the ensemble now
   conserve sites? Is its uncertainty better calibrated?
3. Double the measurement noise. Which approach's uncertainty grows more?
