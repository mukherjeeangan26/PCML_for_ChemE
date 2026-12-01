# Example 7.1: Physics-constrained neural ODEs for CO oxidation

This page is the worked example of the chapter. All code is from the notebook [`7_1_pc_node_co_oxidation.ipynb`](https://github.com/mukherjeeangan26/PCML_for_ChemE/blob/main/notebooks/7_1_pc_node_co_oxidation.ipynb), which runs in Google Colab with one click:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mukherjeeangan26/PCML_for_ChemE/blob/main/notebooks/7_1_pc_node_co_oxidation.ipynb)



**Goal.** Learn the dynamics of CO oxidation on a catalyst surface from noisy coverage measurements with neural ODEs
(NODEs) ([Chen et al., 2018](../references.md)) that embed different amounts of physics:

| Model | Right-hand side | Physics guaranteed |
|---|---|---|
| Unconstrained NODE | $$\dot\theta = \mathrm{NN}(\theta)$$ | none |
| PC-NODE (stoichiometry) | $$\dot\theta = S\,r(\theta)$$, $$\;r=\mathrm{softplus}(\mathrm{NN}(\theta))\ge 0$$ | site balance $$\sum_i\theta_i=1$$, irreversible steps |
| PC-NODE (stoichiometry + reactant gating) | $$r_j = g_j(\theta)\,\mathrm{softplus}(\mathrm{NN}_j(\theta))$$ | the above and $$\theta_i\ge0$$ |

Here $$S$$ is the (known) stoichiometric matrix of the elementary steps and $$g_j(\theta)$$ the product of the reactant
coverages of step $$j$$, so a step stops when one of its reactants is absent. The **rate laws are unknown** and learned.
This is the same idea as the physics-constrained NODEs of [Thompson et al. (2026)](../references.md), where an NN is embedded in a
mechanistic structure so that predictions respect conservation.

**Runtime:** about 1–2 min. **Tools:** JAX, NumPy, SciPy.

```python
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import jax
import jax.numpy as jnp
from jax import lax

jax.config.update("jax_enable_x64", True)
SEED = 26
plt.rcParams.update({"font.family": "serif", "axes.labelsize": 12, "axes.titlesize": 12,
                     "legend.fontsize": 9, "xtick.labelsize": 10, "ytick.labelsize": 10})
labels = [r"$\theta_{CO}$", r"$\theta_O$", r"$\theta_{CO_2}$", r"$\theta_S$"]
```

## 1. The mechanism and the data

$$\mathrm{CO(g)+S\to CO^*}$$, $$\;\mathrm{O_2(g)+2S\to 2O^*}$$, $$\;\mathrm{CO^*+O^*\to CO_2^*+S}$$, $$\;\mathrm{CO_2^*\to CO_2(g)+S}$$,
with true rates $$r=(k_1\theta_S,\,k_2\theta_S^2,\,k_3\theta_{CO}\theta_O,\,k_4\theta_{CO_2})$$ and
$$\dot\theta = S\,r$$. Every column of $$S$$ sums to zero, so $$\sum_i\theta_i$$ is conserved: **site balance**.
We observe the four coverages on a clean surface every 0.25 time units up to $$t=5$$ (noise s.d. 0.02).

```python
S = np.array([[1, 0, -1, 0],        # CO*
              [0, 2, -1, 0],        # O*
              [0, 0, 1, -1],        # CO2*
              [-1, -2, 1, 1]],      # free sites
             dtype=float)
k_true = np.array([0.5, 0.2, 0.7, 0.8])
print("column sums of S (site balance):", S.sum(axis=0))


def rates_true(th):
    co, o, co2, s = th
    return np.array([k_true[0] * s, k_true[1] * s**2, k_true[2] * co * o, k_true[3] * co2])


def simulate_true(x0, t):
    sol = solve_ivp(lambda _, th: S @ rates_true(th), (0, t[-1]), x0, t_eval=t, rtol=1e-10, atol=1e-12)
    return sol.y.T


dt = 0.05
t_train_grid = np.arange(0, 5 + 1e-9, dt)
obs_idx = np.arange(5, len(t_train_grid), 5)                 # every 0.25
x0_train = np.array([0.0, 0.0, 0.0, 1.0])
rng = np.random.default_rng(SEED)
Y_obs = simulate_true(x0_train, t_train_grid)[obs_idx] + 0.02 * rng.normal(size=(len(obs_idx), 4))
print(f"{len(obs_idx)} observation times x 4 coverages")
```

```
column sums of S (site balance): [0. 0. 0. 0.]
20 observation times x 4 coverages
```

## 2. Three neural vector fields

The same NN ($$4\to16\to4$$, tanh) is used by all models. Trajectories are computed with a fixed-step fourth-order
Runge–Kutta (RK4) scheme and differentiated by JAX (discretize-then-optimize). A useful fact: **RK4 preserves every
linear invariant exactly**, because each stage derivative $$S\,r$$ is orthogonal to $$\mathbf 1$$. So the PC-NODEs conserve
sites in the discretized model too, not only in the continuous one.

<details>

<summary>Show code (41 lines)</summary>

```python
Sj = jnp.asarray(S)


def init_nn(key, n_hidden=16):
    k1, k2 = jax.random.split(key)
    return {"W1": jax.random.normal(k1, (n_hidden, 4)) / 2, "b1": jnp.zeros(n_hidden),
            "W2": 0.1 * jax.random.normal(k2, (4, n_hidden)) / 4, "b2": jnp.zeros(4)}


def nn(p, th):
    return p["W2"] @ jnp.tanh(p["W1"] @ th + p["b1"]) + p["b2"]


def rhs_unconstrained(th, p):
    return nn(p, th)


def rhs_pc_stoich(th, p):
    return Sj @ jax.nn.softplus(nn(p, th))


def rhs_pc_gated(th, p):
    co, o, co2, s = th
    gate = jnp.array([s, s * s, co * o, co2])                # reactant coverages of each elementary step
    return Sj @ (gate * jax.nn.softplus(nn(p, th)))


models = {"Unconstrained NODE": rhs_unconstrained, "PC-NODE (stoichiometry)": rhs_pc_stoich,
          "PC-NODE (stoich. + gating)": rhs_pc_gated}


def rk4(rhs, x0, n_steps, p, h=dt):
    def step(x, _):
        a = rhs(x, p)
        b = rhs(x + h * a / 2, p)
        c = rhs(x + h * b / 2, p)
        d = rhs(x + h * c, p)
        x = x + h * (a + 2 * b + 2 * c + d) / 6
        return x, x
    _, path = lax.scan(step, x0, None, length=n_steps)
    return jnp.concatenate([x0[None], path])
```

</details>

## 3. Training

$$\min_\theta \frac{1}{4N}\sum_{\omega}\sum_j\big(\hat\theta_j(t_\omega)-y_{\omega j}\big)^2/\sigma^2$$ with Adam.

```python
def adam(loss, params, iters=3000, lr=5e-3):
    vg = jax.jit(jax.value_and_grad(loss))
    m = jax.tree_util.tree_map(jnp.zeros_like, params)
    v = jax.tree_util.tree_map(jnp.zeros_like, params)
    hist = []
    for it in range(1, iters + 1):
        val, g = vg(params)
        hist.append(float(val))
        m = jax.tree_util.tree_map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
        v = jax.tree_util.tree_map(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)
        params = jax.tree_util.tree_map(
            lambda p, a, b: p - lr * (a / (1 - 0.9**it)) / (jnp.sqrt(b / (1 - 0.999**it)) + 1e-8), params, m, v)
    return params, hist


x0j, Yj, idx = jnp.asarray(x0_train), jnp.asarray(Y_obs), jnp.asarray(obs_idx)
n_train_steps = len(t_train_grid) - 1
trained = {}
for name, rhs in models.items():
    loss = lambda p, rhs=rhs: jnp.mean(((rk4(rhs, x0j, n_train_steps, p)[idx] - Yj) / 0.02) ** 2)
    t0 = time.perf_counter()
    trained[name], hist = adam(loss, init_nn(jax.random.PRNGKey(SEED)))
    print(f"{name:28s} final loss {hist[-1]:7.3f}  ({time.perf_counter() - t0:.1f} s)")
```

```
Unconstrained NODE           final loss   1.162  (5.6 s)
```

```
PC-NODE (stoichiometry)      final loss   1.292  (4.1 s)
```

```
PC-NODE (stoich. + gating)   final loss   1.188  (4.1 s)
```

## 4. Interpolation, extrapolation in time, and a new initial state

All models are simulated (i) beyond the training window up to $$t=15$$, and (ii) from an initial state never seen in
training, $$\theta(0)=(0.4,\,0.3,\,0,\,0.3)$$ (a pre-covered surface).

```python
t_long = np.arange(0, 15 + 1e-9, dt)
x0_new = np.array([0.4, 0.3, 0.0, 0.3])
cases = {"training initial state": x0_train, "new initial state": x0_new}
colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
styles = {"Unconstrained NODE": "--", "PC-NODE (stoichiometry)": ":", "PC-NODE (stoich. + gating)": "-"}

fig, axes = plt.subplots(2, 3, figsize=(14, 6.5))
for row, (case, x0) in enumerate(cases.items()):
    truth = simulate_true(x0, t_long)
    for col, name in enumerate(models):
        ax = axes[row, col]
        pred = np.asarray(rk4(models[name], jnp.asarray(x0), len(t_long) - 1, trained[name]))
        for j in range(4):
            ax.plot(t_long, truth[:, j], color=colors[j], lw=1, alpha=0.6)
            ax.plot(t_long, pred[:, j], styles[name], color=colors[j], lw=2, label=labels[j])
        if row == 0:
            ax.plot(t_train_grid[obs_idx], Y_obs, "k.", ms=2)
        ax.axvspan(0, 5, color="0.92", zorder=0)
        ax.set(ylim=(-0.15, 1.1), title=f"{name}\n{case}", xlabel="t")
axes[0, 0].legend(ncol=2, fontsize=8)
plt.tight_layout()
plt.show()
print("thin lines: truth; thick lines: model; shaded: training window")
```

<figure><img src="../figures/notebooks/7_1_pc_node_co_oxidation_1.png" alt=""><figcaption></figcaption></figure>

```
thin lines: truth; thick lines: model; shaded: training window
```

```python
print(f"{'Model':28s}{'RMSE, t<=5':>12s}{'RMSE, 5<t<=15':>15s}{'RMSE, new x0':>14s}{'max|sum-1|':>12s}{'min theta':>11s}")
for name, rhs in models.items():
    p = trained[name]
    pred = np.asarray(rk4(rhs, x0j, len(t_long) - 1, p))
    tr = simulate_true(x0_train, t_long)
    pred_new = np.asarray(rk4(rhs, jnp.asarray(x0_new), len(t_long) - 1, p))
    tr_new = simulate_true(x0_new, t_long)
    inside, outside = t_long <= 5, t_long > 5
    e_in = np.sqrt(np.mean((pred[inside] - tr[inside]) ** 2))
    e_out = np.sqrt(np.mean((pred[outside] - tr[outside]) ** 2))
    e_new = np.sqrt(np.mean((pred_new - tr_new) ** 2))
    site = max(np.abs(pred.sum(1) - 1).max(), np.abs(pred_new.sum(1) - 1).max())
    print(f"{name:28s}{e_in:12.4f}{e_out:15.4f}{e_new:14.4f}{site:12.1e}{min(pred.min(), pred_new.min()):11.3f}")
```

```
Model                         RMSE, t<=5  RMSE, 5<t<=15  RMSE, new x0  max|sum-1|  min theta
```

```
Unconstrained NODE                0.0081         0.0944        0.0799     3.4e-01     -0.007
```

```
PC-NODE (stoichiometry)           0.0065         0.0576        0.0544     1.2e-15     -0.061
```

```
PC-NODE (stoich. + gating)        0.0074         0.0349        0.0304     1.1e-15      0.000
```

## 5. Takeaways

* Unconstrained NODEs can fit the training window but nothing ties their vector field to the site balance; they
  drift when extrapolated in time or started from new states.
* Writing the vector field as $$S\,r(\theta)$$ with learned, nonnegative rates enforces conservation **exactly** for any
  parameters and any initial state, and RK4 keeps it exact after discretization. Gating each rate by its reactant
  coverages also keeps coverages nonnegative.
* The *amount* of physics is a modeling decision. Here, more structure (stoichiometry, then reactant gating) means
  fewer things for the NN to learn and better generalization. The next level would be the full mechanistic rate laws
  with unknown rate constants — the model whose parameters and uncertainty are estimated in Chapter 8.

## 6. Exercises

1. Train all models with observations only up to $$t=2.5$$. Which model degrades the least?
2. Replace RK4 by a two-stage midpoint method. Is the site balance still exact? Why?
3. Give the PC-NODE a wrong stoichiometry (e.g., molecular instead of dissociative O$$_2$$ adsorption). What happens to
   the fit, and how would you detect the structural error from data?
