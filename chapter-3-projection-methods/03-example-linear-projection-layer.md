# Example 3.1: A linear projection layer for atom balances

This page is the worked example of the chapter. All code is from the notebook [`3_1_linear_projection_layer.ipynb`](https://github.com/mukherjeeangan26/PCML_for_ChemE/blob/main/notebooks/3_1_linear_projection_layer.ipynb), which runs in Google Colab with one click:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mukherjeeangan26/PCML_for_ChemE/blob/main/notebooks/3_1_linear_projection_layer.ipynb)



**Goal.** Build a neural network whose outputs satisfy *linear, input-dependent* equality constraints
$$A\,y = b(u)$$ exactly, by appending a non-trainable **orthogonal projection layer** to its output
([Beucler et al., 2021](../references.md); [Chen et al., 2024](../references.md)). We compare three ways of using it:

1. **Unconstrained NN** (no projection);
2. **Post-hoc projection** — train the NN without constraints and project only at prediction time;
3. **End-to-end projection** — train *through* the projection layer (the sequential projection approach,
   as in KKT-hPINN ([Chen et al., 2024](../references.md))).

**System.** A steam–methane reformer operating at chemical equilibrium,

$$
\mathrm{CH_4 + H_2O \rightleftharpoons CO + 3H_2},\qquad \mathrm{CO + H_2O \rightleftharpoons CO_2 + H_2}.
$$

Inputs $$u=(T,P,s)$$: temperature (K), pressure (bar) and steam-to-carbon ratio. Outputs
$$y=(n_{\mathrm{CH_4}},n_{\mathrm{H_2O}},n_{\mathrm{CO}},n_{\mathrm{H_2}},n_{\mathrm{CO_2}})$$: outlet molar flows per mole
of methane fed. **Runtime:** < 1 min. **Tools:** NumPy, SciPy, JAX.

```python
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
SEED = 3
plt.rcParams.update({"font.family": "serif", "axes.labelsize": 12, "axes.titlesize": 12,
                     "legend.fontsize": 9, "xtick.labelsize": 10, "ytick.labelsize": 10})
species = [r"CH$_4$", r"H$_2$O", "CO", r"H$_2$", r"CO$_2$"]
```

## 1. Synthetic data from an equilibrium model

The "plant" is an equilibrium reactor (equilibrium constants in bar units). The ML models never see this model; they
only see noisy measurements of the outlet flows.

<details>

<summary>Show code (31 lines)</summary>

```python
K1 = lambda T: np.exp(-26830.0 / T + 30.114)     # steam reforming, bar^2
K2 = lambda T: np.exp(4400.0 / T - 4.036)        # water-gas shift, dimensionless


def reformer(T, P, s):
    """Equilibrium outlet flows (mol per mol CH4 fed) from extents x (reforming) and w (shift)."""
    def w_of(x):
        return brentq(lambda w: K2(T) * (x - w) * (s - x - w) - w * (3 * x + w), 0.0, min(x, s - x) * (1 - 1e-12))

    def r1(x):
        w = w_of(x)
        n = np.array([1 - x, s - x - w, x - w, 3 * x + w, w])
        return np.log(n[2]) + 3 * np.log(n[3]) + 2 * np.log(P / (1 + s + 2 * x)) - np.log(n[0] * n[1]) - np.log(K1(T))

    x = brentq(r1, 1e-9, 1 - 1e-9)
    w = w_of(x)
    return np.array([1 - x, s - x - w, x - w, 3 * x + w, w])


lo, hi = np.array([850.0, 1.0, 2.0]), np.array([1050.0, 20.0, 4.0])
sample = lambda n, rng: lo + (hi - lo) * rng.uniform(size=(n, 3))
truth = lambda U: np.array([reformer(*u) for u in U])
sigma = np.array([0.02, 0.05, 0.02, 0.05, 0.02])          # measurement noise std

rng = np.random.default_rng(SEED)
N = 40
U_train = sample(N, rng)
Y_train = truth(U_train) + sigma * rng.normal(size=(N, 5))
U_test = sample(1000, np.random.default_rng(100))
Y_test = truth(U_test)
print(f"{N} training points, {len(U_test)} test points")
```

</details>

```
40 training points, 1000 test points
```

## 2. The constraints: atom balances

Carbon, hydrogen and oxygen are conserved. With the element–species matrix $$A$$ (rows C, H, O) and the atoms fed per
mole of methane, $$b(u)=(1,\;4+2s,\;s)$$,

$$
A\,y = b(u),\qquad
A=\begin{bmatrix}1&0&1&0&1\\4&2&0&2&0\\0&1&1&0&2\end{bmatrix}.
$$

These are three independent linear equalities in five outputs: only two degrees of freedom are left for the data to
determine. Note that $$b$$ depends on the input $$s$$.

```python
A = np.array([[1, 0, 1, 0, 1], [4, 2, 0, 2, 0], [0, 1, 1, 0, 2]], dtype=float)
b_of = lambda U: np.column_stack([np.ones(len(U)), 4 + 2 * U[:, 2], U[:, 2]])
print("rank(A) =", np.linalg.matrix_rank(A))
print("max |A y - b| in the noisy data:", np.abs(Y_train @ A.T - b_of(U_train)).max().round(3))
```

```
rank(A) = 3
max |A y - b| in the noisy data: 0.325
```

## 3. The projection layer

Given a raw NN prediction $$z$$, the projection layer returns the point of the constraint set closest to $$z$$ in a
weighted norm:

$$
\hat y = \arg\min_{y}\ \tfrac12 (y-z)^\top W (y-z)\quad\text{s.t.}\quad A y = b(u).
$$

The KKT conditions of this equality-constrained QP are linear, $$W(\hat y - z) + A^\top\lambda = 0$$ and
$$A\hat y = b$$, and give the closed form

$$
\boxed{\;\hat y = z - W^{-1}A^\top\left(AW^{-1}A^\top\right)^{-1}\left(Az-b(u)\right)\;}
$$

With $$W=\Sigma^{-1}=\mathrm{diag}(\sigma)^{-2}$$ the correction is largest for the outputs we trust least. The layer has
no trainable parameters and is differentiable, so it can be placed inside the training loop. Because the true outputs
satisfy $$Ay^\star=b$$, the projection is a *non-expansive* map onto a set that contains $$y^\star$$:

$$
\Vert \hat y - y^\star\Vert _W \le \Vert z - y^\star\Vert _W \quad\text{for every input.}
$$


```python
Winv = np.diag(sigma**2)
Pmat = Winv @ A.T @ np.linalg.inv(A @ Winv @ A.T)          # 5 x 3, precomputed once
Pj = jnp.asarray(Pmat)
Aj = jnp.asarray(A)


def project(z, U):
    b = jnp.stack([jnp.ones(U.shape[0]), 4 + 2 * U[:, 2], U[:, 2]], axis=1)
    return z - (z @ Aj.T - b) @ Pj.T
```

## 4. Network, loss and training

<details>

<summary>Show code (45 lines)</summary>

```python
u_shift, u_scale = jnp.array([950.0, 10.5, 3.0]), jnp.array([100.0, 9.5, 1.0])
y_shift, y_scale = jnp.array([0.4, 1.9, 0.3, 2.2, 0.35]), jnp.array([0.3, 0.9, 0.25, 0.9, 0.15])


def init_params(key, n_hidden=10):
    k1, k2 = jax.random.split(key)
    return {"W1": jax.random.normal(k1, (n_hidden, 3)) / np.sqrt(3), "b1": jnp.zeros(n_hidden),
            "W2": 0.5 * jax.random.normal(k2, (5, n_hidden)) / np.sqrt(n_hidden), "b2": jnp.zeros(5)}


def raw(params, U):
    h = jnp.tanh(((U - u_shift) / u_scale) @ params["W1"].T + params["b1"])
    return y_shift + y_scale * (h @ params["W2"].T + params["b2"])


def adam(loss, params, iters=5000, lr=1e-2):
    vg = jax.jit(jax.value_and_grad(loss))
    m = jax.tree_util.tree_map(jnp.zeros_like, params)
    v = jax.tree_util.tree_map(jnp.zeros_like, params)
    for it in range(1, iters + 1):
        _, g = vg(params)
        m = jax.tree_util.tree_map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
        v = jax.tree_util.tree_map(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)
        params = jax.tree_util.tree_map(
            lambda p, a, b: p - lr * (a / (1 - 0.9**it)) / (jnp.sqrt(b / (1 - 0.999**it)) + 1e-8), params, m, v)
    return params


def train(through_projection, kappa=1e-3):
    Uj, Yj, sj = jnp.asarray(U_train), jnp.asarray(Y_train), jnp.asarray(sigma)

    def loss(p):
        y = raw(p, Uj)
        if through_projection:
            y = project(y, Uj)
        return 0.5 * jnp.mean(jnp.sum(((y - Yj) / sj) ** 2, axis=1)) + kappa * sum(
            jnp.sum(w**2) for w in jax.tree_util.tree_leaves(p))

    return adam(loss, init_params(jax.random.PRNGKey(SEED)))


t0 = time.perf_counter()
p_unc = train(through_projection=False)
p_e2e = train(through_projection=True)
print(f"training time: {time.perf_counter() - t0:.1f} s")
```

</details>

```
training time: 11.3 s
```

## 5. Compare on unseen inputs

```python
Ut = jnp.asarray(U_test)
preds = {"Unconstrained NN": np.asarray(raw(p_unc, Ut)),
         "Post-hoc projection": np.asarray(project(raw(p_unc, Ut), Ut)),
         "End-to-end projection": np.asarray(project(raw(p_e2e, Ut), Ut))}

print(f"{'Model':24s}" + "".join(f"{'RMSE ' + s.replace('$', '').replace('_', ''):>11s}" for s in species)
      + f"{'max|Ay-b|':>12s}")
for name, Y in preds.items():
    rmse = np.sqrt(np.mean((Y - Y_test) ** 2, axis=0))
    viol = np.abs(Y @ A.T - b_of(U_test)).max()
    print(f"{name:24s}" + "".join(f"{e:11.4f}" for e in rmse) + f"{viol:12.1e}")

# H2 yield, a key performance indicator, is a derived quantity
for name, Y in preds.items():
    e = np.sqrt(np.mean((Y[:, 3] / (Y[:, 0] + Y[:, 2] + Y[:, 4]) - Y_test[:, 3] / (Y_test[:, 0] + Y_test[:, 2] + Y_test[:, 4])) ** 2))
    print(f"{name:24s} RMSE of H2 per carbon out: {e:.4f}")
```

```
Model                      RMSE CH4   RMSE H2O    RMSE CO    RMSE H2   RMSE CO2   max|Ay-b|
Unconstrained NN             0.0426     0.0603     0.0347     0.0649     0.0200     8.6e-01
Post-hoc projection          0.0207     0.0233     0.0304     0.0600     0.0174     3.6e-15
End-to-end projection        0.0242     0.0393     0.0178     0.0863     0.0186     3.6e-15
Unconstrained NN         RMSE of H2 per carbon out: 0.1025
Post-hoc projection      RMSE of H2 per carbon out: 0.0600
End-to-end projection    RMSE of H2 per carbon out: 0.0863
```

**The non-expansiveness property.** For each test input compute the ratio
$$\Vert \hat y-y^\star\Vert _W / \Vert z-y^\star\Vert _W$$ for the post-hoc projection. It never exceeds one: when the truth satisfies the
constraints, projecting cannot make a prediction worse in the metric used for the projection.

```python
Z = preds["Unconstrained NN"]
Yp = preds["Post-hoc projection"]
ratio = np.linalg.norm((Yp - Y_test) / sigma, axis=1) / np.linalg.norm((Z - Y_test) / sigma, axis=1)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].hist(ratio, bins=30, color="tab:blue", alpha=0.8)
ax[0].axvline(1.0, color="k", ls="--")
ax[0].set(xlabel=r"$\|\hat y-y^\star\|_W\,/\,\|z-y^\star\|_W$", ylabel="count", title="Projection never hurts")
T_slice = np.linspace(850, 1050, 81)
U_slice = np.column_stack([T_slice, 10 * np.ones_like(T_slice), 3 * np.ones_like(T_slice)])
Ys = truth(U_slice)
ax[1].plot(T_slice, Ys[:, 3], "k", lw=2, label="truth")
ax[1].plot(T_slice, np.asarray(raw(p_unc, jnp.asarray(U_slice)))[:, 3], "r--", label="unconstrained")
ax[1].plot(T_slice, np.asarray(project(raw(p_unc, jnp.asarray(U_slice)), jnp.asarray(U_slice)))[:, 3], "b-.",
           label="post-hoc projection")
ax[1].plot(T_slice, np.asarray(project(raw(p_e2e, jnp.asarray(U_slice)), jnp.asarray(U_slice)))[:, 3], "c-",
           label="end-to-end projection")
ax[1].set(xlabel="T (K)", ylabel=r"$n_{H_2}$ (mol/mol CH$_4$)", title="P = 10 bar, s = 3")
ax[1].legend()
plt.tight_layout()
plt.show()
print(f"max ratio = {ratio.max():.3f}, mean ratio = {ratio.mean():.3f}")
```

<figure><img src="../figures/notebooks/3_1_linear_projection_layer_1.png" alt=""><figcaption></figcaption></figure>

```
max ratio = 0.996, mean ratio = 0.618
```

## 6. Takeaways

* For **linear** equality constraints, exact enforcement costs one matrix–vector product: the projection matrix is
  computed once from the KKT conditions.
* The layer is input-dependent through $$b(u)$$, needs no hyperparameter (unlike $$\lambda_p$$) and holds in the forward
  problem for any input.
* Post-hoc projection already helps. Training through the layer changes *what* the NN learns (only the two free
  directions are informed by the data), but it is not guaranteed to be more accurate: in this example the two are
  comparable, and which one wins depends on the data. Both give the same (exact) constraint satisfaction.
* The atom balances do **not** encode the equilibrium (the plant could be far from equilibrium and still conserve
  atoms). Notebook 3.2 adds the nonlinear shift-equilibrium constraint, which requires an iterative projection.

## 7. Exercises

1. Replace $$W=\Sigma^{-1}$$ by $$W=I$$. Which outputs absorb most of the correction now, and how do the errors change?
2. Add a constant bias of $$+0.1$$ to the measured H$$_2$$ flow. Does the projection detect it? Compute the residual
   $$Ay-b(u)$$ of the *data*: this is the basis of gross-error detection in data reconciliation.
3. The orthogonal projection can return negative flows near full conversion. Count how often it happens on the test
   set and think about how inequality constraints $$y\ge 0$$ could be added (see HardNet ([Min and Azizan, 2024](../references.md)) and
   KKT-Hardnet ([Iftakher et al., 2026](../references.md))).
