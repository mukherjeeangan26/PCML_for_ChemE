# Example 3.2: Nonlinear projection for a reaction equilibrium

This page is the worked example of the chapter. All code is from the notebook [`3_2_nonlinear_projection.ipynb`](https://github.com/mukherjeeangan26/PCML_for_ChemE/blob/main/notebooks/3_2_nonlinear_projection.ipynb), which runs in Google Colab with one click:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mukherjeeangan26/PCML_for_ChemE/blob/main/notebooks/3_2_nonlinear_projection.ipynb)



**Goal.** Extend the projection layer of Notebook 3.1 to a **nonlinear** equality constraint. There is no closed form
anymore, so the layer runs a few Newton-type iterations, each of which is a linearized (KKT) projection. This is the
idea behind recent hard-constrained architectures such as ENFORCE (adaptive-depth neural projection)
([Lastrucci and Schweidtmann, 2025](../references.md)), Picard-KKT-hPINN ([Lastrucci et al., 2025](../references.md)) and KKT-Hardnet
([Iftakher et al., 2026](../references.md)). Here we write a minimal version from scratch.

**System.** The same equilibrium steam–methane reformer as in Notebook 3.1. Besides the three atom balances (linear),
we now enforce the **water–gas-shift equilibrium** (nonlinear, input-dependent through $$T$$):

$$
h_4(u,y) = K_2(T)\,n_{\mathrm{CO}}\,n_{\mathrm{H_2O}} - n_{\mathrm{CO_2}}\,n_{\mathrm{H_2}} = 0 .
$$

With four independent constraints and five outputs, the data only have to determine **one** direction.
**Runtime:** about 1 min. **Tools:** NumPy, SciPy, JAX.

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
```

## 1. Data (identical to Notebook 3.1)

```python
K1 = lambda T: np.exp(-26830.0 / T + 30.114)
K2 = lambda T: np.exp(4400.0 / T - 4.036)


def reformer(T, P, s):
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
sigma = np.array([0.02, 0.05, 0.02, 0.05, 0.02])

rng = np.random.default_rng(SEED)
N = 40
U_train = sample(N, rng)
Y_train = truth(U_train) + sigma * rng.normal(size=(N, 5))
U_test = sample(1000, np.random.default_rng(100))
Y_test = truth(U_test)
```

## 2. The constraint function and its Jacobian

Stack all constraints in $$h(u,y)\in\mathbb R^4$$: three atom balances $$Ay-b(u)$$ and the shift equilibrium $$h_4$$.
JAX gives the Jacobian $$J(u,y)=\partial h/\partial y$$ by automatic differentiation, so the same code works for any
smooth ($$\mathcal C^1$$) constraint.

```python
A = jnp.array([[1, 0, 1, 0, 1], [4, 2, 0, 2, 0], [0, 1, 1, 0, 2]], dtype=float)
Winv = jnp.diag(jnp.asarray(sigma) ** 2)            # W = Sigma^{-1}


def h(u, y):
    T, s = u[0], u[2]
    atoms = A @ y - jnp.array([1.0, 4 + 2 * s, s])
    shift = jnp.exp(4400.0 / T - 4.036) * y[2] * y[1] - y[4] * y[3]
    return jnp.concatenate([atoms, shift[None]])


J = jax.jacfwd(h, argnums=1)
```

## 3. A Newton-type projection layer

We seek $$\hat y$$ close to the raw prediction $$z$$ that satisfies $$h(u,\hat y)=0$$. Linearizing the constraint at the
current iterate $$y_k$$ and solving the *linear* projection problem of Notebook 3.1 gives

$$
y_{k+1} = z - W^{-1}J_k^\top\left(J_kW^{-1}J_k^\top\right)^{-1}\left[h(u,y_k) + J_k\,(z-y_k)\right],
\qquad J_k = J(u,y_k),\quad y_0=z .
$$

* Each step is a KKT solve of a small $$4\times4$$ system; linear constraints are satisfied after the first step.
* Near a solution the iteration converges fast (here about three orders of magnitude per step), so a handful of
  steps reaches machine precision.
* For training we **unroll a fixed number of steps** and differentiate through them; at prediction time we iterate
  until $$\Vert h\Vert _\infty<\varepsilon$$ ("adaptive depth").

The limit satisfies the constraints exactly; it is a feasible point near $$z$$ (not necessarily the exact closest point,
because the curvature of $$h$$ is neglected in each step).

```python
def proj_step(u, z, y):
    Jk = J(u, y)
    lam = jnp.linalg.solve(Jk @ Winv @ Jk.T, h(u, y) + Jk @ (z - y))
    return z - Winv @ Jk.T @ lam


def project_fixed(u, z, n_steps=3):
    y = z
    for _ in range(n_steps):
        y = proj_step(u, z, y)
    return y


project_batch = jax.jit(jax.vmap(project_fixed, in_axes=(0, 0, None)), static_argnums=2)


def project_adaptive(U, Z, tol=1e-12, max_steps=20):
    """Iterate until every sample is feasible to tolerance; return projections and the depth used."""
    Y = Z
    step = jax.jit(jax.vmap(proj_step))
    viol = jax.jit(jax.vmap(h))
    for k in range(1, max_steps + 1):
        Y = step(U, Z, Y)
        if float(jnp.abs(viol(U, Y)).max()) < tol:
            return Y, k
    return Y, max_steps
```

Before training anything, see how fast the layer reaches feasibility from noisy raw predictions.

```python
Uj = jnp.asarray(U_test[:200])
Z = jnp.asarray(Y_test[:200] + sigma * np.random.default_rng(1).normal(size=(200, 5)))
viol = jax.vmap(h)
hist, Y = [float(jnp.abs(viol(Uj, Z)).max())], Z
for k in range(6):
    Y = jax.vmap(proj_step)(Uj, Z, Y)
    hist.append(float(jnp.abs(viol(Uj, Y)).max()))
plt.figure(figsize=(4.5, 3.2))
plt.semilogy(range(7), np.maximum(hist, 1e-17), "ko-", mfc="w")
plt.xlabel("projection step $k$")
plt.ylabel(r"$\max\,\|h(u,y_k)\|_\infty$ over 200 inputs")
plt.tight_layout()
plt.show()
print(["%.1e" % v for v in hist])
```

<figure><img src="../figures/notebooks/3_2_nonlinear_projection_1.png" alt=""><figcaption></figcaption></figure>

```
['4.2e-01', '6.4e-03', '3.2e-06', '4.4e-09', '4.5e-12', '4.7e-15', '1.8e-15']
```

## 4. Train three models

* **Atoms only (linear projection):** the end-to-end model of Notebook 3.1, for reference;
* **Post-hoc nonlinear projection:** unconstrained NN, projected onto atoms + equilibrium only at prediction time;
* **End-to-end nonlinear projection:** trained *through* 3 unrolled projection steps.

<details>

<summary>Show code (55 lines)</summary>

```python
u_shift, u_scale = jnp.array([950.0, 10.5, 3.0]), jnp.array([100.0, 9.5, 1.0])
y_shift, y_scale = jnp.array([0.4, 1.9, 0.3, 2.2, 0.35]), jnp.array([0.3, 0.9, 0.25, 0.9, 0.15])


def init_params(key, n_hidden=10):
    k1, k2 = jax.random.split(key)
    return {"W1": jax.random.normal(k1, (n_hidden, 3)) / np.sqrt(3), "b1": jnp.zeros(n_hidden),
            "W2": 0.5 * jax.random.normal(k2, (5, n_hidden)) / np.sqrt(n_hidden), "b2": jnp.zeros(5)}


def raw(params, U):
    hdn = jnp.tanh(((U - u_shift) / u_scale) @ params["W1"].T + params["b1"])
    return y_shift + y_scale * (hdn @ params["W2"].T + params["b2"])


P_lin = Winv @ A.T @ jnp.linalg.inv(A @ Winv @ A.T)


def project_linear(Z, U):
    b = jnp.stack([jnp.ones(U.shape[0]), 4 + 2 * U[:, 2], U[:, 2]], axis=1)
    return Z - (Z @ A.T - b) @ P_lin.T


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


def train(layer, kappa=1e-3):
    Uj, Yj, sj = jnp.asarray(U_train), jnp.asarray(Y_train), jnp.asarray(sigma)

    def loss(p):
        y = raw(p, Uj)
        if layer == "linear":
            y = project_linear(y, Uj)
        elif layer == "nonlinear":
            y = project_batch(Uj, y, 3)
        return 0.5 * jnp.mean(jnp.sum(((y - Yj) / sj) ** 2, axis=1)) + kappa * sum(
            jnp.sum(w**2) for w in jax.tree_util.tree_leaves(p))

    return adam(loss, init_params(jax.random.PRNGKey(SEED)))


t0 = time.perf_counter()
params = {name: train(layer) for name, layer in
          [("unconstrained", None), ("linear", "linear"), ("nonlinear", "nonlinear")]}
print(f"training time (3 models): {time.perf_counter() - t0:.1f} s")
```

</details>

```
training time (3 models): 19.4 s
```

## 5. Evaluate on unseen inputs

```python
Ut = jnp.asarray(U_test)
Y_nl_post, d1 = project_adaptive(Ut, raw(params["unconstrained"], Ut))
Y_nl_e2e, d2 = project_adaptive(Ut, raw(params["nonlinear"], Ut))
preds = {"Unconstrained NN": raw(params["unconstrained"], Ut),
         "Atoms only (linear proj.)": project_linear(raw(params["linear"], Ut), Ut),
         "Post-hoc nonlinear proj.": Y_nl_post,
         "End-to-end nonlinear proj.": Y_nl_e2e}
print(f"adaptive depth used at prediction time: post-hoc {d1} steps, end-to-end {d2} steps\n")
print(f"{'Model':28s}{'RMSE (all)':>11s}{'RMSE H2':>9s}{'max|atoms|':>12s}{'max|shift|':>12s}")
for name, Y in preds.items():
    Y = np.asarray(Y)
    H = np.abs(np.asarray(viol(Ut, jnp.asarray(Y))))
    print(f"{name:28s}{np.sqrt(np.mean((Y - Y_test)**2)):11.4f}{np.sqrt(np.mean((Y[:, 3] - Y_test[:, 3])**2)):9.4f}"
          f"{H[:, :3].max():12.1e}{H[:, 3].max():12.1e}")
```

```
adaptive depth used at prediction time: post-hoc 5 steps, end-to-end 10 steps

Model                        RMSE (all)  RMSE H2  max|atoms|  max|shift|
```

```
Unconstrained NN                 0.0474   0.0649     8.6e-01     7.5e-01
Atoms only (linear proj.)        0.0452   0.0863     3.6e-15     4.8e-01
Post-hoc nonlinear proj.         0.0320   0.0626     1.8e-15     8.0e-15
End-to-end nonlinear proj.       0.0424   0.0827     3.6e-15     4.2e-13
```

```python
T_slice = np.linspace(850, 1050, 81)
U_slice = jnp.asarray(np.column_stack([T_slice, 10 * np.ones_like(T_slice), 3 * np.ones_like(T_slice)]))
Ys = truth(np.asarray(U_slice))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
curves = {"unconstrained": (raw(params["unconstrained"], U_slice), "r--"),
          "atoms only": (project_linear(raw(params["linear"], U_slice), U_slice), "b-."),
          "atoms + equilibrium": (project_adaptive(U_slice, raw(params["nonlinear"], U_slice))[0], "c-")}
ax[0].plot(T_slice, Ys[:, 2], "k", lw=2, label="truth")
ax[1].plot(T_slice, np.zeros_like(T_slice), "k", lw=2)
for lab, (Y, sty) in curves.items():
    Y = np.asarray(Y)
    ax[0].plot(T_slice, Y[:, 2], sty, label=lab)
    ax[1].plot(T_slice, np.asarray(viol(U_slice, jnp.asarray(Y)))[:, 3], sty, label=lab)
ax[0].set(xlabel="T (K)", ylabel=r"$n_{CO}$ (mol/mol CH$_4$)", title="P = 10 bar, s = 3")
ax[1].set(xlabel="T (K)", ylabel="$h_4$", title="Shift-equilibrium residual")
ax[0].legend()
plt.tight_layout()
plt.show()
```

<figure><img src="../figures/notebooks/3_2_nonlinear_projection_2.png" alt=""><figcaption></figcaption></figure>

## 6. Takeaways

* A nonlinear projection layer is a few **linearized KKT solves**; automatic differentiation provides the Jacobians,
  and unrolling a fixed number of steps makes the layer trainable with ordinary gradient methods.
* Adding the (correct) equilibrium constraint removes one more direction that the data had to determine. Projecting
  onto atoms **and** equilibrium gives the lowest error in the table with the same 40 noisy points, and both
  constraint residuals are at machine precision.
* As in Notebook 3.1, training *through* the layer is not automatically better than projecting a well-trained
  unconstrained network: in this example the post-hoc projection is more accurate, because the end-to-end model has
  more freedom to fit the noise in the single remaining direction. Compare both in practice; what the projection
  *guarantees* (feasibility in the forward problem) is the same.
* Costs and caveats: every forward pass now solves a small nonlinear system; convergence is local (the raw prediction
  must be "close enough"); with stiff or non-smooth constraints (phase equilibria, phase changes) the iterations can
  struggle. These are the scalability limits of **sequential** projection discussed in the chapter. Notebook 3.3
  solves the same problem with the **simultaneous** approach.

## 7. Exercises

1. Train with 1 and with 6 unrolled steps. How do training time and accuracy change?
2. Also enforce the reforming equilibrium (it involves $$P$$ and the total moles). How many degrees of freedom are left
   for the NN, and what does that say about the role of the data?
3. Corrupt the equilibrium constant, $$K_2\to 1.5K_2$$ (wrong physics). What happens to the test error? Hard constraints
   are only as good as the physics they encode — Chapter 6 shows how to choose among candidate thermodynamic models.
