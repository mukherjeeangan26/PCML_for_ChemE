# Example 2.1: Soft vs. hard constraints for a membrane separator

This page is the worked example of the chapter. All code is from the notebook [`2_1_soft_vs_hard_membrane.ipynb`](https://github.com/mukherjeeangan26/PCML_for_ChemE/blob/main/notebooks/2_1_soft_vs_hard_membrane.ipynb), which runs in Google Colab with one click:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mukherjeeangan26/PCML_for_ChemE/blob/main/notebooks/2_1_soft_vs_hard_membrane.ipynb)



**Goal.** Train the *same* small neural network three ways and see how the way physics enters the learning problem
changes the result:

| Model | How the mass balances enter | Guarantee |
|---|---|---|
| Unconstrained NN | not at all | none |
| Soft-constrained NN (PINN-style penalty) | penalty $$\lambda_p L_p(\theta)$$ in the loss | approximate, only where the penalty is evaluated |
| Hard-constrained NN (constraint by construction) | built into the output layer | exact, for **every** input |

**What you will learn**
1. How to write a data loss $$L_d$$ and a physics loss $$L_p$$ for algebraic balances.
2. Why the penalty weight $$\lambda_p$$ is a trade-off and why a zero penalty at the training points does not imply
   conservation elsewhere (the *forward problem*).
3. The simplest hard-constrained architecture: predict a subset of outputs and *complete* the rest with the balances.

**Runtime:** about 1 minute on a laptop CPU or on Colab. **Tools:** NumPy, JAX, Matplotlib.

```python
import time
import numpy as np
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
SEED = 26
plt.rcParams.update({"font.family": "serif", "axes.labelsize": 12, "axes.titlesize": 12,
                     "legend.fontsize": 9, "xtick.labelsize": 10, "ytick.labelsize": 10})
```

## 1. The system and the physics

A membrane splits a liquid feed (flow $$F$$, solute mass fraction $$c_f$$) into a permeate and a retentate. The inputs are
the transmembrane pressure $$P\in[5,15]$$ bar, the feed flow $$F\in[50,150]$$ kg/h and the feed mass fraction
$$c_f\in[0.01,0.03]$$. The outputs are the total flows $$F_p, F_r$$ and the solute flows $$S_p, S_r$$ (kg/h).

With no reaction, accumulation or leaks, two balances hold **for every input**:

$$
h_1(u,y) = F_p + F_r - F = 0, \qquad h_2(u,y) = S_p + S_r - F c_f = 0 .
$$

The balances do not say how the feed is split; that depends on transport phenomena we treat as unknown. The data are
generated with a simple solution–diffusion model that the ML models never see. Measurements are noisy, so **the data
themselves violate the balances**.

```python
Lp_true, B_s, k_osm = 9.0, 6.0, 120.0       # water permeance, solute permeance, osmotic coefficient


def membrane(U):
    """Synthetic 'truth'. U columns: P (bar), F (kg/h), cf (-). Returns Fp, Fr, Sp, Sr (kg/h)."""
    P, F, cf = U[:, 0], U[:, 1], U[:, 2]
    Jw = Lp_true * np.maximum(P - k_osm * cf, 0.0)
    Fp = 0.9 * (1 - np.exp(-Jw / F)) * F
    Sp = Fp * cf * B_s / (B_s + Fp)
    return np.column_stack([Fp, F - Fp, Sp, F * cf - Sp])


lo, hi = np.array([5.0, 50.0, 0.01]), np.array([15.0, 150.0, 0.03])
sample = lambda n, rng: lo + (hi - lo) * rng.uniform(size=(n, 3))
sigma = np.array([1.5, 1.5, 0.005, 0.03])   # measurement noise std of Fp, Fr, Sp, Sr

rng = np.random.default_rng(SEED)
N = 12
U_train = sample(N, rng)
Y_train = membrane(U_train) + sigma * rng.normal(size=(N, 4))
U_test = sample(2000, np.random.default_rng(999))
Y_test = membrane(U_test)

viol = np.abs(Y_train[:, 0] + Y_train[:, 1] - U_train[:, 1])
print(f"{N} noisy experiments; max |Fp+Fr-F| in the DATA = {viol.max():.2f} kg/h")
```

```
12 noisy experiments; max |Fp+Fr-F| in the DATA = 3.82 kg/h
```

## 2. One network, three ways of using physics

All models share a one-hidden-layer network $$\mathrm{NN}_\theta(\tilde u)$$ with 8 $$\tanh$$ neurons acting on scaled
inputs $$\tilde u$$. With $$\hat y$$ the model prediction and $$\sigma_j$$ the noise level of output $$j$$,

$$
L_d(\theta) = \frac{1}{2N}\sum_{k=1}^{N}\sum_{j}\left(\frac{y_{kj}-\hat y_{kj}(\theta)}{\sigma_j}\right)^2,
\qquad
L_p(\theta) = \frac{1}{2|\mathcal C|}\sum_{k\in\mathcal C}\left[\left(\frac{h_1(u_k,\hat y_k)}{s_1}\right)^2+\left(\frac{h_2(u_k,\hat y_k)}{s_2}\right)^2\right].
$$

* **Unconstrained:** $$\min_\theta L_d(\theta)$$, with the NN predicting all four flows.
* **Soft (PINN-style):** $$\min_\theta L_d(\theta)+\lambda_p L_p(\theta)$$. The physics is evaluated on a set
  $$\mathcal C$$ of points: either only the training inputs, or the training inputs plus random *collocation* inputs
  (balances need no measurements).
* **Hard (constraint by construction):** the NN predicts the recovery $$R=F_p/F$$ and solute split $$s=S_p/(Fc_f)$$ and the
  balances *complete* the prediction: $$\hat F_r = F-\hat F_p$$, $$\hat S_r = Fc_f-\hat S_p$$. Then $$h_1=h_2=0$$ identically.

<details>

<summary>Show code (58 lines)</summary>

```python
u_shift, u_scale = jnp.array([10.0, 100.0, 0.02]), jnp.array([5.0, 50.0, 0.01])
y_shift, y_scale = jnp.array([40.0, 60.0, 0.1, 2.0]), jnp.array([20.0, 20.0, 0.04, 1.0])
s_bal = jnp.array([2.1, 0.03])          # scales of the balance residuals (noise of the sums)


def init_params(key, n_out, n_hidden=8):
    k1, k2 = jax.random.split(key)
    return {"W1": jax.random.normal(k1, (n_hidden, 3)) / np.sqrt(3), "b1": jnp.zeros(n_hidden),
            "W2": jax.random.normal(k2, (n_out, n_hidden)) / np.sqrt(n_hidden) * 0.5, "b2": jnp.zeros(n_out)}


def nn(params, U):
    h = jnp.tanh(((U - u_shift) / u_scale) @ params["W1"].T + params["b1"])
    return h @ params["W2"].T + params["b2"]


def predict(mode, params, U):
    U = jnp.asarray(U)
    z = nn(params, U)
    if mode in ("unconstrained", "soft"):
        return y_shift + y_scale * z                          # NN predicts all four flows
    F, cf = U[:, 1], U[:, 2]                                  # hard: predict-and-complete
    R, s = 0.45 + 0.25 * z[:, 0], 0.07 + 0.04 * z[:, 1]
    Fp, Sp = R * F, s * F * cf
    return jnp.stack([Fp, F - Fp, Sp, F * cf - Sp], axis=1)


def balances(Y, U):
    U = jnp.asarray(U)
    return jnp.stack([Y[:, 0] + Y[:, 1] - U[:, 1], Y[:, 2] + Y[:, 3] - U[:, 1] * U[:, 2]], axis=1)


def adam(loss, params, iters=4000, lr=1e-2):
    """Minimal full-batch Adam (no external optimizer library needed)."""
    grad = jax.jit(jax.value_and_grad(loss))
    m = jax.tree_util.tree_map(jnp.zeros_like, params)
    v = jax.tree_util.tree_map(jnp.zeros_like, params)
    for it in range(1, iters + 1):
        val, g = grad(params)
        m = jax.tree_util.tree_map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
        v = jax.tree_util.tree_map(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)
        params = jax.tree_util.tree_map(
            lambda p, a, b: p - lr * (a / (1 - 0.9**it)) / (jnp.sqrt(b / (1 - 0.999**it)) + 1e-8), params, m, v)
    return params


def train(mode, U, Y, lam=0.0, U_col=None, kappa=1e-3, seed=SEED):
    params = init_params(jax.random.PRNGKey(seed), 2 if mode == "hard" else 4)
    Yd, sig = jnp.asarray(Y), jnp.asarray(sigma)
    Uc = jnp.asarray(U if U_col is None else np.vstack([U, U_col]))

    def loss(p):
        Ld = 0.5 * jnp.mean(jnp.sum(((predict(mode, p, U) - Yd) / sig) ** 2, axis=1))
        Lp = 0.5 * jnp.mean(jnp.sum((balances(predict(mode, p, Uc), Uc) / s_bal) ** 2, axis=1))
        reg = sum(jnp.sum(w**2) for w in jax.tree_util.tree_leaves(p))
        return Ld + lam * Lp + kappa * reg

    return adam(loss, params)
```

</details>

## 3. Train and evaluate

We train four models: unconstrained, soft with the penalty at the training inputs only, soft with the penalty also at
300 random collocation inputs, and hard. We judge them on 2000 unseen inputs by (i) the error of the permeate flow,
(ii) the error of the retentate purity $$c_r = S_r/F_r$$ (a *derived* quantity, very sensitive to inconsistent flows)
and (iii) the largest balance violation, i.e., the **forward-problem** physics error.

```python
U_col = sample(300, np.random.default_rng(7))
t0 = time.perf_counter()
models = {
    "Unconstrained": ("unconstrained", train("unconstrained", U_train, Y_train)),
    "Soft (data pts)": ("soft", train("soft", U_train, Y_train, lam=1.0)),
    "Soft (+300 colloc.)": ("soft", train("soft", U_train, Y_train, lam=1.0, U_col=U_col)),
    "Hard (by construction)": ("hard", train("hard", U_train, Y_train)),
}
print(f"Training time for four models: {time.perf_counter() - t0:.1f} s\n")


def scores(mode, params, U, Y):
    Yh = np.asarray(predict(mode, params, U))
    e_fp = np.sqrt(np.mean((Yh[:, 0] - Y[:, 0]) ** 2))
    e_cr = 1e3 * np.sqrt(np.mean((Yh[:, 3] / Yh[:, 1] - Y[:, 3] / Y[:, 1]) ** 2))
    h = np.abs(np.asarray(balances(jnp.asarray(Yh), U)))
    return e_fp, e_cr, h[:, 0].max(), h[:, 1].max()


print(f"{'Model':24s}{'RMSE Fp':>9s}{'RMSE cr':>10s}{'max|h1| test':>14s}{'max|h2| test':>14s}{'max|h1| train':>15s}")
for name, (mode, p) in models.items():
    e = scores(mode, p, U_test, Y_test)
    h_tr = np.abs(np.asarray(balances(predict(mode, p, U_train), U_train)))[:, 0].max()
    print(f"{name:24s}{e[0]:9.2f}{e[1]:10.2f}{e[2]:14.2e}{e[3]:14.2e}{h_tr:15.2e}")
print("\nUnits: Fp and balances in kg/h; retentate purity cr in g/kg.")
```

```
Training time for four models: 19.2 s

Model                     RMSE Fp   RMSE cr  max|h1| test  max|h2| test  max|h1| train
```

```
Unconstrained                5.61      5.77      1.89e+01      8.81e-01       3.80e+00
Soft (data pts)              4.79      5.33      1.09e+01      4.35e-01       1.87e+00
Soft (+300 colloc.)          4.13     14.60      3.55e+00      9.43e-02       1.51e+00
```

```
Hard (by construction)       3.45      3.42      1.42e-14      4.44e-16       1.42e-14

Units: Fp and balances in kg/h; retentate purity cr in g/kg.
```

**Observations.** The unconstrained model fits the training data almost perfectly (it overfits 12 points) but
violates the total balance by up to ~19 kg/h at new inputs. The penalty reduces the violation, more so when it is
also enforced at collocation points, but never removes it, and it can even degrade derived quantities such as $$c_r$$.
The hard model has the best accuracy and zero violation everywhere.

Plot the predictions along a slice of the input space ($$F=100$$ kg/h, $$c_f=0.02$$, varying $$P$$).

```python
P_slice = np.linspace(5, 15, 121)
U_slice = np.column_stack([P_slice, 100 * np.ones_like(P_slice), 0.02 * np.ones_like(P_slice)])
Y_slice = membrane(U_slice)
styles = {"Unconstrained": "r--", "Soft (data pts)": "m-.", "Soft (+300 colloc.)": "b:", "Hard (by construction)": "c-"}

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
ax[0].plot(P_slice, Y_slice[:, 0], "k", lw=2, label="truth")
ax[1].plot(P_slice, 1e3 * Y_slice[:, 3] / Y_slice[:, 1], "k", lw=2, label="truth")
for name, (mode, p) in models.items():
    Yh = np.asarray(predict(mode, p, U_slice))
    ax[0].plot(P_slice, Yh[:, 0], styles[name], label=name)
    ax[1].plot(P_slice, 1e3 * Yh[:, 3] / Yh[:, 1], styles[name], label=name)
    ax[2].plot(P_slice, Yh[:, 0] + Yh[:, 1] - 100.0, styles[name], label=name)
ax[2].axhline(0, color="k", lw=0.8)
ax[0].set(xlabel="P (bar)", ylabel="$F_p$ (kg/h)", title="Permeate flow")
ax[1].set(xlabel="P (bar)", ylabel="$c_r$ (g/kg)", title="Retentate purity (derived)")
ax[2].set(xlabel="P (bar)", ylabel="$F_p+F_r-F$ (kg/h)", title="Total balance residual $h_1$")
ax[0].legend()
plt.tight_layout()
plt.show()
```

<figure><img src="../figures/notebooks/2_1_soft_vs_hard_membrane_1.png" alt=""><figcaption></figcaption></figure>

## 4. The penalty weight is a trade-off

For the soft model, sweep $$\lambda_p$$ and record the data loss at the training points and the largest balance
violation at the test inputs. Small $$\lambda_p$$ ignores the physics; large $$\lambda_p$$ makes the optimization stiff
(the two loss terms compete) and, still, **no finite $$\lambda_p$$ gives exact conservation**.

```python
lams = [0.0, 0.01, 0.1, 1.0, 10.0, 100.0]
fit, vio = [], []
for lam in lams:
    p = train("soft", U_train, Y_train, lam=lam, U_col=U_col)
    Yh = predict("soft", p, U_train)
    fit.append(float(0.5 * jnp.mean(jnp.sum(((Yh - Y_train) / sigma) ** 2, axis=1))))
    vio.append(scores("soft", p, U_test, Y_test)[2])

p_hard = models["Hard (by construction)"][1]
fit_hard = float(0.5 * jnp.mean(jnp.sum(((predict("hard", p_hard, U_train) - Y_train) / sigma) ** 2, axis=1)))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].loglog(lams[1:], vio[1:], "bo-", mfc="w", label="soft")
ax[0].axhline(vio[0], color="r", ls="--", label="unconstrained")
ax[0].set(xlabel="$\\lambda_p$", ylabel="max $|F_p+F_r-F|$ on test inputs (kg/h)",
          title="Physics error (hard model: 0)")
ax[1].semilogx(lams[1:], fit[1:], "ks-", mfc="w", label="soft")
ax[1].axhline(fit_hard, color="c", label="hard")
ax[1].set(xlabel="$\\lambda_p$", ylabel="$L_d$ at training points", title="Data misfit")
ax[0].legend(); ax[1].legend()
plt.tight_layout()
plt.show()
for lam, f, v in zip(lams, fit, vio):
    print(f"lambda_p = {lam:7.2f}:  L_d(train) = {f:7.3f},  max|h1|(test) = {v:9.2e} kg/h")
print(f"hard model:        L_d(train) = {fit_hard:7.3f},  max|h1|(test) = 0 (to machine precision)")
```

<figure><img src="../figures/notebooks/2_1_soft_vs_hard_membrane_2.png" alt=""><figcaption></figcaption></figure>

```
lambda_p =    0.00:  L_d(train) =   0.007,  max|h1|(test) =  1.89e+01 kg/h
lambda_p =    0.01:  L_d(train) =   0.021,  max|h1|(test) =  1.68e+01 kg/h
lambda_p =    0.10:  L_d(train) =   0.112,  max|h1|(test) =  9.67e+00 kg/h
lambda_p =    1.00:  L_d(train) =   0.466,  max|h1|(test) =  3.55e+00 kg/h
lambda_p =   10.00:  L_d(train) =   1.201,  max|h1|(test) =  1.67e+00 kg/h
lambda_p =  100.00:  L_d(train) =   1.858,  max|h1|(test) =  1.49e+00 kg/h
hard model:        L_d(train) =   1.037,  max|h1|(test) = 0 (to machine precision)
```

## 5. Takeaways

* The unconstrained NN learns each flow independently; derived quantities such as $$c_r=S_r/F_r$$ inherit the
  inconsistency and become unreliable.
* A physics penalty helps, but it only acts where it is evaluated, its strength $$\lambda_p$$ must be tuned, and the
  balances are satisfied only approximately in the forward problem.
* The hard-constrained model satisfies the balances **exactly for every input**, uses fewer NN outputs and is usually
  more data-efficient. Here, the balances were easy to eliminate by hand. Chapter 3 shows how to do the same for
  *general* linear and nonlinear constraints using projection, which is the basis of the MCNN, MECNN and METCNN models in
  Chapters 4–6.

## 6. Exercises

1. Reduce the number of experiments to $$N=5$$ and increase it to $$N=40$$. When does physics matter most?
2. Replace the affine maps for $$R$$ and $$s$$ by sigmoids so that $$0\le \hat F_p\le F$$ and $$0\le\hat S_p\le Fc_f$$. Which
   additional physical requirement (an *inequality*) does this enforce?
3. Bias the permeate flow measurements by $$+5$$ kg/h. Which model is most affected, and why can the hard model still
   not remove the bias completely? (Chapter 4 introduces explicit noise/bias models.)

**References:** soft-constrained PINNs ([Raissi et al., 2019](../references.md); [Karniadakis et al., 2021](../references.md)); hard constraints in
chemical engineering ([Mukherjee and Bhattacharyya, 2024b](../references.md); [Mukherjee and Zavala, 2026](../references.md)).
