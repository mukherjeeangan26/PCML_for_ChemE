# Example 8.2: Variational inference for a microkinetic model (VI-PCML)

This page is the worked example of the chapter. All code is from the notebook [`8_2_vi_pcml_microkinetics.ipynb`](https://github.com/mukherjeeangan26/PCML_for_ChemE/blob/main/notebooks/8_2_vi_pcml_microkinetics.ipynb), which runs in Google Colab with one click:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mukherjeeangan26/PCML_for_ChemE/blob/main/notebooks/8_2_vi_pcml_microkinetics.ipynb)



This Python/JAX example estimates the uncertain kinetic parameters of a **CO oxidation microkinetic model** using
**mean-field Gaussian variational inference** ([Blei et al., 2017](../references.md)) and **stochastic Adam**. At every parameter
update, independent standard-normal draws are used to construct fresh Monte Carlo estimates of the reverse-KL
objective and its gradient. The individual draw contributions can be evaluated independently, providing a potential
opportunity for parallelization.

**From Laplace to VI.** Notebook 8.1 approximated the posterior of the same model, with the same data, by a Gaussian
built from the Hessian at the MAP — with no control over how far it is from the true posterior. VI instead chooses a
distribution $$q$$ and **optimizes how close it is** to the posterior (reverse KL divergence), using only gradients.

**Where is the physics?** The likelihood is evaluated by integrating the governing ODEs for each sampled parameter
vector. Every sample is propagated through the same site-balanced model, so **every posterior predictive trajectory
satisfies the site balance exactly** — the uncertainty bands are physically consistent by construction.

> **Notation.** In this notebook the kinetic parameters are written $$w=[k_1,k_2,k_3,k_4]$$ (called $$\theta$$ in the chapter
> text and Notebook 8.1), and the variational parameters are $$\phi=(\mu,s)$$ with $$q_\phi(w)=\mathcal N(\mu,\mathrm{diag}(e^{2s}))$$;
> $$\alpha$$ is the prior standard deviation and $$\beta$$ the noise standard deviation.

**Contents:** reaction mechanism and governing equations; synthetic measurements; variational inference formulation;
stochastic optimization with fresh samples; posterior and predictive uncertainty visualization.

**Dependencies:** `numpy`, `scipy`, `matplotlib`, `jax`, `jaxlib` (all preinstalled on Colab). The example does not
require Pyomo, IDAES, or IPOPT. All random-number generators are seeded for reproducibility.
**Runtime:** about 2 min on a laptop CPU (reduce `N_EPOCHS` for a quicker run).

```python
import numpy as np
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
from jax import jit, jacrev
from jax.experimental.ode import odeint
from scipy.integrate import solve_ivp

jax.config.update("jax_enable_x64", True)

SEED_DATA = 2026
SEED_TRAIN = 42
SEED_PRED = 2027
species_names = [r"$\theta_{CO}$", r"$\theta_O$", r"$\theta_{CO_2}$", r"$\theta_S$"]
```

**Process Description: CO Oxidation on a Transition Metal Surface**

Here, we consider one of the classic examples in heterogeneous catalysis, which involves the catalytic oxidation of carbon monoxide ($$CO$$) to carbon dioxide ($$CO_2$$) on a transition metal surface (e.g., platinum, palladium, or rhodium). This reaction is crucial in automotive catalytic converters to reduce harmful emissions.

**Reaction Mechanism (Simplified)**

Here, $$\theta_i$$ denotes surface coverage. Fixed gas-phase conditions are incorporated into the effective adsorption parameters $$k_1$$ and $$k_2$$.

1. *CO Adsorption*: CO from the gas phase adsorbs onto an available surface site (S) of the transition metal.

   
$$
CO(g) + S \to CO^*
$$

   
$$
r_1 = k_1 \theta_S
$$

   Here, $$CO^*$$ refers to the adsorbed $$CO$$.

2. *$$O_2$$ Adsorption (Dissociative)*: Oxygen $$(O_2)$$ from the gas phase adsorbs onto two adjacent surface sites, dissociating into two oxygen atoms.

   
$$
O_2(g) + 2S \to 2O^*
$$

   
$$
r_2 = k_2 \theta_S^2
$$

   Here, $$O^*$$ represents adsorbed oxygen atoms.

3. *Surface Reaction (Langmuir-Hinshelwood)*: An adsorbed CO molecule $$(CO^*)$$ reacts with an adsorbed oxygen atom $$(O^*)$$ to form adsorbed carbon dioxide $$(CO_2^*)$$, freeing up one surface site.

   
$$
CO^* + O^* \to CO_2^* + S
$$

   
$$
r_3 = k_3 \theta_{CO} \theta_O
$$

4. *$$CO_2$$ Desorption*: The adsorbed carbon dioxide $$(CO_2^*)$$ desorbs from the surface, freeing up one surface site.

   
$$
CO_2^* \to CO_2(g) + S
$$

   
$$
r_4 = k_4 \theta_{CO_2}
$$

   In many cases, this step is very fast, so can be considered non-limiting.

**Microkinetic Model Equations**

Based on this mechanism, we can write the rate equations for the surface coverages:

$$
\frac{d \theta_{CO}}{d t} = k_1 \theta_S - k_3 \theta_{CO} \theta_O
$$

$$
\frac{d \theta_O}{d t} = 2 k_2 \theta_S^2 - k_3 \theta_{CO} \theta_O
$$

$$
\frac{d \theta_{CO_2}}{d t} = k_3 \theta_{CO} \theta_O - k_4 \theta_{CO_2}
$$

$$
\frac{d \theta_S}{d t} = -k_1 \theta_S - 2 k_2 \theta_S^2 + k_3 \theta_{CO} \theta_O + k_4 \theta_{CO_2}
$$

$$\theta_{CO}$$, $$\theta_O$$, $$\theta_{CO_2}$$, and $$\theta_S$$ represent the surface coverages of $$CO^*$$, $$O^*$$, $$CO_2^*$$, and free surface sites, respectively.

$$k_1$$, $$k_2$$, $$k_3$$, and $$k_4$$ are the kinetic parameters for each elementary step, with fixed gas-phase conditions incorporated into the effective adsorption parameters $$k_1$$ and $$k_2$$. The terms in the equations reflect the consumption and production of each species on the surface.

These equations preserve the surface-site balance:

$$
\theta_{CO} + \theta_O + \theta_{CO_2} + \theta_S = 1
$$

provided the initial coverages sum to one.

<details>

<summary>Show code (32 lines)</summary>

```python
# Define the microkinetic model for CO oxidation
def co_oxidation_model(t, y, k1, k2, k3, k4):
    """
    Microkinetic model for CO oxidation on a transition metal surface.

    Args:
        t: Time
        y: Vector of surface coverages (theta_CO, theta_O, theta_CO2, theta_S)
        k1, k2, k3, k4: Kinetic parameters; fixed gas-phase conditions
            are incorporated into k1 and k2.

    Returns:
        dydt: Vector of time derivatives of surface coverages.
    """
    theta_CO, theta_O, theta_CO2, theta_S = y

    # Reaction 1: CO Adsorption
    r1 = k1 * theta_S
    # Reaction 2: O2 Adsorption (dissociative)
    r2 = k2 * theta_S**2
    # Reaction 3: Surface Reaction (Langmuir-Hinshelwood)
    r3 = k3 * theta_CO * theta_O
    # Reaction 4: CO2 Desorption
    r4 = k4 * theta_CO2

    # Rate equations
    dtheta_CO = r1 - r3
    dtheta_O = 2 * r2 - r3
    dtheta_CO2 = r3 - r4
    dtheta_S = -r1 - 2 * r2 + r3 + r4

    return [dtheta_CO, dtheta_O, dtheta_CO2, dtheta_S]
```

</details>

## Synthetic observations

The true parameter vector is $$[k_1,k_2,k_3,k_4]=[0.5,0.2,0.7,0.8]$$. The initial surface is entirely unoccupied: $$[\theta_{CO},\theta_O,\theta_{CO_2},\theta_S] = [0,0,0,1]$$. Observations are generated at 30 equally spaced times over $$t\in[0,10]$$ by adding independent Gaussian noise with standard deviation $$\beta=0.03$$ to the simulated coverages. The initial condition is not perturbed and is not included in the observation-loss sum.

<details>

<summary>Show code (31 lines)</summary>

```python
k_true = np.array([0.5, 0.2, 0.7, 0.8])
x0 = np.array([0., 0., 0., 1.])
t_observed = np.linspace(0., 10., 30)
beta = 0.03

sol = solve_ivp(co_oxidation_model, (0., 10.), x0,
                t_eval=t_observed, args=tuple(k_true), rtol=1e-9, atol=1e-11)
if not sol.success:
    raise RuntimeError(sol.message)
y_clean = sol.y.T
rng_data = np.random.default_rng(SEED_DATA)
y_observed = y_clean + beta * rng_data.normal(size=y_clean.shape)
y_observed[0] = y_clean[0]  # known initial condition

plt.rcParams.update({
    'text.usetex': False,   # set True if a LaTeX installation is available
    'font.family': 'serif',
    'axes.labelsize': 20,  
    'xtick.labelsize': 18, 
    'ytick.labelsize': 18, 
    'axes.titlesize': 24 
})

fig, ax = plt.subplots(figsize=(8, 4))
for j, name in enumerate(species_names):
    ax.plot(t_observed, y_clean[:, j], lw=1.8, label=name)
    ax.scatter(t_observed[1:], y_observed[1:, j], s=11, alpha=0.5)
ax.set(xlabel="Time", ylabel="Surface coverage", title="Synthetic microkinetic measurements")
ax.legend(ncol=4, fontsize=9)
plt.tight_layout()
plt.show()
```

</details>

<figure><img src="../figures/notebooks/8_2_vi_pcml_microkinetics_1.png" alt=""><figcaption></figcaption></figure>

## Variational inference formulation

Let $$w=[k_1,k_2,k_3,k_4]$$ be the unknown kinetic parameters and $$D=\{y_1,\ldots,y_N\}$$ the noisy surface-coverage observations (excluding the known initial condition). We assume a zero-mean isotropic Gaussian prior $$p(w)=\mathcal N(0,\alpha^2 I)$$ and independent Gaussian measurement errors with standard deviation $$\beta$$. The physics-constrained likelihood is evaluated by integrating the governing ODEs for a sampled parameter vector $$w$$.

We approximate $$p(w\mid D)$$ by a diagonal Gaussian $$q_\phi(w)=\mathcal N(\mu,\operatorname{diag}(e^{2s}))$$, with variational parameters $$\phi=(\mu,s)$$. Reparameterization permits differentiation through sampling:

$$
z\sim\mathcal N(0,I),\qquad w=T_\phi(z)=\mu+e^s\odot z.
$$

Up to additive constants independent of $$\phi$$, the **reverse-KL** objective (negative evidence lower bound) is

$$
\mathcal L(\phi)=\mathbb E_z\left[\frac{1}{2\beta^2}\sum_{i=1}^N\Vert y_i-\widehat y_i(T_\phi(z))\Vert_2^2+\frac{\Vert T_\phi(z)\Vert_2^2}{2\alpha^2}\right]-\sum_{j=1}^4 s_j.
$$

The original implementation optimizes this same objective using observation-wise stochastic Adam updates. At each observation update, the prior and entropy contributions are divided by $$N$$ so that summing across observations recovers the full objective. **Fresh independent latent samples** are drawn for each update; samples are never reused.

For a batch of $$M$$ latent samples, the Monte Carlo gradient estimator is an average over independent sample contributions. These contributions may be computed concurrently, with a final reduction before the Adam update. JAX automatic differentiation is used for the model sensitivities.

<details>

<summary>Show code (36 lines)</summary>

```python
# Differentiable, site-balanced ODE model (same equations as the SciPy model above).
def dmdt(x, t, w):
    k1, k2, k3, k4 = w
    theta_CO, theta_O, theta_CO2, theta_S = x
    r1 = k1 * theta_S
    r2 = k2 * theta_S**2
    r3 = k3 * theta_CO * theta_O
    r4 = k4 * theta_CO2
    return jnp.array([r1-r3, 2*r2-r3, r3-r4, -r1-2*r2+r3+r4])

# As in the original example, each observation is modeled with a 10-point integration grid.
def model(x0, t, w):
    return odeint(dmdt, x0, jnp.linspace(0., t, 10), w)[-1]

def model_tspan(x0, tspan, w):
    return odeint(dmdt, x0, tspan, w)

# Gaussian variational reparameterization.
def T(z, theta):
    mu, s = theta
    return mu + jnp.exp(s) * z

def neg_log_likelihood(y, x0, t, w, beta):
    return 0.5 * jnp.sum((y - model(x0, t, w))**2) / beta**2

def neg_log_prior(w, alpha):
    return 0.5 * jnp.sum(w**2) / alpha**2

@jit
def J(theta, z, y, x0, t, alpha, beta, N):
    w = T(z, theta)
    return (neg_log_likelihood(y, x0, t, w, beta)
            + neg_log_prior(w, alpha) / N
            - jnp.sum(theta[1]) / N)

J_grad = jit(jacrev(J))
```

</details>

## Stochastic Adam with fresh Monte Carlo samples

The routine below retains the original observation-wise Adam approach. For each observation, it draws new independent $$z$$ samples, averages their gradients, applies gradient clipping, and updates $$\mu$$ and $$s$$. Sampling is **refreshed for every update** and is not held fixed between epochs.

The sample loop makes the independent computations explicit for translation to another framework. If desired, sample contributions can be batched or parallelized without changing the estimator. The logged training loss is a stochastic diagnostic accumulated during each epoch, *not* an independent fixed-sample evaluation of the final epoch parameters.

<details>

<summary>Show code (63 lines)</summary>

```python
def adam_with_history(loss, grad, data, theta, hyperparams,
                      n_sample=1, n_epochs=100, lr=1e-3,
                      seed=SEED_TRAIN,
                      max_norm=1., beta1=.9, beta2=.999, epsilon=1e-8):
    y, x0s, ts = data
    N = len(y)
    rng = np.random.default_rng(seed)
    order = np.arange(N)
    alpha, beta = hyperparams

    c = 0
    m = [np.zeros_like(th) for th in theta]
    v = [np.zeros_like(th) for th in theta]

    # histories
    loss_hist = []
    mu_hist = []
    s_hist  = []

    for epoch in range(n_epochs):
        rng.shuffle(order)
        epoch_loss = 0.0

        for idx in order:
            grads = [0.0 for _ in theta]
            for _ in range(n_sample):
                z = rng.standard_normal(len(theta[0]))
                g = grad(theta, z, y[idx], x0s[idx], ts[idx], alpha, beta, N)
                for i, gi in enumerate(g):
                    grads[i] += np.nan_to_num(gi) / n_sample
                epoch_loss += np.nan_to_num(
                    loss(theta, z, y[idx], x0s[idx], ts[idx], alpha, beta, N)
                ) / n_sample

            # clip
            grads = jax.tree_util.tree_map(lambda g: jnp.clip(g, -1000, 1000), grads)
            total_norm = jnp.sqrt(sum(jnp.sum(g**2) for g in grads))
            scale = jnp.minimum(1.0, max_norm / (total_norm + 1e-6))
            grads = jax.tree_util.tree_map(lambda g: g * scale, grads)

            # adam moments
            c += 1
            for i, g in enumerate(grads):
                m[i] = beta1 * m[i] + (1. - beta1) * g
                v[i] = beta2 * v[i] + (1. - beta2) * (g ** 2)

                m_hat = m[i] / (1. - beta1 ** c)
                v_hat = v[i] / (1. - beta2 ** c)
                theta[i] = theta[i] - lr * m_hat / (jnp.sqrt(v_hat) + epsilon)

        # record history at end of epoch
        loss_hist.append(float(epoch_loss))
        mu_hist.append(np.array(theta[0]).copy())
        s_hist.append(np.array(theta[1]).copy())
        if (epoch + 1) % 100 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}, Loss {epoch_loss:.5f}")

    hist = {
        "loss": np.array(loss_hist),
        "mu":   np.stack(mu_hist, axis=0),  # [E, 4]
        "s":    np.stack(s_hist, axis=0),   # [E, 4]
    }
    return theta, hist
```

</details>

```python
# Training data: each non-initial observation is paired with the known initial state.
alpha = 10.0
N = len(t_observed) - 1
D = (jnp.asarray(y_observed[1:]),
     [jnp.asarray(x0)] * N,
     jnp.asarray(t_observed[1:]))

# Mean and log-standard-deviation initialization.
M = len(k_true)
theta0 = [jnp.full(M, 0.5), jnp.full(M, -2.0)]

# Increase N_EPOCHS for a longer fit; every observation update uses fresh draws.
N_EPOCHS = 1000
N_SAMPLES = 3
LEARNING_RATE = 1e-3

theta, hist = adam_with_history(
    J, J_grad, D, theta0, (alpha, beta),
    n_sample=N_SAMPLES, n_epochs=N_EPOCHS,
    lr=LEARNING_RATE, seed=SEED_TRAIN,
)

mu_fit = np.asarray(theta[0]); std_fit = np.exp(np.asarray(theta[1]))
print("True kinetic parameters:   ", k_true)
print("Variational posterior mean:", np.round(mu_fit, 5))
print("Posterior std. deviations: ", np.round(std_fit, 5))
```

```
Epoch 1, Loss 1724.61925
```

```
Epoch 100, Loss 108.18508
```

```
Epoch 200, Loss 85.93248
```

```
Epoch 300, Loss 79.71630
```

```
Epoch 400, Loss 77.63976
```

```
Epoch 500, Loss 77.61485
```

```
Epoch 600, Loss 77.13141
```

```
Epoch 700, Loss 75.91899
```

```
Epoch 800, Loss 76.66187
```

```
Epoch 900, Loss 76.99084
```

```
Epoch 1000, Loss 75.06125
True kinetic parameters:    [0.5 0.2 0.7 0.8]
Variational posterior mean: [0.49296 0.19195 0.6331  0.74747]
Posterior std. deviations:  [0.0064  0.00552 0.04187 0.08478]
```

## Convergence and parameter uncertainty

The loss curve summarizes the noisy epoch-wise stochastic objective evaluations. The optimized mean and diagonal standard deviations parameterize the approximate posterior $$q_\phi(w)$$. Because the variational approximation is Gaussian in the original parameter space, it can assign probability to nonphysical negative rate constants; the results should be interpreted as an unconstrained Gaussian approximation.

```python
fig, axs = plt.subplots(1, 2, figsize=(11, 3.7))
axs[0].plot(np.arange(1, len(hist["loss"])+1), hist["loss"], lw=1.1)
axs[0].set(xlabel="Epoch", ylabel="Accumulated stochastic loss", title="Stochastic Adam training")
xs = np.arange(M)
axs[1].errorbar(xs, mu_fit, yerr=1.645*std_fit, fmt="o", capsize=4,
                label="VI mean ± 1.645 std.")
axs[1].scatter(xs, k_true, marker="x", s=65, label="True parameters")
axs[1].set(xticks=xs, xticklabels=[f"k{i+1}" for i in xs],
           ylabel="Kinetic parameter", title="Approximate marginal 90% intervals")
axs[1].legend(fontsize=9)
plt.tight_layout(); plt.show()
```

<figure><img src="../figures/notebooks/8_2_vi_pcml_microkinetics_2.png" alt=""><figcaption></figcaption></figure>

## Posterior predictive uncertainty

Sample kinetic parameters from the trained variational posterior and propagate each draw through the same governing ODEs. The resulting 5th and 95th percentiles provide **pointwise 90% predictive intervals for the latent model trajectories**, conditional on the inferred parameters. They do not include an additional realization of measurement noise.

**Physical admissibility:** The Gaussian $$q_\phi(w)$$ does not enforce $$w_j>0$$. For this demonstrative visualization, draws with any non-positive kinetic parameter are rejected before simulation. Accordingly, the plotted bands represent the **positive-parameter-truncated approximation**, not the unmodified Gaussian predictive distribution. The number rejected is reported; the VI training objective itself does not use this filter. A positivity-preserving parameterization would be preferable for a strictly physical posterior.

<details>

<summary>Show code (36 lines)</summary>

```python
t_pred = np.linspace(0., 10., 120)
y_true_pred = np.asarray(model_tspan(jnp.asarray(x0), jnp.asarray(t_pred),
                                     jnp.asarray(k_true)))

S = 120
rng_pred = np.random.default_rng(SEED_PRED)
posterior_draws = mu_fit + std_fit * rng_pred.standard_normal((S, M))
trajectories = []
for w in posterior_draws:
    if np.any(w <= 0):
        continue
    trajectory = np.asarray(model_tspan(jnp.asarray(x0), jnp.asarray(t_pred),
                                         jnp.asarray(w)))
    if np.isfinite(trajectory).all():
        trajectories.append(trajectory)

if not trajectories:
    raise RuntimeError("No physically admissible posterior draws; inspect the VI fit.")
pred_samples = np.stack(trajectories)
pred_mean = pred_samples.mean(axis=0)
pred_lo, pred_hi = np.percentile(pred_samples, [5, 95], axis=0)
print(f"Physically admissible and finite predictive draws: {len(pred_samples)}/{S}")

fig, axs = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
for j, ax in enumerate(axs.flat):
    ax.plot(t_pred, y_true_pred[:, j], color="black", lw=1.7, label="Truth")
    ax.plot(t_pred, pred_mean[:, j], lw=1.6, label="VI predictive mean")
    ax.fill_between(t_pred, pred_lo[:, j], pred_hi[:, j], alpha=0.25,
                    label="Pointwise 90% interval")
    ax.scatter(t_observed[1:], y_observed[1:, j], s=11, alpha=0.45,
               label="Noisy observations")
    ax.set(title=species_names[j], ylabel="Surface coverage")
    if j >= 2:
        ax.set_xlabel("Time")
axs[0,0].legend(fontsize=8)
plt.tight_layout(); plt.show()
```

</details>

```
Physically admissible and finite predictive draws: 120/120
```

<figure><img src="../figures/notebooks/8_2_vi_pcml_microkinetics_3.png" alt=""><figcaption></figcaption></figure>

## Implementation note for parallel computing

For a fixed variational parameter vector $$\phi$$, each latent draw $$z^{(m)}$$ produces an independent ODE solve and gradient $$\nabla_\phi J(\phi,z^{(m)},\ldots)$$. The $$M$$ sample gradients can be evaluated on separate workers or vectorized, then averaged before the Adam moment update. This separation is the main potential parallelization point in the present notebook. The code above uses a straightforward sequential sample loop for clarity; it makes **no claim of measured parallel speedup**.

```python

```

## Physical consistency of the predictive samples

Because each posterior draw is simulated with the site-balanced ODEs, the uncertainty bands never violate
$$\theta_{CO}+\theta_O+\theta_{CO_2}+\theta_S=1$$. Check it over all predictive samples:

```python
print("max |sum of coverages - 1| over all predictive samples and times:",
      f"{np.abs(pred_samples.sum(axis=2) - 1).max():.1e}")
```

```
max |sum of coverages - 1| over all predictive samples and times: 3.8e-15
```

## Comparison with the Laplace approximation (Notebook 8.1)

Both methods give similar means. Two differences are worth noting when comparing the standard deviations with the
Laplace values of Notebook 8.1: (i) the **mean-field** $$q$$ has a diagonal covariance and ignores parameter correlations
(the Laplace covariance shows a strong $$k_1$$–$$k_2$$ correlation), and (ii) minimizing the reverse KL divergence tends
to give *compact* approximations that under- rather than over-estimate the spread. Richer families (full-covariance or
non-Gaussian $$q$$) reduce both effects at a higher cost.

## Takeaways

* VI turns Bayesian estimation into an **optimization** problem over the parameters $$(\mu, s)$$ of $$q_\phi(w)$$: the
  objective balances data fit, closeness to the prior and entropy (spread) of $$q$$.
* The reparameterization $$w=\mu+e^s\odot z$$ makes the Monte Carlo objective differentiable; fresh samples at every
  update make Adam a stochastic-gradient method. Each sample costs one ODE solve, and the samples are independent.
* Hard physics in the forward model makes the **uncertainty physically consistent**: every sampled trajectory
  conserves surface sites. The Gaussian $$q$$ does not enforce $$k_j>0$$, however; a log-parameterization
  $$k_j=e^{w_j}$$ would (Exercise 1).

## Exercises

1. Parameterize $$k_j=\exp(w_j)$$ with a Gaussian prior on $$w$$ (a log-normal prior on $$k$$). Do you still need to reject
   draws in the predictive step?
2. Change `N_SAMPLES` from 3 to 1 and to 10. How do the noise of the loss curve and the final posterior change?
3. Double the measurement noise $$\beta$$. Which rate constant becomes most uncertain, and does the predictive band
   still contain the truth?
