# Maximum likelihood estimation (MLE)

The MLE maximizes the likelihood, or equivalently minimizes its negative logarithm. With Gaussian noise the constants
drop out and we obtain a **least-squares problem**:

$$
\hat\theta_{MLE}\in\arg\min_\theta\ -\log p(\mathcal D\mid\theta)
=\arg\min_\theta\ \frac{1}{2\beta^2}\sum_{i=1}^N\big\Vert y_i-f(t_i,\theta)\big\Vert ^2 .
$$

MLE produces a **point estimate** of the best-fit parameters. It does not quantify parameter or predictive
uncertainty, and it does not incorporate prior knowledge. Both are needed when the model is used to make decisions.

## Python implementation

The code is from Notebook 8.1, [`8_1_likelihood_to_laplace.ipynb`](https://github.com/mukherjeeangan26/PCML_for_ChemE/blob/main/notebooks/8_1_likelihood_to_laplace.ipynb) (Part A: a one-parameter model with an exact posterior; Part B: the CO-oxidation microkinetic model).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mukherjeeangan26/PCML_for_ChemE/blob/main/notebooks/8_1_likelihood_to_laplace.ipynb)

### Part A, step 2: maximum likelihood

```python
th_mle = grid[np.argmin(NLL)]
print(f"MLE: theta = {th_mle:.3f} (true value {theta_true})")
```

```
MLE: theta = 0.220 (true value 0.2)
```

## Part B — A physics-constrained microkinetic model

The CO-oxidation model of Chapter 7 and Notebook 8.2, with the **same synthetic data**: rate constants
$$\theta=(k_1,k_2,k_3,k_4)$$, 29 noisy observations of four coverages on $$t\in(0,10]$$, $$\beta=0.03$$. The model enforces the
site balance for every $$\theta$$; here we ask how well the data determine $$\theta$$.

<details>

<summary>Show code (39 lines)</summary>

```python
S = np.array([[1, 0, -1, 0], [0, 2, -1, 0], [0, 0, 1, -1], [-1, -2, 1, 1]], dtype=float)


def rhs_np(t, th_, k):
    co, o, co2, s = th_
    return S @ np.array([k[0] * s, k[1] * s * s, k[2] * co * o, k[3] * co2])


k_true = np.array([0.5, 0.2, 0.7, 0.8])
x0 = np.array([0.0, 0.0, 0.0, 1.0])
t_obs = np.linspace(0.0, 10.0, 30)
beta_k = 0.03
sol = solve_ivp(rhs_np, (0, 10), x0, t_eval=t_obs, args=(k_true,), rtol=1e-9, atol=1e-11)
Y = sol.y.T + beta_k * np.random.default_rng(2026).normal(size=(30, 4))   # same draws as Notebook 8.2
Y[0] = sol.y.T[0]
Yd, td = jnp.asarray(Y[1:]), t_obs[1:]

Sj = jnp.asarray(S)


def simulate(k, t_end=10.0, n_sub=10, t_grid=t_obs):
    """RK4 with n_sub steps between output times; differentiable with JAX."""
    def rhs(c):
        co, o, co2, s = c
        return Sj @ jnp.array([k[0] * s, k[1] * s * s, k[2] * co * o, k[3] * co2])

    def interval(c, h):
        def step(c, _):
            a = rhs(c); b = rhs(c + h * a / 2); d = rhs(c + h * b / 2); e = rhs(c + h * d)
            return c + h * (a + 2 * b + 2 * d + e) / 6, None
        c, _ = jax.lax.scan(step, c, None, length=n_sub)
        return c, c
    hs = jnp.diff(jnp.asarray(t_grid)) / n_sub
    _, path = jax.lax.scan(interval, jnp.asarray(x0), hs)
    return jnp.concatenate([jnp.asarray(x0)[None], path])


residuals = jax.jit(lambda k: ((simulate(k)[1:] - Yd) / beta_k).ravel())
jac = jax.jit(jax.jacfwd(residuals))
```

</details>

### B1. MLE: nonlinear least squares

Every evaluation of the objective solves the ODEs; Jacobians come from automatic differentiation through the solver.

```python
t0 = time.perf_counter()
mle = least_squares(lambda k: np.asarray(residuals(jnp.asarray(k))), x0=np.full(4, 0.5),
                    jac=lambda k: np.asarray(jac(jnp.asarray(k))), method="lm")
print(f"MLE ({time.perf_counter() - t0:.1f} s): k = {np.round(mle.x, 4)}   (true {k_true})")
print("point estimate only: no error bars, no prior knowledge")
```

```
MLE (0.6 s): k = [0.4965 0.2005 0.667  0.8089]   (true [0.5 0.2 0.7 0.8])
point estimate only: no error bars, no prior knowledge
```
