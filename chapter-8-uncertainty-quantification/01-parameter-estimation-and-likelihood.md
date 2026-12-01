# Parameter estimation: model plus measurement noise

{% hint style="success" %}
**Learning objectives**

* Derive maximum-likelihood estimation from the likelihood of noisy measurements, and see what it cannot tell us.
* State Bayes' theorem for model parameters and explain why exact Bayesian inference is intractable.
* Derive the Laplace approximation from the MAP estimate, and list its disadvantages.
* Formulate variational inference (VI) as an optimization problem, and solve it with reparameterized Monte Carlo
  gradients.
* Explain why physics-constrained models give physically consistent uncertainty (VI-PCML).
{% endhint %}

Three questions guide this chapter: *How do we estimate parameters and their uncertainty together? How do we keep the
computation tractable? How do we keep the physics while learning from data?* We answer them step by step, using
the CO-oxidation microkinetic model of Chapter 7 as the running example of the chapter's notebooks.

A model $$f(t,\theta)$$ — here, the solution of the site-balanced microkinetic ODEs for rate constants
$$\theta=(k_1,\dots,k_4)$$ — predicts the measurements up to noise:

$$
y_i = f(t_i,\theta) + \varepsilon_i,\qquad \varepsilon_i\sim\mathcal N(0,\beta^2 I).
$$

**How likely is one measurement, for a proposed $$\theta$$?**

$$
p(y_i\mid\theta) = \mathcal N\big(y_i;\ f(t_i,\theta),\ \beta^2 I\big)\ \propto\ \exp\left(-\frac{\Vert y_i-f(t_i,\theta)\Vert ^2}{2\beta^2}\right).
$$

**For $$N$$ independent measurements** $$\mathcal D=\{y_1,\dots,y_N\}$$, the likelihood is the product

$$
p(\mathcal D\mid\theta)=\prod_{i=1}^{N}p(y_i\mid\theta).
$$

Evaluating it means: propose $$\theta$$, solve the model, and measure how consistent its predictions are with the data.

## Python implementation

The code is from Notebook 8.1, [`8_1_likelihood_to_laplace.ipynb`](https://github.com/mukherjeeangan26/PCML_for_ChemE/blob/main/notebooks/8_1_likelihood_to_laplace.ipynb) (Part A: a one-parameter model with an exact posterior; Part B: the CO-oxidation microkinetic model).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mukherjeeangan26/PCML_for_ChemE/blob/main/notebooks/8_1_likelihood_to_laplace.ipynb)

```python
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares, minimize
from scipy.integrate import solve_ivp
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
plt.rcParams.update({"font.family": "serif", "axes.labelsize": 12, "axes.titlesize": 12,
                     "legend.fontsize": 9, "xtick.labelsize": 10, "ytick.labelsize": 10})
```

### Part A, step 1: model and likelihood

A one-parameter model, $$y=\theta^3x+\varepsilon$$ with $$\varepsilon\sim\mathcal N(0,\beta^2)$$, for which the exact posterior can be computed on a grid. The code generates six measurements and evaluates the likelihood on a grid of $$\theta$$ values.

```python
theta_true, beta, alpha = 0.2, 0.012, 0.25
x = np.linspace(0.5, 1.5, 6)
y = theta_true**3 * x + beta * np.random.default_rng(1).normal(size=x.size)

f = lambda th, x: th**3 * x
nll = lambda th: np.sum((y - f(th, x)) ** 2) / (2 * beta**2)          # -log p(D | theta) + const
nlprior = lambda th: th**2 / (2 * alpha**2)                           # -log p(theta) + const, prior N(0, alpha^2)

grid = np.linspace(-0.5, 0.6, 4001)
NLL = np.array([nll(t) for t in grid])
lik = np.exp(-(NLL - NLL.min()))
```
