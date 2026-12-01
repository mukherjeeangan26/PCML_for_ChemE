# Bayesian estimation

Bayes' theorem combines the likelihood with a **prior** $$p(\theta)$$ (what we knew before the data) into the
**posterior** (what we know now):

$$
\underbrace{p(\theta\mid\mathcal D)}_{\text{posterior}}=\frac{\overbrace{p(\mathcal D\mid\theta)}^{\text{likelihood}}\ \overbrace{p(\theta)}^{\text{prior}}}{p(\mathcal D)},
\qquad p(\mathcal D)=\int p(\mathcal D\mid\theta)\,p(\theta)\,d\theta .
$$

**Computational bottleneck.** The evidence (marginal likelihood) $$p(\mathcal D)$$ requires integrating over *all*
parameters. On a grid with 100 points per parameter, $$d$$ parameters need $$100^d$$ model solves — $$10^8$$ ODE solves for
four rate constants and astronomically many for a neural network. Exact posterior inference is intractable for
large, high-dimensional models, so we approximate. A thorough treatment of Bayesian estimation for chemical engineers is
[Zavala (2025)](../references.md).

## Python implementation

The code is from Notebook 8.1, [`8_1_likelihood_to_laplace.ipynb`](https://github.com/mukherjeeangan26/PCML_for_ChemE/blob/main/notebooks/8_1_likelihood_to_laplace.ipynb) (Part A: a one-parameter model with an exact posterior; Part B: the CO-oxidation microkinetic model).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mukherjeeangan26/PCML_for_ChemE/blob/main/notebooks/8_1_likelihood_to_laplace.ipynb)

### Part A, step 3: posterior and evidence

With one parameter, the evidence integral can be evaluated on a grid. The printout shows how quickly that becomes impossible as the number of parameters grows.

```python
post_unnorm = np.exp(-(NLL + nlprior(grid)) + (NLL + nlprior(grid)).min())
evidence = np.trapezoid(post_unnorm, grid)                    # the integral (up to the common constant)
post = post_unnorm / evidence
prior = np.exp(-nlprior(grid)) / np.sqrt(2 * np.pi * alpha**2)
mean_exact = np.trapezoid(grid * post, grid)
sd_exact = np.sqrt(np.trapezoid((grid - mean_exact) ** 2 * post, grid))
for d in [1, 4, 10, 100]:
    print(f"grid evaluations for d = {d:3d} parameters (100 points each): 1e{2*d}")
```

```
grid evaluations for d =   1 parameters (100 points each): 1e2
grid evaluations for d =   4 parameters (100 points each): 1e8
grid evaluations for d =  10 parameters (100 points each): 1e20
grid evaluations for d = 100 parameters (100 points each): 1e200
```
