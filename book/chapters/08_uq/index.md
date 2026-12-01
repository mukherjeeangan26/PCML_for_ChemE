# 8. Uncertainty quantification in PCML

:::{admonition} Learning objectives
:class: tip
* Derive maximum-likelihood estimation from the likelihood of noisy measurements, and see what it cannot tell us.
* State Bayes' theorem for model parameters and explain why exact Bayesian inference is intractable.
* Derive the Laplace approximation from the MAP estimate, and list its disadvantages.
* Formulate variational inference (VI) as an optimization problem, and solve it with reparameterized Monte Carlo
  gradients.
* Explain why physics-constrained models give physically consistent uncertainty (VI-PCML).
:::

Three questions guide this chapter: *How do we estimate parameters and their uncertainty together? How do we keep the
computation tractable? How do we keep the physics while learning from data?* We answer them step by step, using
the CO-oxidation microkinetic model of Chapter 7 as the running example of the chapter's notebooks.

## 8.1 Parameter estimation: model plus measurement noise

A model $f(t,\theta)$ — here, the solution of the site-balanced microkinetic ODEs for rate constants
$\theta=(k_1,\dots,k_4)$ — predicts the measurements up to noise:

$$
y_i = f(t_i,\theta) + \varepsilon_i,\qquad \varepsilon_i\sim\mathcal N(0,\beta^2 I).
$$

**How likely is one measurement, for a proposed $\theta$?**

$$
p(y_i\mid\theta) = \mathcal N\big(y_i;\ f(t_i,\theta),\ \beta^2 I\big)\ \propto\ \exp\left(-\frac{\|y_i-f(t_i,\theta)\|^2}{2\beta^2}\right).
$$

**For $N$ independent measurements** $\mathcal D=\{y_1,\dots,y_N\}$, the likelihood is the product

$$
p(\mathcal D\mid\theta)=\prod_{i=1}^{N}p(y_i\mid\theta).
$$

Evaluating it means: propose $\theta$, solve the model, and measure how consistent its predictions are with the data.

## 8.2 Maximum likelihood estimation (MLE)

The MLE maximizes the likelihood, or equivalently minimizes its negative logarithm. With Gaussian noise the constants
drop out and we obtain a **least-squares problem**:

$$
\hat\theta_{MLE}\in\arg\min_\theta\ -\log p(\mathcal D\mid\theta)
=\arg\min_\theta\ \frac{1}{2\beta^2}\sum_{i=1}^N\big\|y_i-f(t_i,\theta)\big\|^2 .
$$

MLE produces a **point estimate** of the best-fit parameters. It does not quantify parameter or predictive
uncertainty, and it does not incorporate prior knowledge. Both are needed when the model is used to make decisions.

## 8.3 Bayesian estimation

Bayes' theorem combines the likelihood with a **prior** $p(\theta)$ (what we knew before the data) into the
**posterior** (what we know now):

$$
\underbrace{p(\theta\mid\mathcal D)}_{\text{posterior}}=\frac{\overbrace{p(\mathcal D\mid\theta)}^{\text{likelihood}}\ \overbrace{p(\theta)}^{\text{prior}}}{p(\mathcal D)},
\qquad p(\mathcal D)=\int p(\mathcal D\mid\theta)\,p(\theta)\,d\theta .
$$

**Computational bottleneck.** The evidence (marginal likelihood) $p(\mathcal D)$ requires integrating over *all*
parameters. On a grid with 100 points per parameter, $d$ parameters need $100^d$ model solves — $10^8$ ODE solves for
four rate constants and astronomically many for a neural network. Exact posterior inference is intractable for
large, high-dimensional models, so we approximate. A thorough treatment of Bayesian estimation for chemical engineers is
{cite:t}`zavala2025statistics`.

## 8.4 The MAP estimate and the Laplace approximation

The **maximum a posteriori** (MAP) estimate maximizes the posterior. Since $p(\mathcal D)$ does not depend on $\theta$,
it is not needed. With a Gaussian prior $p(\theta)=\mathcal N(0,\alpha^2 I)$,

$$
\hat\theta_{MAP}\in\arg\min_\theta\ \Phi(\theta),\qquad
\Phi(\theta) = \frac{1}{2\beta^2}\sum_{i=1}^N\big\|y_i-f(t_i,\theta)\big\|^2+\frac{\|\theta\|^2}{2\alpha^2},
$$

i.e., regularized least squares. To obtain uncertainty, expand $\Phi$ to second order around the MAP, where its
gradient vanishes:

$$
\Phi(\theta)\approx\Phi(\hat\theta_{MAP})+\tfrac12(\theta-\hat\theta_{MAP})^\top\mathcal H\,(\theta-\hat\theta_{MAP}),
\qquad \mathcal H=\nabla^2_\theta\Phi(\hat\theta_{MAP}).
$$

Because $p(\theta\mid\mathcal D)\propto e^{-\Phi(\theta)}$, the posterior is approximated by a Gaussian centered at the
MAP with the **inverse Hessian as covariance** {cite:p}`mackay1992practical`:

$$
\boxed{\ p(\theta\mid\mathcal D)\approx\mathcal N\big(\hat\theta_{MAP},\ \mathcal H^{-1}\big)\ }
$$

Predictive uncertainty follows by sampling $\theta$ from this Gaussian and solving the model, or by linearization,
$\mathbb V[f(t,\theta)]\approx\nabla_\theta f^\top\mathcal H^{-1}\nabla_\theta f$.

**Disadvantages.**

* **No measure of how far it is from the true posterior.** The approximation is built from the curvature at a single
  point. Skewed or multimodal posteriors are misrepresented: the Gaussian can be shifted and too narrow
  (Notebook 8.1, Part A), and nothing in the method signals it.
* **Hessians may be singular, ill-scaled and expensive.** Poorly informative data give near-zero eigenvalues and huge
  condition numbers (Notebook 8.1, Part B); storing and inverting $\mathcal H$ costs $\mathcal O(p^2)$ memory and
  $\mathcal O(p^3)$ work, impossible for large networks.
* **Physical bounds are ignored.** A Gaussian puts probability on negative rate constants.

*Can we instead choose a distribution and directly optimize how close it is to the true posterior?*

## 8.5 Variational inference

**Idea** {cite:p}`blei2017variational`. Approximate the true posterior $p(\theta\mid\mathcal D)$ by a simple density
$q(\theta\mid w)$ that is easy to sample, with **variational parameters** $w$. For a mean-field Gaussian,

$$
q(\theta\mid w)=\prod_{j=1}^{d}\mathcal N\big(\theta_j;\ \mu_j,\ \sigma_j^2\big),\qquad w=(\mu,\sigma)\ \ (\text{in practice } \sigma_j=e^{s_j}).
$$

We find the $w$ that makes $q$ as close as possible to the posterior, measured by the Kullback–Leibler (KL) divergence:

$$
w^\star\in\arg\min_w\ \mathrm{KL}\big(q(\theta\mid w)\,\|\,p(\theta\mid\mathcal D)\big)
=\arg\min_w\ \mathbb E_{q}\left[\log\frac{q(\theta\mid w)}{p(\theta\mid\mathcal D)}\right].
$$

**VI casts uncertainty quantification as optimization** — instead of a Hessian calculation.

### The KL divergence consists of three conflicting objectives

Using Bayes' theorem, $\log p(\theta\mid\mathcal D)=\log p(\mathcal D\mid\theta)+\log p(\theta)-\log p(\mathcal D)$, so

$$
\mathrm{KL}\big(q\,\|\,p(\theta\mid\mathcal D)\big)=
\underbrace{\mathbb E_q\big[-\log p(\mathcal D\mid\theta)\big]}_{\text{minimize error between model and data}}
+\underbrace{\mathbb E_q\big[-\log p(\theta)\big]}_{\text{minimize deviation from prior}}
-\underbrace{\mathbb H\big[q(\theta\mid w)\big]}_{\text{maximize entropy}}
+\log p(\mathcal D).
$$

The evidence $\log p(\mathcal D)$ is a constant: **the intractable integral drops out of the optimization**. The first
term pulls $q$ towards parameters that fit the data, the second towards the prior, and the entropy term
$\mathbb H[q]=-\mathbb E_q[\log q]$ keeps $q$ spread out instead of collapsing onto a point estimate. (Equivalently, VI
maximizes the evidence lower bound, $\mathrm{ELBO}=\log p(\mathcal D)-\mathrm{KL}$.)

### A common case where the objective simplifies

When the likelihood, the prior and $q$ are Gaussian, the entropy of $q$ is $\sum_j\log\sigma_j$ plus a constant, and
the expectation can be estimated with Monte Carlo samples obtained through the **reparameterization**
{cite:p}`kingma2014autoencoding`

$$
\theta=\mu+\sigma\odot\varepsilon,\qquad \varepsilon\sim\mathcal N(0,I),
$$

which makes the samples differentiable functions of $w$. Up to constants, the objective becomes

$$
\mathcal L(w)=\mathbb E_{\varepsilon}\left[\frac{1}{2\beta^2}\sum_{i=1}^{N}\big\|y_i-f(t_i,\mu+\sigma\odot\varepsilon)\big\|^2
+\frac{\|\mu+\sigma\odot\varepsilon\|^2}{2\alpha^2}\right]-\sum_{j=1}^d\log\sigma_j
\ \approx\ \frac1K\sum_{k=1}^{K}\big[\cdots\big]_{\varepsilon=\varepsilon^{(k)}}-\sum_j\log\sigma_j .
$$

The algorithm is then:

1. **Initialize** $w=(\mu,\sigma)$.
2. **Draw $K$ samples** $\varepsilon^{(k)}$ and form $\theta^{(k)}=\mu+\sigma\odot\varepsilon^{(k)}$.
3. **Evaluate the objective and its gradient** $\nabla_w\mathcal L$ — each sample requires one model (ODE) solve;
   gradients by automatic differentiation.
4. **Update** $w$ with a stochastic gradient method such as Adam {cite:p}`kingma2015adam`, and repeat from step 2
   with **fresh samples**.

VI thus becomes a **stochastic optimization problem** solvable with standard gradient-based methods. It needs only
gradients, with $2d$ variational parameters, and the $K$ sample evaluations are independent and can run in parallel.
Mean-field $q$ ignores correlations between parameters, and minimizing the reverse KL tends to give compact
approximations; richer families reduce these effects at a higher cost.

## 8.6 VI for physics-constrained ML (VI-PCML)

Compare two ways to learn the CO-oxidation dynamics from the same data {cite:p}`mukherjee2026pcml`:

* **Unconstrained ML** (e.g., a neural ODE): can fit the data but violates the physics; its uncertainty is often
  obtained from an ensemble of networks trained from different initializations.
* **Physics-constrained ML**: the mechanistic structure is kept and VI **learns the distributions of its parameters**.
  The forward pass — solving the site-balanced model — ensures exact physics conservation.

The VI-PCML workflow is the VI loop above with the PCML model as $f$: sample parameters → solve the physics-constrained
model → evaluate the objective → update $w$ → repeat. Because every sample goes through the physics, **every predictive
trajectory satisfies the constraints**: the uncertainty bands are physically consistent, the property needed to use
them for robust decisions and closed-loop experimental design. Physics also reduces what must be learned (a few rate
constants instead of many weights), which narrows the uncertainty.

Two caveats remain: constraints on the *parameters* (e.g., $k_j>0$) must also be respected — a Gaussian $q$ does not,
but a log-parameterization $k_j=e^{\theta_j}$ does; and if the embedded physics is wrong, the posterior can be
confidently wrong.

## 8.7 Notebooks

| Notebook | What it shows |
|---|---|
| [8.1 From the likelihood to the Laplace approximation](8_1_likelihood_to_laplace.ipynb) | Likelihood, MLE, Bayes and the evidence, MAP and Laplace; exact vs. Laplace posterior for $y=\theta^3x$; Hessian conditioning for the microkinetic model |
| [8.2 VI for physics-constrained microkinetic modeling (VI-PCML)](8_2_vi_pcml_microkinetics.ipynb) | Mean-field Gaussian VI with reparameterization and stochastic Adam with fresh samples; physically consistent posterior predictive bands |
| [8.3 Unconstrained NODE ensemble vs. VI-PCML](8_3_node_ensemble_vs_vi_pcml.ipynb) | Same data, two sources of uncertainty; calibration, extrapolation and site balance |

## Key takeaways

* MLE = least squares: a point estimate with no uncertainty and no prior. Bayes adds both, but the evidence integral
  makes it intractable.
* Laplace = Gaussian at the MAP with covariance $\mathcal H^{-1}$: cheap for few parameters, but local, unaware of its
  own error, and fragile when the Hessian is ill-conditioned.
* VI = optimize a distribution: data fit vs. prior vs. entropy, with the evidence dropping out; solved with
  reparameterized samples and stochastic gradients.
* VI-PCML learns parameter distributions through a physics-constrained forward model, so the uncertainty respects the
  physics.

## Exercises

1. Show that, for Gaussian noise with known $\beta$, $-\log p(\mathcal D\mid\theta)$ equals the least-squares objective
   plus a constant. What changes if $\beta$ is unknown?
2. Derive the Laplace approximation for a linear model $f=X\theta$ with a Gaussian prior. Why is it exact in this case?
3. Show that the entropy of $\mathcal N(\mu,\mathrm{diag}(\sigma^2))$ is $\sum_j\log\sigma_j+\tfrac d2\log(2\pi e)$.
4. Write the VI-PCML objective for the log-parameterization $k=\exp(\theta)$. Which terms change?

## Further reading

{cite:t}`blei2017variational` (VI review); {cite:t}`kingma2014autoencoding` (reparameterization);
{cite:t}`mackay1992practical` (Laplace approximation for neural networks); {cite:t}`zavala2025statistics` (statistics and
Bayesian estimation for chemical engineers); {cite:t}`mukherjee2026pcml` (UQ and closed-loop experimental design in
PCML); {cite:t}`yang2021bpinn` (Bayesian PINNs); {cite:t}`schmid2025assessment` (UQ in universal differential
equations); {cite:t}`zavala2026pcmlworkshop` (workshop notebooks on MLE, MAP, Laplace and VI).
