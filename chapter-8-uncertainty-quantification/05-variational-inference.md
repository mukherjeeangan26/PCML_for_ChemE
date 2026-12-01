# Variational inference

**Idea** ([Blei et al., 2017](../references.md)). Approximate the true posterior $$p(\theta\mid\mathcal D)$$ by a simple density
$$q(\theta\mid w)$$ that is easy to sample, with **variational parameters** $$w$$. For a mean-field Gaussian,

$$
q(\theta\mid w)=\prod_{j=1}^{d}\mathcal N\big(\theta_j;\ \mu_j,\ \sigma_j^2\big),\qquad w=(\mu,\sigma)\ \ (\text{in practice } \sigma_j=e^{s_j}).
$$

We find the $$w$$ that makes $$q$$ as close as possible to the posterior, measured by the Kullback–Leibler (KL) divergence:

$$
w^\star\in\arg\min_w\ \mathrm{KL}\big(q(\theta\mid w)\,\Vert \,p(\theta\mid\mathcal D)\big)
=\arg\min_w\ \mathbb E_{q}\left[\log\frac{q(\theta\mid w)}{p(\theta\mid\mathcal D)}\right].
$$

**VI casts uncertainty quantification as optimization** — instead of a Hessian calculation.

### The KL divergence consists of three conflicting objectives

Using Bayes' theorem, $$\log p(\theta\mid\mathcal D)=\log p(\mathcal D\mid\theta)+\log p(\theta)-\log p(\mathcal D)$$, so

$$
\mathrm{KL}\big(q\,\Vert \,p(\theta\mid\mathcal D)\big)=
\underbrace{\mathbb E_q\big[-\log p(\mathcal D\mid\theta)\big]}_{\text{minimize error between model and data}}
+\underbrace{\mathbb E_q\big[-\log p(\theta)\big]}_{\text{minimize deviation from prior}}
-\underbrace{\mathbb H\big[q(\theta\mid w)\big]}_{\text{maximize entropy}}
+\log p(\mathcal D).
$$

The evidence $$\log p(\mathcal D)$$ is a constant: **the intractable integral drops out of the optimization**. The first
term pulls $$q$$ towards parameters that fit the data, the second towards the prior, and the entropy term
$$\mathbb H[q]=-\mathbb E_q[\log q]$$ keeps $$q$$ spread out instead of collapsing onto a point estimate. (Equivalently, VI
maximizes the evidence lower bound, $$\mathrm{ELBO}=\log p(\mathcal D)-\mathrm{KL}$$.)

### A common case where the objective simplifies

When the likelihood, the prior and $$q$$ are Gaussian, the entropy of $$q$$ is $$\sum_j\log\sigma_j$$ plus a constant, and
the expectation can be estimated with Monte Carlo samples obtained through the **reparameterization**
([Kingma and Welling, 2014](../references.md))

$$
\theta=\mu+\sigma\odot\varepsilon,\qquad \varepsilon\sim\mathcal N(0,I),
$$

which makes the samples differentiable functions of $$w$$. Up to constants, the objective becomes

$$
\mathcal L(w)=\mathbb E_{\varepsilon}\left[\frac{1}{2\beta^2}\sum_{i=1}^{N}\big\Vert y_i-f(t_i,\mu+\sigma\odot\varepsilon)\big\Vert ^2
+\frac{\Vert \mu+\sigma\odot\varepsilon\Vert ^2}{2\alpha^2}\right]-\sum_{j=1}^d\log\sigma_j
\ \approx\ \frac1K\sum_{k=1}^{K}\big[\cdots\big]_{\varepsilon=\varepsilon^{(k)}}-\sum_j\log\sigma_j .
$$

The algorithm is then:

1. **Initialize** $$w=(\mu,\sigma)$$.
2. **Draw $$K$$ samples** $$\varepsilon^{(k)}$$ and form $$\theta^{(k)}=\mu+\sigma\odot\varepsilon^{(k)}$$.
3. **Evaluate the objective and its gradient** $$\nabla_w\mathcal L$$ — each sample requires one model (ODE) solve;
   gradients by automatic differentiation.
4. **Update** $$w$$ with a stochastic gradient method such as Adam ([Kingma and Ba, 2015](../references.md)), and repeat from step 2
   with **fresh samples**.

VI thus becomes a **stochastic optimization problem** solvable with standard gradient-based methods. It needs only
gradients, with $$2d$$ variational parameters, and the $$K$$ sample evaluations are independent and can run in parallel.
Mean-field $$q$$ ignores correlations between parameters, and minimizing the reverse KL tends to give compact
approximations; richer families reduce these effects at a higher cost.
