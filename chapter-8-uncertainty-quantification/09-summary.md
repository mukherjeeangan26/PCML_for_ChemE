# Summary, exercises and further reading

## Key takeaways

* MLE = least squares: a point estimate with no uncertainty and no prior. Bayes adds both, but the evidence integral
  makes it intractable.
* Laplace = Gaussian at the MAP with covariance $$\mathcal H^{-1}$$: cheap for few parameters, but local, unaware of its
  own error, and fragile when the Hessian is ill-conditioned.
* VI = optimize a distribution: data fit vs. prior vs. entropy, with the evidence dropping out; solved with
  reparameterized samples and stochastic gradients.
* VI-PCML learns parameter distributions through a physics-constrained forward model, so the uncertainty respects the
  physics.

## Exercises

1. Show that, for Gaussian noise with known $$\beta$$, $$-\log p(\mathcal D\mid\theta)$$ equals the least-squares objective
   plus a constant. What changes if $$\beta$$ is unknown?
2. Derive the Laplace approximation for a linear model $$f=X\theta$$ with a Gaussian prior. Why is it exact in this case?
3. Show that the entropy of $$\mathcal N(\mu,\mathrm{diag}(\sigma^2))$$ is $$\sum_j\log\sigma_j+\tfrac d2\log(2\pi e)$$.
4. Write the VI-PCML objective for the log-parameterization $$k=\exp(\theta)$$. Which terms change?

## Further reading

[Blei et al. (2017)](../references.md) (VI review); [Kingma and Welling (2014)](../references.md) (reparameterization);
[MacKay (1992)](../references.md) (Laplace approximation for neural networks); [Zavala (2025)](../references.md) (statistics and
Bayesian estimation for chemical engineers); [Mukherjee and Zavala (2026)](../references.md) (UQ and closed-loop experimental design in
PCML); [Yang et al. (2021)](../references.md) (Bayesian PINNs); [Schmid et al. (2025)](../references.md) (UQ in universal differential
equations); [Zavala and Mukherjee (2026)](../references.md) (workshop notebooks on MLE, MAP, Laplace and VI).
