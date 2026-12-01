# VI for physics-constrained ML (VI-PCML)

Compare two ways to learn the CO-oxidation dynamics from the same data ([Mukherjee and Zavala, 2026](../references.md)):

* **Unconstrained ML** (e.g., a neural ODE): can fit the data but violates the physics; its uncertainty is often
  obtained from an ensemble of networks trained from different initializations.
* **Physics-constrained ML**: the mechanistic structure is kept and VI **learns the distributions of its parameters**.
  The forward pass — solving the site-balanced model — ensures exact physics conservation.

The VI-PCML workflow is the VI loop above with the PCML model as $$f$$: sample parameters → solve the physics-constrained
model → evaluate the objective → update $$w$$ → repeat. Because every sample goes through the physics, **every predictive
trajectory satisfies the constraints**: the uncertainty bands are physically consistent, the property needed to use
them for robust decisions and closed-loop experimental design. Physics also reduces what must be learned (a few rate
constants instead of many weights), which narrows the uncertainty.

Two caveats remain: constraints on the *parameters* (e.g., $$k_j>0$$) must also be respected — a Gaussian $$q$$ does not,
but a log-parameterization $$k_j=e^{\theta_j}$$ does; and if the embedded physics is wrong, the posterior can be
confidently wrong.
