# Physics through structure

A black-box $$f_\theta$$ conserves nothing. But much of what we know about a reacting system is **structure**:

* **Stoichiometry.** With known stoichiometric matrix $$S$$ and reaction rates $$r(x)$$, $$\dot x = S\,r(x)$$. Every linear
  invariant $$c^\top x$$ with $$c^\top S=0$$ (atom balances, site balances, total mass) is conserved **for any rate
  function**. Letting an NN represent the unknown rates, $$r=r_\theta(x)$$, therefore gives a NODE that conserves exactly.
* **Irreversibility and positivity.** Writing $$r_\theta=\mathrm{softplus}(\cdot)\ge0$$ makes steps irreversible;
  multiplying each rate by the coverages (or concentrations) of its reactants keeps states nonnegative.
* **Discretization.** Explicit Runge–Kutta methods preserve linear invariants exactly, because every stage derivative
  lies in the range of $$S$$. The constraint therefore survives discretization.

This is a hard constraint by construction (Chapter 2) for dynamics. It is the idea behind physics-constrained NODEs in
which an NN is embedded in a mechanistic structure so that predictions respect conservation — for example, the
neural species mediator model of microbial communities of [Thompson et al. (2026)](../references.md), which builds on earlier
tailored recurrent networks for experimental design ([Thompson et al., 2023](../references.md)).

{% hint style="info" %}
**Physics-constrained NODEs vs. universal differential equations**

Universal differential equations ([Rackauckas et al., 2020](../references.md)) add an NN term to a known ODE. Whether such a model
conserves anything depends on how the NN enters. The emphasis here is on structures that make conservation
*guaranteed*, independent of the learned parameters.
{% endhint %}
