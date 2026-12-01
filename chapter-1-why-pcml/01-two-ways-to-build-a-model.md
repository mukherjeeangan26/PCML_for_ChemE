# Two ways to build a model, and why neither is enough

{% hint style="success" %}
**Learning objectives**

After this chapter you should be able to
* explain why purely data-driven models are risky for chemical-engineering decisions, even when they fit the data well;
* state the PCML learning problem and identify its machine-learning and physics components;
* distinguish soft-constrained, hard-constrained and hybrid PCML, and place the rest of the book in this landscape.
{% endhint %}

Chemical engineers have always built **first-principles models**: conservation of mass, energy and momentum, plus
constitutive relations for kinetics, transport and thermodynamics. Such models extrapolate well and are interpretable,
but they take time and expertise to build, may be expensive to simulate, and are hard to write when mechanisms are
poorly understood — a new catalyst, a complex solvent, a biological system.

**Data-driven models**, neural networks (NNs) in particular, are easy to build, fast to evaluate and flexible. But
they learn *whatever* reproduces the data. Nothing in a standard NN says that atoms are conserved, that energy cannot
be created, or that the liquid and vapor leaving a flash drum are in equilibrium.

Chemical-engineering data make the problem worse:

* **Data are scarce.** Each experiment or plant test costs time and money; tens of points are common, millions are not.
  The "big data" regime in which deep learning shines is the exception.
* **Data are noisy and biased.** Sensors drift, analyzers have gain errors, and many quantities are computed from other
  measurements. Measured data therefore usually **violate** the balances that the true process obeys.
* **Models are used outside the data.** A model is built to optimize, control or design, i.e., to be queried at
  conditions that were never measured.
