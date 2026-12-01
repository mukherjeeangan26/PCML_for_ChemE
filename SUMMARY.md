# Table of contents

* [Physics-Constrained Machine Learning for Chemical Engineers](README.md)
* [How to use this book](how-to-use.md)
* [Nomenclature: math and code](nomenclature.md)

## Chapter 1: Why PCML?

* [Two ways to build a model, and why neither is enough](chapter-1-why-pcml/01-two-ways-to-build-a-model.md)
* [What goes wrong with a purely data-driven model](chapter-1-why-pcml/02-what-goes-wrong.md)
* [The PCML problem](chapter-1-why-pcml/03-the-pcml-problem.md)
* [A map of PCML](chapter-1-why-pcml/04-a-map-of-pcml.md)
* [What PCML buys you](chapter-1-why-pcml/05-what-pcml-buys-you.md)
* [Which physics? A progression](chapter-1-why-pcml/06-which-physics.md)
* [Open questions](chapter-1-why-pcml/07-open-questions.md)
* [Summary, exercises and further reading](chapter-1-why-pcml/08-summary.md)

## Chapter 2: Soft vs. Hard Constraints

* [Inverse and forward problems](chapter-2-soft-vs-hard-constraints/01-inverse-and-forward-problems.md)
* [Soft constraints: penalizing violations](chapter-2-soft-vs-hard-constraints/02-soft-constraints.md)
* [Hard constraints](chapter-2-soft-vs-hard-constraints/03-hard-constraints.md)
* [Example 2.1: Soft vs. hard constraints for a membrane separator](chapter-2-soft-vs-hard-constraints/04-example-membrane-separator.md)
* [Summary, exercises and further reading](chapter-2-soft-vs-hard-constraints/05-summary.md)

## Chapter 3: Projection-Based Hard Constraints

* [The idea: project onto the physically feasible set](chapter-3-projection-methods/01-projection-onto-the-feasible-set.md)
* [Linear equality constraints: a closed-form layer](chapter-3-projection-methods/02-linear-equality-constraints.md)
* [Example 3.1: A linear projection layer for atom balances](chapter-3-projection-methods/03-example-linear-projection-layer.md)
* [Nonlinear constraints: iterative projection layers](chapter-3-projection-methods/04-nonlinear-constraints.md)
* [Example 3.2: Nonlinear projection for a reaction equilibrium](chapter-3-projection-methods/05-example-nonlinear-projection.md)
* [The simultaneous approach](chapter-3-projection-methods/06-the-simultaneous-approach.md)
* [Example 3.3: Simultaneous training with Pyomo and Ipopt](chapter-3-projection-methods/07-example-simultaneous-projection.md)
* [Summary, exercises and further reading](chapter-3-projection-methods/08-summary.md)

## Chapter 4: Mass-Constrained Neural Networks

* [Mass balances from boundary measurements](chapter-4-mass-constrained-nns/01-mass-balances.md)
* [Architecture](chapter-4-mass-constrained-nns/02-architecture.md)
* [Training (inverse) problem](chapter-4-mass-constrained-nns/03-training-problem.md)
* [Noisy and biased data](chapter-4-mass-constrained-nns/04-noisy-and-biased-data.md)
* [Forward problem](chapter-4-mass-constrained-nns/05-forward-problem.md)
* [Example 4.1: Steady-state MCNN for the Van de Vusse reactor](chapter-4-mass-constrained-nns/06-example-steady-state-mcnn.md)
* [Dynamic MCNNs](chapter-4-mass-constrained-nns/07-dynamic-mcnns.md)
* [Example 4.2: Dynamic MCNN with holdup information](chapter-4-mass-constrained-nns/08-example-dynamic-mcnn.md)
* [Summary, exercises and further reading](chapter-4-mass-constrained-nns/09-summary.md)

## Chapter 5: Energy-Constrained Neural Networks

* [What is different about energy?](chapter-5-energy-constrained-nns/01-what-is-different-about-energy.md)
* [Energy balances in measured variables](chapter-5-energy-constrained-nns/02-energy-balances.md)
* [Noise, error models and dynamics](chapter-5-energy-constrained-nns/03-noise-and-dynamics.md)
* [Example 5.1: ECNN for lumped and distributed heat exchangers](chapter-5-energy-constrained-nns/04-example-ecnn-heat-exchanger.md)
* [Example 5.2: MECNN for a non-isothermal reactor](chapter-5-energy-constrained-nns/05-example-mecnn-reactor.md)
* [Summary, exercises and further reading](chapter-5-energy-constrained-nns/06-summary.md)

## Chapter 6: Thermodynamics-Constrained Neural Networks

* [Why thermodynamics?](chapter-6-thermodynamics-constrained-nns/01-why-thermodynamics.md)
* [Constraints](chapter-6-thermodynamics-constrained-nns/02-constraints.md)
* [Which thermodynamic model? Selection as part of training](chapter-6-thermodynamics-constrained-nns/03-thermodynamic-model-selection.md)
* [Interconnected systems](chapter-6-thermodynamics-constrained-nns/04-interconnected-systems.md)
* [Example 6.1: METCNN for a cooler–flash system](chapter-6-thermodynamics-constrained-nns/05-example-metcnn-cooler-flash.md)
* [Summary, exercises and further reading](chapter-6-thermodynamics-constrained-nns/06-summary.md)

## Chapter 7: Physics-Constrained Neural ODEs

* [From recurrent networks to neural ODEs](chapter-7-physics-constrained-neural-odes/01-neural-odes.md)
* [Physics through structure](chapter-7-physics-constrained-neural-odes/02-physics-through-structure.md)
* [How much physics?](chapter-7-physics-constrained-neural-odes/03-how-much-physics.md)
* [Example 7.1: Physics-constrained neural ODEs for CO oxidation](chapter-7-physics-constrained-neural-odes/04-example-co-oxidation.md)
* [Summary, exercises and further reading](chapter-7-physics-constrained-neural-odes/05-summary.md)

## Chapter 8: Uncertainty Quantification in PCML

* [Parameter estimation: model plus measurement noise](chapter-8-uncertainty-quantification/01-parameter-estimation-and-likelihood.md)
* [Maximum likelihood estimation (MLE)](chapter-8-uncertainty-quantification/02-maximum-likelihood-estimation.md)
* [Bayesian estimation](chapter-8-uncertainty-quantification/03-bayesian-estimation.md)
* [The MAP estimate and the Laplace approximation](chapter-8-uncertainty-quantification/04-map-and-laplace-approximation.md)
* [Variational inference](chapter-8-uncertainty-quantification/05-variational-inference.md)
* [Example 8.2: Variational inference for a microkinetic model (VI-PCML)](chapter-8-uncertainty-quantification/06-example-vi-pcml.md)
* [VI for physics-constrained ML (VI-PCML)](chapter-8-uncertainty-quantification/07-vi-for-pcml.md)
* [Example 8.3: Unconstrained neural ODE ensemble vs. VI-PCML](chapter-8-uncertainty-quantification/08-example-node-ensemble-vs-vi-pcml.md)
* [Summary, exercises and further reading](chapter-8-uncertainty-quantification/09-summary.md)

## Back matter

* [References](references.md)
