# 7. Physics-constrained neural ODEs

:::{admonition} Learning objectives
:class: tip
* Formulate neural ordinary differential equations (NODEs) and train them by differentiating through an integrator.
* Embed conservation laws in the *structure* of a NODE so that invariants hold for any parameters.
* Decide how much physics to embed, from a black-box vector field to a fully mechanistic model.
:::

## 7.1 From recurrent networks to neural ODEs

Chapter 4 used discrete-time recurrent networks. **Neural ODEs** {cite:p}`chen2018neural` instead learn a
continuous-time vector field,

$$
\frac{dx}{dt} = f_\theta(x,u),\qquad x(0)=x_0,
$$

and produce trajectories with an ODE solver. They handle irregular sampling naturally and connect directly to the
differential equations engineers already write. Training minimizes the misfit between simulated and measured states;
gradients are obtained either by differentiating through the solver steps (*discretize-then-optimize*, used in the
notebooks), by adjoint methods, or by the simultaneous (collocation) approach in which the discretized trajectory
becomes part of an NLP {cite:p}`lueg2025simultaneous`.

## 7.2 Physics through structure

A black-box $f_\theta$ conserves nothing. But much of what we know about a reacting system is **structure**:

* **Stoichiometry.** With known stoichiometric matrix $S$ and reaction rates $r(x)$, $\dot x = S\,r(x)$. Every linear
  invariant $c^\top x$ with $c^\top S=0$ (atom balances, site balances, total mass) is conserved **for any rate
  function**. Letting an NN represent the unknown rates, $r=r_\theta(x)$, therefore gives a NODE that conserves exactly.
* **Irreversibility and positivity.** Writing $r_\theta=\mathrm{softplus}(\cdot)\ge0$ makes steps irreversible;
  multiplying each rate by the coverages (or concentrations) of its reactants keeps states nonnegative.
* **Discretization.** Explicit Runge–Kutta methods preserve linear invariants exactly, because every stage derivative
  lies in the range of $S$. The constraint therefore survives discretization.

This is a hard constraint by construction (Chapter 2) for dynamics. It is the idea behind physics-constrained NODEs in
which an NN is embedded in a mechanistic structure so that predictions respect conservation — for example, the
neural species mediator model of microbial communities of {cite:t}`thompson2026pcnode`, which builds on earlier
tailored recurrent networks for experimental design {cite:p}`thompson2023mirnn`.

:::{admonition} Physics-constrained NODEs vs. universal differential equations
:class: note
Universal differential equations {cite:p}`rackauckas2020universal` add an NN term to a known ODE. Whether such a model
conserves anything depends on how the NN enters. The emphasis here is on structures that make conservation
*guaranteed*, independent of the learned parameters.
:::

## 7.3 How much physics?

The models form a spectrum: black-box NODE → stoichiometry with learned rates → stoichiometry with reactant-gated rates
→ mass-action kinetics with unknown rate constants (a classical parameter-estimation problem). Moving right reduces
what must be learned and improves extrapolation, as long as the embedded structure is correct. Choosing the level is a
modeling decision that data can inform (e.g., by comparing fits and predictive performance), and it is one of the open
questions of PCML {cite:p}`mukherjee2026pcml`.

## 7.4 Notebook

| Notebook | What it shows |
|---|---|
| [7.1 Physics-constrained NODEs for CO oxidation](7_1_pc_node_co_oxidation.ipynb) | Unconstrained NODE vs. two PC-NODEs on surface kinetics; extrapolation in time and to a new initial state; exact site balance |

## Key takeaways

* NODEs learn vector fields; structure such as $\dot x=S\,r(x)$ makes conservation exact for any learned rates.
* Explicit Runge–Kutta integration preserves linear invariants, so the guarantee holds after discretization.
* More correct structure means better generalization from limited data.

## Exercises

1. Show that $\mathbf 1^\top S=0$ implies $\frac{d}{dt}\sum_i x_i = 0$ for any rate vector $r$.
2. Prove that one step of explicit RK4 preserves $c^\top x$ when $c^\top f(x)=0$ for all $x$.
3. Write a PC-NODE for the Van de Vusse reactor with dilution, $\dot C = D(C_f - C) + S\,r_\theta(C)$. Which linear
   combination of states is conserved, and how does it relate to the holdup constraint of Notebook 4.2?

## Further reading

{cite:t}`chen2018neural` (neural ODEs); {cite:t}`thompson2026pcnode` (physics-constrained NODEs);
{cite:t}`rackauckas2020universal` (universal differential equations); {cite:t}`lueg2025simultaneous` (simultaneous
training of neural DAEs).
