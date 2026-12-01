# 2. Soft vs. hard constraints

:::{admonition} Learning objectives
:class: tip
* Formulate soft-constrained (penalty) and hard-constrained learning problems for algebraic constraints.
* Explain why a penalty does not guarantee physics in the *forward problem* (prediction at new inputs).
* Build the simplest hard-constrained model: predict a subset of outputs and complete the rest with the physics.
:::

## 2.1 Inverse and forward problems

Two problems are solved with every data-driven model. The **inverse problem** (training) estimates parameters $\theta$
from data. The **forward problem** (simulation, validation, prediction) evaluates the trained model at new inputs.
Physics matters in both: a model can satisfy a balance on the training data and violate it everywhere else.

## 2.2 Soft constraints: penalizing violations

Given equality constraints $h(u,y)=0$ that the true system satisfies, the soft-constrained (PINN-style) problem is

$$
\min_\theta\ L_d(\theta) + \lambda_p\, L_p(\theta),\qquad
L_p(\theta)=\frac{1}{|\mathcal C|}\sum_{k\in\mathcal C}\big\|h\big(u_k,\hat y_k(\theta)\big)\big\|^2_{S^{-1}} .
$$

For PDEs, PINNs evaluate the residual of the differential equation at collocation points in space and time using
automatic differentiation {cite:p}`raissi2019physics`. For the algebraic balances of this book, the residual is simply
evaluated at a set of inputs $\mathcal C$, which may contain the training inputs and additional inputs where no
measurements exist.

Three properties follow directly from the formulation:

* **No guarantee.** The minimizer balances data misfit against physics violation; unless $\lambda_p\to\infty$, the
  physics is satisfied only approximately.
* **Local effect.** The penalty only constrains the model where it is evaluated; between and beyond those points the NN
  is free.
* **Tuning and conditioning.** The two terms can have very different scales and curvatures; large $\lambda_p$ makes the
  problem stiff and slows training {cite:p}`wang2022ntk,krishnapriyan2021failure`. Bayesian variants such as B-PINNs
  {cite:p}`yang2021bpinn` add uncertainty but keep the same soft nature.

These are not reasons to avoid PINNs — they are powerful for solving PDEs and inverse problems — but they matter when
the constraints are conservation laws that *must* hold.

## 2.3 Hard constraints

The hard-constrained problem requires every prediction to satisfy the physics:

$$
\min_\theta\ L_d(\theta)\quad\text{s.t.}\quad h\big(u,\hat y(u;\theta)\big)=0\ \ \text{for all inputs } u .
$$

The constraint must hold for *all* inputs, not only the training data. The simplest way to achieve this is
**constraint by construction** (also called *predict-and-complete*): if $m$ independent equations can be solved
explicitly for $m$ outputs, the NN predicts only the remaining outputs and the equations compute the rest.

For a membrane with feed $F$ and solute fraction $c_f$, the balances $F_p+F_r=F$ and $S_p+S_r=Fc_f$ are completed by
letting the NN predict the recovery $R=F_p/F$ and the solute split $s=S_p/(Fc_f)$:

$$
\hat F_p = R\,F,\quad \hat F_r = F-\hat F_p,\quad \hat S_p = s\,F\,c_f,\quad \hat S_r = Fc_f-\hat S_p .
$$

The balances now hold identically, for any weights and any input. The NN also has fewer outputs to learn, which
improves data efficiency.

Constraint by construction works when the constraints are simple enough to solve by hand. When they are not —
several coupled balances, nonlinear enthalpy relations, phase equilibrium — we need a general mechanism: projection
(Chapter 3).

## 2.4 Notebook

| Notebook | What it shows |
|---|---|
| [2.1 Soft vs. hard constraints for a membrane separator](2_1_soft_vs_hard_membrane.ipynb) | Unconstrained NN, penalty-based NN (with and without collocation points, sweep of $\lambda_p$) and hard-constrained NN on 12 noisy experiments |

## Key takeaways

* Soft constraints regularize, but give no guarantee in the forward problem and require tuning $\lambda_p$.
* Hard constraints hold for every input; the simplest version eliminates outputs using the physics.
* Fewer free outputs means fewer things to learn from scarce data.

## Exercises

1. For the membrane, which other pair of outputs could the NN predict so that the balances complete the rest? Are all
   choices equally good when one flow is very small?
2. Write the soft and hard formulations for a mixer with two inlets and one outlet, where the outlet flow and
   composition are the outputs.
3. Explain why a PINN trained with $L_p=0$ at all training points can still violate the balance at a new input.

## Further reading

PINNs: {cite:t}`raissi2019physics`, {cite:t}`karniadakis2021physics`, {cite:t}`cuomo2022scientific`; training
pathologies: {cite:t}`wang2022ntk`, {cite:t}`krishnapriyan2021failure`; physics-constrained surrogates without labeled
data: {cite:t}`zhu2019physics`. The membrane example follows the PCML workshop {cite:p}`zavala2026pcmlworkshop`.
