# 1. Why PCML?

:::{admonition} Learning objectives
:class: tip
After this chapter you should be able to
* explain why purely data-driven models are risky for chemical-engineering decisions, even when they fit the data well;
* state the PCML learning problem and identify its machine-learning and physics components;
* distinguish soft-constrained, hard-constrained and hybrid PCML, and place the rest of the book in this landscape.
:::

## 1.1 Two ways to build a model, and why neither is enough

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

## 1.2 What goes wrong with a purely data-driven model

Consider a model that predicts the outlet flows of a separator from its operating conditions. Even if it fits the
training data within the noise:

1. **Conservation fails at new inputs.** A small error in each predicted flow means mass is created or destroyed. A
   penalty on violations evaluated at the training points does not fix this elsewhere (Chapter 2).
2. **Derived quantities become unreliable.** Purities, yields and selectivities are ratios of predicted flows; errors
   that are small in each flow can be large in the ratio.
3. **Optimizers exploit the errors.** An optimizer or a controller that uses the model will happily move towards
   regions where the model "creates" product.
4. **Uncertainty bands are physically impossible.** If the model is probabilistic, its samples violate the physics too —
   a problem when uncertainty guides the next experiment (Chapter 8).

Physics-constrained machine learning (PCML) addresses these problems by building the physical knowledge we *are*
confident about — conservation laws, thermodynamic relations, stoichiometry — into the model, and learning only what we
do not know from data.

## 1.3 The PCML problem

Following {cite:t}`mukherjee2026pcml`, write a PCML model as an ML component followed by a physics component,

$$
z = \phi_{ML}(u;\theta_{ML}), \qquad \hat y = \phi_P(u, z;\theta_P),
$$

where $u$ are inputs, $z$ are intermediate outputs produced by the ML model and $\hat y$ are the final predictions after
the physics component has acted on them. Compactly, $\hat y=\phi_P(u,\phi_{ML}(u;\theta_{ML});\theta_P)=\phi(u;\theta)$.

Two loss functions appear throughout the book. The **data-fidelity loss** measures the misfit to the $N$ observations,

$$
L_d(\theta) = \sum_{k=1}^{N}\big(y_k-\hat y_k(\theta)\big)^\top W\big(y_k-\hat y_k(\theta)\big),
$$

and the **physics loss** measures how much the predictions violate known equations $h(u,y)=0$,

$$
L_p(\theta) = \sum_{k\in\mathcal C} \big\|h\big(u_k,\hat y_k(\theta)\big)\big\|^2 ,
$$

evaluated on some set of points $\mathcal C$.

## 1.4 A map of PCML

```{figure} ../../figures/taxonomy.svg
:width: 100%
:name: fig-taxonomy

Families of PCML. This book focuses on hard-constrained methods.
```

**Soft-constrained PCML** adds the physics loss as a penalty, $\min_\theta\ \lambda_dL_d(\theta)+\lambda_pL_p(\theta)$.
Physics-informed neural networks (PINNs) {cite:p}`raissi2019physics,karniadakis2021physics` are the best-known example.
The approach is flexible and works with standard training algorithms, but the physics is only *approximately*
satisfied, only where it is evaluated, and the balance between $\lambda_d$ and $\lambda_p$ makes training
delicate {cite:p}`wang2022ntk,krishnapriyan2021failure`.

**Hard-constrained PCML** requires the predictions to satisfy the physics exactly:

$$
\min_{\theta}\ L_d(\theta)\quad\text{s.t.}\quad z=\phi_{ML}(u;\theta_{ML}),\quad \hat y=\phi_P(u,z;\theta_P),
$$

where $\phi_P$ enforces $h(u,\hat y)=0$. Two paradigms solve this problem {cite:p}`mukherjee2026pcml`:
**sequential projection**, which appends a (non-trainable) projection layer to the NN and trains with gradient methods
{cite:p}`beucler2021enforcing,chen2024kkthpinn,lastrucci2025enforce,iftakher2026kkthardnet`, and **simultaneous
projection**, which solves training and constraint satisfaction as one nonlinear program
{cite:p}`mukherjee2024mcnn,mukherjee2024mecnn,mukherjee2025metcnn,lueg2025simultaneous`. Chapter 3 explains both.

**Hybrid (gray-box) models** couple a partial mechanistic model with ML components in series, parallel or
bi-directional arrangements {cite:p}`psichogios1992hybrid,bradley2022perspectives`. They are a large topic of their own
and are not covered here.

## 1.5 What PCML buys you

1. **Data efficiency.** Every exact constraint removes a direction the data would otherwise have to determine. With
   four outputs and two balances, the NN only has to learn two things (Chapter 2).
2. **Physical consistency in prediction.** Hard constraints hold for every input, not just at the training data —
   essential when the model is used for optimization and control.
3. **Robustness to noisy, biased data.** Constraints act like data reconciliation {cite:p}`narasimhan1999data`:
   inconsistent measurements are corrected towards the physically feasible set, and some systematic sensor errors
   become identifiable (Chapter 4).
4. **Physically consistent uncertainty.** When the physics is part of the forward model, every sample drawn from a
   posterior distribution satisfies it (Chapter 8).

## 1.6 Which physics? A progression

The chapters follow the kinds of knowledge a chemical engineer can typically trust, in order of increasing difficulty:

| Physics | Typical form | Needs | Chapter |
|---|---|---|---|
| Mass (atom/element) balances | linear in outputs: $E\,y=E\,C_f(u)$ | molecular formulas, boundary measurements | 4 |
| Energy (enthalpy) balances | nonlinear: $h(T)$, reaction heats, phase changes | property models, utility measurements | 5 |
| Thermodynamic equilibrium | strongly nonlinear: $y_iP=\gamma_ix_iP_i^{sat}(T)$ | a thermodynamic model (or candidates) | 6 |
| Dynamic structure | $\dot x = S\,r(x)$, invariants | stoichiometry, holdup information | 4, 7 |

Notice that none of these require kinetic or transport models: they are relations among **measured** variables that
hold regardless of the unknown mechanisms. That is what makes them good candidates for hard constraints.

## 1.7 Open questions

PCML is an active research area {cite:p}`mukherjee2026pcml`. Questions to keep in mind while reading:

* Which constraints matter most, and how much physics is enough for a given dataset?
* How do we treat constraints when the measurements are biased, or when the physics itself is uncertain?
* How do sequential and simultaneous methods scale to large datasets, deep networks and stiff, multiscale models?
* How do we quantify uncertainty in a way that respects the physics, and use it to design experiments?

## Key takeaways

* Chemical-engineering data are scarce, noisy and violate physics; purely data-driven models inherit these flaws and
  amplify them in prediction.
* PCML embeds trusted physics into ML models. Soft constraints penalize violations; hard constraints eliminate them.
* This book develops hard-constrained PCML for mass, energy and thermodynamics, then for dynamics and uncertainty.

## Further reading

A broad review of physics-informed ML is {cite:t}`karniadakis2021physics`; a perspective on PCML in chemical
engineering, including the taxonomy used here, is {cite:t}`mukherjee2026pcml`; the integration of first-principles and
data-driven modeling is reviewed by {cite:t}`bradley2022perspectives`.
