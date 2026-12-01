# 6. Thermodynamics-constrained neural networks (METCNN)

:::{admonition} Learning objectives
:class: tip
* Explain why mass and energy balances are not enough when phases change.
* Write compositional and vapor–liquid equilibrium (VLE) constraints and enthalpy models with departure functions.
* Model interconnected units as one block when intermediate streams are not measured.
* Select a thermodynamic model among candidates as part of training.
:::

## 6.1 Why thermodynamics?

{cite:t}`mukherjee2025metcnn` extended MCNNs and MECNNs with thermodynamic constraints. Consider a flash drum: the
component and energy balances can be satisfied by infinitely many pairs of liquid and vapor compositions. Only the
phase-equilibrium relations select the physically meaningful one. Without them, a constrained model conserves mass and
energy but predicts phases that could never coexist.

## 6.2 Constraints

For outputs that include phase flows $V,L$, compositions $x_i,y_i$ and temperature $T$:

* **Compositions:** $\sum_i x_i = 1$, $\sum_i y_i = 1$ (additional mass constraints).
* **Phase equilibrium:** $y_i = K_i(T,P,x,y)\,x_i$, e.g. modified Raoult's law
  $y_iP=\gamma_i(x,T)\,x_i\,P_i^{sat}(T)$, or K-values from an equation of state.
* **Enthalpy with non-ideality:** $h = h^{ig} + h^{ex}$, where departure functions $h^{ex}$ come from an equation of
  state (e.g., Peng–Robinson or virial) and depend on temperature, pressure and composition.

The training problem of Chapter 5 gains the constraints $h_T(u,y)=0$. These relations are strongly nonlinear (vapor
pressures are exponential in $1/T$) — a setting where the simultaneous approach with an interior-point solver is
particularly useful.

## 6.3 Which thermodynamic model? Selection as part of training

A data-driven modeler may not know which thermodynamic model describes the system. The METCNN training problem
includes the choice among $K$ user-supplied candidates as a disjunction,

$$
h_T^{(1)}(u,y)=0\ \ \vee\ \ h_T^{(2)}(u,y)=0\ \ \vee\ \cdots\ \vee\ \ h_T^{(K)}(u,y)=0,
$$

i.e., an outer integer decision. The selected model is the one with the best fit to the training data (minimum bias).
With few candidates, enumeration is the simplest solution; with the same number of parameters this agrees with AICc.
If the correct model is known, only that model is imposed.

## 6.4 Interconnected systems

Thermodynamic relations need local variables (temperature, pressure, phase compositions) that may not be measured at
every unit. In the acetic-anhydride process of {cite:t}`mukherjee2025metcnn`, the stream between a partial condenser
and a flash drum cannot be characterized, so the **cooler and flash are modeled together** as one block, with
constraints written at its boundaries. Units with adequate measurements (e.g., the reactor) can be modeled
separately, with enthalpy constraints that include departure functions.

## 6.5 Notebook

| Notebook | What it shows |
|---|---|
| [6.1 METCNN for a cooler–flash system](6_1_metcnn_cooler_flash.ipynb) | Methanol–water partial condenser + flash: mass, energy and VLE constraints; MECNN vs. METCNN; selection among ideal and Margules activity models |

## Key takeaways

* With phase change, mass and energy constraints leave compositions undetermined; VLE constraints fix them.
* Hard constraints are only as good as the physics: a wrong thermodynamic model biases the predictions. Selecting
  among candidates with the training data mitigates this.
* Grouping units allows constraints to be written where measurements exist.

## Exercises

1. Count degrees of freedom for a binary flash with outputs $V,L,x_1,x_2,y_1,y_2,T,Q$ and inputs $F,z_1,T_{in}$,
   coolant flow, at fixed $P$. How many directions must the NN learn with and without VLE constraints?
2. Write the VLE constraints with K-values from the Peng–Robinson equation of state in residual form suitable for
   Ipopt (avoid divisions by small numbers).
3. How would you handle a single-phase operating point in a flash where $V=0$?

## Further reading

{cite:t}`mukherjee2025metcnn` (METCNN; PFR with enthalpy models and HX–flash system with VLE models);
{cite:t}`iftakher2026kkthardnet` (nonlinear and inequality constraints in projection layers); standard thermodynamics
texts for departure functions and activity-coefficient models.
