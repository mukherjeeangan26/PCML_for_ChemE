# 5. Energy-constrained neural networks (ECNN and MECNN)

:::{admonition} Learning objectives
:class: tip
* Write steady-state energy (enthalpy) balances in terms of measured variables and property models.
* Handle the nonlinearity of energy constraints, heat generation by reaction and energy conversion.
* Build lumped and distributed energy-constrained models and combine mass and energy constraints (MECNN).
:::

## 5.1 What is different about energy?

{cite:t}`mukherjee2024mecnn` extended MCNNs to conserve mass **and** energy. Three features make energy harder than mass:

* **Nonlinearity.** Enthalpy depends nonlinearly on temperature (and composition and pressure). Even a linear $c_p(T)$
  gives a quadratic $h(T)$; steam enthalpies come from property formulations such as IAPWS.
* **Several modes of energy transfer.** Heat exchange with utilities, heat generated or consumed by reaction, and
  conversion of other forms of energy (e.g., electrical heating) must all appear in the balance, written with
  measurable quantities.
* **Distributed systems.** A lumped balance constrains only the boundaries; to constrain internal profiles, one balance
  per control volume is needed, which requires local measurements.

The training and forward problems are those of Chapter 4 with additional constraints $h_E(u,y)=0$:

$$
\min_{y_{MECNN},\,\theta}\ \sum_k\|y_{tar}(k)-y_{MECNN}(k)\|^2_{R^{-1}}+\sum_k\|y_{MECNN}(k)-y_{NN}(k)\|^2_{R^{-1}}
\quad\text{s.t.}\quad y_{NN}=g(u,\theta),\ \ h_M(u,y_{MECNN})=0,\ \ h_E(u,y_{MECNN})=0 .
$$

## 5.2 Energy balances in measured variables

**Adiabatic heat exchanger (superheater/reheater).** With hot stream $h$ and cold stream $c$ and no losses,

$$
m_h\big[h_h(T_{h,in})-h_h(T_{h,out})\big] = m_c\big[h_c(T_{c,out})-h_c(T_{c,in})\big].
$$

Mass is trivially conserved, so this model is an energy-constrained NN (ECNN). For a distributed model the same balance
is imposed on every control volume between measurement locations.

**Non-isothermal reactor with a cooling jacket.** Adding the reactor and jacket balances eliminates the unmeasured
heat transfer term. The heat released by reaction involves unknown rates, but with species enthalpies of formation
$h_i$ (consistent with the reaction enthalpies, $\Delta H_j=\sum_i\nu_{ij}h_i$) and the steady-state species balances it
can be written with the outlet composition:

$$
F\rho c_p(T_0-T) + F\sum_i h_i\,(C_{i,f}-C_i) = F_j\rho_jc_{p,j}\,(T_j-T_{j0}).
$$

The balance holds for any kinetics. Together with the atom balances it gives the MECNN constraints.

**Electrically heated reactor.** When electrical energy is converted to heat, the measured heat input (e.g., heater
power per element) appears as an input term in each control-volume balance {cite:p}`mukherjee2024mecnn`.

## 5.3 Noise, error models and dynamics

All tools of Chapter 4 carry over: noise characterizations, linear and quadratic error models compared by AICc, and
dynamic models with hybrid parallel or series static–dynamic networks. Energy holdup is rarely measurable in
distributed units, so dynamic MECNNs usually impose the energy balance at steady-state zones; with holdup information
(e.g., a lumped reactor with known heat capacity) it can be imposed at every time step.

## 5.4 Notebooks

| Notebook | What it shows |
|---|---|
| [5.1 ECNN for lumped and distributed heat exchangers](5_1_ecnn_heat_exchanger.ipynb) | Quadratic enthalpy constraints; overall vs. per-section balances with local thermocouples; biased sensor |
| [5.2 MECNN for a non-isothermal reactor](5_2_mecnn_nonisothermal_cstr.ipynb) | Jacketed Van de Vusse CSTR; heat of reaction through outlet composition; MCNN vs. MECNN |

## Key takeaways

* Energy constraints are nonlinear but are handled by the same simultaneous algorithm.
* The heat of reaction can be expressed through compositions and enthalpies of formation, so no kinetic model is
  needed.
* Mass conservation does not imply energy conservation; the constraints must be imposed together.

## Exercises

1. Write the energy constraints for a two-section electrically heated tubular reactor with measured heater powers
   $q_1,q_2$ and intermediate temperature and composition measurements.
2. Show that the sum of the per-section balances of a distributed exchanger equals the overall balance. Does imposing
   the overall balance imply the section balances?
3. Which measurements would you need to impose the jacketed-reactor energy balance during transients?

## Further reading

{cite:t}`mukherjee2024mecnn` (superheater/reheater, non-isothermal Van de Vusse CSTR, electrically heated tubular
reactor); {cite:t}`lastrucci2025picard` (sequential projection for nonlinear enthalpy balances). Original codes:
[Steady_Dynamic_ECNN](https://github.com/mukherjeeangan26/Steady_Dynamic_ECNN).
