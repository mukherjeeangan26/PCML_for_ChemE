# 4. Mass-constrained neural networks (MCNN)

:::{admonition} Learning objectives
:class: tip
* Write elemental (atom) balances in terms of measured inputs and outputs, and check their independence.
* Formulate and solve the MCNN training (inverse) and forward problems.
* Model noisy and biased measurements, including parametric error models selected with AICc.
* Extend MCNNs to dynamic data with and without holdup information.
:::

## 4.1 Mass balances from boundary measurements

Mass-constrained neural networks were introduced by {cite:t}`mukherjee2024mcnn` to satisfy mass conservation
**exactly** even when the training data violate it. The constraints are written with the variables the model sees —
inputs and outputs at the boundaries of the unit — and molecular formulas, without kinetics. For a reactor with
species $i$, elements $e$ and $n_{e,i}$ atoms of $e$ in $i$, at steady state

$$
\sum_i n_{e,i}\,F_{in}\,C_{i,f} \;=\; \sum_i n_{e,i}\,F_{out}\,C_i \qquad\text{for every element } e .
$$

With equal volumetric flows this is $E\,y = E\,C_f(u)$, with the element–species matrix $E$: a set of **linear**
equality constraints whose right-hand side depends on the inputs. If the outlet flow differs from the inlet flow, it
becomes an additional output and the constraint becomes bilinear.

Two practical points:

* **Redundancy.** Element balances are often linearly dependent (in the Van de Vusse system, the H balance is a
  combination of the C and O balances). Keep an independent subset, otherwise the constraint Jacobian is singular.
* **Units.** NNs are trained on scaled variables, but the balances must be written in physical units.

## 4.2 Architecture

```{figure} ../../figures/mcnn_architecture.svg
:width: 100%
:name: fig-mcnn

Block-oriented architecture of MCNN, MECNN and METCNN models: a neural network followed by a data-reconciliation block
that enforces the physics.
```

The MCNN is a neural network followed by a **data-reconciliation (DR) block** — steady-state (SDR) or dynamic (DDR) —
whose outputs $y_{MCNN}$ satisfy the balances. The DR block supplies the degrees of freedom needed to satisfy the
equality constraints; it is itself an optimization problem, so the MCNN has no closed form in general. If the
constraints can be solved explicitly, any closed-form transformation can replace it (Chapters 2–3).

## 4.3 Training (inverse) problem

NN parameters and reconciled outputs are estimated **simultaneously** (eq. 6 of {cite:t}`mukherjee2024mcnn`):

$$
\begin{aligned}
\min_{y_{MCNN},\,\theta}\ &\sum_k \big(y_{tar}(k)-y_{MCNN}(k)\big)^\top R^{-1}\big(y_{tar}(k)-y_{MCNN}(k)\big)
+ \sum_k \big(y_{MCNN}(k)-y_{NN}(k)\big)^\top R^{-1}\big(y_{MCNN}(k)-y_{NN}(k)\big)\\
\text{s.t.}\ & y_{NN}(k) = g\big(u(k),\theta\big),\qquad \textstyle\sum_i n_{e,i}\,C_{i,f}(k) = \sum_i n_{e,i}\,y_{MCNN,i}(k)\quad\forall e,k .
\end{aligned}
$$

$R^{-1}$ weights the residuals by measurement uncertainty. A practical recipe used in the original codes is to train
the unconstrained NN first and use it to initialize the constrained problem.

## 4.4 Noisy and biased data

The MCNN papers evaluate three noise characterizations:

1. **No noise**, $y_{tar}=y_{true}$ (simulated data). Even then, an unconstrained NN violates the balances unless it
   matches the data perfectly.
2. **Constant (time-invariant) bias with Gaussian noise**, $y_{tar}=y_{true}+\zeta+\eta(0,\sigma^2)$. The training
   problem converges to a **minimum-bias** solution given the constraints, the NN structure and the data.
3. **Random (time-varying) bias with Gaussian noise**, $y_{tar}=y_{true}+\zeta(k)+\eta(0,\sigma^2)$. The problem
   becomes unidentifiable without more structure, so a parametric **error (noise) model** is added, e.g. linear,
   $y^*_i(k)=a_i\,y_{MCNN,i}(k)$, and the data are fitted by $y^*$ while the physics is imposed on $y_{MCNN}$:

$$
\min_{y_{MCNN},\theta,a}\ \sum_k \|y_{tar}(k)-y^*(k)\|^2_{R^{-1}} + \sum_k\|y_{MCNN}(k)-y_{NN}(k)\|^2_{R^{-1}}
\quad\text{s.t.}\quad y^*(k)=a\odot y_{MCNN}(k),\ \text{NN},\ \text{balances}.
$$

Candidate error models (linear, quadratic, …) are compared with the corrected Akaike information criterion
{cite:p}`burnham2002model,mukherjee2024mecnn`,

$$
\mathrm{AICc} = -2\ln L(\hat\theta) + 2p + \frac{2p(p+1)}{n-p-1},
$$

with $p$ parameters and $n$ measurements. The number of independent balances limits how many error-model parameters
the data can identify — Notebook 4.1 shows this explicitly.

## 4.5 Forward problem

The trained NN alone does not conserve mass at new inputs. The DR block is therefore kept for prediction:

$$
\min_{y_{MCNN}}\ \big(y_{NN}^{opt}(k)-y_{MCNN}(k)\big)^\top R^{-1}\big(y_{NN}^{opt}(k)-y_{MCNN}(k)\big)
\quad\text{s.t.}\quad \text{balances},\quad y_{NN}^{opt}(k)=g\big(u(k),\theta^{opt}\big).
$$

For linear balances this is the closed-form projection of Chapter 3.

## 4.6 Dynamic MCNNs

For dynamic data the key question is whether the **holdup** (accumulation) can be measured.

* **Holdup not available** (typical for distributed units): balances can only be imposed during steady-state periods.
  *Approach 1* partitions the record into steady-state zones (e.g., where the deviation from the zone mean stays within
  ±0.5%), trains an MCNN on those zones, and trains a parallel nonlinear dynamic network (NARX-type RNN) on the
  residuals between the data and the MCNN outputs. *Approach 2* trains a hybrid **series** static–dynamic network
  (NLS–NLD or NLD–NLS) on the whole record with the balances imposed at the steady-state zones.
* **Holdup available** (e.g., a CSTR with known volume): the balance becomes a dynamic constraint
  $\frac{dn_e}{dt}=\sum_i n_{e,i}F_{in}C_{i,f}-\sum_in_{e,i}F_{out}C_i$ and can be imposed at every time step through a DDR
  block.

The NARX network with one output delay is $y_{NN}(t+1)=\phi\big(u(t+1),y(t);\theta\big)$; the hybrid series and
parallel static–dynamic networks and their sequential training algorithms are described in
{cite:t}`mukherjee2023hybrid`.

## 4.7 Notebooks

| Notebook | What it shows |
|---|---|
| [4.1 Steady-state MCNN](4_1_steady_state_mcnn.ipynb) | Van de Vusse CSTR: atom balances and their rank, training and forward problems with Ipopt, constant bias, gain errors with a linear noise model and AICc selection |
| [4.2 Dynamic MCNN with holdup](4_2_dynamic_mcnn.ipynb) | An exact sampled-data element balance that needs no kinetics; recurrent network fed with reconciled states; long simulations that conserve mass at every step |

## Key takeaways

* Atom balances in boundary variables are linear, kinetics-free hard constraints — the most widely available physics.
* MCNN = NN + data reconciliation, trained simultaneously and kept in prediction.
* Constraints make some sensor errors identifiable; error models and AICc turn this into a systematic procedure.
* With holdup information, conservation holds at every time step of a dynamic simulation.

## Exercises

1. Write the element–species matrix for methane combustion with CO formation (CH$_4$, O$_2$, CO, CO$_2$, H$_2$O, N$_2$).
   How many independent balances are there, and how many outputs can an MCNN learn freely?
2. Derive the MCNN constraints for a membrane with an unmeasured permeate flow.
3. Explain why time-varying bias makes the training problem unidentifiable without an error model.

## Further reading

{cite:t}`mukherjee2024mcnn` (MCNN, Van de Vusse reactor and post-combustion CO$_2$ capture);
{cite:t}`mukherjee2023hybrid` (hybrid static–dynamic networks);
{cite:t}`mukherjee2025mchgrbnn` (mass-constrained hybrid Gaussian radial basis networks);
{cite:t}`adeyemo2025sparse` (sparse mass-constrained dynamic models with a Bayesian approach). Original codes:
[Steady_Dynamic_MCNN](https://github.com/mukherjeeangan26/Steady_Dynamic_MCNN).
