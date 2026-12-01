# Mass balances from boundary measurements

{% hint style="success" %}
**Learning objectives**

* Write elemental (atom) balances in terms of measured inputs and outputs, and check their independence.
* Formulate and solve the MCNN training (inverse) and forward problems.
* Model noisy and biased measurements, including parametric error models selected with AICc.
* Extend MCNNs to dynamic data with and without holdup information.
{% endhint %}

Mass-constrained neural networks were introduced by [Mukherjee and Bhattacharyya (2024b)](../references.md) to satisfy mass conservation
**exactly** even when the training data violate it. The constraints are written with the variables the model sees —
inputs and outputs at the boundaries of the unit — and molecular formulas, without kinetics. For a reactor with
species $$i$$, elements $$e$$ and $$n_{e,i}$$ atoms of $$e$$ in $$i$$, at steady state

$$
\sum_i n_{e,i}\,F_{in}\,C_{i,f} \;=\; \sum_i n_{e,i}\,F_{out}\,C_i \qquad\text{for every element } e .
$$

With equal volumetric flows this is $$E\,y = E\,C_f(u)$$, with the element–species matrix $$E$$: a set of **linear**
equality constraints whose right-hand side depends on the inputs. If the outlet flow differs from the inlet flow, it
becomes an additional output and the constraint becomes bilinear.

Two practical points:

* **Redundancy.** Element balances are often linearly dependent (in the Van de Vusse system, the H balance is a
  combination of the C and O balances). Keep an independent subset, otherwise the constraint Jacobian is singular.
* **Units.** NNs are trained on scaled variables, but the balances must be written in physical units.
