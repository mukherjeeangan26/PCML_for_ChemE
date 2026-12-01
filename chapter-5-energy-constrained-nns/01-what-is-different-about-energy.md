# What is different about energy?

{% hint style="success" %}
**Learning objectives**

* Write steady-state energy (enthalpy) balances in terms of measured variables and property models.
* Handle the nonlinearity of energy constraints, heat generation by reaction and energy conversion.
* Build lumped and distributed energy-constrained models and combine mass and energy constraints (MECNN).
{% endhint %}

[Mukherjee and Bhattacharyya (2024a)](../references.md) extended MCNNs to conserve mass **and** energy. Three features make energy harder than mass:

* **Nonlinearity.** Enthalpy depends nonlinearly on temperature (and composition and pressure). Even a linear $$c_p(T)$$
  gives a quadratic $$h(T)$$; steam enthalpies come from property formulations such as IAPWS.
* **Several modes of energy transfer.** Heat exchange with utilities, heat generated or consumed by reaction, and
  conversion of other forms of energy (e.g., electrical heating) must all appear in the balance, written with
  measurable quantities.
* **Distributed systems.** A lumped balance constrains only the boundaries; to constrain internal profiles, one balance
  per control volume is needed, which requires local measurements.

The training and forward problems are those of Chapter 4 with additional constraints $$h_E(u,y)=0$$:

$$
\min_{y_{MECNN},\,\theta}\ \sum_k\Vert y_{tar}(k)-y_{MECNN}(k)\Vert ^2_{R^{-1}}+\sum_k\Vert y_{MECNN}(k)-y_{NN}(k)\Vert ^2_{R^{-1}}
\quad\text{s.t.}\quad y_{NN}=g(u,\theta),\ \ h_M(u,y_{MECNN})=0,\ \ h_E(u,y_{MECNN})=0 .
$$
