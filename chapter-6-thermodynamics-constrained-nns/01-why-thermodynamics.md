# Why thermodynamics?

{% hint style="success" %}
**Learning objectives**

* Explain why mass and energy balances are not enough when phases change.
* Write compositional and vapor–liquid equilibrium (VLE) constraints and enthalpy models with departure functions.
* Model interconnected units as one block when intermediate streams are not measured.
* Select a thermodynamic model among candidates as part of training.
{% endhint %}

[Mukherjee and Bhattacharyya (2025)](../references.md) extended MCNNs and MECNNs with thermodynamic constraints. Consider a flash drum: the
component and energy balances can be satisfied by infinitely many pairs of liquid and vapor compositions. Only the
phase-equilibrium relations select the physically meaningful one. Without them, a constrained model conserves mass and
energy but predicts phases that could never coexist.
