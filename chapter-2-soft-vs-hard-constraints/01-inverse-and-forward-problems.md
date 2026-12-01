# Inverse and forward problems

{% hint style="success" %}
**Learning objectives**

* Formulate soft-constrained (penalty) and hard-constrained learning problems for algebraic constraints.
* Explain why a penalty does not guarantee physics in the *forward problem* (prediction at new inputs).
* Build the simplest hard-constrained model: predict a subset of outputs and complete the rest with the physics.
{% endhint %}

Two problems are solved with every data-driven model. The **inverse problem** (training) estimates parameters $$\theta$$
from data. The **forward problem** (simulation, validation, prediction) evaluates the trained model at new inputs.
Physics matters in both: a model can satisfy a balance on the training data and violate it everywhere else.
