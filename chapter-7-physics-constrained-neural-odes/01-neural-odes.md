# From recurrent networks to neural ODEs

{% hint style="success" %}
**Learning objectives**

* Formulate neural ordinary differential equations (NODEs) and train them by differentiating through an integrator.
* Embed conservation laws in the *structure* of a NODE so that invariants hold for any parameters.
* Decide how much physics to embed, from a black-box vector field to a fully mechanistic model.
{% endhint %}

Chapter 4 used discrete-time recurrent networks. **Neural ODEs** ([Chen et al., 2018](../references.md)) instead learn a
continuous-time vector field,

$$
\frac{dx}{dt} = f_\theta(x,u),\qquad x(0)=x_0,
$$

and produce trajectories with an ODE solver. They handle irregular sampling naturally and connect directly to the
differential equations engineers already write. Training minimizes the misfit between simulated and measured states;
gradients are obtained either by differentiating through the solver steps (*discretize-then-optimize*, used in the
notebooks), by adjoint methods, or by the simultaneous (collocation) approach in which the discretized trajectory
becomes part of an NLP ([Lueg et al., 2025](../references.md)).
