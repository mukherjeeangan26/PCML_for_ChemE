# Nonlinear constraints: iterative projection layers

Energy balances and phase equilibria are nonlinear in the outputs and there is no closed form. Linearizing
$$h$$ at the current iterate $$y_k$$ and applying the linear projection gives a Newton-type (Gauss–Newton/SQP) iteration

$$
y_{k+1} = z - W^{-1}J_k^\top\big(J_kW^{-1}J_k^\top\big)^{-1}\big[h(u,y_k)+J_k(z-y_k)\big],\qquad J_k=\frac{\partial h}{\partial y}(u,y_k),
$$

starting from $$y_0=z$$. Each step is a small linear KKT solve; Jacobians come from automatic differentiation.
For training, a fixed number of steps is unrolled (or the converged layer is differentiated with the implicit-function
theorem); at prediction time one iterates to a tolerance.

Recent architectures develop this idea in different directions:

* **ENFORCE** ([Lastrucci and Schweidtmann, 2025](../references.md)) uses local neural projections with an *adaptive depth* that adds steps
  until a tolerance is met, for constraints nonlinear in both inputs and outputs.
* **Picard-KKT-hPINN** ([Lastrucci et al., 2025](../references.md)) enforces nonlinear enthalpy balances through successive (Picard)
  approximations of linear KKT projections.
* **KKT-Hardnet** ([Iftakher et al., 2026](../references.md)) solves the full KKT system of the distance-minimization problem with
  Newton's method, handling nonlinear equalities **and inequalities**, using a log-exponential reformulation.
* **HardNet** ([Min and Azizan, 2024](../references.md)) gives closed-form enforcement layers for input-dependent affine constraints,
  including inequalities, while preserving universal approximation.
* Differentiable optimization layers ([Amos and Kolter, 2017](../references.md)) and DC3 ([Donti et al., 2021](../references.md)) are general tools from the
  ML literature for embedding optimization problems inside networks.

Limitations of sequential projection: the projection runs in every forward and backward pass; convergence is local, so
early in training (when $$z$$ is far from feasible) iterations may fail; and stiff or non-smooth constraints (phase
transitions, VLE near critical points) can require many steps ([Mukherjee and Zavala, 2026](../references.md)).
