# Soft constraints: penalizing violations

Given equality constraints $$h(u,y)=0$$ that the true system satisfies, the soft-constrained (PINN-style) problem is

$$
\min_\theta\ L_d(\theta) + \lambda_p\, L_p(\theta),\qquad
L_p(\theta)=\frac{1}{|\mathcal C|}\sum_{k\in\mathcal C}\big\Vert h\big(u_k,\hat y_k(\theta)\big)\big\Vert ^2_{S^{-1}} .
$$

For PDEs, PINNs evaluate the residual of the differential equation at collocation points in space and time using
automatic differentiation ([Raissi et al., 2019](../references.md)). For the algebraic balances of this book, the residual is simply
evaluated at a set of inputs $$\mathcal C$$, which may contain the training inputs and additional inputs where no
measurements exist.

Three properties follow directly from the formulation:

* **No guarantee.** The minimizer balances data misfit against physics violation; unless $$\lambda_p\to\infty$$, the
  physics is satisfied only approximately.
* **Local effect.** The penalty only constrains the model where it is evaluated; between and beyond those points the NN
  is free.
* **Tuning and conditioning.** The two terms can have very different scales and curvatures; large $$\lambda_p$$ makes the
  problem stiff and slows training ([Wang et al., 2022](../references.md); [Krishnapriyan et al., 2021](../references.md)). Bayesian variants such as B-PINNs
  ([Yang et al., 2021](../references.md)) add uncertainty but keep the same soft nature.

These are not reasons to avoid PINNs — they are powerful for solving PDEs and inverse problems — but they matter when
the constraints are conservation laws that *must* hold.
