# Linear equality constraints: a closed-form layer

For $$h(u,y)=A\,y-b(u)$$ (atom balances are of this form, Chapter 4), the Lagrangian
$$\tfrac12(y-z)^\top W(y-z)+\lambda^\top(Ay-b)$$ gives the KKT conditions

$$
W(\hat y - z) + A^\top\lambda = 0,\qquad A\hat y = b(u),
$$

a linear system whose solution is

$$
\boxed{\ \hat y = z - W^{-1}A^\top\big(AW^{-1}A^\top\big)^{-1}\big(Az-b(u)\big)\ }
$$

Properties worth remembering:

* **Cheap and exact.** The matrix $$W^{-1}A^\top(AW^{-1}A^\top)^{-1}$$ is computed once; the layer is a matrix–vector
  product with no trainable parameters, and it is differentiable.
* **Idempotent.** Projecting a feasible point returns it unchanged.
* **Non-expansive.** For any feasible $$y^\star$$ (in particular, the truth), $$\Vert \mathcal P(z)-y^\star\Vert _W\le\Vert z-y^\star\Vert _W$$:
  projecting never makes the prediction worse in the projection metric.
* **Rank matters.** $$AW^{-1}A^\top$$ must be invertible: remove redundant constraints first (e.g., dependent atom
  balances).

This construction underlies the orthogonal-projection approaches of [Beucler et al. (2021)](../references.md) and the KKT-hPINN of
[Chen et al. (2024)](../references.md), who derived the projection layers from the KKT conditions and demonstrated them on
chemical-process surrogates.
