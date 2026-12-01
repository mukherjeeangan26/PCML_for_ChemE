# 3. Projection-based hard-constrained PCML

:::{admonition} Learning objectives
:class: tip
* Derive the projection of an NN prediction onto linear equality constraints from the KKT conditions.
* Extend the projection to nonlinear constraints with Newton-type iterations, and know the main architectures that do so.
* Formulate the simultaneous (all-at-once) training problem and compare it with sequential projection.
:::

## 3.1 The idea: project onto the physically feasible set

Let $z=\mathrm{NN}(u;\theta)$ be the raw prediction and $\mathcal F(u)=\{y: h(u,y)=0\}$ the set of outputs that satisfy
the physics at input $u$. A **projection** returns the feasible point closest to $z$:

$$
\mathcal P_u(z) = \arg\min_{y}\ \tfrac12\,(y-z)^\top W\,(y-z)\quad\text{s.t.}\quad h(u,y)=0 .
$$

Chemical engineers know this problem as **data reconciliation** {cite:p}`narasimhan1999data`: adjust measurements as
little as possible, weighted by their reliability, so that they satisfy the balances. Here it is applied to the NN
output. The weight $W$ is usually the inverse noise covariance, $W=\Sigma^{-1}$: outputs we trust less absorb more of
the correction.

```{figure} ../../figures/seq_vs_sim.svg
:width: 100%
:name: fig-seq-sim

Sequential and simultaneous projection.
```

## 3.2 Linear equality constraints: a closed-form layer

For $h(u,y)=A\,y-b(u)$ (atom balances are of this form, Chapter 4), the Lagrangian
$\tfrac12(y-z)^\top W(y-z)+\lambda^\top(Ay-b)$ gives the KKT conditions

$$
W(\hat y - z) + A^\top\lambda = 0,\qquad A\hat y = b(u),
$$

a linear system whose solution is

$$
\boxed{\ \hat y = z - W^{-1}A^\top\big(AW^{-1}A^\top\big)^{-1}\big(Az-b(u)\big)\ }
$$

Properties worth remembering:

* **Cheap and exact.** The matrix $W^{-1}A^\top(AW^{-1}A^\top)^{-1}$ is computed once; the layer is a matrix–vector
  product with no trainable parameters, and it is differentiable.
* **Idempotent.** Projecting a feasible point returns it unchanged.
* **Non-expansive.** For any feasible $y^\star$ (in particular, the truth), $\|\mathcal P(z)-y^\star\|_W\le\|z-y^\star\|_W$:
  projecting never makes the prediction worse in the projection metric.
* **Rank matters.** $AW^{-1}A^\top$ must be invertible: remove redundant constraints first (e.g., dependent atom
  balances).

This construction underlies the orthogonal-projection approaches of {cite:t}`beucler2021enforcing` and the KKT-hPINN of
{cite:t}`chen2024kkthpinn`, who derived the projection layers from the KKT conditions and demonstrated them on
chemical-process surrogates.

## 3.3 Nonlinear constraints: iterative projection layers

Energy balances and phase equilibria are nonlinear in the outputs and there is no closed form. Linearizing
$h$ at the current iterate $y_k$ and applying the linear projection gives a Newton-type (Gauss–Newton/SQP) iteration

$$
y_{k+1} = z - W^{-1}J_k^\top\big(J_kW^{-1}J_k^\top\big)^{-1}\big[h(u,y_k)+J_k(z-y_k)\big],\qquad J_k=\frac{\partial h}{\partial y}(u,y_k),
$$

starting from $y_0=z$. Each step is a small linear KKT solve; Jacobians come from automatic differentiation.
For training, a fixed number of steps is unrolled (or the converged layer is differentiated with the implicit-function
theorem); at prediction time one iterates to a tolerance.

Recent architectures develop this idea in different directions:

* **ENFORCE** {cite:p}`lastrucci2025enforce` uses local neural projections with an *adaptive depth* that adds steps
  until a tolerance is met, for constraints nonlinear in both inputs and outputs.
* **Picard-KKT-hPINN** {cite:p}`lastrucci2025picard` enforces nonlinear enthalpy balances through successive (Picard)
  approximations of linear KKT projections.
* **KKT-Hardnet** {cite:p}`iftakher2026kkthardnet` solves the full KKT system of the distance-minimization problem with
  Newton's method, handling nonlinear equalities **and inequalities**, using a log-exponential reformulation.
* **HardNet** {cite:p}`min2024hardnet` gives closed-form enforcement layers for input-dependent affine constraints,
  including inequalities, while preserving universal approximation.
* Differentiable optimization layers {cite:p}`amos2017optnet` and DC3 {cite:p}`donti2021dc3` are general tools from the
  ML literature for embedding optimization problems inside networks.

Limitations of sequential projection: the projection runs in every forward and backward pass; convergence is local, so
early in training (when $z$ is far from feasible) iterations may fail; and stiff or non-smooth constraints (phase
transitions, VLE near critical points) can require many steps {cite:p}`mukherjee2026pcml`.

## 3.4 The simultaneous approach

Instead of nesting the projection inside a gradient method, the simultaneous approach writes the NN, the reconciled
outputs and the physics as **one nonlinear program** {cite:p}`mukherjee2024mcnn,mukherjee2024mecnn,mukherjee2025metcnn`:

$$
\begin{aligned}
\min_{\theta,\ \hat y_k,\ z_k}\quad & \sum_{k}\|y_k-\hat y_k\|^2_{R^{-1}} + \sum_{k}\|\hat y_k - z_k\|^2_{R^{-1}}\\
\text{s.t.}\quad & z_k = \mathrm{NN}(u_k;\theta),\qquad h(u_k,\hat y_k)=0,\qquad k=1,\dots,N .
\end{aligned}
$$

The first term fits the data with physically feasible outputs; the second keeps the NN close to them, so the NN itself
learns physically meaningful predictions. The problem is solved with an interior-point solver such as Ipopt
{cite:p}`wachter2006ipopt`, modeled in an algebraic modeling language such as Pyomo {cite:p}`hart2017pyomo`. The
**forward problem** is the projection $\mathcal P_u(\mathrm{NN}(u;\theta^\star))$ at each new input, so the guarantee
holds in prediction as well.

The same dichotomy exists in dynamic optimization, where *sequential* (shooting) and *simultaneous* (collocation)
approaches have complementary strengths {cite:p}`biegler2007overview`; neural differential-algebraic systems can be
trained simultaneously in the same spirit {cite:p}`lueg2025simultaneous`.

| | Sequential projection | Simultaneous projection |
|---|---|---|
| Algorithm | first-order (Adam/SGD) through a projection layer | second-order NLP (interior point) |
| Convergence | slow, may be unstable early | fast (superlinear) near a solution |
| Constraints | equalities natural; inequalities need care | equalities, inequalities and bounds natively |
| Model structures | ML → physics | any coupling, including hybrid structures |
| Scales with | many data points, deep networks | small–medium networks; NLP grows with data, NN weights create dense blocks |

Scalability of the simultaneous approach can be improved with structure-exploiting linear algebra, e.g., Schur
decomposition across data blocks {cite:p}`zavala2008interior`.

## 3.5 Notebooks

All three notebooks use the same system — an equilibrium steam–methane reformer — so the methods can be compared
directly.

| Notebook | What it shows |
|---|---|
| [3.1 Linear projection layer](3_1_linear_projection_layer.ipynb) | KKT projection for atom balances; post-hoc vs. end-to-end projection; non-expansiveness |
| [3.2 Nonlinear projection](3_2_nonlinear_projection.ipynb) | Newton-type projection for the water–gas-shift equilibrium; adaptive depth; training through unrolled steps |
| [3.3 Simultaneous projection with Ipopt](3_3_simultaneous_projection_ipopt.ipynb) | The all-at-once NLP in Pyomo; training and forward problems |

## Key takeaways

* Projection = data reconciliation of the NN output. For linear constraints it is a closed-form, exact layer.
* Nonlinear constraints require iterations; modern architectures (ENFORCE, Picard-KKT-hPINN, KKT-Hardnet, HardNet)
  differ in how they iterate, differentiate and treat inequalities.
* The simultaneous approach trades scalability in data for robustness and generality in constraints; both approaches
  keep the projection in the forward problem.

## Exercises

1. Show that the linear projection matrix $\Pi=I-W^{-1}A^\top(AW^{-1}A^\top)^{-1}A$ satisfies $\Pi^2=\Pi$ and $A\Pi=0$.
2. Prove the non-expansiveness inequality for $W=I$ using the Pythagorean theorem.
3. For the nonlinear iteration, show that if $h$ is linear the iteration converges in one step.
4. In the simultaneous problem, what happens if the second term of the objective is removed?

## Further reading

The perspective of {cite:t}`mukherjee2026pcml` compares sequential and simultaneous approaches. The original
references for the projection layers are listed above; for the simultaneous approach see
{cite:t}`mukherjee2024mcnn` and {cite:t}`lueg2025simultaneous`.
