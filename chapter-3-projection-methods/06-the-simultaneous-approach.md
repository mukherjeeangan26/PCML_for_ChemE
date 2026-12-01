# The simultaneous approach

Instead of nesting the projection inside a gradient method, the simultaneous approach writes the NN, the reconciled
outputs and the physics as **one nonlinear program** ([Mukherjee and Bhattacharyya, 2024b](../references.md); [Mukherjee and Bhattacharyya, 2024a](../references.md); [Mukherjee and Bhattacharyya, 2025](../references.md)):

$$
\begin{aligned}
\min_{\theta,\ \hat y_k,\ z_k}\quad & \sum_{k}\Vert y_k-\hat y_k\Vert ^2_{R^{-1}} + \sum_{k}\Vert \hat y_k - z_k\Vert ^2_{R^{-1}}\\
\text{s.t.}\quad & z_k = \mathrm{NN}(u_k;\theta),\qquad h(u_k,\hat y_k)=0,\qquad k=1,\dots,N .
\end{aligned}
$$

The first term fits the data with physically feasible outputs; the second keeps the NN close to them, so the NN itself
learns physically meaningful predictions. The problem is solved with an interior-point solver such as Ipopt
([Wächter and Biegler, 2006](../references.md)), modeled in an algebraic modeling language such as Pyomo ([Hart et al., 2017](../references.md)). The
**forward problem** is the projection $$\mathcal P_u(\mathrm{NN}(u;\theta^\star))$$ at each new input, so the guarantee
holds in prediction as well.

The same dichotomy exists in dynamic optimization, where *sequential* (shooting) and *simultaneous* (collocation)
approaches have complementary strengths ([Biegler, 2007](../references.md)); neural differential-algebraic systems can be
trained simultaneously in the same spirit ([Lueg et al., 2025](../references.md)).

| | Sequential projection | Simultaneous projection |
|---|---|---|
| Algorithm | first-order (Adam/SGD) through a projection layer | second-order NLP (interior point) |
| Convergence | slow, may be unstable early | fast (superlinear) near a solution |
| Constraints | equalities natural; inequalities need care | equalities, inequalities and bounds natively |
| Model structures | ML → physics | any coupling, including hybrid structures |
| Scales with | many data points, deep networks | small–medium networks; NLP grows with data, NN weights create dense blocks |

Scalability of the simultaneous approach can be improved with structure-exploiting linear algebra, e.g., Schur
decomposition across data blocks ([Zavala et al., 2008](../references.md)).
