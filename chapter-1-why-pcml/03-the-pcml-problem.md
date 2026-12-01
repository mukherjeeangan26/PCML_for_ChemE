# The PCML problem

Following [Mukherjee and Zavala (2026)](../references.md), write a PCML model as an ML component followed by a physics component,

$$
z = \phi_{ML}(u;\theta_{ML}), \qquad \hat y = \phi_P(u, z;\theta_P),
$$

where $$u$$ are inputs, $$z$$ are intermediate outputs produced by the ML model and $$\hat y$$ are the final predictions after
the physics component has acted on them. Compactly, $$\hat y=\phi_P(u,\phi_{ML}(u;\theta_{ML});\theta_P)=\phi(u;\theta)$$.

Two loss functions appear throughout the book. The **data-fidelity loss** measures the misfit to the $$N$$ observations,

$$
L_d(\theta) = \sum_{k=1}^{N}\big(y_k-\hat y_k(\theta)\big)^\top W\big(y_k-\hat y_k(\theta)\big),
$$

and the **physics loss** measures how much the predictions violate known equations $$h(u,y)=0$$,

$$
L_p(\theta) = \sum_{k\in\mathcal C} \big\Vert h\big(u_k,\hat y_k(\theta)\big)\big\Vert ^2 ,
$$

evaluated on some set of points $$\mathcal C$$.
