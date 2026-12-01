# A map of PCML

<figure><img src="../figures/taxonomy.svg" alt="Families of PCML. This book focuses on hard-constrained methods."><figcaption><p>Families of PCML. This book focuses on hard-constrained methods.</p></figcaption></figure>

**Soft-constrained PCML** adds the physics loss as a penalty, $$\min_\theta\ \lambda_dL_d(\theta)+\lambda_pL_p(\theta)$$.
Physics-informed neural networks (PINNs) ([Raissi et al., 2019](../references.md); [Karniadakis et al., 2021](../references.md)) are the best-known example.
The approach is flexible and works with standard training algorithms, but the physics is only *approximately*
satisfied, only where it is evaluated, and the balance between $$\lambda_d$$ and $$\lambda_p$$ makes training
delicate ([Wang et al., 2022](../references.md); [Krishnapriyan et al., 2021](../references.md)).

**Hard-constrained PCML** requires the predictions to satisfy the physics exactly:

$$
\min_{\theta}\ L_d(\theta)\quad\text{s.t.}\quad z=\phi_{ML}(u;\theta_{ML}),\quad \hat y=\phi_P(u,z;\theta_P),
$$

where $$\phi_P$$ enforces $$h(u,\hat y)=0$$. Two paradigms solve this problem ([Mukherjee and Zavala, 2026](../references.md)):
**sequential projection**, which appends a (non-trainable) projection layer to the NN and trains with gradient methods
([Beucler et al., 2021](../references.md); [Chen et al., 2024](../references.md); [Lastrucci and Schweidtmann, 2025](../references.md); [Iftakher et al., 2026](../references.md)), and **simultaneous
projection**, which solves training and constraint satisfaction as one nonlinear program
([Mukherjee and Bhattacharyya, 2024b](../references.md); [Mukherjee and Bhattacharyya, 2024a](../references.md); [Mukherjee and Bhattacharyya, 2025](../references.md); [Lueg et al., 2025](../references.md)). Chapter 3 explains both.

**Hybrid (gray-box) models** couple a partial mechanistic model with ML components in series, parallel or
bi-directional arrangements ([Psichogios and Ungar, 1992](../references.md); [Bradley et al., 2022](../references.md)). They are a large topic of their own
and are not covered here.
