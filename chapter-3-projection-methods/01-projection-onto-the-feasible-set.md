# The idea: project onto the physically feasible set

{% hint style="success" %}
**Learning objectives**

* Derive the projection of an NN prediction onto linear equality constraints from the KKT conditions.
* Extend the projection to nonlinear constraints with Newton-type iterations, and know the main architectures that do so.
* Formulate the simultaneous (all-at-once) training problem and compare it with sequential projection.
{% endhint %}

Let $$z=\mathrm{NN}(u;\theta)$$ be the raw prediction and $$\mathcal F(u)=\{y: h(u,y)=0\}$$ the set of outputs that satisfy
the physics at input $$u$$. A **projection** returns the feasible point closest to $$z$$:

$$
\mathcal P_u(z) = \arg\min_{y}\ \tfrac12\,(y-z)^\top W\,(y-z)\quad\text{s.t.}\quad h(u,y)=0 .
$$

Chemical engineers know this problem as **data reconciliation** ([Narasimhan and Jordache, 1999](../references.md)): adjust measurements as
little as possible, weighted by their reliability, so that they satisfy the balances. Here it is applied to the NN
output. The weight $$W$$ is usually the inverse noise covariance, $$W=\Sigma^{-1}$$: outputs we trust less absorb more of
the correction.

<figure><img src="../figures/seq_vs_sim.svg" alt="Sequential and simultaneous projection."><figcaption><p>Sequential and simultaneous projection.</p></figcaption></figure>
