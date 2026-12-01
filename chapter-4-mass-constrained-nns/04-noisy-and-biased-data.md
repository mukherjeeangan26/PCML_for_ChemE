# Noisy and biased data

The MCNN papers evaluate three noise characterizations:

1. **No noise**, $$y_{tar}=y_{true}$$ (simulated data). Even then, an unconstrained NN violates the balances unless it
   matches the data perfectly.
2. **Constant (time-invariant) bias with Gaussian noise**, $$y_{tar}=y_{true}+\zeta+\eta(0,\sigma^2)$$. The training
   problem converges to a **minimum-bias** solution given the constraints, the NN structure and the data.
3. **Random (time-varying) bias with Gaussian noise**, $$y_{tar}=y_{true}+\zeta(k)+\eta(0,\sigma^2)$$. The problem
   becomes unidentifiable without more structure, so a parametric **error (noise) model** is added, e.g. linear,
   $$y^*_i(k)=a_i\,y_{MCNN,i}(k)$$, and the data are fitted by $$y^*$$ while the physics is imposed on $$y_{MCNN}$$:

$$
\min_{y_{MCNN},\theta,a}\ \sum_k \Vert y_{tar}(k)-y^*(k)\Vert ^2_{R^{-1}} + \sum_k\Vert y_{MCNN}(k)-y_{NN}(k)\Vert ^2_{R^{-1}}
\quad\text{s.t.}\quad y^*(k)=a\odot y_{MCNN}(k),\ \text{NN},\ \text{balances}.
$$

Candidate error models (linear, quadratic, …) are compared with the corrected Akaike information criterion
([Burnham and Anderson, 2002](../references.md); [Mukherjee and Bhattacharyya, 2024a](../references.md)),

$$
\mathrm{AICc} = -2\ln L(\hat\theta) + 2p + \frac{2p(p+1)}{n-p-1},
$$

with $$p$$ parameters and $$n$$ measurements. The number of independent balances limits how many error-model parameters
the data can identify — Notebook 4.1 shows this explicitly.
