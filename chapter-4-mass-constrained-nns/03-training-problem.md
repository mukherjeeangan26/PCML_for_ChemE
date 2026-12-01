# Training (inverse) problem

NN parameters and reconciled outputs are estimated **simultaneously** (eq. 6 of [Mukherjee and Bhattacharyya (2024b)](../references.md)):

$$
\begin{aligned}
\min_{y_{MCNN},\,\theta}\ &\sum_k \big(y_{tar}(k)-y_{MCNN}(k)\big)^\top R^{-1}\big(y_{tar}(k)-y_{MCNN}(k)\big)
+ \sum_k \big(y_{MCNN}(k)-y_{NN}(k)\big)^\top R^{-1}\big(y_{MCNN}(k)-y_{NN}(k)\big)\\
\text{s.t.}\ & y_{NN}(k) = g\big(u(k),\theta\big),\qquad \textstyle\sum_i n_{e,i}\,C_{i,f}(k) = \sum_i n_{e,i}\,y_{MCNN,i}(k)\quad\forall e,k .
\end{aligned}
$$

$$R^{-1}$$ weights the residuals by measurement uncertainty. A practical recipe used in the original codes is to train
the unconstrained NN first and use it to initialize the constrained problem.
