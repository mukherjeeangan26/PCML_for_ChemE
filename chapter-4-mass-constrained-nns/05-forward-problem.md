# Forward problem

The trained NN alone does not conserve mass at new inputs. The DR block is therefore kept for prediction:

$$
\min_{y_{MCNN}}\ \big(y_{NN}^{opt}(k)-y_{MCNN}(k)\big)^\top R^{-1}\big(y_{NN}^{opt}(k)-y_{MCNN}(k)\big)
\quad\text{s.t.}\quad \text{balances},\quad y_{NN}^{opt}(k)=g\big(u(k),\theta^{opt}\big).
$$

For linear balances this is the closed-form projection of Chapter 3.
