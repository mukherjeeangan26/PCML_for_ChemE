# Hard constraints

The hard-constrained problem requires every prediction to satisfy the physics:

$$
\min_\theta\ L_d(\theta)\quad\text{s.t.}\quad h\big(u,\hat y(u;\theta)\big)=0\ \ \text{for all inputs } u .
$$

The constraint must hold for *all* inputs, not only the training data. The simplest way to achieve this is
**constraint by construction** (also called *predict-and-complete*): if $$m$$ independent equations can be solved
explicitly for $$m$$ outputs, the NN predicts only the remaining outputs and the equations compute the rest.

For a membrane with feed $$F$$ and solute fraction $$c_f$$, the balances $$F_p+F_r=F$$ and $$S_p+S_r=Fc_f$$ are completed by
letting the NN predict the recovery $$R=F_p/F$$ and the solute split $$s=S_p/(Fc_f)$$:

$$
\hat F_p = R\,F,\quad \hat F_r = F-\hat F_p,\quad \hat S_p = s\,F\,c_f,\quad \hat S_r = Fc_f-\hat S_p .
$$

The balances now hold identically, for any weights and any input. The NN also has fewer outputs to learn, which
improves data efficiency.

Constraint by construction works when the constraints are simple enough to solve by hand. When they are not —
several coupled balances, nonlinear enthalpy relations, phase equilibrium — we need a general mechanism: projection
(Chapter 3).
