# Nomenclature: math and code

The same symbols are used across chapters and, where possible, in the notebooks (code names in the last column).

## Data, models and losses

| Symbol | Meaning | Code |
|---|---|---|
| $$u$$, $$u(k)$$, $$u(t)$$ | model inputs (observation $$k$$ or time $$t$$) | `U`, `u` |
| $$y$$, $$y_{tar}$$ | measured outputs (training targets) | `Y`, `Y_train` |
| $$y^\star$$ | true (noise-free) outputs | `Y_true`, `Y_test` |
| $$\hat y$$ | prediction of a model | `Yh`, `preds` |
| $$z$$, $$y_{NN}$$ | raw output of the neural network, before any physics is imposed | `z`, `ynn` |
| $$y_{MCNN}, y_{MECNN}, y_{METCNN}$$ | constrained (reconciled) outputs of mass-, mass–energy-, mass–energy–thermodynamics-constrained networks | `y` |
| $$\mathrm{NN}(u;\theta)$$, $$g(u;\theta)$$ | neural network with parameters (weights and biases) $$\theta$$ | `nn`, `g_np` |
| $$\phi_{ML}$$, $$\phi_P$$ | machine-learning and physics components of a PCML model | — |
| $$N$$ | number of observations | `N` |
| $$L_d(\theta)$$ | data-fidelity loss | — |
| $$L_p(\theta)$$ | physics loss (penalty on constraint violation) | — |
| $$\lambda_p$$ | weight of the physics loss in soft-constrained training | `lam` |
| $$\sigma_j$$, $$\Sigma$$, $$R$$ | measurement-noise standard deviation of output $$j$$, noise covariance, weighting matrix | `sigma`, `Rinv` |
| $$W$$ | weighting matrix of a projection (usually $$W=\Sigma^{-1}$$) | `Winv` (its inverse) |
| $$\kappa$$ | weight of $$\ell_2$$ regularization on $$\theta$$ | `kappa`, `reg` |

## Constraints and projections

| Symbol | Meaning | Code |
|---|---|---|
| $$h(u,y)=0$$ | equality constraints (physics) | `h`, `cons` |
| $$h_M, h_E, h_T$$ | mass, energy and thermodynamic constraints | — |
| $$A\,y=b(u)$$ | linear (affine) equality constraints | `A`, `b_of` |
| $$E$$ | element–species (atom) matrix | `E` |
| $$J=\partial h/\partial y$$ | constraint Jacobian | `J` |
| $$\lambda$$ | Lagrange multipliers | `lam` |
| $$\mathcal P(z)$$ | projection of $$z$$ onto $$\{y: h(u,y)=0\}$$ | `project` |
| SDR / DDR | steady-state / dynamic data reconciliation block | — |
| $$a_i$$ | gain of a linear sensor-error (noise) model $$y^*_i=a_iy_i$$ | `a_gain` |

## Chemical engineering quantities

| Symbol | Meaning | Units (typical) |
|---|---|---|
| $$C_i$$, $$C_{i,f}$$ | concentration of species $$i$$ in the outlet / feed | mol/L |
| $$F$$, $$D=F/V$$ | volumetric or molar flow, space velocity | L/h, mol/s; 1/min |
| $$n_{e,i}$$ | number of atoms of element $$e$$ in species $$i$$ | — |
| $$S$$, $$\nu_{ij}$$ | stoichiometric matrix, coefficient of species $$i$$ in reaction $$j$$ | — |
| $$r_j$$, $$k_j$$ | rate and rate constant of reaction (step) $$j$$ | — |
| $$T$$, $$P$$ | temperature, pressure | K, bar or mmHg |
| $$h(T)$$, $$H$$, $$c_p$$ | specific / molar enthalpy, heat capacity | kJ/kg, kJ/mol, kJ/(kg K) |
| $$\Delta H_j$$, $$h_i$$ | reaction enthalpy, enthalpy of formation (reference) | kJ/mol |
| $$Q$$ | heat duty | kW, kJ/h |
| $$x_i$$, $$y_i$$, $$z_i$$ | liquid, vapor and feed mole fractions | — |
| $$K_i$$, $$\gamma_i$$, $$P_i^{sat}$$ | K-value, activity coefficient, vapor pressure | —, —, mmHg |
| $$\theta_i$$ | surface coverage (Chapters 7–8) | — |

## Uncertainty quantification (Chapter 8)

| Symbol | Meaning | Code |
|---|---|---|
| $$\mathcal D$$ | data set $$\{y_1,\dots,y_N\}$$ | `Y`, `y_observed` |
| $$\theta$$ | model parameters (e.g., rate constants); called $$w$$ in Notebook 8.2 | `k`, `w` |
| $$\beta$$ | measurement-noise standard deviation | `beta` |
| $$p(\theta)$$, $$p(\mathcal D\mid\theta)$$, $$p(\theta\mid\mathcal D)$$, $$p(\mathcal D)$$ | prior, likelihood, posterior, evidence | — |
| $$\alpha$$ | prior standard deviation, $$p(\theta)=\mathcal N(0,\alpha^2I)$$ | `alpha` |
| $$\Phi(\theta)$$ | negative log-posterior (up to a constant) | `Phi` |
| $$\hat\theta_{MLE}$$, $$\hat\theta_{MAP}$$ | maximum-likelihood and maximum a posteriori estimates | `mle`, `k_map` |
| $$\mathcal H$$ | Hessian of $$\Phi$$ at the MAP; $$\mathcal H^{-1}$$ is the Laplace covariance | `H`, `Cov` |
| $$q(\theta\mid w)$$, $$w=(\mu,\sigma)$$ | variational distribution and its parameters ($$\sigma=e^s$$); $$\phi=(\mu,s)$$ in Notebook 8.2 | `mu`, `s` |
| $$\mathrm{KL}(q\,\Vert \,p)$$, $$\mathbb H[q]$$, ELBO | Kullback–Leibler divergence, entropy, evidence lower bound | — |
| $$\varepsilon\sim\mathcal N(0,I)$$, $$K$$ | standard-normal draws in the reparameterization, number of samples | `eps`, `z`, `K` |
