# Example 3.3: Simultaneous training with Pyomo and Ipopt

This page is the worked example of the chapter. All code is from the notebook [`3_3_simultaneous_projection_ipopt.ipynb`](https://github.com/mukherjeeangan26/PCML_for_ChemE/blob/main/notebooks/3_3_simultaneous_projection_ipopt.ipynb), which runs in Google Colab with one click:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mukherjeeangan26/PCML_for_ChemE/blob/main/notebooks/3_3_simultaneous_projection_ipopt.ipynb)



**Goal.** Train the hard-constrained model of Notebook 3.2 with the **simultaneous** (all-at-once) approach
([Mukherjee and Bhattacharyya, 2024b](../references.md); [Mukherjee and Bhattacharyya, 2024a](../references.md); [Lueg et al., 2025](../references.md)): the NN weights, the raw NN outputs and the
constrained (reconciled) outputs are *all* decision variables of one nonlinear program (NLP), solved by the
interior-point solver Ipopt ([Wächter and Biegler, 2006](../references.md)).

Training (inverse) problem, for observations $$k=1,\dots,N$$:

$$
\begin{aligned}
\min_{\theta,\;\hat y_k,\;z_k}\quad & \sum_{k}\left(y_k-\hat y_k\right)^\top W\left(y_k-\hat y_k\right)
  + \sum_{k}\left(\hat y_k - z_k\right)^\top W\left(\hat y_k-z_k\right)\\
\text{s.t.}\quad & z_k = \mathrm{NN}(u_k;\theta) && \text{(NN equations)}\\
& h(u_k,\hat y_k) = 0 && \text{(physics: atom balances + shift equilibrium)}
\end{aligned}
$$

The second term plays the role of the projection (data reconciliation) block: it asks the constrained output
$$\hat y_k$$ to stay close to the NN output $$z_k$$, so that the NN itself learns physically meaningful predictions.

Forward (prediction) problem, for a new input $$u$$: $$\;\min_{\hat y}\ (\hat y - z)^\top W(\hat y - z)$$ s.t.
$$h(u,\hat y)=0$$ with $$z=\mathrm{NN}(u;\theta^\star)$$.

**Runtime:** about 1 min (most of it is building Pyomo models). **Tools:** Pyomo, Ipopt, NumPy, SciPy.

<details>

<summary>Setup cell for Google Colab (installs Pyomo and Ipopt)</summary>

```python
# Setup: on Google Colab, install Pyomo and the Ipopt solver (about 1 minute). Locally, see "How to use this book".
import os
import sys
import shutil

if "google.colab" in sys.modules and shutil.which("ipopt") is None:
    !pip install -q pyomo idaes-pse
    !idaes get-extensions --to ./bin
    os.environ["PATH"] += os.pathsep + os.path.abspath("bin")
print("Ipopt found:", shutil.which("ipopt") is not None)
```

</details>

```python
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
import pyomo.environ as pyo

SEED = 3
plt.rcParams.update({"font.family": "serif", "axes.labelsize": 12, "axes.titlesize": 12,
                     "legend.fontsize": 9, "xtick.labelsize": 10, "ytick.labelsize": 10})
```

## 1. Data (identical to Notebooks 3.1–3.2)

<details>

<summary>Show code (35 lines)</summary>

```python
K1 = lambda T: np.exp(-26830.0 / T + 30.114)
K2 = lambda T: np.exp(4400.0 / T - 4.036)


def reformer(T, P, s):
    def w_of(x):
        return brentq(lambda w: K2(T) * (x - w) * (s - x - w) - w * (3 * x + w), 0.0, min(x, s - x) * (1 - 1e-12))

    def r1(x):
        w = w_of(x)
        n = np.array([1 - x, s - x - w, x - w, 3 * x + w, w])
        return np.log(n[2]) + 3 * np.log(n[3]) + 2 * np.log(P / (1 + s + 2 * x)) - np.log(n[0] * n[1]) - np.log(K1(T))

    x = brentq(r1, 1e-9, 1 - 1e-9)
    w = w_of(x)
    return np.array([1 - x, s - x - w, x - w, 3 * x + w, w])


lo, hi = np.array([850.0, 1.0, 2.0]), np.array([1050.0, 20.0, 4.0])
sample = lambda n, rng: lo + (hi - lo) * rng.uniform(size=(n, 3))
truth = lambda U: np.array([reformer(*u) for u in U])
sigma = np.array([0.02, 0.05, 0.02, 0.05, 0.02])

rng = np.random.default_rng(SEED)
N = 40
U_train = sample(N, rng)
Y_train = truth(U_train) + sigma * rng.normal(size=(N, 5))
U_test = sample(1000, np.random.default_rng(100))
Y_test = truth(U_test)

A = np.array([[1, 0, 1, 0, 1], [4, 2, 0, 2, 0], [0, 1, 1, 0, 2]], dtype=float)
u_shift, u_scale = np.array([950.0, 10.5, 3.0]), np.array([100.0, 9.5, 1.0])
y_shift, y_scale = np.array([0.4, 1.9, 0.3, 2.2, 0.35]), np.array([0.3, 0.9, 0.25, 0.9, 0.15])
w_out = 1.0 / sigma**2                                   # W = Sigma^{-1} (diagonal)
NI, NH, NO = 3, 10, 5
```

</details>

## 2. Write the NN as algebraic equations in Pyomo

A one-hidden-layer network is just a set of equality constraints:
$$a_{kj} = \tanh\left(\sum_i W^{(1)}_{ji}\tilde u_{ki} + b^{(1)}_j\right)$$ and
$$z_{kl} = \bar y_l + s_l\left(\sum_j W^{(2)}_{lj}a_{kj} + b^{(2)}_l\right)$$. We build a function that adds these equations
for a list of inputs, so the same code serves the unconstrained fit, the constrained fit and the forward problem.
Weights are bounded (as in the original MCNN codes), which also helps the solver.

<details>

<summary>Show code (41 lines)</summary>

```python
def add_nn(m, U_scaled, fixed_weights=None):
    m.I, m.H, m.O = pyo.RangeSet(0, NI - 1), pyo.RangeSet(0, NH - 1), pyo.RangeSet(0, NO - 1)
    m.K = pyo.RangeSet(0, len(U_scaled) - 1)
    if fixed_weights is None:
        rng_w = np.random.default_rng(SEED)
        m.W1 = pyo.Var(m.H, m.I, bounds=(-5, 5), initialize=lambda m, j, i: 0.5 * rng_w.normal())
        m.b1 = pyo.Var(m.H, bounds=(-5, 5), initialize=0.0)
        m.W2 = pyo.Var(m.O, m.H, bounds=(-5, 5), initialize=lambda m, l, j: 0.2 * rng_w.normal())
        m.b2 = pyo.Var(m.O, bounds=(-5, 5), initialize=0.0)
    else:
        W1, b1, W2, b2 = fixed_weights
        m.W1 = pyo.Param(m.H, m.I, initialize=lambda m, j, i: W1[j, i])
        m.b1 = pyo.Param(m.H, initialize=lambda m, j: b1[j])
        m.W2 = pyo.Param(m.O, m.H, initialize=lambda m, l, j: W2[l, j])
        m.b2 = pyo.Param(m.O, initialize=lambda m, l: b2[l])
    m.a = pyo.Var(m.K, m.H, initialize=0.0)
    m.z = pyo.Var(m.K, m.O, initialize=lambda m, k, l: y_shift[l])
    m.hidden = pyo.Constraint(m.K, m.H, rule=lambda m, k, j: m.a[k, j] == pyo.tanh(
        sum(m.W1[j, i] * U_scaled[k, i] for i in m.I) + m.b1[j]))
    m.output = pyo.Constraint(m.K, m.O, rule=lambda m, k, l: m.z[k, l] == y_shift[l] + y_scale[l] * (
        sum(m.W2[l, j] * m.a[k, j] for j in m.H) + m.b2[l]))


def add_physics(m, U, yvar):
    """Atom balances (linear) and water-gas-shift equilibrium (bilinear) on the outputs yvar[k, l]."""
    m.C = pyo.RangeSet(0, 2)
    b = np.column_stack([np.ones(len(U)), 4 + 2 * U[:, 2], U[:, 2]])
    m.atoms = pyo.Constraint(m.K, m.C, rule=lambda m, k, c: sum(A[c, l] * yvar[k, l] for l in m.O) == b[k, c])
    m.shift = pyo.Constraint(m.K, rule=lambda m, k: K2(U[k, 0]) * yvar[k, 2] * yvar[k, 1] == yvar[k, 4] * yvar[k, 3])


def weights(m):
    W1 = np.array([[pyo.value(m.W1[j, i]) for i in m.I] for j in m.H])
    W2 = np.array([[pyo.value(m.W2[l, j]) for j in m.H] for l in m.O])
    return W1, np.array([pyo.value(m.b1[j]) for j in m.H]), W2, np.array([pyo.value(m.b2[l]) for l in m.O])


nn_np = lambda w, U: y_shift + y_scale * (np.tanh(((U - u_shift) / u_scale) @ w[0].T + w[1]) @ w[2].T + w[3])
ipopt = pyo.SolverFactory("ipopt")
ipopt.options.update({"max_iter": 3000, "tol": 1e-8, "print_level": 0})
reg = 1.0       # weight regularization; the objective is a SUM weighted by 1/sigma^2, so this is a mild penalty
```

</details>

## 3. Step 1 — unconstrained NN (also the initial guess)

Training the unconstrained network first and using it to initialize the constrained problem is the strategy of the
original MCNN/MECNN codes; it gives Ipopt a good starting point.

```python
Us = (U_train - u_shift) / u_scale
m0 = pyo.ConcreteModel()
add_nn(m0, Us)
m0.obj = pyo.Objective(expr=sum(w_out[l] * (Y_train[k, l] - m0.z[k, l]) ** 2 for k in m0.K for l in m0.O)
                       + reg * (sum(m0.W1[j, i] ** 2 for j in m0.H for i in m0.I) + sum(m0.W2[l, j] ** 2 for l in m0.O for j in m0.H)))
t0 = time.perf_counter()
res0 = ipopt.solve(m0)
w_unc = weights(m0)
print(f"unconstrained fit: {res0.solver.termination_condition}, {time.perf_counter() - t0:.1f} s")
```

```
unconstrained fit: optimal, 1.5 s
```

## 4. Step 2 — simultaneous training of the hard-constrained model

```python
m1 = pyo.ConcreteModel()
add_nn(m1, Us)
for j in m1.H:                                           # warm start from the unconstrained solution
    m1.b1[j] = w_unc[1][j]
    for i in m1.I:
        m1.W1[j, i] = w_unc[0][j, i]
for l in m1.O:
    m1.b2[l] = w_unc[3][l]
    for j in m1.H:
        m1.W2[l, j] = w_unc[2][l, j]
Z0 = nn_np(w_unc, U_train)
for k in m1.K:
    for l in m1.O:
        m1.z[k, l] = Z0[k, l]
m1.yhat = pyo.Var(m1.K, m1.O, initialize=lambda m, k, l: Z0[k, l])
add_physics(m1, U_train, m1.yhat)
m1.obj = pyo.Objective(expr=
    sum(w_out[l] * (Y_train[k, l] - m1.yhat[k, l]) ** 2 for k in m1.K for l in m1.O)
    + sum(w_out[l] * (m1.yhat[k, l] - m1.z[k, l]) ** 2 for k in m1.K for l in m1.O)
    + reg * (sum(m1.W1[j, i] ** 2 for j in m1.H for i in m1.I) + sum(m1.W2[l, j] ** 2 for l in m1.O for j in m1.H)))
print(f"NLP size: {sum(1 for _ in m1.component_data_objects(pyo.Var))} variables, "
      f"{sum(1 for _ in m1.component_data_objects(pyo.Constraint))} equality constraints")
t0 = time.perf_counter()
res1 = ipopt.solve(m1)
w_pc = weights(m1)
print(f"constrained (simultaneous) fit: {res1.solver.termination_condition}, {time.perf_counter() - t0:.1f} s")
Yhat_tr = np.array([[pyo.value(m1.yhat[k, l]) for l in m1.O] for k in m1.K])
print("max atom-balance residual on training points:", np.abs(Yhat_tr @ A.T - np.column_stack(
    [np.ones(N), 4 + 2 * U_train[:, 2], U_train[:, 2]])).max())
```

```
NLP size: 895 variables, 760 equality constraints
```

```
constrained (simultaneous) fit: optimal, 0.5 s
max atom-balance residual on training points: 1.7763568394002505e-15
```

## 5. Forward problem: predictions that satisfy the physics

The trained NN alone does *not* guarantee feasibility at new inputs, so the reconciliation block is kept at prediction
time. Because the problem separates by input, all test inputs can be reconciled in one (block-diagonal) NLP.

```python
def forward(w, U):
    Z = nn_np(w, U)
    m = pyo.ConcreteModel()
    m.K, m.O = pyo.RangeSet(0, len(U) - 1), pyo.RangeSet(0, NO - 1)
    m.yhat = pyo.Var(m.K, m.O, initialize=lambda m, k, l: Z[k, l])
    add_physics(m, U, m.yhat)
    m.obj = pyo.Objective(expr=sum(w_out[l] * (m.yhat[k, l] - Z[k, l]) ** 2 for k in m.K for l in m.O))
    ipopt.solve(m)
    return Z, np.array([[pyo.value(m.yhat[k, l]) for l in m.O] for k in m.K])


def violations(Y, U):
    atoms = np.abs(Y @ A.T - np.column_stack([np.ones(len(U)), 4 + 2 * U[:, 2], U[:, 2]])).max()
    shift = np.abs(K2(U[:, 0]) * Y[:, 2] * Y[:, 1] - Y[:, 4] * Y[:, 3]).max()
    return atoms, shift


t0 = time.perf_counter()
Z_unc, Y_unc_proj = forward(w_unc, U_test)
Z_pc, Y_pc = forward(w_pc, U_test)
print(f"forward problems (2 x 1000 inputs): {time.perf_counter() - t0:.1f} s\n")
rows = {"Unconstrained NN": Z_unc, "Unconstrained NN + forward reconciliation": Y_unc_proj,
        "Simultaneous PCNN: raw NN output z": Z_pc, "Simultaneous PCNN (with forward problem)": Y_pc}
print(f"{'Model':44s}{'RMSE (all)':>11s}{'RMSE H2':>9s}{'max|atoms|':>12s}{'max|shift|':>12s}")
for name, Y in rows.items():
    a, s = violations(Y, U_test)
    print(f"{name:44s}{np.sqrt(np.mean((Y - Y_test)**2)):11.4f}{np.sqrt(np.mean((Y[:, 3]-Y_test[:, 3])**2)):9.4f}"
          f"{a:12.1e}{s:12.1e}")
```

```
forward problems (2 x 1000 inputs): 0.8 s

Model                                        RMSE (all)  RMSE H2  max|atoms|  max|shift|
Unconstrained NN                                 0.0379   0.0632     9.1e-01     3.7e-01
Unconstrained NN + forward reconciliation        0.0245   0.0479     3.6e-15     6.7e-16
Simultaneous PCNN: raw NN output z               0.0250   0.0466     1.5e-01     4.1e-01
Simultaneous PCNN (with forward problem)         0.0233   0.0455     3.6e-15     4.7e-14
```

Note the third row: after simultaneous training, the **raw** NN outputs are much more accurate than those of the
unconstrained NN, because the second term of the objective pulled the NN towards physically consistent outputs. They
are still **not** feasible at new inputs; only the forward problem makes them exactly feasible.

```python
T_slice = np.linspace(850, 1050, 81)
U_slice = np.column_stack([T_slice, 10 * np.ones_like(T_slice), 3 * np.ones_like(T_slice)])
Ys = truth(U_slice)
Zs, Ys_pc = forward(w_pc, U_slice)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
for a_, l, lab in [(ax[0], 3, r"$n_{H_2}$"), (ax[1], 0, r"$n_{CH_4}$")]:
    a_.plot(T_slice, Ys[:, l], "k", lw=2, label="truth")
    a_.plot(T_slice, nn_np(w_unc, U_slice)[:, l], "r--", label="unconstrained NN")
    a_.plot(T_slice, Ys_pc[:, l], "c-", label="simultaneous PCNN")
    a_.set(xlabel="T (K)", ylabel=lab + " (mol/mol CH$_4$)", title="P = 10 bar, s = 3")
ax[0].legend()
plt.tight_layout()
plt.show()
```

<figure><img src="../figures/notebooks/3_3_simultaneous_projection_ipopt_1.png" alt=""><figcaption></figcaption></figure>

## 6. Sequential vs. simultaneous: what changes?

| | Sequential projection (Notebooks 3.1–3.2) | Simultaneous projection (this notebook) |
|---|---|---|
| Training algorithm | first-order (Adam) through a projection layer | second-order NLP solver (Ipopt) |
| Constraints during training | inside every forward/backward pass | explicit equality constraints of the NLP |
| Nonlinear / inequality constraints | need iterative layers (local convergence) | handled natively by the solver |
| Hybrid structures (physics feeding the ML) | difficult | natural (any algebraic coupling) |
| Scales with | large data and deep networks | small–medium NNs; NLP grows with the data |

The forward problem is the same in both: a projection of the NN output onto the constraint set. The simultaneous
approach solves it to (local) optimality including the constraint curvature.

## 7. Exercises

1. Remove the second term of the objective (the one linking $$\hat y$$ and $$z$$). What happens to the raw NN outputs, and
   why does the problem become ill-posed?
2. Double the number of training points and record the Ipopt time. Then double the hidden neurons. Which one hurts
   more, and why? (Hint: dense blocks introduced by the NN weights in the KKT matrix.)
3. Set `reg = 1e-3`. A second-order solver drives the training objective to a sharp minimum and the model overfits
   (wiggles between data points). Regularization (a prior on $$\theta$$, see Chapter 8) matters more than with Adam,
   whose early stopping acts as an implicit regularizer.
4. Add the bounds $$\hat y_{kl}\ge 0$$ to both training and forward problems — trivial here, hard in a projection layer.
