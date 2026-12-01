# Example 4.2: Dynamic MCNN with holdup information

This page is the worked example of the chapter. All code is from the notebook [`4_2_dynamic_mcnn.ipynb`](https://github.com/mukherjeeangan26/PCML_for_ChemE/blob/main/notebooks/4_2_dynamic_mcnn.ipynb), which runs in Google Colab with one click:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mukherjeeangan26/PCML_for_ChemE/blob/main/notebooks/4_2_dynamic_mcnn.ipynb)



A compact Python version of the dynamic MCNN of [Mukherjee and Bhattacharyya (2024b)](../references.md) ("Approach 2", holdup available).
For a CSTR the holdup of each element is known from the measured outlet concentrations and the (known) volume, so mass
conservation can be imposed **at every time step**, not only at steady state.

**What you will do**
1. Derive a discrete-time element (atom) balance that the true transient data satisfy *exactly*, without kinetics.
2. Train a recurrent (NARX-type) network and a **dynamic MCNN** whose reconciled outputs are fed back to the network.
3. Simulate both models on new input sequences (forward problem) and compare accuracy and conservation.

The original work uses hybrid series/parallel static–dynamic networks ([Mukherjee and Bhattacharyya, 2023](../references.md)); here a single
NARX network keeps the code short — the constraint handling is identical.

**Runtime:** about 1–2 min. **Tools:** Pyomo, Ipopt, NumPy, SciPy.

<details>

<summary>Setup cell for Google Colab (installs Pyomo and Ipopt)</summary>

```python
# Setup: on Google Colab, install Pyomo and the Ipopt solver (about 1 minute).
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
from scipy.integrate import solve_ivp
import pyomo.environ as pyo

SEED = 5
plt.rcParams.update({"font.family": "serif", "axes.labelsize": 12, "axes.titlesize": 12,
                     "legend.fontsize": 9, "xtick.labelsize": 10, "ytick.labelsize": 10})
names = ["$C_A$", "$C_B$", "$C_C$", "$C_D$", "$C_W$"]
```

## 1. Transient data from the Van de Vusse CSTR

Same reactor as Notebook 4.1, now dynamic: $$\frac{dC}{dt} = D(t)\,(C_f(t)-C) + S\,r(C)$$, with the inputs $$D$$ and $$C_{Af}$$
changed as random steps every 6 min. Outputs are sampled every $$\Delta t=0.25$$ min with Gaussian noise. The first 60%
of the record is used for training and the rest for the forward problem (simulation on unseen inputs).

<details>

<summary>Show code (41 lines)</summary>

```python
k1, k2, k3, CWf = 5 / 6, 5 / 3, 1 / 6, 50.0
S = np.array([[-1, 0, -2], [1, -1, 0], [0, 1, 0], [0, 0, 1], [-1, -1, 0]], dtype=float)   # species x reactions


def rhs(t, C, D, CAf):
    rates = np.array([k1 * C[0], k2 * C[1], k3 * C[0] ** 2])
    return D * (np.array([CAf, 0, 0, 0, CWf]) - C) + S @ rates


dt, n_steps, hold = 0.25, 360, 24                          # 90 min, input change every 24 samples (6 min)
rng = np.random.default_rng(SEED)
D_seq = np.repeat(rng.uniform(0.3, 1.4, n_steps // hold), hold)
CAf_seq = np.repeat(rng.uniform(5.0, 10.0, n_steps // hold), hold)
U = np.column_stack([D_seq, CAf_seq])                      # U[t] acts on the interval (t, t+1]

C0 = np.array([2.0, 0.8, 1.5, 0.6, 47.0])
Y_true = [C0]
for t in range(n_steps):
    sol = solve_ivp(rhs, (0, dt), Y_true[-1], args=(U[t, 0], U[t, 1]), rtol=1e-10, atol=1e-12)
    Y_true.append(sol.y[:, -1])
Y_true = np.array(Y_true)                                  # (n_steps + 1) x 5
sigma = np.array([0.05, 0.02, 0.03, 0.02, 0.15])
Y_meas = Y_true + sigma * rng.normal(size=Y_true.shape)
Y_meas[0] = Y_true[0]                                       # known initial state
time_grid = dt * np.arange(n_steps + 1)
n_train = int(0.6 * n_steps)

fig, ax = plt.subplots(1, 3, figsize=(13, 3.2))
ax[0].step(time_grid[:-1], D_seq, where="post", label="$D$ (1/min)")
ax[0].step(time_grid[:-1], CAf_seq / 10, where="post", label="$C_{Af}/10$ (mol/L)")
ax[0].set(xlabel="time (min)", title="Inputs")
ax[0].legend()
for a_, j in zip(ax[1:], [1, 3]):
    a_.plot(time_grid, Y_true[:, j], "k", lw=1.5, label="truth")
    a_.plot(time_grid, Y_meas[:, j], ".", ms=3, color="0.5", label="measurements")
    a_.set(xlabel="time (min)", ylabel=names[j] + " (mol/L)")
for a_ in ax:
    a_.axvline(time_grid[n_train], color="r", ls=":")
ax[1].legend()
plt.tight_layout()
plt.show()
```

</details>

<figure><img src="../figures/notebooks/4_2_dynamic_mcnn_1.png" alt=""><figcaption></figcaption></figure>

## 2. A discrete-time mass balance that needs no kinetics

Let $$n(t)=E\,C(t)$$ be the element concentrations in the reactor (holdup per volume), with the element–species matrix
$$E$$ of Notebook 4.1 (independent rows C and O). Because reactions conserve atoms, $$E\,S=0$$, and the element holdup obeys
a **linear** ODE whatever the kinetics:

$$
\frac{d n}{dt} = D(t)\,\big(E\,C_f(t) - n\big) \quad\Longrightarrow\quad
n(t+1) = e^{-D\Delta t}\,n(t) + \left(1-e^{-D\Delta t}\right)E\,C_f
$$

for inputs held constant over each sampling interval. This is the holdup (accumulation) form of the balance, eq. (15c)
of the MCNN paper, written exactly for a sampled system. It links consecutive outputs and the inputs only.

```python
E = np.array([[5, 5, 5, 10, 0], [0, 1, 2, 0, 1]], dtype=float)                 # C and O balances
print("E S =", (E @ S).ravel(), "-> reactions conserve atoms")
alpha = np.exp(-U[:, 0] * dt)                                                    # one per interval


def holdup_residual(Y, U):
    """Residual of n(t+1) - [alpha n(t) + (1-alpha) E Cf] for every interval (rows) and element (columns)."""
    Cf = np.column_stack([U[:, 1], np.zeros((len(U), 3)), CWf * np.ones(len(U))])
    a = np.exp(-U[:, 0] * dt)[:, None]
    return Y[1:] @ E.T - a * (Y[:-1] @ E.T) - (1 - a) * (Cf @ E.T)


print("max |residual| for the TRUE trajectory:", np.abs(holdup_residual(Y_true, U)).max())
print("max |residual| for the MEASURED data  :", np.abs(holdup_residual(Y_meas, U)).max().round(3))
```

```
E S = [0. 0. 0. 0. 0. 0.] -> reactions conserve atoms
max |residual| for the TRUE trajectory: 2.0610890771877166e-10
max |residual| for the MEASURED data  : 1.386
```

## 3. Recurrent network (NARX, one output delay)

$$
y_{NN}(t+1) = g\big(u(t),\,y(t);\,\theta\big),
$$

with one hidden layer of sigmoid neurons. Which $$y(t)$$ is fed back defines the model:

* **Unconstrained NARX:** $$y(t)=y_{NN}(t)$$, its own previous prediction;
* **Dynamic MCNN:** $$y(t)=y_{MCNN}(t)$$, the previous **reconciled** output, so the network always starts from a
  physically consistent state.

<details>

<summary>Show code (54 lines)</summary>

```python
NI, NH, NO = 7, 8, 5
u_min, u_rng = np.array([0.3, 5.0]), np.array([1.1, 5.0])
y_min, y_rng = np.array([0.0, 0.0, 0.0, 0.0, 40.0]), np.array([8.0, 1.5, 5.0, 2.5, 10.0])
Rinv = 1.0 / sigma**2
reg = 1.0
ipopt = pyo.SolverFactory("ipopt")
ipopt.options.update({"max_iter": 3000, "tol": 1e-7, "print_level": 0})


def g_np(w, u, y):
    x = np.concatenate([(u - u_min) / u_rng, (y - y_min) / y_rng], axis=-1)
    a = 1 / (1 + np.exp(-(x @ w[0].T + w[1])))
    return y_min + y_rng * (a @ w[2].T + w[3])


def nn_block(m, T_idx, u_of, y_prev_of):
    """Add NN weights (if absent) and the NN equations y_nn[t] = g(u(t-1), y_prev(t-1)) for t in T_idx."""
    m.Hs, m.Os, m.Is = pyo.RangeSet(0, NH - 1), pyo.RangeSet(0, NO - 1), pyo.RangeSet(0, NI - 1)
    r = np.random.default_rng(SEED)
    m.W1 = pyo.Var(m.Hs, m.Is, bounds=(-10, 10), initialize=lambda m, j, i: 0.5 * r.normal())
    m.b1 = pyo.Var(m.Hs, bounds=(-10, 10), initialize=0.0)
    m.W2 = pyo.Var(m.Os, m.Hs, bounds=(-10, 10), initialize=lambda m, l, j: 0.2 * r.normal())
    m.b2 = pyo.Var(m.Os, bounds=(-10, 10), initialize=0.0)
    m.a = pyo.Var(T_idx, m.Hs, initialize=0.5)
    m.ynn = pyo.Var(T_idx, m.Os)

    def x(t, i):
        return (u_of(t - 1, i) - u_min[i]) / u_rng[i] if i < 2 else (y_prev_of(t - 1, i - 2) - y_min[i - 2]) / y_rng[i - 2]

    m.c_hid = pyo.Constraint(T_idx, m.Hs, rule=lambda m, t, j: m.a[t, j] == 1 / (1 + pyo.exp(
        -(sum(m.W1[j, i] * x(t, i) for i in m.Is) + m.b1[j]))))
    m.c_out = pyo.Constraint(T_idx, m.Os, rule=lambda m, t, l: m.ynn[t, l] == y_min[l] + y_rng[l] * (
        sum(m.W2[l, j] * m.a[t, j] for j in m.Hs) + m.b2[l]))
    m.reg = sum(m.W1[j, i] ** 2 for j in m.Hs for i in m.Is) + sum(m.W2[l, j] ** 2 for l in m.Os for j in m.Hs)


def get_w(m):
    return (np.array([[pyo.value(m.W1[j, i]) for i in m.Is] for j in m.Hs]), np.array([pyo.value(m.b1[j]) for j in m.Hs]),
            np.array([[pyo.value(m.W2[l, j]) for j in m.Hs] for l in m.Os]), np.array([pyo.value(m.b2[l]) for l in m.Os]))


def set_w(m, w):
    for j in m.Hs:
        m.b1[j] = w[1][j]
        for i in m.Is:
            m.W1[j, i] = w[0][j, i]
    for l in m.Os:
        m.b2[l] = w[3][l]
        for j in m.Hs:
            m.W2[l, j] = w[2][l, j]


Ytr, Utr = Y_meas[: n_train + 1], U[:n_train]
T_pred = pyo.RangeSet(1, n_train)
```

</details>

## 4. Training

**Step 1 — series–parallel pre-training.** Feeding back the *measured* outputs turns the recurrent model into a static
regression problem, which gives a good initial guess.

**Step 2 — unconstrained NARX (parallel/free-run).** The network is trained on its own simulated outputs:
$$\min_\theta \sum_t \Vert y_{tar}(t)-y_{NN}(t)\Vert ^2_{R^{-1}}$$ with $$y_{NN}(t+1)=g(u(t),y_{NN}(t))$$.

**Step 3 — dynamic MCNN (simultaneous).** Eq. (15) of the paper:

$$
\begin{aligned}
\min_{y_{MCNN},\,\theta}\ &\sum_t \Vert y_{tar}(t)-y_{MCNN}(t)\Vert ^2_{R^{-1}} + \sum_t \Vert y_{MCNN}(t)-y_{NN}(t)\Vert ^2_{R^{-1}}\\
\text{s.t.}\ & y_{NN}(t+1)=g\big(u(t),\,y_{MCNN}(t);\theta\big),\\
& E\,y_{MCNN}(t+1) = e^{-D(t)\Delta t}\,E\,y_{MCNN}(t) + \big(1-e^{-D(t)\Delta t}\big)\,E\,C_f(t)\qquad\forall t .
\end{aligned}
$$


```python
t0 = time.perf_counter()
m1 = pyo.ConcreteModel()
nn_block(m1, T_pred, lambda t, i: Utr[t, i], lambda t, l: Ytr[t, l])
m1.obj = pyo.Objective(expr=sum(Rinv[l] * (Ytr[t, l] - m1.ynn[t, l]) ** 2 for t in T_pred for l in m1.Os) + reg * m1.reg)
ipopt.solve(m1)
w_sp = get_w(m1)
print(f"step 1 (series-parallel): {time.perf_counter() - t0:.1f} s")


def free_run(w, U_seq, y0, project=None):
    Y = [y0]
    for t in range(len(U_seq)):
        z = g_np(w, U_seq[t], Y[-1])
        Y.append(z if project is None else project(z, Y[-1], U_seq[t]))
    return np.array(Y)


Y0_free = free_run(w_sp, Utr, Ytr[0])
t0 = time.perf_counter()
m2 = pyo.ConcreteModel()
m2.yfb = pyo.Var(pyo.RangeSet(0, n_train), pyo.RangeSet(0, NO - 1), initialize=lambda m, t, l: Y0_free[t, l])
for l in range(NO):
    m2.yfb[0, l].fix(Ytr[0, l])
nn_block(m2, T_pred, lambda t, i: Utr[t, i], lambda t, l: m2.yfb[t, l])
set_w(m2, w_sp)
m2.link = pyo.Constraint(T_pred, m2.Os, rule=lambda m, t, l: m.yfb[t, l] == m.ynn[t, l])
m2.obj = pyo.Objective(expr=sum(Rinv[l] * (Ytr[t, l] - m2.ynn[t, l]) ** 2 for t in T_pred for l in m2.Os) + reg * m2.reg)
res2 = ipopt.solve(m2)
w_narx = get_w(m2)
print(f"step 2 (unconstrained NARX): {res2.solver.termination_condition}, {time.perf_counter() - t0:.1f} s")
```

```
step 1 (series-parallel): 19.3 s
```

```
step 2 (unconstrained NARX): optimal, 16.5 s
```

```python
Cf_tr = np.column_stack([Utr[:, 1], np.zeros((n_train, 3)), CWf * np.ones(n_train)]) @ E.T
al_tr = np.exp(-Utr[:, 0] * dt)
t0 = time.perf_counter()
m3 = pyo.ConcreteModel()
m3.y = pyo.Var(pyo.RangeSet(0, n_train), pyo.RangeSet(0, NO - 1), initialize=lambda m, t, l: Y0_free[t, l])   # y_MCNN
for l in range(NO):
    m3.y[0, l].fix(Ytr[0, l])
nn_block(m3, T_pred, lambda t, i: Utr[t, i], lambda t, l: m3.y[t, l])
set_w(m3, w_narx)
m3.mass = pyo.Constraint(T_pred, pyo.RangeSet(0, 1), rule=lambda m, t, e:
                         sum(E[e, l] * m.y[t, l] for l in m.Os)
                         == al_tr[t - 1] * sum(E[e, l] * m.y[t - 1, l] for l in m.Os) + (1 - al_tr[t - 1]) * Cf_tr[t - 1, e])
m3.obj = pyo.Objective(expr=sum(Rinv[l] * (Ytr[t, l] - m3.y[t, l]) ** 2 for t in T_pred for l in m3.Os)
                       + sum(Rinv[l] * (m3.y[t, l] - m3.ynn[t, l]) ** 2 for t in T_pred for l in m3.Os) + reg * m3.reg)
res3 = ipopt.solve(m3)
w_mcnn = get_w(m3)
print(f"step 3 (dynamic MCNN): {res3.solver.termination_condition}, {time.perf_counter() - t0:.1f} s")
```

```
step 3 (dynamic MCNN): optimal, 17.5 s
```

## 5. Forward problem: simulate on unseen inputs

Both models are simulated recursively from the last training state over the remaining 36 min. For the dynamic MCNN,
each step reconciles the NN output with the holdup balance. Given $$y_{MCNN}(t)$$ this balance is **linear** in
$$y_{MCNN}(t+1)$$, so the reconciliation is the closed-form weighted projection of Notebook 3.1.

```python
W_inv = np.diag(sigma**2)
P_proj = W_inv @ E.T @ np.linalg.inv(E @ W_inv @ E.T)


def project_holdup(z, y_prev, u):
    a = np.exp(-u[0] * dt)
    target = a * (E @ y_prev) + (1 - a) * (E @ np.array([u[1], 0, 0, 0, CWf]))
    return z - P_proj @ (E @ z - target)


U_val, Y_val_true = U[n_train:], Y_true[n_train:]
y_start = Y_meas[n_train]
Y_narx = free_run(w_narx, U_val, y_start)
Y_dmcnn = free_run(w_mcnn, U_val, y_start, project=project_holdup)

print(f"{'Model (validation)':24s}" + "".join(f"{'RMSE ' + n.strip('$').replace('_', ''):>9s}" for n in names)
      + f"{'max|holdup res.|':>18s}")
for name, Y in [("NARX w/o constraints", Y_narx), ("Dynamic MCNN", Y_dmcnn)]:
    e = np.sqrt(np.mean((Y[1:] - Y_val_true[1:]) ** 2, axis=0))
    r = np.abs(holdup_residual(Y, U_val)).max()
    print(f"{name:24s}" + "".join(f"{v:9.3f}" for v in e) + f"{r:18.1e}")
```

```
Model (validation)        RMSE CA  RMSE CB  RMSE CC  RMSE CD  RMSE CW  max|holdup res.|
NARX w/o constraints        0.065    0.016    0.033    0.034    0.092           1.6e+00
Dynamic MCNN                0.058    0.017    0.027    0.022    0.059           1.7e-14
```

```python
tv = time_grid[n_train:]
fig, ax = plt.subplots(2, 2, figsize=(12, 6))
for a_, j in zip(ax.flat[:3], [0, 1, 3]):
    a_.plot(tv, Y_val_true[:, j], "k", lw=2, label="truth")
    a_.plot(tv, Y_meas[n_train:, j], ".", ms=3, color="0.6", label="measurements")
    a_.plot(tv, Y_narx[:, j], "r--", label="NARX w/o constraints")
    a_.plot(tv, Y_dmcnn[:, j], "c-", label="dynamic MCNN")
    a_.set(xlabel="time (min)", ylabel=names[j] + " (mol/L)")
ax[0, 0].legend(fontsize=8)
ax[1, 1].semilogy(tv[1:], np.abs(holdup_residual(Y_narx, U_val))[:, 0], "r--", label="NARX w/o constraints")
ax[1, 1].semilogy(tv[1:], np.abs(holdup_residual(Y_dmcnn, U_val))[:, 0] + 1e-16, "c-", label="dynamic MCNN")
ax[1, 1].set(xlabel="time (min)", ylabel="|carbon holdup residual| (mol/L)", title="Mass conservation every step")
ax[1, 1].legend(fontsize=8)
plt.tight_layout()
plt.show()
```

<figure><img src="../figures/notebooks/4_2_dynamic_mcnn_2.png" alt=""><figcaption></figcaption></figure>

## 6. Takeaways

* When the holdup is measurable, mass conservation is a **dynamic** constraint linking consecutive outputs; for a CSTR
  it is linear and exact for sampled data, and needs no kinetic knowledge.
* Feeding the **reconciled** state back to the recurrent network keeps simulated trajectories physically consistent:
  errors in the conserved directions cannot accumulate over a long simulation.
* When holdup is **not** measurable (e.g., distributed units), the balances can only be imposed at steady-state
  periods. The paper's "Approach 1" pairs a steady-state MCNN with a parallel dynamic deviation model; see the
  chapter text and the original MATLAB codes.

## 7. Exercises

1. Replace the exact discrete balance by an explicit Euler approximation of $$dn/dt$$. How large is the residual of the
   *true* data now, and what does that imply for the constrained model?
2. Simulate both models for 200 min with new random steps. Plot the carbon holdup error of the NARX model over time.
3. Add a constant bias to the $$C_W$$ sensor. How does it affect the dynamic MCNN, and how would you add a noise model?
