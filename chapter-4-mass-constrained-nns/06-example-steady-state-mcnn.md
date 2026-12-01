# Example 4.1: Steady-state MCNN for the Van de Vusse reactor

This page is the worked example of the chapter. All code is from the notebook [`4_1_steady_state_mcnn.ipynb`](https://github.com/mukherjeeangan26/PCML_for_ChemE/blob/main/notebooks/4_1_steady_state_mcnn.ipynb), which runs in Google Colab with one click:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mukherjeeangan26/PCML_for_ChemE/blob/main/notebooks/4_1_steady_state_mcnn.ipynb)



A compact Python version of the steady-state MCNN algorithm of [Mukherjee and Bhattacharyya (2024b)](../references.md) (original Pyomo and MATLAB
codes: [Steady_Dynamic_MCNN](https://github.com/mukherjeeangan26/Steady_Dynamic_MCNN)).

**What you will do**
1. Write elemental (atom) balances of a reactor in terms of **measured inputs and outputs only**.
2. Detect redundant balances (rank of the element–species matrix).
3. Solve the MCNN **training (inverse) problem**: NN + data-reconciliation block, simultaneously, with Ipopt.
4. Solve the MCNN **forward problem** so that predictions at new inputs conserve mass exactly.
5. Handle **biased sensors** with a parametric noise (error) model and select it with AICc.

**System.** Isothermal Van de Vusse CSTR ([van de Vusse, 1964](../references.md)) in dilute aqueous solution:
$$\mathrm{A\xrightarrow{k_1}B\xrightarrow{k_2}C}$$, $$\mathrm{2A\xrightarrow{k_3}D}$$, with
A = cyclopentadiene (C$$_5$$H$$_6$$), B = cyclopentenol (C$$_5$$H$$_8$$O), C = cyclopentanediol (C$$_5$$H$$_{10}$$O$$_2$$),
D = dicyclopentadiene (C$$_{10}$$H$$_{12}$$); water (H$$_2$$O) is consumed by the first two reactions.

**Runtime:** about 1 min. **Tools:** Pyomo, Ipopt, NumPy.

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
import pyomo.environ as pyo

SEED = 4
plt.rcParams.update({"font.family": "serif", "axes.labelsize": 12, "axes.titlesize": 12,
                     "legend.fontsize": 9, "xtick.labelsize": 10, "ytick.labelsize": 10})
names = ["$C_A$", "$C_B$", "$C_C$", "$C_D$", "$C_W$"]
```

## 1. The "plant" and noisy steady-state data

Inputs $$u=(D, C_{Af})$$: space velocity $$D=F/V\in[0.2,1.5]$$ min$$^{-1}$$ and feed concentration of A,
$$C_{Af}\in[5,10]$$ mol/L. Outputs $$y=(C_A,C_B,C_C,C_D,C_W)$$ in mol/L. The steady state of the CSTR has a closed form:

$$
D(C_{Af}-C_A)=k_1C_A+k_3C_A^2,\quad C_B=\frac{k_1C_A}{D+k_2},\quad C_C=\frac{k_2C_B}{D},\quad
C_D=\frac{k_3C_A^2}{2D},\quad C_W=C_{Wf}-\frac{k_1C_A+k_2C_B}{D}.
$$

Measurements carry Gaussian noise **and a constant (time-invariant) bias** on two sensors — case (4) of the MCNN paper.

<details>

<summary>Show code (33 lines)</summary>

```python
k1, k2, k3, CWf = 5 / 6, 5 / 3, 1 / 6, 50.0


def vdv_ss(U):
    D, CAf = U[:, 0], U[:, 1]
    CA = (-(D + k1) + np.sqrt((D + k1) ** 2 + 4 * k3 * D * CAf)) / (2 * k3)
    CB = k1 * CA / (D + k2)
    return np.column_stack([CA, CB, k2 * CB / D, k3 * CA**2 / (2 * D), CWf - (k1 * CA + k2 * CB) / D])


lo, hi = np.array([0.2, 5.0]), np.array([1.5, 10.0])
sample = lambda n, rng: lo + (hi - lo) * rng.uniform(size=(n, 2))
sigma = np.array([0.05, 0.02, 0.03, 0.02, 0.15])       # sensor noise std (mol/L)
bias = np.array([0.0, 0.06, 0.0, 0.0, 0.0])            # constant bias on the C_B sensor (mol/L)

rng = np.random.default_rng(SEED)
N = 30
U_train = sample(N, rng)
Y_true_train = vdv_ss(U_train)
Y_train = Y_true_train + bias + sigma * rng.normal(size=(N, 5))
U_test = sample(500, np.random.default_rng(123))
Y_test = vdv_ss(U_test)

fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
Dg = np.linspace(0.2, 1.5, 100)
for a_, j in zip(ax, [0, 1, 3]):
    for caf, c in [(6.0, "tab:blue"), (9.0, "tab:red")]:
        a_.plot(Dg, vdv_ss(np.column_stack([Dg, caf * np.ones_like(Dg)]))[:, j], color=c, label=f"$C_{{Af}}$={caf}")
    a_.scatter(U_train[:, 0], Y_train[:, j], s=12, c="k", label="data (all $C_{Af}$)")
    a_.set(xlabel="$D$ (1/min)", ylabel=names[j] + " (mol/L)")
ax[0].legend()
plt.tight_layout()
plt.show()
```

</details>

<figure><img src="../figures/notebooks/4_1_steady_state_mcnn_1.png" alt=""><figcaption></figcaption></figure>

## 2. Mass balances from boundary measurements

With equal inlet and outlet flow rates and no accumulation, every element $$e$$ satisfies
$$\sum_i n_{e,i}\,C_{i,f} = \sum_i n_{e,i}\,C_i$$ — eqs. (18)–(20) of the MCNN paper. In matrix form, with the
element–species matrix $$E$$ (rows C, H, O; columns A, B, C, D, W):

$$
E\,y = E\,C_f(u),\qquad C_f(u) = (C_{Af},0,0,0,C_{Wf}).
$$

No kinetics are needed: only formulas and measured boundary concentrations. But the three balances are **not
independent** here: the H balance equals $$\tfrac65\times$$(C balance) $$+\;2\times$$(O balance). Passing redundant equalities to
a solver makes the constraint Jacobian rank-deficient, so we keep an independent subset.

```python
E = np.array([[5, 5, 5, 10, 0],      # C
              [6, 8, 10, 12, 2],     # H
              [0, 1, 2, 0, 1]],      # O
             dtype=float)
print("rank(E) =", np.linalg.matrix_rank(E), "-> keep the C and O balances")
E_ind = E[[0, 2]]
Cf = lambda U: np.column_stack([U[:, 1], np.zeros((len(U), 3)), CWf * np.ones(len(U))])
b_of = lambda U: Cf(U) @ E_ind.T


def balance_error_pct(Y, U):
    """Percent error of the C and O balances (outlet vs inlet atoms), as reported in the MCNN paper."""
    return 100 * np.abs(Y @ E_ind.T - b_of(U)) / np.abs(b_of(U))


print("max %% atom-balance error in the measured data: C = %.2f, O = %.2f" % tuple(balance_error_pct(Y_train, U_train).max(0)))
```

```
rank(E) = 2 -> keep the C and O balances
max % atom-balance error in the measured data: C = 3.18, O = 0.78
```

## 3. NN equations in Pyomo

A fully connected network with one hidden layer of sigmoid neurons and min–max scaled inputs and outputs, as in the
original MCNN codes. The atom balances are always written in **physical** (unscaled) units.

<details>

<summary>Show code (43 lines)</summary>

```python
NI, NH, NO = 2, 6, 5
u_min, u_rng = lo, hi - lo
y_min, y_rng = np.array([0.0, 0.0, 0.0, 0.0, 40.0]), np.array([8.0, 1.5, 5.0, 2.5, 10.0])
Rinv = 1.0 / sigma**2                                   # R^{-1}: weights from measurement uncertainty
reg = 1.0
ipopt = pyo.SolverFactory("ipopt")
ipopt.options.update({"max_iter": 3000, "tol": 1e-8, "print_level": 0})


def add_nn(m, U, w0=None, fixed=False):
    Us = (U - u_min) / u_rng
    m.K, m.I, m.H, m.O = (pyo.RangeSet(0, len(U) - 1), pyo.RangeSet(0, NI - 1), pyo.RangeSet(0, NH - 1),
                          pyo.RangeSet(0, NO - 1))
    r = np.random.default_rng(SEED)
    w = w0 if w0 is not None else (r.normal(size=(NH, NI)), np.zeros(NH), 0.3 * r.normal(size=(NO, NH)), np.zeros(NO))
    m.W1 = (pyo.Param(m.H, m.I, initialize=lambda m, j, i: w[0][j, i]) if fixed else
            pyo.Var(m.H, m.I, bounds=(-10, 10), initialize=lambda m, j, i: w[0][j, i]))
    m.b1 = pyo.Param(m.H, initialize=lambda m, j: w[1][j]) if fixed else pyo.Var(m.H, bounds=(-10, 10), initialize=lambda m, j: w[1][j])
    m.W2 = (pyo.Param(m.O, m.H, initialize=lambda m, l, j: w[2][l, j]) if fixed else
            pyo.Var(m.O, m.H, bounds=(-10, 10), initialize=lambda m, l, j: w[2][l, j]))
    m.b2 = pyo.Param(m.O, initialize=lambda m, l: w[3][l]) if fixed else pyo.Var(m.O, bounds=(-10, 10), initialize=lambda m, l: w[3][l])
    Z0 = nn_np(w, U)
    m.a = pyo.Var(m.K, m.H, initialize=0.5)
    m.ynn = pyo.Var(m.K, m.O, initialize=lambda m, k, l: Z0[k, l])        # NN output, physical units
    m.c_hid = pyo.Constraint(m.K, m.H, rule=lambda m, k, j: m.a[k, j] == 1 / (1 + pyo.exp(
        -(sum(m.W1[j, i] * Us[k, i] for i in m.I) + m.b1[j]))))
    m.c_out = pyo.Constraint(m.K, m.O, rule=lambda m, k, l: m.ynn[k, l] == y_min[l] + y_rng[l] * (
        sum(m.W2[l, j] * m.a[k, j] for j in m.H) + m.b2[l]))
    m.reg = sum(m.W1[j, i] ** 2 for j in m.H for i in m.I) + sum(m.W2[l, j] ** 2 for l in m.O for j in m.H) if not fixed else 0


def nn_np(w, U):
    a = 1 / (1 + np.exp(-(((U - u_min) / u_rng) @ w[0].T + w[1])))
    return y_min + y_rng * (a @ w[2].T + w[3])


def get_w(m):
    return (np.array([[pyo.value(m.W1[j, i]) for i in m.I] for j in m.H]), np.array([pyo.value(m.b1[j]) for j in m.H]),
            np.array([[pyo.value(m.W2[l, j]) for j in m.H] for l in m.O]), np.array([pyo.value(m.b2[l]) for l in m.O]))


def values(m, var):
    return np.array([[pyo.value(var[k, l]) for l in m.O] for k in m.K])
```

</details>

## 4. Unconstrained NN (also the initial guess for the MCNN)

$$
\min_{\theta}\ \sum_k (y_{tar}(k) - y_{NN}(k))^\top R^{-1}(y_{tar}(k)-y_{NN}(k)) \quad \text{s.t. NN equations.}
$$


```python
def train_unconstrained(U, Y):
    m = pyo.ConcreteModel()
    add_nn(m, U)
    m.obj = pyo.Objective(expr=sum(Rinv[l] * (Y[k, l] - m.ynn[k, l]) ** 2 for k in m.K for l in m.O) + reg * m.reg)
    res = ipopt.solve(m)
    return get_w(m), str(res.solver.termination_condition)


t0 = time.perf_counter()
w_nn, status = train_unconstrained(U_train, Y_train)
print(f"unconstrained NN: {status} ({time.perf_counter() - t0:.1f} s)")
```

```
unconstrained NN: optimal (0.4 s)
```

## 5. MCNN training (inverse) problem

The NN is followed by a steady-state data-reconciliation block whose outputs $$y_{MCNN}$$ are extra decision
variables. All are estimated **simultaneously** (eq. 6 of the paper):

$$
\begin{aligned}
\min_{y_{MCNN},\,\theta}\ &\sum_k \big(y_{tar}(k)-y_{MCNN}(k)\big)^\top R^{-1}\big(y_{tar}(k)-y_{MCNN}(k)\big)
 + \sum_k \big(y_{MCNN}(k)-y_{NN}(k)\big)^\top R^{-1}\big(y_{MCNN}(k)-y_{NN}(k)\big)\\
\text{s.t.}\ & y_{NN}(k) = g(u(k),\theta), \qquad E_{ind}\,y_{MCNN}(k) = E_{ind}\,C_f(u(k)) \quad \forall k .
\end{aligned}
$$


```python
def train_mcnn(U, Y, w0, noise_model=False, gain_on=range(NO)):
    m = pyo.ConcreteModel()
    add_nn(m, U, w0)
    Z0 = nn_np(w0, U)
    m.y = pyo.Var(m.K, m.O, initialize=lambda m, k, l: Z0[k, l])             # y_MCNN
    b = b_of(U)
    m.mass = pyo.Constraint(m.K, pyo.RangeSet(0, 1), rule=lambda m, k, e: sum(E_ind[e, l] * m.y[k, l] for l in m.O) == b[k, e])
    if noise_model:                                     # linear error model y*_i = a_i * y_MCNN,i (eq. 7b)
        m.a_gain = pyo.Var(m.O, bounds=(0.5, 1.5), initialize=1.0)
        for l in m.O:
            if l not in gain_on:
                m.a_gain[l].fix(1.0)                    # no error model for this sensor
        y_star = lambda k, l: m.a_gain[l] * m.y[k, l]
    else:
        y_star = lambda k, l: m.y[k, l]
    m.obj = pyo.Objective(expr=sum(Rinv[l] * (Y[k, l] - y_star(k, l)) ** 2 for k in m.K for l in m.O)
                          + sum(Rinv[l] * (m.y[k, l] - m.ynn[k, l]) ** 2 for k in m.K for l in m.O) + reg * m.reg)
    res = ipopt.solve(m)
    out = {"w": get_w(m), "y": values(m, m.y), "status": str(res.solver.termination_condition)}
    if noise_model:
        out["gain"] = np.array([pyo.value(m.a_gain[l]) for l in m.O])
    return out


t0 = time.perf_counter()
mcnn = train_mcnn(U_train, Y_train, w_nn)
print(f"MCNN training: {mcnn['status']} ({time.perf_counter() - t0:.1f} s)")
print("max %% atom-balance error of y_MCNN on training data: C = %.1e, O = %.1e" % tuple(
    balance_error_pct(mcnn["y"], U_train).max(0)))
```

```
MCNN training: optimal (0.2 s)
max % atom-balance error of y_MCNN on training data: C = 2.1e-14, O = 1.4e-14
```

## 6. MCNN forward problem

At a new input the optimal NN is evaluated and its outputs are reconciled (eq. 8): the smallest $$R^{-1}$$-weighted
change that makes them conserve mass. With linear balances this is exactly the projection of Notebook 3.1, so it has a
closed form; we still solve it with Ipopt to mirror the general (nonlinear) algorithm.

```python
def forward_mcnn(w, U):
    Z = nn_np(w, U)
    m = pyo.ConcreteModel()
    m.K, m.O = pyo.RangeSet(0, len(U) - 1), pyo.RangeSet(0, NO - 1)
    m.y = pyo.Var(m.K, m.O, initialize=lambda m, k, l: Z[k, l])
    b = b_of(U)
    m.mass = pyo.Constraint(m.K, pyo.RangeSet(0, 1), rule=lambda m, k, e: sum(E_ind[e, l] * m.y[k, l] for l in m.O) == b[k, e])
    m.obj = pyo.Objective(expr=sum(Rinv[l] * (m.y[k, l] - Z[k, l]) ** 2 for k in m.K for l in m.O))
    ipopt.solve(m)
    return values(m, m.y)


def report(models, U, Y):
    print(f"{'Model':30s}" + "".join(f"{'RMSE ' + n.strip('$').replace('_', ''):>9s}" for n in names)
          + f"{'max %C err':>12s}{'max %O err':>12s}")
    for name, Yh in models.items():
        e = np.sqrt(np.mean((Yh - Y) ** 2, axis=0))
        pc = balance_error_pct(Yh, U).max(0)
        print(f"{name:30s}" + "".join(f"{v:9.3f}" for v in e) + f"{pc[0]:12.1e}{pc[1]:12.1e}")


Y_mcnn = forward_mcnn(mcnn["w"], U_test)
report({"NN w/o mass constraints": nn_np(w_nn, U_test), "MCNN (forward problem)": Y_mcnn}, U_test, Y_test)
```

```
Model                           RMSE CA  RMSE CB  RMSE CC  RMSE CD  RMSE CW  max %C err  max %O err
NN w/o mass constraints           0.064    0.078    0.071    0.016    0.212     6.8e+00     1.1e+00
MCNN (forward problem)            0.033    0.073    0.094    0.019    0.141     3.1e-14     1.4e-14
```

```python
caf = 8.0
Ug = np.column_stack([Dg, caf * np.ones_like(Dg)])
fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
for a_, j in zip(ax[:2], [1, 2]):
    a_.plot(Dg, vdv_ss(Ug)[:, j], "k", lw=2, label="truth")
    a_.plot(Dg, nn_np(w_nn, Ug)[:, j], "r--", label="NN w/o constraints")
    a_.plot(Dg, forward_mcnn(mcnn["w"], Ug)[:, j], "c-", label="MCNN")
    a_.set(xlabel="$D$ (1/min)", ylabel=names[j] + " (mol/L)", title=f"$C_{{Af}}$ = {caf} mol/L")
ax[2].plot(Dg, balance_error_pct(nn_np(w_nn, Ug), Ug)[:, 0], "r--", label="NN w/o constraints")
ax[2].plot(Dg, balance_error_pct(forward_mcnn(mcnn["w"], Ug), Ug)[:, 0] + 1e-16, "c-", label="MCNN")
ax[2].set(xlabel="$D$ (1/min)", ylabel="% error, carbon balance", yscale="log", title="Mass conservation")
ax[0].legend()
ax[2].legend()
plt.tight_layout()
plt.show()
```

<figure><img src="../figures/notebooks/4_1_steady_state_mcnn_2.png" alt=""><figcaption></figcaption></figure>

**Observations.** The MCNN conserves C and O (and therefore H) to machine precision at *every* new input, although it
was trained on data that violate the balances. Conservation alone does **not** remove the constant bias of the $$C_B$$
sensor, however: the reconciliation spreads the inconsistency over all outputs according to $$R^{-1}$$, and the MCNN
converges to a **minimum-bias** solution given the constraints, the NN structure and the data. Section 7 shows how an
explicit error model lets the constraints identify systematic sensor errors.

## 7. Biased sensors and a parametric noise model

Suppose now that two analyzers have **gain errors** (their reading is proportional to, but not equal to, the truth):
the $$C_B$$ sensor reads 12% high and the $$C_D$$ sensor 10% low. A purely data-driven model cannot tell a gain error from
the process behaviour. With mass constraints it partly can, because the balances fix the scale of the reconciled
outputs. Following eq. (7) of the paper, we add a linear error model $$y^*_i(k)=a_i\,y_{MCNN,i}(k)$$: the measurements
are fitted by $$y^*$$ while the physics is imposed on $$y_{MCNN}$$:

$$
\min_{y_{MCNN},\theta,a}\ \sum_k \big(y_{tar}(k)-y^*(k)\big)^\top R^{-1}\big(y_{tar}(k)-y^*(k)\big)
 + \sum_k \big(y_{MCNN}(k)-y_{NN}(k)\big)^\top R^{-1}\big(y_{MCNN}(k)-y_{NN}(k)\big)
\quad\text{s.t.}\quad y^*_i(k)=a_i\,y_{MCNN,i}(k),\ \text{NN},\ \text{mass balances.}
$$

**Identifiability.** Only two independent balances are available, so the data cannot determine a gain for *every*
sensor. We therefore compare a few candidate error models: none, a gain on $$C_B$$ only, gains on $$C_B$$ and $$C_D$$, and
gains on all five sensors.

```python
gain_true = np.array([1.0, 1.12, 1.0, 0.90, 1.0])
Y_gain = gain_true * Y_true_train + sigma * np.random.default_rng(7).normal(size=(N, 5))
w_nn_g, _ = train_unconstrained(U_train, Y_gain)

candidates = {"no noise model": [], "gain on C_B": [1], "gains on C_B, C_D": [1, 3], "gains on all sensors": [0, 1, 2, 3, 4]}
fits = {}
for name, idx in candidates.items():
    fits[name] = train_mcnn(U_train, Y_gain, w_nn_g, noise_model=bool(idx), gain_on=idx)
    if idx:
        print(f"{name:22s} estimated gains: {np.round(fits[name]['gain'], 3)}")
print(f"{'true gains':22s}                  {gain_true}\n")
report({"NN w/o mass constraints": nn_np(w_nn_g, U_test),
        **{"MCNN, " + k: forward_mcnn(v["w"], U_test) for k, v in fits.items()}}, U_test, Y_test)
```

```
gain on C_B            estimated gains: [1.    0.949 1.    1.    1.   ]
```

```
gains on C_B, C_D      estimated gains: [1.    1.111 1.    0.891 1.   ]
```

```
gains on all sensors   estimated gains: [0.96  1.356 1.001 0.868 0.996]
true gains                              [1.   1.12 1.   0.9  1.  ]
```

```
Model                           RMSE CA  RMSE CB  RMSE CC  RMSE CD  RMSE CW  max %C err  max %O err
NN w/o mass constraints           0.035    0.116    0.082    0.087    0.234     3.0e+00     9.7e-01
MCNN, no noise model              0.046    0.125    0.098    0.074    0.178     3.3e-14     1.4e-14
MCNN, gain on C_B                 0.027    0.176    0.101    0.081    0.192     3.2e-14     1.4e-14
MCNN, gains on C_B, C_D           0.025    0.032    0.102    0.035    0.174     3.3e-14     1.4e-14
MCNN, gains on all sensors        0.121    0.162    0.103    0.051    0.277     3.2e-14     1.4e-14
```

**Which noise model?** The paper selects among candidate error models with the corrected Akaike information criterion
$$\mathrm{AICc}=-2\ln L+2p+\frac{2p(p+1)}{n-p-1}$$, where $$p$$ counts the parameters (NN weights plus error-model
parameters) and $$n$$ the number of measurements; lower is better. With Gaussian errors of known $$\sigma$$,
$$-2\ln L$$ equals the weighted sum of squared residuals up to a constant. AICc uses only the training data — the
truth is not needed to make the choice.

```python
def aicc(Y, Yfit, n_par):
    n = Y.size
    return np.sum(((Y - Yfit) / sigma) ** 2) + 2 * n_par + 2 * n_par * (n_par + 1) / (n - n_par - 1)


p_nn = NH * NI + NH + NO * NH + NO
for name, idx in candidates.items():
    f = fits[name]
    y_star = (f["gain"] if idx else 1.0) * f["y"]
    print(f"AICc, {name:22s}: {aicc(Y_gain, y_star, p_nn + len(idx)):8.1f}")
```

```
AICc, no noise model        :    285.5
AICc, gain on C_B           :    269.8
AICc, gains on C_B, C_D     :    231.0
AICc, gains on all sensors  :    245.7
```

## 8. Takeaways

* Atom balances written with boundary measurements are **linear** equality constraints; check their rank first.
* The MCNN training problem estimates NN weights and reconciled outputs **simultaneously**; the forward problem keeps
  the reconciliation block so that conservation holds at new inputs too.
* With constraints, systematic sensor errors become (partly) identifiable. The number of independent balances limits
  how many error-model parameters can be estimated; candidate error models can be compared with AICc using only the
  training data.

## 9. Exercises

1. Remove the bias and noise (case "no noise" of the paper). Is the NN without constraints conservative? Why not?
2. Keep the redundant H balance in the constraints. Does Ipopt still converge? Look at its output (`print_level=5`).
3. Replace the linear noise model by an affine one, $$y^*_i=a_iy_{MCNN,i}+c_i$$. Is it identifiable? Compare AICc values.
