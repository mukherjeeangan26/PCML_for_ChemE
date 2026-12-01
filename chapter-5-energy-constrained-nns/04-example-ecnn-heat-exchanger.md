# Example 5.1: ECNN for lumped and distributed heat exchangers

This page is the worked example of the chapter. All code is from the notebook [`5_1_ecnn_heat_exchanger.ipynb`](https://github.com/mukherjeeangan26/PCML_for_ChemE/blob/main/notebooks/5_1_ecnn_heat_exchanger.ipynb), which runs in Google Colab with one click:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mukherjeeangan26/PCML_for_ChemE/blob/main/notebooks/5_1_ecnn_heat_exchanger.ipynb)



A compact Python version of the energy-constrained neural network (ECNN) of [Mukherjee and Bhattacharyya (2024a)](../references.md)
(original codes: [Steady_Dynamic_ECNN](https://github.com/mukherjeeangan26/Steady_Dynamic_ECNN)). The paper's first
case study is an adiabatic superheater/reheater; here we use a gas–gas exchanger with the same structure.

**What is new compared with mass constraints?** Energy balances are usually **nonlinear** in the outputs because
enthalpy is a nonlinear function of temperature. And for a **distributed** unit, one balance per control volume
(using local measurements) constrains the internal profile too.

**What you will do**
1. Write enthalpy balances with temperature-dependent heat capacities, using only boundary/local measurements.
2. Train a lumped ECNN (overall balance) and a distributed ECNN (one balance per section) with Ipopt.
3. Compare with an unconstrained NN on accuracy and energy conservation in the forward problem.

**Runtime:** about 1 min. **Tools:** Pyomo, Ipopt, NumPy, SciPy.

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

SEED = 6
plt.rcParams.update({"font.family": "serif", "axes.labelsize": 12, "axes.titlesize": 12,
                     "legend.fontsize": 9, "xtick.labelsize": 10, "ytick.labelsize": 10})
```

## 1. The exchanger and its data

A hot gas (mass flow $$m_h$$, inlet $$T_{h,in}$$) heats a cold stream ($$m_c$$, $$T_{c,in}$$) in co-current flow; no heat is
lost, generated or converted. Heat capacities depend on temperature, $$c_{p}(T)=a+bT$$, so the specific enthalpies are
quadratic, $$h(T)=aT+\tfrac b2T^2$$. The "plant" is a distributed model integrated along the normalized length
$$x\in[0,1]$$:

$$
m_h\,c_{p,h}(T_h)\frac{dT_h}{dx}=-UA\,(T_h-T_c),\qquad m_c\,c_{p,c}(T_c)\frac{dT_c}{dx}=UA\,(T_h-T_c).
$$

Thermocouples measure the temperatures at the outlet **and** at two intermediate positions ($$x=1/3,\,2/3$$), so the
exchanger can be split into three control volumes. Measurements carry Gaussian noise (2 K) and the hot-outlet
thermocouple has a constant bias of +4 K.

```python
a_h, b_h = 0.90, 2.5e-4          # kJ/(kg K), kJ/(kg K^2)
a_c, b_c = 1.60, 8.0e-4
UA = 4.0                          # kW/K
h_h = lambda T: a_h * T + 0.5 * b_h * T**2
h_c = lambda T: a_c * T + 0.5 * b_c * T**2


def exchanger(u):
    mh, mc, Thi, Tci = u
    f = lambda x, T: [-UA * (T[0] - T[1]) / (mh * (a_h + b_h * T[0])), UA * (T[0] - T[1]) / (mc * (a_c + b_c * T[1]))]
    sol = solve_ivp(f, (0, 1), [Thi, Tci], t_eval=[1 / 3, 2 / 3, 1.0], rtol=1e-11, atol=1e-10)
    return np.concatenate([sol.y[0], sol.y[1]])          # Th1, Th2, Th3(out), Tc1, Tc2, Tc3(out)


lo, hi = np.array([1.0, 1.0, 700.0, 350.0]), np.array([3.0, 3.0, 900.0, 450.0])
sample = lambda n, rng: lo + (hi - lo) * rng.uniform(size=(n, 4))
truth = lambda U: np.array([exchanger(u) for u in U])

rng = np.random.default_rng(SEED)
N = 30
U_train = sample(N, rng)
Y_true_train = truth(U_train)
noise_sd, bias = 2.0, np.array([0, 0, 4.0, 0, 0, 0])
Y_train = Y_true_train + bias + noise_sd * rng.normal(size=Y_true_train.shape)
U_test = sample(400, np.random.default_rng(321))
Y_test = truth(U_test)
```

## 2. Energy balances from measured variables

Lumped (overall) balance, as eq. (13) of the paper with temperature-dependent enthalpies:

$$
h_E(u,y)=m_h\big[h_h(T_{h,in})-h_h(T_{h,out})\big]-m_c\big[h_c(T_{c,out})-h_c(T_{c,in})\big]=0 .
$$

Distributed model: the same balance for **each** control volume $$s=1,2,3$$ between measurement positions $$s-1$$ and $$s$$
(position 0 is the inlet). The three section balances add up to the overall one. All are quadratic in the outputs.

```python
def section_residuals(U, Y):
    """Energy-balance residual (kW) of the three sections; Y columns: Th1, Th2, Th3, Tc1, Tc2, Tc3."""
    mh, mc = U[:, 0], U[:, 1]
    Th = np.column_stack([U[:, 2], Y[:, :3]])
    Tc = np.column_stack([U[:, 3], Y[:, 3:]])
    return mh[:, None] * (h_h(Th[:, :-1]) - h_h(Th[:, 1:])) - mc[:, None] * (h_c(Tc[:, 1:]) - h_c(Tc[:, :-1]))


def overall_residual(U, Th_out, Tc_out):
    return U[:, 0] * (h_h(U[:, 2]) - h_h(Th_out)) - U[:, 1] * (h_c(Tc_out) - h_c(U[:, 3]))


duty = lambda U, Th_out: U[:, 0] * (h_h(U[:, 2]) - h_h(Th_out))
print("true data, max |section residual| (kW):", np.abs(section_residuals(U_train, Y_true_train)).max())
print("measured data, max |overall residual| (kW):", np.abs(overall_residual(U_train, Y_train[:, 2], Y_train[:, 5])).max().round(1),
      f" (duties are {duty(U_train, Y_true_train[:, 2]).min():.0f}-{duty(U_train, Y_true_train[:, 2]).max():.0f} kW)")
```

```
true data, max |section residual| (kW): 2.0346249129943317e-09
measured data, max |overall residual| (kW): 40.0  (duties are 330-860 kW)
```

## 3. A small Pyomo toolkit: NN equations, unconstrained fit, ECNN training and forward problems

Exactly the algorithm of Chapter 4; only the constraint function changes. `cons(m, k, y)` returns the list of
equality constraints for observation `k` in terms of the output variables `y[k, l]`.

<details>

<summary>Show code (81 lines)</summary>

```python
ipopt = pyo.SolverFactory("ipopt")
ipopt.options.update({"max_iter": 3000, "tol": 1e-8, "print_level": 0})
reg = 1.0


class PyomoMLP:
    """One-hidden-layer sigmoid network with min-max scaling; inputs/outputs in physical units."""

    def __init__(self, U, Y, n_hidden):
        self.u_min, self.u_rng = U.min(0), U.max(0) - U.min(0)
        self.y_min, self.y_rng = Y.min(0) - 0.1 * np.ptp(Y, 0), 1.2 * np.ptp(Y, 0)
        self.NI, self.NH, self.NO = U.shape[1], n_hidden, Y.shape[1]
        r = np.random.default_rng(SEED)
        self.w = [r.normal(size=(self.NH, self.NI)), np.zeros(self.NH), 0.3 * r.normal(size=(self.NO, self.NH)), np.zeros(self.NO)]

    def np(self, U, w=None):
        w = self.w if w is None else w
        a = 1 / (1 + np.exp(-(((U - self.u_min) / self.u_rng) @ w[0].T + w[1])))
        return self.y_min + self.y_rng * (a @ w[2].T + w[3])

    def add(self, m, U):
        Us = (U - self.u_min) / self.u_rng
        w = self.w
        m.K, m.I, m.H, m.O = (pyo.RangeSet(0, len(U) - 1), pyo.RangeSet(0, self.NI - 1),
                              pyo.RangeSet(0, self.NH - 1), pyo.RangeSet(0, self.NO - 1))
        m.W1 = pyo.Var(m.H, m.I, bounds=(-10, 10), initialize=lambda m, j, i: w[0][j, i])
        m.b1 = pyo.Var(m.H, bounds=(-10, 10), initialize=lambda m, j: w[1][j])
        m.W2 = pyo.Var(m.O, m.H, bounds=(-10, 10), initialize=lambda m, l, j: w[2][l, j])
        m.b2 = pyo.Var(m.O, bounds=(-10, 10), initialize=lambda m, l: w[3][l])
        Z0 = self.np(U)
        m.a = pyo.Var(m.K, m.H, initialize=0.5)
        m.ynn = pyo.Var(m.K, m.O, initialize=lambda m, k, l: Z0[k, l])
        m.c_hid = pyo.Constraint(m.K, m.H, rule=lambda m, k, j: m.a[k, j] == 1 / (1 + pyo.exp(
            -(sum(m.W1[j, i] * Us[k, i] for i in m.I) + m.b1[j]))))
        m.c_out = pyo.Constraint(m.K, m.O, rule=lambda m, k, l: m.ynn[k, l] == self.y_min[l] + self.y_rng[l] * (
            sum(m.W2[l, j] * m.a[k, j] for j in m.H) + m.b2[l]))
        m.reg = sum(m.W1[j, i] ** 2 for j in m.H for i in m.I) + sum(m.W2[l, j] ** 2 for l in m.O for j in m.H)

    def store(self, m):
        self.w = [np.array([[pyo.value(m.W1[j, i]) for i in m.I] for j in m.H]), np.array([pyo.value(m.b1[j]) for j in m.H]),
                  np.array([[pyo.value(m.W2[l, j]) for j in m.H] for l in m.O]), np.array([pyo.value(m.b2[l]) for l in m.O])]


def fit_unconstrained(net, U, Y, Rinv):
    m = pyo.ConcreteModel()
    net.add(m, U)
    m.obj = pyo.Objective(expr=sum(Rinv[l] * (Y[k, l] - m.ynn[k, l]) ** 2 for k in m.K for l in m.O) + reg * m.reg)
    ipopt.solve(m)
    net.store(m)


def fit_constrained(net, U, Y, Rinv, cons):
    """Training (inverse) problem: NN + reconciliation block with hard equality constraints, solved simultaneously."""
    m = pyo.ConcreteModel()
    net.add(m, U)
    Z0 = net.np(U)
    m.y = pyo.Var(m.K, m.O, initialize=lambda m, k, l: Z0[k, l])
    m.phys = pyo.ConstraintList()
    for k in m.K:
        for c in cons(m, k, m.y):
            m.phys.add(c)
    m.obj = pyo.Objective(expr=sum(Rinv[l] * (Y[k, l] - m.y[k, l]) ** 2 for k in m.K for l in m.O)
                          + sum(Rinv[l] * (m.y[k, l] - m.ynn[k, l]) ** 2 for k in m.K for l in m.O) + reg * m.reg)
    res = ipopt.solve(m)
    net.store(m)
    return str(res.solver.termination_condition)


def forward(net, U, Rinv, cons):
    """Forward problem: reconcile the NN outputs at new inputs with the same constraints."""
    Z = net.np(U)
    m = pyo.ConcreteModel()
    m.K, m.O = pyo.RangeSet(0, len(U) - 1), pyo.RangeSet(0, Z.shape[1] - 1)
    m.y = pyo.Var(m.K, m.O, initialize=lambda m, k, l: Z[k, l])
    m.phys = pyo.ConstraintList()
    for k in m.K:
        for c in cons(m, k, m.y):
            m.phys.add(c)
    m.obj = pyo.Objective(expr=sum(Rinv[l] * (m.y[k, l] - Z[k, l]) ** 2 for k in m.K for l in m.O))
    ipopt.solve(m)
    return np.array([[pyo.value(m.y[k, l]) for l in m.O] for k in m.K])
```

</details>

## 4. Lumped ECNN (outlet temperatures only)

Inputs $$(m_h,m_c,T_{h,in},T_{c,in})$$, outputs $$(T_{h,out},T_{c,out})$$, one nonlinear equality per observation.

```python
def lumped_cons(U):
    def cons(m, k, y):
        mh, mc, Thi, Tci = U[k]
        return [mh * (h_h(Thi) - h_h(y[k, 0])) == mc * (h_c(y[k, 1]) - h_c(Tci))]
    return cons


Yl_train = Y_train[:, [2, 5]]
Rinv_l = np.ones(2) / noise_sd**2
t0 = time.perf_counter()
nn_l = PyomoMLP(U_train, Yl_train, 6)
fit_unconstrained(nn_l, U_train, Yl_train, Rinv_l)
w_unc_l = [w.copy() for w in nn_l.w]
ecnn_l = PyomoMLP(U_train, Yl_train, 6)
ecnn_l.w = [w.copy() for w in w_unc_l]
status = fit_constrained(ecnn_l, U_train, Yl_train, Rinv_l, lumped_cons(U_train))
print(f"lumped ECNN training: {status} ({time.perf_counter() - t0:.1f} s)")

Yl_nn = nn_l.np(U_test)
Yl_ecnn = forward(ecnn_l, U_test, Rinv_l, lumped_cons(U_test))
Q_true = duty(U_test, Y_test[:, 2])
for name, Yh in [("NN w/o energy constraint", Yl_nn), ("Lumped ECNN", Yl_ecnn)]:
    e = np.sqrt(np.mean((Yh - Y_test[:, [2, 5]]) ** 2, axis=0))
    pct = 100 * np.abs(overall_residual(U_test, Yh[:, 0], Yh[:, 1])) / Q_true
    print(f"{name:26s} RMSE Th_out = {e[0]:5.2f} K, RMSE Tc_out = {e[1]:5.2f} K, max energy-balance error = {pct.max():.1e} %")
```

```
lumped ECNN training: optimal (1.1 s)
```

```
NN w/o energy constraint   RMSE Th_out =  5.24 K, RMSE Tc_out =  3.75 K, max energy-balance error = 1.4e+01 %
Lumped ECNN                RMSE Th_out =  3.31 K, RMSE Tc_out =  1.71 K, max energy-balance error = 2.0e-13 %
```

## 5. Distributed ECNN (local measurements, one balance per section)

The lumped model conserves energy at the boundaries but says nothing about the internal temperature profile. With the
intermediate thermocouples as additional outputs, the distributed ECNN imposes three section balances.

```python
def distributed_cons(U):
    def cons(m, k, y):
        mh, mc, Thi, Tci = U[k]
        Th = [Thi, y[k, 0], y[k, 1], y[k, 2]]
        Tc = [Tci, y[k, 3], y[k, 4], y[k, 5]]
        return [mh * (h_h(Th[s]) - h_h(Th[s + 1])) == mc * (h_c(Tc[s + 1]) - h_c(Tc[s])) for s in range(3)]
    return cons


Rinv_d = np.ones(6) / noise_sd**2
t0 = time.perf_counter()
nn_d = PyomoMLP(U_train, Y_train, 8)
fit_unconstrained(nn_d, U_train, Y_train, Rinv_d)
ecnn_d = PyomoMLP(U_train, Y_train, 8)
ecnn_d.w = [w.copy() for w in nn_d.w]
status = fit_constrained(ecnn_d, U_train, Y_train, Rinv_d, distributed_cons(U_train))
print(f"distributed ECNN training: {status} ({time.perf_counter() - t0:.1f} s)")

Yd_nn = nn_d.np(U_test)
Yd_ecnn = forward(ecnn_d, U_test, Rinv_d, distributed_cons(U_test))
for name, Yh in [("NN w/o energy constraints", Yd_nn), ("Distributed ECNN", Yd_ecnn)]:
    e = np.sqrt(np.mean((Yh - Y_test) ** 2))
    sec = np.abs(section_residuals(U_test, Yh)).max()
    print(f"{name:26s} RMSE (6 temperatures) = {e:5.2f} K, max |section residual| = {sec:.1e} kW")
```

```
distributed ECNN training: optimal (6.9 s)
```

```
NN w/o energy constraints  RMSE (6 temperatures) =  3.77 K, max |section residual| = 7.9e+01 kW
Distributed ECNN           RMSE (6 temperatures) =  2.01 K, max |section residual| = 1.4e-12 kW
```

```python
k = np.argmin(np.abs(U_test[:, 2] - 850) + 50 * np.abs(U_test[:, 0] - 2))   # one test case
x = [0, 1 / 3, 2 / 3, 1]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for Yh, sty, lab in [(Y_test[k], "ko-", "truth"), (Yd_nn[k], "rs--", "NN w/o constraints"), (Yd_ecnn[k], "c^-", "distributed ECNN")]:
    ax[0].plot(x, [U_test[k, 2], *Yh[:3]], sty, mfc="w", label=lab)
    ax[0].plot(x, [U_test[k, 3], *Yh[3:]], sty, mfc="w")
ax[0].set(xlabel="normalized position $x$", ylabel="T (K)", title="Temperature profiles (one test case)")
ax[0].legend()
for Yh, sty, lab in [(Yd_nn, "r", "NN w/o constraints"), (Yd_ecnn, "c", "distributed ECNN")]:
    r = np.abs(section_residuals(U_test, Yh)).ravel() + 1e-14
    ax[1].hist(np.log10(r), bins=30, color=sty, alpha=0.6, label=lab)
ax[1].set(xlabel=r"$\log_{10}$ |section energy residual| (kW)", ylabel="count", title="Energy conservation, test set")
ax[1].legend()
plt.tight_layout()
plt.show()
```

<figure><img src="../figures/notebooks/5_1_ecnn_heat_exchanger_1.png" alt=""><figcaption></figcaption></figure>

## 6. Takeaways

* Energy balances written with measured temperatures and known property models (here $$c_p(T)$$) are **nonlinear**
  equality constraints; Ipopt handles them with the same training/forward algorithm as mass balances.
* The lumped ECNN conserves energy at the boundaries for every input; the distributed ECNN does so for every
  control volume, which requires (and exploits) local measurements.
* Constant sensor bias is again redistributed rather than removed; noise models (Notebook 4.1) apply unchanged.

## 7. Exercises

1. Use a constant $$c_p$$ in the constraints while the plant has $$c_p(T)$$ (a wrong property model). How large is the
   resulting error? Compare with the error of the unconstrained NN.
2. Make the exchanger lose 3% of the hot-side duty to the surroundings. Which term must be added to the constraint?
3. Remove the intermediate thermocouples from the data but keep the section balances, treating $$T_{h,1},T_{h,2},    T_{c,1},T_{c,2}$$ as unmeasured outputs (drop their data-fit terms). Are they determined? Why not?
