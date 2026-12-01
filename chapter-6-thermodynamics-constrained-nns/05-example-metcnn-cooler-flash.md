# Example 6.1: METCNN for a cooler–flash system

This page is the worked example of the chapter. All code is from the notebook [`6_1_metcnn_cooler_flash.ipynb`](https://github.com/mukherjeeangan26/PCML_for_ChemE/blob/main/notebooks/6_1_metcnn_cooler_flash.ipynb), which runs in Google Colab with one click:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mukherjeeangan26/PCML_for_ChemE/blob/main/notebooks/6_1_metcnn_cooler_flash.ipynb)



A compact Python version of the METCNN of [Mukherjee and Bhattacharyya (2025)](../references.md) for its interconnected heat-exchanger–flash
case study. A hot methanol–water vapor is partially condensed in a cooler and separated in a flash drum. The state
between the two units (vapor fraction, compositions) cannot be measured, so the **cooler + flash are modeled as one
block**, with measurements only at its boundaries.

**Why thermodynamics?** With phase change, mass and energy balances admit infinitely many combinations of liquid and
vapor compositions. Only the vapor–liquid equilibrium (VLE) relations select the physically consistent one.

**What you will do**
1. Write mass (component and composition), energy and VLE constraints in terms of boundary measurements.
2. Train an unconstrained NN, a mass–energy-constrained NN (MECNN) and METCNNs with Ipopt.
3. **Select the thermodynamic model** among user-supplied candidates (ideal, symmetric and asymmetric Margules)
   with the outer-layer selection of the paper.

**Runtime:** about 2 min. **Tools:** Pyomo, Ipopt, NumPy, SciPy.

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
from scipy.optimize import fsolve
import pyomo.environ as pyo

SEED = 8
plt.rcParams.update({"font.family": "serif", "axes.labelsize": 12, "axes.titlesize": 12,
                     "legend.fontsize": 9, "xtick.labelsize": 10, "ytick.labelsize": 10})
names = ["$V$", "$L$", "$x_1$", "$x_2$", "$y_1$", "$y_2$", "$T$", "$Q$"]
```

## 1. Thermodynamic and property models

Components: methanol (1) and water (2) at $$P=1$$ atm. Vapor pressures from Antoine equations (mmHg, °C). Liquid
non-ideality from a two-parameter Margules model (illustrative parameters). Enthalpies are referenced to liquid at
298.15 K, with constant heat capacities and heats of vaporization (ideal mixing).

```python
P = 760.0                                                      # mmHg
antoine = np.array([[8.08097, 1582.271, 239.726], [8.07131, 1730.63, 233.426]])
cpL, cpV = np.array([81.0, 75.3]) * 1e-3, np.array([44.0, 33.6]) * 1e-3     # kJ/(mol K)
dHv, Tref = np.array([37.6, 44.0]), 298.15                     # kJ/mol, K
psat = lambda T: 10 ** (antoine[:, 0] - antoine[:, 1] / (T - 273.15 + antoine[:, 2]))


def ln_gamma(x1, A12, A21):
    """Two-parameter Margules model (A12 = A21: symmetric; both zero: ideal solution)."""
    x2 = 1 - x1
    return x2**2 * (A12 + 2 * (A21 - A12) * x1), x1**2 * (A21 + 2 * (A12 - A21) * x2)


thermo_candidates = {"k=1: ideal (Raoult)": (0.0, 0.0),
                     "k=2: symmetric Margules": (0.52, 0.52),
                     "k=3: two-parameter Margules": (0.58, 0.46)}
A_true = thermo_candidates["k=3: two-parameter Margules"]
hL = lambda T, x: (cpL * (T - Tref)) @ x
hV = lambda T, y: (dHv + cpV * (T - Tref)) @ y
```

## 2. The plant (unknown to the models) and its data

Inputs: feed flow $$F$$ (mol/s), feed methanol fraction $$z_1$$, feed (vapor) temperature $$T_{in}$$ (K) and cooling-water
flow $$F_c$$. Outputs: vapor and liquid flows $$V,L$$, compositions $$x_1,x_2,y_1,y_2$$, flash temperature $$T$$ and cooler
duty $$Q$$ (kW, computed from the cooling-water flow and temperatures). The cooler performance (how $$Q$$ depends on
$$F_c$$) is *not* known to the models — that is what the NN must learn.

<details>

<summary>Show code (34 lines)</summary>

```python
UAmax, Kc, Tcw = 60.0, 20.0, 300.0


def plant(u):
    F, z1, Tin, Fc = u
    z = np.array([z1, 1 - z1])

    def eqs(v):
        T, phi, x1 = v
        x = np.array([x1, 1 - x1])
        y = np.exp(ln_gamma(x1, *A_true)) * psat(T) / P * x
        Vv, Ll = F * phi, F * (1 - phi)
        Q = UAmax * Fc / (Fc + Kc) * (T - Tcw)
        return [z1 - (Vv * y[0] + Ll * x[0]) / F, y.sum() - 1, F * hV(Tin, z) - Vv * hV(T, y) - Ll * hL(T, x) - Q]

    T, phi, x1 = fsolve(eqs, [350.0, 0.5, 0.6 * z1], xtol=1e-12)
    x = np.array([x1, 1 - x1])
    y = np.exp(ln_gamma(x1, *A_true)) * psat(T) / P * x
    return np.array([F * phi, F * (1 - phi), x[0], x[1], y[0], y[1], T, UAmax * Fc / (Fc + Kc) * (T - Tcw)])


lo, hi = np.array([80.0, 0.3, 380.0, 20.0]), np.array([120.0, 0.7, 420.0, 80.0])
sample = lambda n, rng: lo + (hi - lo) * rng.uniform(size=(n, 4))
truth = lambda U: np.array([plant(u) for u in U])

sigma = np.array([1.0, 1.0, 0.01, 0.01, 0.01, 0.01, 0.5, 20.0])
rng = np.random.default_rng(SEED)
N = 40
U_train = sample(N, rng)
Y_true_train = truth(U_train)
Y_train = Y_true_train + sigma * rng.normal(size=Y_true_train.shape)
U_test = sample(300, np.random.default_rng(77))
Y_test = truth(U_test)
print("vapor fraction range (test):", (Y_test[:, 0] / U_test[:, 0]).min().round(2), "-", (Y_test[:, 0] / U_test[:, 0]).max().round(2))
```

</details>

```
vapor fraction range (test): 0.27 - 0.72
```

## 3. Constraints

**Mass** (component balances and compositions, the analogue of eqs. 11–14 of the paper):

$$
F z_i = V y_i + L x_i\ (i=1,2),\qquad \textstyle\sum_i x_i = 1,\qquad \sum_i y_i=1 .
$$

**Energy** (eq. 15): $$\;F\,H_V(T_{in},z) = V\,H_V(T,y) + L\,h_L(T,x) + Q$$.

**Thermodynamics** (VLE, eq. 17): $$\;y_i\,P = \gamma_i^{(k)}(x,T)\,x_i\,P_i^{sat}(T)$$, $$i=1,2$$, for candidate model $$k$$.

Eight outputs and seven equalities: the data must determine **one** direction (how much the cooler condenses).
Without the VLE constraints three directions are free and compositions are not tied to temperature.

<details>

<summary>Show code (49 lines)</summary>

```python
LN10 = np.log(10.0)


def me_cons(U):
    """Mass + energy constraints (MECNN)."""
    def cons(m, k, y):
        F, z1, Tin, Fc = U[k]
        z = np.array([z1, 1 - z1])
        HV = lambda T, yy: sum((dHv[i] + cpV[i] * (T - Tref)) * yy[i] for i in range(2))
        HL = lambda T, xx: sum(cpL[i] * (T - Tref) * xx[i] for i in range(2))
        return [F * z[0] == y[k, 0] * y[k, 4] + y[k, 1] * y[k, 2],
                F * z[1] == y[k, 0] * y[k, 5] + y[k, 1] * y[k, 3],
                y[k, 2] + y[k, 3] == 1, y[k, 4] + y[k, 5] == 1,
                (F * hV(Tin, z) - y[k, 0] * HV(y[k, 6], [y[k, 4], y[k, 5]])
                 - y[k, 1] * HL(y[k, 6], [y[k, 2], y[k, 3]]) - y[k, 7]) / 100 == 0,
                y[k, 0] >= 0, y[k, 1] >= 0, y[k, 2] >= 0, y[k, 3] >= 0, y[k, 4] >= 0, y[k, 5] >= 0,
                y[k, 6] >= 320, y[k, 6] <= 380]
    return cons


def met_cons(U, A12, A21):
    """Mass + energy + VLE with candidate activity model (METCNN)."""
    def cons(m, k, y):
        x1, x2, T = y[k, 2], y[k, 3], y[k, 6]
        lg1 = x2**2 * (A12 + 2 * (A21 - A12) * x1)
        lg2 = x1**2 * (A21 + 2 * (A12 - A21) * x2)
        ps = [pyo.exp(LN10 * (antoine[i, 0] - antoine[i, 1] / (T - 273.15 + antoine[i, 2]))) for i in range(2)]
        return me_cons(U)(m, k, y) + [y[k, 4] * P == pyo.exp(lg1) * x1 * ps[0],
                                       y[k, 5] * P == pyo.exp(lg2) * x2 * ps[1]]
    return cons


def violations(U, Y, A=A_true):
    """Max absolute violation of mass (mol/s), energy (kW) and VLE (in y units) constraints."""
    F, z1, Tin = U[:, 0], U[:, 1], U[:, 2]
    z = np.column_stack([z1, 1 - z1])
    x, yv, T = Y[:, 2:4], Y[:, 4:6], Y[:, 6]
    mass = np.max(np.abs(np.column_stack([F[:, None] * z - Y[:, [0]] * yv - Y[:, [1]] * x, x.sum(1) - 1, yv.sum(1) - 1])))
    HV = (dHv + cpV * (T[:, None] - Tref) * 1).__mul__(yv).sum(1)
    energy = np.max(np.abs(F * ((dHv + cpV * (Tin[:, None] - Tref)) * z).sum(1) - Y[:, 0] * HV
                           - Y[:, 1] * (cpL * (T[:, None] - Tref) * x).sum(1) - Y[:, 7]))
    lg = np.column_stack(ln_gamma(x[:, 0], *A))
    ps = np.array([psat(t) for t in T])
    vle = np.max(np.abs(yv - np.exp(lg) * x * ps / P))
    return mass, energy, vle


print("violations of TRUE data     (mass, energy, VLE):", ["%.1e" % v for v in violations(U_train, Y_true_train)])
print("violations of MEASURED data (mass, energy, VLE):", ["%.1e" % v for v in violations(U_train, Y_train)])
```

</details>

```
violations of TRUE data     (mass, energy, VLE): ['5.4e-13', '5.7e-11', '2.2e-16']
violations of MEASURED data (mass, energy, VLE): ['2.6e+00', '1.1e+02', '5.2e-02']
```

## 4. Pyomo toolkit (as in Chapter 5, with an optional initial guess for the reconciled outputs)

<details>

<summary>Show code (82 lines)</summary>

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


def fit_constrained(net, U, Y, Rinv, cons, y_init=None):
    """Training (inverse) problem: NN + reconciliation block with hard equality constraints, solved simultaneously."""
    m = pyo.ConcreteModel()
    net.add(m, U)
    Z0 = net.np(U) if y_init is None else y_init
    m.y = pyo.Var(m.K, m.O, initialize=lambda m, k, l: Z0[k, l])
    m.phys = pyo.ConstraintList()
    for k in m.K:
        for c in cons(m, k, m.y):
            m.phys.add(c)
    m.obj = pyo.Objective(expr=sum(Rinv[l] * (Y[k, l] - m.y[k, l]) ** 2 for k in m.K for l in m.O)
                          + sum(Rinv[l] * (m.y[k, l] - m.ynn[k, l]) ** 2 for k in m.K for l in m.O) + reg * m.reg)
    res = ipopt.solve(m)
    net.store(m)
    net.obj = pyo.value(m.obj)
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

## 5. Train the models

Strategy for the strongly nonlinear VLE constraints: train the unconstrained NN, solve the **forward problem** with
the METCNN constraints at the training inputs to obtain a *feasible* starting point for the reconciled outputs, then
solve the METCNN training problem from there.

```python
Rinv = 1.0 / sigma**2
t0 = time.perf_counter()
nn = PyomoMLP(U_train, Y_train, 6)
fit_unconstrained(nn, U_train, Y_train, Rinv)
print(f"unconstrained NN: {time.perf_counter() - t0:.1f} s")


def train_pc(cons_of):
    net = PyomoMLP(U_train, Y_train, 6)
    net.w = [w.copy() for w in nn.w]
    y0 = forward(net, U_train, Rinv, cons_of(U_train))            # feasible initial guess
    status = fit_constrained(net, U_train, Y_train, Rinv, cons_of(U_train), y_init=y0)
    return net, status


t0 = time.perf_counter()
mecnn, st = train_pc(me_cons)
print(f"MECNN: {st} ({time.perf_counter() - t0:.1f} s)")
metcnn = {}
for name, (A12, A21) in thermo_candidates.items():
    t0 = time.perf_counter()
    cons_of = lambda U, A12=A12, A21=A21: met_cons(U, A12, A21)
    net, st = train_pc(cons_of)
    metcnn[name] = (net, cons_of)
    print(f"METCNN, {name:28s}: {st}, training objective = {net.obj:8.1f} ({time.perf_counter() - t0:.1f} s)")
```

```
unconstrained NN: 23.9 s
```

```
MECNN: optimal (5.2 s)
```

```
METCNN, k=1: ideal (Raoult)         : optimal, training objective =   3447.1 (4.8 s)
```

```
METCNN, k=2: symmetric Margules     : optimal, training objective =    358.3 (4.2 s)
```

```
METCNN, k=3: two-parameter Margules : optimal, training objective =    348.4 (5.7 s)
```

## 6. Selecting the thermodynamic model

The paper writes the choice among $$K$$ candidate models as a disjunction,
$$h_{T}^{(1)}=0\ \vee\ h_{T}^{(2)}=0\ \vee\dots\vee\ h_{T}^{(K)}=0$$, i.e., an outer integer decision on top of the training
problem. With a handful of candidates, the simplest solution is enumeration: train one METCNN per candidate and keep
the one with the smallest training objective (all candidates have the same number of parameters, so this agrees with
AICc). Only training data are used.

```python
best = min(metcnn, key=lambda k: metcnn[k][0].obj)
print("selected thermodynamic model:", best)
```

```
selected thermodynamic model: k=3: two-parameter Margules
```

## 7. Forward problem on unseen inputs

```python
preds = {"NN w/o constraints": nn.np(U_test), "MECNN (mass + energy)": forward(mecnn, U_test, Rinv, me_cons(U_test))}
for name, (net, cons_of) in metcnn.items():
    preds["METCNN " + name[:3]] = forward(net, U_test, Rinv, cons_of(U_test))

print(f"{'Model':24s}" + "".join(f"{'RMSE ' + n.strip('$').replace('_', ''):>9s}" for n in names)
      + f"{'mass':>9s}{'energy':>9s}{'VLE':>9s}")
for name, Yh in preds.items():
    e = np.sqrt(np.mean((Yh - Y_test) ** 2, axis=0))
    v = violations(U_test, Yh)
    print(f"{name:24s}" + "".join(f"{val:9.3f}" for val in e) + "".join(f"{val:9.1e}" for val in v))
print("(V, L in mol/s; T in K; Q in kW. Violations: max |residual| in mol/s, kW and mole fraction.)")
```

```
Model                      RMSE V   RMSE L  RMSE x1  RMSE x2  RMSE y1  RMSE y2   RMSE T   RMSE Q     mass   energy      VLE
NN w/o constraints          0.782    0.648    0.012    0.011    0.012    0.008    0.349   22.286  4.6e+00  1.9e+02  1.2e-01
MECNN (mass + energy)       0.523    0.523    0.006    0.006    0.005    0.005    0.240   20.178  1.4e-14  1.4e-12  7.0e-02
METCNN k=1                  0.915    0.915    0.025    0.025    0.021    0.021    3.570   17.232  1.4e-14  1.8e-12  1.9e-01
METCNN k=2                  0.473    0.473    0.003    0.003    0.002    0.002    0.090   17.940  1.4e-14  1.8e-12  1.2e-02
METCNN k=3                  0.454    0.454    0.002    0.002    0.001    0.001    0.057   17.908  1.4e-14  2.0e-12  2.3e-15
(V, L in mol/s; T in K; Q in kW. Violations: max |residual| in mol/s, kW and mole fraction.)
```

```python
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
plot_models = [("NN w/o constraints", "rs"), ("MECNN (mass + energy)", "b^"), ("METCNN k=3", "co")]
for name, sty in plot_models:
    Yh = preds[name]
    ax[0].plot(Y_test[:, 4], Yh[:, 4], sty, ms=3, mfc="none", label=name)
    K_pred = Yh[:, 4] / Yh[:, 2]
    K_vle = np.exp(ln_gamma(Yh[:, 2], *A_true)[0]) * np.array([psat(t)[0] for t in Yh[:, 6]]) / P
    ax[1].plot(K_vle, K_pred, sty, ms=3, mfc="none", label=name)
x_grid = np.linspace(0, 1, 101)
ax[0].plot([0.4, 0.85], [0.4, 0.85], "k-", lw=1)
ax[0].set(xlabel="true $y_1$", ylabel="predicted $y_1$", title="Vapor composition (test)")
ax[1].plot([1.3, 3.5], [1.3, 3.5], "k-", lw=1)
ax[1].set(xlabel=r"$K_1$ from VLE model at predicted $T,x$", ylabel=r"predicted $K_1=y_1/x_1$", title="Thermodynamic consistency")
obj = [metcnn[k][0].obj for k in thermo_candidates]
ax[2].bar(["ideal", "sym.\nMargules", "2-par.\nMargules"], obj, color=["0.7", "0.7", "tab:cyan"])
ax[2].set(ylabel="training objective (log scale)", yscale="log", title="Thermodynamic model selection")
ax[0].legend(fontsize=8)
plt.tight_layout()
plt.show()
```

<figure><img src="../figures/notebooks/6_1_metcnn_cooler_flash_1.png" alt=""><figcaption></figcaption></figure>

## 8. Takeaways

* When units cannot be measured individually, group them and write constraints at the boundaries of the group
  (interconnected METCNN).
* Mass and energy constraints alone leave the phase compositions free: the MECNN conserves mass and energy but its
  predicted K-values are not consistent with any VLE model. Adding VLE constraints fixes this and leaves only one
  direction for the data to determine.
* Hard constraints are only as good as the physics they encode. Enumerating candidate thermodynamic models and
  comparing the training objectives selects the model supported by the data — here, the two-parameter Margules model
  used to generate the data.

## 9. Exercises

1. Remove the energy balance from the METCNN. Which output deteriorates, and why?
2. Add a fourth candidate with a 20% error in both Margules parameters. Can the data still discriminate it?
3. Increase the noise of $$x_1,y_1$$ to 0.03. Does the selection still pick the right model with 40 points? With 15?
