# Example 5.2: MECNN for a non-isothermal reactor

This page is the worked example of the chapter. All code is from the notebook [`5_2_mecnn_nonisothermal_cstr.ipynb`](https://github.com/mukherjeeangan26/PCML_for_ChemE/blob/main/notebooks/5_2_mecnn_nonisothermal_cstr.ipynb), which runs in Google Colab with one click:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mukherjeeangan26/PCML_for_ChemE/blob/main/notebooks/5_2_mecnn_nonisothermal_cstr.ipynb)



The second case study of [Mukherjee and Bhattacharyya (2024a)](../references.md): a jacketed, non-isothermal Van de Vusse CSTR in which heat is
**generated** by reaction and removed by cooling water. Mass (atom) balances and the energy balance must hold
simultaneously, and both are written with boundary measurements only — no kinetics.

**What you will do**
1. Derive an overall steady-state energy balance in which the heat of reaction appears through **outlet
   compositions** (species enthalpies of formation), so that no rate expression is needed.
2. Train three models with the same NN: unconstrained, mass-constrained (MCNN) and mass–energy-constrained (MECNN).
3. Show that conserving mass alone does not conserve energy, and that the MECNN satisfies both exactly.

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
from scipy.optimize import fsolve
import pyomo.environ as pyo

SEED = 7
plt.rcParams.update({"font.family": "serif", "axes.labelsize": 12, "axes.titlesize": 12,
                     "legend.fontsize": 9, "xtick.labelsize": 10, "ytick.labelsize": 10})
names = ["$C_A$", "$C_B$", "$C_C$", "$C_D$", "$C_W$", "$T$", "$T_j$"]
```

## 1. The plant: a jacketed Van de Vusse CSTR

Arrhenius kinetics and reaction enthalpies follow the classic benchmark of [Klatt and Engell (1998)](../references.md):
$$\Delta H_{AB}=4.2$$, $$\Delta H_{BC}=-11.0$$, $$\Delta H_{AD}=-41.85$$ kJ/mol (the last two are strongly exothermic).
Inputs: feed flow $$F$$ (L/h), feed temperature $$T_0$$ (K), feed concentration $$C_{Af}$$ (mol/L) and coolant flow $$F_j$$
(L/h, inlet at 360 K). Outputs: five outlet concentrations, reactor temperature $$T$$ and coolant outlet temperature
$$T_j$$. Steady states are found by integrating the dynamic model and polishing with a Newton solve.

<details>

<summary>Show code (40 lines)</summary>

```python
V, Vj, rho, cp, UA = 10.0, 5.0, 0.9342, 3.01, 866.88       # L, L, kg/L, kJ/(kg K), kJ/(h K)
rcp_j, Tj0, CWf = 4.18, 360.0, 50.0                          # coolant rho*cp (kJ/(L K)), K, mol/L
dH = np.array([4.2, -11.0, -41.85])                          # kJ/mol for A->B, B->C, 2A->D
S = np.array([[-1, 0, -2], [1, -1, 0], [0, 1, 0], [0, 0, 1], [-1, -1, 0]], dtype=float)


def rates(C, T):
    k12 = 1.287e12 * np.exp(-9758.3 / T)
    return np.array([k12 * C[0], k12 * C[1], 9.043e9 * np.exp(-8560.0 / T) * C[0] ** 2])


def rhs(x, F, T0, CAf, Fj):
    C, T, Tj = x[:5], x[5], x[6]
    r = rates(C, T)
    dC = F / V * (np.array([CAf, 0, 0, 0, CWf]) - C) + S @ r
    dT = F / V * (T0 - T) + (-dH @ r) / (rho * cp) - UA * (T - Tj) / (rho * cp * V)
    dTj = Fj / Vj * (Tj0 - Tj) + UA * (T - Tj) / (rcp_j * Vj)
    return np.concatenate([dC, [dT, dTj]])


def steady_state(u):
    x0 = np.array([u[2] / 2, 0.5, 0.3, 0.3, 49.0, 400.0, 380.0])
    sol = solve_ivp(lambda t, x: rhs(x, *u), (0, 5), x0, method="LSODA", rtol=1e-8, atol=1e-10)
    return fsolve(lambda x: rhs(x, *u), sol.y[:, -1], xtol=1e-12)


lo, hi = np.array([50.0, 383.0, 4.5, 20.0]), np.array([300.0, 413.0, 5.7, 100.0])
sample = lambda n, rng: lo + (hi - lo) * rng.uniform(size=(n, 4))
truth = lambda U: np.array([steady_state(u) for u in U])

sigma = np.array([0.05, 0.02, 0.03, 0.02, 0.15, 0.5, 0.5])      # concentrations mol/L, temperatures K
bias = np.array([0, 0, 0, 0, 0, 1.5, 0])                          # +1.5 K bias on the reactor thermocouple
rng = np.random.default_rng(SEED)
N = 40
U_train = sample(N, rng)
Y_true_train = truth(U_train)
Y_train = Y_true_train + bias + sigma * rng.normal(size=Y_true_train.shape)
U_test = sample(400, np.random.default_rng(55))
Y_test = truth(U_test)
print("reactor temperature range in the test set: %.0f-%.0f K" % (Y_test[:, 5].min(), Y_test[:, 5].max()))
```

</details>

```
reactor temperature range in the test set: 372-417 K
```

## 2. Mass and energy balances from boundary measurements

**Mass.** The C and O atom balances of Notebook 4.1 (the H balance is redundant): $$E\,y_C = E\,C_f(u)$$.

**Energy.** Adding the steady-state reactor and jacket energy balances eliminates the unmeasured heat transfer
$$UA(T-T_j)$$. The heat released by reaction, $$V\sum_j(-\Delta H_j)r_j$$, still involves the unknown rates — but with
species enthalpies of formation $$h_i$$ (chosen so that $$\Delta H_j=\sum_i\nu_{ij}h_i$$) and the species balances
$$F(C_i-C_{i,f})=V\sum_j\nu_{ij}r_j$$, it equals $$F\sum_i h_i\,(C_{i,f}-C_i)$$. Hence

$$
h_E(u,y)=F\rho c_p\,(T_0-T) + F\sum_i h_i\,(C_{i,f}-C_i) - F_j\,\rho_jc_{p,j}\,(T_j-T_{j0}) = 0 ,
$$

an energy balance in measured variables, valid for **any** kinetics. Here $$h=(0,\,4.2,\,-6.8,\,-41.85,\,0)$$ kJ/mol for
(A, B, C, D, W).

```python
E = np.array([[5, 5, 5, 10, 0], [0, 1, 2, 0, 1]], dtype=float)
h_f = np.array([0.0, 4.2, -6.8, -41.85, 0.0])
Cf = lambda u: np.array([u[2], 0, 0, 0, CWf])


def residuals(U, Y):
    """Mass (C, O; mol/L) and energy (kJ/h) residuals for each row."""
    Cfs = np.array([Cf(u) for u in U])
    mass = Y[:, :5] @ E.T - Cfs @ E.T
    energy = (U[:, 0] * rho * cp * (U[:, 1] - Y[:, 5]) + U[:, 0] * ((Cfs - Y[:, :5]) @ h_f)
              - U[:, 3] * rcp_j * (Y[:, 6] - Tj0))
    return mass, energy


m_t, e_t = residuals(U_train, Y_true_train)
m_d, e_d = residuals(U_train, Y_train)
print(f"true data    : max |mass| = {np.abs(m_t).max():.1e}, max |energy| = {np.abs(e_t).max():.1e} kJ/h")
print(f"measured data: max |mass| = {np.abs(m_d).max():.2f}, max |energy| = {np.abs(e_d).max():.0f} kJ/h")
```

```
true data    : max |mass| = 2.5e-14, max |energy| = 2.7e-11 kJ/h
measured data: max |mass| = 0.76, max |energy| = 1995 kJ/h
```

## 3. Pyomo toolkit (same as Notebook 5.1)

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

## 4. Three models with the same NN

The only difference between MCNN and MECNN is the list of constraints passed to the training and forward problems.

```python
def mass_cons(U):
    def cons(m, k, y):
        b = E @ Cf(U[k])
        return [sum(E[e, l] * y[k, l] for l in range(5)) == b[e] for e in range(2)]
    return cons


def mass_energy_cons(U):
    def cons(m, k, y):
        F, T0, CAf, Fj = U[k]
        cf = Cf(U[k])
        energy = (F * rho * cp * (T0 - y[k, 5]) + F * sum(h_f[i] * (cf[i] - y[k, i]) for i in range(5))
                  - Fj * rcp_j * (y[k, 6] - Tj0)) / 1e3        # scaled to MJ/h
        return mass_cons(U)(m, k, y) + [energy == 0]
    return cons


Rinv = 1.0 / sigma**2
t0 = time.perf_counter()
nn = PyomoMLP(U_train, Y_train, 8)
fit_unconstrained(nn, U_train, Y_train, Rinv)
models = {"NN w/o constraints": nn}
for name, cons in [("MCNN (mass only)", mass_cons), ("MECNN (mass + energy)", mass_energy_cons)]:
    net = PyomoMLP(U_train, Y_train, 8)
    net.w = [w.copy() for w in nn.w]
    status = fit_constrained(net, U_train, Y_train, Rinv, cons(U_train))
    models[name] = (net, cons)
    print(f"{name}: {status}")
print(f"training time: {time.perf_counter() - t0:.1f} s")
```

```
MCNN (mass only): optimal
```

```
MECNN (mass + energy): optimal
training time: 10.3 s
```

## 5. Forward problem on unseen inputs

```python
preds = {"NN w/o constraints": nn.np(U_test)}
for name in ["MCNN (mass only)", "MECNN (mass + energy)"]:
    net, cons = models[name]
    preds[name] = forward(net, U_test, Rinv, cons(U_test))

print(f"{'Model':24s}" + "".join(f"{'RMSE ' + n.strip('$').replace('_', ''):>9s}" for n in names)
      + f"{'max|mass|':>11s}{'max|energy|':>13s}")
for name, Yh in preds.items():
    e = np.sqrt(np.mean((Yh - Y_test) ** 2, axis=0))
    mres, eres = residuals(U_test, Yh)
    print(f"{name:24s}" + "".join(f"{v:9.3f}" for v in e) + f"{np.abs(mres).max():11.1e}{np.abs(eres).max():13.1e}")
duty = U_test[:, 3] * rcp_j * (Y_test[:, 6] - Tj0)
print(f"(mass residual in mol/L, energy residual in kJ/h; jacket duties are {duty.min():.0f}-{duty.max():.0f} kJ/h)")
```

```
Model                     RMSE CA  RMSE CB  RMSE CC  RMSE CD  RMSE CW   RMSE T  RMSE Tj  max|mass|  max|energy|
NN w/o constraints          0.038    0.020    0.042    0.012    0.096    1.303    0.614    5.8e-01      1.9e+03
MCNN (mass only)            0.033    0.015    0.030    0.012    0.057    1.308    0.502    7.1e-15      2.0e+03
MECNN (mass + energy)       0.037    0.017    0.032    0.014    0.060    0.598    0.568    7.1e-15      1.5e-10
(mass residual in mol/L, energy residual in kJ/h; jacket duties are 2393-12399 kJ/h)
```

```python
Fg = np.linspace(50, 300, 60)
Ug = np.column_stack([Fg, 400 * np.ones_like(Fg), 5.1 * np.ones_like(Fg), 50 * np.ones_like(Fg)])
Yg = truth(Ug)
curves = {"NN w/o constraints": (nn.np(Ug), "r--"),
          "MCNN (mass only)": (forward(models["MCNN (mass only)"][0], Ug, Rinv, mass_cons(Ug)), "b-."),
          "MECNN (mass + energy)": (forward(models["MECNN (mass + energy)"][0], Ug, Rinv, mass_energy_cons(Ug)), "c-")}
fig, ax = plt.subplots(1, 3, figsize=(13, 3.5))
ax[0].plot(Fg, Yg[:, 5], "k", lw=2, label="truth")
ax[1].plot(Fg, Yg[:, 1], "k", lw=2, label="truth")
for lab, (Yh, sty) in curves.items():
    ax[0].plot(Fg, Yh[:, 5], sty, label=lab)
    ax[1].plot(Fg, Yh[:, 1], sty, label=lab)
    ax[2].plot(Fg, np.abs(residuals(Ug, Yh)[1]) + 1e-12, sty, label=lab)
ax[0].set(xlabel="$F$ (L/h)", ylabel="$T$ (K)", title="Reactor temperature")
ax[1].set(xlabel="$F$ (L/h)", ylabel="$C_B$ (mol/L)", title="Product concentration")
ax[2].set(xlabel="$F$ (L/h)", ylabel="|energy residual| (kJ/h)", yscale="log", title="Energy conservation")
ax[0].legend(fontsize=8)
plt.tight_layout()
plt.show()
```

<figure><img src="../figures/notebooks/5_2_mecnn_nonisothermal_cstr_1.png" alt=""><figcaption></figcaption></figure>

## 6. Takeaways

* Energy balances can be written with boundary measurements even with reaction: the heat of reaction enters through
  the outlet composition and species enthalpies of formation, so **no kinetic model is required**.
* Mass conservation does not imply energy conservation: the MCNN conserves atoms exactly but violates the energy
  balance by about as much as the unconstrained NN. Only the MECNN satisfies both.
* The energy balance also acts as a consistency check on the biased reactor thermocouple: in this example the MECNN
  roughly halves the error in $$T$$, because a biased $$T$$ is inconsistent with the measured coolant duty and the
  compositions. The remaining bias is spread over the outputs (minimum-bias solution); an explicit error model for the
  $$T$$ sensor (Notebook 4.1) can be added unchanged.

## 7. Exercises

1. Make $$c_p$$ of the reacting mixture temperature dependent in the plant. How must $$h_E$$ change?
2. Use a 10% wrong reaction enthalpy for $$2A\to D$$ in the constraint. Which outputs are affected most?
3. Without the jacket outlet thermocouple ($$T_j$$ unmeasured), can the energy balance still be imposed? What extra
   information would you need?
