# How to use this book

## Reading order

Chapters 1–3 introduce the ideas and the two families of hard-constrained methods (sequential and simultaneous
projection). Chapters 4–6 apply them to the three kinds of physics that matter most in chemical engineering — mass,
energy and thermodynamics. Chapter 7 moves to dynamic models and Chapter 8 to uncertainty. Readers who already know
PINNs can skim Chapter 2; readers interested mainly in uncertainty can start at Chapter 7.

**Prerequisites.** Material and energy balances, basic thermodynamics (vapor–liquid equilibrium), basic Python and
NumPy, and some familiarity with neural networks and gradient-based training. Optimization concepts (Lagrange
multipliers, KKT conditions) are introduced where needed.

## Running the examples

Each worked example comes from a Jupyter notebook in the [`notebooks/`](https://github.com/mukherjeeangan26/PCML_for_ChemE/tree/main/notebooks) folder of the
repository. The notebooks generate their own synthetic data from a first-principles model that the machine-learning
models never see, so every result can be compared with the truth.

### Google Colab (no installation)

Click the **Open in Colab** badge on an example page. JAX, NumPy, SciPy and Matplotlib are preinstalled on Colab.
Notebooks that use Pyomo and Ipopt (Examples 3.3–6.1) install them in their first code cell (about one minute):

```python
!pip install -q pyomo idaes-pse
!idaes get-extensions --to ./bin
```

### Local installation

```bash
git clone https://github.com/mukherjeeangan26/PCML_for_ChemE.git
cd PCML_for_ChemE
conda create -n pcml -c conda-forge python=3.11 numpy scipy matplotlib jupyterlab ipykernel pyomo ipopt
conda activate pcml
python -m pip install "jax[cpu]"
jupyter lab notebooks
```

## Tools

| Tool | Used for | Chapters |
|---|---|---|
| [JAX](https://github.com/jax-ml/jax) | automatic differentiation, gradient-based training, projection layers, neural ODEs, variational inference | 2, 3, 7, 8 |
| [Pyomo](https://www.pyomo.org) + [Ipopt](https://github.com/coin-or/Ipopt) | simultaneous (all-at-once) training of constrained networks as nonlinear programs | 3, 4, 5, 6 |
| NumPy / SciPy | data generation with first-principles "plant" models | all |

## Conventions

* Notation follows the [nomenclature](nomenclature.md) page; the code uses the same symbols wherever possible.
* All random number generators are seeded, so the printed results on the example pages are reproducible. Small
  differences can appear on other hardware or library versions.
