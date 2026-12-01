# How to use this book

## Reading order

Chapters 1–3 introduce the ideas and the two families of hard-constrained methods (sequential and simultaneous
projection). Chapters 4–6 apply them to the three kinds of physics that matter most in chemical engineering — mass,
energy and thermodynamics. Chapter 7 moves to dynamic models and Chapter 8 to uncertainty. Readers who already know
PINNs can skim Chapter 2; readers interested only in uncertainty can start at Chapter 7.

**Prerequisites.** Material and energy balances, basic thermodynamics (vapor–liquid equilibrium), basic Python and
NumPy, and some familiarity with neural networks and gradient-based training. Optimization concepts (Lagrange
multipliers, KKT conditions) are introduced where needed.

## Running the notebooks

### Option 1: Google Colab (no installation)

Click the **Open in Colab** badge at the top of any notebook. JAX, NumPy, SciPy and Matplotlib are preinstalled on
Colab. Notebooks that use Pyomo and Ipopt (Chapters 3.3–6) install them automatically in their first code cell
(about one minute):

```ipython
!pip install -q pyomo idaes-pse
!idaes get-extensions --to ./bin
```

### Option 2: Local installation

```bash
git clone https://github.com/mukherjeeangan26/PCML_for_ChemE.git
cd PCML_for_ChemE
conda create -n pcml -c conda-forge python=3.11 numpy scipy matplotlib jupyterlab ipykernel pyomo ipopt
conda activate pcml
python -m pip install "jax[cpu]"
jupyter lab
```

The conda-forge `ipopt` package provides the solver executable. Alternatively, `pip install pyomo idaes-pse` followed
by `idaes get-extensions` downloads Ipopt binaries.

## Tools used

| Tool | Used for | Chapters |
|---|---|---|
| [JAX](https://github.com/jax-ml/jax) | automatic differentiation, gradient-based training, projection layers, neural ODEs, variational inference | 2, 3, 7, 8 |
| [Pyomo](https://www.pyomo.org) + [Ipopt](https://github.com/coin-or/Ipopt) | simultaneous (all-at-once) training of constrained networks as nonlinear programs | 3, 4, 5, 6 |
| NumPy / SciPy | data generation with first-principles "plant" models | all |

Each notebook generates its own synthetic data from a first-principles model that the machine-learning models never
see, so results can be compared against the truth.

## Conventions

* Notation follows the [nomenclature](nomenclature.md); the code uses the same symbols wherever possible.
* All random number generators are seeded, so the stored outputs are reproducible. Small differences can appear on
  other hardware or library versions.
* The book pages show notebooks with stored outputs; they are **not** re-executed when the book is built.

## Building the book locally

```bash
pip install -r requirements.txt
jupyter-book build book
```

The HTML is written to `book/_build/html`. The GitHub Actions workflow in `.github/workflows/deploy-book.yml`
publishes it to GitHub Pages on every push to `main`.
