# Physics-Constrained Machine Learning for Chemical Engineers

**Angan Mukherjee**
Department of Chemical and Biological Engineering, University of Wisconsin-Madison

This online book is a starting point for engineers and researchers who want to learn **physics-constrained machine
learning (PCML)**: how to build machine-learning models whose predictions *exactly* satisfy the conservation laws and
thermodynamic relations that chemical engineers rely on. It moves step by step from the motivation, through
soft and hard constraints and projection methods, to mass-, energy- and thermodynamics-constrained neural networks,
physics-constrained neural ordinary differential equations, and uncertainty quantification. Every concept is paired
with a short, runnable Jupyter notebook.

:::{admonition} Scope
:class: note
The book focuses on **hard-constrained** PCML: models that satisfy physics exactly, during training *and* when
making predictions. Physics-informed neural networks (PINNs), which penalize physics violations, are introduced only
as a point of comparison (Chapter 2). General hybrid (gray-box) modeling is outside the scope.
:::

## What you will learn

| Chapter | Topic | Notebooks |
|---|---|---|
| [1. Why PCML?](chapters/01_why_pcml/index.md) | Data in chemical engineering, what goes wrong with pure ML, the PCML problem statement | — |
| [2. Soft vs. hard constraints](chapters/02_soft_vs_hard/index.md) | Penalty (PINN-style) vs. exact constraints; constraint by construction | 2.1 |
| [3. Projection-based hard constraints](chapters/03_projection/index.md) | Sequential (projection layers) and simultaneous (NLP) approaches; linear and nonlinear constraints | 3.1–3.3 |
| [4. Mass-constrained NNs](chapters/04_mass/index.md) | Atom balances, MCNN training and forward problems, noise models, dynamic MCNN | 4.1–4.2 |
| [5. Energy-constrained NNs](chapters/05_energy/index.md) | Enthalpy balances, lumped and distributed ECNN, MECNN with reaction | 5.1–5.2 |
| [6. Thermodynamics-constrained NNs](chapters/06_thermo/index.md) | VLE constraints, interconnected units, thermodynamic model selection (METCNN) | 6.1 |
| [7. Physics-constrained neural ODEs](chapters/07_pc_node/index.md) | Dynamic PCML, stoichiometric structure, invariants | 7.1 |
| [8. Uncertainty quantification in PCML](chapters/08_uq/index.md) | Likelihood → MLE → Bayes → Laplace → variational inference; physically consistent uncertainty (VI-PCML) | 8.1–8.3 |

The chapters build on each other, but each notebook is self-contained and generates its own data.

## Materials

* **Notebooks.** Every notebook runs in Google Colab with one click (use the *Open in Colab* badge at the top of each
  notebook or the rocket icon in the page header) or locally. See [How to use this book](how_to_use.md).
* **Source code of the research papers.** The notebooks are short proof-of-concept versions of the algorithms. The
  original, more complete implementations (MATLAB and Python/Pyomo) are available on GitHub:
  [Steady_Dynamic_MCNN](https://github.com/mukherjeeangan26/Steady_Dynamic_MCNN),
  [Steady_Dynamic_ECNN](https://github.com/mukherjeeangan26/Steady_Dynamic_ECNN) and
  [Hybrid_StaticDynamic_NN_Models](https://github.com/mukherjeeangan26/Hybrid_StaticDynamic_NN_Models).
* **Workshop materials.** Slides and notebooks of the PCML workshop by V. M. Zavala and A. Mukherjee
  ([PCML_PEQ_2026](https://github.com/vzavala/PCML_PEQ_2026)) complement Chapters 2 and 8.

## How each chapter is organized

1. **Learning objectives** and the chemical-engineering motivation.
2. **Concepts and formulations**: the optimization problems behind each method, written in a common
   [nomenclature](nomenclature.md).
3. **Notebooks** that implement the formulation on a small chemical-engineering example, compare it with an
   unconstrained or less-constrained model, and end with takeaways and exercises.
4. **Further reading** with references to the original papers.

## How to cite

If you use this material, please cite the book repository and the underlying papers, in particular
{cite:t}`mukherjee2026pcml`, {cite:t}`mukherjee2024mcnn`, {cite:t}`mukherjee2024mecnn` and {cite:t}`mukherjee2025metcnn`.

## Acknowledgements

The research summarized here was carried out in collaboration with Debangsu Bhattacharyya (West Virginia University)
and Victor M. Zavala (University of Wisconsin-Madison).
