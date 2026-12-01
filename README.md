# Physics-Constrained Machine Learning for Chemical Engineers

**Angan Mukherjee**
Department of Chemical and Biological Engineering, University of Wisconsin-Madison

[![Read the book](https://img.shields.io/badge/Read%20the%20book-GitBook-0f4c5c?style=for-the-badge&logo=gitbook&logoColor=white)](https://anganmukherjee.gitbook.io/pcml_for_chemical_engineers/)

📖 **Read the book online: https://anganmukherjee.gitbook.io/pcml_for_chemical_engineers/**

This book is a starting point for engineers and researchers who want to learn **physics-constrained machine learning
(PCML)**: how to build machine-learning models whose predictions *exactly* satisfy the conservation laws and
thermodynamic relations that chemical engineers rely on. It moves step by step from the motivation, through soft and
hard constraints and projection methods, to mass-, energy- and thermodynamics-constrained neural networks,
physics-constrained neural ODEs and uncertainty quantification. Every concept is followed by a worked example in Python.

> **Scope.** The book focuses on **hard-constrained** PCML — models that satisfy physics exactly, during training *and*
> when making predictions. Physics-informed neural networks (PINNs), which penalize physics violations, appear only as
> a point of comparison (Chapter 2). General hybrid (gray-box) modeling is outside the scope.

## Notebooks and code on GitHub

Everything is in the GitHub repository [mukherjeeangan26/PCML_for_ChemE](https://github.com/mukherjeeangan26/PCML_for_ChemE):

* [`notebooks/`](https://github.com/mukherjeeangan26/PCML_for_ChemE/tree/main/notebooks): the Jupyter notebooks behind every worked example. Each one runs in Google
  Colab with one click (use the *Open in Colab* badge on the example pages) or locally.
* Original research implementations (MATLAB and Python/Pyomo) of the published algorithms:
  [Steady_Dynamic_MCNN](https://github.com/mukherjeeangan26/Steady_Dynamic_MCNN),
  [Steady_Dynamic_ECNN](https://github.com/mukherjeeangan26/Steady_Dynamic_ECNN) and
  [Hybrid_StaticDynamic_NN_Models](https://github.com/mukherjeeangan26/Hybrid_StaticDynamic_NN_Models).
* Slides and notebooks of the PCML workshop by V. M. Zavala and A. Mukherjee:
  [PCML_PEQ_2026](https://github.com/vzavala/PCML_PEQ_2026).

## How the pages are organized

Each chapter is split into short pages, one concept per page. Concept pages state the problem and derive the
formulations, using the notation of the [nomenclature](nomenclature.md) page. Each chapter then has one or more
**worked examples**: pages that apply the formulation to a small chemical-engineering system, with the equations
followed by the Python code that implements them and the printed results and figures. Long code blocks are collapsed;
click to expand them. Every chapter ends with a summary, exercises and further reading.

## Chapters

1. [Why PCML?](chapter-1-why-pcml/01-two-ways-to-build-a-model.md)
2. [Soft vs. hard constraints](chapter-2-soft-vs-hard-constraints/01-inverse-and-forward-problems.md)
3. [Projection-based hard constraints](chapter-3-projection-methods/01-projection-onto-the-feasible-set.md)
4. [Mass-constrained neural networks (MCNN)](chapter-4-mass-constrained-nns/01-mass-balances.md)
5. [Energy-constrained neural networks (ECNN and MECNN)](chapter-5-energy-constrained-nns/01-what-is-different-about-energy.md)
6. [Thermodynamics-constrained neural networks (METCNN)](chapter-6-thermodynamics-constrained-nns/01-why-thermodynamics.md)
7. [Physics-constrained neural ODEs](chapter-7-physics-constrained-neural-odes/01-neural-odes.md)
8. [Uncertainty quantification in PCML](chapter-8-uncertainty-quantification/01-parameter-estimation-and-likelihood.md)

## How to cite

If you use this material, please cite the book repository and the underlying papers, in particular
Mukherjee and Zavala (2026), *Current Opinion in Chemical Engineering* 51, 101228, and the MCNN, MECNN and METCNN papers
listed under [References](references.md).

## Acknowledgements

The research summarized here was carried out in collaboration with Prof. Debangsu Bhattacharyya (West Virginia University)
and Prof. Victor M. Zavala (University of Wisconsin-Madison).
