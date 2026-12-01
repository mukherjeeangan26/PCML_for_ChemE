# Physics-Constrained Machine Learning for Chemical Engineers

[![Book](https://img.shields.io/badge/read-the%20book-0f4c5c)](https://mukherjeeangan26.github.io/PCML_for_ChemE)
[![Deploy](https://github.com/mukherjeeangan26/PCML_for_ChemE/actions/workflows/deploy-book.yml/badge.svg)](https://github.com/mukherjeeangan26/PCML_for_ChemE/actions/workflows/deploy-book.yml)

**Angan Mukherjee** · Department of Chemical and Biological Engineering, University of Wisconsin-Madison

An online book and set of Jupyter notebooks introducing **hard-constrained physics-constrained machine learning
(PCML)** for chemical engineers: neural networks whose predictions exactly satisfy mass balances, energy balances and
thermodynamic relations, physics-constrained neural ODEs, and uncertainty quantification.

**Read it at https://mukherjeeangan26.github.io/PCML_for_ChemE**

## Contents

| Chapter | Notebooks | Run |
|---|---|---|
| 1. Why PCML? | — | |
| 2. Soft vs. hard constraints | 2.1 Soft vs. hard constraints for a membrane separator | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mukherjeeangan26/PCML_for_ChemE/blob/main/book/chapters/02_soft_vs_hard/2_1_soft_vs_hard_membrane.ipynb) |
| 3. Projection-based hard constraints | 3.1 Linear projection layer | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mukherjeeangan26/PCML_for_ChemE/blob/main/book/chapters/03_projection/3_1_linear_projection_layer.ipynb) |
| | 3.2 Nonlinear projection | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mukherjeeangan26/PCML_for_ChemE/blob/main/book/chapters/03_projection/3_2_nonlinear_projection.ipynb) |
| | 3.3 Simultaneous projection with Ipopt | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mukherjeeangan26/PCML_for_ChemE/blob/main/book/chapters/03_projection/3_3_simultaneous_projection_ipopt.ipynb) |
| 4. Mass-constrained NNs (MCNN) | 4.1 Steady-state MCNN | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mukherjeeangan26/PCML_for_ChemE/blob/main/book/chapters/04_mass/4_1_steady_state_mcnn.ipynb) |
| | 4.2 Dynamic MCNN with holdup | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mukherjeeangan26/PCML_for_ChemE/blob/main/book/chapters/04_mass/4_2_dynamic_mcnn.ipynb) |
| 5. Energy-constrained NNs (ECNN, MECNN) | 5.1 ECNN for lumped and distributed heat exchangers | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mukherjeeangan26/PCML_for_ChemE/blob/main/book/chapters/05_energy/5_1_ecnn_heat_exchanger.ipynb) |
| | 5.2 MECNN for a non-isothermal reactor | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mukherjeeangan26/PCML_for_ChemE/blob/main/book/chapters/05_energy/5_2_mecnn_nonisothermal_cstr.ipynb) |
| 6. Thermodynamics-constrained NNs (METCNN) | 6.1 METCNN for a cooler–flash system | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mukherjeeangan26/PCML_for_ChemE/blob/main/book/chapters/06_thermo/6_1_metcnn_cooler_flash.ipynb) |
| 7. Physics-constrained neural ODEs | 7.1 PC-NODEs for CO oxidation | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mukherjeeangan26/PCML_for_ChemE/blob/main/book/chapters/07_pc_node/7_1_pc_node_co_oxidation.ipynb) |
| 8. Uncertainty quantification in PCML | 8.1 From the likelihood to the Laplace approximation | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mukherjeeangan26/PCML_for_ChemE/blob/main/book/chapters/08_uq/8_1_likelihood_to_laplace.ipynb) |
| | 8.2 VI-PCML for microkinetics | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mukherjeeangan26/PCML_for_ChemE/blob/main/book/chapters/08_uq/8_2_vi_pcml_microkinetics.ipynb) |
| | 8.3 Unconstrained NODE ensemble vs. VI-PCML | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mukherjeeangan26/PCML_for_ChemE/blob/main/book/chapters/08_uq/8_3_node_ensemble_vs_vi_pcml.ipynb) |

## Running locally

```bash
conda create -n pcml -c conda-forge python=3.11 numpy scipy matplotlib jupyterlab ipykernel pyomo ipopt
conda activate pcml
python -m pip install "jax[cpu]"
jupyter lab
```

## Building the book

```bash
pip install -r requirements.txt
jupyter-book build book     # HTML in book/_build/html
```

Pushing to `main` builds the book and deploys it to GitHub Pages through `.github/workflows/deploy-book.yml`
(in the repository settings, set *Pages → Source* to *GitHub Actions*). Notebooks are stored with outputs and are not
re-executed during the build.

## Related code

The notebooks are short proof-of-concept versions of the published algorithms. Full implementations:
[Steady_Dynamic_MCNN](https://github.com/mukherjeeangan26/Steady_Dynamic_MCNN),
[Steady_Dynamic_ECNN](https://github.com/mukherjeeangan26/Steady_Dynamic_ECNN),
[Hybrid_StaticDynamic_NN_Models](https://github.com/mukherjeeangan26/Hybrid_StaticDynamic_NN_Models).

## Main references

* A. Mukherjee, V. M. Zavala. Physics-constrained machine learning for chemical engineering. *Current Opinion in
  Chemical Engineering* 51, 101228 (2026). https://doi.org/10.1016/j.coche.2026.101228
* A. Mukherjee, D. Bhattacharyya. On the development of steady-state and dynamic mass-constrained neural networks using
  noisy transient data. *Computers & Chemical Engineering* 187, 108722 (2024).
* A. Mukherjee, D. Bhattacharyya. Development of steady-state and dynamic mass and energy constrained neural networks
  for distributed chemical systems using noisy transient data. *Ind. Eng. Chem. Res.* 63, 14211–14239 (2024).
* A. Mukherjee, D. Bhattacharyya. Development of mass, energy, and thermodynamics constrained steady-state and dynamic
  neural networks for interconnected chemical systems. *Chemical Engineering Science* 309, 121506 (2025).
