# What goes wrong with a purely data-driven model

Consider a model that predicts the outlet flows of a separator from its operating conditions. Even if it fits the
training data within the noise:

1. **Conservation fails at new inputs.** A small error in each predicted flow means mass is created or destroyed. A
   penalty on violations evaluated at the training points does not fix this elsewhere (Chapter 2).
2. **Derived quantities become unreliable.** Purities, yields and selectivities are ratios of predicted flows; errors
   that are small in each flow can be large in the ratio.
3. **Optimizers exploit the errors.** An optimizer or a controller that uses the model will happily move towards
   regions where the model "creates" product.
4. **Uncertainty bands are physically impossible.** If the model is probabilistic, its samples violate the physics too —
   a problem when uncertainty guides the next experiment (Chapter 8).

Physics-constrained machine learning (PCML) addresses these problems by building the physical knowledge we *are*
confident about — conservation laws, thermodynamic relations, stoichiometry — into the model, and learning only what we
do not know from data.
