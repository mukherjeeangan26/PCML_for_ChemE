# Summary, exercises and further reading

## Key takeaways

* With phase change, mass and energy constraints leave compositions undetermined; VLE constraints fix them.
* Hard constraints are only as good as the physics: a wrong thermodynamic model biases the predictions. Selecting
  among candidates with the training data mitigates this.
* Grouping units allows constraints to be written where measurements exist.

## Exercises

1. Count degrees of freedom for a binary flash with outputs $$V,L,x_1,x_2,y_1,y_2,T,Q$$ and inputs $$F,z_1,T_{in}$$,
   coolant flow, at fixed $$P$$. How many directions must the NN learn with and without VLE constraints?
2. Write the VLE constraints with K-values from the Peng–Robinson equation of state in residual form suitable for
   Ipopt (avoid divisions by small numbers).
3. How would you handle a single-phase operating point in a flash where $$V=0$$?

## Further reading

[Mukherjee and Bhattacharyya (2025)](../references.md) (METCNN; PFR with enthalpy models and HX–flash system with VLE models);
[Iftakher et al. (2026)](../references.md) (nonlinear and inequality constraints in projection layers); standard thermodynamics
texts for departure functions and activity-coefficient models.
