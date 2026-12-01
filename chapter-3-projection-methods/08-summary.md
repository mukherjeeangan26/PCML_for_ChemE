# Summary, exercises and further reading

## Key takeaways

* Projection = data reconciliation of the NN output. For linear constraints it is a closed-form, exact layer.
* Nonlinear constraints require iterations; modern architectures (ENFORCE, Picard-KKT-hPINN, KKT-Hardnet, HardNet)
  differ in how they iterate, differentiate and treat inequalities.
* The simultaneous approach trades scalability in data for robustness and generality in constraints; both approaches
  keep the projection in the forward problem.

## Exercises

1. Show that the linear projection matrix $$\Pi=I-W^{-1}A^\top(AW^{-1}A^\top)^{-1}A$$ satisfies $$\Pi^2=\Pi$$ and $$A\Pi=0$$.
2. Prove the non-expansiveness inequality for $$W=I$$ using the Pythagorean theorem.
3. For the nonlinear iteration, show that if $$h$$ is linear the iteration converges in one step.
4. In the simultaneous problem, what happens if the second term of the objective is removed?

## Further reading

The perspective of [Mukherjee and Zavala (2026)](../references.md) compares sequential and simultaneous approaches. The original
references for the projection layers are listed above; for the simultaneous approach see
[Mukherjee and Bhattacharyya (2024b)](../references.md) and [Lueg et al. (2025)](../references.md).
