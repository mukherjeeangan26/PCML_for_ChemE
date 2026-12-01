# What PCML buys you

1. **Data efficiency.** Every exact constraint removes a direction the data would otherwise have to determine. With
   four outputs and two balances, the NN only has to learn two things (Chapter 2).
2. **Physical consistency in prediction.** Hard constraints hold for every input, not just at the training data —
   essential when the model is used for optimization and control.
3. **Robustness to noisy, biased data.** Constraints act like data reconciliation ([Narasimhan and Jordache, 1999](../references.md)):
   inconsistent measurements are corrected towards the physically feasible set, and some systematic sensor errors
   become identifiable (Chapter 4).
4. **Physically consistent uncertainty.** When the physics is part of the forward model, every sample drawn from a
   posterior distribution satisfies it (Chapter 8).
