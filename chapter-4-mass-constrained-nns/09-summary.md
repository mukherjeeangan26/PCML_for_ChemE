# Summary, exercises and further reading

## Key takeaways

* Atom balances in boundary variables are linear, kinetics-free hard constraints — the most widely available physics.
* MCNN = NN + data reconciliation, trained simultaneously and kept in prediction.
* Constraints make some sensor errors identifiable; error models and AICc turn this into a systematic procedure.
* With holdup information, conservation holds at every time step of a dynamic simulation.

## Exercises

1. Write the element–species matrix for methane combustion with CO formation (CH$$_4$$, O$$_2$$, CO, CO$$_2$$, H$$_2$$O, N$$_2$$).
   How many independent balances are there, and how many outputs can an MCNN learn freely?
2. Derive the MCNN constraints for a membrane with an unmeasured permeate flow.
3. Explain why time-varying bias makes the training problem unidentifiable without an error model.

## Further reading

[Mukherjee and Bhattacharyya (2024b)](../references.md) (MCNN, Van de Vusse reactor and post-combustion CO$$_2$$ capture);
[Mukherjee and Bhattacharyya (2023)](../references.md) (hybrid static–dynamic networks);
[Mukherjee et al. (2025)](../references.md) (mass-constrained hybrid Gaussian radial basis networks);
[Adeyemo and Bhattacharyya (2025)](../references.md) (sparse mass-constrained dynamic models with a Bayesian approach). Original codes:
[Steady_Dynamic_MCNN](https://github.com/mukherjeeangan26/Steady_Dynamic_MCNN).
