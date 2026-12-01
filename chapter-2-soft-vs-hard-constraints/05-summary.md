# Summary, exercises and further reading

## Key takeaways

* Soft constraints regularize, but give no guarantee in the forward problem and require tuning $$\lambda_p$$.
* Hard constraints hold for every input; the simplest version eliminates outputs using the physics.
* Fewer free outputs means fewer things to learn from scarce data.

## Exercises

1. For the membrane, which other pair of outputs could the NN predict so that the balances complete the rest? Are all
   choices equally good when one flow is very small?
2. Write the soft and hard formulations for a mixer with two inlets and one outlet, where the outlet flow and
   composition are the outputs.
3. Explain why a PINN trained with $$L_p=0$$ at all training points can still violate the balance at a new input.

## Further reading

PINNs: [Raissi et al. (2019)](../references.md), [Karniadakis et al. (2021)](../references.md), [Cuomo et al. (2022)](../references.md); training
pathologies: [Wang et al. (2022)](../references.md), [Krishnapriyan et al. (2021)](../references.md); physics-constrained surrogates without labeled
data: [Zhu et al. (2019)](../references.md). The membrane example follows the PCML workshop ([Zavala and Mukherjee, 2026](../references.md)).
