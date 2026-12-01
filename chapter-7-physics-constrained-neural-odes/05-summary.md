# Summary, exercises and further reading

## Key takeaways

* NODEs learn vector fields; structure such as $$\dot x=S\,r(x)$$ makes conservation exact for any learned rates.
* Explicit Runge–Kutta integration preserves linear invariants, so the guarantee holds after discretization.
* More correct structure means better generalization from limited data.

## Exercises

1. Show that $$\mathbf 1^\top S=0$$ implies $$\frac{d}{dt}\sum_i x_i = 0$$ for any rate vector $$r$$.
2. Prove that one step of explicit RK4 preserves $$c^\top x$$ when $$c^\top f(x)=0$$ for all $$x$$.
3. Write a PC-NODE for the Van de Vusse reactor with dilution, $$\dot C = D(C_f - C) + S\,r_\theta(C)$$. Which linear
   combination of states is conserved, and how does it relate to the holdup constraint of Notebook 4.2?

## Further reading

[Chen et al. (2018)](../references.md) (neural ODEs); [Thompson et al. (2026)](../references.md) (physics-constrained NODEs);
[Rackauckas et al. (2020)](../references.md) (universal differential equations); [Lueg et al. (2025)](../references.md) (simultaneous
training of neural DAEs).
