# Constraints

For outputs that include phase flows $$V,L$$, compositions $$x_i,y_i$$ and temperature $$T$$:

* **Compositions:** $$\sum_i x_i = 1$$, $$\sum_i y_i = 1$$ (additional mass constraints).
* **Phase equilibrium:** $$y_i = K_i(T,P,x,y)\,x_i$$, e.g. modified Raoult's law
  $$y_iP=\gamma_i(x,T)\,x_i\,P_i^{sat}(T)$$, or K-values from an equation of state.
* **Enthalpy with non-ideality:** $$h = h^{ig} + h^{ex}$$, where departure functions $$h^{ex}$$ come from an equation of
  state (e.g., Peng–Robinson or virial) and depend on temperature, pressure and composition.

The training problem of Chapter 5 gains the constraints $$h_T(u,y)=0$$. These relations are strongly nonlinear (vapor
pressures are exponential in $$1/T$$) — a setting where the simultaneous approach with an interior-point solver is
particularly useful.
