# Energy balances in measured variables

**Adiabatic heat exchanger (superheater/reheater).** With hot stream $$h$$ and cold stream $$c$$ and no losses,

$$
m_h\big[h_h(T_{h,in})-h_h(T_{h,out})\big] = m_c\big[h_c(T_{c,out})-h_c(T_{c,in})\big].
$$

Mass is trivially conserved, so this model is an energy-constrained NN (ECNN). For a distributed model the same balance
is imposed on every control volume between measurement locations.

**Non-isothermal reactor with a cooling jacket.** Adding the reactor and jacket balances eliminates the unmeasured
heat transfer term. The heat released by reaction involves unknown rates, but with species enthalpies of formation
$$h_i$$ (consistent with the reaction enthalpies, $$\Delta H_j=\sum_i\nu_{ij}h_i$$) and the steady-state species balances it
can be written with the outlet composition:

$$
F\rho c_p(T_0-T) + F\sum_i h_i\,(C_{i,f}-C_i) = F_j\rho_jc_{p,j}\,(T_j-T_{j0}).
$$

The balance holds for any kinetics. Together with the atom balances it gives the MECNN constraints.

**Electrically heated reactor.** When electrical energy is converted to heat, the measured heat input (e.g., heater
power per element) appears as an input term in each control-volume balance ([Mukherjee and Bhattacharyya, 2024a](../references.md)).
