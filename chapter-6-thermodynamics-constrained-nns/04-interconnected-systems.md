# Interconnected systems

Thermodynamic relations need local variables (temperature, pressure, phase compositions) that may not be measured at
every unit. In the acetic-anhydride process of [Mukherjee and Bhattacharyya (2025)](../references.md), the stream between a partial condenser
and a flash drum cannot be characterized, so the **cooler and flash are modeled together** as one block, with
constraints written at its boundaries. Units with adequate measurements (e.g., the reactor) can be modeled
separately, with enthalpy constraints that include departure functions.
