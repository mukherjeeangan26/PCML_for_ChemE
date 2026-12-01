# Architecture

<figure><img src="../figures/mcnn_architecture.svg" alt="Block-oriented architecture of MCNN, MECNN and METCNN models: a neural network followed by a data-reconciliation block
that enforces the physics."><figcaption><p>Block-oriented architecture of MCNN, MECNN and METCNN models: a neural network followed by a data-reconciliation block
that enforces the physics.</p></figcaption></figure>

The MCNN is a neural network followed by a **data-reconciliation (DR) block** — steady-state (SDR) or dynamic (DDR) —
whose outputs $$y_{MCNN}$$ satisfy the balances. The DR block supplies the degrees of freedom needed to satisfy the
equality constraints; it is itself an optimization problem, so the MCNN has no closed form in general. If the
constraints can be solved explicitly, any closed-form transformation can replace it (Chapters 2–3).
