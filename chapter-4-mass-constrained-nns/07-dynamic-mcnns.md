# Dynamic MCNNs

For dynamic data the key question is whether the **holdup** (accumulation) can be measured.

* **Holdup not available** (typical for distributed units): balances can only be imposed during steady-state periods.
  *Approach 1* partitions the record into steady-state zones (e.g., where the deviation from the zone mean stays within
  ±0.5%), trains an MCNN on those zones, and trains a parallel nonlinear dynamic network (NARX-type RNN) on the
  residuals between the data and the MCNN outputs. *Approach 2* trains a hybrid **series** static–dynamic network
  (NLS–NLD or NLD–NLS) on the whole record with the balances imposed at the steady-state zones.
* **Holdup available** (e.g., a CSTR with known volume): the balance becomes a dynamic constraint
  $$\frac{dn_e}{dt}=\sum_i n_{e,i}F_{in}C_{i,f}-\sum_in_{e,i}F_{out}C_i$$ and can be imposed at every time step through a DDR
  block.

The NARX network with one output delay is $$y_{NN}(t+1)=\phi\big(u(t+1),y(t);\theta\big)$$; the hybrid series and
parallel static–dynamic networks and their sequential training algorithms are described in
[Mukherjee and Bhattacharyya (2023)](../references.md).
