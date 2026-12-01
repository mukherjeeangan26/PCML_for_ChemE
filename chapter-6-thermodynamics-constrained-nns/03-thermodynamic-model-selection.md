# Which thermodynamic model? Selection as part of training

A data-driven modeler may not know which thermodynamic model describes the system. The METCNN training problem
includes the choice among $$K$$ user-supplied candidates as a disjunction,

$$
h_T^{(1)}(u,y)=0\ \ \vee\ \ h_T^{(2)}(u,y)=0\ \ \vee\ \cdots\ \vee\ \ h_T^{(K)}(u,y)=0,
$$

i.e., an outer integer decision. The selected model is the one with the best fit to the training data (minimum bias).
With few candidates, enumeration is the simplest solution; with the same number of parameters this agrees with AICc.
If the correct model is known, only that model is imposed.
