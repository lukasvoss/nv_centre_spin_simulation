% initial state of the system starting with psi1 as a two dimensional row
% vector in the Heisenberg interaction picture, so states are constant
psi = 1/sqrt(2) * [1; 1i];
chi = 1/sqrt(2) * [1i; 1];

% 4 dimensional state vector of the combined system
Phi = kron(psi, chi);

% Assuming natural constants: hbar = 1
hbar = 1; 

% Operator A and B are chosen to be the x-Pauli spin matrix 
A = [0 1;1 0];
B = [0 1;1 0];

% pauli z spin matrix
s_z = [1 0; 0 -1];

% Four dimensional Hamiltonians
H_S = hbar/2 * kron(s_z, eye(2));
H_E = hbar/2 * kron(eye(2), s_z);
H_I = - hbar * kron(A, B);
H = H_S + H_E + H_I;

% Unitary time evolution operators and the incremental time step dt
dt = 10^(-2);
U = expm(-1i/hbar * H * dt);

% defines the absolute time scale
t_max = 1; 
t = 0:dt:t_max;
[~,n] = size(t);
% Die folgende Anweisung erzeugt einen Programmabbruch, wenn t_max kein
% Vielfaches von dt ist. Kleine Rundungsfehler bleiben erlaubt.
assert(abs(t_max-max(t))<2*eps); 

% propagation of Phi on the time scale
for k = 1:n

    % Unitary propagation of the combines state Phi
    Phi = U * Phi;

end

% takes the expected value of the interaction Hamiltonian
H_I_expval = Phi' * H_I * Phi;

fprintf("Die Norm von Phi betraegt: %f ", norm(Phi))
fprintf(" \nDer Erwartungswert des Interaction-Hamiltonians betreagt: %f ", H_I_expval)

