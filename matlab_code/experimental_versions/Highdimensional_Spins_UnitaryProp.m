% highdimensional initial state vectors with large m
psi = [1; 0; 0; 0; 0; 0];
chi = [0; 0; 0; 0; 0; -1];

m = 5/2;

% The product state
Phi = kron(psi, chi);

% spin matrix for spin = 5/2
S_x = 1/2 * [0 sqrt(5) 0 0 0 0; sqrt(5) 0 2*sqrt(2) 0 0 0; 0 2*sqrt(2) 0 3 0 0; 0 0 3 0 2*sqrt(2) 0; 0 0 0 2*sqrt(2) 0 sqrt(5); 0 0 0 0 sqrt(5) 0];
S_z = 1/2 * [5 0 0 0 0 0; 0 3 0 0 0 0; 0 0 1 0 0 0; 0 0 0 -1 0 0 ; 0 0 0 0 -3 0; 0 0 0 0 0 -5];

% natural units
hbar = 1;

% matrices for the interaction hamiltonian
A = 1/m * S_x;
B = 1/m * S_x;

% Hamiltonian of the system and the Hamiltonian of the environment
% being the sigma z matrix
H1 = hbar/2 * kron(S_z, eye(6));
H2 = hbar/2 * kron(eye(6), S_z);
H_I = - hbar * kron(A,B);

H = H1 + H2 + H_I;

% Unitary time evolution operator
dt = 10^(-2);
U = expm(-1i * H * dt);

% Stops the program if t_max is not a multiple of dt. Small errors due
% to rounding remain allowed
t_max = 1; 
t = 0:dt:t_max;
[~,n] = size(t);
assert(abs(t_max-max(t))<2*eps); 


for k = 1:n
    
    Phi = U * Phi;
    
end



