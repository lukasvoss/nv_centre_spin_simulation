% Choose a value for the spin
s = 5/2;

% magnetic quantum number equals the value of s
m = s;

% natural units
hbar = 1;

% create an zero matrix with dimension 2s+1
d = 2*s+1;
% x Spin matrix and z Spin matrix
S_x = zeros(d, d); S_z = zeros(d,d);

% filling the Spin matrices with its values
for a = 1:d
    for b = 1:d
        % filling up the matrices with the generalized formular for spins
        % of any dimension d
        S_x(a, b) = hbar/2 * (eq(a, b+1) + eq(a+1, b))*sqrt((s+1)*(a+b-1)-a*b);
        S_z(a, b) = hbar*(s+1-b)*eq(a,b);
        
    end
end

psi = zeros(d, 1); chi = zeros(d, 1);
psi(1) = 1; chi(d) = 1;

% The product state
Phi = kron(psi, chi);

% matrices for the interaction hamiltonian
A = 1/m * S_x;
B = 1/m * S_x;

% Hamiltonian of the system and the Hamiltonian of the environment
% being the sigma z matrix
H1 = hbar/2 * kron(S_z, eye(d));
H2 = hbar/2 * kron(eye(d), S_z);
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


