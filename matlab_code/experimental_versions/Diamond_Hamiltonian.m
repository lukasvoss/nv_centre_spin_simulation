% choose the isotope of nitrogen
N_isotope = 14;

% Choose a value for the electronic spin
S = 1;

% Choose a value for the nuclear spin -  
% 15N has I = 1/2, 14N has I = 1
if N_isotope == 15
    I = 1/2; 
elseif N_isotope == 14
    I = 1;
else
    print("! You entered a wrong isotope !");
end

% magnetic quantum number equals the value of S
m = S; 

% natural units
hbar = 1;

% sets the dimensionality of the electronic hilbert space
d_s = 2*S+1;

% sets the dimensionality of the nucleus hilbert space
d_i = 2*I+1;

% x Spin matrix and z Spin matrix
% S_x_e = zeros(d_s, d_s); S_y_e = zeros(d_s, d_s); S_z_e = zeros(d_s,d_s);

% filling the Spin matrices with its values
for a = 1:d_s
    for b = 1:d_s
        % filling up the matrices with the generalized formular for spins
        % of any dimension d
        S_x_e(a, b) = hbar/2 * (eq(a, b+1) + eq(a+1, b))*sqrt((S+1)*(a+b-1)-a*b);
        S_y_e(a, b) = 1i * hbar/2 * (eq(a, b+1) - eq(a+1, b))*sqrt((S+1)*(a+b-1)-a*b);
        S_z_e(a, b) = hbar*(S+1-b)*eq(a,b);    
    end
end

for a = 1:d_i
    for b = 1:d_i
        % filling up the matrices with the generalized formular for spins
        % of any dimension d
        I_x_n(a, b) = hbar/2 * (eq(a, b+1) + eq(a+1, b))*sqrt((I+1)*(a+b-1)-a*b);
        I_y_n(a, b) = 1i * hbar/2 * (eq(a, b+1) - eq(a+1, b))*sqrt((I+1)*(a+b-1)-a*b);
        I_z_n(a, b) = hbar*(I+1-b)*eq(a,b);
    end
end

% fine structure splitting: 2,88 GHz
D_ges = 2.88; % * 10^(9); 
% nuclear electric quadrupole parameter (He), only applies for 14N
if I == 1
    P_ges = - 5.04;
else
    P_ges = 0;
end

% axial and non-axial magnetic hyperfine parameters


% Gali experiment: 
A_ges_perpendicular_14N = -2.7; %*10^(6);
% Felton experiment: 
A_ges_parallel_14N = -2.14; %*10^(6); 


% Gali experiment: 
A_ges_perpendicular_15N = 3.65; %*10^(6);
% Felton experiment: 
A_ges_parallel_15N = 3.03; %*10^(6); 


S_x = kron(S_x_e, eye(size(I_x_n)));
S_y = kron(S_y_e, eye(size(I_y_n)));
S_z = kron(S_z_e, eye(size(I_z_n)));

I_x = kron(eye(size(S_x_e)), I_x_n);
I_y = kron(eye(size(S_y_e)), I_y_n);
I_z = kron(eye(size(S_z_e)), I_z_n);

if N_isotope == 15
    H_ges = D_ges * (S_z^2 - S*(S+1)/3 * eye(size(S_z))) + A_ges_parallel_15N * S_z * I_z + A_ges_perpendicular_15N * (S_x * I_x + S_y * I_y) + P_ges * (I_z^2 - I*(I-3)/3 * eye(size(I_z)));
else
    H_ges = D_ges * (S_z^2 - S*(S+1)/3 * eye(size(S_z))) + A_ges_parallel_14N * S_z * I_z + A_ges_perpendicular_14N * (S_x * I_x + S_y * I_y) + P_ges * (I_z^2 - I*(I-3)/3 * eye(size(I_z)));
end

eigvals_Hges = eig(H_ges);

fprintf("The eigenvalues of the hamiltonian: %f ")
for j = 1:length(H_ges)
    fprintf("\n %f", eigvals_Hges(j))
end

psi = zeros(d_s, 1); chi = zeros(d_i, 1);
psi(1) = 1; chi(d_i) = 1;

Phi = kron(psi, chi);

% Stops the program if t_max is not a multiple of dt. Small errors due
% to rounding remain allowed
dt = 10^(-2);
t_max = 5; 
t = 0:dt:t_max;
[~,n] = size(t);
assert(abs(t_max-max(t))<2*eps); 

U = expm(-1i/hbar * H_ges * dt);

for k = 1:n
    Phi = U * Phi;
end

