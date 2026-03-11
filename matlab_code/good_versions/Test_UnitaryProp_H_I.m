psi = 1/sqrt(2) * [1; 1i];
chi = 1/sqrt(2) * [1i; 1];

Phi = kron(psi, chi);

hbar = 1;

sigma_x = [0 1; 1 0];
sigma_z = [1 0; 0 -1];

A = sigma_x; B = sigma_x;

H1 = hbar/2 * kron(sigma_z, eye(2));
H2 = hbar/2 * kron(eye(2), sigma_z);
H_I = - hbar * kron(A, B);

H = H1 + H2 + H_I;

dt = 10^(-2);
t_max = 1; 
t = 0:dt:t_max;
[~,n] = size(t);
assert(abs(t_max-max(t))<2*eps); 

U = expm(-1i * H * dt);

for k = 1:n
    Phi = U * Phi;
end

fprintf("Der Erwartungswert der Spur der Dichtematrix betraegt: %f ", trace(Phi*Phi'))
fprintf("\nDer Erwartungswert des Interaction-Hamiltonians betraegt: %f ", Phi'*H_I*Phi)