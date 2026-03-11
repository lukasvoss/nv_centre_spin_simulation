l = 2*10^(4);

Phi_matrix = zeros(4, l);

for u = 1:l

    psi = 1/sqrt(2) * [1; 1i];
    chi = 1/sqrt(2) * [1i; 1];

    Phi = kron(psi, chi);

    hbar = 1;

    sigma_x = [0 1; 1 0];
    sigma_z = [1 0; 0 -1];

    A = sigma_x; B = sigma_x;

    H1 = hbar/2 * sigma_z;
    H2 = hbar/2 * sigma_z;
    H_I = - hbar * kron(A, B);

    dt = 10^(-2);
    t_max = 1; 
    t = 0:dt:t_max;
    [~,n] = size(t);
    assert(abs(t_max-max(t))<2*eps); 

    U1 = expm(-1i * H1 * dt);
    U2 = expm(-1i * H2 * dt);

    for k = 1:n

        gamma = (norm(A*psi)*norm(B*chi))/(norm(psi)*norm(chi));

        prob = gamma*dt;

        dN = rand();

        if dN < prob    
            psi = sqrt(i)*(norm(psi))/(norm(A*psi))*A*psi;
            chi = sqrt(i)*(norm(chi))/(norm(B*chi))*B*chi;
        else
            psi = U1 * psi + 1/2 * gamma * psi * dt;
            chi = U2 * chi + 1/2 * gamma * chi * dt;
        end

    end
    
    Phi = kron(psi, chi);
    Phi_matrix(:,u) = Phi;
end

Phi_sum = 0;

for j = 1:l
    Phi_sum = Phi_sum + Phi_matrix(:, j);
end

expval_Phi = Phi_sum/l;
expval_H_I = expval_Phi' * H_I * expval_Phi;
fprintf("Der Erwartungswert der Spur der Dichtematrix betraegt: %f ", trace(expval_Phi*expval_Phi'))
fprintf("\nDer Erwartungswert des Interaction-Hamiltonians betraegt: %f ", expval_H_I);
