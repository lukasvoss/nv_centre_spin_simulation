% Number of outer loops to sample the inner code
l = 10^(4)

H_I_vec = [];
Phi_matrix = zeros(4, l);

for u = 1:l
    
    % initial state of the system starting with psi1 as a two dimensional row
    % vector in the Heisenberg interaction picture, so states are constant
    psi = 1/sqrt(2) * [1; 1i];
    chi = 1/sqrt(2) * [1i; 1];
    % 4 dimensional state vector of the combined system
    Phi = kron(psi, chi);

    % Assuming natural constants: hbar = 1
    hbar = 1;
 
    % Hamiltonian of the system and the Hamiltonian of the environment
    % being the sigma z matrix
    s_z = [1 0; 0 -1];
    H_S = hbar/2 * s_z;
    H_E = hbar/2 * s_z;

    % Operator A and B are chosen to be the sigma x matrix
    A = [0 1;1 0];
    B = [0 1;1 0];
    H_I = - hbar * kron(A,B);
    
    % Unitary time evolution operator
    dt = 10^(-2);
    U_S = expm(-1i * H_S * dt);
    U_E = expm(-1i * H_E * dt);
    
    % Stops the program if t_max is not a multiple of dt. Small errors due
    % to rounding remain allowed
    t_max = 0.5; 
    t = 0:dt:t_max;
    [~,n] = size(t);
    assert(abs(t_max-max(t))<2*eps); 
    
    % n iterations for calculating the state of psi 
    for k = 1:n

        % calculate the jump rate gamma  for each time step dt
        gamma = (norm(A*psi)*norm(B*chi))/(norm(psi)*norm(chi));

        % probability for a jump during the time interval dt for each time
        prob = gamma*dt;

        % starting a Bernoulli experiment whether a jump occurs or not
        dN = rand();

            if dN < prob
            % The jump term symmetrized
                psi = sqrt(1i)*((norm(psi))/(norm(A*psi)))*A*psi;
                chi =  sqrt(1i)*((norm(chi))/(norm(B*chi)))*B*chi;   

            else 
            % Unitary propagation if no jump occurs 
                psi =   U_S * psi +  0.5 * gamma * psi * dt;
                chi =   U_E * chi + 0.5 * gamma * chi * dt;

            end
            
    end
    
        Phi = kron(psi, chi);    
        Phi_matrix(:,u) = Phi;  
        H_I_vec(u) = Phi' * H_I * Phi;

end 
 
% sets the initial sum of the vector components of vector H_I_vec to zero
H_I_sum = 0;

for p = 1:length(H_I_vec)

        H_I_sum = H_I_sum + H_I_vec(p);

end 

Phi_vec_sum = zeros(4,1);

for r = 1:l
    
    Phi_vec_sum = Phi_vec_sum + Phi_matrix(:,r); 
    
end 


expval_Phi = Phi_vec_sum/l;
fprintf("Der Erwartungswert der Norm von Phi betraegt: %f ", norm(expval_Phi))

density_matrix = expval_Phi * expval_Phi';
fprintf("\nDer Erwartungswert der Spur der Dichtematrix betraegt: %f ", trace(density_matrix))

expval_H_I = H_I_sum/(l);        
fprintf("\nDer Erwartungswert des Interaction-Hamiltonians betraegt: %f ", expval_H_I)
