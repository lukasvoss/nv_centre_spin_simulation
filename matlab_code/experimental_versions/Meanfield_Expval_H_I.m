% Number of outer loops to sample the inner code
l = 10^(4)

Phi_matrix = zeros(4, l);

for u = 1:l
    
    % initial state of the system starting with psi1 as a two dimensional row
    % vector in the Heisenberg interaction picture, so states are constant
    psi = 1/sqrt(2) * [1; 1i];
    chi = 1/sqrt(2) * [1i; 1];

    Phi = kron(psi, chi);

    % Assuming natural constants: hbar = 1
    hbar = 1;
    % hbar = h/(2*pi)
    H1 = hbar/2 * [1 0;0 -1];
    H2 = hbar/2 * [1 0;0 -1];

    % Operator A and B are chosen to be the sigma x matrix
    A = [0 1;1 0];
    B = [0 1;1 0];

    % Unitary time evolution operators for each state respectively
    dt = 10^(-2);
    U1 = expm(-1i/hbar * H1 * dt);
    U2 = expm(-1i/hbar * H2 * dt);

    % t_max sets the end point in time of the calculation
    t_max = 1; 
    t = 0:dt:t_max;
    n = t_max/dt;
    %[~,n] = size(t);
    % Stops the program if t_max is not a multiple of dt. Small errors due
    % to rounding remain allowed
    assert(abs(t_max-max(t))<2*eps); 

    % inner for loop calculates the state vectors
    for k = 1:n
        
        % Mean-field shift of the operators A and B
        meanA = (psi' * A * psi)/(psi' * psi);
        meanB = (chi' * B * chi)/(chi' * chi);
        deltaA = A - meanA*eye(size(A));
        deltaB = B - meanB*eye(size(A));
        
        H_I = - hbar * kron(deltaA, deltaB);

         % calculate the jump rate gamma
        gamma = (norm(deltaA*psi)*norm(deltaB*chi))/(norm(psi)*norm(chi));
        
        % probability for a jump during the time interval dt
        prob = gamma*dt;

        % starting a Bernoulli experiment whether a jump occurs or not
        dN = rand();

            if dN < prob
            % The jump term
                psi = sqrt(1i)*((norm(psi))/(norm(deltaA*psi)))*deltaA*psi;
                chi = sqrt(1i)*((norm(chi))/(norm(deltaB*chi)))*deltaB*chi;
               
            else 
            % Unitary propagation if no jump occurs with correction terms  
                psi = U1 * psi +  1i * A * meanB * psi * dt + 0.5 * gamma * psi * dt;
                chi = U2 * chi + 1i * meanA * B * chi * dt + 0.5 * gamma * chi * dt;               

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
    


