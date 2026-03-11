% Number of outer loops to sample the inner code
q = 10^(4)

H_I_vec = [];
counter_jump = [];

for u = 1:q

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
    
    H_S = hbar/2 * [1 0; 0 -1];
    H_E = hbar/2 * [1 0; 0 -1];
  
    % Operator A and B are chosen to be the sigma x matrix
    A = [0 1;1 0];
    B = [0 1;1 0];
    H_I = - hbar * kron(A,B);
    
    % Unitary time evolution operator
    dt = 10^(-2);
   
    % the maximum time we want to look at/how long shall the simulation
    % last?
    t_max = 0.5; 
    t = 0:dt:t_max;
    [~,n] = size(t);
    % Die folgende Anweisung erzeugt einen Programmabbruch, wenn tmax kein
    % Vielfaches von dt ist. Kleine Rundungsfehler bleiben erlaubt.
    assert(abs(t_max-max(t))<2*eps); 

  % a counter that will denote the number of jumps per iteration over the
  % absolute time scale
    counter = 0;
    integralG = 0;
    
     % calculate the corresponding waited time with the inverse of
     % the cdf
     x = rand(); z = - log(1-x);
    
    % a inner loop that regards the actions taking place in each time step dt on the absolute time scale 
    for k = 1:n
        
        % calculate the jump rate gamma  for each time step dt
        gamma = (norm(A*psi)*norm(B*chi))/(norm(psi)*norm(chi));

        % Unitary Propagation till the time z
        U_S = expm(-1i * H_S * dt);
        U_E = expm(-1i * H_E * dt);

        integralG = integralG + gamma*dt;

        psi = U_S * psi + 0.5 * psi * gamma * dt;
        chi = U_E * chi + 0.5 * chi * gamma * dt;
        
        if integralG >= z 

            % After being propagated unitarially to the point in time z, a jump
            % shall happen
            psi = sqrt(1i)*(norm(psi))/(norm(A*psi))*A*psi;
            chi = sqrt(1i)*(norm(chi))/(norm(B*chi))*B*chi;   
            
            counter = counter + 1;
            integralG = 0;

           % calculate the corresponding waited time with the inverse of
           % the cdf
            x = rand(); z = - log(1-x);
        end
        
    end
        % calculate the combined state
        Phi = kron(psi, chi);
        counter_jump(u) = counter;
end

sum_of_jumps = 0;

for p = 1:length(counter_jump)

        sum_of_jumps = sum_of_jumps + counter_jump(p);

end   

% Expected number of jumps per run over the time scale
expval_jumps = sum_of_jumps/q;
 
    
    
    
    
    
    