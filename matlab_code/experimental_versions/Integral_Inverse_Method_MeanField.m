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
    
     % Mean-field shift of the operators A and B
    meanA = (psi' * A * psi)/(psi' * psi);
    meanB = (chi' * B * chi)/(chi' * chi);
    deltaA = A - meanA;
    deltaB = B - meanB;

     H_I = - hbar * kron(deltaA, deltaB);

   
    counter = 0;

     % n iterations for calculating the state of psi 
    for k = 1:n
        
        integralG = 0;
       
        % draw a uniformally distributed number between zero and one
        x = rand();

        % calculate the corresponding waited time with the inverse of
        % the cdf
        z = - log(1-x);
        
               
        % calculate the jump rate gamma
        gamma = (norm(deltaA*psi)*norm(deltaB*chi))/(norm(psi)*norm(chi));

        % Unitary Propagation till the time z
        U_S = expm(-1i * H_S * dt);
        U_E = expm(-1i * H_E * dt);

        integralG = integralG+gamma*dt;

        psi = U_S * psi +  1i * A * meanB * psi * dt + 0.5 * gamma * psi * dt;
        chi = U_E * chi + 1i * meanA * B * chi * dt + 0.5 * gamma * chi * dt;               

        if integralG > z 

            % After being propagated unitarially to the point in time z, a jump
            % shall happen
            psi = sqrt(1i)*((norm(psi))/(norm(deltaA*psi)))*deltaA*psi;
            chi = sqrt(1i)*((norm(chi))/(norm(deltaB*chi)))*deltaB*chi;     
    
            counter = counter + 1;
           
        end
        
        
    end
    
  % calculate the combined state
  Phi = kron(psi, chi);
          
  H_I_vec(u) = Phi' * H_I * Phi;   
  counter_jump(u) = counter;
    
end


% sets the initial sum of the vector components of vector H_I_vec to zero
H_I_sum = 0;

for p = 1:length(H_I_vec)

        H_I_sum = H_I_sum + H_I_vec(p);

end 

expval_H_I = H_I_sum/q;        
 
fprintf("\nDer Erwartungswert des Interaction-Hamiltonians betreagt: %f ", expval_H_I)

    
    
    
    
    
    