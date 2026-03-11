% Number of outer loops to sample the inner code
q = 10^(1)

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
    t_max = 5; 
    t = 0:dt:t_max;
    [~,n] = size(t);
    % Die folgende Anweisung erzeugt einen Programmabbruch, wenn tmax kein
    % Vielfaches von dt ist. Kleine Rundungsfehler bleiben erlaubt.
    assert(abs(t_max-max(t))<2*eps); 

    % a counter that will denote the number of jumps per iteration over the
    % absolute time scale
    counter = 0;
    
    integral_Z = 0;
    integral_ti = 0;
    
    % a vector that will store the values for z for each iteration 
    z_vec = zeros(1, n);
    
    % a inner loop that regards the actions taking place in each time step dt on the absolute time scale 
    for k = 1:n
        
        % draw a uniformally distributed number between zero and one
        x = rand();

        % calculate the corresponding waited time with the inverse of
        % the cdf
        z = - log(1-x);
        z_vec(k) = z;
        
        % calculate the jump rate gamma  for each time step dt
        gamma = (norm(A*psi)*norm(B*chi))/(norm(psi)*norm(chi));

        % Unitary Propagation till the time z
        U_S = expm(-1i * H_S * dt);
        U_E = expm(-1i * H_E * dt);

        
        % calculates the integral by adding the taken time steps on the 
        % absolute time scale to the current value  
        integral_Z = integral_Z + round(z_vec(k)/dt, 0)*gamma*dt;
        
        if k > 1
        
            integral_ti = integral_ti + round(z_vec(k-1)/dt, 0)*gamma*dt;

        end 
        
        integral_diff = integral_Z - integral_ti;
        
        % Unitary Propagation
        psi = U_S * psi + 0.5 * psi * gamma * dt;
        chi = U_E * chi + 0.5 * chi * gamma * dt;
        
        if integral_diff >= z 

            % After being propagated unitarially to the point in time z, a jump
            % shall happen
            psi = sqrt(1i)*(norm(psi))/(norm(A*psi))*A*psi;
            chi = sqrt(1i)*(norm(chi))/(norm(B*chi))*B*chi;   
            counter = counter + 1;
           
            
        end
        
        k = k + round(z/dt, 0);
        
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

    
    
    