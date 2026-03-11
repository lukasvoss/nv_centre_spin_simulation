% Number of outer loops to sample the inner code
l = 20000

% empty vector that stores the values for the combined state Phi1 for each
% loop
PHI1 = zeros(4, l);

H_I_vec = [];


for u = 1:l
    
    
    % initial state of the system starting with psi1 as a two dimensional row
    % vector in the Heisenberg interaction picture, so states are constant
    psi1 = 1/sqrt(2) * [1; 1i];
    chi1 = 1/sqrt(2) * [1i; 1];

    % 4 dimensional state vector of the combined system
    Phi1 = kron(psi1, chi1);


    h = 6.62607004 * 10^(-34);
    % Assuming natural constants: hbar = 1
    hbar = 1;
    % hbar = h/(2*pi)
    % Hamiltonian of the system and the Hamiltonian of the environment
    % being the sigma z matrix
    H1 = hbar/2 * [1 0; 0 -1];
    H2 = hbar/2 * [1 0; 0 -1];

    % Operator A and B are chosen to be the sigma x matrix
    A = [0 1;1 0];
    B = [0 1;1 0];
    H_I = - hbar/2 * kron(A,B);
    
    % Unitary time evolution operator
    % for relavitely high values of dt one finds a nice histogram of the
    % waiting time
    dt = 10^(-2);
    U1 = expm(-1i * H1 * dt);
    U2 = expm(-1i * H2 * dt);
   

    % Stops the program if t_max is not a multiple of dt. Small errors due
    % to rounding remain allowed

    t_max = 0.4; 
    t = 0:dt:t_max;
    [~,n] = size(t);
    assert(abs(t_max-max(t))<2*eps); 


    % An empty vector that stores the norm of the state vectors at each point
    % of time during the interval with time steps dt
    Phi1_nrm = [];
    % An empty vector that stores the indices of the points of time when a jump happened 
    jumpindex_prep = zeros(1,n);

    % histogram values to be stored
    vec1 = [];
    counter1 = 0;
    i = 1; % index of vec1

    % Two empty vector that will later store the norm of the wavefunction over
    % time
    psi_nrm = [];
    chi_nrm = [];


    % n iterations for calculating the state of psi 
    for k = 1:n

        % calculate the jump rate gamma  for each time step dt
        gamma1 = (norm(A*psi1)*norm(B*chi1))/(norm(psi1)*norm(chi1));

        % probability for a jump during the time interval dt for each time
        prob1 = gamma1*dt;

        % starting a Bernoulli experiment whether a jump occurs or not
        dN1 = randsrc(1,1,[0,1;1-prob1,prob1]);


            if dN1 == 1
            % The jump term symmetrized
                psi1 = sqrt(1i)*((norm(psi1))/(norm(A*psi1)))*A*psi1;
                chi1 = sqrt(1i)*((norm(chi1))/(norm(B*chi1)))*B*chi1;   

                % Catches the index when a jump occurs
                jumpindex_prep(k) = k;

                % if there was a jump one stores the value of the waiting time
                % till the jump occured
                vec1(i) = counter1;
                % move one place further in vec1
                i = i + 1;
                % reset the counter after a jump has occured
                counter1 = 0;

            else 
                % Unitary propagation if no jump occurs 

                psi1 = U1 * psi1 + 0.5 * psi1 * gamma1 * dt;
                chi1 = U1 * chi1 + 0.5 * chi1 * gamma1 * dt;


                % when there was no jump the counter for the waiting time will
                % increase by one (for one time step dt without a jump)
                counter1 = counter1 + 1;


            end

            Phi1 = kron(psi1, chi1);     

            Phi1_nrm(k) = norm(Phi1);

            psi_nrm(k) = norm(psi1);
            chi_nrm(k) = norm(chi1);
            
            
            
            
    end
    


        PHI1(:,u) = Phi1;  
        
        H_I_vec(u) = Phi1' * H_I * Phi1;

        
       
end 

% calculate the sum of all kronecker products beeing stored in the matrix
% PHI1 columnwise
PHI1_sum = zeros(4,1);


 for r = 1:l

        PHI1_sum = PHI1_sum + PHI1(:,r);

 end 

 
  % sets the initial sum of the vector components of vector H_I_vec to zero
  H_I_sum = 0;

for p = 1:l

        H_I_sum = H_I_sum + H_I_vec(p);

end 

expval = PHI1_sum/l;

expval_H_I = H_I_sum/(l);        
 

fprintf("Der Erwartungswert der Spur betraegt: %f5 ", norm(expval))
fprintf("\nDer Erwartungswert des Interaction-Hamiltonians betreagt: %f5 ", expval_H_I)
