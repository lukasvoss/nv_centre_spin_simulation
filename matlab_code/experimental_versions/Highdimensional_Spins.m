tic

% Number of outer loops to sample the inner code
l = 10^(7)

PHI = zeros(36, l);

for u = 1:l

    % highdimensional initial state vectors with large m
    psi =  [1; 0; 0; 0; 0; 0];
    chi =  [0; 0; 0; 0; 0; -1];
    
    m = 5/2;
    

    % The product state
    Phi = kron(psi, chi);

    % spin matrix for spin = 5/2
    S_x = 1/2 * [0 sqrt(5) 0 0 0 0; sqrt(5) 0 2*sqrt(2) 0 0 0; 0 2*sqrt(2) 0 3 0 0; 0 0 3 0 2*sqrt(2) 0; 0 0 0 2*sqrt(2) 0 sqrt(5); 0 0 0 0 sqrt(5) 0];
    S_z = 1/2 * [5 0 0 0 0 0; 0 3 0 0 0 0; 0 0 1 0 0 0; 0 0 0 -1 0 0 ; 0 0 0 0 -3 0; 0 0 0 0 0 -5];

    % natural units
    hbar = 1;

    % Hamiltonian of the system and the Hamiltonian of the environment
    % being the sigma z matrix
    H1 = hbar/2 * S_z;
    H2 = hbar/2 * S_z;

    % operators for the jump
    A = 1/m * S_x; 
    B = 1/m * S_x;

    % Unitary time evolution operator  
    dt = 10^(-2);
    U1 = expm(-1i * H1 * dt);
    U2 = expm(-1i * H2 * dt);

    % Stops the program if t_max is not a multiple of dt. Small errors due
    % to rounding remain allowed
    t_max = 1; 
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
            chi = sqrt(1i)*((norm(chi))/(norm(B*chi)))*B*chi;  

        else 
            % Unitary propagation if no jump occurs 
            psi = U1 * psi + 0.5 * psi * gamma * dt;
            chi = U1 * chi + 0.5 * chi * gamma * dt;

        end

    end
    
    % at the end of every run through the outer loop, the product state is calculated
    Phi = kron(psi, chi);    
    % storing said product state in the column of a matrix
    PHI(:,u) = Phi; 
    
end


PHI_sum = zeros(36,1);

% calculate the sum of all kronecker products beeing stored in the matrix
% PHI1 columnwise
for r = 1:l
    
    PHI_sum = PHI_sum + PHI(:,r); 
    
end 

PHI_mean = PHI_sum/l;
fprintf("Der Erwartungswert betraegt: %f ", norm(PHI_mean))
expal_trace = trace(PHI_mean*PHI_mean');
fprintf("\nDer Erwartungswert der Spur der Dichtematrix : %f ", expal_trace)

toc
