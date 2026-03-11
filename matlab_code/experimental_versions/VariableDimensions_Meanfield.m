tic
% Choose a value for the spin
s = 5/2;

% magnetic quantum number equals the value of s
m = s;

% natural units
hbar = 1;

% create an zero matrix with dimension 2s+1
d = 2*s+1;
% x Spin matrix and z Spin matrix
S_x = zeros(d, d); S_z = zeros(d,d);

% filling the Spin matrices with its values
for a = 1:d
    for b = 1:d
        % filling up the matrices with the generalized formular for spins
        % of any dimension d
        S_x(a, b) = hbar/2 * (eq(a, b+1) + eq(a+1, b))*sqrt((s+1)*(a+b-1)-a*b);
        S_z(a, b) = hbar*(s+1-b)*eq(a,b);
    end
end

% Number of outer loops to sample the inner code
l = 10^(3)

PHI = zeros(d^2, l);
Phi_norm = zeros(l, 1);

counter_vec = zeros(l, 1);

for u = 1:l

    psi = zeros(d, 1); chi = zeros(d, 1);
    psi(1) = 1; chi(d) = 1;
    
%     psi(1) = 1; psi(2) = 1i;
%     psi = 1/sqrt(2) * psi;
%     
%     chi(d-1) = -1; chi(d) = -1i;
%     chi = 1/sqrt(2) * chi;

    % The product state
    Phi = kron(psi, chi);

    % Hamiltonian of the system and the Hamiltonian of the environment
    % being the spin z matrix
    H1 = hbar/2 * S_z;
    H2 = hbar/2 * S_z;
    
    % matrices for the jumps
    A = 1/m * S_x;
    B = 1/m * S_x; 
    
    % Unitary time evolution operator0
    dt = 10^(-2);
    U1 = expm(-1i * H1 * dt);
    U2 = expm(-1i * H2 * dt);

    % Stops the program if t_max is not a multiple of dt. Small errors due
    % to rounding remain allowed
    t_max = 1; 
    t = 0:dt:t_max;
    [~,n] = size(t);
    assert(abs(t_max-max(t))<2*eps); 
    
    counter_vec(u) = 0;

    % n iterations for calculating the state of psi and chi
    for k = 1:n
        
         % performing the mean field shift
         meanA = (psi'*A*psi)/(psi'*psi); deltaA = A - meanA*eye(size(A));
         meanB = (chi'*B*chi)/(chi'*chi); deltaB = B - meanB*eye(size(B));

        % calculate the jump rate gamma  for each time step dt
        gamma = (norm(deltaA*psi)*norm(deltaB*chi))/(norm(psi)*norm(chi));

        % probability for a jump during the time interval dt for each time
        prob = gamma*dt;

        % starting a Bernoulli experiment whether a jump occurs or not
        dN = rand();

        if dN < prob

            % The jump term symmetrized
            psi = sqrt(1i)*((norm(psi))/(norm(deltaA*psi)))*deltaA*psi;
            chi = sqrt(1i)*((norm(chi))/(norm(deltaB*chi)))*deltaB*chi;  
            counter_vec(u) = counter_vec(u) + 1;

        else 
            % Unitary propagation if no jump occurs 
            psi = U1 * psi +1i*A*meanB*psi*dt + 0.5 * psi * gamma * dt;
            chi = U2 * chi +1i*meanA*B*chi*dt + 0.5 * chi * gamma * dt;

        end

    end
    
    % at the end of every run through the outer loop, the product state is calculated
    Phi = kron(psi, chi);    
    % storing said product state in the column of a matrix
    PHI(:,u) = Phi; 
    Phi_norm(u) = norm(PHI(:,u));
    
end


PHI_sum = zeros(d^2,1);

% calculate the sum of all kronecker products beeing stored in the matrix
% PHI columnwise
for r = 1:l
    
    PHI_sum = PHI_sum + PHI(:,r); 
    
end 

PHI_mean = PHI_sum/l;
fprintf("Der Erwartungswert der Norm von Phi betraegt: %f ", norm(PHI_mean))
expval_trace = trace(PHI_mean*PHI_mean');
fprintf("\nDer Erwartungswert der Spur der Dichtematrix : %f ", expval_trace)

toc