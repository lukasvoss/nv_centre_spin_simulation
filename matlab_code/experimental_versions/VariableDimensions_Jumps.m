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
l = 10^(4)

Phi_matrix = zeros(d^2, l);

for u = 1:l

    psi = zeros(d, 1); chi = zeros(d, 1);
    psi(1) = 1; chi(d) = 1;

    % matrices for the jumps
    A = 1/m * S_x;
    B = 1/m * S_x;

    % Hamiltonian of the system and the Hamiltonian of the environment
    % being the sigma z matrix
    H1 = hbar/2 * S_z;
    H2 = hbar/2 * S_z;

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

    % n iterations for calculating the state of psi and chi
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
            chi = U2 * chi + 0.5 * chi * gamma * dt;

        end

    end
    
    % at the end of every run through the outer loop, the product state is calculated
    Phi = kron(psi, chi);    
    % storing said product state in the column of a matrix
    Phi_matrix(:,u) = Phi; 
    
end


Phi_sum = zeros(d^2,1);

Phi_norm_expval = zeros(1, l);
Phi_trace_expval = zeros(1, l);

for r = 1:l
    
    Phi_sum = Phi_sum + Phi_matrix(:,r); 
    % calculates the expectation value for each iteration through the
    % outer loop of the combined state's (Phi) norm 
    Phi_norm_expval(r) = norm(Phi_sum/r); 
    % expected value of the combined state Phi
    Phi_mean = Phi_sum/r;
    Phi_trace_expval(r) = trace(Phi_mean*Phi_mean'); 

end

% plots the convergence of the expected value of the combined state's norm
x_plt = 1:l;
plot(x_plt, Phi_norm_expval, 'LineWidth', 1.5);
hold on
plot(x_plt, Phi_trace_expval, 'LineWidth', 1.5);
hold on
legend('$\langle |\!| \Phi |\!| \rangle$','$\langle \mathrm{tr}(\rho) \rangle$', 'interpreter', 'latex', 'FontSize', 34, 'Location', 'northeast')
title('$\mathrm{Convergence} \, \mathrm{with} \, \mathrm{spin} \, s = \frac{5}{2}$', 'interpreter','latex');
% Make labels for the two axes.
set(gca,'FontSize', 30);
xlabel('number of samples', 'interpreter','latex');
ylabel('expectation value', 'interpreter','latex');
set(gca, 'XScale', 'log')
hold off


% % calculate the sum of all kronecker products beeing stored in the matrix
% % PHI1 columnwise
% for r = 1:l
%     
%     PHI_sum = PHI_sum + PHI(:,r); 
%     
% end 

PHI_mean = Phi_sum/l;
fprintf("Der Erwartungswert betraegt: %f ", norm(PHI_mean))
expval_trace = trace(PHI_mean*PHI_mean');
fprintf("\nDer Erwartungswert der Spur der Dichtematrix : %f ", expval_trace)

