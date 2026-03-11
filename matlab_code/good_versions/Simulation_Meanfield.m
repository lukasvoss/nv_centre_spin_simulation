tic
% Number of outer loops to sample the inner code
l = 5*10^(3)

Phi_matrix = zeros(4, l);

for u = 1:l
    
    % initial state of the system starting with psi1 as a two dimensional row
    % vector in the Heisenberg interaction picture, so states are constant
    psi = 1/sqrt(2) * [1; 1i];
    chi = 1/sqrt(2) * [1i; 1];

    Phi = kron(psi, chi);

    % Assuming natural constants: hbar = 1
    hbar = 1;
    H1 = hbar/2 * [1 0;0 -1];
    H2 = hbar/2 * [1 0;0 -1];

    % Operator A and B are chosen to be the sigma x matrix
    A = [0 1;1 0];
    B = [0 1;1 0];

    % Unitary time evolution operators for each state, respectively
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

    % Three empty vectors that store the norm of the state vectors at each point
    % of time during the interval with time steps dt
%     chi_nrm = [];
%     psi_nrm = [];
%     Phi_nrm = [];
    
    % An empty vector that stores the indices of the points of time when a jump happened 
    jumpindex_prep = zeros(1,n);
    
    % histogram values to be stored
    vec = [];
    counter = 0;
    % index of vec1
    j = 1; 
    
    
    % inner for loop calculates the state vectors
    for k = 1:n

        % Mean-field shift of the operators A and B
        meanA = (psi' * A * psi)/(psi' * psi);
        meanB = (chi' * B * chi)/(chi' * chi);
        deltaA = A - meanA*eye(size(A));
        deltaB = B - meanB*eye(size(A));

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
                
                % save the index when a jump occured
%                 jumpindex_prep(k) = k;
                
                % if there was a jump one stores the value of the waiting time
                % till the jump occured
                vec(j) = counter;
                % move one place further in vec1
                j = j + 1;
                % reset the counter after a jump has occured
                counter = 0;
                

            else 
            % Unitary propagation if no jump occurs with correction terms  
                psi = U1 * psi +  1i * A * meanB * psi * dt + 0.5 * gamma * psi * dt;
                chi = U2 * chi + 1i * meanA * B * chi * dt + 0.5 * gamma * chi * dt;               
                
                % when there was no jump the counter for the waiting time will
                % increase by one (for one time step dt without a jump)
                counter = counter + 1;

            end

            
            Phi = kron(chi, psi);
            
%             psi_nrm(k) = norm(psi);
%             chi_nrm(k) = norm(chi);
%             Phi_nrm(k) = norm(Phi);
            
           
            
    end

        % Plots the values for the last iteration of l
    
        % Finds the indices where a jump occured and stores it in the vector
        % jumpindex
%         jumpindex = find(jumpindex_prep);
% 
%         % Plot two graphs which display the norm of the wavefunction respectively
%         % over time
% 
%         x = dt:dt:t_max;
% 
%         % Plot for wavefunction psi
% 
%         plot(x, psi_nrm, 'bs-', 'MarkerIndices', jumpindex);
%         legend('norm(\psi)', 'FontSize', 18, 'Location', 'southeast')
%         % title('The norm(\psi) over time with markers indicating jumps', 'FontSize', 18, 'Color', 'black', 'FontWeight', 'bold');
%         % Make labels for the two axes.
%         xlabel('time steps dt', 'FontSize', 20);
%         ylabel('norm(\psi)', 'FontSize', 24);
%         set(gca,'FontSize',20);
% 
% 
%         plot(x, chi_nrm, 'bs-', 'MarkerIndices', jumpindex);
%         legend('norm(\chi)', 'FontSize', 18, 'Location', 'southeast')
%         % title('The norm(\psi) over time with markers indicating jumps', 'FontSize', 18, 'Color', 'black', 'FontWeight', 'bold');
%         % Make labels for the two axes.
%         xlabel('time steps dt', 'FontSize', 20);
%         ylabel('norm(\chi)', 'FontSize', 24);
%         set(gca,'FontSize',20);
%         set(gca, 'YScale', 'log');
% 
%    
% 
%     dotprodpsi = psi' * psi;
%     dotprodchi = chi' * chi;

    
    Phi_matrix(:,u) = Phi; 
  

    % check for norm preservance
%     if abs(norm(Phi1) - 1) < 2*eps
%         display("Phi has a conserved norm.")
%     end

%     fprintf("Die Norm von Phi betr�gt: %f5 ", norm(Phi1))
    
end

 % Creates a histogram for the waiting time between the jumps

%     hist(vec, round(length(vec)/10), "kernel")
%     title('Histogram of the waiting time between the jumps', 'FontSize', 18, 'Color', 'black', 'FontWeight', 'bold');
%     % Make labels for the two axes.
%     xlabel('number of time steps d$t$', 'interpreter', 'latex');
%     ylabel('number of occurence', 'interpreter', 'latex');
%     set(gca,'FontSize',16);
%     set(gca,'XLim',[-1 1.2*max(vec)])
%     set(gca, 'YScale', 'log')
    

% calculate the sum of all kronecker products beeing stored in the matrix
% PHI1 columnwise
Phi_sum = zeros(4,1);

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
legend('$\langle |\!| \Phi_{\mathrm{mf}} |\!| \rangle$','$\langle \mathrm{tr}(\rho_{\mathrm{mf}}) \rangle$', 'interpreter', 'latex', 'FontSize', 34, 'Location', 'northeast')
title('Convergence with mean field', 'interpreter','latex');
% Make labels for the two axes.
set(gca,'FontSize', 30);
xlabel('number of samples', 'interpreter','latex');
ylabel('expectation value', 'interpreter','latex');
set(gca, 'XScale', 'log')
hold off

% expval = PHI1_sum/l
% fprintf("Der Erwartungswert betraegt: %f5 ", norm(expval))

toc
    


