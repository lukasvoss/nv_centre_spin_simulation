% Number of outer loops to sample the inner code
l = 10^(5)

Phi_matrix_mf = zeros(4, l);
Phi_matrix_nm = zeros(4, l);

for u = 1:l
    
    % initial state of the system starting with psi1 as a two dimensional row
    % vector in the Heisenberg interaction picture, so states are constant
    psi_mf = 1/sqrt(2) * [1; 1i];
    chi_mf = 1/sqrt(2) * [1i; 1];
    
    % state vectors for the normal jump method
    psi_nm = 1/sqrt(2) * [1; 1i];
    chi_nm = 1/sqrt(2) * [1i; 1];

    Phi_mf = kron(psi_mf, chi_mf);
    Phi_nm = kron(psi_nm, chi_nm);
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
    
    H_I = -hbar * kron(A, B);

    % inner for loop calculates the state vectors
    for k = 1:n
        
        % Mean-field shift of the operators A and B
        meanA = (psi_mf' * A * psi_mf)/(psi_mf' * psi_mf);
        meanB = (chi_mf' * B * chi_mf)/(chi_mf' * chi_mf);
        deltaA = A - meanA*eye(size(A));
        deltaB = B - meanB*eye(size(B));
        
%         H_I_mf = - hbar * kron(deltaA, deltaB);

         % calculate the jump rate gamma
        gamma_mf = (norm(deltaA*psi_mf)*norm(deltaB*chi_mf))/(norm(psi_mf)*norm(chi_mf));
        gamma_nm = (norm(A*psi_nm)*norm(B*chi_nm))/(norm(psi_nm)*norm(chi_nm));

        % probability for a jump during the time interval dt
        prob_mf = gamma_mf*dt;
        prob_nm = gamma_nm*dt;

        % starting a Bernoulli experiment whether a jump occurs or not
        dN = rand();

            if dN < prob_mf
            % The jump term
                psi_mf = sqrt(1i)*((norm(psi_mf))/(norm(deltaA*psi_mf)))*deltaA*psi_mf;
                chi_mf = sqrt(1i)*((norm(chi_mf))/(norm(deltaB*chi_mf)))*deltaB*chi_mf;
            else 
            % Unitary propagation if no jump occurs with correction terms  
                psi_mf = U1 * psi_mf +  1i * A * meanB * psi_mf * dt + 0.5 * gamma_mf * psi_mf * dt;
                chi_mf = U2 * chi_mf + 1i * meanA * B * chi_mf * dt + 0.5 * gamma_mf * chi_mf * dt;                          
            end
            
            if dN < prob_nm
            % The jump term           
                psi_nm = sqrt(1i)*((norm(psi_nm))/(norm(A*psi_nm)))*A*psi_nm;
                chi_nm = sqrt(1i)*((norm(chi_nm))/(norm(B*chi_nm)))*B*chi_nm; 
            else 
            % Unitary propagation if no jump occurs with correction terms                        
                psi_nm = U1 * psi_nm + 1/2 * gamma_nm * psi_nm * dt;
                chi_nm = U2 * chi_nm + 1/2 * gamma_nm * chi_nm * dt;
            end
            
    end
    
    Phi_mf = kron(psi_mf, chi_mf);
    Phi_matrix_mf(:,u) = Phi_mf;   
    Phi_nm = kron(psi_nm, chi_nm);
    Phi_matrix_nm(:,u) = Phi_nm;
end 

Phi_sum_mf = 0;
Phi_sum_nm = 0;
expval_H_I_mf = zeros(1,l);
expval_H_I_nm = zeros(1,l);

for r = 1:l
    
    Phi_sum_mf = Phi_sum_mf + Phi_matrix_mf(:,r); 
    Phi_sum_nm = Phi_sum_nm + Phi_matrix_nm(:,r);
    % calculates the expectation value for each iteration through the
    % outer loop of the combined state's (Phi) norm 
    % expected value of the combined state Phi
    Phi_mean_mf = Phi_sum_mf/r;
    Phi_mean_nm = Phi_sum_nm/r;
    
    expval_H_I_mf(:,r) = Phi_mean_mf' * H_I * Phi_mean_mf;
    expval_H_I_nm(:,r) = Phi_mean_nm'* H_I * Phi_mean_nm;

end

psi_up = 1/sqrt(2) * [1; 1i];
chi_up = 1/sqrt(2) * [1i; 1];
Phi_up = kron(psi_up, chi_up);
H_1_up = kron(H1, eye(size(H1)));
H_2_up = kron(eye(size(H2)), H2);
H = H_1_up + H_2_up + H_I; U = expm(-1i * H * dt);

for w = 1:n
    Phi_up = U * Phi_up;
end
expval_H_I_up = Phi_up' * H_I * Phi_up;


% plots the convergence of the expected value of the combined state's norm
x_plt = 1:l;
yline(expval_H_I_up, '-.b', 'LineWidth', 1.5);
hold on
plot(x_plt, expval_H_I_nm, 'LineWidth', 1.5);
hold on
plot(x_plt, expval_H_I_mf, 'LineWidth', 1.5);
hold on
text(1.8, 0.62,'\downarrow', 'FontSize', 22)
hold on
text(1.4, 0.78,'0.4878', 'FontSize', 22)
hold on
text(0.2*l, 0.75,'\downarrow', 'FontSize', 40)
hold on
legend('Unitary Propagation','Jump method', 'Mean-Field', 'FontSize', 26, 'Location', 'northeast')
title('Expectation value of the interaction Hamiltonian \langle H_I \rangle');
% Make labels for the two axes.
set(gca,'FontSize', 30);
xlabel('number of samples', 'interpreter','latex');
ylabel('\langle H_I \rangle');
set(gca, 'XScale', 'log')
set(gca,'YLim',[-0.5 1.05*max(expval_H_I_nm)])



% create a new pair of axes inside current figure
axes('position',[.64 .34 .25 .25])
box on % put box around new pair of axes
indexOfInterest = (x_plt < l) & (x_plt > l/10); % range of t near perturbation% create a new pair of axes inside current figure
plot(x_plt(indexOfInterest),expval_H_I_nm(indexOfInterest), x_plt(indexOfInterest), expval_H_I_mf(indexOfInterest)) % plot on new axes
yline(expval_H_I_up, '-.b', 'LineWidth', 1.5);
axis tight
hold off

    

