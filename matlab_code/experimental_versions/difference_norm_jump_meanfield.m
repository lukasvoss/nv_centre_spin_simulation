% Number of outer loops to sample the inner code
l = 10^(5)

Phi_matrix_mf = zeros(4, l);
Phi_matrix_nm = zeros(4, l);

Phi_norm_mf = zeros(1, l);
Phi_norm_nm = zeros(1, l);

for u = 1:l
    
    % initial state of the system starting with psi1 as a two dimensional row
    % vector in the Heisenberg interaction picture, so states are constant
    psi_mf = 1/sqrt(2) * [1; 1i];
    chi_mf = 1/sqrt(2) * [1i; 1];
    
    % state vectors for the normal jump method
    psi_nm = 1/sqrt(2) * [1; 1i];
    chi_nm = 1/sqrt(2) * [1i; 1];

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
    
    meanA_vec = zeros(1, n);
    meanB_vec = zeros(1, n);

    
    % inner for loop calculates the state vectors
    for k = 1:n
        
        % Mean-field shift of the operators A and B
        meanA = (psi_mf' * A * psi_mf)/(psi_mf' * psi_mf); 
        meanA_vec(:,k) = meanA;
        meanB = (chi_mf' * B * chi_mf)/(chi_mf' * chi_mf); 
        meanB_vec(:,k) = meanB;
        deltaA = A - meanA*eye(size(A)); 
        deltaB = B - meanB*eye(size(B));
        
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
                psi_mf = U1 * psi_mf + 1i * A * meanB * psi_mf * dt + 0.5 * gamma_mf * psi_mf * dt;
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

psi_up = 1/sqrt(2) * [1; 1i];
chi_up = 1/sqrt(2) * [1i; 1];
Phi_up = kron(psi_up, chi_up);
H_1_up = kron(H1, eye(size(H1)));
H_2_up = kron(eye(size(H2)), H2);
H_I = -hbar * kron(A,B);
H = H_1_up + H_2_up + H_I; U = expm(-1i * H * dt);

for w = 1:n
    Phi_up = U * Phi_up;
end


Phi_sum_mf = 0;
Phi_sum_nm = 0;
Phi_mean_nm = zeros(4, l);
Phi_mean_mf = zeros(4, l);


norm_Phi_diff_nm = zeros(1, l);
norm_Phi_diff_mf = zeros(1, l);

Phi_diff_nm = zeros(4, l);
Phi_diff_mf = zeros(4, l);

for r = 1:l
    
    Phi_sum_mf = Phi_sum_mf + Phi_matrix_mf(:,r); 
    Phi_sum_nm = Phi_sum_nm + Phi_matrix_nm(:,r);
    % calculates the expectation value for each iteration through the
    % outer loop of the combined state's (Phi) norm 
    % expected value of the combined state Phi
%     Phi_mean_nm = Phi_sum_nm/r; 
    Phi_mean_nm(:,r) = Phi_sum_nm/r;
%     Phi_mean_mf = Phi_sum_mf/r; 
    Phi_mean_mf(:,r) = Phi_sum_mf/r;
    

    norm_Phi_diff_nm(:, r) = norm(Phi_mean_nm(:,r) - Phi_up);
    norm_Phi_diff_mf(:, r) = norm(Phi_mean_mf(:,r) - Phi_up);

    Phi_diff_nm(:,r) = Phi_mean_nm(:,r) - Phi_up;
    Phi_diff_mf(:,r) = Phi_mean_mf(:,r) - Phi_up;

    Phi_norm_mf(r) = norm(Phi_mean_mf(:,r));
    Phi_norm_nm(r) = norm(Phi_mean_nm(:,r));
end


% plots the convergence of the expected value of the combined state's norm
x_plt = 1:l;
% figure(1)
% plot(x_plt, imag(Phi_diff_mf(1,:)), 'LineWidth', 1.5);
% hold on
% % plot(x_plt, Phi_norm_mf, 'LineWidth', 1.5);
% plot(x_plt, imag(Phi_diff_mf(2,:)), 'LineWidth', 1.5);
% hold on
% plot(x_plt, imag(Phi_diff_mf(3,:)), 'LineWidth', 1.5);
% hold on
% plot(x_plt, imag(Phi_diff_mf(4,:)), 'LineWidth', 1.5);
% legend('$I(\Phi_{\mathrm{sim, mf}} - \Phi_{\mathrm{exact}})(1)$', '$I(\Phi_{\mathrm{sim, mf}} - \Phi_{\mathrm{exact}})(2)$', '$I(\Phi_{\mathrm{sim, mf}} - \Phi_{\mathrm{exact}})(3)$', '$I(\Phi_{\mathrm{sim, mf}} - \Phi_{\mathrm{exact}})(4)$', 'interpreter','latex', 'FontSize', 26, 'Location', 'northeast')
% % Make labels for the two axes.
% set(gca,'FontSize', 30);
% xlabel('number of samples', 'interpreter','latex');
% % ylabel('$|\!| \Phi_{\mathrm{sim}} - \Phi_{\mathrm{exact}} |\!|$', 'interpreter','latex');
% set(gca, 'XScale', 'log')
% hold off

% plots the convergence of the expected value of the combined state's norm
% figure(2)
% plot(x_plt, real(Phi_diff_mf(1,:)), 'LineWidth', 1.5);
% hold on
% % plot(x_plt, Phi_norm_mf, 'LineWidth', 1.5);
% plot(x_plt, real(Phi_diff_mf(2,:)), 'LineWidth', 1.5);
% hold on
% plot(x_plt, real(Phi_diff_mf(3,:)), 'LineWidth', 1.5);
% hold on
% plot(x_plt, real(Phi_diff_mf(4,:)), 'LineWidth', 1.5);
% legend('$R(\Phi_{\mathrm{sim, mf}} - \Phi_{\mathrm{exact}})(1)$', '$R(\Phi_{\mathrm{sim, mf}} - \Phi_{\mathrm{exact}})(2)$', '$R(\Phi_{\mathrm{sim, mf}} - \Phi_{\mathrm{exact}})(3)$', '$R(\Phi_{\mathrm{sim, mf}} - \Phi_{\mathrm{exact}})(4)$', 'interpreter','latex', 'FontSize', 26, 'Location', 'northeast')
% % Make labels for the two axes.
% set(gca,'FontSize', 30);
% xlabel('number of samples', 'interpreter','latex');
% % ylabel('$|\!| \Phi_{\mathrm{sim}} - \Phi_{\mathrm{exact}} |\!|$', 'interpreter','latex');
% set(gca, 'XScale', 'log')
% hold off

% plots the convergence of the expected value of the combined state's norm
figure(1)
plot(x_plt, norm_Phi_diff_nm, 'LineWidth', 1.5);
hold on
plot(x_plt, norm_Phi_diff_mf, 'LineWidth', 1.5);
hold on
text(0.2*l, 0.38,'\downarrow', 'FontSize', 40)
hold on
set(gca,'YLim', [0 1.05*max(norm_Phi_diff_nm)]);
% hold on
% plot(x_plt, Phi_norm_nm, 'LineWidth', 1.5);
% hold on
% plot(x_plt, Phi_norm_mf, 'LineWidth', 1.5);
% legend('$|\!| \Phi_{\mathrm{sim, mf}} - \Phi_{\mathrm{exact}} |\!|$', '$|\!| \Phi_{\mathrm{sim, mf}} - \Phi_{\mathrm{exact}} |\!|$', '$|\!| \Phi_{\mathrm{normal}} |\!|$', '$|\!| \Phi_{\mathrm{mf}}|\!|$', 'interpreter','latex', 'FontSize', 26, 'Location', 'northeast')
% legend('$|\!| \Phi_{\mathrm{sim, nm}} - \Phi_{\mathrm{exact}} |\!|$', '$|\!| \Phi_{\mathrm{sim, mf}} - \Phi_{\mathrm{exact}} |\!|$', '$|\!| \Phi_{\mathrm{sim, nm}} |\!|$', '$|\!| \Phi_{\mathrm{sim, mf}} |\!|$', 'interpreter','latex', 'FontSize', 26, 'Location', 'northeast')
legend('$|\!| \Phi_{\mathrm{sim, nm}} - \Phi_{\mathrm{exact}} |\!|$', '$|\!| \Phi_{\mathrm{sim, mf}} - \Phi_{\mathrm{exact}} |\!|$', 'interpreter','latex', 'FontSize', 26, 'Location', 'northeast')
% Make labels for the two axes.
set(gca,'FontSize', 36);
xlabel('number of samples', 'interpreter','latex');
% ylabel('$|\!| \Phi_{\mathrm{sim}} - \Phi_{\mathrm{exact}} |\!|$', 'interpreter','latex');
set(gca, 'XScale', 'log')
hold off 

% 
% create a new pair of axes inside current figure
axes('position',[.63 .30 .25 .25])
box on % put box around new pair of axes
indexOfInterest = (x_plt < l) & (x_plt > l/10); % range of t near perturbation
% create a new pair of axes inside current figure
plot(x_plt(indexOfInterest), norm_Phi_diff_nm(indexOfInterest), x_plt(indexOfInterest), norm_Phi_diff_mf(indexOfInterest)) % plot on new axes
set(gca,'FontSize', 16);
set(gca,'XLim', [l/10 l]);
hold off
