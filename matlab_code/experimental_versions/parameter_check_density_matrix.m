tic 
% Number of outer loops to sample the inner code
l = 10^(5)

Phi_matrix = zeros(4, l);
% vectors that store the components of the density matrix rho
rho_11 = zeros(size(l));
rho_12 = zeros(size(l));
rho_13 = zeros(size(l));
rho_14 = zeros(size(l));
rho_21 = zeros(size(l));
rho_22 = zeros(size(l));
rho_23 = zeros(size(l));
rho_24 = zeros(size(l));
rho_31 = zeros(size(l));
rho_32 = zeros(size(l));
rho_33 = zeros(size(l));
rho_34 = zeros(size(l));
rho_41 = zeros(size(l));
rho_42 = zeros(size(l));
rho_43 = zeros(size(l));
rho_44 = zeros(size(l));

for u = 1:l
    
    % initial state of the system starting with psi1 as a two dimensional row
    % vector in the Heisenberg interaction picture, so states are constant
    psi = 1/sqrt(2) * [1; 1i];
    chi = 1/sqrt(2) * [1i; 1];

    % Assuming natural constants: hbar = 1
    hbar = 1;
    % Hamiltonian of the system and the Hamiltonian of the environment
    % being the sigma z matrix
    H1 = hbar/2 * [1 0; 0 -1];
    H2 = hbar/2 * [1 0; 0 -1];

    % Operator A and B are chosen to be the sigma x matrix
    A = [0 1;1 0];
    B = [0 1;1 0];

    % Unitary time evolution operator
    % for relavitely high values of dt one finds a nice histogram of the
    % waiting time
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
                chi = U2 * chi + 0.5 * chi * gamma * dt;
              
            end

    end
    
    Phi = kron(psi, chi);
    Phi_matrix(:,u) = Phi;         
    
end 

Phi_sum_rho = zeros(4, 1);

for q = 1:l

        Phi_sum_rho = Phi_sum_rho + Phi_matrix(:, q); 
        % calculates the expectation value for each iteration through the
        % outer loop of the combined state's (Phi) norm 
        % expected value of the combined state Phi
        Phi_mean_rho = Phi_sum_rho/q;
        rho = Phi_mean_rho * Phi_mean_rho';

        % diagonal elements of the density matrix
        rho_11(q) = rho(1,1);
        rho_22(q) = rho(2,2);         
        rho_33(q) = rho(3,3);
        rho_44(q) = rho(4,4);

        % off-diagonal elements of the density matrix
        rho_12(q) = rho(1,2);
        rho_13(q) = rho(1,3);
        rho_14(q) = rho(1,4);
        rho_21(q) = rho(2,1);
        rho_23(q) = rho(2,3); 
        rho_24(q) = rho(2,4);
        rho_31(q) = rho(3,1);
        rho_32(q) = rho(3,2);
        rho_34(q) = rho(3,4);
        rho_41(q) = rho(4,1);
        rho_42(q) = rho(4,2);
        rho_43(q) = rho(4,3);
    end


figure(1)
subplot(3,2,1)
plot([1:length(rho_12)], real(rho_12), 'LineWidth', 1.5)
hold on
plot([1:length(rho_12)], imag(rho_12), 'LineWidth', 1.5)
set(gca, 'XScale', 'log')
title("\rho_{12}")
xlabel('number of samples', 'interpreter','latex');
ylabel('\langle \rho_{12} \rangle');
legend('R(\langle \rho_{12} \rangle)','I(\langle \rho_{12} \rangle)' , 'FontSize', 26, 'Location', 'south', 'Orientation', 'horizontal')
set(gca,'FontSize', 16);
grid
subplot(3,2,2)
plot([1:length(rho_13)], real(rho_13), 'LineWidth', 1.5)
hold on
plot([1:length(rho_13)], imag(rho_13), 'LineWidth', 1.5)
set(gca, 'XScale', 'log')
title("\rho_{13}")
xlabel('number of samples', 'interpreter','latex');
ylabel('\langle \rho_{13} \rangle');
legend('R(\langle \rho_{13} \rangle)','I(\langle \rho_{13} \rangle)' , 'FontSize', 26, 'Location', 'north', 'Orientation', 'horizontal')
set(gca,'FontSize', 16);
grid
subplot(3,2,3)
plot([1:length(rho_14)], real(rho_14), 'LineWidth', 1.5)
hold on
plot([1:length(rho_14)], imag(rho_14), 'LineWidth', 1.5)
set(gca, 'XScale', 'log')
title("\rho_{14}")
xlabel('number of samples', 'interpreter','latex');
ylabel('\langle \rho_{14} \rangle');
legend('R(\langle \rho_{14} \rangle)','I(\langle \rho_{14} \rangle)' , 'FontSize', 26, 'Location', 'north', 'Orientation', 'horizontal')
set(gca,'FontSize', 16);
grid
% subplot(4,3,4)
% plot([1:length(rho_21)], real(rho_21))
% hold on
% plot([1:length(rho_21)], imag(rho_21))
% set(gca, 'XScale', 'log')
% title("\rho_{21}")
% xlabel('number of samples', 'interpreter','latex');
% ylabel('\langle \rho_{21} \rangle');
% legend('R(\langle \rho_{21} \rangle)','I(\langle \rho_{21} \rangle)' , 'FontSize', 26, 'Location', 'northeast')
% grid
subplot(3,2,4)
plot([1:length(rho_23)], real(rho_23), 'LineWidth', 1.5)
hold on
plot([1:length(rho_23)], imag(rho_23), 'LineWidth', 1.5)
set(gca, 'XScale', 'log')
title("\rho_{23}")
xlabel('number of samples', 'interpreter','latex');
ylabel('\langle \rho_{23} \rangle');
legend('R(\langle \rho_{23} \rangle)','I(\langle \rho_{23} \rangle)' , 'FontSize', 26, 'Location', 'south', 'Orientation', 'horizontal')
set(gca,'FontSize', 16);
grid
subplot(3,2,5)
plot([1:length(rho_24)], real(rho_24), 'LineWidth', 1.5)
hold on
plot([1:length(rho_24)], imag(rho_24), 'LineWidth', 1.5)
set(gca, 'XScale', 'log')
title("\rho_{24}")
xlabel('number of samples', 'interpreter','latex');
ylabel('\langle \rho_{24} \rangle');
legend('R(\langle \rho_{24} \rangle)','I(\langle \rho_{24} \rangle)' , 'FontSize', 26, 'Location', 'north', 'Orientation', 'horizontal')
set(gca,'FontSize', 16);
grid
% subplot(4,3,7)
% plot([1:length(rho_31)], real(rho_31))
% hold on
% plot([1:length(rho_31)], imag(rho_31))
% set(gca, 'XScale', 'log')
% title("\rho_{31}")
% xlabel('number of samples', 'interpreter','latex');
% ylabel('\langle \rho_{31} \rangle');
% legend('R(\langle \rho_{31} \rangle)','I(\langle \rho_{31} \rangle)' , 'FontSize', 26, 'Location', 'northeast')
% grid
% subplot(4,3,8)
% plot([1:length(rho_32)],  real(rho_32))
% hold on
% plot([1:length(rho_32)], imag(rho_32))
% set(gca, 'XScale', 'log')
% title("\rho_{32}")
% xlabel('number of samples', 'interpreter','latex');
% ylabel('\langle \rho_{32} \rangle');
% legend('R(\langle \rho_{32} \rangle)','I(\langle \rho_{32} \rangle)' , 'FontSize', 26, 'Location', 'northeast')
% grid
subplot(3,2,6)
plot([1:length(rho_34)],  real(rho_34), 'LineWidth', 1.5)
hold on
plot([1:length(rho_34)], imag(rho_34), 'LineWidth', 1.5)
set(gca, 'XScale', 'log')
title("\rho_{34}")
xlabel('number of samples', 'interpreter','latex');
ylabel('\langle \rho_{34} \rangle');
legend('R(\langle \rho_{34} \rangle)','I(\langle \rho_{34} \rangle)' , 'FontSize', 26, 'Location', 'south', 'Orientation', 'horizontal')
set(gca,'FontSize', 16);
grid
% subplot(4,3,10)
% plot([1:length(rho_41)],  real(rho_41))
% hold on
% plot([1:length(rho_41)], imag(rho_41))
% set(gca, 'XScale', 'log')
% title("\rho_{41}")
% xlabel('number of samples', 'interpreter','latex');
% ylabel('\langle \rho_{41} \rangle');
% legend('R(\langle \rho_{41} \rangle)','I(\langle \rho_{41} \rangle)' , 'FontSize', 26, 'Location', 'northeast')
% grid
% subplot(4,3,11)
% plot([1:length(rho_42)],  real(rho_42))
% hold on
% plot([1:length(rho_42)], imag(rho_42))
% set(gca, 'XScale', 'log')
% title("\rho_{42}")
% xlabel('number of samples', 'interpreter','latex');
% ylabel('\langle \rho_{42} \rangle');
% legend('R(\langle \rho_{42} \rangle)','I(\langle \rho_{42} \rangle)' , 'FontSize', 26, 'Location', 'northeast')
% grid
% subplot(4,3,12)
% plot([1:length(rho_43)],  real(rho_43))
% hold on
% plot([1:length(rho_43)], imag(rho_43))
% set(gca, 'XScale', 'log')
% title("\rho_{43}")
% xlabel('number of samples', 'interpreter','latex');
% ylabel('\langle \rho_{43} \rangle');
% legend('R(\langle \rho_{43} \rangle)','I(\langle \rho_{43} \rangle)' , 'FontSize', 26, 'Location', 'northeast')
% grid
sgtitle("Upper triangle of the density matrix \rho", 'FontSize', 26)


figure(2)
subplot(2,2,1)
plot([1:length(rho_11)], real(rho_11), 'LineWidth', 1.5)
set(gca, 'XScale', 'log')
title("\rho_{11}")
xlabel('number of samples', 'interpreter','latex');
ylabel('\langle \rho_{11} \rangle');
legend('\langle \rho_{11} \rangle', 'FontSize', 26, 'Location', 'northeast')
set(gca,'FontSize', 24);
grid
hold on
subplot(2,2,2)
plot([1:length(rho_22)], real(rho_22), 'LineWidth', 1.5)
set(gca, 'XScale', 'log')
title("\rho_{22}")
xlabel('number of samples', 'interpreter','latex');
ylabel('\langle \rho_{22} \rangle');
legend('\langle \rho_{22} \rangle', 'FontSize', 26, 'Location', 'northeast')
set(gca,'FontSize', 24);
grid
subplot(2,2,3)
plot([1:length(rho_33)], real(rho_33), 'LineWidth', 1.5)
set(gca, 'XScale', 'log')
title("\rho_{33}")
xlabel('number of samples', 'interpreter','latex');
ylabel('\langle \rho_{33} \rangle');
legend('\langle \rho_{33} \rangle', 'FontSize', 26, 'Location', 'northeast')
set(gca,'FontSize', 24);
grid
hold on
subplot(2,2,4)
plot([1:length(rho_44)], real(rho_44), 'LineWidth', 1.5)
set(gca, 'XScale', 'log')
title("\rho_{44}")
xlabel('number of samples', 'interpreter','latex');
ylabel('\langle \rho_{44} \rangle');
legend('\langle \rho_{44} \rangle', 'FontSize', 26, 'Location', 'northeast')
set(gca,'FontSize', 24);
grid
sgtitle("Diagonal elements of the density matrix \rho", 'FontSize', 26)
hold off

% calculate the sum of all kronecker products beeing stored in the matrix
% PHI1 columnwise
% Phi_sum = zeros(4, 1);
% 
% for q = 1:l
%     
%     Phi_sum = Phi_sum + Phi_matrix(:,q); 
%     % calculates the expectation value for each iteration through the
%     % outer loop of the combined state's (Phi) norm 
%     % expected value of the combined state Phi
%     Phi_mean = Phi_sum/q;
% 
% end

% % plots the convergence of the expected value of the combined state's norm
% x_plt = 1:l;
% plot(x_plt, Phi_norm_expval, 'LineWidth', 1.5);
% hold on
% plot(x_plt, Phi_trace_expval, 'LineWidth', 1.5);
% hold on
% legend('\langle norm(\Phi) \rangle','\langle tr(\rho) \rangle' , 'FontSize', 26, 'Location', 'northeast')
% title('Convergence', 'interpreter','latex');
% % Make labels for the two axes.
% set(gca,'FontSize', 30);
% xlabel('number of samples', 'interpreter','latex');
% ylabel('expectation values', 'interpreter','latex');
% set(gca, 'XScale', 'log')
% hold off
% 
% expval = Phi_sum/l;
% fprintf("Der Erwartungswert betraegt: %f ", norm(expval))
toc