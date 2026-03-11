tic 
% Number of outer loops to sample the inner code
l = 10^(2)

Phi_matrix = zeros(4, l);

for u = 1:l
    
    % initial state of the system starting with psi1 as a two dimensional row
    % vector in the Heisenberg interaction picture, so states are constant
    psi = 1/sqrt(2) * [1; 1i];
    chi = 1/sqrt(2) * [1i; -1i];

    % 4 dimensional state vector of the combined system
    Phi = kron(psi, chi);
 
    % Assuming natural constants: hbar = 1
    hbar = 1;
    % Hamiltonian of the system and the Hamiltonian of the environment
    % being the sigma z matrix
    S_x = [0 1; 1 0];
    S_y = [0 -1i; 1i 0];
    S_z = [1 0; 0 -1];
    H1 = hbar/2 * S_z;
    H2 = hbar/2 * S_z;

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
    t_max = 4; 
    t = 0:dt:t_max;
    [~,n] = size(t);
    assert(abs(t_max-max(t))<2*eps); 


    % An empty vector that stores the norm of the state vectors at each point
    % of time during the interval with time steps dt
    Phi1_nrm = [];
    % An empty vector that stores the indices of the points of time when a jump happened 
    jumpindex_prep = zeros(1,n);

    % histogram values to be stored
    vec = [];
    counter = 0;
    j = 1; % index of vec1

    % Two empty vector that will later store the norm of the wavefunction over
    % time
    psi_nrm = [];
    chi_nrm = [];
    
    Phi_storing = zeros(size(kron(psi,chi), 1), n);
    
    expval_S_x_psi = [];
    expval_S_z_chi = [];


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

                % Catches the index when a jump occurs
                jumpindex_prep(k) = k;

                % if there was a jump one stores the value of the waiting time
                % till the jump occured
                vec(j) = counter;
                % move one place further in vec1
                j = j + 1;
                % reset the counter after a jump has occured
                counter = 0;

            else 
                % Unitary propagation if no jump occurs 

                psi = U1 * psi + 0.5 * psi * gamma * dt;
                chi = U2 * chi + 0.5 * chi * gamma * dt;

                % when there was no jump the counter for the waiting time will
                % increase by one (for one time step dt without a jump)
                counter = counter + 1;
            end

            Phi = kron(psi, chi);   
            
            Phi_storing(:, k) = Phi;
            
            % expvals of spins for each state
            expval_S_x_psi(k) = 1/norm(psi)^2 * psi'*S_x*psi;
            expval_S_x_chi(k) = 1/norm(psi)^2 * chi'*S_x*chi;
            
            
%             Phi1_nrm(k) = norm(Phi);
% 
%             psi_nrm(k) = norm(psi);
%             chi_nrm(k) = norm(chi);

            Phi = kron(psi, chi);
%             expval_S_x_Phi(k) = 1/norm(Phi)^2 * Phi'*kron(S_x, S_x)*Phi;
            
%             rho = Phi*Phi';
%             x = ptrace(rho,1,[2 2]);
% 
%             % entanglement entropy
%             ent_entropy(k) = -trace(x*log(x));
    end
    

    % Creates a histogram for the waiting time between the jumps

%     histfit(vec1, length(vec1)/5, "kernel")
%     title('Histogram of the waiting time between the jumps', 'FontSize', 18, 'Color', 'black', 'FontWeight', 'bold');
%     % Make labels for the two axes.
%     xlabel('time steps between jumps', 'FontSize', 20);
%     ylabel('number of occurence', 'FontSize', 24);
%     set(gca,'FontSize',16);
    % set(gca, 'YScale', 'log')
  

    % Finds the indices where a jump occured and stores it in the vector
    % jumpindex
    jumpindex = find(jumpindex_prep);

    
    % Plot two graphs which display the norm of Phi1 and Phi1 respectively
    % over time

    x = 0:dt:t_max;
    
    % Plot for the noorm of psi
%     plot(x, psi_nrm, 'ob-', 'MarkerIndices', jumpindex);
%     legend('norm(\psi_1)', 'FontSize', 18, 'Location', 'northwest')
%     title('The norm(\psi_1) over time with markers indicating jumps', 'FontSize', 18, 'Color', 'black', 'FontWeight', 'bold');
%     % Make labels for the two axes.
%     xlabel('time t', 'FontSize', 20);
%     ylabel('norm(\psi_1)', 'FontSize', 24);
%     set(gca,'FontSize',20);
%     set(gca,'XLim',[0 t_max])
%     set(gca,'YLim',[0 max(psi_nrm)])
%     set(gca, 'YScale', 'log')


    % Plot for the norm of chi

%     plot(x, chi_nrm, 'ob-', 'MarkerIndices', jumpindex);
%     legend('norm(\chi_1)', 'FontSize', 18, 'Location', 'northwest')
%     title('The norm(\chi_1) over time with markers indicating jumps', 'FontSize', 18, 'Color', 'black', 'FontWeight', 'bold');
%     % Make labels for the two axes
%     xlabel('time t', 'FontSize', 20);
%     ylabel('norm(\chi_1)', 'FontSize', 24);
%     set(gca,'FontSize',20);
%     set(gca,'XLim',[0 t_max])
%     set(gca,'YLim',[0.5 max(chi_nrm)])
%     set(gca, 'YScale', 'log')
% 
%     dotprodpsi1 = psi1' * psi1;
%     dotprodchi1 = chi1' * chi1;
% 
%     dotprodPhi1 = Phi1' * Phi1;


    % check for norm preservance, due to numeric rounding errors, matlab does
    % not accept the == operation, so the 10^(-4) serves as a correction term
    % with magnitude of dt
%     if dotprodpsi1 < 1 + 10^(-4) && dotprodpsi1 > 1 - 10^(-4)
%         display("Psi has a conserved norm.")
%     end
% 
%     if dotprodchi1 < 1 + 10^(-4) && dotprodchi1 > 1 - 10^(-4)
%         display("Chi has a conserved norm.")
%     end

        Phi_matrix(:,u) = Phi;  
        
%         rho = Phi*Phi';
%         x = ptrace(rho,1,[2 2]);
%         
%         % entanglement entropy
%         ent_entropy(k) = -trace(x*log(x));
        
end 

% psi_up = 1/sqrt(2) * [1; 1i];
% chi_up = 1/sqrt(2) * [1i; 1];
% Phi_up = kron(psi_up, chi_up);
% H_1_up = kron(H1, eye(size(H1)));
% H_2_up = kron(eye(size(H2)), H2);
% H_I = -hbar * kron(A,B);
% H = H_1_up + H_2_up + H_I; U = expm(-1i * H * dt);
% 
% for w = 1:n
%     Phi_up = U * Phi_up;
% end


% calculate the sum of all kronecker products beeing stored in the matrix
% PHI1 columnwise
Phi_sum = zeros(4,1);

Phi_norm_expval = zeros(1, l);
Phi_trace_expval = zeros(1, l);
Phi_mean = zeros(4, 1);

expval_S_x_Phi = [];


norm_Phi_diff = zeros(1, l);

for r = 1:l
    
    Phi_sum = Phi_sum + Phi_matrix(:,r); 
    % calculates the expectation value for each iteration through the
    % outer loop of the combined state's (Phi) norm 
    Phi_norm_expval(r) = norm(Phi_sum/r); 
    % expected value of the combined state Phi
    Phi_mean = Phi_sum/r;
    Phi_mean(:,r) = Phi_mean;
    Phi_trace_expval(r) = trace(Phi_mean(:,r)*Phi_mean(:,r)'); 
    expval_rho = Phi_mean(:,r)*Phi_mean(:,r)';
    
    norm_Phi_mean(r) = norm(Phi_mean(:,r));
    
    % calculates the density matrix of the subsystem rho_psi
%     x = ptrace(expval_rho,1,[2 2]);
%     
%     % entanglement entropy
%     ent_entropy(r) = -trace(x*log(x));
%     
    expval_S_x_Phi(r) = 1/(norm(Phi_mean(:,r)))^2 * Phi_mean(:, r)'*kron(S_x, S_x)*Phi_mean(:, r);
    
    % fills up the vector with the differences of the norm between the
    % simulated and exact combined state Phi
%     norm_Phi_diff(:, r) = norm(Phi_mean(:,r) - Phi_up);

end


% plot(1:n, ent_entropy)
% % set(gca, 'XScale', 'log')
% set(gca, 'YScale', 'log')
% legend('$-\mathrm{Tr}[\rho_{A} \, \log(\rho_{A})]$', 'interpreter', 'latex', 'FontSize', 34, 'Location', 'northeast')
% set(gca,'FontSize', 30);
% xlabel('number of time steps d$t$', 'interpreter','latex');
% ylabel('entanglement entropy', 'interpreter','latex');




% plots the convergence of the expected value of the combined state's norm
% x_plt = 1:l;
% plot(x_plt, Phi_norm_expval, 'LineWidth', 1.5);
% hold on
% plot(x_plt, Phi_trace_expval, 'LineWidth', 1.5);
% hold on
% legend('$\langle |\!| \Phi| \!| \rangle$','$\langle \mathrm{tr}(\rho) \rangle$', 'interpreter', 'latex', 'FontSize', 34, 'Location', 'northeast')
% title('Convergence', 'interpreter','latex');
% % Make labels for the two axes.
% set(gca,'FontSize', 30);
% xlabel('number of samples', 'interpreter','latex');
% ylabel('expectation value', 'interpreter','latex');
% set(gca, 'XScale', 'log')
% hold off
% 
% expval = Phi_sum/l;
% fprintf("Der Erwartungswert betraegt: %f ", norm(expval))


% plots the convergence of the expected value of the combined state's norm
% x_plt = 1:l;
% figure
% plot(x_plt, norm_Phi_diff, 'LineWidth', 1.5);
% hold on
% text(0.2*l, 0.15,'\downarrow', 'FontSize', 44)
% legend('jump method', 'FontSize', 26, 'Location', 'northeast')
% title('Convergence', 'interpreter','latex');
% % Make labels for the two axes.
% set(gca,'FontSize', 30);
% xlabel('number of samples', 'interpreter','latex');
% ylabel('$|\!| \Phi_{\mathrm{sim}} - \Phi_{\mathrm{exact}} |\!|$', 'interpreter','latex');
% set(gca, 'XScale', 'log')
% hold on
% 
% % create a new pair of axes inside current figure
% axes('position',[.65 .2 .25 .25])
% box on % put box around new pair of axes
% indexOfInterest = (x_plt < l) & (x_plt > l/10); % range of t near perturbation% create a new pair of axes inside current figure
% plot(x_plt(indexOfInterest),norm_Phi_diff(indexOfInterest)) % plot on new axes
% axis tight
% hold off


% plot(1:n, expval_S_x_psi, 'ob-', 'MarkerIndices', jumpindex)
% hold on
% plot(1:n, expval_S_x_chi, 'ob-', 'MarkerIndices', jumpindex)
% legend('$<\psi|\hat{S}_x|\psi>$', '$<\chi|\hat{S}_x|\chi>$' , 'interpreter','latex', 'FontSize', 18, 'Location', 'northwest')
% % Make labels for the two axes
% xlabel('$t$', 'interpreter','latex', 'FontSize', 20);
% set(gca,'FontSize',20);



x_plt = 1:l;
yyaxis left
plot(x_plt, expval_S_x_Phi, 'LineWidth', 1.5);
hold on
yyaxis right
plot(x_plt, norm_Phi_mean,'LineWidth', 1.5);
legend('$<\Phi|\hat{S}_x \otimes \hat{S}_x|\Phi>$', '$\| \langle \Phi \rangle \|$', 'interpreter', 'latex', 'FontSize', 34, 'Location', 'northeast')
% Make labels for the two axes.
set(gca,'FontSize', 30);
xlabel('number of samples', 'interpreter','latex');
set(gca, 'XScale', 'log')
hold off

toc


function x = ptrace(rho,sys,dim)

% TRX   Partial trace
% requires: nothing
% author: Toby Cubitt
% license: GPL2
%
%    RHO = TrX(PSI,SYS,DIM) traces out the subsystems specified in
%    vector SYS of state PSI (a state vector or densitry matrix) whose
%    subsystem dimensions are specified by the vector DIM.


% Copyright (C) 2004-2009 Toby Cubitt
%
% This program is free software; you can redistribute it and/or
% modify it under the terms of the GNU General Public License
% as published by the Free Software Foundation; either version 2
% of the License, or (at your option) any later version.
%
% This program is distributed in the hope that it will be useful,
% but WITHOUT ANY WARRANTY; without even the implied warranty of
% MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
% GNU General Public License for more details.
%
% You should have received a copy of the GNU General Public License
% along with this program; if not, write to the Free Software
% Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston,
% MA 02110-1301, USA.


% check arguments
if any(sys > length(dim)) || any(sys < 0)
  error('Invalid subsystem in SYS')
end
if (length(dim) == 1 && mod(length(rho)/dim,1) ~= 0)...
  || length(rho) ~= prod(dim)
  error('Size of state PSI inconsistent with DIM');
end


% remove singleton dimensions
if exist('setdiff')
  % matlab
  sys = setdiff(sys,find(dim == 1));
else
  % octave
  sys = complement(find(dim == 1),sys);
end
dim = dim(find(dim ~= 1));


% calculate systems, dimensions, etc.
n = length(dim);
rdim = dim(end:-1:1);
keep = [1:n];
keep(sys) = [];
dimtrace = prod(dim(sys));
dimkeep = length(rho)/dimtrace;


if any(size(rho) == 1)
  % state vector
  if size(rho,1) == 1
    rho = rho';
  end
  % reshape state vector to "reverse" ket on traced subsystems into a bra,
  % then take outer product
  perm = n+1-[keep(end:-1:1),sys];
  x = reshape(permute(reshape(rho,rdim),perm),[dimkeep,dimtrace]);
  x = x*x';


else
  % density matrix

  % reshape density matrix into tensor with one row and one column index
  % for each subsystem, permute traced subsystem indices to the end,
  % reshape again so that first two indices are row and column
  % multi-indices for kept subsystems and third index is a flattened index
  % for traced subsystems, then sum third index over "diagonal" entries
  perm = n+1-[keep(end:-1:1),keep(end:-1:1)-n,sys,sys-n];
  x = reshape(permute(reshape(rho,[rdim,rdim]),perm),...
              [dimkeep,dimkeep,dimtrace^2]);
  x = sum(x(:,:,[1:dimtrace+1:dimtrace^2]),3);

end
end