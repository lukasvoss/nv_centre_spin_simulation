

    
% initial state of the system starting with psi1 as a two dimensional row
% vector in the Heisenberg interaction picture, so states are constant
psi1 = 1/sqrt(2) * [1; 1i];
chi1 = 1/sqrt(2) * [1i; 1];
psi2 = 1/sqrt(2) * [1i; -1];
chi2 = 1/sqrt(2) * [-1; 1i];

% 4 dimensional state vector of the combined system
Phi1 = kron(psi1, chi1);
Phi2 = kron(psi2, chi2);


% Hamiltonian of the system, sigma z operator for the hamiltonians
h = 6.62607004 * 10^(-34);
% Assuming natural constants: hbar = 1
hbar = 1;
% hbar = h/(2*pi)
H1 = hbar/2 * [1 0; 0 -1];
H2 = hbar/2 * [1 0; 0 -1];

% Operator A is said to be the x-Pauli spin matrix and operator B is said
% to be the x-Pauli spin matrix
A = [0 1;1 0];
B = [0 1;1 0];
% global minus sign as a convention
a = [0 1 0 0; 1 0 0 0; 0 0 0 1; 0 0 1 0];
b = [0 1 0 0; 1 0 0 0; 0 0 0 1; 0 0 1 0];


% Unitary time evolution operator
% for relavitely high values of dt one finds a nice histogram of the
% waiting time
dt = 10^(-3)
U1 = expm(-1i * H1 * dt)
U2 = expm(-1i * H2 * dt) 
% U = expm(-1i * H * dt) 

% t_max denotes the time limit, therefore n serves as the number of steps
% with length dt

% for 
% t_max = 4
% n = t_max/dt

t_max = 4; 
t = 0:dt:t_max;
[~,n] = size(t);
% Die folgende Anweisung erzeugt einen Programmabbruch, wenn tmax kein
% Vielfaches von dt ist. Kleine Rundungsfehler bleiben erlaubt.
assert(abs(t_max-max(t))<2*eps); 


% Two empty vectors that store the norm of the state vectors at each point
% of time during the interval with time steps dt
Phi1_plt = [];
Phi2_plt = [];
% An empty vector that stores the indices of the points of time when a jump happened 
jumpindex1_prep = zeros(1,n);
jumpindex2_prep = zeros(1,n);

% histogram values to be stored
vec1 = [];
vec2 = [];
counter1 = 0;
counter2 = 0;
i = 1; % index of vec1
j = 1; % index of vec2


psi_plt_test = [];


% n iterations for calculating the state of psi 
for k = 1:n

    % calculate the jump rate gamma  for each time step dt
    gamma1 = (norm(A*psi1)*norm(B*chi1))/(norm(psi1)*norm(chi1))
    gamma2 = (norm(A*psi2)*norm(B*chi2))/(norm(psi2)*norm(chi2))
    % probability for a jump during the time interval dt for each time
    prob1 = gamma1*dt
    prob2 = gamma2*dt

    % starting a Bernoulli experiment whether a jump occurs or not
    dN1 = randsrc(1,1,[0,1;1-prob1,prob1]);
    dN2 = randsrc(1,1,[0,1;1-prob2,prob2]);
    display(dN1)
    display(dN2)


        if dN1 == 1
        % The jump term symmetrized
            psi1 = sqrt(1i)*((norm(psi1))/(norm(A*psi1)))*A*psi1;
            chi1 = sqrt(1i)*((norm(chi1))/(norm(B*chi1)))*B*chi1;
            Phi1 = kron(psi1, chi1);        
            jumpindex1_prep(k) = k;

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

            Phi1 = kron(psi1, chi1);

            % when there was no jump the counter for the waiting time will
            % increase by one (for one time step dt without a jump)
            counter1 = counter1 + 1;


        end



        if dN2 == 1           

            psi2 = sqrt(1i)*((norm(psi2))/(norm(A*psi2)))*A*psi2;
            chi2 = sqrt(1i)*(((norm(chi2))/(norm(B*chi2))))*B*chi2;
            Phi2 = kron(psi2, chi2); 
            jumpindex2_prep(k) = k;

            % Stores the value of the counter in the vector vec2 that will
            % be plotted in the histogram
            vec2(j) = counter2;
            % move 1 place further in vec2
            j = j + 1;
            % reset the counter after a jump has occured
            counter2 = 0;


        else 
        % Unitary propagation if no jump occurs 

            psi2 = U1 * psi2 + 0.5 * psi2 * gamma1 * dt;
            chi2 = U1 * chi2 + 0.5 * chi2 * gamma1 * dt;

            Phi1 = kron(psi2, chi2);

            % when there was no jump the counter for the waiting time will
            % increase by one (for one time step dt without a jump)
            counter2 = counter2 + 1;

        end


        Phi1_plt(k) = norm(Phi1);
        Phi2_plt(k) = norm(Phi2);
        
        psi_plt_test(k) = norm(psi1);

end




% Creates a histogram for the waiting time between the jumps

p1 = subplot(1,2,1);
histogram(vec1)
set( get(p1,'XLabel'), 'String', 'Waiting time between jumps' );
set( get(p1,'YLabel'), 'String', 'number of occurences' );
set(gca,'FontSize',16);
% set(gca, 'YScale', 'log')
hold on
p2 = subplot(1,2,2);
histogram(vec2)
set( get(p2,'XLabel'), 'String', 'Waiting time between jumps' );
set( get(p2,'YLabel'), 'String', 'number of occurences' );
% set(gca, 'YScale', 'log')
set(gca,'FontSize',16);
hold off



% Finds the indices where a jump occured and stores it in the vector
% jumpindex
jumpindex1 = find(jumpindex1_prep);
jumpindex2 = find(jumpindex2_prep);

% Plot two graphs which display the norm of Phi1 and Phi1 respectively
% over time

x = 0:dt:t_max;


% Plot for Phi1

plot(x, psi_plt_test, 'ob-', 'MarkerIndices', jumpindex1);
legend('norm(\Phi_1)', 'FontSize', 18, 'Location', 'northwest')
title('The norm(\Phi_1) over time with markers indicating jumps', 'FontSize', 18, 'Color', 'black', 'FontWeight', 'bold');
% Make labels for the two axes.
xlabel('time t', 'FontSize', 20);
ylabel('norm(\Phi_1)', 'FontSize', 24);
set(gca,'FontSize',20);
set(gca,'XLim',[0 t_max])
set(gca,'YLim',[0 100])


% Plot for Phi2

plot(x, Phi2_plt, 'ob-', 'MarkerIndices', jumpindex2);
legend('norm(\Phi_2)', 'FontSize', 18, 'Location', 'northwest')
title('The norm(\Phi_2) over time with markers indicating jumps', 'FontSize', 18, 'Color', 'black', 'FontWeight', 'bold');
% Make labels for the two axes
xlabel('time t', 'FontSize', 20);
ylabel('norm(\Phi_2)', 'FontSize', 24);
set(gca,'FontSize',20);
set(gca,'XLim',[0 t_max])
set(gca,'YLim',[0.5 50])



dotprodpsi1 = psi1' * psi1
dotprodchi1 = chi1' * chi1

dotprodpsi2 = psi2' * psi2
dotprodchi2 = chi2' * chi2

dotprodPhi1 = Phi1' * Phi1
dotprodPhi2 = Phi2' * Phi2


% check for norm preservance, due to numeric rounding errors, matlab does
% not accept the == operation, so the 10^(-4) serves as a correction term
% with magnitude of dt
if dotprodpsi1 < 1 + 10^(-4) && dotprodpsi1 > 1 - 10^(-4)
    display("Psi has a conserved norm.")
end

if dotprodchi1 < 1 + 10^(-4) && dotprodchi1 > 1 - 10^(-4)
    display("Chi has a conserved norm.")
end




