
    % initial state of the system starting with psi1 as a two dimensional row
    % vector in the Heisenberg interaction picture, so states are constant
    psi1 = 1/sqrt(2) * [1; 1i];
    chi1 = 1/sqrt(2) * [1i; 1];

    % 4 dimensional state vector of the combined system
    Phi1 = kron(psi1, chi1);


    % Hamiltonian of the system, sigma z operator for the hamiltonians
    h = 6.62607004 * 10^(-34);
    % Assuming natural constants: hbar = 1
    hbar = 1;
    % hbar = h/(2*pi)
    
    % Operator A and B are chosen to be the x-Pauli spin matrix 
    A = [0 1;1 0];
    B = [0 1;1 0];
    
    % Four dimenisonal Hamiltonians
    H_S = hbar/2 * [1 0 0 0; 0 1 0 0; 0 0 -1 0; 0 0 0 -1];
    H_E = hbar/2 * [1 0 0 0; 0 -1 0 0; 0 0 1 0; 0 0 0 -1];
    H_I = - hbar/2 * kron(A,B);
    
    H = H_S + H_E + H_I;


    % Unitary time evolution operator
    dt = 10^(-3);
    U_S = expm(-1i/hbar * H_S * dt);
    U_E = expm(-1i/hbar * H_E * dt);
    U = expm(-1i/hbar * H * dt);


    t_max = 4; 
    t = 0:dt:t_max;
    [~,n] = size(t);
    % Die folgende Anweisung erzeugt einen Programmabbruch, wenn tmax kein
    % Vielfaches von dt ist. Kleine Rundungsfehler bleiben erlaubt.
    assert(abs(t_max-max(t))<2*eps); 


    % n iterations for calculating the state of psi 
    for k = 1:n
        
        % Unitary propagation of the combines state Phi1
        Phi1 = U * Phi1;
        
    end 

% check for norm preservance
if abs(norm(Phi1) - 1) < 2*eps
    display("Phi has a conserved norm.")
    
end
fprintf("Die Norm von Phi beträgt: %f ", norm(Phi1))


