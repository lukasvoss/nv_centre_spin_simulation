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
    
    % Mean-field shift of the operators A and B
    meanA = (psi' * A * psi)/(psi' * psi);
    meanB = (chi' * B * chi)/(chi' * chi);
    % meanA is of magnitude 10^(-17), the shift has no real influence
    deltaA = A - meanA;
    deltaB = B - meanB;
   
    % Four dimenisonal Hamiltonians
    H_S = hbar/2 * [1 0 0 0; 0 1 0 0; 0 0 -1 0; 0 0 0 -1];
    H_E = hbar/2 * [1 0 0 0; 0 -1 0 0; 0 0 1 0; 0 0 0 -1];
    % global minus sign as a convention
    H_I = - 1i * meanA*kron(eye(2),B) - 1i * kron(A, eye(2))*meanB - kron(deltaA,deltaB); % can be negelected since it commutes with everything + meanA*meanB;
    
    H = H_S + H_E + H_I;


    % Unitary time evolution operator
    dt = 10^(-3);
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
if abs(norm(Phi1) - 1) < 10^(3)*eps
    display("Phi has a conserved norm.")    
end

fprintf("Die Norm von Phi beträgt: %5.7f ", norm(Phi1))