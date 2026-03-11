% 2d state vectors
psi = 1/sqrt(2) * [1; 1i];
chi = 1/sqrt(2) * [1i; 1];

% Operator A and B are chosen to be the sigma x matrix
A = [0 1;1 0];
B = [0 1;1 0];

% definition of the time step dt and the general aspects concerning the
% length of the regarded time interval in total

gamma = (norm(A*psi)*norm(B*chi))/(norm(psi)*norm(chi));
dt = 1;
t_max = 10^(2);
t = 0:dt:t_max;


% since our poisson experiment has an expected value of gamma*dt we set it
% to be equal to lambda
lambda = gamma * dt;


% empty vector that will store the probabilies with increasing values of k
% p_k = zeros(1,t_max/dt+1);
p_k = zeros(1,t_max+1);


% recursive definition of the poisson distribution function, since it is
% more convenient for large k

p_k(1) = exp(-lambda);

% fills the vector with the probabilites by incresing values for k
for l = 2:t_max+1
    
    p_k(l) = lambda/t(l)*p_k(l-1);
    
end


% f_k denotes the cumulative distribution function by adding up all values
% of p_k
f_k = cumsum(p_k);

% graphical test if the function fits
bar(t,p_k);
hold on;
title('Density function of a poisson process', 'FontSize', 18, 'Color', 'black', 'FontWeight', 'bold');
% Make labels for the two axes
xlabel('number of jumps $k$ in $t_0+t$', 'interpreter', 'latex');
ylabel('probability $p(k, \lambda = \Gamma \Delta t)$','interpreter','latex');
% set(gca,'FontSize', 20);
set(gca,'XLim',[0 10]);
hold off;

% n uniformly distrbiutes values between zero and one, basis of the inverse
% method
y = rand(1,n);

% empty vector of length n that will be filled with the values of the 
% random variables generated trough the inverse method
x = zeros(1,n);
 

for i = 1:n
    
    % searching for the index in the matrix that has f_k as its probability
    % in the manner of a cdf
    index = find(y(i) < f_k, 1, 'first');
    
    % using the found index to store the value of k at the position of
    % index in the vector x
    x(i) = t(index);
    
end

figure;
hist(x, 4*max(x));
hold on;
title('Simulation of poisson-distributed countrates of a Geiger Counter', 'FontSize', 18, 'Color', 'black', 'FontWeight', 'bold');
% Make labels for the two axes
xlabel('number of jumps $k$ in $t_0+t$', 'interpreter', 'latex');
ylabel('abs. frequency for $n = 5*10^{4}$ values','interpreter','latex');
set(gca,'FontSize', 20);
% set(gca,'XLim',[0 0.012]);
% set(gca,'YLim',[0 10]);
% set(gca, 'XScale', 'log')
% set(gca, 'YScale', 'log')

hold off;
