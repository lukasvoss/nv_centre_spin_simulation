% Setting the parameters
dt = 1;
t_max = 10^(3);
t = 0:dt:t_max;
[~,n] = size(t);
assert(abs(t_max-max(t))<2*eps); 

% defining the characteristic value of a poisson process
lambda = 10;


% empty vector that will store the probabilies with increasing values of t
p_k = zeros(1,t_max+1);


% recursive definition of the poisson distribution function, since it is
% more convenient for large t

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
xlabel('$k$', 'interpreter', 'latex');
ylabel('probability $p(k, \lambda = 10)$','interpreter','latex');
set(gca,'FontSize', 20);
set(gca,'XLim',[0 max(t)*0.025]);
hold off;

% n uniformly distrbiutes values between zero and one, basis of the inverse
% method
y = rand(1,n);

% empty vector of length n that will be filled with the values of the 
% random variables generated trough the inverse method
x = zeros(1,n);
 

for i = 1:n
    
    % searching for the index in the matrix that has f_k as its probability
    % since the 
    index = find(y(i) < f_k, 1, 'first');
    
    % using the found index to store the value of k at the position of
    % index in the vector x
    x(i) = t(index);
    
end

figure;
hist(x, t_max*5);
hold on;
title('Simulation of poisson-distributed countrates of a Geiger Counter', 'FontSize', 18, 'Color', 'black', 'FontWeight', 'bold');
% Make labels for the two axes
xlabel('$k$', 'interpreter', 'latex');
ylabel('abs. frequency for $n = 10^{3}$ values','interpreter','latex');
set(gca,'FontSize', 20);
set(gca,'XLim',[0 max(t)*0.025]);
hold off;

mean(x)
std(x)