% Initial state vectors
psi = 1/sqrt(2) * [1; 1i];
chi = 1/sqrt(2) * [1i; 1];

% Operator A and B are chosen to be the sigma x matrix
A = [0 1;1 0];
B = [0 1;1 0];

% probability of a jump is gamma*dt what here denotes the
gamma = (norm(A*psi)*norm(B*chi))/(norm(psi)*norm(chi));

% time step dt
dt = 10^(-2);
% maximal time
t_max = 10^(3); 
% t is a vector that stores the times, each with a step dt in between till
% t_max is reached
t = 0:dt:t_max;
[~,n] = size(t);
assert(abs(t_max-max(t))<2*eps); 


% the expected value of the poisson experiment is gamma*dt
% The time steps between the clicks of a Geiger counter are negatively
% exponentially distributed. Its cdf is 1-exp(-lambda*t)

% sets the parameter of the distribution function
lambda = (gamma * dt)^(-1); 

% generates n uniformly distributed vales between zero and one
Fx = rand(1,n); 

% Inverse distribution function
x = -log(1-Fx)/lambda;

% number of bins in the histgram
 nbins = n/10^(2);

% returns an additional row vector, centers, indicating the location of 
% each bin center on the x-axis
% Count how many numbers are in each of the nbins equally spaced bins. 
% Return the bin counts and bin centers, here Hx = bin counts, xout =
% centers
[Hx, xout] = hist(x,nbins); 

% bandwith of the bins
dx = xout(2)-xout(1);
plot(xout, Hx/dx/n, '-'); 
hold on;

% plots a red curve of an exponential distribution
plot(t, lambda*exp(-lambda*t),'r');
set(gca,'XLim',[0 t_max/100])
hold on;
title('relative frequency of neg. exp. distributed random variables', 'FontSize', 12, 'Color', 'black', 'FontWeight', 'bold');
% Make labels for the two axes
xlabel('$t$','interpreter','latex');
ylabel('relative frequency', 'FontSize', 24);
set(gca,'FontSize',20);
 set(gca,'XLim',[0 0.1])
hold off;




