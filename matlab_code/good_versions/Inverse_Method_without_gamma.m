% The time steps between the clicks of a Geiger counter are negatively
% exponentially distributed

% time step dt
dt = 10^(-2);
% maximal time
t_max = 5*10^(2); 
% t is a vector that stores the times, each with a step dt in between till
% t_max is reached
t = dt:dt:t_max;
[~,n] = size(t);
assert(abs(t_max-max(t))<2*eps); 

% sets the parameter of the distribution function
lambda = 1; 

% generates n uniformly distributed vales between zero and one
Fx = rand(1,n); 

% Inverse distribution function, the vector contains n exponentially
% distributed random variables between the clicks of the Geiger counter
x = -log(1-Fx)/lambda;

% number of bins in the histogram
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
title('relative frequency of exp. distributed random variables', 'FontSize', 12, 'Color', 'black', 'FontWeight', 'bold');
% Make labels for the two axes
xlabel('values','interpreter','latex');
ylabel('relative frequency', 'FontSize', 24);
set(gca,'FontSize',20);

legend('Monte-Carlo Simulation','Theoretical distribution')
hold off;




