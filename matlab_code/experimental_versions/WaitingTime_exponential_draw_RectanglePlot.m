% Setting up the time scale

t_max = 10^(2);
% size of the time steps
dt = 10^(-2);
% t = 0:dt:t_max;
% n denotes the number of total time steps between zero and t_max
% [~,n] = size(t);
% assert(abs(t_max-max(t))<2*eps); 

% Total amount of time steps
n = t_max/dt;

% since the jumps per se are poisson-distributed, the time between these
% steps are exponentially distributed mit the parameter lambda as the mean
% draw a random number from a exponential distribution and assign it to be
% the waiting time befor the next occuring jump

% fixed parameter
lambda = 4;


counter_waitingtime = [];

waiting_time_vec = [];
i = 1;

t = 0;
% An empty vector that will store the starting points of the rectangulars
% on the x-axis
x = [];
% starting from zero
x(1) = 0;


while t < n
    
    % draws the random exponentially distributed number
    wait_time = exprnd(lambda);
    
    % Storing the waiting time of each iteration 
    waiting_time_vec(i) = wait_time;

    
    % calculates the taken steps from the last jump to the next one as the
    % proportion of the waiting time to the size of the time step dt
    time_steps_taken = int16(wait_time/dt);
    
    counter_waitingtime(i) = time_steps_taken;
    
    % further proceed on the time line after the taken steps due to waiting
    t = t + time_steps_taken;
    
    % Starting point of the next rectangular on the x-axis
    x(i+1) = t;
    
    i = i+1;
    
end


% plots rectangulars with the width of the waited time in dimension of dt
figure 
hold on;

for k = 1:length(counter_waitingtime)
    
    % creates the rectangulars with width counter_waitingtime(k)
    rectangle('position',[x(k) 0 counter_waitingtime(k) 1], 'EdgeColor','r')
    
end

hold on;
title('Rectangles that represent the waited time with their width', 'FontSize', 18, 'Color', 'black', 'FontWeight', 'bold');
xlabel('$t$', 'Interpreter', 'Latex');
ylabel('arbitrary unit', 'Interpreter', 'Latex');
set(gca, 'FontSize', 24);


