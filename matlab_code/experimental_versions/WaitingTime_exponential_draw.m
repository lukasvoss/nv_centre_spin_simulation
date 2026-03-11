% Setting up the time scale

t_max = 4*10^(2);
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

while t < n
    
    % draws the random exponentially distributed number
    wait_time = exprnd(lambda);
    
    % Storing the waiting time of each iteration 
    waiting_time_vec(i) = wait_time;

    
    % calculates the taken steps from the last jump to the next one as the
    % proportion of the waiting time to the size of the time step dt
    time_steps_taken = int16(wait_time/dt);
    
    counter_waitingtime(i) = time_steps_taken;
    
    i = i+1;
    
    t = t + time_steps_taken;
    
end

% histogram for arbitrary time step 1 (sec, h, day,...)
histogram(waiting_time_vec)
title('Histogram of the waiting time between the jumps for waitingtime ~ Exp(4)', 'FontSize', 18, 'Color', 'black', 'FontWeight', 'bold');
% Make labels for the two axes.
xlabel('waited arbitrary time steps between jumps', 'Interpreter', 'Latex');
ylabel('number of occurence', 'FontSize', 24);
set(gca,'FontSize',16);

% histogram for the concrete time steps dt = 10^{-2}
histogram(counter_waitingtime)
title('Histogram of the waiting time between the jumps for waitingtime ~ Exp(4)', 'FontSize', 18, 'Color', 'black', 'FontWeight', 'bold');
% Make labels for the two axes.
xlabel('waited time steps d$t =10^{-2}$ between jumps', 'Interpreter', 'Latex');
ylabel('number of occurence', 'FontSize', 24);
set(gca,'FontSize',16);


