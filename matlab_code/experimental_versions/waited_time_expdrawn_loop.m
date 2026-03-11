% amount of outer loops
q = 10^(4)

% creates a cell array that will store the vector containing the points in
% time a jump occurs for each iteration through the loop
array_point_of_jump = {};

for j = 1:q

    % Setting up the time scale

    t_max = 10^(2);
    % size of the time steps
    dt = 10^(-2);

    % Total amount of time steps
    n = t_max/dt;

    % since the jumps per se are poisson-distributed, the time between these
    % steps are exponentially distributed mit the parameter lambda as the mean
    % draw a random number from a exponential distribution and assign it to be
    % the waiting time befor the next occuring jump

    % fixed parameter
    lambda = 4;

    % stores the number of waited steps between each jump
    counter_waitingtime = [];
    
    % stores the times waited between the jumps that is exponentially
    % distributed
    waiting_time_vec = [];
    
    % stores the points in time where a jump occured
    time_of_jump = [];
    
    i = 1;

    % marks the point in time on the time axis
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

        % further proceed on the time line after the taken steps due to waiting
        t = t + time_steps_taken;

        time_of_jump(i) = t;
        
        i = i+1;

    end
    
    % stores the vector that saves the points in time a jump occured for
    % each iteration through the outher loop
    array_point_of_jump{j} = time_of_jump;
    
end

% creates a histogram for all the points of time a jump has occured
histogram(cell2mat(cellfun(@(x)x(:),array_point_of_jump(:),'un',0)))
title('Histogram of points in time a jump has occured', 'FontSize', 18, 'Color', 'black', 'FontWeight', 'bold');
% Make labels for the two axes.
xlabel('points in time a jump has occured', 'FontSize', 20);
ylabel('number of occurence', 'FontSize', 24);
set(gca, 'FontSize', 16)
set(gca,'XLim',[0 n])

% histogram that shows how often at which index a jump has occured
% histogram(array_point_of_jump);
    
