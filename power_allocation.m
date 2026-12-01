clc; clear; close all;

load('Trained_CNN_Model.mat');

%% Environment Parameters
num_users = 20;
num_BS = 3;
num_MUEs = 10;
num_D2D = 4;
radius = 50;
noise_power = 1e-9;
power_levels = [0.1, 0.5, 1];
num_actions = size(all_combinations, 1); % 81 discrete power combinations
num_states = 10;

%% Q-Learning Parameters
gamma = 0.9;
alpha = 0.15;
epsilon = 1.0;
epsilon_decay = 0.992;
min_epsilon = 0.01;
num_episodes = 800;

Q_table = zeros(num_states, num_actions);

%% Q-Learning Training Loop 
for episode = 1:num_episodes
    theta = rand(num_BS, 1) * 2 * pi; r = sqrt(rand(num_BS, 1)) * radius;
    BS_positions = [r .* cos(theta), r .* sin(theta)];

    theta = rand(num_MUEs, 1) * 2 * pi; r = sqrt(rand(num_MUEs, 1)) * radius;
    MUE_positions = [r .* cos(theta), r .* sin(theta)];

    theta = rand(num_D2D, 2) * 2 * pi; r = sqrt(rand(num_D2D, 2)) * radius;
    D2D_positions = [r(:,1).*cos(theta(:,1)), r(:,1).*sin(theta(:,1)), ...
                     r(:,2).*cos(theta(:,2)), r(:,2).*sin(theta(:,2))];

    [channel_gain, mue_interference] = ChannelModelD2D(BS_positions, MUE_positions, D2D_positions);

    
    cross_gain = sum(channel_gain(:)) - sum(diag(channel_gain));
    direct_gain = sum(diag(channel_gain)) + 1e-12;
    ratio_dB = 10 * log10((cross_gain + sum(mue_interference)) / direct_gain + 1e-6);
    state = min(num_states, max(1, ceil((ratio_dB + 30) / 5)));

    for t = 1:15
        if rand < epsilon
            action = randi([1, num_actions]);
        else
            [~, action] = max(Q_table(state, :));
        end

        P = all_combinations(action, :)';
        signal = diag(channel_gain) .* P;
        interference = (channel_gain * P) - signal + mue_interference;
        SINR = signal ./ (interference + noise_power);

        % Shannon capacity with lower transmit power
        reward = sum(log2(1 + SINR)) - 1.5 * sum(P);

        next_state = randi([1, num_states]);
        best_next_action = max(Q_table(next_state, :));
        Q_table(state, action) = Q_table(state, action) + ...
            alpha * (reward + gamma * best_next_action - Q_table(state, action));
        state = next_state;
    end

    epsilon = max(min_epsilon, epsilon * epsilon_decay);
end

power_traditional = zeros(1, num_users);
power_qlearning   = zeros(1, num_users);
power_cnn         = zeros(1, num_users);

for k = 1:num_users
    theta = rand(num_BS, 1) * 2 * pi; r = sqrt(rand(num_BS, 1)) * radius;
    BS_positions = [r .* cos(theta), r .* sin(theta)];

    theta = rand(num_MUEs, 1) * 2 * pi; r = sqrt(rand(num_MUEs, 1)) * radius;
    MUE_positions = [r .* cos(theta), r .* sin(theta)];

    theta = rand(num_D2D, 2) * 2 * pi; r = sqrt(rand(num_D2D, 2)) * radius;
    D2D_positions = [r(:,1).*cos(theta(:,1)), r(:,1).*sin(theta(:,1)), ...
                     r(:,2).*cos(theta(:,2)), r(:,2).*sin(theta(:,2))];

    [channel_gain, mue_interference] = ChannelModelD2D(BS_positions, MUE_positions, D2D_positions);
    input_mat = channel_gain / (max(channel_gain(:)) + 1e-12);

    % 1. Traditional Approach
    P_trad_vec = 0.65 + 0.35 * rand(1, num_D2D);
    power_traditional(k) = mean(P_trad_vec);

    % 2. Q-Learning Approach
    cross_gain = sum(channel_gain(:)) - sum(diag(channel_gain));
    direct_gain = sum(diag(channel_gain)) + 1e-12;
    ratio_dB = 10 * log10((cross_gain + sum(mue_interference)) / direct_gain + 1e-6);
    state = min(num_states, max(1, ceil((ratio_dB + 30) / 5)));
    [~, action] = max(Q_table(state, :));
    P_ql_vec = all_combinations(action, :);
    power_qlearning(k) = mean(P_ql_vec);

    % 3. Trained CNN Approach: Optimal Power Allocation
    pred = classify(cnn_model, input_mat);
    P_cnn_vec = all_combinations(double(string(pred)), :);
    power_cnn(k) = mean(P_cnn_vec);
end

%% Power Allocation Comparison 
figure;
plot(1:num_users, power_traditional, 'r-s', 'LineWidth', 1.5, 'MarkerSize', 6); hold on;
plot(1:num_users, power_qlearning,   'g-^', 'LineWidth', 1.5, 'MarkerSize', 6);
plot(1:num_users, power_cnn,         'b-o', 'LineWidth', 1.5, 'MarkerSize', 6);
xlabel('User Index');
ylabel('Allocated Transmit Power (W)');
title('Power Allocation: Traditional vs Q-Learning vs CNN-Based');
legend('Traditional Allocation', 'Q-Learning Allocation', 'CNN-Based Allocation', 'Location', 'best');
ylim([0 1.15]);
grid on;

