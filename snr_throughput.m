clc; clear; close all;

load('Trained_CNN_Model.mat');

%% Parameters
num_users = 20;
num_BS = 3;
num_MUEs = 10;
num_D2D = 4;
radius = 50;
noise_power = 1e-9;
bandwidth = 10e6;
power_levels = [0.1, 0.5, 1];

snr_cnn = zeros(1, num_users);
snr_traditional = zeros(1, num_users);
throughput_cnn = zeros(1, num_users);
throughput_traditional = zeros(1, num_users);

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

    % CNN Power Allocation
    pred = classify(cnn_model, input_mat);
    P_cnn = all_combinations(double(string(pred)), :)';
    sig_cnn = diag(channel_gain) .* P_cnn;
    int_cnn = (channel_gain * P_cnn) - sig_cnn + mue_interference;
    sinr_lin_cnn = sig_cnn ./ (int_cnn + noise_power);
    snr_cnn(k) = 10 * log10(mean(sinr_lin_cnn));
    throughput_cnn(k) = sum(bandwidth * log2(1 + sinr_lin_cnn));

    % Traditional Random Allocation
    P_trad = power_levels(randi(length(power_levels), num_D2D, 1))';
    sig_trad = diag(channel_gain) .* P_trad;
    int_trad = (channel_gain * P_trad) - sig_trad + mue_interference;
    sinr_lin_trad = sig_trad ./ (int_trad + noise_power);
    snr_traditional(k) = 10 * log10(mean(sinr_lin_trad));
    throughput_traditional(k) = sum(bandwidth * log2(1 + sinr_lin_trad));
end

% SNR Comparison
figure;
plot(1:num_users, snr_cnn, 'b-o', 'LineWidth', 1.5, 'MarkerSize', 6); hold on;
plot(1:num_users, snr_traditional, 'r-s', 'LineWidth', 1.5, 'MarkerSize', 6);
xlabel('Test Realization Index');
ylabel('SINR (dB)');
title('SINR Comparison: CNN vs Traditional');
legend('CNN-Based Allocation', 'Traditional Allocation');
grid on;

% Throughput Performance
figure;
plot(1:num_users, throughput_cnn / 1e6, 'b-o', 'LineWidth', 1.5, 'MarkerSize', 6); hold on;
plot(1:num_users, throughput_traditional / 1e6, 'r-s', 'LineWidth', 1.5, 'MarkerSize', 6);
xlabel('Test Realization Index');
ylabel('Throughput (Mbps)');
title('Throughput Performance: CNN vs Traditional');
legend('CNN-Based Allocation', 'Traditional Allocation');
grid on;
