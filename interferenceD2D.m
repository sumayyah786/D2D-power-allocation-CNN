clc; clear; close all;

load('Trained_CNN_Model.mat');


num_users = 20;
num_BS = 3;
num_MUEs = 10;
num_D2D = 4;
radius = 50;
power_levels = [0.1, 0.5, 1];

interference_traditional = zeros(1, num_users);
interference_cnn = zeros(1, num_users);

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

    P_traditional = power_levels(randi(length(power_levels), num_D2D, 1))';
    sig_trad = diag(channel_gain) .* P_traditional;
    interference_traditional(k) = mean((channel_gain * P_traditional) - sig_trad + mue_interference);

    
    pred = classify(cnn_model, input_mat);
    P_cnn = all_combinations(double(string(pred)), :)';
    sig_cnn = diag(channel_gain) .* P_cnn;
    interference_cnn(k) = mean((channel_gain * P_cnn) - sig_cnn + mue_interference);
end


figure;
plot(1:num_users, interference_traditional, 'r-s', 'LineWidth', 1.5, 'MarkerSize', 6); hold on;
plot(1:num_users, interference_cnn, 'b-o', 'LineWidth', 1.5, 'MarkerSize', 6);
xlabel('Test Realization Index');
ylabel('Interference Power (W)');
title('Interference Comparison: CNN vs Traditional');
legend('Traditional Allocation', 'CNN-Based Allocation');
grid on;
print(gcf, '5_Interference_Comparison.png', '-dpng', '-r300');
