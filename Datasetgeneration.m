clc; clear; close all;

num_samples = 1500;
num_BS = 3;
num_MUEs = 10;
num_D2D = 4;
radius = 50;
noise_power = 1e-9;
power_levels = [0.1, 0.5, 1];


[p1, p2, p3, p4] = ndgrid(power_levels, power_levels, power_levels, power_levels);
all_combinations = [p1(:), p2(:), p3(:), p4(:)];

X_data = zeros(num_D2D, num_D2D, 1, num_samples);
Y_label = zeros(num_samples, 1);

for s = 1:num_samples
    theta = rand(num_BS, 1) * 2 * pi;
    r = sqrt(rand(num_BS, 1)) * radius;
    BS_positions = [r .* cos(theta), r .* sin(theta)];

    theta = rand(num_MUEs, 1) * 2 * pi;
    r = sqrt(rand(num_MUEs, 1)) * radius;
    MUE_positions = [r .* cos(theta), r .* sin(theta)];

    theta = rand(num_D2D, 2) * 2 * pi;
    r = sqrt(rand(num_D2D, 2)) * radius;
    D2D_positions = [r(:,1) .* cos(theta(:,1)), r(:,1) .* sin(theta(:,1)), ...
        r(:,2) .* cos(theta(:,2)), r(:,2) .* sin(theta(:,2))];

    [channel_gain, mue_interference] = ChannelModelD2D(BS_positions, MUE_positions, D2D_positions);
    X_data(:, :, 1, s) = channel_gain / (max(channel_gain(:)) + 1e-12);

    best_capacity = -inf;
    best_idx = 1;
    for c = 1:size(all_combinations, 1)
        P = all_combinations(c, :)';
        signal = diag(channel_gain) .* P;
        interference = (channel_gain * P) - signal + mue_interference;
        SINR = signal ./ (interference + noise_power);
        capacity = sum(log2(1 + SINR));
        if capacity > best_capacity
            best_capacity = capacity;
            best_idx = c;
        end
    end
    Y_label(s) = best_idx;
end

save('D2D_Dataset.mat', 'X_data', 'Y_label', 'all_combinations', 'power_levels');
disp('D2D_Dataset.mat created successfully!');