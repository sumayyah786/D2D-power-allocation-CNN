
clc; clear; close all;


num_BS = 3;    % Number of base stations
num_MUEs = 10; % Number of mobile users
num_D2D = 4;   % Number of D2D pairs
radius = 50;   % Circular area radius (meters)

%generating circular region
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

% Plotting Circular Region
figure;
viscircles([0, 0], radius, 'LineStyle', '--');
hold on;

% Plotting Base Stations
scatter(BS_positions(:,1), BS_positions(:,2), 200, 'r', 'filled', 's');

% Mobile Users plot
scatter(MUE_positions(:,1), MUE_positions(:,2), 100, 'b', 'filled', 'o');

% D2D Pairs (Tx and Rx) plot
for i = 1:num_D2D
    plot([D2D_positions(i,1), D2D_positions(i,3)], ...
        [D2D_positions(i,2), D2D_positions(i,4)], 'g-', 'LineWidth', 1.5);
    scatter(D2D_positions(i,[1,3]), D2D_positions(i,[2,4]), 100, 'g', 'filled', 'd');
end

% Labels
legend({'Coverage Area', 'Base Station', 'MUE', 'D2D Tx-Rx'}, 'Location', 'best');
xlabel('X Distance (m)');
ylabel('Y Distance (m)');
title('Wireless Network Topology in a Circular Region');
grid on;
