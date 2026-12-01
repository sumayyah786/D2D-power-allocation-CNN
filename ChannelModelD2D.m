function [channel_gain, mue_interference] = ChannelModelD2D(BS_positions, MUE_positions, D2D_positions)
num_D2D = size(D2D_positions, 1);
num_MUEs = size(MUE_positions, 1);
alpha = 3;     
P_mue = 0.2;    

channel_gain = zeros(num_D2D, num_D2D);
for i = 1:num_D2D
    rx_pos = D2D_positions(i, 3:4);
    for j = 1:num_D2D
        tx_pos = D2D_positions(j, 1:2);
        dist = max(norm(tx_pos - rx_pos), 1);
        fading = abs(randn() + 1i * randn())^2 / 2;
        channel_gain(i, j) = fading / (dist ^ alpha);
    end
end


mue_interference = zeros(num_D2D, 1);
for i = 1:num_D2D
    rx_pos = D2D_positions(i, 3:4);
    for m = 1:num_MUEs
        dist_mue = max(norm(MUE_positions(m, :) - rx_pos), 1);
        fading = abs(randn() + 1i * randn())^2 / 2;
        mue_interference(i) = mue_interference(i) + P_mue * (fading / (dist_mue ^ alpha));
    end
end
end