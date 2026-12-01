# D2D-power-allocation-CNN
MATLAB simulation of underlay 5G Device-to-Device (D2D) transmit power allocation comparing a 2D Convolutional Neural Network (CNN) and Tabular Q-Learning against traditional baselines across power consumption, interference, SINR, and throughput.

PROJECT TITLE

AI-Based Transmit Power Control for 5G Device-to-Device (D2D) Communication Using CNN and Q-Learning.

PROJECT OVERVIEW

In modern 5G networks, nearby mobile phones can talk directly to each other using Device-to-Device (D2D) links instead of sending everything through a cell tower. To save spectrum, these D2D pairs share the exact same radio frequency as regular cellular users (MUEs).

However, sharing frequencies causes interference. If all D2D phones transmit at full power (1.0 W), they create heavy cross-talk and drain their batteries. If they transmit too weakly (0.1 W), their signal gets drowned out by background noise. Checking every possible power combination with brute-force math takes too long for a real mobile device.

In this MATLAB project, I trained a Convolutional Neural Network (CNN) and a Q-Learning (Reinforcement Learning) model to automatically pick smart transmit power levels (0.1 W, 0.5 W, or 1.0 W) for 4 D2D pairs inside a 50-meter circular cell, boosting data speeds while cutting power consumption.

OBJECTIVES

• Build a realistic 50-meter wireless cell simulation with 3 Base Stations, 10 regular cellular users (MUEs), and 4 D2D pairs using distance path loss and Rayleigh fading.

• Generate a 1,500-sample dataset (D2D_Dataset.mat) by finding the exact best power combination out of 81 choices (3⁴) using Shannon capacity math.

• Train a 2D Convolutional Neural Network (CNN) to predict optimal D2D power levels directly from the 4 × 4 wireless channel gain matrix.

• Compare CNN-based power control and Q-Learning adaptive power control against a Traditional high-power/random baseline across transmit power (Watts), interference (Watts), signal quality (SINR in dB), and network speed (Throughput in Mbps)

TOOLS

• MATLAB (core scripting, matrix operations, Shannon capacity math, and 300 DPI figure generation)

• MATLAB Deep Learning Toolbox (imageInputLayer, convolution2dLayer, reluLayer, fullyConnectedLayer, softmaxLayer, classificationLayer, trainingOptions, trainNetwork, and classify)

• Custom Tabular Q-Learning Engine (written from scratch in MATLAB using a 10 × 81 Q-table and Bellman updates)

METHODOLOGY
1. Channel Modeling (ChannelModelD2D.m): Calculates the 4 × 4 channel gain matrix between all 4 D2D transmitters and receivers, plus unwanted interference from 10 regular cellular users (0.2 W each), combining distance path loss (1 / d³) with Rayleigh multipath fading.
2. Network Topology Plot (1_Network_Topology.png): Places 3 Base Stations, 10 cellular users, and 4 D2D pairs uniformly inside a 50 m circle (sqrt(rand)) and plots their positions and direct D2D links.
3. Training Dataset Generation (D2D_Dataset.mat): Creates 1,500 random network layouts, normalizes each 4 × 4 channel matrix between 0 and 1, tests all 81 power combinations ([0.1, 0.5, 1]⁴), and saves the combination that gives the highest total Shannon capacity as the ground-truth label.
4. CNN Training (Trained_CNN_Model.mat): Trains a 2D CNN (two 2 × 2 convolutional layers with 16 and 32 filters, ReLU activations, and a 64-neuron dense layer) using the Adam optimizer (15 epochs, batch size 64, learning rate 0.001) and saves training loss and accuracy curves.
5. Q-Learning vs. CNN Power Comparison: Trains a 10-state × 81-action Q-Learning agent over 800 episodes using a power-saving reward (Capacity - 1.5 × Total Power), then compares average transmit power across 20 random layouts against Traditional (0.65–1.0 W) and CNN power control.
6. Interference, SINR & Throughput Evaluation: Tests the trained CNN against random power allocation across 20 new layouts over a 10 MHz channel bandwidth, plotting interference power (Watts), SINR (dB), and total throughput (Mbps).


SIMULATION RESULT

Across the training run and 20 random test layouts, the simulation produced these clear results:
• CNN Convergence (2_CNN_Loss_vs_Iterations.png & 3_CNN_Accuracy_vs_Iterations.png): Training loss dropped smoothly from ~4.4 (random guessing across 81 classes) down to ~2.1 over ~345 iterations, while top-1 classification accuracy climbed from ~1.2% up to ~35%–45% (30x higher than random guessing).

• Transmit Power Savings (4_Power_Allocation_Comparison.png): Average transmit power dropped from 0.83 W (Traditional) to 0.58 W with the CNN (30.1% power saved) and 0.51 W with Q-Learning (38.6% power saved).

• Co-Channel Interference (5_Interference_Comparison.png): Kept average interference near 0 to 0.02 W across almost all layouts, while showing a natural near-field spike (~0.14 W) at Test Realization 6 when random users landed ~1 m apart (1 / 1³ = 1.0).

• Signal Quality (6_SINR_Comparison.png): The blue CNN curve beat the red Traditional baseline across 18 out of 20 test layouts, gaining +3 dB to +10 dB in SINR.

• Network Data Speed (7_Throughput_Comparison.png): Over a 10 MHz bandwidth, CNN power control beat Traditional allocation across 19 out of 20 layouts, reaching 20 to 45 Mbps (2x to 4x higher throughput on clean layouts while using 30% less power).

HOW TO RUN 
1. Open MATLAB (requires Deep Learning Toolbox).
2. Keep ChannelModelD2D.m in the same working folder so all scripts can call it.
3. Run the Topology script first to generate 1_Network_Topology.png.
4. Run the Dataset Generator script to create D2D_Dataset.mat (1,500 labeled channel layouts).
5. Run the CNN Training script to train the network, save Trained_CNN_Model.mat, and generate 2_CNN_Loss_vs_Iterations.png and 3_CNN_Accuracy_vs_Iterations.png.
6. Run the 3-Way Power Comparison script (Q-Learning vs. CNN vs. Traditional) to generate 4_Power_Allocation_Comparison.png and print average Watts.
7. Run the Interference, SINR & Throughput Evaluation scripts to generate 5_Interference_Comparison.png, 6_SINR_Comparison.png, and 7_Throughput_Comparison.png.


ASSUMPTIONS & LIMITATIONS

• Discrete Power Levels (3 choices): Each D2D transmitter can only pick 0.1 W, 0.5 W, or 1.0 W (81 total combinations) rather than continuous power control (0 to 1 W).

• Small Fixed Network Size: Assumes a single 50 m circular cell with fixed counts (3 Base Stations, 10 MUEs, 4 D2D pairs) rather than dynamically changing user counts.

• Synthetic Channel & Static Snapshots: Uses simulated Rayleigh fading with a fixed path-loss exponent (α = 3) and independent random snapshots rather than continuous pedestrian/vehicle mobility over time.

• Training Dataset Size (1,500 samples): Trained on 1,500 random snapshots over 15 epochs without a separate validation split or hyperparameter sweep.


FUTURE IMPROVEMENTS

• Continuous Power Control with Deep Reinforcement Learning (DDPG / PPO): Replace discrete 81-class classification with a continuous actor-critic neural network that outputs exact power values between 0.0 W and 1.0 W.

• Graph Neural Networks (GNNs) for Scalable User Counts: Use a Graph Neural Network instead of a fixed 4 × 4 CNN so the model works even when the number of D2D pairs changes dynamically.

• Joint Channel + Power Allocation: Allow the AI model to pick both the best frequency resource block (which MUE channel to share) and the transmit power simultaneously.

• User Mobility & Shadowing: Add time-correlated walking/driving trajectories and log-normal building shadowing for dense urban cells
