clc; clear; close all;

load('D2D_Dataset.mat');

Y_cat = categorical(Y_label);
num_classes = length(categories(Y_cat));

%CNN
layers = [
    imageInputLayer([4 4 1], 'Normalization', 'none')
    convolution2dLayer(2, 16, 'Padding', 'same')
    reluLayer
    convolution2dLayer(2, 32, 'Padding', 'same')
    reluLayer
    fullyConnectedLayer(64)
    reluLayer
    fullyConnectedLayer(num_classes)
    softmaxLayer
    classificationLayer
    ];

%training
options = trainingOptions('adam', ...
    'MaxEpochs', 15, ...
    'MiniBatchSize', 64, ...
    'InitialLearnRate', 0.001, ...
    'Verbose', false);


[cnn_model, train_info] = trainNetwork(X_data, Y_cat, layers, options);
save('Trained_CNN_Model.mat', 'cnn_model', 'all_combinations');


figure;
plot(1:length(train_info.TrainingLoss), train_info.TrainingLoss, 'b-', 'LineWidth', 2);
xlabel('Iterations');
ylabel('Loss Function');
title('CNN Loss Function vs Iterations');
grid on;


figure;
plot(1:length(train_info.TrainingAccuracy), train_info.TrainingAccuracy, 'g-', 'LineWidth', 2);
xlabel('Iterations');
ylabel('Accuracy (%)');
title('CNN Training Accuracy vs Iterations');
grid on;

f1 = figure('Visible', 'off');
plot(1:length(train_info.TrainingLoss), train_info.TrainingLoss, 'b-', 'LineWidth', 2);
xlabel('Iterations');
ylabel('Loss Function');
title('CNN Loss Function vs Iterations');
grid on;
print(f1, '2_CNN_Loss_vs_Iterations.png', '-dpng', '-r300');

