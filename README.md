# Cup vs Bottle Image Classifier

This project trains a Convolutional Neural Network (CNN) using PyTorch to classify images of cups and bottles.

## Dataset

A custom dataset was created containing images of cups and bottles.

Structure:

dataset/
 ├── cup
 └── bottle

Each folder contains around 20 images.

## Model

The CNN architecture contains:

- Convolution layer (Conv2D)
- ReLU activation
- MaxPooling
- Fully connected layers

The model learns visual features to distinguish cups from bottles.

## Training

Images are resized to 64x64 and loaded using PyTorch's ImageFolder.

Training settings:

- Loss: CrossEntropyLoss
- Optimizer: Adam
- Epochs: 10
- Batch size: 8

## Result

The model successfully learns to classify cups and bottles using the custom dataset.

## Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy