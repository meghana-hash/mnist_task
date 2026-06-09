# MNIST Digit Classification using PyTorch Deep Learning

import torch
import torch.nn as nn
import torch.optim as optim

import numpy as np
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader


# Device selection
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)


# Image preprocessing

transform = transforms.Compose([
    transforms.ToTensor()
])


# Load MNIST dataset

train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)


test_dataset = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)


train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)


test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)


print("Training images:", len(train_dataset))
print("Testing images:", len(test_dataset))


# Display one image

image, label = train_dataset[0]

plt.imshow(
    image.squeeze(),
    cmap="gray"
)

plt.title(f"Actual Digit: {label}")
plt.show()



# Create Neural Network

class NeuralNetwork(nn.Module):

    def __init__(self):

        super().__init__()

        self.model = nn.Sequential(

            nn.Flatten(),

            nn.Linear(28*28,128),

            nn.ReLU(),

            nn.Linear(128,10)

        )


    def forward(self,x):

        return self.model(x)



model = NeuralNetwork().to(device)


# Loss and optimizer

loss_function = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)



# Training

epochs = 5


print("\nTraining Started...\n")


for epoch in range(epochs):

    total_loss = 0


    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)


        output = model(images)


        loss = loss_function(
            output,
            labels
        )


        optimizer.zero_grad()

        loss.backward()

        optimizer.step()


        total_loss += loss.item()


    print(
        f"Epoch {epoch+1}/{epochs}, Loss: {total_loss:.4f}"
    )



# Testing

correct = 0
total = 0


with torch.no_grad():

    for images, labels in test_loader:


        images = images.to(device)

        labels = labels.to(device)


        output = model(images)


        prediction = torch.argmax(
            output,
            dim=1
        )


        total += labels.size(0)

        correct += (prediction == labels).sum().item()



accuracy = correct / total


print("\nTest Accuracy:", accuracy)



# Prediction example

image, actual = test_dataset[0]


with torch.no_grad():

    output = model(
        image.unsqueeze(0).to(device)
    )


prediction = torch.argmax(
    output,
    dim=1
)



plt.imshow(
    image.squeeze(),
    cmap="gray"
)

plt.title(
    f"Predicted: {prediction.item()}, Actual: {actual}"
)

plt.show()


print(
    "Predicted Digit:",
    prediction.item()
)

print(
    "Actual Digit:",
    actual
)