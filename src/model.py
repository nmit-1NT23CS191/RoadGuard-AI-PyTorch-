"""Convolutional Neural Network (CNN) built from scratch using PyTorch nn.Module."""

from __future__ import annotations

import torch
import torch.nn as nn


class RoadDamageCNN(nn.Module):
    """Beginner-friendly 3-block CNN for 4-class road damage classification.

    Expected input shape: (batch_size, 3, 128, 128)
    Output shape        : (batch_size, num_classes) -> raw logits for CrossEntropyLoss
    """

    def __init__(self, num_classes: int = 4, dropout_rate: float = 0.5) -> None:
        super().__init__()

        # Block 1: (B, 3, 128, 128) -> Conv -> BN -> ReLU -> Pool -> (B, 16, 64, 64)
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Block 2: (B, 16, 64, 64) -> Conv -> BN -> ReLU -> Pool -> (B, 32, 32, 32)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Block 3: (B, 32, 32, 32) -> Conv -> BN -> ReLU -> Pool -> (B, 64, 16, 16)
        self.conv3 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Classifier head: (B, 64, 16, 16) -> Flatten -> (B, 16384) -> Linear -> Dropout -> Linear(4)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(in_features=64 * 16 * 16, out_features=128)
        self.relu_fc = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout_rate)
        self.fc_out = nn.Linear(in_features=128, out_features=num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Define the forward pass of tensors through the CNN."""
        # Convolutional feature extraction
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu3(self.bn3(self.conv3(x))))

        # Classification head
        x = self.flatten(x)
        x = self.dropout(self.relu_fc(self.fc1(x)))
        logits = self.fc_out(x)
        return logits


def trace_layer_shapes(model: RoadDamageCNN, input_shape: tuple[int, ...] = (1, 3, 128, 128)) -> None:
    """Pass a dummy tensor through each layer and print output tensor dimensions."""
    x = torch.randn(*input_shape)
    print(f"{'Input':<16} -> {tuple(x.shape)}")

    layers = [
        ("conv1", model.conv1),
        ("bn1", model.bn1),
        ("relu1", model.relu1),
        ("pool1", model.pool1),
        ("conv2", model.conv2),
        ("bn2", model.bn2),
        ("relu2", model.relu2),
        ("pool2", model.pool2),
        ("conv3", model.conv3),
        ("bn3", model.bn3),
        ("relu3", model.relu3),
        ("pool3", model.pool3),
        ("flatten", model.flatten),
        ("fc1", model.fc1),
        ("relu_fc", model.relu_fc),
        ("dropout", model.dropout),
        ("fc_out", model.fc_out),
    ]

    model.eval()
    with torch.no_grad():
        for name, layer in layers:
            x = layer(x)
            print(f"{name:<16} -> {tuple(x.shape)}")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters     : {total_params:,}")
    print(f"Trainable parameters : {trainable_params:,}")


if __name__ == "__main__":
    cnn = RoadDamageCNN(num_classes=4)
    trace_layer_shapes(cnn, input_shape=(4, 3, 128, 128))
