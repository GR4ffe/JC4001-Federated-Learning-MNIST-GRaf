"""The single lightweight CNN used by the centralized baseline and by every
federated experiment (the architecture is fixed by the assignment brief).

    Input:  1 x 28 x 28
    Conv1:  Conv2d(1, 16, kernel_size=5)  -> ReLU -> MaxPool2d(2)   # 28 -> 24 -> 12
    Conv2:  Conv2d(16, 32, kernel_size=5) -> ReLU -> MaxPool2d(2)   # 12 -> 8  -> 4
    Flatten: 32 * 4 * 4 = 512
    FC1:    Linear(512, 128) -> ReLU
    FC2:    Linear(128, 64)  -> ReLU
    FC3:    Linear(64, 10)                    # raw logits
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN(nn.Module):
    """Small convolutional network for MNIST (87,818 trainable parameters)."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=5)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5)
        self.fc1 = nn.Linear(32 * 4 * 4, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, 1, 28, 28]
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)   # [N, 16, 12, 12]
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)   # [N, 32, 4, 4]
        x = torch.flatten(x, 1)                      # [N, 512]
        x = F.relu(self.fc1(x))                      # [N, 128]
        x = F.relu(self.fc2(x))                      # [N, 64]
        return self.fc3(x)                           # [N, 10] logits


def count_parameters(model: nn.Module) -> int:
    """Number of trainable scalar parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def parameter_bytes(model: nn.Module, dtype_bytes: int = 4) -> int:
    """Size of one full copy of the model parameters in bytes (float32)."""
    return count_parameters(model) * dtype_bytes
