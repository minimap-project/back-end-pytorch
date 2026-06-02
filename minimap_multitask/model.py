"""
Arquitetura da rede, copiada VERBATIM de:
  minimap-signatures-trainer/src/minimap_multitask/model.py

Não altere os nomes das camadas. Eles precisam bater exatamente com as
chaves do model_state_dict salvo no best_model.pt, senão o load_state_dict falha.
"""
from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class MultiTaskMinimapCNN(nn.Module):
    def __init__(
        self,
        num_classes: dict[str, int],
        embedding_dim: int = 256,
        dropout: float = 0.3,
        in_channels: int = 1,
    ):
        super().__init__()

        self.target_names = list(num_classes.keys())
        self.head_key_by_target = {target: f"head__{target}" for target in self.target_names}

        self.backbone = nn.Sequential(
            ConvBlock(in_channels, 32),   # 128 -> 64
            ConvBlock(32, 64),            # 64 -> 32
            ConvBlock(64, 128),           # 32 -> 16
            ConvBlock(128, 256),          # 16 -> 8
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.embedding = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        self.heads = nn.ModuleDict(
            {
                self.head_key_by_target[target]: nn.Linear(embedding_dim, n_classes)
                for target, n_classes in num_classes.items()
            }
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.backbone(x)
        embedding = self.embedding(features)
        return {
            target: self.heads[self.head_key_by_target[target]](embedding)
            for target in self.target_names
        }
