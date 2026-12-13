"""因子/收益预测的小型神经网络。

输入是当天横截面 rank 化后的量价/文本特征，输出一个标量分数；
训练目标是未来 N 日收益的横截面 rank。模型只用于研究排序，
不直接产生交易指令。
"""
from __future__ import annotations

import torch
from torch import nn


class FactorMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden: tuple[int, ...] = (64, 32),
        dropout: float = 0.2,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        last = input_dim
        for width in hidden:
            layers.extend([
                nn.Linear(last, width),
                nn.LayerNorm(width),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            last = width
        layers.append(nn.Linear(last, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


__all__ = ["FactorMLP"]
