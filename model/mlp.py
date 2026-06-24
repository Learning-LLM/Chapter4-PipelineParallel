"""Tensor-parallel position-wise feed-forward network."""

import torch
import torch.nn as nn

from . import parallel_state as mpu
from .random import tensor_model_parallel_rng
from .tp_layers import ColumnParallelLinear, RowParallelLinear


class MLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.fc1 = ColumnParallelLinear(d_model, d_ff, bias=True)
        self.fc2 = RowParallelLinear(
            d_ff,
            d_model,
            bias=True,
            input_is_parallel=True,
            sequence_parallel=False,
        )
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.sequence_parallel = mpu.sequence_parallel_is_enabled()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        # fc1 output is the column-parallel (split ``d_ff``) hidden state: use the
        # tp-rank-offset RNG so the dropout mask over the full d_ff is i.i.d.
        with tensor_model_parallel_rng():
            x = self.dropout(x)
        x = self.fc2(x)
        # fc2 all-reduces -> its output is replicated across the TP group, so this
        # dropout stays on the default (TP-group-shared) RNG to keep it identical.
        x = self.dropout(x)
        return x
