"""Decoder-only transformer with RoPE, tensor parallelism, and sequence parallelism."""

from __future__ import annotations

import torch
import torch.nn as nn

from . import parallel_state as mpu
from .config import TransformerConfig
from .mappings import (
    gather_from_sequence_parallel_region,
    scatter_to_sequence_parallel_region,
)
from .rotary_embedding import RotaryEmbedding
from .tp_layers import ColumnParallelLinear, SequenceParallelLayerNorm
from .transformer_block import TransformerBlock


class Transformer(nn.Module):
    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config

        self.token_embedding = nn.Embedding(
            config.vocab_size, config.d_model, padding_idx=config.pad_token_id
        )
        self.rotary = RotaryEmbedding(
            d_head=config.d_head,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )
        self.embed_dropout = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=config.d_model,
                    num_heads=config.num_heads,
                    d_ff=config.d_ff,
                    dropout=config.dropout,
                )
                for _ in range(config.num_layers)
            ]
        )
        self.final_norm = SequenceParallelLayerNorm(config.d_model)
        self.lm_head = ColumnParallelLinear(
            config.d_model,
            config.vocab_size,
            bias=False,
            gather_output=True,
        )

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        mask = torch.full((seq_len, seq_len), float("-inf"), device=device)
        mask = torch.triu(mask, diagonal=1)
        return mask.unsqueeze(0).unsqueeze(0)

    def _maybe_shard_sequence(self, x: torch.Tensor) -> torch.Tensor:
        if self.config.sequence_parallel_enabled:
            # Replicated embedding output — split, do not sum across TP ranks.
            return scatter_to_sequence_parallel_region(x)
        return x

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, seq_len = input_ids.shape
        device = input_ids.device

        x = self.token_embedding(input_ids)
        x = self.embed_dropout(x)
        x = self._maybe_shard_sequence(x)

        cos, sin = self.rotary(seq_len)

        attn_mask = self._causal_mask(seq_len, device)
        if attention_mask is not None:
            key_padding = (1.0 - attention_mask.float()).unsqueeze(1).unsqueeze(2)
            key_padding = key_padding.masked_fill(key_padding.bool(), float("-inf"))
            attn_mask = attn_mask + key_padding

        for block in self.blocks:
            x = block(x, cos=cos, sin=sin, attn_mask=attn_mask)

        x = self.final_norm(x)
        if self.config.sequence_parallel_enabled:
            x = gather_from_sequence_parallel_region(x)
        logits = self.lm_head(x)
        return logits

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """Greedy / top-k sampling (single-process or TP rank 0 with gathered logits)."""
        self.eval()
        for _ in range(max_new_tokens):
            ids = input_ids[:, -self.config.max_seq_len :]
            logits = self.forward(ids)[:, -1, :] / max(temperature, 1e-8)
            if top_k is not None:
                v, _ = torch.topk(logits, k=top_k)
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat([input_ids, next_token], dim=1)
        return input_ids

    def num_parameters(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.token_embedding.weight.numel()
        return n

    def parameters_for_sequence_parallel_allreduce(self):
        """Replicated params (LayerNorm) need a TP all-reduce when SP is on."""
        for module in self.modules():
            if isinstance(module, SequenceParallelLayerNorm):
                for param in module.parameters():
                    if param.requires_grad:
                        yield param
