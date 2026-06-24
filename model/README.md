# Transformer (V3 — Tensor Parallel + Sequence Parallel)

Decoder-only transformer from chapters 1–2, extended with **Megatron-style
tensor parallelism** and optional **sequence parallelism**. Process groups
live in ``parallel_state.py`` (adapted from Megatron-LM).

## Layout

| File | What it contains |
| --- | --- |
| `parallel_state.py` | TP / DP process groups and rank helpers |
| `mappings.py` | Autograd-aware collectives (scatter, gather, reduce-scatter) |
| `tp_layers.py` | `ColumnParallelLinear`, `RowParallelLinear`, `SequenceParallelLayerNorm` |
| `config.py` | `TransformerConfig` (+ `tensor_model_parallel_size`, `sequence_parallel`) |
| `rotary_embedding.py` | RoPE (unchanged from chapter 2) |
| `attention.py` | TP-sharded Q/K/V projections + gather/scatter around attention when SP is on |
| `mlp.py` | Column-parallel fc1, row-parallel fc2 |
| `transformer_block.py` | Pre-norm block using the layers above |
| `transformer.py` | Full model; sequence shard after embedding when SP is enabled |
| `example.py` | Single-process forward sanity check |

## Architecture notes

- **Column parallel** splits the *output* dimension of linear layers across the
  TP group. **Row parallel** splits the *input* dimension and all-reduces (or
  reduce-scatters with SP) the output.
- **Sequence parallel** keeps activations as ``(batch, seq/tp, hidden)`` inside
  each block. Attention gathers the full sequence, computes, then
  reduce-scatters the output — a teaching-friendly version of Megatron's SP.
- **Data parallel** shards the batch across DP groups; gradients are manually
  averaged over the DP group after each step (no `DDP` wrapper).

See `../chapter3.md` for the math and rank layout.

## Install & run

```bash
pip install -r model/requirements.txt
python -m model.example
```
