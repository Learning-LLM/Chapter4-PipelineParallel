# Training (V3 — TP + DP + optional SP)

Same dataset and optimizer as chapters 1–2. The trainer uses **manual gradient
sync over the data-parallel group** instead of `DistributedDataParallel`, which
is incompatible with tensor-parallel parameter shards.

## Layout

| File | What it contains |
| --- | --- |
| `dataset.py` | `PackedTextDataset` — wikitext-2 packed into fixed-length chunks |
| `distributed.py` | Process-group setup, model-parallel init, `sync_gradients()` |
| `trainer.py` | AdamW training loop with DP sampler and TP-aware grad sync |
| `train.py` | CLI entry point |

## Constraints

- `world_size` must be divisible by `--tensor-model-parallel-size`.
- `d_model`, `num_heads`, and `d_ff` must be divisible by the TP size.
- `--sequence-parallel` requires `--tensor-model-parallel-size > 1`.
- `seq_len` must be divisible by the TP size when sequence parallel is on.

## Run locally (single process)

```bash
pip install -r requirements.txt
python -m train.train --num-steps 200 --batch-size 8 --seq-len 256
```

## Run on 1 node × 8 GPUs (TP=2, DP=4)

```bash
torchrun --standalone --nproc_per_node=8 -m train.train \
    --tensor-model-parallel-size 2 \
    --num-steps 1000 --batch-size 8 --seq-len 256
```

Per-rank batch size is `--batch-size`. **Global batch** =
`batch_size × data_parallel_size` (8 × 4 = 32 in the example above).

## Run with sequence parallelism

```bash
torchrun --standalone --nproc_per_node=8 -m train.train \
    --tensor-model-parallel-size 2 --sequence-parallel \
    --num-steps 1000 --batch-size 8 --seq-len 256
```

## Run on cw-dfw via cog

```bash
cog submit \
  --repo /Users/shanmugamr/learning/Chapter3-TensorParallel,SequenceParallel,Parallelstate \
  --cluster-name cw-dfw \
  --run-name transformer-v3-tp-sp \
  --command 'pip install -r requirements.txt && torchrun --standalone --nproc_per_node=8 -m train.train --tensor-model-parallel-size 2 --sequence-parallel --num-steps 1000 --batch-size 8 --seq-len 256' \
  --gpus 8 \
  --time 01:00:00 \
  --partition interactive
```

Checkpoints land in `./checkpoints/`. Only global rank 0 writes them.
