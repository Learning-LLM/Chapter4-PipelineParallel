# Chapter 3 — Tensor Parallelism, Sequence Parallelism, and Parallel State

## Contents

- [What changed vs. chapter 2](#what-changed-vs-chapter-2)
- [Part 1 — Parallel state](#part-1--parallel-state)
- [Part 2 — Tensor parallelism](#part-2--tensor-parallelism)
- [Part 3 — Sequence parallelism](#part-3--sequence-parallelism)
  - [Why TP alone is not enough](#why-tp-alone-is-not-enough)
  - [The all-reduce decomposition (the trick)](#the-all-reduce-decomposition-the-trick)
  - [Communication flow (one transformer block, SP on)](#communication-flow-one-transformer-block-sp-on)
- [Part 4 — Training loop changes](#part-4--training-loop-changes)
- [Part 5 — Mixed precision (AMP) and loss scaling](#part-5--mixed-precision-amp-and-loss-scaling)
  - [Why mixed precision](#why-mixed-precision)
  - [What autocast actually does](#what-autocast-actually-does)
  - [Why loss scaling is needed](#why-loss-scaling-is-needed)
  - [The GradScaler step (order matters)](#the-gradscaler-step-order-matters)
  - [bf16 vs fp16: why bf16 skips the scaler](#bf16-vs-fp16-why-bf16-skips-the-scaler)
  - [Advantages and disadvantages](#advantages-and-disadvantages)
  - [Interaction with TP / SP](#interaction-with-tp--sp)
- [Part 6 — Gradient flow: writing your own backward passes and reductions](#part-6--gradient-flow-writing-your-own-backward-passes-and-reductions)
  - [A.1 How PyTorch autograd actually works](#a1-how-pytorch-autograd-actually-works)
  - [A.2 The forward/backward duality of communication ops](#a2-the-forwardbackward-duality-of-communication-ops)
  - [A.3 How gradient reduction for weights happens in this codebase](#a3-how-gradient-reduction-for-weights-happens-in-this-codebase)
- [Putting it together](#putting-it-together)

---

## What changed vs. chapter 2

| Area | Chapter 2 | Chapter 3 |
| --- | --- | --- |
| Parallelism | DDP only (replicate model, shard batch) | **TP** splits layers across GPUs; **DP** shards batch across TP replicas |
| [`model/parallel_state.py`](model/parallel_state.py) | — | new — TP/DP process groups (Megatron-style) |
| [`model/mappings.py`](model/mappings.py) | — | new — autograd collectives for TP/SP |
| [`model/tp_layers.py`](model/tp_layers.py) | — | new — [`ColumnParallelLinear`](model/tp_layers.py#L29-L88), [`RowParallelLinear`](model/tp_layers.py#L91-L160) |
| Linear layers | `nn.Linear` everywhere | column/row parallel matmuls |
| Activations | full `(B, S, D)` on every rank | optional `(B, S/tp, D)` with sequence parallel |
| Trainer | `DistributedDataParallel` wrapper | manual grad sync over **DP group** only |
| Sampler | `world_size` / `rank` | `data_parallel_world_size` / `data_parallel_rank` |

RoPE, dataset packing, and the pre-norm block structure are unchanged from chapter 2.

---

## Part 1 — Parallel state

Megatron-LM centralises process groups in `megatron/core/parallel_state.py`.
Our [`model/parallel_state.py`](model/parallel_state.py) is a **minimal subset** for this chapter.

### Rank layout (TP=2, 8 GPUs)

With `world_size = 8` and `tensor_model_parallel_size = 2`:

| Concept | Count | Meaning |
| --- | --- | --- |
| **TP groups** | 4 | `[0,1] [2,3] [4,5] [6,7]` — each pair is one full model |
| **TP ranks** | 2 | Position inside a TP group: which weight shard you hold (`0` or `1`) |
| **DP groups** | 2 | `[0,2,4,6]` and `[1,3,5,7]` — gradient-sync groups |
| **DP ranks** | 4 | Which batch shard you train on (`0 … 3`); used by `DistributedSampler` |

Every GPU sits in exactly one TP group and one DP group. Example:

| GPU | TP group | TP rank | DP group | DP rank |
| --- | --- | --- | --- | --- |
| 0 | [0,1] | 0 | [0,2,4,6] | 0 |
| 1 | [0,1] | 1 | [1,3,5,7] | 0 |
| 2 | [2,3] | 0 | [0,2,4,6] | 1 |
| 3 | [2,3] | 1 | [1,3,5,7] | 1 |

**TP group** — GPUs that split one model on the **same micro-batch**. GPUs 0
and 1 together are one full model; neither GPU alone is. TP collectives
(all-gather, reduce-scatter) run inside this group during forward/backward.

**TP rank** — Which slice of each layer you own (e.g. first vs second half of
a column-parallel weight). Your TP partner has the complementary slice.

**DP rank** — Which batch shard your TP group processes. There are four model
replicas (four TP groups), each trained on a different shard. Global batch =
`batch_size × 4`.

**DP group** — All GPUs that hold the **same TP rank index** across different
TP groups. GPU 0, 2, 4, 6 are all TP rank 0 (same weight slice, different
batches); after backward they **average gradients** so every replica stays in
sync for that slice. TP rank 1 GPUs `[1,3,5,7]` form the other DP group.

```
         TP pairs (same batch, split model)
         ─────────────────────────────────
DP rep 0:  [ GPU0  GPU1 ]  [ GPU2  GPU3 ]  [ GPU4  GPU5 ]  [ GPU6  GPU7 ]
              tp0  tp1       tp0  tp1       tp0  tp1       tp0  tp1

DP sync:   GPU0 ── GPU2 ── GPU4 ── GPU6   (all tp-rank-0, avg grads)
           GPU1 ── GPU3 ── GPU5 ── GPU7   (all tp-rank-1, avg grads)
```

Call once after `dist.init_process_group()`:

```python
from model.parallel_state import initialize_model_parallel

initialize_model_parallel(
    tensor_model_parallel_size=2,
    sequence_parallel=True,
)
```

Helpers like [`get_tensor_model_parallel_group()`](model/parallel_state.py#L125-L127) and [`get_data_parallel_rank()`](model/parallel_state.py#L153-L156)
mirror Megatron's API so you can map this chapter directly onto Megatron-LM
when you outgrow the teaching implementation. The groups themselves are built in
[`initialize_model_parallel()`](model/parallel_state.py#L36-L99).

---

## Part 2 — Tensor parallelism

### The idea

Data parallelism replicates the **entire** model. Tensor parallelism splits
**individual layers** so no single GPU holds the full weight matrix.

For `Y = XA + b`, Megatron uses two primitives (see [`model/tp_layers.py`](model/tp_layers.py)):

1. [**ColumnParallelLinear**](model/tp_layers.py#L29-L88) — split `A` along its output dimension (columns).
   Each rank computes `Y_i = X A_i`. Used for Q/K/V projections and the up-proj
   in the MLP. Each rank produces one part of the full result. Used when you have
   the full input. 
2. [**RowParallelLinear**](model/tp_layers.py#L91-L160) — split `A` along its input dimension (rows). Each rank
   computes a partial result; an **all-reduce** sums them into the full output.
   Used for the attention output projection and MLP down-proj. Row parallel linear
   is used when the input itself is split. 

Attention heads are split across TP ranks: with `H=8` and `tp=2`, each rank
owns `H/tp = 4` heads. That requires `num_heads % tp == 0` and
`d_model % tp == 0`.

### Communication pattern (forward)

Below, `tp=2` with two ranks in one TP group. Tensor shapes use `B` = batch,
`S` = sequence length, `D` = `d_model`, `F` = `d_ff`, `H` = num heads.

#### Primitives

| Layer | Weight on each rank | Input | Output (per rank) | Collective after matmul |
| --- | --- | --- | --- | --- |
| **ColumnParallel** | `A_i` — output dim split | full `X` `(B,S,D)` | `(B,S,D/tp)` or `(B,S,F/tp)` | none (each rank keeps its slice) |
| **RowParallel** | `A_i` — input dim split | parallel `X_i` `(B,S,D/tp)` | partial `(B,S,D)` | **all-reduce** (sum partials) |

Column parallel = "split the output columns, everyone sees the same input."
Row parallel = "split the input columns, each rank emits a partial output;
**all-reduce** adds those partials into the full `(B,S,D)` vector."

#### Attention block (TP 2)

```
  input x                          Q/K/V proj (ColumnParallel)
  (B, S, D)  ── replicated ──►   local matmul on each rank
  on both ranks                    no gather
       │                           │
       │                    ┌──────┴──────┬──────────────┐
       │                    ▼             ▼              ▼
       │                 Q rank0       K rank0        V rank0     (B,S,D/2)
       │                 Q rank1       K rank1        V rank1
       │                    │             │              │
       │                    └──────┬──────┴──────────────┘
       │                           ▼
       │              reshape → (B, H/2, S, d_head) per rank
       │                           │
       │                           ▼
       │              RoPE + softmax + matmul(V)   ← no comm (local heads)
       │                           │
       │                           ▼
       │              merged context (B, S, D/2) per rank
       │                           │
       │                           ▼
       │              out_proj (RowParallel, input_is_parallel=True)
       │              partial output (B, S, D) on each rank
       │                           │
       │                           ▼
       │              ★ ALL-REDUCE across TP group ★
       │                           │
       └──────────────────►  output (B, S, D)  ← full hidden state again
```


Step by step ([`model/attention.py`](model/attention.py#L61-L89), sequence parallel **off**):

1. **Input** `(B,S,D)` — identical on both TP ranks (replicated activation).
2. **Q/K/V** — [`ColumnParallelLinear`](model/tp_layers.py#L29-L88): each rank → `(B,S,D/2)`. No all-gather;
   each rank owns half the heads.
3. **Attention math** — purely local on `(B, H/2, S, d_head)`.
4. **out_proj** — [`RowParallelLinear`](model/tp_layers.py#L91-L160): input `(B,S,D/2)`, weight shard
   `(D, D/2)` → partial `(B,S,D)` on each rank.
5. **All-reduce** — sum partials across the TP group → full `(B,S,D)` on every
   rank. Bias is added after the all-reduce.

#### MLP block

```
  input (B, S, D)  ── replicated on both ranks
         │
         ▼
  fc1 (ColumnParallel)  →  (B, S, F/2) per rank     no collective
         │
         ▼
  GELU + dropout          →  local
         │
         ▼
  fc2 (RowParallel)       →  partial (B, S, D)        
         │
         ▼
  ★ ALL-REDUCE across TP group★
         │
         ▼  
  output (B, S, D)        full hidden state on both ranks
```

Same pattern as attention ([`model/mlp.py`](model/mlp.py)): column split on the up-proj,
row split + **all-reduce** on the down-proj.

#### When sequence parallel is on

With SP enabled, activations between sublayers stay `(B, S/tp, D)` and row-parallel
layers use [**reduce-scatter**](model/mappings.py#L253-L257) instead of [**all-reduce**](model/mappings.py#L212-L216). See
[Part 3 — Sequence parallelism](#part-3--sequence-parallelism) for the full
communication flow, memory accounting, and the reduce-scatter / all-gather
decomposition of all-reduce.

The collectives are implemented as [`torch.autograd.Function` wrappers](model/mappings.py#L110-L202) in
[`model/mappings.py`](model/mappings.py), adapted from `megatron/core/tensor_parallel/mappings.py`.
Backward passes invoke the **transpose** collective automatically (e.g. the
all-reduce in forward becomes a split in backward).

---

## Part 3 — Sequence parallelism

### Why TP alone is not enough

Tensor parallelism splits **weights**, but without sequence parallelism it still
keeps **full-sequence activations** on every TP rank at several points:

1. **Column-parallel inputs** — each rank holds the full `(B, S, D)` tensor
   before Q/K/V and MLP fc1 (the [`copy_to_tensor_model_parallel_region`](model/mappings.py#L205-L209) path
   replicates `X` on forward).
2. **Row-parallel outputs** — after attention `out_proj` and MLP fc2, an
   **all-reduce** produces the full `(B, S, D)` residual on **every** rank.

For long contexts, activation memory — LayerNorm I/O, dropout buffers, residual
stream between sublayers — dominates. These operations can be paralleized across  
SP, since they only require all the hidden dimensions of their token. They dont 
require other tokens in the prompt. Sequence parallelism shards the
**sequence dimension** across the same TP group, so those tensors become
`(B, S/tp, D)` for most of the block.

Weights are unchanged; only activations (and their gradients) are split.

### What gets smaller (memory)

Rough per-rank activation size inside a block (`tp=2`, `bytes ≈ 2` for bf16):

| Tensor | TP only | TP + SP |
| --- | --- | --- |
| Hidden state between sublayers | `B · S · D` | `B · (S/tp) · D` |
| LayerNorm input/output | `B · S · D` | `B · (S/tp) · D` |
| After row-parallel layer | `B · S · D` (all-reduce) | `B · (S/tp) · D` (reduce-scatter) |

Across `L` layers, the residual stream alone saves about `(tp − 1) / tp` of
sequence-shaped activation memory between attention and MLP. Attention still
needs a temporary full `(B, S, D)` gather, but that buffer is short-lived
compared to carrying full sequence through every LayerNorm and column-parallel
input across the whole model.

### The all-reduce decomposition (the "trick")

An **all-reduce** on `N` elements can be decomposed as:

```
all-reduce(x)  =  all-gather( reduce-scatter(x) )
```

| Step | What each rank holds | Data moved (order of magnitude) |
| --- | --- | --- |
| **reduce-scatter** | `N/tp` elements (one slice, correctly summed) | `(tp−1)/tp · N` |
| **all-gather** | `N` elements (full tensor restored) | `(tp−1)/tp · N` |

So all-reduce is two phases of roughly equal communication volume. Megatron's
sequence-parallel insight: **after a row-parallel layer, the next ops only need
a part of the sequence** (LayerNorm, next column-parallel input). Stop after
reduce-scatter — skip the all-gather half.

```
TP-only row-parallel output:
  partial matmul  →  ALL-REDUCE  →  full (B,S,D) on every rank
                     (= RS + AG, both done)

TP + SP row-parallel output:
  partial matmul  →  REDUCE-SCATTER  →  (B,S/tp,D) on each rank
                     (RS only — AG dropped)
```

Same partial sums are combined; you simply **never materialise** the full
`(B,S,D)` activation on every rank. Communication bytes in that step are
comparable to the reduce-scatter phase of all-reduce — you trade a full
activation tensor for a shard-sized one, not extra bandwidth.

Production Megatron also **overlaps** these collectives with matmul/comm from
adjacent layers (and backward with forward). This chapter does not implement
overlap scheduling, but the decomposition is why SP does not inherently add a
full extra all-to-all on top of TP.

### What production grade overlap actually does (forward pass)

In this chapter the column-parallel forward is **sequential**: first all-gather
the full `(B, S, D)` input across the TP group, *then* run the GEMM.

```
naive:  [─── all-gather S ───][──────── GEMM ────────]   (GPU idle during AG)
```

Production Megatron (via Transformer Engine "userbuffers", enabled with
`--tp-comm-overlap`) makes the all-gather and the GEMM **go hand in hand**. The
sequence is split into chunks; while chunk *k* is being multiplied, chunk *k+1*
is already being gathered over the network:

```
overlapped:
  gather chunk0
        gather chunk1 │ GEMM chunk0
              gather chunk2 │ GEMM chunk1
                    ...     │ GEMM chunk2
                            │ GEMM chunk(last)
```

The communication is hidden behind compute, so the wall-clock cost collapses
toward `max(all-gather, GEMM)` instead of their sum. The row-parallel side does
the mirror image: the GEMM is pipelined with the **reduce-scatter** of its
output chunks. None of this changes the bytes moved or the math — it only hides
the latency.

Even without userbuffers, the **backward** pass overlaps in a lighter way:
Megatron launches the collective with `async_op=True`, runs an independent
matmul (e.g. compute `grad_input` while the input all-gather is in flight), then
`wait()`s only when the result is needed — relying on
`CUDA_DEVICE_MAX_CONNECTIONS=1` so the collective kernel is queued before the
compute it overlaps.

### Communication flow (one transformer block, SP on)

Legend: `[local]` = no collective · `G` = gather sequence · `RS` = reduce-scatter

```
ENTER BLOCK ─────────────────────────────────────────────── (B, S/tp, D)
     │
     ▼
  norm1 [local]
     │
     ▼
  ┌─ ATTENTION ─────────────────────────────────────────────
  │  G  gather sequence ──────────────────────────► (B, S, D)
  │      │
  │      ▼
  │  Q/K/V ColumnParallel [local matmul] ────────► (B, S, D/tp) each
  │      │
  │      ▼
  │  softmax + matmul(V) [local on H/tp heads]
  │      │
  │      ▼
  │  out_proj RowParallel [local matmul] ────────► partial (B, S, D)
  │      │
  │      ▼
  │  RS reduce-scatter ──────────────────────────► (B, S/tp, D)
  └────────────────────────────────────────────────────────
     │
     ▼
  residual add [local]  (shard + shard)
     │
     ▼
  norm2 [local]
     │
     ▼
  ┌─ MLP ─────────────────────────────────────────────────
  │  fc1 ColumnParallel [local on shard] ────────► (B, S/tp, F/tp i.e(D*4)/tp)
  │      │
  │      ▼
  │  GELU + dropout [local]
  │      │
  │      ▼
  │  fc2 RowParallel [local matmul] ─────────────► partial (B, S/tp, D)*
  │      │
  │      ▼
  │  RS reduce-scatter ──────────────────────────► (B, S/tp, D)
  └────────────────────────────────────────────────────────
     │
     ▼
EXIT BLOCK ──────────────────────────────────────────────── (B, S/tp, D)

* fc2 input is already sequence-sharded; row-parallel sums TP partials along
  the feature axis, then RS re-shards along sequence.
```

**Where communication happens (summary):**

| Step | Collective | Shape in / out |
| --- | --- | --- |
| Block input | — | `(B, S/tp, D)` |
| Before attention | **gather** | `(B, S/tp, D)` → `(B, S, D)` |
| Q/K/V, softmax | — | local |
| After `out_proj` | **reduce-scatter** | partial `(B,S,D)` → `(B, S/tp, D)` |
| MLP fc1, GELU | — | local on shard |
| After fc2 | **reduce-scatter** | partial → `(B, S/tp, D)` |

Compared to TP-only, SP adds **two gathers** and **two reduce-scatters** per
block (attention + MLP), but removes the need to **store** full `(B,S,D)`
activations between every sublayer.

### Full-model flow

From [`model/transformer.py`](model/transformer.py#L75-L102) — one forward pass, SP enabled, `tp=2`:

```
input_ids (B, S)
     │
     ▼
embedding [local] ──────────────────────────────── (B, S, D)  replicated
     │
     ▼
scatter ────────────────────────────────────────── (B, S/tp, D)  ◄── SP starts
     │
     ▼
┌─ repeat L × transformer block (diagram above) ─── (B, S/tp, D)
│
     ▼
final_norm [local] ─────────────────────────────── (B, S/tp, D)
     │
     ▼
gather ─────────────────────────────────────────── (B, S, D)  (for loss / LM head)
     │
     ▼
lm_head ColumnParallel + gather_output ─────────── (B, S, vocab)
```

1. **Embedding** — full `(B, S, D)` on each rank (replicated weights).
2. **Scatter** — split sequence across TP group; no sum (each rank had identical
   embedding output).
3. **Blocks** — carry `(B, S/tp, D)`; collectives only at attention/MLP
   boundaries as in the diagram above.
4. **Final norm** — on the shard.
5. **Gather** — restore full sequence before the LM head (loss needs all tokens).
6. **LM head** — column-parallel vocab with `gather_output=True`.

### TP-only vs TP+SP (collectives per block)

| Location | TP only | TP + SP |
| --- | --- | --- |
| Column-parallel input | full `(B,S,D)` replicated | `(B,S/tp,D)` shard (no replicate) |
| Before attention | — | **gather** → `(B,S,D)` |
| After `out_proj` | **all-reduce** → `(B,S,D)` | **reduce-scatter** → `(B,S/tp,D)` |
| After MLP fc2 | **all-reduce** → `(B,S,D)` | **reduce-scatter** → `(B,S/tp,D)` |

### LayerNorm gradient note

LayerNorm weights are **replicated** on every TP rank, but each rank normalises
only its `S/tp` tokens. Weight gradients are partial sums; [`sync_gradients()`](train/distributed.py#L94-L117) in
[`train/distributed.py`](train/distributed.py) **sums** them across the TP group after backward.

### Requirements

- `seq_len % tp == 0`
- `--sequence-parallel` requires `--tensor-model-parallel-size > 1`

---

## Part 4 — Training loop changes

**Do not wrap a TP model in `DistributedDataParallel`.** DDP assumes every
rank owns a full copy of every parameter. With TP, each rank owns a **shard**.

Instead (Megatron's approach, simplified):

1. `DistributedSampler` uses **DP rank / world size**, not global rank.
2. After `loss.backward()`, call [`sync_gradients(model)`](train/distributed.py#L94-L117):
   - **Average** every parameter gradient across the DP group.
   - If sequence parallel is on, **sum** [LayerNorm gradients](model/transformer.py#L140-L146) across the TP group.

TP layers already inserted the correct TP collectives during backward; the
trainer only handles cross-replica batch sharding (DP) and replicated-weight
corrections (SP LayerNorm).

---

## Part 5 — Mixed precision (AMP) and loss scaling

The trainer runs the forward pass under `torch.amp.autocast` and (for fp16)
wraps the backward/step in a `torch.amp.GradScaler`:

```128:178:Chapter3-TensorParallel,SequenceParallel,Parallelstate/train/trainer.py
    amp_enabled = args.use_amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp_enabled and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled and amp_dtype == torch.float16)
```

This section explains what each piece does and why.

### Why mixed precision

Default training keeps everything in fp32 (4 bytes, ~7 decimal digits of
precision). On modern GPUs that wastes most of the available throughput:
Tensor Cores run matmuls **much** faster in 16-bit, and 16-bit activations halve
memory traffic and footprint.

**Mixed** precision means: do the heavy, error-tolerant math (matmuls,
convolutions) in 16-bit, but keep the precision-sensitive parts (the master
weights, the optimizer state, reductions like LayerNorm/softmax accumulation) in
fp32. You get most of the speed/memory win of 16-bit without the accuracy loss
of training fully in 16-bit.

| | fp32 | fp16 | bf16 |
| --- | --- | --- | --- |
| Bytes | 4 | 2 | 2 |
| Mantissa bits (precision) | 23 | 10 | 7 |
| Exponent bits (range) | 8 | 5 | 8 |
| Max value | ~3.4e38 | ~65504 | ~3.4e38 |
| Needs loss scaling? | n/a | **yes** | no |

The key takeaway: fp16 has the **same precision class** as bf16 but a **much
smaller range** (max ~65504, and tiny numbers underflow to zero quickly). bf16
keeps fp32's exponent, so it has the same range but coarser precision.

### What autocast actually does

`torch.amp.autocast` is a context manager that, for ops inside it, automatically
picks a dtype per operation:

- **Runs in 16-bit**: matmuls, linear layers, attention `Q·Kᵀ`, conv — anything
  that benefits from Tensor Cores and tolerates lower precision.
- **Stays in fp32**: reductions and numerically sensitive ops — softmax,
  LayerNorm, `cross_entropy`, `sum`/`mean` over large axes — because summing many
  small numbers in 16-bit loses accuracy.

Note that autocast only changes the dtype of the **forward** math. The model's
parameters stay in fp32 (these are the "master weights"); autocast casts the
inputs to each op on the fly. That is why we never call `model.half()`.

```python
with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
    logits = model(input_ids)                 # matmuls in 16-bit
    loss = F.cross_entropy(...)               # autocast keeps this in fp32
```

### Why loss scaling is needed

This problem is **specific to fp16**. In fp16 the smallest normal positive number
is ~6e-5. During backprop, gradients are often much smaller than the activations
that produced them — many legitimate gradient values fall **below** fp16's
minimum and round to **zero** (underflow). Those zeros mean some weights simply
stop learning.

The fix is a scaling trick based on the chain rule being linear:

```
scaled_loss = loss × S            (S is a large constant, e.g. 2^16)
grad(scaled_loss) = S × grad(loss)   ← every gradient shifted up, away from 0
```

So we:

1. Multiply the loss by a large factor `S` **before** backward.
2. Backprop — now the gradients are `S ×` bigger and land inside fp16's
   representable range instead of underflowing.
3. **Unscale** (divide by `S`) before the optimizer updates weights, so the
   actual step size is unaffected.

`GradScaler` also makes `S` **dynamic**: if a step produces `inf`/`nan`
(it scaled too aggressively and overflowed), it **skips** that optimizer step and
**halves** `S`; after many clean steps it **doubles** `S` to keep gradients as
high-resolution as possible. This automatic search is why you rarely tune `S` by
hand.

### The GradScaler step (order matters)

```167:178:Chapter3-TensorParallel,SequenceParallel,Parallelstate/train/trainer.py
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                sync_gradients(model)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                sync_gradients(model)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
```

| Call | What it does | Why here |
| --- | --- | --- |
| `scaler.scale(loss).backward()` | multiply loss by `S`, then backprop | gradients computed `S ×` larger, avoiding underflow (Happens in fp16) |
| `scaler.unscale_(optimizer)` | divide existing grads by `S` | **must** unscale before grad clipping / DP averaging, otherwise the clip norm and the averaged values are off by `S` (Back to fp32) |
| `sync_gradients(model)` | DP-average (and SP LayerNorm-sum) grads | operates on the **true** (unscaled) gradients |
| `clip_grad_norm_` | clip on real gradient magnitudes | needs unscaled grads to compute a meaningful norm |
| `scaler.step(optimizer)` | step **only if** no `inf`/`nan` | dynamic scaler skips bad steps |
| `scaler.update()` | adjust `S` for next iteration | grow/shrink the scale factor |

The ordering — **unscale → sync → clip → step** — is the part people get wrong.
Clipping or averaging *scaled* gradients silently corrupts both.

### bf16 vs fp16: why bf16 skips the scaler

The scaler is constructed as `enabled=amp_enabled and amp_dtype == torch.float16`.
On hardware that supports bf16, the trainer prefers bf16 **and disables the
scaler entirely**, because:

- bf16 has the **same exponent range as fp32**, so gradients don't underflow —
  there is nothing to rescue, and no `inf`/`nan` from range overflow to guard
  against.
- That makes bf16 strictly simpler: no skipped steps, no scale-factor warmup, no
  unscale bookkeeping.

The price is bf16's 7 mantissa bits (vs fp16's 10) — coarser precision per value
— but in practice the master fp32 weights and fp32 reductions absorb that, and
bf16 has become the default for large-model training.

### Advantages and disadvantages

**Advantages**
- **Speed**: 16-bit matmuls on Tensor Cores are often 2–8× faster than fp32.
- **Memory**: activations and (optionally) grads are half the size, leaving room
  for bigger batches / longer sequences — directly complementary to the TP/SP
  memory savings in this chapter.
- **Bandwidth**: half the bytes moved per activation/gradient.
- **Accuracy preserved**: fp32 master weights + fp32 reductions keep convergence
  close to full-precision training.

**Disadvantages / costs**
- **fp16 needs loss scaling** and can still produce skipped steps early in
  training while the scaler calibrates `S`.
- **Numerical edge cases**: ops left in 16-bit that *should* be fp32 (custom
  kernels, manual reductions) can silently degrade accuracy.
- **Reduced precision** can hurt very sensitive models or tiny learning-rate
  regimes; debugging `nan`s is harder.
- **Complexity**: the scale/unscale/skip dance adds moving parts (mostly hidden
  by `GradScaler`, but real when you write custom training logic).

### Interaction with TP / SP

Mixed precision is orthogonal to the parallelism in this chapter, but two details
matter:

1. **Unscale before `sync_gradients`.** DP averaging and SP LayerNorm-summing
   must run on *unscaled* gradients; otherwise every cross-rank reduction carries
   the `S` factor and the result is wrong. The trainer already orders it this way.
2. **TP collectives run in the autocast dtype.** All-reduce / reduce-scatter on
   activations happen in 16-bit (less comm volume), while gradient reductions in
   `sync_gradients` operate on the fp32-backed `.grad` tensors. This keeps
   communication cheap without sacrificing the precision of the weight update.

---

## Part 6 — Gradient flow: writing your own backward passes and reductions


### A.1 How PyTorch autograd actually works

Every differentiable op in PyTorch is a node with two halves:

- **forward**: takes inputs, produces outputs, and stashes anything it will need
  later in `ctx`.
- **backward**: receives `grad_output` (the gradient of the final loss `L` with
  respect to this op's *output*) and must return the gradient of `L` with
  respect to **each of the op's inputs**, in the same order.

That second sentence is the entire contract. For a custom op you write a
[`torch.autograd.Function`](model/mappings.py#L110-L118):

```python
class MyOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, flag):     # 3 inputs after ctx
        ctx.flag = flag               # stash non-tensor info for backward
        return do_something(a, b)

    @staticmethod
    def backward(ctx, grad_output):
        # must return exactly 3 values: dL/da, dL/db, dL/dflag
        return grad_a, grad_b, None   # None where an input needs no gradient
```

Key rules, all of which you can see in `mappings.py`:

| Rule | Why | Where |
| --- | --- | --- |
| Call `MyOp.apply(...)`, never `MyOp.forward(...)` | `.apply` runs forward **and** registers the node in the autograd graph so `backward` is invoked later | [`scatter_to_sequence_parallel_region`](model/mappings.py#L233-L237) |
| Return one gradient per forward input, same order | autograd matches them positionally | every `backward` in the file |
| Return `None` for non-tensor / non-differentiable inputs (a `group`, an `int`, a `bool`) | there is no gradient w.r.t. a process group | [`_CopyToModelParallelRegion.backward`](model/mappings.py#L116-L118) returns `..., None` |
| The op only returns grads for **its own inputs** | weight/bias grads come from the `F.linear` node next door, computed automatically | see A.5 |

The chain rule is what stitches the nodes together: autograd walks the graph in
reverse, handing each node's `backward` the `grad_output` produced by the node
downstream of it. You only ever write the *local* derivative; PyTorch composes
them.

### A.2 The forward/backward duality of communication ops

A communication collective is just a (linear) function of its inputs, so its
backward is the **transpose/adjoint** of that function. Four tiny scalar
examples give you all the cases you will ever need.

**Case 1 — addition / all-reduce → backward is identity (pass-through).**
An all-reduce computes a sum across ranks, `y = x_0 + x_1`

```
FORWARD PASS

         GPU HAS      OP         GPU OUTPUT
                  _ _ _ _ _
GPU 0 :   x_0    |         |    y1 =   x_0 + x_1
                 | ALL     |
                 |         | 
GPU 1 :   x_1    | REDUCE  |    y2 =   x_0 + x_1 
                 |_ _ _ _ _|

NOTE : y1 = y2 (all reduce)

BACKWARD PASS

         GPU HAS     GPU NEEDS         OP 
                                     _ _ _ _ _
GPU 0 :  dL/dy1       dL/dx_0       |         |
                                    |IDENTITY |
                                    |         | 
                                    |         |
GPU 1 :  dL/dy2       dL/dx_1       |_ _ _ _ _| 

NOTE : dL/dy1 = dL/dy2 since y1 = y2 . So dL/dx_0 = dL/dy * dy/dx_0 = dL/dy . Same for dL/dx_1
                   
```

Each input gets `dL/dy` unchanged. Across ranks every rank already holds the
same `dL/dy`, so the backward is a **no-op pass-through**. That is exactly
[`_ReduceFromModelParallelRegion.backward`](model/mappings.py#L126-L128):
`return grad_output, None`.

**Case 2 — replication / copy → backward is all-reduce (sum).**
The mirror image. The forward *copies* one value to many consumers: the same `x`
is replicated to every rank, so `y1 = x` and `y2 = x`.

```
FORWARD PASS

         GPU HAS      OP         GPU OUTPUT
                  _ _ _ _ _
GPU 0 :    x     |         |    y1 =   x
                 | COPY /  |
                 |         | 
GPU 1 :    x     | IDENTITY|    y2 =   x
                 |_ _ _ _ _|

NOTE : x is replicated, each rank just passes it through

BACKWARD PASS

         GPU HAS     GPU NEEDS         OP 
                                     _ _ _ _ _
GPU 0 :  dL/dy1       dL/dx        |         |
                                   |  ALL    |
                                   |         | 
                                   | REDUCE  |
GPU 1 :  dL/dy2       dL/dx        |_ _ _ _ _| 

NOTE : x feeds y1 AND y2, so dL/dx = dL/dy1·∂y1/∂x + dL/dy2·∂y2/∂x = dL/dy1 + dL/dy2
       Each rank holds one partial, summing them across ranks = all-reduce. This
       is similar to data parallel

```

A value used in `n` places sums `n` gradients. When `x` is **replicated across
`n` ranks** and each rank produces its own partial gradient, reconstructing
`dL/dx` means **summing those partials = all-reduce**. That is
[`_CopyToModelParallelRegion.backward`](model/mappings.py#L116-L118):
`return _reduce(grad_output, ...), None`.

So Cases 1 and 2 are duals: **identity ↔ all-reduce**. `f` (copy, identity
forward) sits at the entry of a column-parallel region; `g` (all-reduce forward)
sits at its exit. Their backwards are each other.

**Case 3 — scatter / split → backward is all-gather.**
The forward *selects* disjoint pieces: a full vector `[x1, x2]` is split so rank
0 keeps `x1` and rank 1 keeps `x2`. Each output element came from exactly one
input element, so the gradient flows straight back to that slot.

```
FORWARD PASS

         GPU HAS         OP         GPU OUTPUT
                     _ _ _ _ _
GPU 0 : [x1, x2]    |         |    y1 =   x1
                    | SCATTER |
                    |   /     | 
GPU 1 : [x1, x2]    | SPLIT   |    y2 =   x2
                    |_ _ _ _ _|

NOTE : full vector split into disjoint shards, one per rank

BACKWARD PASS

         GPU HAS     GPU NEEDS            OP 
                                       _ _ _ _ _
GPU 0 :  dL/dy1    [dL/dx1, dL/dx2]   |         |
                                      |  ALL    |
                                      |         | 
                                      | GATHER  |
GPU 1 :  dL/dy2    [dL/dx1, dL/dx2]   |_ _ _ _ _| 

NOTE : y1=x1 and y2=x2 are disjoint, so dL/dx1=dL/dy1, dL/dx2=dL/dy2
       Concatenating the per-rank pieces in rank order = all-gather (no sum)

```

Concatenating disjoint per-rank gradients in rank order **is** an all-gather —
no summation, because the positions don't overlap. That is
[`_ScatterToSequenceParallelRegion.backward`](model/mappings.py#L159-L164)
(and the TP variant [`_ScatterToModelParallelRegion`](model/mappings.py#L131-L139)).

**Case 4 — gather → backward is scatter *or* reduce-scatter.**
The forward concatenates shards into the full tensor.

```
FORWARD PASS

         GPU HAS         OP         GPU OUTPUT
                     _ _ _ _ _
GPU 0 :    x1       |         |    y1 = [x1, x2]
                    |  ALL    |
                    |         | 
GPU 1 :    x2       | GATHER  |    y2 = [x1, x2]
                    |_ _ _ _ _|

NOTE : disjoint shards concatenated into the full tensor on every rank

BACKWARD PASS CASE A : no shared TP consumer → SCATTER

         GPU HAS                             GPU NEEDS         OP 
                                                           _ _ _ _ _
GPU 0 : [dL/dy1] = [dL/dx1, dL/dx2]           dL/dx1      |         |
                                                          | SCATTER |
                                                          |   /     | 
GPU 1 : [dL/dy2] = [dL/dx1, dL/dx2]           dL/dx2      | SPLIT   |
                                                          |_ _ _ _ _| 

NOTE : each rank's grad already correct, just hand back its own slice

BACKWARD PASS CASE B : gathered tensor fed a TP region → REDUCE-SCATTER
NOTE : This assumes that the output produced after the gather is used in TP operation
like column parallel etc, where the gradients coming back are based on differnt 
shards of data i.e (partial gradients) so required a reduce scatter

         GPU HAS                             GPU NEEDS         OP 
                                                           _ _ _ _ _
GPU 0 : [dL/dy1] = [dL/dx1, dL/dx2]           dL/dx1      |         |
                                                          | REDUCE  |
                                                          |         | 
GPU 1 : [dL/dy2] = [dL/dx1, dL/dx2]           dL/dx2      | SCATTER |
                                                          |_ _ _ _ _| 

NOTE : every rank produced a partial grad over the WHOLE tensor (Case 2 pattern),
       so sum across ranks THEN re-shard = reduce-scatter

```

The backward must hand each rank the slice of `grad_output` that belongs to it —
a **split/scatter**. *Unless* the gathered tensor was then consumed in a way that
makes every rank produce a partial gradient over the **whole** tensor, in which
case those partials must be summed first — **reduce, then scatter =
reduce-scatter**. This is the one case that isn't a fixed pair; A.3 explains
exactly when each applies.

Why is the backward of a gather sometimes a plain scatter and sometimes a
reduce-scatter? It hinges on whether the gathered tensor feeds a **tensor-parallel
region** where the same logical tensor is used by every rank.

Concretely, in sequence parallelism the input to attention/MLP is
sequence-sharded — each rank holds `(B, S/n, H)`. Before the TP matmuls we
**all-gather** along the sequence to reconstruct the full `(B, S, H)` so every
rank can compute against its weight shard. Now think about the backward:

- Every rank ran `F.linear(full_x, weight_shard)`, so every rank produces a
  partial `dL/d(full_x)` over the **entire** sequence (the Case-2 "replicated
  input" pattern — `full_x` was effectively used by all ranks).
- The true gradient for `full_x` is the **sum** of those partials across the TP
  group. And the original tensor we need to return to is **sharded**.
- Sum across ranks **and** re-shard in one collective = **reduce-scatter**.

If instead the gathered tensor were used independently per rank (no shared
TP consumer producing partials), each rank's incoming gradient is already
correct and we just need to hand back the local slice = **plain scatter**.
Another way of saying this is A plain split is only correct when all the 
per-rank copies of the gathered tensor receive the same gradient. In that 
case summing would just multiply by n (wrong), so you skip the sum and only 
take your shard.

That branch is selected by the `tensor_parallel_output_grad` flag, which the
caller sets based on what happens to the gathered tensor downstream.

Now this function reads cleanly:

```167:186:Chapter3-TensorParallel,SequenceParallel,Parallelstate/model/mappings.py
class _GatherFromSequenceParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, group, tensor_parallel_output_grad: bool):
        ctx.group = group
        ctx.tensor_parallel_output_grad = tensor_parallel_output_grad
        return _from_seq_first(
            _gather_along_first_dim(_to_seq_first(input_), group)
        )

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.tensor_parallel_output_grad:
            scattered = _from_seq_first(
                _reduce_scatter_along_first_dim(_to_seq_first(grad_output), ctx.group)
            )
        else:
            scattered = _from_seq_first(
                _split_along_first_dim(_to_seq_first(grad_output), ctx.group)
            )
        return scattered, None, None
```

- **forward**: all-gather a sequence shard `(B, S/n, H)` → full `(B, S, H)`. The
  `_to_seq_first` / `_from_seq_first` transposes exist only because the NCCL
  collective operates on dim 0; the gather itself is the point.
- **backward, `tensor_parallel_output_grad=True`**: the gathered tensor fed a TP
  region, so each rank holds a partial gradient over the full sequence →
  **reduce-scatter** (sum across TP, then re-shard). This is the common path
  when SP wraps the attention/MLP entry.
- **backward, `tensor_parallel_output_grad=False`**: no shared TP consumer, so
  just **split** the gradient back to shards.
- **three return values** (`scattered, None, None`): forward took three inputs
  (`input_`, `group`, `tensor_parallel_output_grad`); only the first is a tensor
  needing a gradient.

Its exact dual is [`_ReduceScatterToSequenceParallelRegion`](model/mappings.py#L189-L202):
forward reduce-scatters (the `g`-style exit of a row-parallel layer under SP),
backward all-gathers. Same duality table, read bottom-up.

Summary table — memorise the left column, derive the rest:

| Forward op | Backward op | Reason |
| --- | --- | --- |
| identity / copy (`f`) | all-reduce | replicated input → sum partials |
| all-reduce (`g`) | identity | sum → pass-through |
| scatter / split | all-gather | disjoint selection → reassemble (no sum) |
| all-gather | scatter **or** reduce-scatter | depends on downstream use (A.3) |
| reduce-scatter | all-gather | dual of gather-with-summed-grad |

The governing principle in one line: **whenever the forward duplicates data, the
backward sums (reduce); whenever the forward selects disjoint data, the backward
reassembles (gather) with no sum.**


### A.3 How gradient reduction for weights happens in this codebase

Two distinct reductions run after `loss.backward()`, on two different axes. Both
live in [`sync_gradients`](train/distributed.py#L94-L117):

```106:117:Chapter3-TensorParallel,SequenceParallel,Parallelstate/train/distributed.py
    for param in model.parameters():
        if param.grad is None:
            continue
        dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, group=dp_group)
        param.grad.div_(dp_size)

    if mpu.sequence_parallel_is_enabled():
        tp_group = mpu.get_tensor_model_parallel_group()
        for param in model.parameters_for_sequence_parallel_allreduce():
            if param.grad is None:
                continue
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, group=tp_group)
```

**1. Data-parallel all-reduce over the DP group — every parameter.** Within a DP
group, corresponding ranks hold the **same** weights (whether replicated *or* the
same TP shard) but trained on **different** data, so their gradients must be
averaged. This applies to *all* params, including TP-sharded ones: rank 0 and
rank 2 both own shard `A_0`, so `A_0`'s grad is averaged across them. (Note this
is the **DP** axis — sharded weights are *not* summed over the **TP** axis,
because there each rank owns a *different* shard; see
[Part 2](#part-2--tensor-parallelism).)

**2. Sequence-parallel all-reduce over the TP group — LayerNorm params only.**
This is the subtle one. Under SP, LayerNorm weights (`γ`, `β`) are **replicated**
across TP ranks, but each rank only saw a **shard of the sequence**. So each rank
computes a partial `dL/dγ` from its local tokens (the Case-2 pattern again). The
true gradient is the sum over all tokens = sum over ranks → an all-reduce over the
TP group. The params are discovered by type via
[`parameters_for_sequence_parallel_allreduce`](model/transformer.py#L131-L137),
which yields exactly the [`SequenceParallelLayerNorm`](model/tp_layers.py#L163-L169)
parameters.

Putting the two axes together for each kind of parameter:

| Parameter | DP all-reduce? | TP all-reduce (SP)? | Why |
| --- | --- | --- | --- |
| TP-sharded weights (`ColumnParallelLinear` / `RowParallelLinear`) | yes | no | each TP rank owns a distinct shard → grad already local on TP axis |
| LayerNorm `γ`, `β` (replicated, SP) | yes | **yes** | replicated weight + sharded sequence → partial grads to sum on TP axis |
| Embeddings / other replicated params | yes | no | replicated, but every rank saw the same data → grads already agree on TP axis |

The ordering in the trainer matters: **unscale (if AMP) → `sync_gradients` →
clip → optimizer step**. Reductions must run on *unscaled* grads, and clipping
must run on *synced* grads (see [Part 5](#interaction-with-tp--sp)).

---

## Putting it together

Representative 8-GPU run with TP=2 and sequence parallel (entrypoint:
[`train/train.py`](train/train.py), trainer loop: [`train/trainer.py`](train/trainer.py)):

```bash
cd Chapter3-TensorParallel,SequenceParallel,Parallelstate
pip install -r requirements.txt

torchrun --standalone --nproc_per_node=8 -m train.train \
    --tensor-model-parallel-size 2 \
    --sequence-parallel \
    --num-steps 2000 \
    --batch-size 8 \
    --seq-len 256 \
    --d-model 512 --num-heads 8 --num-layers 8 --d-ff 2048
```

What happens:

1. Eight processes initialise the world group, then [`initialize_model_parallel(2, sequence_parallel=True)`](model/parallel_state.py#L36-L99).
2. TP pairs `[0,1]…[6,7]` each process the **same** micro-batch; DP groups
   `[0,2,4,6]` and `[1,3,5,7]` see **different** batch shards.
3. Global batch = `8 × 4 = 32` sequences; per-rank activation memory for
   sequence-length tensors is roughly divided by `tp` inside the blocks.
4. Rank 0 logs the DP-averaged loss and writes checkpoints.

When the model still does not fit, the next levers are pipeline parallelism,
context parallelism, and FSDP — topics for later chapters.

Reference implementation: [Megatron-LM](https://github.com/NVIDIA/Megatron-LM)
(`megatron/core/parallel_state.py`, `megatron/core/tensor_parallel/`).
