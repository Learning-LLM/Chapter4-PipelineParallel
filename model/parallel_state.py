"""Model-parallel process groups (simplified Megatron-style ``parallel_state``).

This chapter supports **tensor parallelism (TP)** and **data parallelism (DP)**
only — no pipeline or context parallelism. The rank layout follows Megatron's
``tp-dp`` ordering:

* With ``world_size=8`` and ``tensor_model_parallel_size=2``:

  * TP groups (split columns/rows of linear layers):
    ``[0,1], [2,3], [4,5], [6,7]``
  * DP groups (shard the batch; gradient all-reduce):
    ``[0,2,4,6], [1,3,5,7]``

Call ``initialize_model_parallel()`` once after ``dist.init_process_group()``.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

# Process groups (Megatron naming).
_TENSOR_MODEL_PARALLEL_GROUP = None
_DATA_PARALLEL_GROUP = None

# Cached sizes / ranks for the current process.
_TENSOR_MODEL_PARALLEL_WORLD_SIZE: int | None = None
_TENSOR_MODEL_PARALLEL_RANK: int | None = None
_DATA_PARALLEL_WORLD_SIZE: int | None = None
_DATA_PARALLEL_RANK: int | None = None

# Whether sequence parallelism is enabled (activations split along sequence).
_SEQUENCE_PARALLEL: bool = False


def initialize_model_parallel(
    tensor_model_parallel_size: int,
    *,
    sequence_parallel: bool = False,
) -> None:
    """Build TP and DP groups from the default world process group."""
    global _TENSOR_MODEL_PARALLEL_GROUP
    global _DATA_PARALLEL_GROUP
    global _TENSOR_MODEL_PARALLEL_WORLD_SIZE
    global _TENSOR_MODEL_PARALLEL_RANK
    global _DATA_PARALLEL_WORLD_SIZE
    global _DATA_PARALLEL_RANK
    global _SEQUENCE_PARALLEL

    if not dist.is_initialized():
        raise RuntimeError("Call dist.init_process_group() before initialize_model_parallel().")

    if _TENSOR_MODEL_PARALLEL_GROUP is not None:
        raise RuntimeError("Model parallel groups are already initialized.")

    world_size = dist.get_world_size()
    rank = dist.get_rank()

    if tensor_model_parallel_size < 1:
        raise ValueError("tensor_model_parallel_size must be >= 1")
    if world_size % tensor_model_parallel_size != 0:
        raise RuntimeError(
            f"world_size ({world_size}) must be divisible by "
            f"tensor_model_parallel_size ({tensor_model_parallel_size})"
        )

    data_parallel_size = world_size // tensor_model_parallel_size

    # TP groups: consecutive ranks (same micro-batch, split model).
    my_tp_group = None
    for dp_idx in range(data_parallel_size):
        ranks = list(
            range(
                dp_idx * tensor_model_parallel_size,
                (dp_idx + 1) * tensor_model_parallel_size,
            )
        )
        group = dist.new_group(ranks)
        if rank in ranks:
            my_tp_group = group

    # DP groups: same TP rank index across DP replicas (different batch shards).
    my_dp_group = None
    for tp_idx in range(tensor_model_parallel_size):
        ranks = list(range(tp_idx, world_size, tensor_model_parallel_size))
        group = dist.new_group(ranks)
        if rank in ranks:
            my_dp_group = group

    assert my_tp_group is not None
    assert my_dp_group is not None

    _TENSOR_MODEL_PARALLEL_GROUP = my_tp_group
    _DATA_PARALLEL_GROUP = my_dp_group
    _TENSOR_MODEL_PARALLEL_WORLD_SIZE = tensor_model_parallel_size
    _TENSOR_MODEL_PARALLEL_RANK = dist.get_rank(my_tp_group)
    _DATA_PARALLEL_WORLD_SIZE = data_parallel_size
    _DATA_PARALLEL_RANK = dist.get_rank(my_dp_group)
    _SEQUENCE_PARALLEL = sequence_parallel and tensor_model_parallel_size > 1


def destroy_model_parallel() -> None:
    """Reset global parallel state (does not destroy underlying process groups)."""
    global _TENSOR_MODEL_PARALLEL_GROUP
    global _DATA_PARALLEL_GROUP
    global _TENSOR_MODEL_PARALLEL_WORLD_SIZE
    global _TENSOR_MODEL_PARALLEL_RANK
    global _DATA_PARALLEL_WORLD_SIZE
    global _DATA_PARALLEL_RANK
    global _SEQUENCE_PARALLEL

    _TENSOR_MODEL_PARALLEL_GROUP = None
    _DATA_PARALLEL_GROUP = None
    _TENSOR_MODEL_PARALLEL_WORLD_SIZE = None
    _TENSOR_MODEL_PARALLEL_RANK = None
    _DATA_PARALLEL_WORLD_SIZE = None
    _DATA_PARALLEL_RANK = None
    _SEQUENCE_PARALLEL = False


def model_parallel_is_initialized() -> bool:
    return _TENSOR_MODEL_PARALLEL_GROUP is not None


def get_tensor_model_parallel_group() -> dist.ProcessGroup:
    _assert_initialized()
    return _TENSOR_MODEL_PARALLEL_GROUP


def get_data_parallel_group() -> dist.ProcessGroup:
    _assert_initialized()
    return _DATA_PARALLEL_GROUP


def get_tensor_model_parallel_world_size() -> int:
    if not model_parallel_is_initialized():
        return 1
    return _TENSOR_MODEL_PARALLEL_WORLD_SIZE


def get_tensor_model_parallel_rank() -> int:
    if not model_parallel_is_initialized():
        return 0
    return _TENSOR_MODEL_PARALLEL_RANK


def get_data_parallel_world_size() -> int:
    if not model_parallel_is_initialized():
        return 1
    return _DATA_PARALLEL_WORLD_SIZE


def get_data_parallel_rank() -> int:
    if not model_parallel_is_initialized():
        return 0
    return _DATA_PARALLEL_RANK


def get_sequence_parallel_world_size() -> int:
    """Sequence parallel uses the TP group to shard the sequence dimension."""
    return get_tensor_model_parallel_world_size()


def get_sequence_parallel_rank() -> int:
    return get_tensor_model_parallel_rank()


def sequence_parallel_is_enabled() -> bool:
    return _SEQUENCE_PARALLEL


def _assert_initialized() -> None:
    if not model_parallel_is_initialized():
        raise RuntimeError(
            "Model parallel groups are not initialized. "
            "Call initialize_model_parallel() first."
        )
