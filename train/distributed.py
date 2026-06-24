"""Distributed helpers: process group setup, model parallel, and gradient sync."""

from __future__ import annotations

import os

import torch
import torch.distributed as dist

from model import parallel_state as mpu


def is_distributed() -> bool:
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def get_rank() -> int:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return int(os.environ.get("RANK", "0"))


def get_world_size() -> int:
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size()
    return int(os.environ.get("WORLD_SIZE", "1"))


def get_local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0"))


def is_main_process() -> bool:
    return get_rank() == 0


def setup(
    *,
    tensor_model_parallel_size: int = 1,
    sequence_parallel: bool = False,
) -> torch.device:
    """Initialise distributed training and model-parallel groups."""
    if is_distributed():
        local_rank = get_local_rank()
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            backend = "nccl"
            device = torch.device("cuda", local_rank)
        else:
            backend = "gloo"
            device = torch.device("cpu")
        dist.init_process_group(backend=backend)
        if tensor_model_parallel_size > 1 or sequence_parallel:
            mpu.initialize_model_parallel(
                tensor_model_parallel_size,
                sequence_parallel=sequence_parallel,
            )
        return device

    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def cleanup() -> None:
    if mpu.model_parallel_is_initialized():
        mpu.destroy_model_parallel()
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def get_data_parallel_rank() -> int:
    if mpu.model_parallel_is_initialized():
        return mpu.get_data_parallel_rank()
    return get_rank()


def get_data_parallel_world_size() -> int:
    if mpu.model_parallel_is_initialized():
        return mpu.get_data_parallel_world_size()
    return get_world_size()


def all_reduce_mean(tensor: torch.Tensor, group: dist.ProcessGroup | None = None) -> torch.Tensor:
    if dist.is_available() and dist.is_initialized():
        if group is None and mpu.model_parallel_is_initialized():
            group = mpu.get_data_parallel_group()
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=group)
        size = dist.get_world_size(group) if group is not None else dist.get_world_size()
        tensor /= size
    return tensor


def sync_gradients(model: torch.nn.Module) -> None:
    """Average grads across DP; sum replicated-weight grads across TP when using SP."""
    if not dist.is_available() or not dist.is_initialized():
        return

    dp_group = (
        mpu.get_data_parallel_group()
        if mpu.model_parallel_is_initialized()
        else dist.group.WORLD
    )
    dp_size = get_data_parallel_world_size()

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
