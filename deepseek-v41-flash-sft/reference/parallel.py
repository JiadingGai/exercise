"""Model parallelism for routed experts and the Engram embedding table.

Ranks in an expert group run the same context shard. The ordinary parameters and their
gradients are replicated. Only the expert parameters / table rows are local.
Initialize the process group before constructing the model.
"""
from __future__ import annotations

import torch
from torch import distributed as dist
from torch import nn
from torch.nn import functional as F
from .context_parallel import context_group, context_rank, context_size, expert_group, expert_rank, expert_size


def world_size() -> int:
    return expert_size()


def _rank() -> int:
    return expert_rank()


def local_expert_range(count: int) -> range:
    size = world_size()
    if count % size:
        raise ValueError(f"number of experts {count} must be divisible by world size {size}")
    width = count // size
    return range(width * _rank(), width * (_rank() + 1))


def _sum(value: torch.Tensor, group) -> torch.Tensor:
    result = value.contiguous().clone()
    dist.all_reduce(result, group=group)
    return result


class _CopyToParallel(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weights, group):
        ctx.group = group
        return inputs, weights

    @staticmethod
    def backward(ctx, d_inputs, d_weights):
        # Always reduce in this order, including when a rank routed no tokens.
        return _sum(d_inputs, ctx.group), _sum(d_weights, ctx.group), None


class _ReduceFromParallel(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, group):
        return _sum(value, group)

    @staticmethod
    def backward(ctx, gradient):
        # Each rank sees the same logical loss.
        return gradient, None


def copy_to_parallel(inputs: torch.Tensor, weights: torch.Tensor):
    if world_size() == 1:
        return inputs, weights
    return _CopyToParallel.apply(inputs, weights, expert_group())


def reduce_from_parallel(value: torch.Tensor) -> torch.Tensor:
    if world_size() == 1:
        return value
    return _ReduceFromParallel.apply(value, expert_group())


class RowParallelEmbedding(nn.Module):
    """Store a contiguous slice of rows and sum the corresponding lookups."""

    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        width = (num_embeddings + world_size() - 1) // world_size()
        self.start_row = min(width * _rank(), num_embeddings)
        self.end_row = min(width * (_rank() + 1), num_embeddings)
        self.weight = nn.Parameter(torch.empty(self.end_row - self.start_row, embedding_dim))
        nn.init.normal_(self.weight)

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        if world_size() == 1:
            return F.embedding(indices, self.weight)
        if self.end_row == self.start_row:
            # Keep this rank's empty shard in the autograd graph.
            result = self.weight.sum() + self.weight.new_zeros((*indices.shape, self.embedding_dim))
        else:
            valid = (indices >= self.start_row) & (indices < self.end_row)
            rows = (indices - self.start_row).masked_fill(~valid, 0)
            result = F.embedding(rows, self.weight).masked_fill(~valid.unsqueeze(-1), 0)
        return reduce_from_parallel(result)


def is_sharded_parameter(name: str) -> bool:
    return ".ffn.experts." in name or name.endswith(".engram.embed.weight")


@torch.no_grad()
def sync_replicated_parameters(model: nn.Module) -> None:
    """For random initialization only. Checkpoint loading is already identical."""
    for name, parameter in model.named_parameters():
        if world_size() > 1:
            if not is_sharded_parameter(name):
                dist.broadcast(parameter, src=context_rank(), group=expert_group())
        if context_size() > 1:
            dist.broadcast(parameter, src=expert_rank() * context_size(), group=context_group())
