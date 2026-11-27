"""Orthogonal context and expert groups and differentiable token collectives."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class _Groups:
    cp: object
    ep: object
    cp_size: int
    ep_size: int
    cp_rank: int
    ep_rank: int


_groups = ContextVar("dsv41_parallel_groups", default=None)
_by_rank = {}


def _current_groups():
    local = _groups.get()
    # CUDA autograd can replay a checkpoint on a worker without Python's
    # ContextVar state. A real distributed process still owns the same rank.
    if local is None and _by_rank and dist.is_initialized():
        return _by_rank.get(dist.get_rank())
    return local


def context_size():
    groups = _current_groups()
    return groups.cp_size if groups else 1


def context_group():
    groups = _current_groups()
    return groups.cp if groups else None


def context_rank():
    groups = _current_groups()
    return groups.cp_rank if groups else 0


def expert_size():
    groups = _current_groups()
    if groups:
        return groups.ep_size
    return dist.get_world_size() if dist.is_initialized() else 1


def expert_rank():
    groups = _current_groups()
    if groups:
        return groups.ep_rank
    return dist.get_rank() if dist.is_initialized() else 0


def expert_group():
    groups = _current_groups()
    return groups.ep if groups else None


@contextmanager
def parallel_groups(cp_size=1):
    """Global rank = expert rank * CP + context rank. CP=1 preserves existing EP."""
    world = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    if world > 1:
        # All ranks must enter new_group in the same order. Catch a mismatched
        # launch configuration while they still share the default group.
        device = torch.device("cuda", torch.cuda.current_device()) if dist.get_backend() == "nccl" else "cpu"
        bounds = torch.tensor([cp_size, -cp_size], dtype=torch.long, device=device)
        dist.all_reduce(bounds, op=dist.ReduceOp.MIN)
        smallest, negative_largest = bounds.tolist()
        if smallest != -negative_largest:
            raise ValueError("All ranks must use the same context parallel size")
    if cp_size < 1 or world % cp_size:
        raise ValueError(f"Context parallel size {cp_size} must be positive and divide world size {world}")
    ep_size = world // cp_size
    cp_rank, ep_rank = rank % cp_size, rank // cp_size
    cp_group = ep_group = None
    owned_groups = []
    if cp_size > 1 and ep_size > 1:
        # All ranks create subgroups in the same global order.
        for e in range(ep_size):
            group = dist.new_group(list(range(e * cp_size, (e + 1) * cp_size)))
            if e == ep_rank:
                cp_group = group
                owned_groups.append(group)
        for c in range(cp_size):
            group = dist.new_group(list(range(c, world, cp_size)))
            if c == cp_rank:
                ep_group = group
                owned_groups.append(group)
    elif world > 1:
        if cp_size > 1:
            cp_group = dist.group.WORLD
        else:
            ep_group = dist.group.WORLD
    groups = _Groups(cp_group, ep_group, cp_size, ep_size, cp_rank, ep_rank)
    previous = _by_rank.get(rank)
    _by_rank[rank] = groups
    token = _groups.set(groups)
    try:
        yield
    finally:
        _groups.reset(token)
        if previous is None:
            _by_rank.pop(rank, None)
        else:
            _by_rank[rank] = previous
        for group in reversed(owned_groups):
            dist.destroy_process_group(group)


@dataclass(frozen=True)
class SequenceShard:
    total_length: int
    local_length: int
    rank: int
    size: int
    group: object

    @staticmethod
    def padded_local_length(length, size):
        if length < 1 or size < 1:
            raise ValueError("Sequence length and context size must be positive")
        # Put whole ratio-2 compressor pairs on one rank. Padding is always
        # causal, on the right; global indexing uses the original logical length.
        return length if size == 1 else 2 * ((length + 2 * size - 1) // (2 * size))

    @classmethod
    def for_length(cls, length):
        size = context_size()
        local = cls.padded_local_length(length, size)
        return cls(length, local, context_rank(), size, context_group())

    @property
    def start(self):
        return self.rank * self.local_length

    @property
    def valid_length(self):
        return max(0, min(self.local_length, self.total_length - self.start))

    def slice(self, x, pad_value=0):
        if x.size(1) != self.total_length:
            raise ValueError("Tensor length differs from the global sequence length")
        part = x[:, self.start:self.start + self.valid_length]
        if self.valid_length == self.local_length:
            return part
        shape = (x.size(0), self.local_length - self.valid_length, *x.shape[2:])
        return torch.cat((part, x.new_full(shape, pad_value)), dim=1)


class _GatherTokens(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, seq):
        ctx.group = seq.group
        # Token-major layout makes a rank's shard contiguous for reduce-scatter.
        local = x.transpose(0, 1).contiguous()
        joined = local.new_empty((local.size(0) * seq.size, *local.shape[1:]))
        dist.all_gather_into_tensor(joined, local, group=seq.group)
        ctx.shape = local.shape
        ctx.dtype = x.dtype
        return joined.transpose(0, 1)

    @staticmethod
    def backward(ctx, grad):
        full = grad.transpose(0, 1).contiguous()
        if full.dtype in (torch.bfloat16, torch.float16):
            full = full.float()
        local = full.new_empty(ctx.shape)
        dist.reduce_scatter_tensor(local, full, group=ctx.group)
        return local.transpose(0, 1).to(ctx.dtype), None


def gather_tokens(x, seq):
    """Replicate equally long local banks. Backward sums all consumers by owner."""
    return x if seq.size == 1 else _GatherTokens.apply(x, seq)


def _halo_span(source, target, length, width):
    left = max(source * length, target * length - width)
    right = min((source + 1) * length, target * length)
    n = max(0, right - left)
    return (left - source * length if n else 0), n


class _LeftHalo(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, width, seq):
        src = x.transpose(0, 1)
        sends = [_halo_span(seq.rank, r, seq.local_length, width) for r in range(seq.size)]
        recv = [_halo_span(r, seq.rank, seq.local_length, width)[1] for r in range(seq.size)]
        sizes = [n for _, n in sends]
        payload = torch.cat([src.narrow(0, pos, n) for pos, n in sends], dim=0).contiguous()
        out = src.new_empty((sum(recv), *src.shape[1:]))
        dist.all_to_all_single(out, payload, recv, sizes, group=seq.group)
        ctx.sends, ctx.recv, ctx.group, ctx.shape = sends, recv, seq.group, src.shape
        return out.transpose(0, 1)

    @staticmethod
    def backward(ctx, grad):
        sizes = [n for _, n in ctx.sends]
        src = grad.transpose(0, 1).contiguous()
        if src.dtype in (torch.bfloat16, torch.float16):
            src = src.float()
        returned = src.new_empty((sum(sizes), *src.shape[1:]))
        dist.all_to_all_single(returned, src, sizes, ctx.recv, group=ctx.group)
        result = src.new_zeros(ctx.shape)
        for (start, count), values in zip(ctx.sends, returned.split(sizes), strict=True):
            result.narrow(0, start, count).add_(values)
        return result.transpose(0, 1).to(grad.dtype), None, None


def left_halo(x, width, seq):
    """Receive preceding rows only, including rows from several short shards."""
    if width < 0 or x.size(1) != seq.local_length:
        raise ValueError("Invalid halo width or local token length")
    if seq.size == 1 or width == 0:
        return x[:, :0]
    return _LeftHalo.apply(x, width, seq)


_REDUCE_ELEMENTS = 1 << 22


def _reduce_sparse_rows(param, group, size, rank, device):
    """Coalesce touched Engram rows across context replicas without a dense table."""
    grad = param.grad.coalesce() if param.grad is not None else None
    width = param.size(1)
    chunk = max(1, _REDUCE_ELEMENTS // width)
    local_n = grad._nnz() if grad is not None else 0
    count = torch.tensor([local_n], dtype=torch.long, device=device)
    counts = torch.empty(size, dtype=torch.long, device=device)
    dist.all_gather_into_tensor(counts, count, group=group)
    rows, values = [], []
    for owner, n in enumerate(counts.tolist()):
        src = dist.get_global_rank(group, owner)
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            if owner == rank:
                ids = grad.indices()[0, start:end].to(device).contiguous()
                part = grad.values()[start:end].to(device).contiguous()
            else:
                ids = torch.empty(end - start, dtype=torch.long, device=device)
                part = torch.empty((end - start, width), dtype=param.dtype, device=device)
            dist.broadcast(ids, src=src, group=group)
            dist.broadcast(part, src=src, group=group)
            rows.append(ids.to(param.device))
            values.append(part.to(param.device))
    ids = torch.cat(rows) if rows else torch.empty(0, dtype=torch.long, device=param.device)
    vals = torch.cat(values) if values else param.new_empty((0, width))
    accum = vals.float() if vals.dtype in (torch.bfloat16, torch.float16) else vals
    return torch.sparse_coo_tensor(ids.unsqueeze(0), accum, param.shape).coalesce().to(param.dtype)


@torch.no_grad()
def sync_context_grads(model, device):
    """Sum parameter gradients over CP replicas after local loss backward.

    Preserve global None gradients, including unused experts. CPU-resident
    parameters use bounded communication buffers on the collective device.
    """
    size, group = context_size(), context_group()
    if size == 1:
        return
    params = [p for p in model.parameters() if p.requires_grad]
    kinds = torch.tensor([[int(p.grad is not None and not p.grad.is_sparse),
                           int(p.grad is not None and p.grad.is_sparse)] for p in params],
                         dtype=torch.int32, device=device)
    dist.all_reduce(kinds, op=dist.ReduceOp.MAX, group=group)
    for p, (dense, sparse) in zip(params, kinds.tolist(), strict=True):
        if sparse:
            if dense or p.ndim != 2:
                raise ValueError("Context ranks must agree on row-sparse embedding gradient layout")
            p.grad = _reduce_sparse_rows(p, group, size, context_rank(), device)
        elif dense:
            if p.grad is None:
                p.grad = torch.zeros_like(p, memory_format=torch.contiguous_format)
            elif not p.grad.is_contiguous():
                p.grad = p.grad.contiguous()
            dest = p.grad.view(-1)
            for values in dest.split(_REDUCE_ELEMENTS):
                dtype = torch.float32 if values.dtype in (torch.bfloat16, torch.float16) else values.dtype
                buf = values.to(device=device, dtype=dtype)
                dist.all_reduce(buf, group=group)
                if buf.data_ptr() != values.data_ptr() or buf.device != values.device:
                    values.copy_(buf)
