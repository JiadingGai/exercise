"""CPU storage for the two largest parts of the SFT backbone.

Build and load on CPU first, then enable this placement before creating the
optimizer. State-dict keys are identical to ordinary training. Each process
continues to own its normal expert range and Engram row ranges.
"""
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .parallel import reduce_from_parallel


class _HostLinear(nn.Module):
    """An ordinary linear layer with the trainable weight resident on CPU."""
    def __init__(self, linear):
        super().__init__()
        if linear.bias is not None:
            raise ValueError("The reference routed experts use bias-free projections")
        self.weight = linear.weight

    @staticmethod
    def _project(x, cpu_weight):
        return F.linear(x, cpu_weight.to(x.device))

    def forward(self, x):
        # Save the host master and x. Recompute the cheap transfer in backward
        # instead of retaining a GPU copy of every used expert for all layers.
        if torch.is_grad_enabled():
            return checkpoint(self._project, x, self.weight, use_reentrant=False,
                              preserve_rng_state=False)
        return self._project(x, self.weight)


class _HostEmbedding(nn.Module):
    """Rank-local CPU lookup followed by the normal compute-device collective."""
    def __init__(self, embedding, sparse_grad):
        super().__init__()
        self.weight = embedding.weight
        self.start_row = embedding.start_row
        self.end_row = embedding.end_row
        self.sparse_grad = sparse_grad

    def forward(self, indices):
        ids = indices.to(device="cpu")
        flat = ids.reshape(-1)
        positions, = torch.where((flat >= self.start_row) & (flat < self.end_row))
        # Only owned rows appear in the sparse gradient. Looking up row zero for
        # every unowned ID retains zero-valued rows in its sparse gradient.
        rows = flat[positions] - self.start_row
        owned = F.embedding(rows, self.weight, sparse=self.sparse_grad)
        values = owned.new_zeros(flat.numel(), self.weight.size(1))
        values.index_copy_(0, positions, owned)
        values = values.view(*ids.shape, -1)
        return reduce_from_parallel(values.to(indices.device))


def enable_cpu_offload(model, compute_device, sparse_engram=False):
    """Keep local experts and Engram tables on CPU; place other work on compute_device.

    With plain SGD, sparse_engram=True reduces Engram gradient memory. AdamW
    requires dense gradients. All ranks use the same input and NCCL collectives
    still operate on CUDA tensors. CPU as compute_device is supported for tests.
    """
    compute_device = torch.device(compute_device)
    if any(p.device.type != "cpu" for p in model.parameters()):
        raise ValueError("Enable CPU offload on a materialized CPU model before creating the optimizer")
    for block in model.layers:
        block.offload_residual = True
        for expert in block.ffn.experts:
            if expert is not None:
                for name in ("w1", "w2", "w3"):
                    setattr(expert, name, _HostLinear(getattr(expert, name)))
        if block.engram is not None:
            block.engram.embed = _HostEmbedding(block.engram.embed, sparse_engram)

    # Handle direct parameters as well as child modules (e.g. mHC weights and
    # image delimiters). Constructing the optimizer after this preserves correct
    # references on all devices. No large expert/table ever visits the GPU here.
    for module in model.modules():
        if isinstance(module, (_HostEmbedding, _HostLinear)):
            continue
        for name, p in list(module.named_parameters(recurse=False)):
            if p.device != compute_device:
                setattr(module, name, nn.Parameter(p.detach().to(compute_device), p.requires_grad))
        for name, buf in list(module.named_buffers(recurse=False)):
            if buf.device != compute_device:
                setattr(module, name, buf.to(compute_device))
    return model


def offload_saved_tensors(compute_device):
    """Run the forward in this context to store autograd's saved tensors in host RAM."""
    if torch.device(compute_device).type == "cpu" or not torch.is_grad_enabled():
        return nullcontext()
    # Pageable copies are synchronous, but bound pinned memory use on multi-TB models.
    return torch.autograd.graph.save_on_cpu(pin_memory=False)
