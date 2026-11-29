"""Checkpoint the position-wise parts of a block in bounded token chunks."""

from functools import partial
from itertools import repeat

import torch
from torch.utils.checkpoint import checkpoint

from .attention import hc_post, hc_pre


def _tokenwise(function, inputs, chunk_size, compute_device, output_devices):
    """Each function input/output has a common [B,T] prefix; None is optional."""
    # A single SplitBackward assembles each input gradient from all chunks.
    # Independent slices would each allocate a full-sequence gradient in backward.
    pieces = [x.split(chunk_size, dim=1) if x is not None else repeat(None) for x in inputs]

    def execute(*args):
        on_device = (x.to(compute_device) if x is not None else None for x in args)
        return tuple(out.to(device) for out, device in zip(function(*on_device), output_devices, strict=True))

    results = []
    for parts in zip(*pieces):
        if torch.is_grad_enabled():
            # A rank with no selected routed expert must replay the same collective
            # schedule as its peers, even when it needs fewer saved intermediates.
            outputs = checkpoint(execute, *parts, use_reentrant=False,
                                 preserve_rng_state=False, early_stop=False)
        else:
            outputs = execute(*parts)
        results.append(outputs)
    return tuple(torch.cat(chunks, dim=1) for chunks in zip(*results, strict=True))


def block_forward(block, h, pre, shared_attn, hashes, image_mask, chunk_size, seq=None, valid_tokens=None):
    """Keep one global attention problem; Engram, mHC, norms and MoE are token-wise."""
    device = block.attn_norm.weight.device
    storage = torch.device("cpu") if getattr(block, "offload_residual", False) else device
    h, pre = h.to(storage), pre.to(storage)
    if block.engram is not None:
        def apply_engram(streams, ids, mask):
            return (block.engram(streams, ids, None if mask is None else ~mask),)

        ids = hashes[:, :, block.engram.layer_hash_index, :]
        h, = _tokenwise(apply_engram, (h, ids, image_mask), chunk_size, device, (storage,))

    def before_attention(streams, mix):
        attn_pre, post, comb = block.hc_mixes(streams, block.hc_attn_fn, block.hc_attn_scale, block.hc_attn_base)
        return block.attn_norm(hc_pre(streams, mix)), attn_pre, post, comb

    x, attn_pre, post, comb = _tokenwise(before_attention, (h, pre), chunk_size, device,
                                          (device, storage, storage, storage))
    # Only attention sees the full token axis. The shared KV graph stays connected.
    branch = block.attn(x, shared_attn, seq=seq).to(storage)

    def feed_forward(streams, attn_out, mix, attn_post, attn_comb, mask, valid):
        streams = hc_post(streams, attn_out, attn_post, attn_comb)
        ffn_pre, ffn_post, ffn_comb = block.hc_mixes(streams, block.hc_ffn_fn, block.hc_ffn_scale, block.hc_ffn_base)
        x = block.ffn_norm(hc_pre(streams, mix))
        return hc_post(streams, block.ffn(x, mask, valid), ffn_post, ffn_comb), ffn_pre

    return _tokenwise(feed_forward, (h, branch, attn_pre, post, comb, image_mask, valid_tokens),
                      chunk_size, device, (storage, storage))


def _block_group(h, pre, hashes, image_mask, *carried, layers, keys, final, seq):
    device = layers[0].attn_norm.weight.device
    # Start each forward/replay from its boundary state. Each layer is free to
    # replace keys in this private dict; no recomputation mutates another group.
    incoming = dict(zip(keys, carried, strict=True))
    initial = {k: value.to(device) for k, value in incoming.items()}
    shared_attn = initial.copy()
    for block in layers:
        h, pre = block(h, pre, shared_attn, hashes, image_mask, seq=seq)
    outgoing = {}
    if not final:
        for k, value in shared_attn.items():
            # Reused banks and index tensors keep one copy across boundaries.
            # New banks keep their autograd edge through the optional host copy.
            outgoing[k] = incoming[k] if value is initial.get(k) else value.to(h.device)
    elif "indexer_loss_sum" in shared_attn:
        # Keep the scoring graph even when the final group can discard all KV and routing state.
        outgoing["indexer_loss_sum"] = shared_attn["indexer_loss_sum"]
    return h, pre, outgoing


def checkpoint_blocks(layers, h, pre, hashes, image_mask, group_size, seq, shared):
    """Save group boundaries and replay intervening blocks for their gradients."""
    if getattr(layers[0], "offload_residual", False):
        # Only one copy of the embedding is needed at the initial boundary.
        if h.stride(2) == 0:
            h = h[:, :, 0].cpu().unsqueeze(2).expand_as(h)
        else:
            h = h.cpu()
        pre = pre.cpu()
        hashes = None if hashes is None else hashes.cpu()
        image_mask = None if image_mask is None else image_mask.cpu()
    for start in range(0, len(layers), group_size):
        stop = min(start + group_size, len(layers))
        # Bind layer/key tuples once. Backward invokes these functions after
        # the loop and must recover the original group and its incoming keys.
        run = partial(_block_group, layers=tuple(layers[start:stop]), keys=tuple(shared),
                      final=stop == len(layers), seq=seq)
        h, pre, shared = checkpoint(run, h, pre, hashes, image_mask, *shared.values(),
                                    use_reentrant=False, preserve_rng_state=False, early_stop=False)
    return h, pre, shared.get("indexer_loss_sum")


def final_norm(model, h, pre, chunk_size, *, output_device=None):
    """Mix and normalize the final streams using the same bounded token chunks."""
    device = model.norm.weight.device

    def normalize(streams, mix):
        return (model.norm(hc_pre(streams, mix)),)

    hidden, = _tokenwise(normalize, (h, pre), chunk_size, device,
                         (device if output_device is None else output_device,))
    return hidden
