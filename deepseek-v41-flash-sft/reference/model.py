"""Differentiable full-sequence text backbone for DeepSeek-V4.1-Flash.

Parameter names follow the released inference model. Compute weights are floating
point. Training examples are independent, un-packed sequences with right padding.
"""

from dataclasses import replace

import torch
import torch.distributed as dist
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .attention import Attention, RMSNorm, hc_pre, hc_post, hc_split
from .config import ModelArgs
from .context_parallel import SequenceShard
from .engram import Engram, NgramHashState
from .vision import Aligner, ViT, merge_image_embeddings
from .parallel import copy_to_parallel, local_expert_range, reduce_from_parallel


class Gate(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.weight = nn.Parameter(torch.empty(args.n_routed_experts, args.dim))
        nn.init.normal_(self.weight, std=0.02)
        # Routing corrections only influence hard expert choices. Load checkpoint values.
        self.bias = nn.Parameter(torch.zeros(args.n_routed_experts, dtype=torch.float32), requires_grad=False)
        if args.vision_enabled:
            self.bias_vl = nn.Parameter(torch.zeros_like(self.bias), requires_grad=False)

    def forward(self, x, image_mask=None):
        cfg = self.args
        logits = F.linear(x.float(), self.weight.float()) / cfg.gate_temp
        if cfg.score_func == "sqrtsoftplus":
            scores = F.softplus(logits).sqrt()
        elif cfg.score_func == "sigmoid":
            scores = logits.sigmoid()
        elif cfg.score_func == "softmax":
            scores = logits.softmax(-1)
        else:
            raise ValueError(f"Unsupported MoE scoring function {cfg.score_func}")
        bias = self.bias if image_mask is None else torch.where(image_mask.unsqueeze(-1), self.bias_vl, self.bias)
        ids = (scores + bias).topk(cfg.n_activated_experts, dim=-1).indices
        weights = scores.gather(-1, ids)
        if cfg.norm_topk_prob and cfg.n_activated_experts > 1:
            weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
        return weights * cfg.route_scale, ids


class Expert(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.w1 = nn.Linear(args.dim, args.moe_inter_dim, bias=False)
        self.w2 = nn.Linear(args.moe_inter_dim, args.dim, bias=False)
        self.w3 = nn.Linear(args.dim, args.moe_inter_dim, bias=False)
        self.limit = args.swiglu_limit

    def forward(self, x, weights=None):
        gate = self.w1(x).float()
        up = self.w3(x).float()
        if self.limit > 0:
            gate = gate.clamp(max=self.limit)
            up = up.clamp(-self.limit, self.limit)
        hidden = F.silu(gate) * up
        if weights is not None:
            hidden = hidden * weights
        return self.w2(hidden.to(x.dtype))


class MoE(nn.Module):
    def __init__(self, args):
        super().__init__()
        if args.n_shared_experts != 1:
            raise ValueError("DeepSeek-V4.1-Flash expects one shared expert")
        self.gate = Gate(args)
        self.owned = local_expert_range(args.n_routed_experts)
        self.experts = nn.ModuleList([Expert(args) if i in self.owned else None
                                      for i in range(args.n_routed_experts)])
        self.shared_experts = Expert(args)

    def forward(self, h, image_mask=None, valid_tokens=None):
        x = h.flatten(0, 1)
        weights, expert_ids = self.gate(x, image_mask.flatten() if image_mask is not None else None)
        if valid_tokens is not None:
            # Artificial shard padding must not activate an otherwise unused expert.
            expert_ids = expert_ids.masked_fill(~valid_tokens.reshape(-1, 1), -1)
        local_x, local_weights = copy_to_parallel(x, weights)
        # Even ranks without selected experts must enter both backward collectives.
        zero = local_x[:, :1].float() * 0 + local_weights[:, :1].float() * 0
        routed = torch.zeros_like(local_x, dtype=torch.float32) + zero
        for i in self.owned:
            tokens, slots = torch.where(expert_ids == i)
            if tokens.numel():
                y = self.experts[i](local_x[tokens], local_weights[tokens, slots, None])
                routed = routed.index_add(0, tokens, y.float())
        combined = reduce_from_parallel(routed) + self.shared_experts(x).float()
        return combined.to(x.dtype).reshape_as(h)


class Block(nn.Module):
    def __init__(self, layer_id, args):
        super().__init__()
        self.layer_id = layer_id
        self.args = args
        self.engram = Engram(args, layer_id) if layer_id in args.engram_layer_ids else None
        self.attn = Attention(layer_id, args)
        self.ffn = MoE(args)
        self.attn_norm = RMSNorm(args.dim, args.norm_eps)
        self.ffn_norm = RMSNorm(args.dim, args.norm_eps)
        streams = args.hc_mult
        mix_width = streams * (streams + 2)
        for name in ("attn", "ffn"):
            fn = nn.Parameter(torch.empty(mix_width, streams * args.dim, dtype=torch.float32))
            nn.init.normal_(fn, std=0.02)
            setattr(self, f"hc_{name}_fn", fn)
            setattr(self, f"hc_{name}_base", nn.Parameter(torch.zeros(mix_width, dtype=torch.float32)))
            setattr(self, f"hc_{name}_scale", nn.Parameter(torch.ones(3, dtype=torch.float32)))

    def hc_mixes(self, h, fn, scale, base):
        a = self.args
        return hc_split(h, fn, scale, base, a.hc_sinkhorn_iters, a.hc_eps, a.norm_eps)

    def forward(self, h, pre, shared_attn, hashes, image_mask=None, seq=None):
        valid = None
        if seq is not None and seq.valid_length < seq.local_length:
            valid = (torch.arange(h.size(1), device=h.device) < seq.valid_length).expand(h.size(0), -1)
        if h.size(1) > self.args.block_chunk_size:
            from .long_context import block_forward
            return block_forward(self, h, pre, shared_attn, hashes, image_mask, self.args.block_chunk_size, seq, valid)
        if self.engram is not None:
            h = self.engram(h, hashes[:, :, self.engram.layer_hash_index, :],
                            ~image_mask if image_mask is not None else None)
        attn_pre, post, comb = self.hc_mixes(h, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)
        x = self.attn_norm(hc_pre(h, pre))
        h = hc_post(h, self.attn(x, shared_attn, seq=seq), post, comb)
        ffn_pre, post, comb = self.hc_mixes(h, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)
        x = self.ffn_norm(hc_pre(h, attn_pre))
        return hc_post(h, self.ffn(x, image_mask, valid), post, comb), ffn_pre


class Head(nn.Linear):
    def forward(self, x):
        return F.linear(x.float(), self.weight.float())


def _supervised_sum(head, hidden, aligned_labels, chunk_size):
    """Sum CE for rows with an aligned target, retaining the local graph on all ranks."""
    if chunk_size < 1:
        raise ValueError("Loss chunk size must be positive")
    rows, positions = aligned_labels.ne(-100).nonzero(as_tuple=True)
    if not positions.numel():
        # Remote queries may read this rank's KV; its backward must participate
        # even when none of its own query positions has a supervised target.
        return hidden[:, :0].sum(dtype=torch.float32).to(head.weight.device), 0
    targets = aligned_labels[rows, positions]
    selected = hidden[rows.to(hidden.device), positions.to(hidden.device)]

    def summed_loss(features, target):
        logits = head(features.to(head.weight.device))
        return F.cross_entropy(logits.float(), target.to(logits.device), reduction="sum")

    # One gather and split give autograd a single scatter back to the long hidden
    # tensor. Individual slices would each allocate a full sequence-shaped gradient.
    partial = []
    recompute = torch.is_grad_enabled() and positions.numel() > chunk_size
    for features, target in zip(selected.split(chunk_size), targets.split(chunk_size)):
        if recompute:
            value = checkpoint(summed_loss, features, target, use_reentrant=False, preserve_rng_state=False)
        else:
            value = summed_loss(features, target)
        partial.append(value)
    return torch.stack(partial).sum(), positions.numel()


def chunked_shifted_loss(head, hidden, labels, chunk_size):
    """Mean CE over supervised next tokens, with at most chunk_size vocabulary rows per projection."""
    if labels.shape != hidden.shape[:2] or hidden.ndim != 3:
        raise ValueError("Expected hidden states [batch, sequence, dim] and labels [batch, sequence]")
    total, count = _supervised_sum(head, hidden, labels[:, 1:], chunk_size)
    if not count:
        raise ValueError("No supervised next-token target")
    return total / count


def context_shifted_loss(head, hidden, labels, chunk_size, seq):
    """One logical loss across CP, with each owning query contributing its gradient once."""
    if seq.size == 1:
        return chunked_shifted_loss(head, hidden, labels, chunk_size)
    if (hidden.ndim != 3 or hidden.size(1) != seq.local_length or
            labels.shape != (hidden.size(0), seq.total_length)):
        raise ValueError("Expected local hidden states and global labels matching the sequence shard")
    # The query at the end of this rank's shard predicts the next rank's first token.
    aligned = labels[:, seq.start + 1:seq.start + seq.valid_length + 1]
    count = labels[:, 1:].ne(-100).sum()
    if not count:
        raise ValueError("No supervised next-token target")
    local_sum, _ = _supervised_sum(head, hidden, aligned, chunk_size)
    return _context_sum(local_sum, seq) / count.to(local_sum.device)


def _context_sum(local_sum, seq):
    """Share the global scalar value while differentiating each CP contribution once."""
    if seq.size == 1:
        return local_sum
    global_sum = local_sum.detach().clone()
    dist.all_reduce(global_sum, group=seq.group)
    return global_sum + (local_sum - local_sum.detach())


class Transformer(nn.Module):
    def __init__(self, args: ModelArgs, tokenizer=None, include_vision=False):
        super().__init__()
        if include_vision and not args.vision_enabled:
            if not args.identity_tokenizer:
                raise ValueError("The checkpoint has no vision configuration")
            args = replace(args, vision_enabled=True)
        self.vision = ViT(args) if include_vision else None
        if include_vision:
            self.aligner = Aligner(args)
            for name in ("image_start", "image_end", "image_newline"):
                marker = nn.Parameter(torch.empty(args.dim))
                nn.init.normal_(marker, std=0.02)
                setattr(self, name, marker)
        self.args = args
        self.engram_hash = NgramHashState(args, tokenizer) if args.engram_layer_ids else None
        self.embed = nn.Embedding(args.vocab_size, args.dim)
        self.layers = nn.ModuleList(Block(i, args) for i in range(args.n_layers))
        self.norm = RMSNorm(args.dim, args.norm_eps)
        self.head = Head(args.dim, args.vocab_size, bias=False, dtype=torch.float32)

    def forward_hidden(self, input_ids, images=None, *, stage_output=False, seq=None):
        """Return normalized states for this rank's tokens. Compact input IDs span the full sequence."""
        hidden, _ = self._forward_hidden(input_ids, images, stage_output, seq, None)
        return hidden

    def _forward_hidden(self, input_ids, images, stage_output, seq, indexer_query_mask):
        if input_ids.ndim != 2 or not 0 < input_ids.size(1) <= self.args.max_seq_len:
            raise ValueError(f"Expected [batch, sequence] with 1..{self.args.max_seq_len} tokens")
        seq = SequenceShard.for_length(input_ids.size(1)) if seq is None else seq
        if seq.total_length != input_ids.size(1):
            raise ValueError("Sequence shard and input length disagree")
        global_image_mask = None
        h = self.embed(seq.slice(input_ids))
        if images is not None:
            if self.vision is None:
                raise ValueError("Set include_vision=True when constructing a multimodal backbone")
            h, global_image_mask = merge_image_embeddings(self, input_ids, h, images, start_pos=seq.start)
        hashes = None
        if self.engram_hash is not None:
            hashes = self.engram_hash(input_ids, ~global_image_mask if global_image_mask is not None else None, seq=seq)
        image_mask = seq.slice(global_image_mask, pad_value=False) if global_image_mask is not None else None
        h = h.unsqueeze(2).expand(-1, -1, self.args.hc_mult, -1)
        # All streams start identical. The release uses one-hot pre-mix on stream 0.
        pre = torch.zeros(h.shape[:-1], dtype=torch.float32, device=h.device)
        pre[..., 0] = 1
        shared_attn = {}
        if indexer_query_mask is not None:
            shared_attn["indexer_query_mask"] = indexer_query_mask.to(h.device)
            shared_attn["indexer_loss_sum"] = h.new_zeros((), dtype=torch.float32)
        long_sequence = h.size(1) > self.args.block_chunk_size
        if long_sequence and self.args.checkpoint_layers and torch.is_grad_enabled():
            from .long_context import checkpoint_blocks
            h, pre, indexer_sum = checkpoint_blocks(self.layers, h, pre, hashes, image_mask,
                                                    self.args.checkpoint_layers, seq, shared_attn)
        else:
            for layer in self.layers:
                h, pre = layer(h, pre, shared_attn, hashes, image_mask, seq=seq)
            indexer_sum = shared_attn.get("indexer_loss_sum")
        if long_sequence:
            from .long_context import final_norm
            hidden = final_norm(self, h, pre, self.args.block_chunk_size,
                                output_device=h.device if stage_output else None)
        else:
            hidden = self.norm(hc_pre(h, pre))
        return hidden, indexer_sum

    def forward(self, input_ids, images=None, *, seq=None):
        """Teacher-forced logits [B,local_length,V]. Trim CP padding with seq.valid_length."""
        return self.head(self.forward_hidden(input_ids, images, seq=seq))

    def sft_loss(self, input_ids, labels, images=None, chunk_size=128, *,
                 indexer_loss_weight=None, return_components=False):
        """Masked next-token CE plus weighted indexer KL; optionally return (total, CE, mean KL)."""
        weight = self.args.indexer_loss_weight if indexer_loss_weight is None else indexer_loss_weight
        if not 0 <= weight < float("inf"):
            raise ValueError("indexer_loss_weight must be finite and nonnegative")
        if labels.shape != input_ids.shape or input_ids.ndim != 2:
            raise ValueError("Expected input_ids and unshifted labels of the same [batch, sequence] shape")
        seq = SequenceShard.for_length(input_ids.size(1))
        scoring_layers = sum(layer.attn.indexer is not None and layer.attn.ratio > 0 for layer in self.layers)
        query_mask = None
        if weight and scoring_layers:
            # Query t predicts label t+1, including at CP shard boundaries. Pad the final query.
            supervised = labels[:, 1:].ne(-100)
            query_mask = seq.slice(F.pad(supervised, (0, 1), value=False), pad_value=False)
        hidden, indexer_sum = self._forward_hidden(input_ids, images, True, seq, query_mask)
        ce = context_shifted_loss(self.head, hidden, labels, chunk_size, seq)
        if indexer_sum is None:
            return (ce, ce, ce.new_zeros(())) if return_components else ce
        kl = _context_sum(indexer_sum.to(ce.device), seq) / (supervised.sum().to(ce.device) * scoring_layers)
        total = ce + weight * kl
        return (total, ce, kl) if return_components else total
