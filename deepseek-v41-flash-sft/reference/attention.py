"""Full-sequence, floating-point CSA2 and single-pass mHC reference.

Each batch row is one sequence starting at position zero. Right padding only
affects later positions; callers mask its labels. Pass a fresh sharing dict
per model forward. The main KV remains a differentiable tensor across layers.
"""

import math
from functools import partial

import torch
from torch import nn
from torch.autograd.function import once_differentiable
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .attention_quant import attention_qdq
from .context_parallel import gather_tokens, left_halo
from .explicit_backward import explicit_vjp


def _accum(x):
    """Accumulate low precision inputs in FP32; keep FP64 for gradcheck."""
    return x.float() if x.dtype in (torch.bfloat16, torch.float16) else x


def hc_split(x, fn, scale, base, sinkhorn_iters, eps, norm_eps):
    streams = x.shape[-2]
    flat = _accum(x.flatten(-2))
    mixes = F.linear(flat, fn.to(flat.dtype))
    mixes = mixes * torch.rsqrt(flat.square().mean(-1, keepdim=True) + norm_eps)
    pre, post, comb = mixes.split((streams, streams, streams**2), dim=-1)
    pre_bias, post_bias, comb_bias = base.split((streams, streams, streams**2))
    pre = torch.sigmoid(pre * scale[0] + pre_bias) + eps
    post = 2 * torch.sigmoid(post * scale[1] + post_bias)
    comb = (comb * scale[2] + comb_bias).unflatten(-1, (streams, streams))
    comb = comb.softmax(dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


def hc_pre(x, weights):
    return (_accum(x) * weights.unsqueeze(-1)).sum(-2).to(x.dtype)


def hc_post(streams, branch, post, comb):
    # comb[..., i, j] is the contribution from old stream i to new stream j.
    residual = torch.matmul(comb.transpose(-1, -2), _accum(streams))
    return (residual + post.unsqueeze(-1) * branch.unsqueeze(-2)).to(branch.dtype)


def _rope_angles(config, ratio, length, device, start=0):
    dim = config.rope_head_dim
    base = config.compress_rope_theta if ratio else config.rope_theta
    half = torch.arange(dim // 2, device=device, dtype=torch.float32)
    inverse_freq = base ** (-2 * half / dim)
    if ratio and config.original_seq_len:
        def boundary(rotations):
            return dim * math.log(config.original_seq_len / (2 * math.pi * rotations)) / (2 * math.log(base))

        low = max(math.floor(boundary(config.beta_fast)), 0)
        high = min(math.ceil(boundary(config.beta_slow)), dim - 1)
        ramp = ((half - low) / max(high - low, 0.001)).clamp(0, 1)
        inverse_freq = inverse_freq * (1 - ramp + ramp / config.rope_factor)
    positions = torch.arange(start, start + length, device=device, dtype=torch.float32)
    return torch.outer(positions, inverse_freq)


def apply_rotary_emb(x, angles, inverse=False):
    """Rotate pairs in the tail of a [B,T,D] or [B,T,H,D] tensor."""
    width = angles.shape[-1] * 2
    if not width:
        return x
    prefix, rotary = x.split((x.shape[-1] - width, width), dim=-1)
    pairs = _accum(rotary).unflatten(-1, (-1, 2))
    even, odd = pairs.unbind(-1)
    angles = angles if x.ndim == 3 else angles[:, None]
    cosine = angles.cos()
    sine = (-angles if inverse else angles).sin()
    rotated = torch.stack((even * cosine - odd * sine, even * sine + odd * cosine), dim=-1)
    return torch.cat((prefix, rotated.flatten(-2).to(x.dtype)), dim=-1)


def get_window_topk_idxs(window_size, batch, length, device, start=0, end=None):
    positions = torch.arange(start, length if end is None else end, device=device)[:, None]
    offsets = torch.arange(min(window_size, length), device=device)
    indices = (positions + 1 - window_size).clamp_min(0) + offsets
    return indices.masked_fill((indices > positions) | (indices >= length), -1).expand(batch, -1, -1)


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    """Gather selected KV rows; each is both key and value. Sink value is zero."""
    batch = torch.arange(q.shape[0], device=q.device)[:, None, None]
    selected = _accum(kv[batch, topk_idxs.long().clamp_min(0)])
    return _attend_selected(q, selected, attn_sink, topk_idxs, softmax_scale)


def _attend_selected(q, selected, attn_sink, topk_idxs, softmax_scale):
    selected = _accum(selected)
    if q.dtype == torch.bfloat16:
        # The release rounds the online softmax's unnormalized value weights
        # to BF16 before the value product. The denominator stays in FP32.
        running_max = torch.full_like(q[..., :1], -1e30, dtype=torch.float32)
        mass = torch.zeros_like(running_max)
        weighted_values = torch.zeros_like(q, dtype=torch.float32)
        for values, ids in zip(selected.split(64, dim=2), topk_idxs.split(64, dim=-1), strict=True):
            scores = (q.float() @ values.transpose(-2, -1)) * softmax_scale
            scores = scores.masked_fill(ids.unsqueeze(2) < 0, -torch.inf)
            next_max = torch.cat((running_max, scores), dim=-1).amax(-1, keepdim=True)
            adjust = (running_max - next_max).exp()
            weights = (scores - next_max).exp()
            mass = mass * adjust + weights.sum(dim=-1, keepdim=True)
            weighted_values = weighted_values * adjust + weights.to(q.dtype).float() @ values
            running_max = next_max
        sink = attn_sink.view(1, 1, -1, 1)
        row_max = torch.where((topk_idxs >= 0).any(-1)[:, :, None, None], running_max, sink)
        return (weighted_values / (mass + (sink - row_max).exp())).to(q.dtype)
    logits = torch.einsum("bthd,btkd->bthk", _accum(q), selected) * softmax_scale
    logits = logits.masked_fill(topk_idxs[:, :, None] < 0, -torch.inf)
    sink = attn_sink.view(1, 1, -1, 1).expand(*logits.shape[:-1], 1)
    weights = torch.cat((logits, sink), dim=-1).softmax(dim=-1)[..., :-1]
    return torch.einsum("bthk,btkd->bthd", weights, selected).to(q.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        work = _accum(x)
        scaled = work * torch.rsqrt(work.square().mean(-1, keepdim=True) + self.eps)
        return (scaled * self.weight).to(x.dtype)


class Compressor(nn.Module):
    def __init__(self, config, ratio):
        super().__init__()
        self.ratio = ratio
        self.wkv = nn.Linear(config.dim, config.head_dim, bias=False,
                             dtype=torch.float32 if ratio > 1 else None)
        self.norm = RMSNorm(config.head_dim, config.norm_eps)
        if ratio > 1:
            self.wgate = nn.Linear(config.dim, config.head_dim, bias=False, dtype=torch.float32)

    def forward(self, x):
        if self.ratio == 1:
            return self.norm(self.wkv(x))
        # An unfinished trailing group is never causally visible.
        used = x.size(1) // self.ratio * self.ratio
        inputs = _accum(x[:, :used]).unflatten(1, (-1, self.ratio))
        values = F.linear(inputs, self.wkv.weight.to(inputs.dtype))
        scores = F.linear(inputs, self.wgate.weight.to(inputs.dtype))
        pooled = (values * scores.softmax(dim=2)).sum(dim=2)
        return self.norm(pooled.to(x.dtype))


def _candidate_block_ids(scores, counts, top_blocks, block_size):
    """Return selected block IDs; -1 fills unused columns for short prefixes."""
    padded = F.pad(scores, (0, -scores.size(-1) % block_size), value=-torch.inf)
    blocks = padded.unflatten(-1, (-1, block_size)).amax(dim=-1)
    block_ids = torch.arange(blocks.size(-1), device=scores.device)
    blocks.masked_fill_(block_ids == (counts - 1) // block_size, torch.inf)
    best = blocks.topk(min(top_blocks, blocks.size(-1)), sorted=False)
    return best.indices.masked_fill(best.values == -torch.inf, -1).int()


def _index_scores(q, weights, keys):
    # Full Mode uses the same keys for all queries in a tile. Reindex Mode
    # gathers each query's candidate keys. Neither builds [B,T,H,T].
    if keys.ndim == 3:
        dot = torch.einsum("bqhd,bkd->bqhk", q, keys.to(q.dtype))
    else:
        dot = torch.einsum("bqhd,bqkd->bqhk", q, keys.to(q.dtype))
    activated = dot.relu_()
    if torch.is_grad_enabled():
        # ReLU backward needs its positive mask even when a learned head weight is negative.
        return (activated * weights.unsqueeze(-1)).sum(dim=2)
    return activated.mul_(weights.unsqueeze(-1)).sum(dim=2)


def _index_query_and_weights(x, qr, angles, wq_b, weights_proj, cfg):
    q = F.linear(qr, wq_b).unflatten(-1, (cfg.index_n_heads, cfg.index_head_dim))
    q = apply_rotary_emb(q, angles)
    if cfg.attention_qdq:
        q = attention_qdq(q, "index")
    # BF16 dot products, head weights and reductions preserve ties in the released ranking.
    if q.dtype != torch.bfloat16:
        q = _accum(q)
    weights = F.linear(x, weights_proj).to(q.dtype) * (cfg.index_head_dim**-0.5 * cfg.index_n_heads**-0.5)
    return q, weights


class Indexer(nn.Module):
    def __init__(self, config, layer_id):
        super().__init__()
        self.config = config
        self.layer_id = layer_id
        self.wq_b = nn.Linear(config.q_lora_rank, config.index_n_heads * config.index_head_dim, bias=False)
        self.weights_proj = nn.Linear(config.dim, config.index_n_heads, bias=False)
        if layer_id in config.kv_source_layers:
            self.wk = nn.Linear(config.head_dim, config.index_head_dim, bias=False)
            self.k_norm = RMSNorm(config.index_head_dim, config.norm_eps)

    def _score_rows(self, x, qr, angles, keys, query_start, candidates):
        cfg = self.config
        q, weights = _index_query_and_weights(x, qr, angles, self.wq_b.weight, self.weights_proj.weight, cfg)
        batch, width = x.shape[:2]
        key_count = keys.size(1)
        ratio = cfg.compress_ratios[self.layer_id]
        positions = torch.arange(query_start, query_start + width, device=x.device)
        # Queries in the final padded shard cannot make a partial compressor
        # group eligible or address the padded tail of a candidate block.
        counts = ((positions[:, None] + 1) // ratio).clamp_max(key_count)

        # Keep one complete score row per query in this tile. Running topk on
        # the original key axis preserves PyTorch's tie choices (including
        # ties of zero scores); merging per-key-tile top-k lists can change them.
        key_chunk = cfg.index_key_chunk_size
        if candidates is None:
            scores = q.new_full((batch, width, key_count), -torch.inf)
            visible = min(key_count, (query_start + width) // ratio)
            for k in range(0, visible, key_chunk):
                stop = min(k + key_chunk, visible)
                tile = _index_scores(q, weights, keys[:, k:stop])
                unreachable = torch.arange(k, stop, device=x.device) >= counts
                scores[:, :, k:stop] = tile.masked_fill_(unreachable, -torch.inf)
        else:
            # Gather at most key_chunk candidate positions per query and score
            # only that pool. Scatter into absolute positions for the final topk.
            block_size = cfg.candidate_block_size
            batch_ids = torch.arange(batch, device=x.device)[:, None, None]
            pool_size = candidates.size(-1) * block_size
            # Every invalid slot writes the same -inf into the spare column.
            # A separate column prevents padded slots from overwriting key 0.
            scatter_scores = q.new_full((batch, width, key_count + 1), -torch.inf)
            scores = scatter_scores[..., :key_count]
            for offset in range(0, pool_size, key_chunk):
                slots = torch.arange(offset, min(offset + key_chunk, pool_size), device=x.device)
                ids = candidates.index_select(-1, slots // block_size).long() * block_size
                ids += slots % block_size
                valid = (ids >= 0) & (ids < counts)
                tile = _index_scores(q, weights, keys[batch_ids, ids.clamp(0, key_count - 1)])
                scatter_scores.scatter_(-1, ids.masked_fill(~valid, key_count),
                                         tile.masked_fill_(~valid, -torch.inf))
        return scores, counts

    @torch.no_grad()
    def forward(self, x, qr, angles, shared_attn, seq=None):
        # Routing stays discrete. SFT scores the selected entries again for its auxiliary loss.
        cfg = self.config
        keys = shared_attn["index_k"]
        length = x.size(1)
        query_start = seq.start if seq is not None else 0
        total_length = seq.total_length if seq is not None else length
        topk = min(cfg.index_topk, keys.size(1))
        selected = torch.empty((x.size(0), length, topk), dtype=torch.int32, device=x.device)
        source = self.layer_id == cfg.candidate_source_layer
        reuse_candidates = 0 <= cfg.candidate_source_layer < self.layer_id
        if source:
            nblocks = (keys.size(1) + cfg.candidate_block_size - 1) // cfg.candidate_block_size
            nblocks = min(cfg.candidate_topk_blocks, nblocks)
            shared_attn["candidate_blocks"] = selected.new_empty((x.size(0), length, nblocks))
        for start in range(0, length, cfg.attention_query_chunk_size):
            stop = min(start + cfg.attention_query_chunk_size, length)
            candidates = shared_attn["candidate_blocks"][:, start:stop] if reuse_candidates else None
            scores, counts = self._score_rows(x[:, start:stop], qr[:, start:stop], angles[start:stop],
                                              keys, query_start + start, candidates)
            if source:
                shared_attn["candidate_blocks"][:, start:stop] = _candidate_block_ids(
                    scores, counts, cfg.candidate_topk_blocks, cfg.candidate_block_size)
            indices = scores.topk(topk, sorted=False).indices.sort(dim=-1).values
            eligible = scores.gather(-1, indices) > -torch.inf
            selected[:, start:stop] = torch.where(eligible, indices + total_length, -1).int()
            del scores
        return selected


def _tile_indices(global_ids, start, stop, total_length, window_size, query_start=0):
    """Translate global positions to [left SWA halo, local KV, shared main KV]."""
    local = get_window_topk_idxs(window_size, global_ids.size(0), total_length, global_ids.device,
                                 query_start + start, query_start + stop)
    halo_length = min(query_start, window_size - 1)
    bank_start = query_start - halo_length
    if bank_start:
        local = (local - bank_start).clamp_min(-1)
    if not global_ids.size(-1):
        return local
    # Keep routes absolute in shared_attn. Every Reuse consumer owns its
    # own local KV and retains the same global main-KV positioning convention.
    selected = global_ids[:, start:stop]
    bank_offset = halo_length + global_ids.size(1) - total_length
    if bank_offset:
        selected = torch.where(selected >= 0, selected + bank_offset, -1)
    return torch.cat((local, selected), dim=-1)


def _project_tile(qr, selected, indices, angles, sink, wq, wo_a, wo_b, cfg):
    q = F.linear(qr, wq).unflatten(-1, (cfg.n_heads, cfg.head_dim))
    q = apply_rotary_emb(q, angles)
    attended = _attend_selected(q, selected, sink, indices, cfg.head_dim ** -0.5)
    attended = apply_rotary_emb(attended, angles, inverse=True)
    grouped = attended.reshape(qr.size(0), qr.size(1), cfg.o_groups, -1)
    if cfg.attention_qdq:
        grouped = attention_qdq(grouped, "fp8")
    weights = wo_a.reshape(cfg.o_groups, cfg.o_lora_rank, -1)
    low_rank = torch.einsum("btgd,grd->btgr", grouped, weights)
    return F.linear(low_rank.flatten(-2), wo_b)


class _ChunkedAttention(torch.autograd.Function):
    """Recompute a query tile at a time and scatter its gradients into one KV bank.

    The normal reference keeps per-head Q/O and gathered KVs in the graph.
    Saving those at 512K would be prohibitive. This first-order training path
    saves only the low-rank queries, shared indexed bank, routes and weights.
    """

    @staticmethod
    def forward(ctx, qr, kv, global_ids, angles, sink, wq, wo_a, wo_b, cfg, total_length, query_start):
        ctx.save_for_backward(qr, kv, global_ids, angles, sink, wq, wo_a, wo_b)
        ctx.cfg = cfg
        ctx.total_length = total_length
        ctx.query_start = query_start
        batch, length = qr.shape[:2]
        batch_ids = torch.arange(batch, device=qr.device)[:, None, None]
        output = qr.new_empty((batch, length, wo_b.size(0)))
        for start in range(0, length, cfg.attention_query_chunk_size):
            stop = min(start + cfg.attention_query_chunk_size, length)
            ids = _tile_indices(global_ids, start, stop, total_length, cfg.window_size, query_start)
            selected = kv[batch_ids, ids.clamp_min(0)]
            output[:, start:stop] = _project_tile(qr[:, start:stop], selected, ids, angles[start:stop],
                                                   sink, wq, wo_a, wo_b, cfg)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        qr, kv, global_ids, angles, sink, wq, wo_a, wo_b = ctx.saved_tensors
        cfg = ctx.cfg
        batch, length = qr.shape[:2]
        batch_ids = torch.arange(batch, device=qr.device)[:, None, None]
        grad_qr = torch.empty_like(qr)
        weights = [v.detach().requires_grad_() for v in (sink, wq, wo_a, wo_b)]
        # Repeated KV indices and shared parameter contributions require sums
        # across tiles. Accumulate in FP32 for BF16 and preserve FP64 tests.
        accum_dtype = torch.float32 if kv.dtype in (torch.float16, torch.bfloat16) else kv.dtype
        grad_kv = torch.zeros(kv.shape, device=kv.device, dtype=accum_dtype)
        grads = [torch.zeros_like(w, dtype=torch.promote_types(w.dtype, accum_dtype)) for w in weights]
        for start in range(0, length, cfg.attention_query_chunk_size):
            stop = min(start + cfg.attention_query_chunk_size, length)
            ids = _tile_indices(global_ids, start, stop, ctx.total_length, cfg.window_size, ctx.query_start)
            rows = ids.clamp_min(0)
            # Gather as an independent leaf so autograd never allocates a
            # full bank gradient per tile. Preserve the selected value dtype
            # through recomputation, as in the unchunked reference.
            selected = kv[batch_ids, rows].detach().requires_grad_()
            queries = qr[:, start:stop].detach().requires_grad_()
            def project(q, z, *params, tile_ids=ids, freqs=angles[start:stop]):
                return _project_tile(q, z, tile_ids, freqs, *params, cfg)

            dq, dz, *dw = explicit_vjp(project, (queries, selected, *weights), grad_output[:, start:stop])
            grad_qr[:, start:stop] = dq
            flat_rows = (batch_ids * kv.size(1) + rows).reshape(-1)
            grad_kv.flatten(0, 1).index_add_(0, flat_rows, dz.reshape(-1, kv.size(-1)).to(accum_dtype))
            for dest, update in zip(grads, dw):
                dest.add_(update)
            del dq, dz, dw
        weight_grads = [g.to(w.dtype) for g, w in zip(grads, weights)]
        return grad_qr, grad_kv.to(kv.dtype), None, None, *weight_grads, None, None, None


def _project_in_chunks(project, x, angles, chunk):
    if x.size(1) <= chunk:
        return project(x, angles)
    parts = []
    for inputs, freqs in zip(x.split(chunk, dim=1), angles.split(chunk), strict=True):
        if torch.is_grad_enabled():
            part = checkpoint(project, inputs, freqs, use_reentrant=False, preserve_rng_state=False)
        else:
            part = project(inputs, freqs)
        parts.append(part)
    return tuple(torch.cat(outputs, dim=1) for outputs in zip(*parts, strict=True))


def _indexer_training_tiles(x, qr, angles, kv, global_ids, mask, wq_b, sink, cfg, total_length, query_start):
    """Yield supervised queries, their selected main rows and their detached main-attention targets."""
    for start in range(0, x.size(1), cfg.attention_query_chunk_size):
        stop = min(start + cfg.attention_query_chunk_size, x.size(1))
        routes = global_ids[:, start:stop]
        rows, offsets = torch.where(mask[:, start:stop] & ((routes >= 0).sum(-1) > 1))
        if not rows.numel():
            continue
        positions = offsets + start
        main_ids = routes[rows, offsets] - total_length
        indices = _tile_indices(global_ids, start, stop, total_length, cfg.window_size, query_start)[rows, offsets]
        tile_qr, freqs = qr[rows, positions], angles[positions]
        with torch.no_grad():
            query = F.linear(tile_qr, wq_b).unflatten(-1, (cfg.n_heads, cfg.head_dim))
            query = apply_rotary_emb(query.unsqueeze(0), freqs)[0]
            values = kv[rows[:, None], indices.clamp_min(0).long()]
            logits = (_accum(query) @ _accum(values).transpose(1, 2)) * cfg.head_dim**-0.5
            logits.masked_fill_(indices[:, None, :] < 0, -torch.inf)
            # Retain each head's relative attention mass on main entries when aggregating heads.
            log_z = torch.logaddexp(logits.logsumexp(-1), sink)
            log_target = (logits[..., -main_ids.size(1):] - log_z.unsqueeze(-1)).logsumexp(1).log_softmax(-1)
            del values, logits, query
        yield rows, main_ids, log_target, x[rows, positions], tile_qr, freqs


def _selected_indexer_kl(tile_x, tile_qr, freqs, selected_keys, main_ids, log_target, wq_b, weights_proj, cfg):
    q, weights = _index_query_and_weights(tile_x.unsqueeze(0), tile_qr.unsqueeze(0), freqs, wq_b, weights_proj, cfg)
    scores = _accum(_index_scores(q, weights, selected_keys.unsqueeze(0))[0])
    invalid = main_ids < 0
    log_student = scores.masked_fill(invalid, -torch.inf).log_softmax(-1)
    return (log_target.exp() * (log_target.masked_fill(invalid, 0) - log_student.masked_fill(invalid, 0))).sum()


def _indexer_kl_sum(x, qr, angles, kv, keys, global_ids, mask, main_wq, sink, index_wq,
                    weights_proj, cfg, total_length, query_start):
    loss = _accum(keys[:, :0]).sum()
    for rows, ids, target, tile_x, tile_qr, freqs in _indexer_training_tiles(
            x, qr, angles, kv, global_ids, mask, main_wq, sink, cfg, total_length, query_start):
        selected_keys = keys[rows[:, None], ids.clamp_min(0).long()]
        loss = loss + _selected_indexer_kl(tile_x, tile_qr, freqs, selected_keys, ids, target,
                                           index_wq, weights_proj, cfg)
    return loss


class _ChunkedIndexerKL(torch.autograd.Function):
    """Save each full bank once for offload and accumulate selected-key gradients in one buffer."""
    @staticmethod
    def forward(ctx, x, qr, angles, kv, keys, global_ids, mask, main_wq, sink, index_wq,
                weights_proj, cfg, total_length, query_start):
        ctx.save_for_backward(x, qr, angles, kv, keys, global_ids, mask, main_wq, sink, index_wq, weights_proj)
        ctx.layout = (cfg, total_length, query_start)
        return _indexer_kl_sum(x, qr, angles, kv, keys, global_ids, mask, main_wq, sink, index_wq,
                               weights_proj, cfg, total_length, query_start)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss):
        x, qr, angles, kv, keys, global_ids, mask, main_wq, sink, index_wq, weights_proj = ctx.saved_tensors
        cfg, total_length, query_start = ctx.layout
        accum_dtype = torch.promote_types(keys.dtype, torch.float32)
        # CP can gather a token-major bank and expose it as a transposed [B,M,D] view.
        # A contiguous gradient bank lets flattened index_add_ always update its storage.
        grad_keys = torch.zeros(keys.shape, dtype=accum_dtype, device=keys.device)
        params = [p.detach().requires_grad_() for p in (index_wq, weights_proj)]
        grad_params = None
        for rows, ids, target, tile_x, tile_qr, freqs in _indexer_training_tiles(
                x, qr, angles, kv, global_ids, mask, main_wq, sink, cfg, total_length, query_start):
            key_rows = ids.clamp_min(0).long()
            # Gather outside autograd. Autograd sees only this tile's keys, while repeated rows
            # across queries, tiles and examples accumulate into the owning shared indexer K.
            selected_keys = keys[rows[:, None], key_rows].detach().requires_grad_()
            with torch.enable_grad():
                loss = _selected_indexer_kl(tile_x, tile_qr, freqs, selected_keys, ids, target, *params, cfg)
                dk, *dp = torch.autograd.grad(loss, (selected_keys, *params), grad_loss)
            flat_rows = (rows[:, None] * keys.size(1) + key_rows).reshape(-1)
            grad_keys.flatten(0, 1).index_add_(0, flat_rows, dk.reshape(-1, keys.size(-1)).to(accum_dtype))
            if grad_params is None:
                grad_params = [torch.zeros_like(p, dtype=accum_dtype) for p in params]
            for dest, update in zip(grad_params, dp):
                dest.add_(update)
        # Preserve the CP key-gather backward even on a rank with zero eligible queries.
        weight_grads = (None, None) if grad_params is None else tuple(
            grad.to(p.dtype) for grad, p in zip(grad_params, params))
        return (None, None, None, None, grad_keys.to(keys.dtype), None, None, None, None,
                *weight_grads, None, None, None)


class Attention(nn.Module):
    """One CSA2 (or SWA-only) layer. Weight names follow inference/model.py."""
    def __init__(self, layer_id, config):
        super().__init__()
        self.config = config
        self.layer_id = layer_id
        self.ratio = config.compress_ratios[layer_id]
        self.wq_a = nn.Linear(config.dim, config.q_lora_rank, bias=False)
        self.q_norm = RMSNorm(config.q_lora_rank, config.norm_eps)
        self.wq_b = nn.Linear(config.q_lora_rank, config.n_heads * config.head_dim, bias=False)
        self.wkv = nn.Linear(config.dim, config.head_dim, bias=False)
        self.kv_norm = RMSNorm(config.head_dim, config.norm_eps)
        self.attn_sink = nn.Parameter(torch.zeros(config.n_heads, dtype=torch.float32))
        group_dim = config.n_heads // config.o_groups * config.head_dim
        self.wo_a = nn.Linear(group_dim, config.o_groups * config.o_lora_rank, bias=False)
        self.wo_b = nn.Linear(config.o_groups * config.o_lora_rank, config.dim, bias=False)
        self.compressor = Compressor(config, self.ratio) if layer_id in config.kv_source_layers else None
        self.indexer = Indexer(config, layer_id) if layer_id in config.index_source_layers else None

    def _query_and_local_kv(self, x, angles):
        qr = self.q_norm(self.wq_a(x))
        kv = apply_rotary_emb(self.kv_norm(self.wkv(x)), angles)
        if self.config.attention_qdq:
            kv = attention_qdq(kv, "fp8")
        return qr, kv

    def _main_and_index_k(self, x, angles, *, train_indexer):
        latent = self.compressor(x)
        group_angles = angles[::self.ratio]
        # The indexer consumes latent before main KV receives RoPE.
        with torch.set_grad_enabled(torch.is_grad_enabled() and train_indexer):
            index_k = self.indexer.k_norm(self.indexer.wk(latent.detach()))
            index_k = apply_rotary_emb(index_k, group_angles)
        main_kv = apply_rotary_emb(latent, group_angles)
        if self.config.attention_qdq:
            index_k = attention_qdq(index_k, "index")
            main_kv = attention_qdq(main_kv, "main_kv")
        return main_kv, index_k

    def _indexer_loss_sum(self, x, qr, angles, kv, keys, global_ids, mask, total_length, query_start):
        # Differentiate only indexer K, query projection and head weights.
        compute = _ChunkedIndexerKL.apply if x.size(1) > self.config.attention_query_chunk_size else _indexer_kl_sum
        return compute(x.detach(), qr.detach(), angles, kv.detach(), keys, global_ids, mask,
                       self.wq_b.weight.detach(), self.attn_sink.detach(),
                       self.indexer.wq_b.weight, self.indexer.weights_proj.weight,
                       self.config, total_length, query_start)

    def forward(self, x, shared_attn, seq=None):
        cfg = self.config
        length = x.size(1)
        total_length = seq.total_length if seq is not None else length
        query_start = seq.start if seq is not None else 0
        distributed = seq is not None and seq.size > 1
        if distributed and (length != seq.local_length or (self.ratio and query_start % self.ratio)):
            raise ValueError("CSA2 requires a local token shard aligned to the compressor groups")
        angles = _rope_angles(cfg, self.ratio, length, x.device, query_start)
        qr, kv = _project_in_chunks(self._query_and_local_kv, x, angles, cfg.block_chunk_size)
        if distributed:
            # Rank zero's empty halo also participates in reverse communication.
            kv = torch.cat((left_halo(kv, cfg.window_size - 1, seq), kv), dim=1)
        global_ids = torch.empty((x.size(0), length, 0), dtype=torch.int32, device=x.device)
        if self.ratio and total_length >= self.ratio:
            train_indexer = "indexer_query_mask" in shared_attn
            if self.compressor is not None:
                # Align tiles to complete compressor groups including at an odd tail.
                used = length - length % self.ratio
                chunk = max(1, cfg.block_chunk_size // self.ratio) * self.ratio
                main, keys = _project_in_chunks(
                    partial(self._main_and_index_k, train_indexer=train_indexer), x[:, :used], angles[:used], chunk)
                if distributed:
                    # Trim before Top-K: extra columns can change tie selection.
                    # The gather's backward returns all consumer contributions
                    # to the rank that produced the corresponding compressor row.
                    groups = total_length // self.ratio
                    main = gather_tokens(main, seq)[:, :groups]
                    keys = gather_tokens(keys, seq)[:, :groups]
                shared_attn["compress_kv"], shared_attn["index_k"] = main, keys
            if self.indexer is not None:
                shared_attn["topk_idxs"] = self.indexer(x, qr, angles, shared_attn, seq)
            global_ids = shared_attn["topk_idxs"]
            kv = torch.cat((kv, shared_attn["compress_kv"]), dim=1)
            if train_indexer and self.indexer is not None:
                loss = self._indexer_loss_sum(x, qr, angles, kv, shared_attn["index_k"], global_ids,
                                              shared_attn["indexer_query_mask"], total_length, query_start)
                shared_attn["indexer_loss_sum"] = shared_attn["indexer_loss_sum"] + loss

        if length > cfg.attention_query_chunk_size:
            return _ChunkedAttention.apply(qr, kv, global_ids, angles, self.attn_sink,
                                           self.wq_b.weight, self.wo_a.weight, self.wo_b.weight, cfg,
                                           total_length, query_start)
        indices = _tile_indices(global_ids, 0, length, total_length, cfg.window_size, query_start)
        q = self.wq_b(qr).unflatten(-1, (cfg.n_heads, cfg.head_dim))
        q = apply_rotary_emb(q, angles)
        attended = sparse_attn(q, kv, self.attn_sink, indices, cfg.head_dim ** -0.5)
        attended = apply_rotary_emb(attended, angles, inverse=True)
        grouped = attended.reshape(x.size(0), length, cfg.o_groups, -1)
        if cfg.attention_qdq:
            grouped = attention_qdq(grouped, "fp8")
        weights = self.wo_a.weight.reshape(cfg.o_groups, cfg.o_lora_rank, -1)
        low_rank = torch.einsum("btgd,grd->btgr", grouped, weights)
        return self.wo_b(low_rank.flatten(-2))
