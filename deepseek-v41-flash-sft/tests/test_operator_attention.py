"""CSA2 forward and full VJP checks against independent dense reference equations."""

import math
import unittest
from dataclasses import replace

import torch
from torch.nn import functional as F

from reference.attention import Attention, Compressor, RMSNorm, apply_rotary_emb, hc_post, hc_pre
from reference.config import ModelArgs
from reference.release_training import _sparse_attn as release_sparse_attn
from tests.operator_assertions import check_operator, operator_device, release_shapes


def operator_config():
    if release_shapes():
        return replace(ModelArgs.tiny(), dim=5120, q_lora_rank=1280, n_heads=64, head_dim=512,
                       rope_head_dim=64, o_groups=8, o_lora_rank=1024, index_n_heads=32,
                       index_head_dim=128, window_size=128, index_topk=512, candidate_block_size=8,
                       candidate_topk_blocks=2048, original_seq_len=65536, n_layers=40,
                       compress_ratios=(0, 0) + (2,) * 18 + (1,) * 20,
                       kv_source_layers=(2, 8, 14, 20), candidate_source_layer=20,
                       index_source_layers=(2, 8, 14, 20, 24, 28, 32, 36))
    # Small limits make both levels of index selection prune on a short CPU row.
    return replace(ModelArgs.tiny(), original_seq_len=16, window_size=3)


def work(x):
    return x.float() if x.dtype == torch.bfloat16 else x


def norm(x, weight, eps):
    f = work(x)
    return ((f * torch.rsqrt(torch.mean(f * f, dim=-1, keepdim=True) + eps)) * weight).to(x.dtype)


def rotary_factors(cfg, ratio, length, device):
    dim = cfg.rope_head_dim
    base = cfg.compress_rope_theta if ratio else cfg.rope_theta
    frequencies = 1 / (base ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    if ratio and cfg.original_seq_len:
        def boundary(beta):
            return dim * math.log(cfg.original_seq_len / (beta * 2 * math.pi)) / (2 * math.log(base))
        low = max(0, math.floor(boundary(cfg.beta_fast)))
        high = min(dim - 1, math.ceil(boundary(cfg.beta_slow)))
        blend = ((torch.arange(dim // 2, device=device) - low) / max(.001, high - low)).clamp(0, 1)
        frequencies = frequencies * (1 - blend) + (frequencies / cfg.rope_factor) * blend
    angles = torch.arange(length, device=device)[:, None] * frequencies
    return torch.polar(torch.ones_like(angles), angles)


def rotate(x, factors):
    width = factors.size(-1) * 2
    tail = torch.view_as_complex(work(x[..., -width:]).reshape(*x.shape[:-1], -1, 2).contiguous())
    if x.ndim == 4:
        factors = factors[:, None]
    rotated = torch.view_as_real(tail * factors).flatten(-2).to(x.dtype)
    return torch.cat((x[..., :-width], rotated), dim=-1)


def compressed(module, x):
    if module.ratio == 1:
        pooled = F.linear(x, module.wkv.weight)
    else:
        # Enumerate offsets of a complete group instead of viewing a token axis
        # as [num_groups, ratio]. Uneven suffixes must have zero input gradient.
        used = x.size(1) // module.ratio * module.ratio
        pieces = [work(x[:, i:used:module.ratio]) for i in range(module.ratio)]
        by_pos = torch.stack([F.linear(p, module.wkv.weight) for p in pieces], dim=2)
        gates = torch.stack([F.linear(p, module.wgate.weight) for p in pieces], dim=2)
        pooled = (gates.softmax(dim=2) * by_pos).sum(dim=2).to(x.dtype)
    return norm(pooled, module.norm.weight, module.norm.eps)


def routing(layer, x, qr, factors, shared):
    """Dense detached scores, including newest-block pinning and absolute offsets."""
    cfg = layer.config
    indexer = layer.indexer
    q = F.linear(qr, indexer.wq_b.weight).reshape(*qr.shape[:2], cfg.index_n_heads, cfg.index_head_dim)
    q = rotate(q, factors)
    k = shared["index_k"]
    heads = torch.einsum("bthd,bmd->bthm", q, k).relu()
    weights = F.linear(x, indexer.weights_proj.weight) * (cfg.index_head_dim**-.5 * cfg.index_n_heads**-.5)
    scores = (heads * weights.unsqueeze(-1)).sum(2)
    counts = torch.arange(1, x.size(1) + 1, device=x.device)[:, None] // layer.ratio
    keys = torch.arange(k.size(1), device=x.device)
    scores.masked_fill_(keys >= counts, -torch.inf)
    block_size = cfg.candidate_block_size
    if layer.layer_id == cfg.candidate_source_layer:
        padded = F.pad(scores, (0, -scores.size(-1) % block_size), value=-torch.inf)
        blocks = padded.reshape(*padded.shape[:2], -1, block_size).amax(-1)
        latest = torch.arange(blocks.size(-1), device=x.device) == (counts - 1) // block_size
        best = blocks.masked_fill(latest, torch.inf).topk(min(cfg.candidate_topk_blocks, blocks.size(-1)))
        keep = torch.zeros_like(blocks, dtype=torch.bool).scatter(-1, best.indices, best.values > -torch.inf)
        shared["candidate_mask"] = keep.repeat_interleave(block_size, dim=-1)[..., :k.size(1)]
    elif cfg.candidate_source_layer < layer.layer_id:
        scores = scores.masked_fill(~shared["candidate_mask"], -torch.inf)
    picked = scores.topk(min(cfg.index_topk, k.size(1)), sorted=False).indices.sort(-1).values
    return torch.where(scores.gather(-1, picked) > -torch.inf, picked + x.size(1), -1).int()


def oracle(layer, x, shared):
    """No production attention, compressor, normalization or rotary functions used."""
    cfg = layer.config
    length = x.size(1)
    positions = torch.arange(length, device=x.device)
    factors = rotary_factors(cfg, layer.ratio, length, x.device)
    qr = norm(F.linear(x, layer.wq_a.weight), layer.q_norm.weight, cfg.norm_eps)
    q = F.linear(qr, layer.wq_b.weight).reshape(*x.shape[:2], cfg.n_heads, cfg.head_dim)
    q = rotate(q, factors)
    local = norm(F.linear(x, layer.wkv.weight), layer.kv_norm.weight, cfg.norm_eps)
    bank = rotate(local, factors)
    age = positions[:, None] - positions
    visible = ((age >= 0) & (age < cfg.window_size)).expand(x.size(0), -1, -1)
    if layer.ratio and length >= layer.ratio:
        if layer.compressor is not None:
            latent = compressed(layer.compressor, x)
            group_factors = factors[:latent.size(1) * layer.ratio:layer.ratio]
            shared["compress_kv"] = rotate(latent, group_factors)
            indexer = layer.indexer
            k = norm(F.linear(latent, indexer.wk.weight), indexer.k_norm.weight, cfg.norm_eps)
            shared["index_k"] = rotate(k, group_factors)
        if layer.indexer is not None:
            with torch.no_grad():
                shared["topk_idxs"] = routing(layer, x, qr, factors, shared)
        main = shared["compress_kv"]
        bank = torch.cat((bank, main), dim=1)
        main_pos = length + torch.arange(main.size(1), device=x.device)
        main_mask = (main_pos == shared["topk_idxs"][..., None]).any(-2)
        visible = torch.cat((visible, main_mask), dim=-1)

    if x.dtype == torch.bfloat16:
        # Preserve the released kernel's BF16 rounding before the value product.
        offsets = torch.arange(min(length, cfg.window_size), device=x.device)
        ids = (positions[:, None] - cfg.window_size + 1).clamp_min(0) + offsets
        ids = ids.masked_fill(ids > positions[:, None], -1).expand(x.size(0), -1, -1)
        if layer.ratio and length >= layer.ratio:
            ids = torch.cat((ids, shared["topk_idxs"]), dim=-1)
        o = release_sparse_attn(q, bank, layer.attn_sink, ids, cfg.head_dim**-.5)
    else:
        dense_bank = work(bank[:, None].expand(-1, length, -1, -1))
        logits = torch.matmul(work(q), dense_bank.transpose(-1, -2)) * cfg.head_dim**-.5
        logits = logits.masked_fill(~visible[:, :, None], -torch.inf)
        sink = layer.attn_sink.view(1, 1, -1, 1).expand(*q.shape[:-1], 1)
        probs = torch.cat((logits, sink), dim=-1).softmax(-1)[..., :-1]
        o = torch.matmul(probs, dense_bank).to(x.dtype)
    o = rotate(o, factors.conj()).reshape(*x.shape[:2], cfg.o_groups, -1)
    # Apply the block-diagonal output projection one group at a time.
    weight = layer.wo_a.weight.reshape(cfg.o_groups, cfg.o_lora_rank, -1)
    low_rank = torch.cat([F.linear(o[:, :, i], w) for i, w in enumerate(weight)], dim=-1)
    return F.linear(low_rank, layer.wo_b.weight)


def synthetic_shared(mode, cfg, batch, length, device, dtype):
    if mode not in ("reindex", "reuse"):
        return {}, {}, {}
    main = torch.randn(batch, length, cfg.head_dim, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(batch, length, cfg.index_head_dim, device=device, dtype=dtype, requires_grad=True)
    actual = {"compress_kv": main, "index_k": k}
    expected = dict(actual)
    pos = torch.arange(length, device=device)
    if mode == "reindex":
        # A pinned candidate block at each query; earlier reachable blocks can
        # be absent. Both implementations must independently apply causality.
        blocks = (pos // cfg.candidate_block_size).expand(batch, -1)[..., None]
        actual["candidate_blocks"] = blocks.int()
        expected["candidate_mask"] = (pos // cfg.candidate_block_size) == blocks
    else:
        chosen = (length + pos).expand(batch, -1)[..., None]
        actual["topk_idxs"] = expected["topk_idxs"] = chosen.int()
    return actual, expected, {"shared_main_KV": main, "shared_index_K": k}


class CSA2Operators(unittest.TestCase):
    def setUp(self):
        self.cfg = operator_config()
        self.device = operator_device()
        torch.manual_seed(2029)

    def check_modes(self, dtype):
        cfg = self.cfg
        ratio2 = cfg.kv_source_layers[0]
        source = cfg.candidate_source_layer
        reindex = next(i for i in cfg.index_source_layers if i > source)
        reuse = reindex + 1
        modes = [("swa", 0), ("full_ratio_2", ratio2), ("full_ratio_1", source),
                 ("reindex", reindex), ("reuse", reuse)]
        for mode, layer_id in modes:
            with self.subTest(mode=mode, dtype=dtype):
                layer = Attention(layer_id, cfg).to(device=self.device, dtype=dtype)
                if dtype == torch.bfloat16:
                    layer.attn_sink = torch.nn.Parameter(layer.attn_sink.float())
                    if layer.compressor is not None and layer.ratio > 1:
                        layer.compressor.wkv.float()
                        layer.compressor.wgate.float()
                x = torch.randn(1, 9, cfg.dim, device=self.device, dtype=dtype, requires_grad=True)
                actual_state, expected_state, inputs = synthetic_shared(mode, cfg, *x.shape[:2],
                                                                        self.device, dtype)
                got = layer(x, actual_state)
                expected = oracle(layer, x, expected_state)
                if layer.indexer is not None:
                    self.assertTrue(torch.equal(actual_state["topk_idxs"], expected_state["topk_idxs"]))
                inputs.update(x=x, **dict(layer.named_parameters()))
                # Indexer-only K/Q and scoring weights have no language-loss
                # derivative through the integer selection. Check every declared leaf.
                check_operator(self, got, expected, inputs)

    def test_all_attention_modes(self):
        self.check_modes(torch.float32)

    def test_bf16_attention_modes(self):
        self.check_modes(torch.bfloat16)

    def test_consumer_gradients_into_source_compressor(self):
        cfg = self.cfg
        source = cfg.candidate_source_layer
        reindex = next(i for i in cfg.index_source_layers if i > source)
        layers = [Attention(i, cfg).to(self.device) for i in (source, reindex, reindex + 1)]
        samples = [torch.randn(1, 9, cfg.dim, device=self.device, requires_grad=True) for _ in layers]
        got_state, expected_state = {}, {}
        got, expected = [], []
        for layer, x in zip(layers, samples):
            got.append(layer(x, got_state))
            expected.append(oracle(layer, x, expected_state))
        # Consumer-only objective isolates the source compressor's cross-layer path.
        leaves = {f"input{i}": x for i, x in enumerate(samples)}
        for i, layer in enumerate(layers):
            leaves.update((f"layer{i}.{n}", p) for n, p in layer.named_parameters())
        check_operator(self, torch.stack(got[1:]), torch.stack(expected[1:]), leaves)

    def test_rmsnorm_compressor_and_rotary(self):
        cfg = self.cfg
        x = torch.randn(1, 9, cfg.dim, device=self.device, requires_grad=True)
        normalization = RMSNorm(cfg.dim, cfg.norm_eps).to(self.device)
        check_operator(self, normalization(x), norm(x, normalization.weight, cfg.norm_eps),
                       {"input": x, "weight": normalization.weight})
        for ratio in (1, 2):
            with self.subTest(ratio=ratio):
                compressor = Compressor(cfg, ratio).to(self.device)
                check_operator(self, compressor(x), compressed(compressor, x),
                               {"input": x, **dict(compressor.named_parameters())})
        q = torch.randn(1, 9, cfg.n_heads, cfg.head_dim, device=self.device, requires_grad=True)
        angles = torch.randn(9, cfg.rope_head_dim // 2, device=self.device)
        factors = torch.polar(torch.ones_like(angles), angles)
        for inverse in (False, True):
            check_operator(self, apply_rotary_emb(q, angles, inverse), rotate(q, factors.conj() if inverse else factors),
                           {"queries": q})

    def test_hc_pre_and_post(self):
        cfg = self.cfg
        streams = torch.randn(1, 3, cfg.hc_mult, cfg.dim, device=self.device, requires_grad=True)
        weights = torch.randn(*streams.shape[:-1], device=self.device, requires_grad=True)
        combined = sum(streams[:, :, i] * weights[:, :, i, None] for i in range(cfg.hc_mult))
        check_operator(self, hc_pre(streams, weights), combined, {"streams": streams, "pre": weights})
        branch = torch.randn_like(streams[:, :, 0], requires_grad=True)
        post = torch.randn_like(weights, requires_grad=True)
        matrix = torch.randn(*weights.shape, cfg.hc_mult, device=self.device, requires_grad=True)
        expected = torch.stack([sum(streams[:, :, i] * matrix[:, :, i, j, None] for i in range(cfg.hc_mult))
                                + branch * post[:, :, j, None] for j in range(cfg.hc_mult)], dim=2)
        check_operator(self, hc_post(streams, branch, post, matrix), expected,
                       {"streams": streams, "branch": branch, "post": post, "comb": matrix})
