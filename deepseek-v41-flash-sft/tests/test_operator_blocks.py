"""Independent PyTorch oracles for DeepSeek block components.

The released-shape profile uses full hidden, attention, expert and head dimensions.
Short sequences, four routed experts and small Engram tables isolate the operators.
No checkpoint, tokenizer, or model-sized optimizer state is required.
"""
from dataclasses import replace
import math
import unittest

import torch
import torch.nn.functional as F
from torch import nn

from reference.config import ModelArgs
from reference.engram import Engram, NgramHashState
from reference.model import Block, Expert, Gate, Head, MoE
from tests.operator_assertions import check_operator, operator_device, release_shapes
from tests.test_operator_attention import oracle as attention_oracle, synthetic_shared


def _config():
    args = replace(ModelArgs.tiny(), vision_enabled=True, n_layers=40,
                   compress_ratios=(0, 0) + (2,) * 18 + (1,) * 20,
                   kv_source_layers=(2, 8, 14, 20), candidate_source_layer=20,
                   index_source_layers=(2, 8, 14, 20, 24, 28, 32, 36),
                   engram_layer_ids=(1, 14), engram_num_embeddings=(64, 64))
    if release_shapes():
        args = replace(args, dim=5120, n_heads=64, head_dim=512, q_lora_rank=1280,
                       rope_head_dim=64, o_groups=8, o_lora_rank=1024, moe_inter_dim=2304,
                       window_size=128, engram_max_ngram_size=4, engram_n_heads=8,
                       engram_head_dim=256, index_n_heads=32, index_head_dim=128,
                       index_topk=512, candidate_topk_blocks=2048, candidate_block_size=8,
                       original_seq_len=65536)
    return args


def _leaves(module, **inputs):
    inputs.update((n, p) for n, p in module.named_parameters() if p.requires_grad)
    return inputs


def _rms(x, weight, eps):
    return (x.float() / (x.float().square().mean(-1, keepdim=True) + eps).sqrt()
            * weight.float()).to(x.dtype)


def _expert(x, expert, routing=None):
    gate = (x @ expert.w1.weight.T).float()
    up = (x @ expert.w3.weight.T).float()
    if expert.limit > 0:
        gate = gate.clamp(max=expert.limit)
        up = up.clamp(min=-expert.limit, max=expert.limit)
    activated = gate * torch.sigmoid(gate) * up
    if routing is not None:
        activated = activated * routing
    return activated.to(x.dtype) @ expert.w2.weight.T


def _route(x, gate, image_mask):
    cfg = gate.args
    raw = F.softplus((x.float() @ gate.weight.float().T) / cfg.gate_temp).sqrt()
    bias = torch.where(image_mask[..., None], gate.bias_vl, gate.bias)
    # Sort the corrected scores, then weight selected IDs using uncorrected scores.
    ids = (raw + bias).argsort(descending=True, dim=-1)[..., :cfg.n_activated_experts]
    probabilities = raw.gather(-1, ids)
    return cfg.route_scale * probabilities / probabilities.sum(-1, keepdim=True), ids


def _moe(x, module, image_mask):
    flat = x.flatten(0, 1)
    weights, ids = _route(flat, module.gate, image_mask.flatten())
    rows = []
    for t in range(flat.size(0)):
        total = torch.zeros_like(flat[t], dtype=torch.float32)
        for j in range(ids.size(1)):
            expert = module.experts[ids[t, j].item()]
            total = total + _expert(flat[t:t + 1], expert, weights[t, j])[0].float()
        rows.append(total)
    return (torch.stack(rows) + _expert(flat, module.shared_experts).float()).to(x.dtype).view_as(x)


def _engram(h, ids, valid, module):
    width = h.size(-1)
    # Index each n-gram head independently to check feature concatenation order.
    features = torch.cat([module.embed.weight[ids[..., j]] for j in range(ids.size(-1))], -1)
    projected = features @ module.wkv.weight.T
    streams = []
    for s in range(h.size(-2)):
        q = _rms(h[..., s, :].float(), module.q_weight[s], module.eps)
        k = _rms(projected[..., s*width:(s+1)*width].float(), module.k_weight[s], module.eps)
        score = (q * k).sum(-1) / math.sqrt(width)
        signed_root = torch.where(score < 0, -1., 1.) * score.abs().clamp_min(1e-6).sqrt()
        gated = torch.sigmoid(signed_root) * valid
        streams.append(h[..., s, :].float() + gated[..., None] * projected[..., -width:].float())
    return torch.stack(streams, -2).to(h.dtype)


def _mix(h, block, name):
    streams = h.size(-2)
    features = h.flatten(-2).float()
    projection = features @ getattr(block, f"hc_{name}_fn").T
    coeff = projection / (features.square().mean(-1, keepdim=True) + block.args.norm_eps).sqrt()
    scale = getattr(block, f"hc_{name}_scale")
    bias = getattr(block, f"hc_{name}_base")
    eps = block.args.hc_eps
    split = 2 * streams
    pre = (coeff[..., :streams] * scale[0] + bias[:streams]).sigmoid() + eps
    post = 2 * (coeff[..., streams:split] * scale[1] + bias[streams:split]).sigmoid()
    matrix = (coeff[..., split:] * scale[2] + bias[split:]).reshape(*h.shape[:2], streams, streams)
    matrix = torch.softmax(matrix, -1) + eps
    for r in range(block.args.hc_sinkhorn_iters):
        if r:
            matrix = matrix / (matrix.sum(-1, keepdim=True) + eps)
        matrix = matrix / (matrix.sum(-2, keepdim=True) + eps)
    return pre, post, matrix


def _block(h, pre, hashes, image_mask, block, state):
    if block.engram is not None:
        h = _engram(h, hashes[:, :, block.engram.layer_hash_index], ~image_mask, block.engram)
    for name in ("attn", "ffn"):
        upcoming, post, matrix = _mix(h, block, name)
        branch_input = (h.float() * pre[..., None]).sum(-2).to(h.dtype)
        branch_input = _rms(branch_input, getattr(block, f"{name}_norm").weight, block.args.norm_eps)
        branch = attention_oracle(block.attn, branch_input, state) if name == "attn" else _moe(
            branch_input, block.ffn, image_mask)
        skip = torch.einsum("btij,btid->btjd", matrix, h.float())
        h = (skip + post[..., None] * branch.float().unsqueeze(-2)).to(h.dtype)
        pre = upcoming
    return h, pre


def _set_routes(module):
    # Keep one expert inactive and route two tokens to the same expert.
    with torch.no_grad():
        module.bias.copy_(module.bias.new_tensor([8., 4., -3., -8.]))
        module.bias_vl.copy_(module.bias.new_tensor([8., -3., 4., -8.]))


class BlockOperatorTests(unittest.TestCase):
    def setUp(self):
        self.device = operator_device()
        torch.manual_seed(20261127)
        self.cfg = _config()

    def test_token_embedding(self):
        width = self.cfg.dim
        table = nn.Embedding(16, width, device=self.device, dtype=torch.bfloat16)
        ids = torch.tensor([[1, 9, 1, 0]], device=self.device)
        onehot = F.one_hot(ids, table.num_embeddings).to(table.weight.dtype)
        check_operator(self, table(ids), onehot @ table.weight, _leaves(table))

    def test_prediction_head(self):
        vocab = 129280 if release_shapes() else self.cfg.vocab_size
        head = Head(self.cfg.dim, vocab, bias=False, device=self.device, dtype=torch.float32)
        x = torch.randn(1, 2, self.cfg.dim, device=self.device, dtype=torch.bfloat16, requires_grad=True)
        check_operator(self, head(x), x.float() @ head.weight.T, _leaves(head, x=x))

    def test_routed_swiglu_expert_bf16(self):
        cfg = replace(self.cfg, swiglu_limit=0.3)
        expert = Expert(cfg).to(device=self.device, dtype=torch.bfloat16)
        x = torch.randn(4, cfg.dim, device=self.device, dtype=torch.bfloat16, requires_grad=True)
        w = torch.tensor([[0.2], [0.8], [0.4], [0.65]], device=self.device, requires_grad=True)
        check_operator(self, expert(x, w), _expert(x, expert, w), _leaves(expert, x=x, routing=w))

    def test_router_and_moe(self):
        h = torch.randn(1, 3, self.cfg.dim, device=self.device, requires_grad=True)
        image = torch.tensor([[False, True, False]], device=self.device)
        gate = Gate(self.cfg).to(self.device)
        _set_routes(gate)
        scores, ids = gate(h[0], image[0])
        expected, selected = _route(h[0], gate, image[0])
        self.assertTrue(torch.equal(ids, selected))
        # The sum of normalized routing weights is constant. Weight the slots
        # differently to exercise the router's score Jacobian.
        check_operator(self, scores, expected, _leaves(gate, h=h),
                       loss_fn=lambda z: (z[..., 0] + z[..., 1] * .25).sum())
        moe = MoE(self.cfg).to(self.device)
        _set_routes(moe.gate)
        check_operator(self, moe(h, image), _moe(h, moe, image), _leaves(moe, h=h))

    def test_hash_ids_and_engram_gates(self):
        # Reconstruct bucket indexing with integer Python arithmetic on a small
        # deterministic layout. Visual positions reset the causal n-gram history.
        hs = NgramHashState(ModelArgs.tiny()).to(self.device)
        ids = torch.tensor([[1, 4, 7, 3, 5]], device=self.device)
        mask = torch.tensor([[True, True, False, True, True]], device=self.device)
        want = []
        primes, offsets, factors = hs.primes.tolist(), hs.offsets.tolist(), hs.multipliers.tolist()
        token_map = hs.token_map.tolist()
        raw_ids, valid = ids[0].tolist(), mask[0].tolist()
        for i in range(ids.size(1)):
            row = []
            for layer, prime_groups in enumerate(primes):
                columns = []
                hashed = 0
                live = True
                for lag in range(hs.order):
                    pos = i - lag
                    live = live and pos >= 0 and valid[pos]
                    value = token_map[raw_ids[pos]] if live else hs.pad
                    hashed ^= value * factors[layer][lag]
                    if lag:
                        for divisor in prime_groups[lag - 1]:
                            columns.append(hashed % divisor + offsets[layer][len(columns)])
                row.append(columns)
            want.append(row)
        self.assertTrue(torch.equal(hs(ids, mask), torch.tensor([want], device=self.device)))
        e = Engram(self.cfg, 1).to(self.device)
        streams = torch.randn(1, 5, self.cfg.hc_mult, self.cfg.dim, device=self.device, requires_grad=True)
        cols = (self.cfg.engram_max_ngram_size - 1) * self.cfg.engram_n_heads
        hashes = torch.randint(0, e.embed.num_embeddings, (1, 5, cols), device=self.device)
        hashes[:, 1] = hashes[:, 0]
        check_operator(self, e(streams, hashes, mask), _engram(streams, hashes, mask, e),
                       _leaves(e, streams=streams))

    def test_backbone_block_architectures(self):
        modes = [("swa", 0), ("swa", 1), ("full", 2), ("reuse_pair", 3),
                 ("full", 14), ("full", 20), ("reindex", 24), ("reuse", 25)]
        for mode, layer_id in modes:
            with self.subTest(layer_id=layer_id):
                block = Block(layer_id, self.cfg).to(self.device)
                _set_routes(block.ffn.gate)
                h = torch.randn(1, 4, self.cfg.hc_mult, self.cfg.dim, device=self.device, requires_grad=True)
                pre = torch.rand(*h.shape[:-1], device=self.device, requires_grad=True)
                image = torch.tensor([[True, False, False, True]], device=self.device)
                cols = (self.cfg.engram_max_ngram_size - 1) * self.cfg.engram_n_heads
                hashes = torch.randint(0, self.cfg.engram_num_embeddings[0], (1, 4, 2, cols),
                                       device=self.device)
                actual_state, expected_state, extras = synthetic_shared(
                    mode, self.cfg, *h.shape[:2], self.device, h.dtype)
                if mode == "reuse_pair":
                    # Ratio-two encoder bank: no complete pair at the first query.
                    main = torch.randn(1, 2, self.cfg.head_dim, device=self.device, requires_grad=True)
                    ids = torch.tensor([[[-1], [4], [4], [5]]], device=self.device, dtype=torch.int32)
                    actual_state = {"compress_kv": main, "topk_idxs": ids}
                    expected_state = dict(actual_state)
                    extras = {"shared_main_KV": main}
                actual = block(h, pre, actual_state, hashes, image)
                expected = _block(h, pre, hashes, image, block, expected_state)
                # Both the residual state and the next block's pre-mix contribute.
                def pack(out):
                    return torch.cat([value.flatten() for value in out])

                check_operator(self, pack(actual), pack(expected), _leaves(block, h=h, pre=pre, **extras))
                del actual, expected, block
