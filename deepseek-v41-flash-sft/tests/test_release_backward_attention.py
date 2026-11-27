"""The released DeepSeek CSA2 prefill forward on both sides of an explicit VJP check."""
import math
from types import SimpleNamespace
import unittest

import torch

from reference.release_training import fresh_prefill, initialize_release, load_release, release_args
from tests.operator_assertions import operator_device
from tests.test_operator_attention import operator_config
from tests.release_assertions import check_release_backward, release_path


class ReleaseCSA2Backward(unittest.TestCase):
    def setUp(self):
        self.device = operator_device()
        self.model, _, _ = load_release(release_path())
        self.cfg = operator_config()
        self.length = 9  # Includes an unfinished final pair in ratio-2 Full Mode.
        self.args = release_args(self.model, self.cfg, max_seq_len=self.length)
        torch.manual_seed(982)

    def layer(self, layer_id):
        with self.model.set_dtype(torch.bfloat16), torch.device(self.device):
            return initialize_release(self.model.Attention(layer_id, self.args))

    def input(self):
        return torch.randn(1, self.length, self.cfg.dim, device=self.device,
                           dtype=torch.bfloat16, requires_grad=True)

    def check_single(self, layer_id):
        layer = self.layer(layer_id)
        leaves = {"x": self.input(), **dict(layer.named_parameters())}
        names = tuple(layer.named_parameters())
        external = layer.compress_ratio and not layer.is_kv_source
        if external:
            leaves["source.main_kv"] = torch.randn(1, self.length, self.cfg.head_dim,
                                                    device=self.device, dtype=torch.bfloat16, requires_grad=True)
            leaves["source.index_k"] = torch.randn(1, self.length, self.cfg.index_head_dim,
                                                    device=self.device, dtype=torch.bfloat16, requires_grad=True)

        def forward(x, *params):
            with torch.device(self.device):
                fresh_prefill(self.model, [layer])
                if external:
                    state = self.model.shared_attn
                    state.compress_kv, state.index_k = params[-2:]
                    pos = torch.arange(self.length, device=x.device)
                    if layer.is_index_source:
                        # Reindex is given source candidate blocks; released code applies its own scores.
                        block = pos // self.cfg.candidate_block_size
                        state.candidates = (block[:, None] == block).unsqueeze(0)
                    else:
                        # The latest completed global KV for each query, in the concatenated bank.
                        state.topk_idxs = (self.length + pos).reshape(1, -1, 1).int()
                binding = {name: value for (name, _), value in zip(names, params[:len(names)], strict=True)}
                return torch.func.functional_call(layer, binding, (x, 0))
        check_release_backward(self, forward, leaves)

    def test_swa(self):
        self.check_single(0)

    def test_full_ratio_two(self):
        self.check_single(self.cfg.kv_source_layers[0])

    def test_full_ratio_one(self):
        self.check_single(self.cfg.candidate_source_layer)

    def test_reindex(self):
        self.check_single(next(i for i in self.cfg.index_source_layers if i > self.cfg.candidate_source_layer))

    def test_reuse(self):
        self.check_single(next(i for i in self.cfg.index_source_layers if i > self.cfg.candidate_source_layer) + 1)

    def test_release_rmsnorm_and_compressor(self):
        cfg = self.cfg
        with torch.device(self.device), self.model.set_dtype(torch.bfloat16):
            layers = [(self.model.RMSNorm(cfg.dim, cfg.norm_eps), ())]
            for layer_id in (cfg.kv_source_layers[0], cfg.candidate_source_layer):
                layers.append((self.model.Compressor(self.args, layer_id), (0,)))
        for layer, extra in layers:
            with self.subTest(operator=layer.__class__.__name__, ratio=getattr(layer, "compress_ratio", None)):
                initialize_release(layer)
                names = tuple(dict(layer.named_parameters()))
                leaves = {"x": self.input(), **dict(layer.named_parameters())}

                def forward(x, *params):
                    fresh_prefill(self.model, [layer])
                    return torch.func.functional_call(layer, dict(zip(names, params, strict=True)), (x, *extra))
                check_release_backward(self, forward, leaves)

    def test_release_rotary(self):
        shape = (1, self.length, self.cfg.n_heads, self.cfg.rope_head_dim)
        x = torch.randn(shape, dtype=torch.bfloat16, device=self.device, requires_grad=True)
        angles = torch.randn(self.length, self.cfg.rope_head_dim // 2, device=self.device)
        factors = torch.polar(torch.ones_like(angles), angles)
        for inverse in (False, True):
            with self.subTest(inverse=inverse):
                def forward(z):
                    return self.model.apply_rotary_emb(z.clone(), factors, inverse)
                check_release_backward(self, forward, {"input": x})

    def test_mhc_coefficients_and_stream_updates(self):
        # Call the actual Block methods without allocating the block's MoE.
        cfg = self.cfg
        hc = cfg.hc_mult
        block_args = SimpleNamespace(norm_eps=cfg.norm_eps, hc_eps=cfg.hc_eps,
                                     hc_mult=hc, hc_sinkhorn_iters=cfg.hc_sinkhorn_iters)
        shape = (1, self.length, hc, cfg.dim)
        h = torch.randn(shape, dtype=torch.bfloat16, device=self.device, requires_grad=True)
        n = (2 + hc) * hc
        fn = (torch.randn(n, hc * cfg.dim, device=self.device) / math.sqrt(hc * cfg.dim)).requires_grad_()
        scale = torch.ones(3, device=self.device, requires_grad=True)
        base = torch.zeros(n, device=self.device, requires_grad=True)

        def forward(x, w, s, b):
            block = self.model.Block
            pre, post, comb = block.hc_mixes(block_args, x, w, s, b)
            collapsed = block.hc_pre(block_args, x, pre)
            return block.hc_post(block_args, collapsed, x, post, comb)
        check_release_backward(self, forward, {"streams": h, "fn": fn, "scale": scale, "base": base})

    def test_floating_sparse_attention_duplicate_and_sink(self):
        cfg = self.cfg
        q = torch.randn(1, 3, cfg.n_heads, cfg.head_dim, device=self.device,
                        dtype=torch.bfloat16, requires_grad=True)
        kv = torch.randn(1, 7, cfg.head_dim, device=self.device, dtype=torch.bfloat16, requires_grad=True)
        sink = torch.randn(cfg.n_heads, device=self.device, requires_grad=True)
        ids = torch.tensor([[[1, 1, 3], [0, 3, -1], [-1, -1, -1]]], device=self.device)
        check_release_backward(self, lambda q, z, s: self.model.sparse_attn(q, z, s, ids, cfg.head_dim**-.5),
                               {"q": q, "kv": kv, "sink": sink})

    def test_sparse_attention_across_online_softmax_tiles(self):
        cfg = self.cfg
        q = torch.randn(1, 3, cfg.n_heads, cfg.head_dim, device=self.device,
                        dtype=torch.bfloat16, requires_grad=True)
        kv = torch.randn(1, 137, cfg.head_dim, device=self.device, dtype=torch.bfloat16, requires_grad=True)
        sink = torch.randn(cfg.n_heads, device=self.device, requires_grad=True)
        ids = torch.arange(137, device=self.device).expand(1, 3, -1).clone()
        ids[0, 1, :64] = -1          # Initially empty tile followed by valid KV.
        ids[0, 2, 64:] = -1          # Later empty tiles must preserve the first.
        ids[0, 0, 130] = 7           # One bank row contributes across two tiles.
        check_release_backward(self, lambda q, z, s: self.model.sparse_attn(q, z, s, ids, cfg.head_dim**-.5),
                               {"q": q, "kv": kv, "sink": sink})

    def test_consumers_differentiate_shared_source_kv(self):
        source = self.cfg.candidate_source_layer
        reindex = next(i for i in self.cfg.index_source_layers if i > source)
        layer_ids = (source, reindex, reindex + 1)
        layers = [self.layer(i) for i in layer_ids]
        leaves = {f"x_{i}": self.input() for i in layer_ids}
        names = [tuple(dict(layer.named_parameters())) for layer in layers]
        for i, layer in zip(layer_ids, layers, strict=True):
            leaves.update({f"layers.{i}.{k}": v for k, v in layer.named_parameters()})

        source_compressor_receives_gradient = []

        def forward(*args):
            with torch.device(self.device):
                fresh_prefill(self.model, layers)
                params = iter(args[len(layers):])
                result = []
                for x, layer, keys in zip(args[:len(layers)], layers, names, strict=True):
                    values = {key: next(params) for key in keys}
                    if layer is layers[0] and torch.is_grad_enabled():
                        def check_source(grad):
                            source_compressor_receives_gradient.append(bool(grad.detach().abs().amax() > 0))
                        values["compressor.wkv.weight"].register_hook(check_source)
                    result.append(torch.func.functional_call(layer, values, (x, 0)))
                # Suppress source-layer output. The source's compressor receives
                # gradients only through the two downstream reads of its bank.
                return torch.stack(result[1:])
        check_release_backward(self, forward, leaves)
        self.assertEqual(source_compressor_receives_gradient, [True])
