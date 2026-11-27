"""Run DeepSeek's actual block forwards against the explicit ATen backward tape."""
from dataclasses import replace
import unittest

import torch
from torch import nn

from reference.release_training import fresh_prefill, initialize_release, load_release, release_args
from tests.operator_assertions import operator_device, release_shapes
from tests.release_assertions import check_release_backward, release_path
from tests.test_operator_blocks import _config, _set_routes


class _BlockStage(nn.Module):
    """Engram and Block are consecutive calls in the released Transformer.forward."""
    def __init__(self, module, blocks):
        super().__init__()
        self.module = module
        self.layers = nn.ModuleList(blocks)

    def forward(self, h, pre, hashes, image):
        fresh_prefill(self.module, self.layers)
        for layer in self.layers:
            if layer.engram is not None:
                h = layer.engram(h, hashes, ~image)
            h, pre = layer(h, 0, pre, image)
        return torch.cat((h.flatten().float(), pre.flatten().float()))


class ReleaseBlockBackwardTests(unittest.TestCase):
    def setUp(self):
        self.device = operator_device()
        self.model, _, self.engram = load_release(release_path())
        self.cfg = replace(_config(), engram_head_dim=256 if release_shapes() else 32)
        self.args = release_args(self.model, self.cfg, max_seq_len=8)
        torch.manual_seed(1256)

    def check_module(self, module, leaves, transform=None, loss_fn=None):
        params = dict(module.named_parameters())
        inputs = {**leaves, **params}
        n = len(leaves)

        def run(*xs):
            mapped = dict(zip(params, xs[n:], strict=True))
            with torch.device(self.device):
                value = torch.func.functional_call(module, mapped, xs[:n])
            return value if transform is None else transform(value)

        check_release_backward(self, run, inputs, loss_fn=loss_fn)

    def make(self, constructor):
        with torch.device(self.device), self.model.set_dtype(torch.bfloat16):
            module = constructor()
            return initialize_release(module)

    def features(self, *shape, dtype=torch.bfloat16):
        return torch.randn(*shape, device=self.device, dtype=dtype, requires_grad=True)

    def test_expert(self):
        expert = self.make(lambda: self.model.Expert(self.args.dim, self.args.moe_inter_dim, swiglu_limit=.35))
        x = self.features(4, self.args.dim)
        routing = self.features(4, 1, dtype=torch.float32)
        self.check_module(expert, {"x": x, "routing": routing})

    def test_gate_and_moe(self):
        mask = torch.tensor([False, True, False], device=self.device)
        x = self.features(3, self.args.dim)
        gate = self.make(lambda: self.model.Gate(0, self.args))
        _set_routes(gate)
        self.check_module(gate, {"x": x, "image": mask}, transform=lambda pair: pair[0],
                          loss_fn=lambda weights: (weights[:, 0] + .25 * weights[:, 1]).sum())
        moe = self.make(lambda: self.model.MoE(0, self.args))
        _set_routes(moe.gate)
        self.check_module(moe, {"h": x.unsqueeze(0).detach().requires_grad_(), "image": mask[None]})

    def test_engram(self):
        layout = self.engram.EngramLayout.from_args(self.args)
        e = self.make(lambda: self.model.Engram(self.args, 1, layout))
        cols = (layout.max_ngram_size - 1) * layout.n_heads
        hashes = torch.randint(0, layout.num_embeddings[0], (1, 3, cols), device=self.device)
        hashes[:, 1] = hashes[:, 0]
        mask = torch.tensor([[True, False, True]], device=self.device)
        self.check_module(e, {"streams": self.features(1, 3, self.args.hc_mult, self.args.dim),
                              "ids": hashes, "text": mask})

    def test_block_stages(self):
        layout = self.engram.EngramLayout.from_args(self.args)
        # Respect the release's source->consumer order for shared states. The
        # eight blocks collectively exercise every Engram/CSA2 combination.
        groups = ((0,), (1,), (2, 3), (14,), (20, 24, 25))
        for ids in groups:
            with self.subTest(blocks=ids):
                def build():
                    return _BlockStage(self.model, [self.model.Block(i, self.args, layout) for i in ids])
                stage = self.make(build)
                for block in stage.layers:
                    _set_routes(block.ffn.gate)
                cols = (layout.max_ngram_size - 1) * layout.n_heads
                hashes = torch.randint(0, layout.num_embeddings[0], (1, 5, cols), device=self.device)
                image = torch.tensor([[False, True, False, False, True]], device=self.device)
                inputs = {"h": self.features(1, 5, self.args.hc_mult, self.args.dim),
                          "pre": self.features(1, 5, self.args.hc_mult, dtype=torch.float32),
                          "ids": hashes, "image": image}
                self.check_module(stage, inputs)
