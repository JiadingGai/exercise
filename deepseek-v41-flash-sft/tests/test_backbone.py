import unittest

import torch
from torch.nn import functional as F

from reference.engram import NgramHashState
from reference.model import ModelArgs, MoE, Transformer


class BackboneTests(unittest.TestCase):
    def setUp(self):
        self.cfg = ModelArgs.tiny()
        torch.manual_seed(613)

    def test_teacher_forcing_matches_last_position_of_each_prefix(self):
        # More index heads avoid exact ReLU score ties in this prefix-equivalence fixture.
        self.cfg.index_n_heads = 16
        model = Transformer(self.cfg)
        ids = torch.randint(0, self.cfg.vocab_size, (2, 9))
        full = model(ids)
        for end in (1, 3, 5, 8):
            prefix = model(ids[:, :end])
            torch.testing.assert_close(full[:, end - 1], prefix[:, -1], atol=3e-5, rtol=1e-5)
        F.cross_entropy(full[:, :-1].flatten(0, 1), ids[:, 1:].reshape(-1)).backward()
        for p in (model.embed.weight, model.head.weight, model.layers[0].hc_attn_fn,
                  model.layers[1].engram.embed.weight, model.layers[2].attn.compressor.wkv.weight):
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().max() > 0)

    def test_moe_matches_tokenwise_routing_and_gradients(self):
        moe = MoE(self.cfg)
        x = torch.randn(2, 3, self.cfg.dim, requires_grad=True)
        fast = moe(x)
        flat = x.flatten(0, 1)
        scores = F.softplus(flat @ moe.gate.weight.T / self.cfg.gate_temp).sqrt()
        picks = (scores + moe.gate.bias).argsort(-1, descending=True)[:, :self.cfg.n_activated_experts]
        result = []
        for row, indices in enumerate(picks):
            token = flat[row:row+1]
            y = moe.shared_experts(token)
            for i in indices:
                weight = self.cfg.route_scale * scores[row, i] / scores[row, indices].sum()
                y = y + weight * moe.experts[i](token)
            result.append(y)
        expected = torch.cat(result).reshape_as(x)
        torch.testing.assert_close(fast, expected)
        for p in (x, moe.gate.weight):
            a, = torch.autograd.grad(fast.sum(), p, retain_graph=True)
            b, = torch.autograd.grad(expected.sum(), p, retain_graph=True)
            torch.testing.assert_close(a, b)

    def test_engram_bucket_order_and_left_padding(self):
        hashed = NgramHashState(self.cfg)(torch.tensor([[11, 4, 9, 11, 4]]))
        self.assertEqual(hashed[0, :, 0].tolist(), [[0, 10, 19, 45], [5, 9, 29, 45],
                                                   [5, 7, 27, 45], [1, 17, 30, 32], [5, 9, 18, 45]])


if __name__ == "__main__":
    unittest.main()
