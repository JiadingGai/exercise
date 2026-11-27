import unittest

import torch

from reference.attention import Attention
from reference.attention_quant import attention_qdq
from reference.config import ModelArgs


class CacheQuantizationTests(unittest.TestCase):
    def test_index_fp4_rounds_midpoints_to_even_with_per_block_scales(self):
        # The maximum in block zero fixes its scale at 1. The second block is
        # twice as large, so each midpoint and its output also double.
        vals = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5, 6] * 4)
        expected = torch.tensor([0., 1., 1., 2., 2., 4., 4., 6.] * 4)
        x = torch.cat((vals, -2 * vals)).requires_grad_()
        out = attention_qdq(x, "index")
        torch.testing.assert_close(out, torch.cat((expected, -2 * expected)))
        probe = torch.randn_like(x)
        gradient, = torch.autograd.grad(out, x, probe)
        torch.testing.assert_close(gradient, probe)

    def test_main_kv_uses_e4m3_scales_and_fp8_uses_e8m0(self):
        x = torch.tensor([0.2, 2., 4., 9.] * 4 + [0.] * 16)
        # Main KV scale is 9/6 = 1.5. Indexer rounds that scale up to 2.
        self.assertEqual(attention_qdq(x, "main_kv")[3].item(), 9.)
        self.assertEqual(attention_qdq(x, "index")[3].item(), 8.)
        for fmt in ("index", "main_kv", "fp8"):
            self.assertTrue(torch.equal(attention_qdq(torch.zeros(7), fmt), torch.zeros(7)))
        # FP8 group max 500 gives scale 2; 250 is rounded to 256 in E4M3.
        self.assertEqual(attention_qdq(torch.tensor([500.]), "fp8").item(), 512.)

    def test_ste_preserves_gradient_from_reuse(self):
        torch.manual_seed(51)
        cfg = ModelArgs.tiny()
        cfg.attention_qdq = True
        source = Attention(2, cfg)
        reindex = Attention(3, cfg)
        reuse = Attention(4, cfg)
        shared = {}
        inputs = [torch.randn(1, 7, cfg.dim) for _ in range(3)]
        source(inputs[0], shared)
        reindex(inputs[1], shared)
        y = reuse(inputs[2], shared)
        y.square().sum().backward()
        grad = source.compressor.wkv.weight.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
