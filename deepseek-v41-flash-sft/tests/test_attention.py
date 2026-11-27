import unittest

import torch

from reference.attention import Attention, hc_post, hc_split, sparse_attn
from reference.config import ModelArgs


class AttentionReferenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(418)
        self.config = ModelArgs.tiny()

    def test_sparse_matches_dense_attention_and_gradients(self):
        q = torch.randn(2, 3, 2, 4, dtype=torch.double, requires_grad=True)
        kv = torch.randn(2, 5, 4, dtype=torch.double, requires_grad=True)
        sink = torch.randn(2, dtype=torch.double, requires_grad=True)
        # Last row has only a sink. Different batches have different selections.
        ids = torch.tensor([[[0, 2], [4, -1], [-1, -1]],
                            [[1, -1], [4, 0], [-1, -1]]])
        sparse = sparse_attn(q, kv, sink, ids, 0.5)
        visible = (ids.unsqueeze(-1) == torch.arange(5)).any(-2)
        scores = (q @ kv.transpose(-1, -2)[:, None]) * 0.5
        masked = scores.masked_fill(~visible[:, :, None], -torch.inf)
        logits = torch.cat((masked, sink.view(1, 1, 2, 1).expand(2, 3, 2, 1)), -1)
        dense = logits.softmax(-1)[..., :-1] @ kv[:, None]
        torch.testing.assert_close(sparse, dense)
        probe = torch.randn_like(sparse)
        grads = torch.autograd.grad(sparse, (q, kv, sink), probe)
        expected = torch.autograd.grad(dense, (q, kv, sink), probe)
        for actual, reference in zip(grads, expected):
            torch.testing.assert_close(actual, reference)

    def test_ratio_two_masks_incomplete_groups(self):
        layer = Attention(1, self.config)
        x = torch.randn(1, 7, self.config.dim)
        changed = x.clone()
        changed[:, 1] += torch.randn_like(changed[:, 1])
        state = {}
        y = layer(x, state)
        self.assertEqual(state["compress_kv"].shape, (1, 3, self.config.head_dim))
        self.assertTrue(state["topk_idxs"][0, 0].eq(-1).all())
        counts = (torch.arange(7)[None, :, None] + 1) // 2
        self.assertTrue((state["topk_idxs"] < 7 + counts).all())
        torch.testing.assert_close(layer(changed, {})[:, 0], y[:, 0])
        torch.testing.assert_close(layer(x[:, :1], {}), y[:, :1])

    def test_reuse_backpropagates_to_source_kv_with_fixed_selection(self):
        cfg = self.config
        full, reindex, reuse = [Attention(i, cfg).double() for i in (2, 3, 4)]
        # Independent inputs isolate the one path from reuse to the KV source.
        x, y, z = [torch.randn(1, 6, cfg.dim, dtype=torch.double) for _ in range(3)]
        source_weight = full.compressor.wkv.weight
        probe = torch.randn_like(z)

        def objective():
            shared = {}
            full(x, shared)
            original = shared["compress_kv"]
            reindex(y, shared)
            indices = shared["topk_idxs"]
            out = reuse(z, shared)
            self.assertIs(shared["compress_kv"], original)
            self.assertIs(shared["topk_idxs"], indices)
            # Candidates may include groups not yet complete in the pinned block.
            pos = (indices - x.size(1)).clamp_min(0)
            blocks = pos // cfg.candidate_block_size
            matches = (blocks.unsqueeze(-1) == shared["candidate_blocks"].unsqueeze(-2)).any(-1)
            self.assertTrue((matches | (indices < 0)).all())
            return (out * probe).sum(), indices

        loss, baseline = objective()
        gradient, = torch.autograd.grad(loss, source_weight)
        index = torch.unravel_index(gradient.abs().argmax(), source_weight.shape)
        self.assertGreater(gradient[index].abs().item(), 1e-6)
        with torch.no_grad():
            original = source_weight[index].item()
            step = 1e-6
            source_weight[index] = original + step
            plus, plus_indices = objective()
            source_weight[index] = original - step
            minus, minus_indices = objective()
            source_weight[index] = original
        torch.testing.assert_close(plus_indices, baseline)
        torch.testing.assert_close(minus_indices, baseline)
        torch.testing.assert_close(gradient[index], (plus - minus) / (2 * step),
                                   atol=1e-7, rtol=1e-5)

    def test_mhc_full_jacobian_for_streams_predictor_scale_and_bias(self):
        # Tiny FP64 fixture verifies all three coefficient families, the RMS
        # projection, and row/column Sinkhorn normalization through autograd.
        x = torch.randn(1, 1, 2, 2, dtype=torch.double, requires_grad=True)
        fn = torch.randn(8, 4, dtype=torch.double, requires_grad=True)
        scale = torch.randn(3, dtype=torch.double, requires_grad=True)
        base = torch.randn(8, dtype=torch.double, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(
            lambda x, fn, scale, base: hc_split(x, fn, scale, base, 3, 1e-4, 1e-6),
            (x, fn, scale, base),
        ))

    def test_mhc_routes_old_streams_to_new_streams(self):
        before = torch.tensor([[[[2.0], [5.0]]]])
        comb = torch.tensor([[[[0.2, 0.8], [0.7, 0.3]]]])
        branch = torch.tensor([[[10.0]]])
        post = torch.tensor([[[0.5, 0.1]]])
        expected = torch.tensor([[[[8.9], [4.1]]]])
        torch.testing.assert_close(hc_post(before, branch, post, comb), expected)
        fn = torch.randn(8, 2)
        scales = torch.ones(3)
        pre, post, comb = hc_split(before, fn, scales, torch.zeros(8), 20, 1e-7, 1e-6)
        self.assertTrue((pre > 0).all() and (post > 0).all())
        torch.testing.assert_close(comb.sum(-1), torch.ones_like(pre), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(comb.sum(-2), torch.ones_like(pre), atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
