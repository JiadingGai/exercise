"""Independent selected-set KL oracle and an optimizer step through the public SFT path."""
from dataclasses import replace
import unittest

import torch
from torch.nn import functional as F

from reference.attention import Attention, _rope_angles, apply_rotary_emb
from reference.config import ModelArgs
from reference.model import Transformer


def direct_kl(layer, x, keys, main, routes, mask):
    """Evaluate one query at a time, using the selected global entries and true SWA/sink denominator."""
    cfg = layer.config
    length = x.size(1)
    angles = _rope_angles(cfg, layer.ratio, length, x.device)
    with torch.no_grad():
        qr = layer.q_norm(layer.wq_a(x))
        q = apply_rotary_emb(layer.wq_b(qr).unflatten(-1, (cfg.n_heads, cfg.head_dim)), angles)
        local = apply_rotary_emb(layer.kv_norm(layer.wkv(x)), angles)
    student_q = layer.indexer.wq_b(qr).unflatten(-1, (cfg.index_n_heads, cfg.index_head_dim))
    student_q = apply_rotary_emb(student_q, angles)
    weights = layer.indexer.weights_proj(x.detach()) / (cfg.index_n_heads * cfg.index_head_dim)**0.5
    losses = []
    for b, t in mask.nonzero().tolist():
        ids = routes[b, t, routes[b, t] >= 0].long() - length
        if ids.numel() < 2:
            continue
        with torch.no_grad():
            window = local[b, max(0, t + 1 - cfg.window_size):t + 1]
            entries = torch.cat((window, main[b, ids]))
            logits = q[b, t] @ entries.T / cfg.head_dim**0.5
            probs = torch.cat((logits, layer.attn_sink[:, None]), dim=-1).softmax(-1)
            target = probs[:, window.size(0):-1].sum(0)
            target = target / target.sum()
        student = (student_q[b, t] @ keys[b, ids].T).relu()
        scores = (student * weights[b, t, :, None]).sum(0)
        losses.append(F.kl_div(scores.log_softmax(-1), target, reduction="sum"))
    return torch.stack(losses).sum()


class IndexerTrainingTests(unittest.TestCase):
    def test_full_and_reindex_match_independent_kl_and_preserve_routing(self):
        for chunk in (4, 32):
            with self.subTest(query_chunk=chunk):
                self.check_full_and_reindex(chunk)

    def check_full_and_reindex(self, chunk):
        torch.manual_seed(704)
        cfg = replace(ModelArgs.tiny(), index_topk=3, attention_query_chunk_size=chunk, index_key_chunk_size=3)
        full, reindex = (Attention(i, cfg).double() for i in (2, 3))
        x, y = [torch.randn(2, 14, cfg.dim, dtype=torch.double, requires_grad=True) for _ in range(2)]
        mask = torch.zeros(2, 14, dtype=torch.bool)
        mask[0, [0, 1, 5, 12, 13]] = True
        mask[1, [0, 2, 10, 13]] = True
        trained = {"indexer_query_mask": mask, "indexer_loss_sum": x.new_zeros(())}
        original = {}
        angles = _rope_angles(cfg, 1, x.size(1), x.device)
        latent = full.compressor(x).detach()
        keys = apply_rotary_emb(full.indexer.k_norm(full.indexer.wk(latent)), angles)
        for layer, inputs in ((full, x), (reindex, y)):
            # Isolate each layer's loss, including Reindex's edge to the Full key projection.
            trained["indexer_loss_sum"] = x.new_zeros(())
            baseline = layer(inputs, original)
            actual = layer(inputs, trained)
            torch.testing.assert_close(actual, baseline, atol=0, rtol=0)
            for name in ("compress_kv", "index_k", "topk_idxs", "candidate_blocks"):
                torch.testing.assert_close(trained[name], original[name], atol=0, rtol=0)
            routes = trained["topk_idxs"]
            self.assertEqual(routes.dtype, torch.int32)
            self.assertTrue((routes[:, -1] >= 0).all())
            # The last query has 14 Full candidates and 4 valid Reindex candidates for three slots.
            pool = trained["candidate_blocks"][:, -1]
            self.assertTrue((pool >= 0).all())
            self.assertGreater(pool.size(-1) * cfg.candidate_block_size, cfg.index_topk)
            expected = direct_kl(layer, inputs, keys, trained["compress_kv"], routes, mask)
            loss = trained["indexer_loss_sum"]
            torch.testing.assert_close(loss, expected, atol=1e-10, rtol=1e-9)
            params = (layer.indexer.weights_proj.weight, layer.indexer.wq_b.weight,
                      full.indexer.wk.weight, full.indexer.k_norm.weight)
            grads = torch.autograd.grad(loss, params, retain_graph=True)
            refs = torch.autograd.grad(expected, params, retain_graph=True)
            for grad, ref in zip(grads, refs, strict=True):
                torch.testing.assert_close(grad, ref, atol=1e-10, rtol=1e-9)
                self.assertGreater(grad.abs().max().item(), 0)
            isolated = (x, y, layer.wq_a.weight, layer.wq_b.weight, layer.wkv.weight,
                        layer.attn_sink, full.compressor.wkv.weight)
            self.assertTrue(all(g is None for g in torch.autograd.grad(loss, isolated, allow_unused=True)))

    def test_sft_uses_shifted_target_mask_and_averages_indexer_layers(self):
        torch.manual_seed(198)
        model = Transformer(ModelArgs.tiny())
        ids = torch.randint(model.args.vocab_size, (2, 11))
        labels = torch.full_like(ids, -100)
        labels[0, [1, 7]] = ids[0, [1, 7]]
        labels[1, 9] = ids[1, 9]
        # Three supervised predictions. Query zero contributes zero at every layer.
        mask = torch.zeros_like(ids, dtype=torch.bool)
        mask[0, [0, 6]], mask[1, 8] = True, True
        layer_losses = []

        def measure(layer, args, output):
            x, shared = args
            layer_losses.append(direct_kl(layer, x, shared["index_k"], shared["compress_kv"],
                                          shared["topk_idxs"], mask))

        handles = [block.attn.register_forward_hook(measure) for block in model.layers if block.attn.indexer]
        try:
            with torch.no_grad():
                _, _, kl = model.sft_loss(ids, labels, return_components=True)
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(len(layer_losses), 3)
        torch.testing.assert_close(kl, torch.stack(layer_losses).sum() / 9)
        labels[:, 2:] = -100
        total, ce, kl = model.sft_loss(ids, labels, return_components=True)
        self.assertEqual(kl.item(), 0.0)
        self.assertEqual(total.item(), ce.item())

    def test_default_sft_updates_scorers_and_preserves_ce_backbone_gradients(self):
        torch.manual_seed(891)
        cfg = replace(ModelArgs.tiny(), attention_query_chunk_size=3)
        model = Transformer(cfg)
        ids = torch.randint(cfg.vocab_size, (2, 17))
        labels = ids.clone()
        labels[:, :8] = -100
        labels[1, 12:] = -100
        ce_only = model.sft_loss(ids, labels, indexer_loss_weight=0)
        ce_only.backward()
        ce_grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
        self.assertFalse(any(".indexer." in name for name in ce_grads))
        self.assertGreater(ce_grads["layers.2.attn.compressor.wkv.weight"].abs().sum(), 0)
        model.zero_grad(set_to_none=True)
        total, ce, kl = model.sft_loss(ids, labels, return_components=True)
        torch.testing.assert_close(ce_only, ce, atol=0, rtol=0)
        self.assertGreater(kl.item(), 0)
        torch.testing.assert_close(total, ce + kl)
        total.backward()
        for name, p in model.named_parameters():
            if ".indexer." not in name:
                self.assertEqual(p.grad is None, name not in ce_grads, name)
                if p.grad is not None:
                    torch.testing.assert_close(p.grad, ce_grads[name], atol=1e-6, rtol=1e-5)
        scorers = {n: p for n, p in model.named_parameters() if ".indexer." in n}
        self.assertEqual(len(scorers), 10)
        before = {n: p.detach().clone() for n, p in scorers.items()}
        for name, p in scorers.items():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(p.grad.isfinite().all() and p.grad.abs().max() > 0, name)
        torch.optim.SGD(model.parameters(), lr=0.1).step()
        for name, p in scorers.items():
            self.assertFalse(torch.equal(p, before[name]), name)


if __name__ == "__main__":
    unittest.main()
