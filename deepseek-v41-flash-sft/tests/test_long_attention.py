import unittest
from dataclasses import replace
from unittest.mock import patch

import torch
from torch.nn import functional as F

from reference import attention
from reference.attention import Attention, Indexer, apply_rotary_emb
from reference.config import ModelArgs


def dense_scores(indexer, x, qr, angles, keys, position):
    cfg = indexer.config
    q = indexer.wq_b(qr).unflatten(-1, (cfg.index_n_heads, cfg.index_head_dim))
    q = apply_rotary_emb(q, angles)
    weights = indexer.weights_proj(x) * (cfg.index_n_heads * cfg.index_head_dim) ** -0.5
    scores = (torch.einsum("bthd,bkd->bthk", q, keys).relu() * weights.unsqueeze(-1)).sum(2)
    counts = (torch.arange(position + 1, position + 1 + x.size(1))[:, None]
              // cfg.compress_ratios[indexer.layer_id])
    return scores.masked_fill(torch.arange(keys.size(1)) >= counts, -torch.inf), counts


def dense_candidates(scores, counts, cfg):
    size = cfg.candidate_block_size
    padded = F.pad(scores, (0, -scores.size(-1) % size), value=-torch.inf)
    blocks = padded.unflatten(-1, (-1, size)).amax(-1)
    latest = torch.arange(blocks.size(-1)) == (counts - 1) // size
    best = blocks.masked_fill(latest, torch.inf).topk(min(cfg.candidate_topk_blocks, blocks.size(-1)))
    keep = torch.zeros_like(blocks, dtype=torch.bool).scatter(-1, best.indices, best.values > -torch.inf)
    return keep.repeat_interleave(size, dim=-1)[..., :scores.size(-1)]


def selected_positions(scores, length, k):
    chosen = scores.topk(min(k, scores.size(-1)), sorted=False).indices.sort(dim=-1).values
    return torch.where(scores.gather(-1, chosen) > -torch.inf, chosen + length, -1).int()


class LongAttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(846)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)

    def test_tiled_indexer_kl_offloads_each_bank_once_and_scatters_into_noncontiguous_keys(self):
        cfg = replace(ModelArgs.tiny(), attention_query_chunk_size=3)
        length, batch = 12, 2
        tiled, eager = Attention(2, cfg).double(), Attention(2, replace(cfg, attention_query_chunk_size=length)).double()
        eager.load_state_dict(tiled.state_dict())
        x = torch.randn(batch, length, cfg.dim, dtype=torch.float64)
        qr = torch.randn(batch, length, cfg.q_lora_rank, dtype=torch.float64)
        angles = attention._rope_angles(cfg, 1, length, x.device)
        kv = torch.randn(batch, 2 * length, cfg.head_dim, dtype=torch.float64)
        # Match the CP gather's token-major strides and send multiple queries to key zero.
        keys = torch.randn(length, batch, cfg.index_head_dim, dtype=torch.float64).transpose(0, 1).requires_grad_()
        self.assertFalse(keys.is_contiguous())
        routes = torch.stack((torch.zeros(length, dtype=torch.long), torch.arange(length)), dim=-1) + length
        routes[0, 1] = -1
        routes = routes.expand(batch, -1, -1).int()
        mask = torch.ones(batch, length, dtype=torch.bool)
        mask[1, ::3] = False
        args = x, qr, angles, kv, keys, routes, mask, length, 0
        expected = eager._indexer_loss_sum(*args)

        packed = []
        def pack(tensor):
            packed.append(tensor.data_ptr())
            return tensor.detach().clone()
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            actual = tiled._indexer_loss_sum(*args)
        for bank in (kv, keys):
            self.assertEqual(packed.count(bank.data_ptr()), 1)
        torch.testing.assert_close(actual, expected)
        eager_inputs = (keys, eager.indexer.wq_b.weight, eager.indexer.weights_proj.weight)
        tiled_inputs = (keys, tiled.indexer.wq_b.weight, tiled.indexer.weights_proj.weight)
        expected_grads = torch.autograd.grad(expected, eager_inputs)
        with patch.object(attention, "_selected_indexer_kl", wraps=attention._selected_indexer_kl) as tile_loss:
            actual_grads = torch.autograd.grad(actual, tiled_inputs)
            self.assertEqual(tile_loss.call_count, 4)
            for call in tile_loss.call_args_list:
                selected = call.args[3]
                self.assertTrue(selected.is_leaf and selected.requires_grad)
                self.assertLessEqual(selected.size(0), batch * cfg.attention_query_chunk_size)
                self.assertEqual(selected.size(1), routes.size(-1))
        for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
            self.assertGreater(expected_grad.abs().max().item(), 0)
            torch.testing.assert_close(actual_grad, expected_grad, atol=1e-10, rtol=1e-9)

    def test_cp_bank_offsets_at_all_shard_boundaries_and_padding(self):
        # Resolve each attention index to a named source row. This also probes
        # CP=16 with shorter-than-window shards and entirely padded ranks.
        window = 128
        for total in (5, 512 * 1024 - 1):
            for cp in (1, 4, 8, 16):
                length = total if cp == 1 else 2 * ((total + 2 * cp - 1) // (2 * cp))
                selected = torch.tensor([total, total + total // 2 - 1, -1]).expand(1, length, -1)
                for rank in range(cp):
                    start = rank * length
                    halo = min(start, window - 1)
                    for tile in (0, length - 1):
                        ids = attention._tile_indices(selected, tile, tile + 1, total, window, start)[0, 0]
                        swa, main = ids.split((min(window, total), 3))
                        position = start + tile
                        expected = torch.arange(max(0, position + 1 - window), min(position + 1, total))
                        actual = swa[swa >= 0] + start - halo
                        self.assertEqual(actual.tolist(), expected.tolist())
                        self.assertEqual(main.tolist(), [halo + length, halo + length + total // 2 - 1, -1])

    def test_chunked_projection_and_kv_gradients_all_modes(self):
        cfg = ModelArgs.tiny()
        tiled_cfg = replace(cfg, attention_query_chunk_size=3, index_key_chunk_size=3)
        batch, length = 2, 13
        reference = [Attention(i, cfg).double() for i in range(cfg.n_layers)]
        tiled = [Attention(i, tiled_cfg).double() for i in range(cfg.n_layers)]
        state, tiled_state = {}, {}
        x = torch.randn(batch, length, cfg.dim, dtype=torch.float64, requires_grad=True)
        tile_x = x.detach().clone().requires_grad_()
        for i, (dense, small) in enumerate(zip(reference, tiled)):
            small.load_state_dict(dense.state_dict())
            y = dense(x, state)
            with patch.object(attention, "_project_tile", wraps=attention._project_tile) as project:
                tile_y = small(tile_x, tiled_state)
                self.assertEqual(project.call_count, 5)
                self.assertTrue(all(call.args[0].size(1) <= 3 for call in project.call_args_list))
            torch.testing.assert_close(tile_y, y, atol=1e-11, rtol=1e-10)
            if i in cfg.index_source_layers:
                torch.testing.assert_close(tiled_state["topk_idxs"], state["topk_idxs"])
            x, tile_x = y, tile_y
        # The gradient to source compress_kv must include *all* downstream reads.
        probe = torch.randn_like(y)
        dense_params = [p for layer in reference for p in layer.parameters()]
        tile_params = [p for layer in tiled for p in layer.parameters()]
        expected = torch.autograd.grad(y, dense_params, probe, allow_unused=True)
        with patch.object(attention, "_project_tile", wraps=attention._project_tile) as recompute:
            actual = torch.autograd.grad(tile_y, tile_params, probe, allow_unused=True)
            self.assertEqual(recompute.call_count, 5 * cfg.n_layers)
        for a, e in zip(actual, expected):
            if e is None:
                self.assertIsNone(a)
            else:
                torch.testing.assert_close(a, e, atol=1e-11, rtol=2e-9)

    def test_bf16_attention_forward_and_backward(self):
        cfg = ModelArgs.tiny()
        bulk = Attention(2, cfg)
        tiled = Attention(2, replace(cfg, attention_query_chunk_size=3, index_key_chunk_size=2))
        bulk.bfloat16()
        tiled.bfloat16()
        # Preserve the release's explicit FP32 sink.
        for layer in (bulk, tiled):
            layer.attn_sink.data = layer.attn_sink.data.float()
        tiled.load_state_dict(bulk.state_dict())
        u = torch.randn(1, 12, cfg.dim, dtype=torch.bfloat16, requires_grad=True)
        v = u.detach().clone().requires_grad_()
        bulk_state, tiled_state = {}, {}
        y, z = bulk(u, bulk_state), tiled(v, tiled_state)
        torch.testing.assert_close(bulk_state["topk_idxs"], tiled_state["topk_idxs"])
        torch.testing.assert_close(y, z)
        g = torch.randn_like(y)
        y.backward(g)
        z.backward(g)
        for a, b in ((u.grad, v.grad), (bulk.wq_b.weight.grad, tiled.wq_b.weight.grad),
                     (bulk.compressor.wkv.weight.grad, tiled.compressor.wkv.weight.grad),
                     (bulk.attn_sink.grad, tiled.attn_sink.grad)):
            self.assertTrue(b.isfinite().all())
            # Tilewise BF16 weight gradients are accumulated in FP32.
            rel = torch.linalg.vector_norm(a.float() - b.float()) / torch.linalg.vector_norm(a.float())
            self.assertLess(rel.item(), .02)

    def test_exact_topk_on_equal_scores_and_partial_blocks(self):
        cfg = replace(ModelArgs.tiny(), attention_query_chunk_size=3, index_key_chunk_size=1)
        length = 11
        x = torch.zeros(2, length, cfg.dim)
        qr = torch.zeros(2, length, cfg.q_lora_rank)
        keys = torch.zeros(2, length, cfg.index_head_dim)
        angles = torch.zeros(length, cfg.rope_head_dim // 2)
        source, reindex = (Indexer(cfg, i) for i in (2, 3))
        scores, counts = dense_scores(source, x, qr, angles, keys, 0)
        mask = dense_candidates(scores, counts, cfg)
        shared = {"index_k": keys}
        torch.testing.assert_close(source(x, qr, angles, shared), selected_positions(scores, length, cfg.index_topk))
        got = reindex(x, qr, angles, shared)
        expected = selected_positions(scores.masked_fill(~mask, -torch.inf), length, cfg.index_topk)
        torch.testing.assert_close(got, expected)
        self.assertEqual(shared["candidate_blocks"].shape, (2, length, cfg.candidate_topk_blocks))

    @torch.no_grad()
    def test_full_and_reindex_at_last_queries_of_512k(self):
        length = 512 * 1024
        cfg = replace(ModelArgs.tiny(), attention_query_chunk_size=2, index_key_chunk_size=1024)
        start = length - 2
        source, reindex = (Indexer(cfg, i) for i in (2, 3))
        x = torch.randn(1, 2, cfg.dim)
        qr = torch.randn(1, 2, cfg.q_lora_rank)
        angles = attention._rope_angles(cfg, 1, length, x.device)[start:]
        keys = torch.randn(1, length, cfg.index_head_dim)
        score, counts = source._score_rows(x, qr, angles, keys, start, candidates=None)
        dense, expected_counts = dense_scores(source, x, qr, angles, keys, start)
        torch.testing.assert_close(counts, expected_counts)
        torch.testing.assert_close(score, dense)
        blocks = attention._candidate_block_ids(score, counts, cfg.candidate_topk_blocks, cfg.candidate_block_size)
        keep = dense_candidates(dense, counts, cfg)
        rescored, _ = reindex._score_rows(x, qr, angles, keys, start, blocks)
        expected, _ = dense_scores(reindex, x, qr, angles, keys, start)
        torch.testing.assert_close(rescored, expected.masked_fill(~keep, -torch.inf))
        # Pinning preserves the last partial block and causality excludes future slots.
        self.assertTrue(keep[0, 0, -1])
        self.assertTrue(rescored[0, 0, -1].isneginf())
        window = attention.get_window_topk_idxs(cfg.window_size, 1, length, x.device, start, length)
        torch.testing.assert_close(window[0, -1], torch.arange(length - cfg.window_size, length))


if __name__ == "__main__":
    unittest.main()
