import copy
import unittest

import torch
from torch import nn

from reference.config import ModelArgs
from reference.engram import NgramHashState
from reference.long_context import block_forward, final_norm
from reference.model import Transformer
from reference.offload import _HostEmbedding, enable_cpu_offload


class LongBlockTests(unittest.TestCase):
    def test_checkpoint_groups_preserve_shared_kv_gradients(self):
        torch.manual_seed(27)
        cfg = ModelArgs.tiny()
        cfg.block_chunk_size = 3
        cfg.attention_query_chunk_size = 3
        cfg.checkpoint_layers = 0
        template = Transformer(cfg)
        ids = torch.tensor([[3, 5, 7, 13, 1, 9, 23, 5, 7]])

        def differentiate(model):
            logits = model(ids)
            # The last token receives KV from the preceding groups.
            logits[:, -1].square().mean().backward()
            grads = {name: p.grad.to_dense() for name, p in model.named_parameters() if p.grad is not None}
            return logits.detach(), grads

        expected, expected_grads = differentiate(copy.deepcopy(template))
        self.assertGreater(expected_grads["layers.2.attn.compressor.wkv.weight"].abs().max().item(), 0)
        for group_size in (1, 2, 3):
            with self.subTest(group_size=group_size):
                tiled = enable_cpu_offload(copy.deepcopy(template), "cpu", sparse_engram=True)
                tiled.args.checkpoint_layers = group_size
                actual, grads = differentiate(tiled)
                torch.testing.assert_close(actual, expected)
                self.assertEqual(grads.keys(), expected_grads.keys())
                for name, grad in grads.items():
                    torch.testing.assert_close(grad, expected_grads[name], msg=name)

    def test_chunked_block_gradients_with_masks_and_offload(self):
        torch.manual_seed(92)
        args = ModelArgs.tiny()
        # Run the dense Block.forward in the oracle, manually chunk the candidate.
        args.block_chunk_size = 1024
        original = Transformer(args)
        tiled = enable_cpu_offload(copy.deepcopy(original), "cpu", sparse_engram=True)
        ids = torch.tensor([[2, 17, 8, 9, 4, 21, 11], [1, 6, 5, 3, 2, 1, 5]])
        mask = ids == 9
        for model in (original, tiled):
            # Exercise the separate routing bias used for image positions.
            for block in model.layers:
                block.ffn.gate.bias_vl = nn.Parameter(torch.zeros_like(block.ffn.gate.bias),
                                                      requires_grad=False)
        expected, actual = [], []
        for model, outputs, chunked in ((original, expected, False), (tiled, actual, True)):
            hashes = model.engram_hash(ids, ~mask)
            h = model.embed(ids).unsqueeze(2).expand(-1, -1, args.hc_mult, -1)
            pre = torch.zeros(h.shape[:-1])
            pre[..., 0] = 1
            state = {}
            for block in model.layers:
                if chunked:
                    h, pre = block_forward(block, h, pre, state, hashes, mask, 3)
                else:
                    h, pre = block(h, pre, state, hashes, mask)
            hidden = final_norm(model, h, pre, 3 if chunked else ids.size(1))
            value = model.head(hidden)
            outputs.append(value.detach())
            value.square().mean().backward()
        torch.testing.assert_close(actual[0], expected[0], atol=5e-6, rtol=3e-5)
        for (name, p), (_, q) in zip(original.named_parameters(), tiled.named_parameters(), strict=True):
            self.assertEqual(p.grad is None, q.grad is None, name)
            if p.grad is not None:
                other = q.grad.to_dense() if q.grad.is_sparse else q.grad
                torch.testing.assert_close(p.grad, other, atol=5e-6, rtol=7e-5, msg=name)

    def test_hashes_at_512k_preserve_ngram_and_image_boundaries(self):
        args = ModelArgs.tiny()
        chunk = 4096
        args.block_chunk_size = chunk
        state = NgramHashState(args)
        positions = torch.arange(512 * 1024)
        ids = (positions % args.vocab_size)[None]
        mask = ((positions % chunk) != (chunk - 2))[None]
        result = state(ids, mask)
        self.assertEqual(result.shape[:2], ids.shape)
        for start in (0, chunk, 64 * chunk, ids.size(1) - chunk):
            left = max(0, start - args.engram_max_ngram_size + 1)
            stop = start + chunk
            direct = state._hash(ids[:, left:stop], mask[:, left:stop])
            torch.testing.assert_close(result[:, start:stop], direct[:, start - left:])

    def test_sparse_host_embedding_excludes_unowned_rows(self):
        original = nn.Embedding(3, 2)
        original.start_row, original.end_row = 3, 6
        table = _HostEmbedding(original, sparse_grad=True)
        table(torch.tensor([[1, 7, 3, 3]])).sum().backward()
        self.assertEqual(table.weight.grad._nnz(), 2)
        torch.testing.assert_close(table.weight.grad.coalesce().values(), torch.full((1, 2), 2.))
        table.zero_grad()
        table(torch.tensor([[0, 6]])).sum().backward()
        self.assertEqual(table.weight.grad._nnz(), 0)
