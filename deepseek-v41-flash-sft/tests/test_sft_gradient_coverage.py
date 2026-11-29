"""End-to-end reachability of every trainable parameter tensor in full SFT."""
from dataclasses import replace
import json
import re
import unittest

import torch

from reference.config import ModelArgs
from reference.image_data import serialize_image
from reference.model import Transformer
from reference.train import create_model, example_loss
from reference.vision_smoke import fixture
from tests.release_assertions import release_path


def forty_block_config():
    # Preserve the production CED schedule, with CPU-sized matrices and tables.
    return replace(ModelArgs.tiny(), n_layers=40, compress_ratios=(0,) * 2 + (2,) * 18 + (1,) * 20,
                   kv_source_layers=(2, 8, 14, 20), index_source_layers=(2, 8, 14, 20, 24, 28, 32, 36),
                   candidate_source_layer=20, engram_layer_ids=(1, 14), engram_num_embeddings=(48, 120))


def multimodal_row(cfg):
    ids, labels, images = fixture(cfg, "cpu")
    # Multiple labeled predictions after the image exercise local/global attention
    # and naturally dispatch tokens to every expert in the reduced-width fixture.
    answer = torch.randint(3, cfg.image_token_id, (49,), generator=torch.Generator().manual_seed(73))
    return {
        "input_ids": ids[0].tolist() + answer.tolist(),
        "labels": labels[0].tolist() + answer.tolist(),
        "images": [serialize_image(images[0][0])],
    }


class SFTGradientCoverageTests(unittest.TestCase):
    def assert_full_coverage(self, model):
        loss, labels = example_loss(model, multimodal_row(model.args), torch.device("cpu"), 16)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(labels[:, 1:].eq(-100).any())
        loss.backward()

        expected_frozen = {
            f"layers.{i}.ffn.gate.{name}"
            for i in range(model.args.n_layers) for name in ("bias", "bias_vl")
        }
        problems = {}
        frozen = set()
        for name, p in model.named_parameters():
            if not p.requires_grad:
                frozen.add(name)
                self.assertIsNone(p.grad, name)
                continue
            grad = p.grad
            if grad is None:
                problems[name] = "missing"
                continue
            values = grad.coalesce().values() if grad.is_sparse else grad
            if not torch.isfinite(values).all():
                problems[name] = "nonfinite"
            elif not values.count_nonzero():
                problems[name] = "zero"
        self.assertEqual(frozen, expected_frozen)
        self.assertFalse(problems, problems)

    def test_all_40_backbone_blocks_and_multimodal_parameters(self):
        # Keep the checkpoint's complete block schedule while reducing matrix sizes,
        # vocabulary, expert count, window and top-k enough to test on CPU.
        cfg = forty_block_config()
        torch.manual_seed(515)
        model = Transformer(cfg, include_vision=True)
        before = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
        self.assert_full_coverage(model)
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                      lr=0.001, weight_decay=0, foreach=False)
        optimizer.step()
        unchanged = [name for name, initial in before.items() if torch.equal(model.get_parameter(name), initial)]
        self.assertFalse(unchanged, unchanged)

    def test_reduced_model_covers_released_parameter_families(self):
        cfg = ModelArgs.from_hf(json.loads((release_path() / "config.json").read_text()))
        # Hash buffers need token IDs. Learned Engram tables keep the released shapes.
        cfg = replace(cfg, identity_tokenizer=True, engram_compressed_vocab_size=cfg.vocab_size)

        def inventory(config):
            with torch.device("meta"):
                model = Transformer(config, include_vision=True)
            return {(re.sub(r"(ffn\.experts|vision\.blocks)\.\d+\.", r"\1.*.", name), p.requires_grad)
                    for name, p in model.named_parameters()}

        self.assertEqual(inventory(cfg), inventory(forty_block_config()))

    def test_bf16_with_block_recomputation_and_sparse_engram(self):
        model = create_model(None, torch.device("cpu"), torch.bfloat16, 515, include_vision=True,
                             cpu_offload=True, sparse_engram=True, block_chunk_size=16,
                             attention_query_chunk_size=16, checkpoint_layers=2)
        self.assert_full_coverage(model)
        self.assertTrue(model.layers[1].engram.embed.weight.grad.is_sparse)

    def test_text_only_step_and_unused_experts(self):
        torch.manual_seed(210)
        model = Transformer(ModelArgs.tiny(), include_vision=True)
        # Direct all text tokens to the first two experts using the selection bias.
        for block in model.layers:
            block.ffn.gate.bias[:2].fill_(1000)
        ids = torch.arange(3, 23).unsqueeze(0)
        labels = ids.clone()
        labels[:, :8] = -100
        model.sft_loss(ids, labels).backward()
        for name, p in model.named_parameters():
            if name.startswith(("vision.", "aligner.", "image_")):
                self.assertIsNone(p.grad, name)
        for block in model.layers:
            for i, expert in enumerate(block.ffn.experts):
                for p in expert.parameters():
                    if i < 2:
                        self.assertIsNotNone(p.grad)
                    else:
                        self.assertIsNone(p.grad)
        self.assertEqual(model.embed.weight.grad[0].count_nonzero(), 0)


if __name__ == "__main__":
    unittest.main()
