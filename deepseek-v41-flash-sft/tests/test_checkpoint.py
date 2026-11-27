import json
from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import save_file
from torch import nn

from reference.checkpoint import load_checkpoint
from reference.checkpoint_schema import local_headers, validate_schema
from reference.config import ModelArgs
from reference.model import Transformer
from reference.parallel import RowParallelEmbedding


def write_snapshot(directory, *shards):
    mapping = {}
    for shard_id, tensors in enumerate(shards):
        filename = f"model-{shard_id}.safetensors"
        save_file(tensors, directory / filename)
        mapping.update(dict.fromkeys(tensors, filename))
    (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))


class LoadReferenceTests(unittest.TestCase):
    def test_storage_formats_and_split_scale_shard(self):
        # Rectangular FP8 with partial blocks, per-row FP8 Engram, packed FP4 experts.
        with torch.device("meta"):
            model = nn.Module()
            layer = nn.Module()
            model.layers = nn.ModuleList([layer])
            layer.engram = nn.Module()
            layer.engram.embed = RowParallelEmbedding(7, 64)
            layer.attn = nn.Module()
            layer.attn.wo_a = nn.Linear(63, 35, bias=False)
            layer.ffn = nn.Module()
            expert = nn.Module()
            expert.w1 = nn.Linear(64, 2, bias=False)
            layer.ffn.experts = nn.ModuleList([expert])
            layer.register_parameter("scalar", nn.Parameter(torch.empty(())))
        weights = {
            "model.layers.0.self_attn.wo_a.weight": torch.ones(35, 63).to(torch.float8_e4m3fn),
            "model.layers.0.engram.embed.weight": torch.ones(7, 64).to(torch.float8_e4m3fn),
            "model.layers.0.mlp.experts.0.w1.weight": torch.full((2, 32), -15, dtype=torch.int8),
            "model.layers.0.scalar": torch.tensor(9.0),
        }
        attn_scale = torch.tensor([[2., 4.], [8., 16.]])
        embed_scale = torch.tensor([[2., 4.], [4., 8.], [8., 16.], [16., 32.],
                                    [32., 64.], [64., 128.], [128., 256.]])
        expert_scale = torch.tensor([[2., 4.], [8., 16.]])
        scales = {
            "model.layers.0.self_attn.wo_a.weight_scale_inv": attn_scale.to(torch.float8_e8m0fnu),
            "model.layers.0.engram.embed.weight_scale_inv": embed_scale.to(torch.float8_e8m0fnu),
            "model.layers.0.mlp.experts.0.w1.weight_scale_inv": expert_scale.to(torch.float8_e8m0fnu),
        }
        with tempfile.TemporaryDirectory() as tmp:
            write_snapshot(Path(tmp), weights, scales)
            report = validate_schema(model, local_headers(Path(tmp)))
            self.assertEqual(report["source_tensor_counts_by_dtype"]["F8_E8M0"], 3)
            self.assertTrue(all(p.is_meta for p in model.parameters()))
            load_checkpoint(model, tmp)
        mat = attn_scale.repeat_interleave(32, 0).repeat_interleave(32, 1)[:35, :63]
        torch.testing.assert_close(layer.attn.wo_a.weight, mat)
        torch.testing.assert_close(layer.engram.embed.weight, embed_scale.repeat_interleave(32, 1))
        # 0xf1: even input index +0.5, odd input index -6.
        expected = expert_scale.repeat_interleave(32, 1) * torch.tensor([.5, -6.]).repeat(32)
        torch.testing.assert_close(expert.w1.weight, expected)
        self.assertEqual(layer.scalar.item(), 9)
        self.assertTrue(all(p.requires_grad for p in model.parameters()))

    def test_vision_and_language_snapshot_roundtrip(self):
        config = ModelArgs.tiny()
        model = Transformer(config, include_vision=True)
        source = {}
        for name, value in model.state_dict().items():
            # Match the release converter's namespace, including vision's mlp.
            if not name.startswith("vision."):
                name = name.replace(".ffn.", ".mlp.").replace(".attn.", ".self_attn.")
            name = name.replace(".gate.bias", ".gate.e_score_correction_bias")
            source["model." + name] = value
        self.assertIn("model.vision.blocks.0.mlp.w1.weight", source)
        self.assertIn("model.aligner.w1.weight", source)
        self.assertIn("model.image_start", source)
        with torch.device("meta"):
            restored = Transformer(config, include_vision=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_snapshot(root, source)
            metadata = local_headers(root)
            report = validate_schema(restored, metadata)
            self.assertEqual(report["validated_model_tensors"], len(model.state_dict()))
            bad = {**metadata, "model.image_start": ((1,), "BF16")}
            with self.assertRaisesRegex(ValueError, "image_start: checkpoint shape"):
                validate_schema(restored, bad)
            load_checkpoint(restored, root)
        for name, restored_value in restored.state_dict().items():
            torch.testing.assert_close(restored_value, model.state_dict()[name])

    def test_missing_and_unexpected_source_weight_errors(self):
        model = nn.Linear(2, 2, bias=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_snapshot(root, {"some_other_key": torch.zeros(1)})
            with self.assertRaisesRegex(ValueError, "missing"):
                load_checkpoint(model, root)
            write_snapshot(root, {"weight": model.weight.detach(), "surprise": torch.zeros(1)})
            with self.assertRaisesRegex(ValueError, "unknown backbone"):
                load_checkpoint(model, root)

    def test_quantized_source_requires_corresponding_scale(self):
        model = nn.Sequential(nn.Linear(32, 32, bias=False))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_snapshot(root, {"0.weight": torch.ones(32, 32).to(torch.float8_e4m3fn)})
            with self.assertRaisesRegex(ValueError, "scales disagree"):
                load_checkpoint(model, root)
