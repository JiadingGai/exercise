import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from reference import parity
from reference.config import ModelArgs
from reference.context_parallel import parallel_groups
from reference.preflight import sequence_sizes
from tests.context_parallel_threads import run_threaded


def check_distributed_capture(root):
    device = torch.device("cpu")
    torch.manual_seed(13)
    source = parity.create_model(None, device, torch.float32, 13)
    pattern = "layers.2.attn.compressor.wkv.weight"
    opts = dict(checkpoint=None, dtype="float32", seed=13, vision=False, cpu_offload=False,
                max_seq_len=None, block_chunk_size=None, attention_query_chunk_size=None, index_key_chunk_size=None,
                checkpoint_layers=None, row=0, data=None, adapter=None, activation=[], grad=[pattern],
                attention_qdq=False, loss_chunk_size=2)
    full = SimpleNamespace(**opts, output=root / "full", logit_position=[])
    selected = SimpleNamespace(**opts, output=root / "selected", logit_position=[0, -1, 4, 0])
    serial = SimpleNamespace(**opts, output=root / "serial", logit_position=[])

    def rank_capture(_rank):
        with parallel_groups(4):
            parity.capture(full, device)
            parity.capture(selected, device)

    # Share the serial weights while giving each rank fresh parameters and gradients.
    with patch.object(parity, "create_model", side_effect=lambda *args, **kw: copy.deepcopy(source)):
        parity.capture(serial, device)
        run_threaded(4, rank_capture)
    serial_dir = serial.output / "rank-00000"
    logits = parity.read_tensor(serial_dir / "logits.pt")
    ids = parity.read_tensor(serial_dir / "input_ids.pt")
    release = root / "release.pt"
    torch.save({"input_ids": ids, "logits": logits}, release)
    parity.compare(SimpleNamespace(expected=full.output, release=release, atol=1e-5, rtol=1e-5))
    for rank in range(4):
        local = selected.output / f"rank-{rank:05d}"
        positions = parity.read_tensor(local / "logit_positions.pt")
        torch.testing.assert_close(positions, torch.tensor([0, ids.size(1) - 1, 4, 0]))
        torch.testing.assert_close(parity.read_tensor(local / "logits.pt"), logits[:, positions], atol=1e-5, rtol=1e-5)
        for name in ("loss", "grad." + pattern):
            torch.testing.assert_close(parity.read_tensor(local / (name + ".pt")),
                                       parity.read_tensor(serial_dir / (name + ".pt")), atol=1e-5, rtol=1e-5)


class LongCaptureTests(unittest.TestCase):
    def test_distributed_full_and_sampled_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, "-m", "tests.test_long_capture", "--cp-capture", tmp],
                           timeout=120, check=True)

    def test_release_comparison_checks_every_context_rank_including_empty_shards(self):
        ids = torch.arange(5).reshape(1, 5)
        logits = torch.randn(1, 5, 7)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            release = root / "release.pt"
            torch.save({"input_ids": ids, "logits": logits}, release)
            for rank in range(4):
                shard = root / f"rank-{rank:05d}"
                shard.mkdir()
                manifest = {"world_size": 4, "context_parallel_size": 4,
                            "start": 2 * rank, "keys": ["input_ids", "logits"]}
                (shard / "manifest.json").write_text(json.dumps(manifest))
                torch.save(logits[:, 2 * rank:2 * rank + 2], shard / "logits.pt")
                torch.save(ids, shard / "input_ids.pt")
            args = SimpleNamespace(expected=root, release=release, atol=0, rtol=0)
            parity.compare(args)
            torch.save(logits[:, :0], root / "rank-00002/logits.pt")
            with self.assertRaisesRegex(AssertionError, "shapes differ"):
                parity.compare(args)

    def test_sampled_logits_preserve_loss_and_gradients(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = []
            for name, args in (("full", []), ("sampled", ["--logit-position", "0", "--logit-position", "-2"])):
                path = Path(tmp) / name
                with patch("sys.argv", ["parity", "capture", "--tiny", "--seed", "52", "--block-chunk-size", "3",
                                       "--loss-chunk-size", "2", "--grad", "layers.2.attn.compressor.wkv.weight",
                                       "--activation", "layers.2", "--output", str(path), *args]):
                    parity.main()
                rank = path / "rank-00000"
                names = json.loads((rank / "manifest.json").read_text())["keys"]
                self.assertEqual(len(names), len(set(names)))
                outputs.append({k: torch.load(rank / (k + ".pt"), weights_only=True) for k in names})
            full, sampled = outputs
            for k in full:
                expected = full["logits"][:, sampled["logit_positions"]] if k == "logits" else full[k]
                torch.testing.assert_close(sampled[k], expected)

    def test_512k_preflight_tensor_sizes(self):
        cfg = ModelArgs(max_seq_len=1048576, dim=5120, n_layers=40, vocab_size=129280,
                        candidate_topk_blocks=2048, candidate_block_size=8, index_topk=512)
        sizes = sequence_sizes(cfg, 524288, torch.bfloat16, 128)
        self.assertEqual(sizes["one_four_stream_residual_GiB"], 20)
        self.assertEqual(sizes["group_input_hidden_and_residuals_GiB"], 185)
        self.assertEqual(sizes["one_candidate_block_id_tensor_GiB"], 4)
        self.assertEqual(sizes["one_ratio1_global_topk_index_tensor_GiB"], 1)
        for cp in (1, 4, 8, 16):
            with self.subTest(cp=cp):
                sizes = sequence_sizes(cfg, 524288, torch.bfloat16, 128, cp)
                self.assertEqual(sizes["one_four_stream_residual_GiB"], 20 / cp)
                self.assertEqual(sizes["local_token_slots"], 524288 // cp)
                self.assertEqual(sizes["one_ratio1_global_topk_index_tensor_GiB"], 1 / cp)
                expected_bank = 524288 * (cfg.head_dim + cfg.index_head_dim) * 2 / 2**30
                self.assertEqual(sizes["ratio1_replicated_main_and_index_k_GiB"], expected_bank)
        with self.assertRaises(ValueError):
            sequence_sizes(cfg, 1048577, torch.bfloat16, 128)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--cp-capture"]:
        check_distributed_capture(Path(sys.argv[2]))
    else:
        unittest.main()
