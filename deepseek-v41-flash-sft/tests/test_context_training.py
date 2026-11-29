"""Token ownership, image/Engram boundaries, and CP checkpoint ownership."""
import copy
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from reference.config import ModelArgs
from reference.context_parallel import SequenceShard, parallel_groups, sync_context_grads
from reference.engram import NgramHashState
from reference.model import MoE, Transformer
from reference.train import create_model, example_loss, fixture as text_fixture, restore, run, save_step
from reference.vision import merge_image_embeddings
from reference.vision_smoke import fixture
from tests.operator_assertions import _check_tensor


def shards(length, cp):
    local = length if cp == 1 else 2 * ((length + 2 * cp - 1) // (2 * cp))
    return [SequenceShard(length, local, rank, cp, None) for rank in range(cp)]


def _train_resume(root):
    from tests.context_parallel_threads import run_threaded

    cp = 4

    def worker(_rank):
        with parallel_groups(cp):
            options = dict(checkpoint=None, dtype="float32", seed=37, lr=0.001, optimizer="adamw",
                           data=None, eval_data=None, save_every=1, steps=2, attention_qdq=False,
                           cpu_offload=True, vision=False, context_parallel_size=cp,
                           block_chunk_size=2, checkpoint_layers=2)
            run(SimpleNamespace(**options, output=root / "direct", resume=None), torch.device("cpu"))
            run(SimpleNamespace(**options, output=root / "resumed", resume=root / "direct/step-00000001"),
                torch.device("cpu"))

    run_threaded(cp, worker)


def _check_indexer_cp(cp):
    from tests.context_parallel_threads import run_threaded

    case = unittest.TestCase()
    torch.set_num_threads(1)
    torch.manual_seed(37)
    cfg = replace(ModelArgs.tiny(), n_layers=3, compress_ratios=(1, 1, 1),
                  kv_source_layers=(0,), index_source_layers=(0, 1), candidate_source_layer=0,
                  engram_layer_ids=())
    serial = Transformer(cfg)
    ids = torch.arange(1, 35).reshape(2, 17)
    labels = torch.full_like(ids, -100)
    # Query 3 predicts label 4 across a CP=8/16 shard boundary. Some ranks
    # have no supervised queries, and the last ranks can be entirely padded.
    labels[:, [4, 13, 15]] = ids[:, [4, 13, 15]]
    labels[1, 13] = -100
    expected = serial.sft_loss(ids, labels, return_components=True)
    expected[0].backward()
    case.assertGreater(expected[2].item(), 0)

    def check_rank(_rank):
        with parallel_groups(cp):
            model = copy.deepcopy(serial)
            model.zero_grad(set_to_none=True)
            # Place the Full and Reindex in distinct checkpoint groups.
            model.args.block_chunk_size = 1
            model.args.checkpoint_layers = 1
            model.args.attention_query_chunk_size = 2
            actual = model.sft_loss(ids, labels, return_components=True)
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
            actual[0].backward()
            sync_context_grads(model, torch.device("cpu"))
            for name, p in serial.named_parameters():
                if ".indexer." in name:
                    case.assertGreater(p.grad.abs().max().item(), 0, name)
                    torch.testing.assert_close(model.get_parameter(name).grad, p.grad, atol=2e-6, rtol=1e-4,
                                               msg=lambda message: f"CP={cp} {name}\n{message}")

    if cp == 1:
        check_rank(0)
    else:
        run_threaded(cp, check_rank)


class ContextTrainingTests(unittest.TestCase):
    def test_indexer_objective_and_gradients_across_context_shards(self):
        for size in (1, 4, 8, 16):
            with self.subTest(size=size):
                subprocess.run([sys.executable, "-m", "tests.test_context_training", "--indexer-cp", str(size)],
                               check=True, timeout=90)

    def test_engram_history_across_context_and_image_boundaries(self):
        config = replace(ModelArgs.tiny(), block_chunk_size=3)
        hash_ngrams = NgramHashState(config)
        ids = (torch.arange(33)[None] * 7 + 2) % config.vocab_size
        text_mask = torch.ones_like(ids, dtype=torch.bool)
        text_mask[:, [3, 7, 15, 16, 29]] = False
        whole = hash_ngrams(ids, text_mask)
        for cp in (1, 4, 8, 16):
            with self.subTest(cp=cp):
                for seq in shards(ids.size(1), cp):
                    local = hash_ngrams(ids, text_mask, seq)
                    torch.testing.assert_close(local[:, :seq.valid_length],
                                               whole[:, seq.start:seq.start + seq.valid_length])

    def test_image_across_context_shards_matches_vision_and_pixel_gradients(self):
        torch.manual_seed(271)
        model = Transformer(ModelArgs.tiny(), include_vision=True)
        ids, _, reference_images = fixture(model.args, "cpu")
        patch = reference_images[0][0].patches.requires_grad_()
        reference, mask = merge_image_embeddings(model, ids, model.embed(ids), reference_images)
        upstream = torch.randn_like(reference)
        (reference * upstream).sum().backward()
        for cp in (1, 4, 8, 16):
            with self.subTest(cp=cp):
                local_model = copy.deepcopy(model)
                local_model.zero_grad(set_to_none=True)
                pixels = patch.detach().clone().requires_grad_()
                images = [[replace(reference_images[0][0], patches=pixels)]]
                # Vary the positions' upstream gradients so marker order and
                # duplicated/missing projected slots are visible in backward.
                for seq in shards(ids.size(1), cp):
                    local, local_mask = merge_image_embeddings(
                        local_model, ids, local_model.embed(seq.slice(ids)), images, seq.start)
                    self.assertTrue(torch.equal(local_mask, mask))
                    _check_tensor(self, "merged image and text", local[:, :seq.valid_length],
                                  reference[:, seq.start:seq.start + seq.valid_length])
                    (local * seq.slice(upstream)).sum().backward()
                _check_tensor(self, "image patches.grad", pixels.grad, patch.grad)
                for name, param in local_model.named_parameters():
                    expected = model.get_parameter(name).grad
                    self.assertEqual(param.grad is None, expected is None, name)
                    if expected is not None:
                        _check_tensor(self, name + ".grad", param.grad, expected)

    def test_padding_cannot_activate_otherwise_unused_experts(self):
        torch.manual_seed(71)
        model = MoE(ModelArgs.tiny())
        with torch.no_grad():
            model.gate.weight.zero_()
            # Real vs padded input would route to disjoint expert sets.
            model.gate.weight[:, 0].copy_(torch.tensor([2., 1., -1., -2.]))
        reference = copy.deepcopy(model)
        inputs = torch.randn(1, 2, model.gate.args.dim)
        inputs[0, :, 0] = torch.tensor([1., -1.])
        expected = reference(inputs[:, :1])
        actual = model(inputs, valid_tokens=torch.tensor([[True, False]]))
        _check_tensor(self, "MoE", actual[:, :1], expected)
        expected.sum().backward()
        actual[:, :1].sum().backward()
        self.assertIsNone(model.experts[2].w1.weight.grad)
        for name, param in model.named_parameters():
            want = reference.get_parameter(name).grad
            self.assertEqual(param.grad is None, want is None, name)
            if want is not None:
                _check_tensor(self, name + ".grad", param.grad, want)

    def test_trainer_resumes_a_context_parallel_step(self):
        # Run in a separate process because the socket-free backend installs a
        # thread-local c10d world. The 9-token fixture leaves one CP rank empty.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = subprocess.run([sys.executable, "-m", "tests.test_context_training", "--train-resume", tmp],
                                    capture_output=True, text=True, timeout=120,
                                    env=dict(os.environ, OMP_NUM_THREADS="1"))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            checkpoints = [root / target / "step-00000002" for target in ("direct", "resumed")]
            for directory in checkpoints:
                self.assertEqual(sorted(path.name for path in directory.iterdir()), ["complete.json", "rank-00000.pt"])
            direct, resumed = (torch.load(path / "rank-00000.pt", weights_only=True) for path in checkpoints)
            self.assertEqual(direct["step"], 2)
            torch.testing.assert_close(direct, resumed, atol=0, rtol=0)

            # Repeat the second optimizer step with a single, unsharded sequence
            # starting from those same weights and Adam moments.
            first = torch.load(root / "direct/step-00000001/rank-00000.pt", weights_only=True)
            device = torch.device("cpu")
            model = create_model(None, device, torch.float32, 37, cpu_offload=True,
                                 block_chunk_size=2, checkpoint_layers=2)
            model.load_state_dict(first["model"])
            optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                          lr=0.001, weight_decay=0.0, foreach=False)
            optimizer.load_state_dict(first["optimizer"])
            loss, _ = example_loss(model, text_fixture(), device)
            loss.backward()
            optimizer.step()
            torch.testing.assert_close(direct["model"], model.state_dict(), atol=1e-3, rtol=1e-3)
            torch.testing.assert_close(direct["optimizer"], optimizer.state_dict(), atol=1e-3, rtol=1e-3)

    def test_cp_replicas_restore_optimizer_from_their_expert_owner(self):
        # Every rank calls the real save/restore routines. Replace the barrier
        # and execute rank zero last so its manifest is published after all writes.
        cp, world = 4, 8
        model = torch.nn.Linear(1, 1)
        config = asdict(ModelArgs.tiny())
        settings = {"world_size": world, "context_parallel_size": cp, "loss_chunk_size": 2,
                    "config": json.loads(json.dumps(config))}
        with tempfile.TemporaryDirectory() as tmp, patch("reference.train.context_size", return_value=cp), \
                patch("reference.train.dist.barrier"):
            root = Path(tmp)
            saved = {}
            for rank in reversed(range(world)):
                with patch("reference.train.rank_world", return_value=(rank, world)):
                    with torch.no_grad():
                        model.weight.fill_(rank)
                    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
                    model(torch.ones(1, 1)).sum().backward()
                    optimizer.step()
                    model.zero_grad(set_to_none=True)
                    saved[rank] = copy.deepcopy(model.state_dict())
                    save_step(root, 1, model, optimizer, settings)
            step = root / "step-00000001"
            self.assertEqual(sorted(p.name for p in step.glob("*.pt")), ["rank-00000.pt", "rank-00004.pt"])
            for rank in range(world):
                with patch("reference.train.rank_world", return_value=(rank, world)):
                    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
                    self.assertEqual(restore(step, model, optimizer, settings), 1)
                    for name, tensor in model.state_dict().items():
                        torch.testing.assert_close(tensor, saved[rank - rank % cp][name])
                    self.assertEqual(optimizer.state[model.weight]["step"].item(), 1)
                    self.assertEqual(optimizer.param_groups[0]["lr"], 0.01)
            with self.assertRaisesRegex(ValueError, "settings"):
                restore(step, model, optimizer, dict(settings, context_parallel_size=2))

    def test_pre_indexer_checkpoint_resumes_with_ce_only(self):
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
        config = json.loads(json.dumps(asdict(ModelArgs.tiny())))
        settings = {"config": config, "context_parallel_size": 1, "loss_chunk_size": 128}
        legacy = copy.deepcopy(settings)
        del legacy["config"]["indexer_loss_weight"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_step(root, 1, model, optimizer, legacy)
            step = root / "step-00000001"
            with self.assertRaisesRegex(ValueError, "--indexer-loss-weight 0"):
                restore(step, model, optimizer, settings)
            settings["config"]["indexer_loss_weight"] = 0.0
            self.assertEqual(restore(step, model, optimizer, settings), 1)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--train-resume"]:
        _train_resume(Path(sys.argv[2]))
    elif sys.argv[1:2] == ["--indexer-cp"]:
        _check_indexer_cp(int(sys.argv[2]))
    else:
        unittest.main()
