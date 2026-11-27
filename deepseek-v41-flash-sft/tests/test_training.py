import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from reference.parity import compare_values
from reference.train import run, shifted_loss


class TrainingTest(unittest.TestCase):
    def test_mean_loss_supervises_each_answer_token_from_previous_position(self):
        logits = torch.tensor([[[0., 0., 0.], [0., 4., 0.], [0., 0., -6.], [9., 0., 0.]]],
                              requires_grad=True)
        labels = torch.tensor([[-100, -100, 1, 2]])
        loss = shifted_loss(logits, labels)
        expected = -(logits[0, 1].log_softmax(0)[1] + logits[0, 2].log_softmax(0)[2]) / 2
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertEqual(logits.grad[0, [0, 3]].abs().sum().item(), 0)

    def test_resume_recovers_the_same_optimizer_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(checkpoint=None, dtype="float32", seed=31, lr=.001,
                                   optimizer="adamw", data=None, eval_data=None,
                                   save_every=2, output=root/"direct", steps=2,
                                   attention_qdq=False, resume=None, include_vision=False,
                                   cpu_offload=False, vision=False)
            run(args, torch.device("cpu"))
            first = args.output / "step-00000002/rank-00000.pt"
            args.output = root / "resumed"
            args.steps = 1
            run(args, torch.device("cpu"))
            args.resume = args.output / "step-00000001"
            args.steps = 2
            run(args, torch.device("cpu"))
            actual = args.output / "step-00000002/rank-00000.pt"
            left, right = (torch.load(p, weights_only=True) for p in (first, actual))
            for name in left["model"]:
                torch.testing.assert_close(left["model"][name], right["model"][name], atol=0, rtol=0)

    def test_parity_rejects_detach_and_nans(self):
        with self.assertRaises(AssertionError):
            compare_values("grad", torch.zeros(2), None, 0, 0)
        with self.assertRaises(AssertionError):
            compare_values("activation", torch.tensor([float("nan")]), torch.tensor([float("nan")]), 0, 0)
