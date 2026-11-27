import unittest

import torch

from reference.model import Head, chunked_shifted_loss
from reference.train import shifted_loss


class LongLossTests(unittest.TestCase):
    def test_masked_chunked_loss_and_both_gradients_match_dense(self):
        torch.manual_seed(481)
        # Include uneven supervision across rows, ignored gaps and final positions.
        labels = torch.tensor([[5, -100, 2, 4, -100, 0, 6], [1, 2, -100, 3, 0, -100, 1]])
        for dtype in (torch.float32, torch.bfloat16):
            head = Head(5, 7, bias=False, dtype=torch.float32)
            hidden = torch.randn(2, 7, 5, dtype=dtype, requires_grad=True)
            expected = shifted_loss(head(hidden), labels)
            expected_grad = torch.autograd.grad(expected, (hidden, head.weight))
            for size in (1, 3, 32):
                with self.subTest(dtype=dtype, size=size):
                    actual = chunked_shifted_loss(head, hidden, labels, size)
                    actual_grad = torch.autograd.grad(actual, (hidden, head.weight))
                    torch.testing.assert_close(actual, expected)
                    for gradient, reference in zip(actual_grad, expected_grad):
                        torch.testing.assert_close(gradient, reference)

    def test_512k_shift_supervises_last_token_and_bounds_head_rows_in_backward(self):
        length = 524288
        head = Head(4, 8, bias=False, dtype=torch.float32)
        hidden = torch.ones(1, length, 4, dtype=torch.bfloat16, requires_grad=True)
        labels = torch.full((1, length), -100)
        targets = torch.tensor([1, 2, 100000, length - 1])
        token = torch.tensor([5, 3, 0, 7])
        labels[0, targets] = token
        rows = []
        head.register_forward_pre_hook(lambda module, args: rows.append(args[0].size(0)))
        loss = chunked_shifted_loss(head, hidden, labels, 2)
        self.assertEqual(rows, [2, 2])
        loss.backward()
        # Checkpoint recomputes projection/CE once per chunk and releases its logits.
        self.assertEqual(rows, [2, 2, 2, 2])
        used = hidden.grad[0].ne(0).any(-1).nonzero().flatten()
        torch.testing.assert_close(used, targets - 1)
        self.assertTrue(torch.isfinite(head.weight.grad).all())

    def test_empty_supervision_and_invalid_chunk_size(self):
        head = Head(4, 8, bias=False)
        hidden = torch.zeros(1, 3, 4)
        labels = torch.tensor([[3, -100, -100]])
        with self.assertRaisesRegex(ValueError, "No supervised next-token"):
            chunked_shifted_loss(head, hidden, labels, 2)
        with self.assertRaisesRegex(ValueError, "chunk size"):
            chunked_shifted_loss(head, hidden, labels, 0)
