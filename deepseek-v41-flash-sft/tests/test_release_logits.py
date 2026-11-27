"""Test the all-position hook and row selection without loading the CUDA release."""

import json
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from reference.release_logits import full_logits, read_row


class Head(nn.Module):
    def forward(self, hidden, full_logits=False):
        return hidden if full_logits else hidden[:, -1]


class TextModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = Head()

    def forward(self, ids, start_pos=0):
        logits = self.head(torch.nn.functional.one_hot(ids, num_classes=5))
        return logits.argmax(-1), logits, None


class ReleaseLogitsTests(unittest.TestCase):
    def test_all_positions_are_preserved_and_original_head_restored(self):
        model = TextModel()
        ids = torch.tensor([[4, 0, 1]])
        all_positions = full_logits(model, ids)
        self.assertEqual(all_positions.shape, (1, 3, 5))
        torch.testing.assert_close(all_positions.argmax(-1), ids)
        self.assertEqual(model(ids)[1].shape, (1, 5))

    def test_same_unpadded_record_and_numeric_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            rows = ({"input_ids": [3]}, {"input_ids": [4, 1]}, {"input_ids": [0, 3], "attention_mask": [1, 0]})
            path.write_text("\n\n".join(map(json.dumps, rows)))
            self.assertEqual(read_row(path, 1), [4, 1])
            with self.assertRaises(ValueError):
                read_row(path, 2)


if __name__ == "__main__":
    unittest.main()
