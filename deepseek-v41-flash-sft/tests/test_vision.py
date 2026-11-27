import unittest

import torch

from reference.config import ModelArgs
from reference.engram import NgramHashState
from reference.model import Transformer
from reference.vision import merge_image_embeddings
from reference.vision_smoke import fixture, run


class VisionTests(unittest.TestCase):
    def test_assistant_loss_backpropagates_to_vision_tower(self):
        self.assertGreater(run()["vision_gradient_norm"], 0)

    def test_span_uses_row_order_and_distinct_learned_delimiters(self):
        cfg = ModelArgs.tiny()
        m = Transformer(cfg, include_vision=True)
        ids, _, images = fixture(cfg, "cpu")
        image = images[0][0]
        text = m.embed(ids)
        merged, mask = merge_image_embeddings(m, ids, text, images)
        encoded = m.aligner(m.vision(image.patches, image.n_vit_h, image.n_vit_w), image.n_vit_h, image.n_vit_w)
        span = merged[0, mask[0]]
        torch.testing.assert_close(span[image.types == 1], encoded)
        torch.testing.assert_close(span[0], m.image_start)
        torch.testing.assert_close(span[-1], m.image_end)
        torch.testing.assert_close(span[image.types == 2], m.image_newline.expand(2, -1))
        torch.testing.assert_close(merged[~mask], text[~mask])

    def test_engram_cannot_look_back_across_image(self):
        ids = torch.tensor([[20, 33, 127, 41, 42, 43]])
        ngram = NgramHashState(ModelArgs.tiny())
        uninterrupted_suffix = ngram(ids[:, 3:])
        masked_suffix = ngram(ids, ids != 127)[:, 3:]
        self.assertTrue(torch.equal(uninterrupted_suffix, masked_suffix))


if __name__ == "__main__":
    unittest.main()
