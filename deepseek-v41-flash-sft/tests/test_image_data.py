import io
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from reference.config import ModelArgs
from reference.image_data import deserialize_image, encode_vision_chat
from reference.model import Transformer
from reference.train import example_loss


# Lightweight substitutes for release encoding and image normalization, which live in
# the user's model snapshot. The downstream label expansion and image serialization are real.
def render(messages, return_multi_modal_data=False, **kwargs):
    prompt, media = "", []
    for msg in messages:
        if msg["role"] == "assistant":
            prompt += msg["content"] + "!"
        else:
            prompt += "U"
            for block in msg["content"]:
                if block["type"] == "image_url":
                    media.append({"url": block["image_url"]["url"]})
                    prompt += "@"
                else:
                    prompt += block["text"]
            prompt += "A"
    return (prompt, {"images": media}) if return_multi_modal_data else prompt


def tokenize(text, **kwargs):
    return {"input_ids": [127 if ch == "@" else ord(ch) for ch in text],
            "offset_mapping": [(i, i + 1) for i in range(len(text))]}


class Processor:
    @staticmethod
    def load_image(record, cfg):
        with Image.open(io.BytesIO(record["data"])) as im:
            assert im.size == (4, 4)
        return torch.arange(48).reshape(4, 3, 2, 2).bfloat16(), 2, 2, 1, 1

    @staticmethod
    def image_token_types(rows, cols):
        return torch.tensor([0, 1, 2, 3])


class ImageDataTests(unittest.TestCase):
    def test_local_png_through_training_loss(self):
        cfg = ModelArgs.tiny()
        messages = [
            {"role": "user", "content": [
                {"type": "text", "text": "a"}, {"type": "image_url", "image_url": {"url": "screen.png"}},
                {"type": "text", "text": "b"}]},
            {"role": "assistant", "content": "x"}]
        with tempfile.TemporaryDirectory() as directory:
            Image.new("RGB", (4, 4)).save(Path(directory) / "screen.png")
            def prepare(limit):
                return encode_vision_chat(messages, render, tokenize, Processor, cfg, directory, limit)
            row = prepare(128)
            self.assertIsNone(prepare(4))
            self.assertEqual(row["labels"], [-100] * 8 + [ord("x"), ord("!")])
            self.assertEqual(row["input_ids"][2:6], [cfg.image_token_id] * 4)
            span = deserialize_image(row["images"][0])
            self.assertTrue(torch.equal(span.patches.flatten(), torch.arange(48)))
            self.assertEqual(span.start, 2)
        model = Transformer(cfg, include_vision=True)
        loss, _ = example_loss(model, row, "cpu")
        loss.backward()
        self.assertTrue(model.vision.patch_embed.proj.weight.grad.abs().max() > 0)


if __name__ == "__main__":
    unittest.main()
