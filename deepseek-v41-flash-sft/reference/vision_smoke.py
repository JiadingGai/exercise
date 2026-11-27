"""One assistant-only optimizer step through a tiny randomly initialized multimodal model."""

import argparse
import json
from pathlib import Path

import torch

from .config import ModelArgs
from .model import Transformer
from .train import shifted_loss
from .vision import ImageInput


def fixture(cfg, device):
    # Non-square and odd patch grid exercises row ordering and boundary padding.
    count = 3 * 5 * 3 * cfg.vision_patch_size**2
    patches = torch.linspace(-1, 1, count, device=device).reshape(15, 3, cfg.vision_patch_size, cfg.vision_patch_size)
    span = ImageInput.from_patches(2, patches, 3, 5, cfg.vision_downsample_ratio)
    ids = torch.tensor([[5, 12] + [cfg.image_token_id] * len(span.types) + [14, 19, 1]], device=device)
    labels = torch.full_like(ids, -100)
    labels[:, -2:] = ids[:, -2:]
    return ids, labels, [[span]]


def run(device="cpu"):
    torch.manual_seed(211)
    cfg = ModelArgs.tiny()
    model = Transformer(cfg, include_vision=True).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    ids, labels, images = fixture(cfg, device)
    logits = model(ids, images=images)
    loss = shifted_loss(logits, labels)
    loss.backward()
    norm = model.vision.patch_embed.proj.weight.grad.norm()
    if not torch.isfinite(loss).item() or not (torch.isfinite(norm).item() and norm.item() > 0):
        raise RuntimeError("Language loss must give the vision patch projection a finite, nonzero gradient")
    optimizer.step()
    return {"loss": loss.item(), "vision_gradient_norm": norm.item(), "logit_shape": list(logits.shape)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--write-data", type=Path, help="Write the tiny multimodal training row to a new JSONL file")
    args = parser.parse_args()
    if args.write_data:
        from .image_data import serialize_image
        ids, labels, images = fixture(ModelArgs.tiny(), "cpu")
        row = {"input_ids": ids[0].tolist(), "labels": labels[0].tolist(),
               "images": [serialize_image(img) for img in images[0]]}
        with args.write_data.open("x") as stream:
            stream.write(json.dumps(row) + "\n")
    else:
        print(json.dumps(run(args.device)))
