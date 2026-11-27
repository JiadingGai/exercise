"""Portable preprocessed image spans for local multimodal SFT JSONL."""

import base64
from pathlib import Path

import torch

from .vision import ImageInput


def serialize_image(span):
    patches = span.patches.to(device="cpu", dtype=torch.bfloat16).contiguous()
    return {"start": span.start, "height": span.n_vit_h, "width": span.n_vit_w,
            "types": span.types.tolist(), "patch_size": patches.shape[-1],
            "patches_bf16": base64.b64encode(patches.view(torch.uint8).numpy().tobytes()).decode("ascii")}


def deserialize_image(record):
    height, width, size = record["height"], record["width"], record["patch_size"]
    if min(height, width, size) <= 0:
        raise ValueError("Image patch grid dimensions must be positive")
    raw = base64.b64decode(record["patches_bf16"], validate=True)
    if len(raw) != height * width * 3 * size**2 * 2:
        raise ValueError("Image patch payload does not match its declared shape")
    patches = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(height * width, 3, size, size)
    return ImageInput(record["start"], patches, height, width, torch.tensor(record["types"], dtype=torch.long))


def encode_vision_chat(messages, render, tokenizer, processor, cfg, root, max_length):
    from .data import encode_chat

    # Label the unexpanded, canonical conversation first. Only user turns may contain images.
    row = encode_chat(messages, render, tokenizer, max_length=None, allow_images=True)
    if row is None:
        return None
    _, media = render(messages, thinking_mode="chat", return_multi_modal_data=True)
    image_records = media["images"]
    if row["input_ids"].count(cfg.image_token_id) != len(image_records):
        raise ValueError("Rendered image placeholder IDs do not match the number of image records")

    result = {"input_ids": [], "labels": [], "images": []}
    image_iter = iter(image_records)
    for token, label in zip(row["input_ids"], row["labels"]):
        start = len(result["input_ids"])
        if start >= max_length:
            break
        if token != cfg.image_token_id:
            result["input_ids"].append(token)
            result["labels"].append(label)
            continue
        if label != -100:
            raise ValueError("Cannot place an image inside a supervised assistant span")
        record = next(image_iter)
        path = record.get("url")
        if not isinstance(path, str) or "://" in path or path.startswith("data:"):
            raise ValueError("Expected a local filesystem path in each image_url")
        patches, h, w, rows, cols = processor.load_image({"data": (Path(root) / path).read_bytes()}, cfg)
        types = processor.image_token_types(rows, cols)
        if start + len(types) > max_length:
            break  # Never truncate within an image grid.
        result["images"].append(serialize_image(ImageInput(start, patches, h, w, types)))
        result["input_ids"].extend([cfg.image_token_id] * len(types))
        result["labels"].extend([-100] * len(types))
    return result if any(label != -100 for label in result["labels"][1:]) else None
