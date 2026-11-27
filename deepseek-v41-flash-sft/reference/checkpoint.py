"""Load a Hugging Face DeepSeek-V4.1-Flash snapshot into floating training weights.

Construct on the meta device to avoid allocating random checkpoint-sized tensors.
Read one local row range at a time, including the row-sharded Engram tables.
Source formats and naming follow the release's inference/convert.py and model.py.
"""
from __future__ import annotations

import json
import re
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

from .parallel import RowParallelEmbedding, local_expert_range


def _target_name(source: str) -> str:
    name = source.removeprefix("model.")
    if not name.startswith("vision."):
        name = name.replace("mlp.", "ffn.")
    return (name.replace("self_attn.", "attn.")
            .replace("weight_scale_inv", "scale")
            .replace("e_score_correction_bias", "bias"))


def _excluded(name: str, model: nn.Module) -> bool:
    if name.startswith("mtp."):
        return True
    if (getattr(model, "vision", None) is None and
            (name.startswith(("vision.", "aligner.")) or name in {"image_end", "image_start", "image_newline"})):
        return True
    expert = re.fullmatch(r"(layers\.\d+\.ffn)\.experts\.(\d+)\..+", name)
    if expert:
        ffn = model.get_submodule(expert[1])
        index = int(expert[2])
        return index < len(ffn.experts) and index not in local_expert_range(len(ffn.experts))
    return False


_E2M1 = (0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6)


def _decode_rows(data, scales, row_block, column_block, packed):
    """Block-aligned input rows, low nibble first for packed E2M1."""
    if packed:
        code = data.view(torch.uint8)
        table = torch.tensor(_E2M1, dtype=torch.float32)
        low = table[(code & 15).long()]
        high = table[(code >> 4).long()]
        data = torch.stack((low, high), dim=-1).flatten(-2)
    else:
        data = data.float()
    n, k = data.shape
    # Broadcast inside blocks, avoiding a second matrix of expanded scales.
    if n % row_block or k % column_block:
        expanded = scales.float().repeat_interleave(row_block, 0).repeat_interleave(column_block, 1)
        return data * expanded[:n, :k]
    return (data.reshape(n // row_block, row_block, k // column_block, column_block)
            * scales.float()[:, None, :, None]).reshape(n, k)


def _layout(name, shape, fmt, scale_shape, scale_dtype, module, target):
    """Validate source storage against the destination shape, without reading weights."""
    packed = fmt == "I8" and ".ffn.experts." in name and name.endswith(".weight")
    quantized = fmt == "F8_E4M3" or packed
    if quantized != (scale_shape is not None):
        raise ValueError(f"{name}: {fmt} storage and associated scales disagree")
    if not quantized and fmt not in {"F64", "F32", "BF16", "F16", "I64", "I32", "BOOL"}:
        raise ValueError(f"{name}: unsupported source dtype {fmt}")
    if packed:
        shape = (shape[0], shape[1] * 2)
    first, end = (0, shape[0]) if shape else (0, 1)
    distributed_table = isinstance(module, RowParallelEmbedding) and name.endswith(".weight")
    if distributed_table:
        if shape != (module.num_embeddings, module.embedding_dim):
            raise ValueError(f"{name}: wrong global table shape {shape}")
        first, end = module.start_row, module.end_row
    local_shape = (end - first, *shape[1:]) if shape else ()
    if local_shape != tuple(target.shape):
        raise ValueError(f"{name}: checkpoint shape {local_shape}, model expects {tuple(target.shape)}")

    row_block, column_block = 1, 1
    if quantized:
        if len(shape) != 2:
            raise ValueError(f"{name}: expected a quantized matrix")
        column_block = 32
        row_block = 1 if packed or distributed_table else 32
        if (name.endswith(".wo_a.weight") and
                scale_shape == ((shape[0] + 127) // 128, (shape[1] + 127) // 128) and
                min(shape) >= 128):
            row_block = column_block = 128
        expected = ((shape[0] + row_block - 1) // row_block, (shape[1] + column_block - 1) // column_block)
        if scale_shape != expected:
            raise ValueError(f"{name}: scale shape {scale_shape}, expected {expected}")
        if scale_dtype not in {"F8_E8M0", "F32", "BF16"}:
            raise ValueError(f"{name}: unsupported scale encoding {scale_dtype}")
    return first, end, row_block, column_block, packed


def _fill_parameter(name, tensor, scale, module, target):
    shape = tuple(tensor.get_shape())
    first, end, row_block, column_block, packed = _layout(
        name, shape, tensor.get_dtype(), tuple(scale.get_shape()) if scale is not None else None,
        scale.get_dtype() if scale is not None else None, module, target,
    )
    if not shape:
        target.copy_(tensor[()])
        return
    # Cap intermediate CPU tensors during dequantization, especially Engram.
    row_elements = target[0:1].numel() if end > first else 1
    rows = max(row_block, (2**20 // max(row_elements, 1) // row_block) * row_block)
    for start in range(first, end, rows):
        stop = min(start + rows, end)
        values = tensor[start:stop]
        if scale is not None:
            block_scales = scale[start // row_block:(stop + row_block - 1) // row_block]
            values = _decode_rows(values, block_scales, row_block, column_block, packed)
        target[start-first:stop-first].copy_(values)


def _map_keys(model, paths):
    source_keys = {}
    for source in paths:
        name = _target_name(source)
        if name in source_keys:
            raise ValueError(f"duplicate normalized checkpoint key {name}")
        source_keys[name] = source

    required = model.state_dict(keep_vars=True)
    missing = required.keys() - source_keys.keys()
    if missing:
        raise ValueError(f"missing {len(missing)} checkpoint tensors, e.g. {sorted(missing)[:4]}")
    unused = set(source_keys) - required.keys()
    unexpected = [key for key in unused
                  if not (key.endswith(".scale") and key[:-6] + ".weight" in required)
                  and not _excluded(key, model)]
    if unexpected:
        raise ValueError(f"unknown backbone checkpoint tensors: {sorted(unexpected)[:8]}")

    return source_keys, required


@torch.no_grad()
def load_checkpoint(model: nn.Module, directory, device="cpu") -> None:
    """Materialize the rank-local model, failing on missing or unknown backbone weights.

    Use before optimizer creation. The model's parameter dtypes set the target
    precision. Only text-backbone weights are included in a text model.
    """
    directory = Path(directory)
    device = torch.device(device)
    paths = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    source_keys, required = _map_keys(model, paths)

    # Open only the shards required on this rank. safe_open memory maps files.
    with ExitStack() as stack:
        handles = {}
        def get_slice(key):
            source = source_keys[key]
            shard = paths[source]
            if shard not in handles:
                handles[shard] = stack.enter_context(safe_open(directory / shard, framework="pt", device="cpu"))
            return handles[shard].get_slice(source)

        for name, original in required.items():
            module_name, _, attr = name.rpartition(".")
            module = model.get_submodule(module_name)
            target = original
            if target.device != device:
                target = torch.empty(original.shape, dtype=original.dtype, device=device)
            tensor = get_slice(name)
            scale_name = name[:-7] + ".scale" if name.endswith(".weight") else None
            scale = get_slice(scale_name) if scale_name in source_keys else None
            _fill_parameter(name, tensor, scale, module, target)
            if target is not original:
                if isinstance(original, nn.Parameter):
                    target = nn.Parameter(target, requires_grad=original.requires_grad)
                setattr(module, attr, target)

    # Token maps, RoPE buffers, etc., are constructed separately from weights.
    for name, value in model.named_buffers():
        if value.device != device:
            if value.is_meta:
                raise ValueError(f"{name}: a derived buffer must be initialized before loading")
            module_name, _, attr = name.rpartition(".")
            setattr(model.get_submodule(module_name), attr, value.to(device))
