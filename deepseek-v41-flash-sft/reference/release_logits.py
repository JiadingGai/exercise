"""Dump teacher-forced all-position logits from DeepSeek's official GPU runtime."""

import argparse
import json
import os
from pathlib import Path
import sys


def read_row(data_path, row):
    if row < 0:
        raise ValueError("--row counts JSONL records starting at zero")
    with data_path.open(encoding="utf-8") as records:
        lines = (line for line in records if line.strip())
        for number, line in enumerate(lines):
            if number == row:
                record = json.loads(line)
                ids = record["input_ids"]
                if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids):
                    raise ValueError("input_ids must be a nonempty list of nonnegative token IDs")
                if any(k in record for k in ("images", "pixel_values", "token_types")):
                    raise ValueError("This oracle expects a text-only record")
                if not all(record.get("attention_mask", [1] * len(ids))):
                    raise ValueError("Pass a single unpadded token row")
                return ids
    raise ValueError(f"No row {row} in {data_path}")


def full_logits(model, ids):
    """Keep the official prefill intact, requesting every position at its head."""
    def request_every_position(module, args, kwargs):
        return args, {**kwargs, "full_logits": True}

    handle = model.head.register_forward_pre_hook(request_every_position, with_kwargs=True)
    try:
        _, logits, _ = model(ids, start_pos=0)
    finally:
        handle.remove()
    if logits.ndim != 3 or logits.shape[:2] != ids.shape:
        raise RuntimeError(f"Unexpected official logits {tuple(logits.shape)} for {tuple(ids.shape)}")
    return logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-dir", type=Path, required=True,
                        help="Official snapshot's inference/ directory containing model.py and config.json")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Converted tensor-parallel checkpoint")
    parser.add_argument("--data", type=Path, required=True, help="JSONL containing one unpadded input_ids array per row")
    parser.add_argument("--row", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    ids = read_row(options.data, options.row)

    import torch
    import torch.distributed as dist
    from safetensors.torch import load_model
    from transformers import AutoTokenizer

    release = options.release_dir.resolve()
    if not (release / "model.py").is_file():
        raise ValueError(f"Cannot find released model.py in {release}")
    sys.path.insert(0, str(release))
    from model import ModelArgs, Transformer

    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    weights = options.checkpoint / f"model{rank}-mp{world}.safetensors"
    if not weights.is_file():
        raise ValueError(f"Missing {weights}; convert the checkpoint for a tensor-parallel size of {world}")
    with (release / "config.json").open(encoding="utf-8") as stream:
        args = ModelArgs(**json.load(stream))
    if max(ids) >= args.vocab_size:
        raise ValueError("Input ID outside the released vocabulary")
    args.max_batch_size = 1
    args.max_seq_len = len(ids)
    args.temperature = 0

    torch.cuda.set_device(local_rank)
    if world > 1:
        dist.init_process_group("nccl")
    try:
        torch.set_default_dtype(torch.bfloat16)
        tokenizer = AutoTokenizer.from_pretrained(options.checkpoint, local_files_only=True)
        with torch.device("cuda"):
            model = Transformer(args, tokenizer)
        load_model(model, str(weights), strict=True)
        torch.set_default_device("cuda")
        tokens = torch.tensor([ids], dtype=torch.long)
        with torch.inference_mode():
            logits = full_logits(model.eval(), tokens)
        if rank == 0:
            options.output.parent.mkdir(parents=True, exist_ok=True)
            tmp = options.output.with_name(f".{options.output.name}.{os.getpid()}.tmp")
            try:
                torch.save({"input_ids": tokens.cpu(), "logits": logits.float().cpu()}, tmp)
                os.replace(tmp, options.output)
            finally:
                tmp.unlink(missing_ok=True)
            print(f"Saved {tuple(logits.shape)} FP32 logits to {options.output}", flush=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
