"""Compare two independent full-SFT runs using the same row, weights and objective."""
import argparse
import fnmatch
import importlib
from itertools import islice
import json
from pathlib import Path

import torch
import torch.distributed as dist

from .context_parallel import SequenceShard, sync_context_grads
from .data import records, validated
from .model import context_shifted_loss
from .train import create_model, distributed, example_tensors, fixture, rank_world, shifted_loss, forward_context


def capture(args, device):
    model = create_model(args.checkpoint, device, getattr(torch, args.dtype), args.seed,
                         include_vision=args.vision, cpu_offload=args.cpu_offload,
                         max_seq_len=args.max_seq_len, block_chunk_size=args.block_chunk_size,
                         attention_query_chunk_size=args.attention_query_chunk_size,
                         index_key_chunk_size=args.index_key_chunk_size, checkpoint_layers=args.checkpoint_layers)
    model.args.attention_qdq = args.attention_qdq
    config = model.args
    if args.adapter:
        module, name = args.adapter.split(":")
        model = getattr(importlib.import_module(module), name)(model)
    model.train()
    row = next(islice(records(args.data), args.row, None), None) if args.data else fixture()
    if row is None:
        raise ValueError("No such dataset row")
    ids, labels = example_tensors(validated(row, config.vocab_size), device)
    seq = SequenceShard.for_length(ids.size(1))
    spans = row.get("images", [])
    images = None
    if spans:
        if not args.vision:
            raise ValueError("Prepared row contains images. Use --vision.")
        from .image_data import deserialize_image
        images = [[deserialize_image(item) for item in spans]]
    rank, world = rank_world()
    dest = args.output / f"rank-{rank:05d}"
    dest.mkdir(parents=True, exist_ok=False)
    keys = []

    def save(name, value):
        torch.save(value.detach().cpu() if value is not None else None, dest / (name + ".pt"))
        keys.append(name)

    save("input_ids", ids)
    save("labels", labels)
    if images:
        import hashlib
        fingerprint = hashlib.sha256(json.dumps(spans, sort_keys=True).encode()).digest()
        save("image_digest", torch.tensor(list(fingerprint), dtype=torch.uint8))
    handles = []
    for name, module in model.named_modules():
        if any(fnmatch.fnmatchcase(name, pattern) for pattern in args.activation):
            def hook(_, inputs, output, key=name):
                # Block.forward returns (residual streams, next hc_pre weights).
                if isinstance(output, tuple):
                    for i, value in enumerate(output):
                        save(f"activation.{key}.{i}", value)
                else:
                    save("activation." + key, output)
            handles.append(module.register_forward_hook(hook))
    if args.activation and not handles:
        raise ValueError("No modules matched --activation")
    try:
        with forward_context(args.cpu_offload, device):
            if args.logit_position or seq.size > 1:
                length = ids.size(1)
                if any(not -length <= p < length for p in args.logit_position):
                    raise ValueError("Requested logit position outside this example")
                hidden = model.forward_hidden(ids, images=images, stage_output=True)
                with torch.no_grad():
                    if args.logit_position:
                        positions = torch.tensor([p % length for p in args.logit_position], dtype=torch.long)
                        save("logit_positions", positions)
                        local = positions - seq.start
                        sampled = hidden.index_select(1, local.clamp(0, seq.local_length - 1).to(hidden.device))
                        logits = model.head(sampled.to(model.head.weight.device))
                        if seq.size > 1:
                            remote = (local < 0) | (local >= seq.valid_length)
                            logits.masked_fill_(remote.to(logits.device)[None, :, None], 0)
                            dist.all_reduce(logits, group=seq.group)
                    else:
                        logits = model.head(hidden[:, :seq.valid_length].to(model.head.weight.device))
                loss = context_shifted_loss(model.head, hidden, labels, args.loss_chunk_size, seq)
            else:
                logits = model(ids, images=images) if images else model(ids)
                loss = shifted_loss(logits, labels)
        save("logits", logits)
        save("loss", loss)
    finally:
        for handle in handles:
            handle.remove()
    # Activation checkpoints replay modules in backward. Capture each actual
    # forward output once, including when replay spans several whole layers.
    loss.backward()
    sync_context_grads(model, device)
    gradients = 0
    for name, parameter in model.named_parameters():
        if any(fnmatch.fnmatchcase(name, pattern) for pattern in args.grad):
            save("grad." + name, parameter.grad)
            gradients += 1
    if args.grad and not gradients and world == 1:
        raise ValueError("No parameters matched --grad")
    manifest = {"world_size": world, "context_parallel_size": seq.size, "start": seq.start, "keys": keys}
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2))


def compare_values(key, expected, actual, atol, rtol):
    if expected is None or actual is None:
        if expected is not actual:
            raise AssertionError(f"{key}: only one computation has a gradient")
        return
    if expected.shape != actual.shape:
        raise AssertionError(f"{key}: shapes differ {expected.shape} vs {actual.shape}")
    if not expected.is_floating_point():
        torch.testing.assert_close(actual, expected, atol=0, rtol=0, msg=key)
        return
    # Reduce one chunk at a time for large disk-backed gradient matrices.
    e, a = expected.reshape(-1), actual.reshape(-1)
    worst, bad = 0.0, 0
    for i in range(0, e.numel(), 1024 * 1024):
        x, y = e[i:i+1024*1024].double(), a[i:i+1024*1024].double()
        delta = (x - y).abs()
        ok = torch.isfinite(x) & torch.isfinite(y) & (delta <= atol + rtol * x.abs())
        bad += (~ok).sum().item()
        worst = max(worst, delta.nan_to_num(nan=float("inf")).max().item())
    print(f"{key}: max_abs={worst:.7g}, outside_tolerance={bad}")
    if bad:
        raise AssertionError(f"First mismatching tensor: {key}")


def read_tensor(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def compare(args):
    if args.atol < 0 or args.rtol < 0:
        raise ValueError("Tolerances must be nonnegative")
    expected_dir = args.expected / "rank-00000"
    manifest = json.loads((expected_dir / "manifest.json").read_text())
    if args.release:
        if "logit_positions" in manifest["keys"]:
            raise ValueError("Use a full-logit capture to compare with --release")
        other = read_tensor(args.release)
        compare_values("input_ids", read_tensor(expected_dir / "input_ids.pt"), other["input_ids"], 0, 0)
        cp_size = manifest.get("context_parallel_size", 1)
        length = other["input_ids"].size(1)
        if other["logits"].shape[:2] != other["input_ids"].shape:
            raise ValueError("Released logits must cover every input position")
        local_length = SequenceShard.padded_local_length(length, cp_size)
        for rank in range(cp_size):
            local_dir = args.expected / f"rank-{rank:05d}"
            local = read_tensor(local_dir / "logits.pt")
            start = json.loads((local_dir / "manifest.json").read_text()).get("start", 0)
            if start != rank * local_length:
                raise ValueError(f"Unexpected start position for context rank {rank}")
            compare_values(f"logits on context rank {rank}", other["logits"][:, start:start + local_length],
                           local, args.atol, args.rtol)
        return
    for rank in range(manifest["world_size"]):
        left = args.expected / f"rank-{rank:05d}"
        right = args.actual / left.name
        m1, m2 = (json.loads((d / "manifest.json").read_text()) for d in (left, right))
        if (m1["world_size"] != m2["world_size"] or set(m1["keys"]) != set(m2["keys"])
                or m1.get("context_parallel_size", 1) != m2.get("context_parallel_size", 1)
                or m1.get("start", 0) != m2.get("start", 0)):
            raise ValueError("Parallel layouts or selected tensor names differ")
        for name in m1["keys"]:
            compare_values(name, read_tensor(left / (name + ".pt")), read_tensor(right / (name + ".pt")),
                           args.atol, args.rtol)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cap = commands.add_parser("capture")
    source = cap.add_mutually_exclusive_group(required=True)
    source.add_argument("--tiny", action="store_true")
    source.add_argument("--checkpoint", type=Path)
    cap.add_argument("--cpu-offload", action="store_true")
    cap.add_argument("--context-parallel-size", type=int, default=1)
    cap.add_argument("--vision", action="store_true")
    cap.add_argument("--attention-qdq", action="store_true")
    cap.add_argument("--data", type=Path)
    cap.add_argument("--row", type=int, default=0)
    cap.add_argument("--logit-position", action="append", type=int, default=[],
                     help="Save logits at this position, while computing loss over all supervised tokens. Repeatable.")
    cap.add_argument("--loss-chunk-size", type=int, default=128)
    cap.add_argument("--max-seq-len", type=int)
    cap.add_argument("--block-chunk-size", type=int)
    cap.add_argument("--attention-query-chunk-size", type=int)
    cap.add_argument("--index-key-chunk-size", type=int)
    cap.add_argument("--checkpoint-layers", type=int)
    cap.add_argument("--output", type=Path, required=True)
    cap.add_argument("--dtype", choices=["float32", "bfloat16"], help="Defaults to BF16 for checkpoints and FP32 for --tiny")
    cap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cap.add_argument("--seed", type=int, default=41)
    cap.add_argument("--grad", action="append", default=[], help="Parameter name or glob, repeatable")
    cap.add_argument("--activation", action="append", default=[], help="Module name or glob, repeatable")
    cap.add_argument("--adapter", help="module:callable returning your model from an initialized reference model")
    cmp = commands.add_parser("compare")
    cmp.add_argument("--expected", type=Path, required=True)
    mode = cmp.add_mutually_exclusive_group(required=True)
    mode.add_argument("--actual", type=Path)
    mode.add_argument("--release", type=Path, help="Forward logits produced by reference.release_logits")
    cmp.add_argument("--atol", type=float, required=True)
    cmp.add_argument("--rtol", type=float, required=True)
    args = parser.parse_args()
    if args.command == "capture":
        if args.dtype is None:
            args.dtype = "bfloat16" if args.checkpoint else "float32"
        if args.loss_chunk_size < 1:
            cap.error("--loss-chunk-size must be positive")
        if args.row < 0 or (not args.data and (args.row or args.checkpoint)):
            cap.error("Use a nonnegative row index; pass --data when using a checkpoint")
        with distributed(args.device, args.context_parallel_size) as device:
            capture(args, device)
    else:
        compare(args)


if __name__ == "__main__":
    main()
