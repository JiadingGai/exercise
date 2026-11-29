"""Run teacher-forced, full-parameter text SFT on a fixture or local HF checkpoint."""
import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .config import ModelArgs
from .context_parallel import context_size, parallel_groups, sync_context_grads
from .data import records, validated
from .model import Transformer
from .parallel import sync_replicated_parameters


def shifted_loss(logits, labels):
    return F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                           labels[:, 1:].reshape(-1), ignore_index=-100)


def example_tensors(row, device):
    return tuple(torch.tensor([row[key]], dtype=torch.long, device=device) for key in ("input_ids", "labels"))


@contextmanager
def distributed(device_arg, context_parallel_size=1):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device(device_arg)
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", device.index or 0)))
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        with parallel_groups(context_parallel_size):
            yield device
    finally:
        if world > 1:
            dist.destroy_process_group()


def create_model(checkpoint, device, dtype, seed, include_vision=False, cpu_offload=False, sparse_engram=False,
                 max_seq_len=None, block_chunk_size=None, attention_query_chunk_size=None, index_key_chunk_size=None,
                 checkpoint_layers=None, tiny_vocab_size=None, tiny_width=None, indexer_loss_weight=None):
    if tiny_vocab_size is not None and (checkpoint is not None or tiny_vocab_size < ModelArgs.vocab_size):
        raise ValueError(f"tiny_vocab_size requires a tiny model and at least {ModelArgs.vocab_size} entries")
    if tiny_width is not None and checkpoint is not None:
        raise ValueError("tiny_width requires a tiny model")
    torch.manual_seed(seed)
    saved_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        args = (ModelArgs.tiny(tiny_width) if checkpoint is None else
                ModelArgs.from_hf(json.loads((checkpoint / "config.json").read_text())))
        if indexer_loss_weight is not None:
            if not 0 <= indexer_loss_weight < float("inf"):
                raise ValueError("indexer_loss_weight must be finite and nonnegative")
            args.indexer_loss_weight = indexer_loss_weight
        if tiny_vocab_size is not None:
            args.vocab_size = args.engram_compressed_vocab_size = tiny_vocab_size
            args.image_token_id = tiny_vocab_size - 1
        if max_seq_len is not None:
            if max_seq_len < 2 or (checkpoint is not None and max_seq_len > args.max_seq_len):
                raise ValueError(f"Invalid training sequence limit {max_seq_len} for this configuration")
            args.max_seq_len = max_seq_len
        for name, value in (("block_chunk_size", block_chunk_size),
                            ("attention_query_chunk_size", attention_query_chunk_size),
                            ("index_key_chunk_size", index_key_chunk_size)):
            if value is not None:
                if value < 1:
                    raise ValueError(f"{name} must be positive")
                setattr(args, name, value)
        if checkpoint_layers is not None:
            if checkpoint_layers < 0:
                raise ValueError("checkpoint_layers must be nonnegative")
            args.checkpoint_layers = checkpoint_layers
        if checkpoint is None:
            model = Transformer(args, include_vision=include_vision).to(device)
            sync_replicated_parameters(model)
            if cpu_offload:
                from .offload import enable_cpu_offload
                enable_cpu_offload(model.cpu(), device, sparse_engram)
            return model
        from transformers import PreTrainedTokenizerFast
        from .checkpoint import load_checkpoint
        tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(checkpoint / "tokenizer.json"))
        with torch.device("meta"):
            model = Transformer(args, tokenizer=tokenizer, include_vision=include_vision)
        load_checkpoint(model, checkpoint, device="cpu" if cpu_offload else device)
        if cpu_offload:
            from .offload import enable_cpu_offload
            enable_cpu_offload(model, device, sparse_engram)
        return model
    finally:
        torch.set_default_dtype(saved_dtype)


def forward_context(cpu_offload, device):
    if cpu_offload:
        from .offload import offload_saved_tensors
        return offload_saved_tensors(device)
    return nullcontext()


def fixture():
    ids = [1, 9, 17, 30, 9, 21, 11, 7, 1]
    return {"input_ids": ids, "labels": [-100] * 4 + ids[4:]}


def repeat_rows(dataset, vocab):
    while True:
        seen = False
        for row in records(dataset) if dataset else [fixture()]:
            seen = True
            yield validated(row, vocab)
        if not seen:
            raise ValueError("Dataset is empty")


def file_hash(path):
    if not path:
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rank_world():
    return (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)


def agree_on_run(settings):
    if dist.is_initialized():
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, settings)
        if any(x != settings for x in gathered):
            raise ValueError("Model-parallel ranks must share the same data, config and options")


def save_step(out, step, model, optimizer, settings):
    rank, world = rank_world()
    stepdir = out / f"step-{step:08d}"
    stepdir.mkdir(parents=True, exist_ok=True)
    if (stepdir / "complete.json").exists():
        raise FileExistsError(f"Refusing to replace completed checkpoint {stepdir}")
    # CP replicas have identical weights and optimizer state after gradient SUM.
    # Save once per EP owner, at global rank ep_rank * context_parallel_size.
    if rank % context_size() == 0:
        dest = stepdir / f"rank-{rank:05d}.pt"
        temp = dest.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step}, temp)
        os.replace(temp, dest)
    if world > 1:
        dist.barrier()
    if rank == 0:
        temp = stepdir / "manifest.tmp"
        temp.write_text(json.dumps({"step": step, "settings": settings}, indent=2))
        os.replace(temp, stepdir / "complete.json")
    if world > 1:
        dist.barrier()


def restore(stepdir, model, optimizer, settings):
    manifest = json.loads((stepdir / "complete.json").read_text())
    saved = manifest["settings"]
    # Manifests written before chunked training have no sizing fields.
    saved.setdefault("loss_chunk_size", 128)
    saved.setdefault("context_parallel_size", 1)
    for key in ("block_chunk_size", "attention_query_chunk_size", "index_key_chunk_size", "checkpoint_layers"):
        saved["config"].setdefault(key, getattr(ModelArgs, key))
    if "indexer_loss_weight" not in saved["config"]:
        if settings["config"]["indexer_loss_weight"] != 0:
            raise ValueError("This checkpoint predates indexer training. Resume its CE-only objective "
                             "with --indexer-loss-weight 0.")
        saved["config"]["indexer_loss_weight"] = 0.0
    if saved != settings:
        raise ValueError("Checkpoint training settings or data differ from the current run")
    rank, _ = rank_world()
    writer = rank - rank % context_size()
    payload = torch.load(stepdir / f"rank-{writer:05d}.pt", map_location="cpu", weights_only=True, mmap=True)
    if payload["step"] != manifest["step"]:
        raise ValueError("Rank checkpoint and manifest disagree")
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    return manifest["step"]


def example_loss(model, row, device, loss_chunk_size=128, *, indexer_loss_weight=None, return_components=False):
    inputs, labels = example_tensors(row, device)
    spans = row.get("images")
    images = None
    if spans:
        if model.vision is None:
            raise ValueError("Prepared row contains image spans. Train with --vision.")
        from .image_data import deserialize_image
        images = [[deserialize_image(item) for item in spans]]
    loss = model.sft_loss(inputs, labels, images=images, chunk_size=loss_chunk_size,
                          indexer_loss_weight=indexer_loss_weight, return_components=return_components)
    return loss, labels


def run(args, device):
    rank, world = rank_world()
    if getattr(args, "context_parallel_size", context_size()) != context_size():
        raise ValueError("Trainer context-parallel size differs from the initialized process groups")
    model = create_model(args.checkpoint, device, getattr(torch, args.dtype), args.seed,
                         include_vision=args.vision, cpu_offload=args.cpu_offload,
                         sparse_engram=args.cpu_offload and args.optimizer == "sgd",
                         max_seq_len=getattr(args, "max_seq_len", None),
                         block_chunk_size=getattr(args, "block_chunk_size", None),
                         attention_query_chunk_size=getattr(args, "attention_query_chunk_size", None),
                         index_key_chunk_size=getattr(args, "index_key_chunk_size", None),
                         checkpoint_layers=getattr(args, "checkpoint_layers", None),
                         tiny_vocab_size=getattr(args, "tiny_vocab_size", None),
                         tiny_width=getattr(args, "tiny_width", None),
                         indexer_loss_weight=getattr(args, "indexer_loss_weight", None))
    model.args.attention_qdq = args.attention_qdq
    loss_chunk_size = getattr(args, "loss_chunk_size", 128)
    params = [p for p in model.parameters() if p.requires_grad]
    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, foreach=False)
    else:
        optimizer = torch.optim.SGD(params, lr=args.lr, foreach=False)
    # A resume uses the same samples in the same order on every model-parallel rank.
    settings = {"world_size": world, "context_parallel_size": context_size(), "dtype": args.dtype, "optimizer": args.optimizer,
                "loss_chunk_size": loss_chunk_size,
                "lr": args.lr, "seed": args.seed, "train_sha256": file_hash(args.data),
                "eval_sha256": file_hash(args.eval_data),
                "config": json.loads(json.dumps(asdict(model.args)))}
    if args.vision:
        settings["include_vision"] = True
    agree_on_run(settings)
    rows = repeat_rows(args.data, model.args.vocab_size)
    start = restore(args.resume, model, optimizer, settings) if args.resume else 0
    if start >= args.steps:
        raise ValueError("--steps is the total target step and must exceed the resumed step")
    for _ in range(start):
        next(rows)
    for step in range(start + 1, args.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with forward_context(args.cpu_offload, device):
            (loss, ce, indexer_kl), labels = example_loss(model, next(rows), device, loss_chunk_size,
                                                         return_components=True)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        loss.backward()
        sync_context_grads(model, device)
        optimizer.step()
        if rank == 0:
            print(json.dumps({"step": step, "loss": loss.item(), "ce": ce.item(), "indexer_kl": indexer_kl.item(),
                              "targets": labels[:, 1:].ne(-100).sum().item()}), flush=True)
        if args.save_every and (step % args.save_every == 0 or step == args.steps):
            save_step(args.output, step, model, optimizer, settings)
    if args.eval_data:
        model.eval()
        total, tokens = 0.0, 0
        with torch.no_grad():
            for row in records(args.eval_data):
                loss, labels = example_loss(model, validated(row, model.args.vocab_size), device,
                                            loss_chunk_size, indexer_loss_weight=0.0)
                n = int(labels[:, 1:].ne(-100).sum())
                total += loss.item() * n
                tokens += n
        if tokens == 0:
            raise ValueError("Empty evaluation data")
        if rank == 0:
            print(json.dumps({"eval_loss": total / tokens, "eval_targets": tokens}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--tiny", action="store_true")
    source.add_argument("--checkpoint", type=Path)
    p.add_argument("--tiny-vocab-size", type=int, help="Vocabulary capacity for a randomly initialized tiny model")
    p.add_argument("--tiny-width", type=int, help="Hidden width for the five-block tiny model (default: 32)")
    p.add_argument("--cpu-offload", action="store_true", help="Keep routed experts and Engram tables on CPU")
    p.add_argument("--context-parallel-size", type=int, default=1,
                   help="Ranks sharing a sequence; remaining parallel degree shards routed experts and Engram tables")
    p.add_argument("--vision", action="store_true", help="Load the vision tower and train on prepared image spans")
    p.add_argument("--attention-qdq", action="store_true", help="Emulate attention cache rounding with a straight-through gradient")
    p.add_argument("--indexer-loss-weight", type=float, default=ModelArgs.indexer_loss_weight,
                   help="Weight on the CSA2 indexer KL in SFT (default: 1.0; 0 trains with CE alone)")
    p.add_argument("--data", type=Path)
    p.add_argument("--eval-data", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--dtype", choices=["float32", "bfloat16"], help="Default: bfloat16 for checkpoints, float32 for --tiny")
    p.add_argument("--max-seq-len", type=int, help="Maximum tokens per example within the checkpoint context limit")
    p.add_argument("--block-chunk-size", type=int, help="Token rows per chunk for token-wise transformer operations")
    p.add_argument("--attention-query-chunk-size", type=int, help="Maximum query rows in one CSA2 tile")
    p.add_argument("--index-key-chunk-size", type=int, help="Maximum indexer keys scored in one tile")
    p.add_argument("--checkpoint-layers", type=int, help="Long-sequence transformer blocks per checkpoint group (0 disables)")
    p.add_argument("--loss-chunk-size", default=128, type=int,
                   help="Maximum supervised tokens projected to vocabulary logits at once")
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--save-every", type=int, default=1000,
                   help="Checkpoint interval in steps. Use 0 to disable all checkpoint writes.")
    p.add_argument("--optimizer", choices=["sgd", "adamw"], default="sgd")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=41)
    args = p.parse_args()
    args.dtype = args.dtype or ("bfloat16" if args.checkpoint else "float32")
    if args.steps < 1 or args.save_every < 0 or not 0 < args.lr < float("inf"):
        p.error("steps and learning rate must be positive and finite, and save-every must be nonnegative")
    if args.checkpoint and not args.data:
        p.error("--checkpoint requires --data")
    if args.tiny_vocab_size is not None and (not args.tiny or args.tiny_vocab_size < ModelArgs.vocab_size):
        p.error(f"--tiny-vocab-size requires --tiny and at least {ModelArgs.vocab_size} entries")
    if args.tiny_width is not None:
        if not args.tiny:
            p.error("--tiny-width requires --tiny")
        try:
            ModelArgs.tiny(args.tiny_width)
        except ValueError as exc:
            p.error(str(exc))
    if args.max_seq_len is not None and args.max_seq_len < 2:
        p.error("--max-seq-len must allow at least two tokens")
    if args.checkpoint_layers is not None and args.checkpoint_layers < 0:
        p.error("--checkpoint-layers must be nonnegative")
    if not 0 <= args.indexer_loss_weight < float("inf"):
        p.error("--indexer-loss-weight must be finite and nonnegative")
    if any(value is not None and value < 1 for value in
           (args.block_chunk_size, args.attention_query_chunk_size, args.index_key_chunk_size, args.loss_chunk_size)):
        p.error("Chunk sizes must be positive")
    if args.context_parallel_size < 1:
        p.error("--context-parallel-size must be positive")
    with distributed(args.device, args.context_parallel_size) as device:
        run(args, device)


if __name__ == "__main__":
    main()
