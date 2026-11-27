"""Prepare reproducible, unpacked text SFT examples using the checkpoint's encoder."""
import argparse
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path


def encode_chat(messages, render, tokenizer, max_length, allow_images=False):
    """Label assistant content and its end-of-turn token, including in earlier turns."""
    if len(messages) < 2 or len(messages) % 2:
        raise ValueError("Expected complete user/assistant turns")
    previous = ""
    spans = []
    for i, message in enumerate(messages):
        role = ("user", "assistant")[i % 2]
        content = message["content"]
        image_turn = allow_images and role == "user" and isinstance(content, list)
        if message["role"] != role or not (isinstance(content, str) or image_turn):
            raise ValueError("Expected alternating user/assistant text messages")
        current = render(messages[:i + 1], thinking_mode="chat")
        if not current.startswith(previous):
            raise ValueError("Conversation encoder changed a preceding turn")
        if role == "assistant":
            spans.append((len(previous), len(current)))
        previous = current

    encoded = tokenizer(previous, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"][:max_length]
    labels = []
    cursor = 0
    for token, (start, end) in zip(ids, encoded["offset_mapping"]):
        while cursor < len(spans) and start >= spans[cursor][1]:
            cursor += 1
        supervised = False
        if cursor < len(spans):
            left, right = spans[cursor]
            if start < left < end or start < right < end:
                raise ValueError("A token crosses an assistant target boundary")
            supervised = left <= start < end <= right
        labels.append(token if supervised else -100)
    if not any(label != -100 for label in labels[1:]):
        return None
    return {"input_ids": ids, "labels": labels}


def records(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def validated(row, vocab_size):
    ids, labels = row["input_ids"], row["labels"]
    if len(ids) != len(labels) or len(ids) < 2:
        raise ValueError("input_ids and unshifted labels must have equal length >= 2")
    for token, label in zip(ids, labels):
        if type(token) is not int or not 0 <= token < vocab_size:
            raise ValueError("Token outside model vocabulary")
        if type(label) is not int or label not in (-100, token):
            raise ValueError("Each unshifted label must equal its token or -100")
    if all(label == -100 for label in labels[1:]):
        raise ValueError("No supervised next-token target")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-jsonl", type=Path, help="Local rows with a messages field")
    parser.add_argument("--vision", action="store_true", help="Expand image_url blocks from local source rows")
    parser.add_argument("--split", choices=["train_sft", "test_sft"], default="train_sft")
    parser.add_argument("--revision", help="UltraChat dataset Git revision")
    parser.add_argument("--limit", type=int, help="Stop after this many usable rows")
    parser.add_argument("--max-length", type=int, default=512)
    args = parser.parse_args()
    if args.vision and not args.source_jsonl:
        parser.error("--vision requires --source-jsonl")
    if args.max_length < 2 or (args.limit is not None and args.limit < 1):
        parser.error("Need max-length >= 2 and a positive limit")
    from transformers import PreTrainedTokenizerFast
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(args.checkpoint / "tokenizer.json"))
    spec = importlib.util.spec_from_file_location("deepseek_encoding", args.checkpoint / "encoding/encoding.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if args.vision:
        from .config import ModelArgs
        from .image_data import encode_vision_chat
        cfg = ModelArgs.from_hf(json.loads((args.checkpoint / "config.json").read_text()))
        spec = importlib.util.spec_from_file_location("deepseek_image_processor", args.checkpoint / "inference/image_processor.py")
        processor = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = processor
        spec.loader.exec_module(processor)
    if args.source_jsonl:
        rows = records(args.source_jsonl)
        origin = str(args.source_jsonl)
    else:
        from datasets import load_dataset
        from huggingface_hub import HfApi
        name = "HuggingFaceH4/ultrachat_200k"
        revision = HfApi().dataset_info(name, revision=args.revision).sha
        origin = f"{name}@{revision}/{args.split}"
        rows = load_dataset(name, split=args.split, revision=revision, streaming=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with tempfile.NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        with temp.open("w", encoding="utf-8") as stream:
            for i, row in enumerate(rows):
                if args.vision:
                    example = encode_vision_chat(row["messages"], module.encode_messages, tokenizer, processor,
                                                 cfg, args.source_jsonl.parent, args.max_length)
                else:
                    example = encode_chat(row["messages"], module.encode_messages, tokenizer, args.max_length)
                if example is None:
                    continue
                example["source"] = f"{origin}#{i}"
                stream.write(json.dumps(example) + "\n")
                count += 1
                if count == args.limit:
                    break
        if not count:
            raise ValueError("No usable examples. Check the data and maximum length.")
        os.replace(temp, args.output)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Wrote {count} examples from {origin} to {args.output}")


if __name__ == "__main__":
    main()
