"""Fit a byte-level tokenizer and prepare assistant-only SFT rows from original UltraChat."""

import argparse
import importlib.util
from itertools import chain, islice
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .data import encode_chat, records, validated


DATASET = "openbmb/UltraChat"
REVISION = "f220fe796ce3ed62fbe1681b45ce6cbc9c6cabe0"
DEFAULT_VOCAB_SIZE = 2048
DEFAULT_TOKENIZER_TRAIN_ROWS = 8192


def messages(row):
    return [{"role": ("user", "assistant")[i % 2], "content": text}
            for i, text in enumerate(row["data"])]


def fit_tokenizer(rows, encoder, vocab_size):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    # Engram's tiny fixture reserves vocabulary entry 2 for padding.
    special = [encoder.bos_token, encoder.eos_token, "<|pad|>", encoder.USER_SP_TOKEN,
               encoder.ASSISTANT_SP_TOKEN, encoder.thinking_end_token]
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    if vocab_size < len(alphabet) + len(special):
        raise ValueError(f"Need at least {len(alphabet) + len(special)} tokens for bytes and special tokens")
    tokenizer.train_from_iterator(
        (message["content"] for row in rows for message in messages(row)),
        trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=special,
                           initial_alphabet=alphabet, show_progress=False),
    )
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", required=True, type=Path, help="Released encoding/encoding.py")
    parser.add_argument("--source-jsonl", type=Path, nargs="+", help="Read local OpenBMB JSONL shards")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=500000)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    parser.add_argument("--tokenizer-train-rows", type=int, default=DEFAULT_TOKENIZER_TRAIN_ROWS,
                        help="Fit BPE on this many original conversations")
    parser.add_argument("--tokenizer-only", action="store_true", help="Write tokenizer and manifest only")
    args = parser.parse_args()
    if args.limit < 1 or args.max_length < 2 or args.tokenizer_train_rows < 1 or args.vocab_size < 1:
        parser.error("Need positive limits and vocabulary size, and max-length of at least 2")
    if args.output.exists():
        parser.error("Output directory already exists")

    spec = importlib.util.spec_from_file_location("deepseek_encoding", args.encoder)
    encoder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(encoder)
    if args.source_jsonl:
        rows = chain.from_iterable(records(path) for path in args.source_jsonl)
        source = [str(path) for path in args.source_jsonl]
    else:
        from datasets import load_dataset

        rows = iter(load_dataset(DATASET, revision=REVISION, split="train", streaming=True))
        source = f"{DATASET}@{REVISION}/train"
    sample_size = args.tokenizer_train_rows if args.tokenizer_only else min(args.limit, args.tokenizer_train_rows)
    sample = list(islice(rows, sample_size))
    if not sample:
        raise ValueError("UltraChat input is empty")
    if args.tokenizer_only and len(sample) != sample_size:
        raise ValueError(f"Only {len(sample)} original conversations found for the requested {sample_size}")
    tokenizer = fit_tokenizer(sample, encoder, args.vocab_size)
    actual_vocab = len(tokenizer)
    if args.tokenizer_only and actual_vocab != args.vocab_size:
        raise ValueError(f"Fitted {actual_vocab} tokens from the requested {args.vocab_size}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".tiny-ultrachat-", dir=args.output.parent) as temp:
        stage = Path(temp) / "data"
        stage.mkdir()
        manifest = {"source": source, "vocab_size": args.vocab_size, "tokenizer_vocab_size": actual_vocab,
                    "tokenizer_train_rows": len(sample), "first_source_id": sample[0]["id"],
                    "last_source_id": sample[-1]["id"]}
        if not args.tokenizer_only:
            count = 0
            with (stage / "train.jsonl").open("w", encoding="utf-8") as stream:
                for row in chain(sample, rows):
                    example = encode_chat(messages(row), encoder.encode_messages, tokenizer, args.max_length)
                    if example is None:
                        continue
                    validated(example, args.vocab_size)
                    example["source_id"] = row["id"]
                    stream.write(json.dumps(example, separators=(",", ":")) + "\n")
                    count += 1
                    if count == args.limit:
                        break
            if count != args.limit:
                raise ValueError(f"Only {count} usable rows found for the requested {args.limit}")
            manifest.update(rows=count, max_length=args.max_length)
        tokenizer.backend_tokenizer.save(str(stage / "tokenizer.json"))
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(args.output)
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
