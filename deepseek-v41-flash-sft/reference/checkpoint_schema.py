"""Validate release tensor names, shapes and quantization formats using headers alone."""
import argparse
from collections import Counter
import json
from pathlib import Path

from safetensors import safe_open
import torch

from .checkpoint import _layout, _map_keys
from .config import ModelArgs
from .model import Transformer


def local_headers(directory):
    mapping = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    metadata = {}
    for filename in sorted(set(mapping.values())):
        with safe_open(directory / filename, framework="pt", device="cpu") as f:
            for name in f.keys():
                if mapping.get(name) != filename:
                    raise ValueError(f"{name}: shard contents disagree with index")
                tensor = f.get_slice(name)
                metadata[name] = (tuple(tensor.get_shape()), tensor.get_dtype())
    if metadata.keys() != mapping.keys():
        raise ValueError("Some indexed tensors are absent from shard headers")
    return metadata


def remote_headers(repo, revision):
    from huggingface_hub import get_safetensors_metadata

    header = get_safetensors_metadata(repo, revision=revision)
    metadata = {}
    for filename, file in header.files_metadata.items():
        for name, tensor in file.tensors.items():
            if header.weight_map.get(name) != filename:
                raise ValueError(f"{name}: remote shard contents disagree with index")
            metadata[name] = (tuple(tensor.shape), tensor.dtype)
    if metadata.keys() != header.weight_map.keys():
        raise ValueError("Some indexed tensors are absent from remote shard headers")
    return metadata


def validate_schema(model, metadata):
    source, required = _map_keys(model, metadata)
    for name, parameter in required.items():
        shape, dtype = metadata[source[name]]
        scale_name = name[:-7] + ".scale" if name.endswith(".weight") else None
        scale_shape, scale_dtype = metadata[source[scale_name]] if scale_name in source else (None, None)
        module = model.get_submodule(name.rpartition(".")[0])
        _layout(name, shape, dtype, scale_shape, scale_dtype, module, parameter)
    return {
        "source_tensors": len(metadata),
        "validated_model_tensors": len(required),
        "validated_model_elements": sum(x.numel() for x in required.values()),
        "source_tensor_counts_by_dtype": dict(Counter(fmt for _, fmt in metadata.values())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, help="local released snapshot")
    source.add_argument("--repo", help="Hub ID; fetches headers, tokenizer and config only")
    parser.add_argument("--revision", default="main", help="Hub branch, tag, or commit")
    parser.add_argument("--include-vision", action="store_true")
    args = parser.parse_args()

    if args.repo:
        from huggingface_hub import HfApi, hf_hub_download
        revision = HfApi().model_info(args.repo, revision=args.revision).sha
        metadata = remote_headers(args.repo, revision)
        config_path = Path(hf_hub_download(args.repo, "config.json", revision=revision))
        tokenizer_path = hf_hub_download(args.repo, "tokenizer.json", revision=revision)
    else:
        revision = None
        metadata = local_headers(args.checkpoint)
        config_path = args.checkpoint / "config.json"
        tokenizer_path = str(args.checkpoint / "tokenizer.json")

    from transformers import PreTrainedTokenizerFast
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=tokenizer_path)
    config = ModelArgs.from_hf(json.loads(config_path.read_text()))
    with torch.device("meta"):
        model = Transformer(config, tokenizer=tokenizer, include_vision=args.include_vision)
    print(json.dumps({"revision": revision, **validate_schema(model, metadata)}, indent=2))


if __name__ == "__main__":
    main()
