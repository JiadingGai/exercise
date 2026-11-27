"""Compare the tiny SFT backbone to a local checkout's inference/Transformer.forward.

Run as a standalone process: python -m reference.upstream_cpu --release work/DeepSeek-V4.1-Flash
Uses FP32 random weights, preprocessed patches, and dense CPU replacements for the
TileLang sparse-attention and Sinkhorn kernels. Attention QDQ is disabled on both
sides. The optional gradient comparison uses assistant-loss finite differences in
the upstream forward. No production GPU kernels or training code run here.
"""
import argparse
import importlib
import json
import sys
from dataclasses import asdict, fields, replace
from pathlib import Path
from types import ModuleType

import torch
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast

from .config import ModelArgs
from .model import Transformer
from .train import shifted_loss
from .vision_smoke import fixture


def sparse_attn(q, kv, sink, indices, scale):
    # Independently implement the sparse selection as a dense positional mask.
    # Counts preserve softmax multiplicity even if an index occurs twice.
    positions = torch.arange(kv.size(1))
    counts = (indices[..., None] == positions).sum(dim=-2)
    scores = torch.einsum("bthd,bnd->bthn", q, kv) * scale
    scores = scores + counts.float().log().unsqueeze(2)
    sink = sink[None, None, :, None].expand(*scores.shape[:-1], 1)
    probs = torch.cat((scores, sink), dim=-1).softmax(-1)
    return torch.einsum("bthn,bnd->bthd", probs[..., :-1], kv).contiguous()


def hc_split_sinkhorn(mixes, scales, base, n, iters, eps):
    pre = (mixes[..., :n] * scales[0] + base[:n]).sigmoid() + eps
    post = (mixes[..., n:2*n] * scales[1] + base[n:2*n]).sigmoid() * 2
    logits = (mixes[..., 2*n:] * scales[2] + base[2*n:]).unflatten(-1, (n, n))
    comb = logits.softmax(-1) + eps
    for step in range(iters):
        if step:
            comb = comb / (eps + comb.sum(-1, keepdim=True))
        comb = comb / (eps + comb.sum(-2, keepdim=True))
    return pre, post, comb


def unused_gemm(*args, **kwargs):
    raise AssertionError("Floating mode must use torch.nn.functional.linear")


def release_modules(release):
    path = release.resolve() / "inference"
    if not (path / "model.py").is_file():
        raise FileNotFoundError(path / "model.py")
    # The release imports its siblings by bare name; run this CLI in its own process.
    kernel = ModuleType("kernel")
    kernel.act_quant = lambda x, size, fmt, dtype, inplace: None
    kernel.fp4_act_quant = lambda x, size, inplace, **kwargs: None
    kernel.fp4_gemm = kernel.fp8_gemm = unused_gemm
    kernel.sparse_attn = sparse_attn
    kernel.hc_split_sinkhorn = hc_split_sinkhorn
    sys.modules["kernel"] = kernel
    sys.path.insert(0, str(path))
    return importlib.import_module("model"), importlib.import_module("engram")


def build_models(release):
    upstream, engram = release_modules(release)
    cfg = ModelArgs.tiny()
    # Include tokens which collapse under the released Engram normalizer.
    words = ["<unk>", "S", "s", "Ü", "u", " ", "  "] + [f"word{i}" for i in range(7, cfg.vocab_size)]
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(
        models.WordLevel({word: i for i, word in enumerate(words)}, unk_token="<unk>")))
    compressed_map, size = engram.build_compressed_token_map(tokenizer)
    cfg = replace(cfg, engram_head_dim=32, engram_compressed_vocab_size=size,
                  identity_tokenizer=False, vision_enabled=True)
    kwargs = asdict(cfg)
    up_args = upstream.ModelArgs(**{f.name: kwargs[f.name] for f in fields(upstream.ModelArgs) if f.name in kwargs},
                                 dtype="bf16", expert_dtype=None, max_batch_size=2,
                                 temperature=0, n_mtp_layers=0)
    model = Transformer(cfg, tokenizer, include_vision=True).eval()
    oracle = upstream.Transformer(up_args, tokenizer).float().eval()
    torch.testing.assert_close(model.engram_hash.token_map, torch.tensor(compressed_map))
    # Distinct VL router biases exercise the image-mask-dependent expert selection.
    for layer in model.layers:
        layer.ffn.gate.bias_vl.copy_(torch.linspace(-0.3, 0.3, cfg.n_routed_experts))
    state = model.state_dict()
    for i in cfg.engram_layer_ids:
        # The release looks up FP8 table entries, applies per-row scales, then casts
        # to BF16. Use exactly representable weights so this path loses no precision.
        prefix = f"layers.{i}.engram.embed"
        table = state[prefix + ".weight"]
        table.copy_(table.to(torch.float8_e4m3fn).float())
        lookup = oracle.layers[i].engram.embed
        state[prefix + ".scale"] = torch.ones_like(lookup.scale)
        lookup.register_forward_hook(lambda module, inputs, output: output.float())
    oracle.load_state_dict(state, strict=True)
    # Request every position using the released head's own full_logits argument.
    oracle.head.register_forward_pre_hook(lambda module, args: (args[0], True))
    return cfg, model, oracle


def trace_outputs(model):
    trace = {}
    def record(name):
        def save(module, inputs, output):
            if isinstance(output, tuple):
                trace[name], trace[name + "_pre_mix"] = output
            else:
                trace[name] = output.long() if not output.is_floating_point() else output
        return save
    model.engram_hash.register_forward_hook(record("hashes"))
    model.vision.register_forward_hook(record("vision"))
    model.aligner.register_forward_hook(record("aligner"))
    for i, block in enumerate(model.layers):
        block.register_forward_hook(record(f"block_{i}"))
        if block.attn.indexer is not None:
            block.attn.indexer.register_forward_hook(record(f"indexer_{i}"))
    return trace


@torch.no_grad()
def check(release, seed, gradients=False):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    cfg, model, oracle = build_models(release)
    actual, expected = trace_outputs(model), trace_outputs(oracle)
    image_ids, labels, spans = fixture(cfg, "cpu")
    image_types = torch.full_like(image_ids, -1)
    for i, row in enumerate(spans):
        for span in row:
            image_types[i, span.start:span.start + len(span.types)] = span.types
    cases = [
        ("single_token", torch.tensor([[3]]), None, None),
        ("batched_text", torch.randint(0, cfg.vocab_size, (2, 13)), None, None),
        ("image", image_ids, spans, image_types),
    ]
    results = {}
    for name, ids, images, types in cases:
        actual.clear()
        expected.clear()
        _, expected["logits"], _ = oracle(ids, start_pos=0, images=images, token_types=types)
        actual["logits"] = model(ids, images=images)
        if actual.keys() != expected.keys():
            raise AssertionError(f"Trace coverage differs: {actual.keys()} vs {expected.keys()}")
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key], rtol=1e-5, atol=2e-6,
                                       msg=lambda msg: f"{name}/{key}: {msg}")
        results[name] = {key: (expected[key] - actual[key]).abs().max().item() for key in expected}
    if gradients:
        results["image_gradient_checks"] = check_gradients(model, oracle, image_ids, labels, spans, image_types)
    return results


def check_gradients(model, oracle, ids, labels, images, types):
    """Compare derivatives of assistant-only cross-entropy with upstream finite differences.

    Each direction is the normalized SFT gradient of one tensor. This maximizes
    the signal from FP32 upstream logits. Verify that hard routes stay fixed.
    """
    names = ["vision.patch_embed.proj.weight", "aligner.w1.weight", "layers.0.hc_attn_fn",
             "layers.1.engram.wkv.weight", "layers.1.attn.compressor.wgate.weight",
             "layers.2.attn.compressor.wkv.weight", "layers.3.attn.wq_b.weight",
             "layers.4.ffn.shared_experts.w2.weight", "head.weight"]
    with torch.enable_grad():
        loss = shifted_loss(model(ids, images=images), labels)
        grads = torch.autograd.grad(loss, [model.get_parameter(name) for name in names])
    routes = {}
    for i, block in enumerate(oracle.layers):
        def router_hook(module, args, output, key=f"ffn_{i}"):
            routes[key] = output[1].sort(-1).values
        block.ffn.gate.register_forward_hook(router_hook)
        if block.attn.indexer is not None:
            def index_hook(module, args, output, key=f"index_{i}"):
                routes[key] = output
            block.attn.indexer.register_forward_hook(index_hook)

    def upstream_loss():
        _, logits, _ = oracle(ids, start_pos=0, images=images, token_types=types)
        # FP64 loss reduces cancellation in symmetric differences of FP32 logits.
        return torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)).double(),
                                                 labels[:, 1:].flatten()).item()

    upstream_loss()
    baseline = {name: value.clone() for name, value in routes.items()}
    results = {}
    for name, grad in zip(names, grads, strict=True):
        magnitude = grad.norm()
        if not torch.isfinite(magnitude) or magnitude <= 0:
            raise AssertionError(f"Expected finite nonzero gradient for {name}")
        direction = grad / magnitude
        param = oracle.get_parameter(name)
        original = param.detach().clone()
        for eps in (0.003, 0.001, 0.0003, 0.0001):
            losses = []
            for sign in (-1, 1):
                param.copy_(original + sign * eps * direction)
                losses.append(upstream_loss())
                if any(not torch.equal(routes[k], value) for k, value in baseline.items()):
                    break
            else:
                break
        else:
            raise AssertionError(f"Hard selection changed near {name} for all finite-difference steps")
        param.copy_(original)
        numerical = (losses[1] - losses[0]) / (2 * eps)
        torch.testing.assert_close(torch.tensor(numerical), magnitude, atol=0.00015, rtol=0.01,
                                   msg=lambda msg: f"{name}: {msg}")
        results[name] = {"autograd": magnitude.item(), "upstream_finite_difference": numerical, "epsilon": eps}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=232)
    parser.add_argument("--check-gradients", action="store_true",
                        help="Compare selected SFT directional derivatives to upstream finite differences")
    args = parser.parse_args()
    print(json.dumps(check(args.release, args.seed, args.check_gradients), indent=2))
