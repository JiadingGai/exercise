"""Load a local DeepSeek inference checkout for differentiable, single-rank prefill.

The layer classes and forward methods come directly from inference/model.py or
inference/vision.py. For the floating SFT contract the two TileLang attention
operators are expressed in PyTorch and activation rounding is disabled.
"""

from dataclasses import asdict, fields
import importlib
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch

import torch

from .upstream_cpu import hc_split_sinkhorn, unused_gemm


def _sparse_attn(q, kv, sink, ids, scale):
    """Differentiable transcription of inference/kernel.py::sparse_attn_kernel.

    Preserve its 64-slot online normalization and BF16 cast before the value
    product. Absolute equality to a particular TileLang device build requires
    running that build. Empty selections produce a zero value and gradient.
    """
    batch = torch.arange(q.size(0), device=q.device)[:, None, None]
    maximum = torch.full_like(q[..., :1], -1e30, dtype=torch.float32)
    denominator = torch.zeros_like(maximum)
    numerator = torch.zeros_like(q, dtype=torch.float32)
    for indices in ids.split(64, dim=-1):
        selected = kv[batch, indices.long().clamp_min(0)].float()
        scores = (q.float() @ selected.transpose(-1, -2)) * scale
        scores = scores.masked_fill(indices.unsqueeze(2) < 0, -torch.inf)
        new_max = torch.cat((maximum, scores), -1).amax(-1, keepdim=True)
        rescale = (maximum - new_max).exp()
        weights = (scores - new_max).exp()
        denominator = denominator * rescale + weights.sum(-1, keepdim=True)
        numerator = numerator * rescale + weights.to(torch.bfloat16).float() @ selected
        maximum = new_max
    sink = sink.reshape(1, 1, -1, 1)
    # Avoid exp(1e30) in the empty-row backward; its numerator is identically zero.
    final_max = torch.where((ids >= 0).any(-1)[:, :, None, None], maximum, sink)
    return (numerator / (denominator + (sink - final_max).exp())).to(q.dtype)


def _no_qdq(x, *args, **kwargs):
    # Only the released in-place cache/activation rounding calls reach here.
    return x


def load_release(path):
    """Return isolated (model, vision, engram) modules from path[/inference]."""
    root = Path(path).resolve()
    inference = root if root.name == "inference" else root / "inference"
    if not (inference / "model.py").is_file():
        raise FileNotFoundError(f"DeepSeek inference checkout is missing: {inference / 'model.py'}")
    kernel = ModuleType("kernel")
    kernel.act_quant = kernel.fp4_act_quant = _no_qdq
    kernel.fp8_gemm = kernel.fp4_gemm = unused_gemm
    kernel.hc_split_sinkhorn = hc_split_sinkhorn
    kernel.sparse_attn = _sparse_attn
    # The release uses bare sibling imports. Load distinct globals/caches on
    # every call and restore the process's import table and sys.path afterwards.
    with patch.dict(sys.modules), patch.object(sys, "path", [str(inference), *sys.path]):
        for name in ("model", "engram", "vision", "image_processor"):
            sys.modules.pop(name, None)
        sys.modules["kernel"] = kernel
        model = importlib.import_module("model")
        vision, engram = sys.modules["vision"], sys.modules["engram"]
    model.default_dtype = torch.bfloat16
    engram.NgramHashState.forward = engram.NgramHashState.forward.__wrapped__
    model.Transformer.forward = model.Transformer.forward.__wrapped__
    model.Transformer.encode_image = model.Transformer.encode_image.__wrapped__
    return model, vision, engram


def release_args(model, cfg, max_batch_size=1, max_seq_len=16):
    values = asdict(cfg)
    names = {f.name for f in fields(model.ModelArgs)}
    kwargs = {name: value for name, value in values.items() if name in names}
    kwargs.update(max_batch_size=max_batch_size, max_seq_len=max_seq_len,
                  dtype="bf16", expert_dtype=None, n_mtp_layers=0, temperature=0.0)
    return model.ModelArgs(**kwargs)


@torch.no_grad()
def initialize_release(module, device=None, dtype=None):
    """Initialize otherwise empty fixture parameters; preserve FP32 specials in BF16 mode.

    Construct BF16 fixtures in the release's set_dtype(torch.bfloat16) context.
    Passing float32 or float64 upcasts the floating parameter tensors; complex
    RoPE buffers retain their imaginary components. This never loads a checkpoint.
    """
    if device is not None:
        module.to(device=device)
    for child in module.modules():
        for name, p in list(child.named_parameters(recurse=False)):
            quantized = p.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu)
            target = (dtype or torch.bfloat16) if quantized else p.dtype
            if dtype in (torch.float32, torch.float64):
                target = dtype
            if p.dtype != target:
                p = torch.nn.Parameter(torch.empty(p.shape, device=p.device, dtype=target),
                                       requires_grad=p.requires_grad)
                setattr(child, name, p)
            if name == "scale" and child.__class__.__name__ == "ParallelEngramEmbedding":
                p.fill_(1)
                p.requires_grad_(False)
            elif "norm" in child.__class__.__name__.lower() or name.endswith("_scale") or name in ("q_weight", "k_weight"):
                p.fill_(1)
            elif p.ndim < 2:
                p.zero_()
            else:
                p.uniform_(-p.size(-1)**-.5, p.size(-1)**-.5)
    return module


def fresh_prefill(model, layers):
    """Call inside each forward before start_pos=0 to reset differentiable KV.

    Fresh buffers allocated inside torch.func.functionalize participate in its
    view/write tracking. Later Reindex/Reuse layers read the same source bank.
    """
    model.shared_attn = model.SharedAttentionRuntime()
    for root in layers:
        for sub in root.modules():
            for name, buf in list(sub.named_buffers(recurse=False)):
                is_hash_history = name == "cache" and sub.__class__.__name__ == "NgramHashState"
                if is_hash_history or name in ("k_cache", "compress_kv_cache", "window_kv_cache", "kv_state", "score_state"):
                    sub._buffers[name] = torch.full(buf.shape, -torch.inf if name == "score_state" else 0,
                                                    dtype=buf.dtype, device=buf.device)
