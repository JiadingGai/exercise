"""Reference quantize/dequantize of CSA2 activations with identity STE.

Forward values are BF16 as in the release. Tiny dimensions may use a final
zero-padded block; the released dimensions are all exact multiples.
"""
import torch
from torch.nn import functional as F


def _e2m1(x):
    # Positive E2M1 values in encoding order. A midpoint rounds to the even
    # encoding, e.g. 1.25 -> 1.0 and 1.75 -> 2.0.
    levels = x.new_tensor((0, .5, 1, 1.5, 2, 3, 4, 6))
    midpoints = x.new_tensor((.25, .75, 1.25, 1.75, 2.5, 3.5, 5.))
    magnitude = x.abs()
    lower = torch.bucketize(magnitude, midpoints)
    tie = (lower < 7) & (magnitude == midpoints[lower.clamp_max(6)])
    nearest = lower + (tie & (lower % 2 == 1)).long()
    return levels[nearest].copysign(x)


def attention_qdq(x, format):
    """Apply one of the release's three attention quantization formats."""
    with torch.no_grad():
        # The upstream kernels accept BF16 even for grouped output activations.
        work = x.to(torch.bfloat16).float()
        width = work.size(-1)
        block = 16 if format == "main_kv" else 32
        groups = F.pad(work, (0, -width % block)).unflatten(-1, (-1, block))
        peak = groups.abs().amax(dim=-1, keepdim=True)
        if format == "fp8":
            # E4M3 data with one upper power-of-two scale per 32 channels.
            scale = torch.exp2(torch.log2(peak.clamp_min(1e-4) * (1 / 448)).ceil())
            normalized = (groups / scale).clamp(-448, 448)
            rounded = normalized.to(torch.float8_e4m3fn).float()
        elif format == "index" or format == "main_kv":
            if format == "index":
                scale = torch.exp2(torch.log2(peak.clamp_min(6 * 2**-126) * (1 / 6)).ceil())
            else:
                # E4M3 scales have subnormals down to 2^-9.
                scale = (peak.clamp_min(6 * 2**-9) / 6).clamp_max(448).to(torch.float8_e4m3fn).float()
            rounded = _e2m1((groups / scale).clamp(-6, 6))
        else:
            raise ValueError(f"Unknown attention quantization format: {format}")
        dequant = (rounded * scale).flatten(-2)[..., :width].to(torch.bfloat16).to(x.dtype)
    # An explicit identity surrogate, including the scale selection and rounding.
    return dequant.detach() + (x - x.detach())
