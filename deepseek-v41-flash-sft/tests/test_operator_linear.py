"""Round-trip quantized checkpoint linears and compare their BF16 GEMM VJPs."""
import json
from pathlib import Path
import tempfile
import unittest

from safetensors.torch import save_file
import torch
from torch import nn

from reference.checkpoint import load_checkpoint
from tests.operator_assertions import check_operator, operator_device, release_shapes


def projection_fixture(fmt, n, k):
    model = nn.Module()
    block = nn.Module()
    model.layers = nn.ModuleList([block])
    # Keep memory bounded when building released widths. The scale and code
    # patterns vary in both dimensions to expose layout and nibble swaps.
    row = torch.arange(n, dtype=torch.int32)[:, None]
    col = torch.arange(k, dtype=torch.int32)[None, :]
    if fmt == "fp4":
        block.ffn = nn.Module()
        expert = nn.Module()
        expert.w1 = nn.Linear(k, n, bias=False, dtype=torch.bfloat16, device="meta")
        block.ffn.experts = nn.ModuleList([expert])
        module = expert.w1
        codes = ((3 * row + 5 * col) % 16).byte()
        packed = (codes[:, ::2] | (codes[:, 1::2] << 4)).view(torch.int8)
        exponent = (codes.int() >> 1) & 3
        mantissa = (codes & 1).float() / 2
        magnitude = torch.where(exponent == 0, mantissa, (1 + mantissa) * torch.exp2(exponent.float() - 1))
        values = torch.where(codes < 8, magnitude, -magnitude)
        row_group = 1
        name = "model.layers.0.mlp.experts.0.w1"
    else:
        block.attn = nn.Module()
        block.attn.wq_a = nn.Linear(k, n, bias=False, dtype=torch.bfloat16, device="meta")
        module = block.attn.wq_a
        # Every value is exactly representable in E4M3.
        values = ((3 * row + 5 * col) % 29 - 14).float() / 4
        packed = values.to(torch.float8_e4m3fn)
        row_group = 32
        name = "model.layers.0.self_attn.wq_a"
    group_rows = (n + row_group - 1) // row_group
    group_cols = (k + 31) // 32
    scale = torch.exp2(((torch.arange(group_rows)[:, None] + torch.arange(group_cols)) % 4 - 5).float())
    expected = (values * scale[row // row_group, col // 32]).bfloat16()
    encoded = {name + ".weight": packed, name + ".weight_scale_inv": scale.to(torch.float8_e8m0fnu)}
    return model, module, encoded, expected


class LoadedLinearTests(unittest.TestCase):
    def check_format(self, fmt, n, k):
        model, linear, encoded, expected_weight = projection_fixture(fmt, n, k)
        device = operator_device()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            part = "part.safetensors"
            save_file(encoded, path / part)
            (path / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": dict.fromkeys(encoded, part)}))
            load_checkpoint(model, path, device=device)
        weight = expected_weight.to(device)
        torch.testing.assert_close(linear.weight, weight, atol=0, rtol=0)
        weight = weight.requires_grad_()
        # Dyadic operands allow a direct high-precision calculation with the
        # same BF16 rounding points as the training GEMM.
        x = (torch.arange(4 * k, device=device).reshape(4, k).remainder(11) - 5).bfloat16() / 8
        x.requires_grad_()
        upstream = (torch.arange(4 * n, device=device).reshape(4, n).remainder(9) - 4).bfloat16() / 8
        actual = linear(x)
        expected = (x.float() @ weight.float().T).bfloat16()
        check_operator(self, actual, expected, {"X": x, "W": linear.weight}, {"X": x, "W": weight},
                       loss_fn=lambda y: (y.float() * upstream.float()).sum())

        dx, dw = torch.autograd.grad(linear(x), (x, linear.weight), upstream)
        torch.testing.assert_close(dx, (upstream.float() @ weight.float()).bfloat16(), atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(dw, (upstream.float().T @ x.float()).bfloat16(), atol=1e-3, rtol=1e-3)

    def test_fp8_attention_projection_loaded_into_bf16(self):
        n, k = (1280, 5120) if release_shapes() else (35, 66)
        self.check_format("fp8", n, k)

    def test_packed_fp4_routed_expert_loaded_into_bf16(self):
        n, k = (2304, 5120) if release_shapes() else (37, 66)
        self.check_format("fp4", n, k)
