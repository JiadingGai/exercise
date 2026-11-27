"""Compare the same release forward with autograd and explicit reverse rules."""
import os
from pathlib import Path
from unittest import SkipTest
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from reference.explicit_backward import explicit_value_and_grad
from tests.operator_assertions import _check_tensor, release_shapes


def release_path():
    default = Path(__file__).resolve().parents[1] / "work" / "DeepSeek-V4.1-Flash"
    path = Path(os.environ.get("DSV41_RELEASE", default)).resolve()
    if not (path / "inference/model.py").is_file():
        msg = f"DeepSeek release source missing at {path}. Run scripts/checkout-upstream.sh."
        if "DSV41_RELEASE" in os.environ or release_shapes():
            raise FileNotFoundError(msg)
        raise SkipTest(msg)
    return path


def check_release_backward(case, forward, leaves, *, loss_fn=None, reset=None):
    """Pass parameters as explicit leaves (e.g. using torch.func.functional_call).

    Reset mutable inference state on both passes. Floating leaves with
    requires_grad=True are checked individually, including disconnected ones.
    """
    if not any(x.requires_grad for x in leaves.values()):
        raise ValueError("Provide at least one differentiable input or parameter")

    def run(*inputs):
        out = forward(*inputs)
        loss = (loss_fn(out) if loss_fn is not None else
                out.sum(dtype=torch.float64 if out.dtype == torch.float64 else torch.float32))
        return out, loss

    def clone_inputs():
        return tuple(x.detach().clone().requires_grad_(x.requires_grad) for x in leaves.values())

    with sdpa_kernel(SDPBackend.MATH):
        if reset:
            reset()
        ref_inputs = clone_inputs()
        with torch.enable_grad():
            # Use native PyTorch autograd on the eager upstream forward. Only
            # the explicit tape needs mutation removal for reverse bookkeeping.
            expected, reference_loss = run(*ref_inputs)
            active = [x for x in ref_inputs if x.requires_grad]
            ref_grads = torch.autograd.grad(reference_loss, active, allow_unused=True)
        expected, reference_loss = expected.detach(), reference_loss.detach()
        del ref_inputs, active
        if reset:
            reset()
        with patch("torch.autograd.grad", side_effect=AssertionError("candidate invoked autograd.grad")), \
             patch("torch.autograd.backward", side_effect=AssertionError("candidate invoked autograd.backward")):
            actual, loss, grads = explicit_value_and_grad(run, clone_inputs())
    _check_tensor(case, "release forward", actual, expected)
    _check_tensor(case, "loss", loss, reference_loss)
    expected_grads = iter(ref_grads)
    for (name, x), a in zip(leaves.items(), grads, strict=True):
        if not x.requires_grad:
            continue
        e = next(expected_grads)
        with case.subTest(gradient=name):
            case.assertEqual(a is None, e is None, f"{name}: gradient connectivity differs")
            if e is not None:
                _check_tensor(case, name, a, e)
