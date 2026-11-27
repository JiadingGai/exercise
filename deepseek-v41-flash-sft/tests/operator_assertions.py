"""Numerical comparison shared by the independent operator oracles."""
import os

import torch


def operator_device():
    device = torch.device(os.environ.get("DSV41_OPERATOR_DEVICE", "cpu"))
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("DSV41_OPERATOR_DEVICE requests CUDA but PyTorch cannot access it")
        torch.set_float32_matmul_precision("highest")
    return device


def release_shapes():
    return os.environ.get("DSV41_OPERATOR_RELEASE_SHAPES") == "1"


def _check_tensor(case, name, actual, expected):
    case.assertEqual(actual.shape, expected.shape, name)
    case.assertEqual(actual.dtype, expected.dtype, name)
    if actual.is_sparse:
        actual = actual.to_dense()
    if expected.is_sparse:
        expected = expected.to_dense()
    # Chunk the comparison so a failure in a large projection can be diagnosed
    # without creating full-parameter copies for the error and tolerance.
    actual = actual.detach().reshape(-1)
    expected = expected.detach().reshape(-1)
    for start in range(0, actual.numel(), 1 << 20):
        a, e = (v[start:start + (1 << 20)].double() for v in (actual, expected))
        if not (a.isfinite().all() and e.isfinite().all()):
            case.fail(f"{name} contains a nonfinite value in flat slice at {start}")
        if not torch.allclose(a, e, atol=1e-3, rtol=1e-3):
            delta = (a - e).abs()
            i = int((delta - (1e-3 + 1e-3 * e.abs())).argmax())
            case.fail(f"{name}[flat {start + i}] actual={a[i].item():.9g}, expected={e[i].item():.9g}, "
                      f"absolute error={delta[i].item():.9g}, allowed={1e-3 + 1e-3 * abs(e[i].item()):.9g}")


def check_operator(case, actual, expected, actual_inputs, expected_inputs=None, *, loss_fn=None):
    """Check forward, scalar loss, and every named differentiable input/parameter gradient.

    Supply graphs built by different formulas. They may share leaf tensors.
    A disconnected gradient and a connected all-zero gradient are distinct.
    """
    if expected_inputs is None:
        expected_inputs = actual_inputs
    case.assertEqual(set(actual_inputs), set(expected_inputs), "gradient names")
    _check_tensor(case, "forward", actual, expected)
    if loss_fn is None:
        def loss_fn(out):
            return out.sum(dtype=torch.float64 if out.dtype == torch.float64 else torch.float32)
    loss, oracle_loss = loss_fn(actual), loss_fn(expected)
    case.assertEqual(loss.ndim, 0, "loss must be scalar")
    _check_tensor(case, "loss", loss, oracle_loss)
    names = []
    for name, tensor in actual_inputs.items():
        case.assertEqual(tensor.requires_grad, expected_inputs[name].requires_grad, name)
        if tensor.requires_grad:
            names.append(name)
    if not names:
        return
    grads = torch.autograd.grad(loss, [actual_inputs[n] for n in names], allow_unused=True)
    oracle_grads = torch.autograd.grad(oracle_loss, [expected_inputs[n] for n in names], allow_unused=True)
    for name, a, e in zip(names, grads, oracle_grads, strict=True):
        with case.subTest(gradient=name):
            case.assertEqual(a is None, e is None, f"{name} gradient connectivity")
            if e is not None:
                _check_tensor(case, name, a, e)
