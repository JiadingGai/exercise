"""First-order reverse pass for the BF16 release-forward operator checks.

Record executed ATen operations, then apply the repository's explicit vector–
Jacobian products in reverse order. Only differentiable paths reachable from
the supplied loss need a rule. Unsupported operators on those paths are errors.
This tape is intended for isolated layers and short sequences.
"""
import torch
from torch.overrides import TorchFunctionMode
from torch.utils import _pytree as tree
from torch.utils._python_dispatch import TorchDispatchMode

from .vjp_math import math_vjp
from .vjp_tensor import tensor_vjp


def _tensors(value):
    return (x for x in tree.tree_leaves(value) if isinstance(x, torch.Tensor))


def _can_differentiate(tensor):
    return tensor.is_floating_point() or tensor.is_complex()


class _ReadIntegerRoutes(TorchFunctionMode):
    """The released MoE reads expert counts into Python for dispatch."""
    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.Tensor.tolist:
            value = args[0]
            if torch._is_functional_tensor(value) and not _can_differentiate(value):
                torch._functionalize_sync(value)
                return torch._from_functional_tensor(value).tolist()
        return func(*args, **(kwargs or {}))


class _Tape(TorchDispatchMode):
    def __init__(self, leaves):
        super().__init__()
        self.active = {v._cdata for v in leaves if v.requires_grad}
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        tracks_input = any(t._cdata in self.active for t in _tensors((args, kwargs)))
        out = func(*args, **kwargs)
        if not tracks_input or func == torch.ops.aten.detach.default:
            return out
        outputs = [v for v in _tensors(out) if _can_differentiate(v)]
        if outputs:
            # Strong refs in the trace keep TensorImpl addresses valid until backward.
            self.ops.append((str(func), args, kwargs, out))
            self.active.update(v._cdata for v in outputs)
        return out

    def reverse(self, output, seed, leaves):
        gradients = {output._cdata: seed}
        while self.ops:
            op, args, kwargs, out = self.ops.pop()
            if not any(v._cdata in gradients for v in _tensors(out)):
                continue
            grad = tree.tree_map_only(torch.Tensor, lambda v: gradients.pop(v._cdata, None), out)
            updates = tensor_vjp(op, args, kwargs, out, grad)
            if updates is None:
                updates = math_vjp(op, args, kwargs, out, grad)
            if updates is None:
                raise NotImplementedError(f"Missing explicit backward for {op}")
            for value, update in updates:
                if not isinstance(value, torch.Tensor) or value._cdata not in self.active or update is None:
                    continue
                if update.shape != value.shape:
                    update = update.sum_to_size(value.shape)
                update = update.to(value.dtype)
                key = value._cdata
                gradients[key] = gradients[key] + update if key in gradients else update
        return tuple(gradients.get(x._cdata) if x.requires_grad else None for x in leaves)


@torch.no_grad()
def explicit_value_and_grad(forward_and_loss, leaves):
    """Return (forward output, scalar loss, per-leaf gradients) without autograd."""
    tape = _Tape(leaves)
    with tape, _ReadIntegerRoutes():
        output, loss = torch.func.functionalize(forward_and_loss)(*leaves)
    if loss.ndim != 0:
        raise ValueError("The explicit backward requires a scalar loss")
    return output, loss, tape.reverse(loss, torch.ones_like(loss), leaves)


@torch.no_grad()
def explicit_vjp(forward, leaves, cotangent):
    """Replay a differentiable token tile and propagate an arbitrary upstream gradient."""
    tape = _Tape(leaves)
    with tape, _ReadIntegerRoutes():
        output = torch.func.functionalize(forward)(*leaves)
    if output.shape != cotangent.shape:
        raise ValueError("Output and upstream gradient must have the same shape")
    return tape.reverse(output, cotangent, leaves)
