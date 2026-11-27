"""Explicit first-order VJPs for arithmetic, reductions, activations and NLL."""

import math

import torch


def _conj(x):
    return x.conj() if isinstance(x, torch.Tensor) else x.conjugate()


def _work(x):
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def _arg(args, pos, kwargs, key, default):
    return args[pos] if pos < len(args) else kwargs.get(key, default)


def _reduction_axes(x, args):
    axes = args[1] if len(args) > 1 else None
    if isinstance(axes, int):
        axes = (axes,)
    if not axes:
        return tuple(range(x.ndim))
    return tuple(dim % x.ndim for dim in axes) if x.ndim else ()


def _expand_reduced(x, g, axes, keepdim):
    if not keepdim:
        for dim in sorted(axes):
            g = g.unsqueeze(dim)
    return g.expand_as(x)


def _nll_vjp(args, kwargs, out, grad):
    x, target = args[:2]
    weight = _arg(args, 2, kwargs, 'weight', None)
    reduction = _arg(args, 3, kwargs, 'reduction', 1)
    ignore = _arg(args, 4, kwargs, 'ignore_index', -100)
    class_axis = 0 if x.ndim == 1 else 1
    valid = target != ignore
    indices = target.masked_fill(~valid, 0).long()
    dy = grad[0].expand_as(target)
    if reduction == 1:
        dy = dy / out[1]
    if weight is not None:
        dy = dy * weight[indices]
    values = torch.where(valid, -dy, 0).unsqueeze(class_axis)
    return [(x, torch.zeros_like(x).scatter_(class_axis, indices.unsqueeze(class_axis), values))]


def math_vjp(op, args, kwargs, out, grad):
    """Return input/adjoint pairs; the tape handles broadcast axes and dtypes."""
    if not args:
        return None
    x = args[0]
    if op in ('aten.add.Tensor', 'aten.add.Scalar', 'aten.sub.Tensor', 'aten.sub.Scalar'):
        other = args[1]
        sign = -1 if op.startswith('aten.sub.') else 1
        alpha = _arg(args, 2, kwargs, 'alpha', 1)
        pairs = [(x, grad)]
        if isinstance(other, torch.Tensor):
            pairs.append((other, grad * (sign * _conj(alpha))))
        return pairs
    if op in ('aten.rsub.Scalar', 'aten.rsub.Tensor'):
        alpha = _arg(args, 2, kwargs, 'alpha', 1)
        pairs = [(x, grad * -_conj(alpha))]
        if isinstance(args[1], torch.Tensor):
            pairs.append((args[1], grad))
        return pairs
    if op in ('aten.mul.Tensor', 'aten.mul.Scalar', 'aten.div.Tensor', 'aten.div.Scalar'):
        y = args[1]
        if op.startswith('aten.mul.'):
            pairs = [(x, grad * _conj(y))]
            if isinstance(y, torch.Tensor):
                pairs.append((y, grad * _conj(x)))
        else:
            pairs = [(x, grad / _conj(y))]
            if isinstance(y, torch.Tensor):
                pairs.append((y, -grad * _conj(out / y)))
        return pairs
    if op == 'aten.pow.Tensor_Scalar':
        power = args[1]
        return [(x, torch.zeros_like(x) if power == 0 else grad * _conj(power * x.pow(power - 1)))]
    if op == 'aten.neg.default':
        return [(x, -grad)]
    if op == 'aten.reciprocal.default':
        return [(x, -grad * out.square().conj())]
    if op == 'aten.rsqrt.default':
        return [(x, -0.5 * grad * out.pow(3).conj())]
    if op == 'aten.sqrt.default':
        return [(x, grad / (2 * out.conj()))]
    if op == 'aten.log.default':
        return [(x, grad / x.conj())]
    if op == 'aten.exp.default':
        return [(x, grad * out.conj())]
    if op == 'aten.sin.default':
        return [(x, grad * x.cos().conj())]
    if op == 'aten.cos.default':
        return [(x, -grad * x.sin().conj())]
    if op == 'aten.abs.default':
        return [(x, grad * x.sgn())]
    if op.startswith('aten.copysign.'):
        # d |x| sign(y) / dx; PyTorch chooses zero at either signed zero.
        sign = torch.where(out.signbit(), -x.sign(), x.sign())
        pairs = [(x, grad * sign)]
        if isinstance(args[1], torch.Tensor):
            pairs.append((args[1], torch.zeros_like(args[1])))
        return pairs
    if op == 'aten.sigmoid.default':
        y = _work(out)
        return [(x, _work(grad) * y * (1 - y))]
    if op == 'aten.silu.default':
        v = _work(x)
        p = v.sigmoid()
        return [(x, _work(grad) * (p * (1 + v * (1 - p))))]
    if op == 'aten.gelu.default':
        v = _work(x)
        if _arg(args, 1, kwargs, "approximate", "none") == "tanh":
            scale = math.sqrt(2 / math.pi)
            t = torch.tanh(scale * (v + .044715 * v.pow(3)))
            derivative = (1 + t) / 2 + (v / 2) * (1 - t.square()) * scale * (1 + .134145 * v.square())
        else:
            derivative = .5 * (1 + torch.erf(v / math.sqrt(2))) + v * torch.exp(-.5 * v.square()) / math.sqrt(2 * math.pi)
        return [(x, _work(grad) * derivative)]
    if op == 'aten.softplus.default':
        beta = _arg(args, 1, kwargs, 'beta', 1)
        threshold = _arg(args, 2, kwargs, 'threshold', 20)
        scaled = beta * _work(x)
        return [(x, torch.where(scaled > threshold, _work(grad), _work(grad) * scaled.sigmoid()))]
    if op == 'aten.relu.default':
        return [(x, grad.masked_fill(x <= 0, 0))]
    if op in ('aten.clamp.default', 'aten.clamp_min.default', 'aten.clamp_max.default'):
        lo = None if op == 'aten.clamp_max.default' else _arg(args, 1, kwargs, 'min', None)
        hi = _arg(args, 1 if op == 'aten.clamp_max.default' else 2, kwargs, 'max', None)
        dx = grad if lo is None else grad.masked_fill(x < lo, 0)
        return [(x, dx if hi is None else dx.masked_fill(x > hi, 0))]
    if op in ('aten.masked_fill.Scalar', 'aten.masked_fill.Tensor'):
        mask, fill = args[1:3]
        pairs = [(x, grad.masked_fill(mask, 0))]
        if isinstance(fill, torch.Tensor):
            pairs.append((fill, torch.where(mask, grad, 0)))
        return pairs
    if op == 'aten.where.self':
        return [(args[1], torch.where(x, grad, 0)), (args[2], torch.where(x, 0, grad))]
    if op in ('aten._softmax.default', 'aten._safe_softmax.default'):
        dim = args[1]
        y, g = _work(out), _work(grad)
        return [(x, y * (g - (g * y).sum(dim, keepdim=True)))]
    if op == 'aten._log_softmax.default':
        dim = args[1]
        y, g = _work(out), _work(grad)
        return [(x, g - y.exp() * g.sum(dim, keepdim=True))]
    if op in ('aten.sum.default', 'aten.sum.dim_IntList', 'aten.mean.default', 'aten.mean.dim',
              'aten.amax.default', 'aten.amin.default', 'aten.logsumexp.default'):
        axes = _reduction_axes(x, args)
        keep = _arg(args, 2, kwargs, 'keepdim', False)
        g = _expand_reduced(x, grad, axes, keep)
        if op.startswith('aten.mean.'):
            size = math.prod(x.size(i) for i in axes)
            return [(x, g / size)]
        if op in ('aten.amax.default', 'aten.amin.default'):
            mask = x == _expand_reduced(x, out, axes, keep)
            return [(x, mask * (g / mask.sum(axes, keepdim=True)))]
        if op == 'aten.logsumexp.default':
            return [(x, g * (x - _expand_reduced(x, out, axes, keep)).exp())]
        return [(x, g)]
    if op in ('aten.nll_loss_forward.default', 'aten.nll_loss2d_forward.default'):
        return _nll_vjp(args, kwargs, out, grad)
    if op.split('.')[1] in ('sign', 'signbit', 'round', 'floor', 'ceil', 'trunc') and isinstance(x, torch.Tensor):
        return [(x, torch.zeros_like(x))] if out.is_floating_point() else []
    return None
