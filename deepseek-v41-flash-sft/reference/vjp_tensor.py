"""Explicit vector-Jacobian products for ATen linear algebra, views and indexing."""
import torch
from torch.nn import functional as F


def _slice_index(ndim, dim, selection):
    index = [slice(None)] * ndim
    index[dim] = selection
    return tuple(index)


def _matmul(x, y, g):
    # Promote vectors as in matmul, then restore their vector axes. The tape
    # folds broadcast batch dimensions back onto each input.
    a = x.unsqueeze(-2) if x.ndim == 1 else x
    b = y.unsqueeze(-1) if y.ndim == 1 else y
    if x.ndim == y.ndim == 1:
        g = g.reshape(1, 1)
    elif x.ndim == 1:
        g = g.unsqueeze(-2)
    elif y.ndim == 1:
        g = g.unsqueeze(-1)
    da, db = g @ b.mH, a.mH @ g
    return [(x, da.squeeze(-2) if x.ndim == 1 else da),
            (y, db.squeeze(-1) if y.ndim == 1 else db)]


def _offsets(shape, strides, offset, device):
    # Addresses are measured in elements of the forward storage. Several
    # logical indices may share one address after expand/unfold/as_strided.
    addresses = torch.full((), offset, device=device, dtype=torch.long)
    for axis, (size, stride) in enumerate(zip(shape, strides, strict=True)):
        view = [1] * len(shape)
        view[axis] = size
        addresses = addresses + torch.arange(size, device=device).view(view) * stride
    return addresses


def _strided_input_grad(x, g, shape, strides, offset):
    if not x.numel() or not g.numel():
        return torch.zeros_like(x)
    base = x.storage_offset()
    offset = base if offset is None else offset
    origin = min(base, offset)
    source = _offsets(x.shape, x.stride(), base - origin, x.device).reshape(-1)
    target = _offsets(shape, strides, offset - origin, x.device).reshape(-1)
    size = 1 + max(base - origin + sum((n - 1) * s for n, s in zip(x.shape, x.stride())),
                   offset - origin + sum((n - 1) * s for n, s in zip(shape, strides)))
    storage = g.new_zeros(size).index_add_(0, target, g.reshape(-1))
    # PyTorch's view derivative distributes storage cotangents evenly among
    # overlapping input coordinates; the preceding expand then sums them.
    counts = torch.bincount(source, minlength=size)
    return (storage[source] / counts[source]).reshape_as(x)


def _strided_overwrite(x, src, g, shape, strides, offset):
    # Cotangent of the actual forward overwrite: untouched base coordinates
    # pass through, while the overwritten coordinates flow into src.
    if not src.numel():
        return [(x, g), (src, torch.zeros_like(src))]
    offset = x.storage_offset() if offset is None else offset
    origin = min(x.storage_offset(), offset)
    base = _offsets(x.shape, x.stride(), x.storage_offset() - origin, x.device).reshape(-1)
    patch = _offsets(shape, strides, offset - origin, x.device).reshape(-1)
    size = max(x.storage_offset() - origin + sum((n - 1) * s for n, s in zip(x.shape, x.stride())),
               offset - origin + sum((n - 1) * s for n, s in zip(shape, strides))) + 1
    storage = g.new_zeros(size).index_add_(0, base, g.reshape(-1))
    written = torch.zeros(size, dtype=torch.bool, device=x.device)
    written[patch] = True
    return [(x, g.masked_fill(written[base].reshape_as(x), 0)), (src, storage[patch].reshape_as(src))]


def _embedding(weight, ids, g, padding_idx, scale_by_freq):
    rows = ids.reshape(-1)
    values = g.reshape(rows.numel(), weight.size(-1))
    if padding_idx >= 0:
        keep = rows != padding_idx
        rows, values = rows[keep], values[keep]
    if scale_by_freq:
        freq = torch.bincount(rows, minlength=weight.size(0))
        values = values / freq[rows, None]
    return [(weight, torch.zeros_like(weight).index_add_(0, rows, values))]


def _arg(args, kwargs, index, key, default):
    return args[index] if len(args) > index else kwargs.get(key, default)


def tensor_vjp(op, args, kwargs, out, grad):
    """Return explicit (input, cotangent) pairs, or None for a different rule family."""
    name = op.split(".")[1]
    # Functionalization may produce copying variants of view primitives.
    if name.endswith("_copy") and name not in {"_to_copy", "index_copy"}:
        name = name.removesuffix("_copy")
    x = args[0] if args else None
    g = grad
    if name in {"mm", "bmm", "matmul", "mv", "dot"}:
        return _matmul(x, args[1], g)
    if name in {"addmm", "baddbmm"}:
        alpha, beta = kwargs.get("alpha", 1), kwargs.get("beta", 1)
        return [(x, g * beta)] + [(t, dx * alpha) for t, dx in _matmul(args[1], args[2], g)]
    if name == "linear":
        w = args[1]
        dg = g.reshape(-1, w.size(0))
        pairs = [(x, g @ w.conj()), (w, dg.T @ x.reshape(-1, w.size(1)).conj())]
        if len(args) > 2 and args[2] is not None:
            pairs.append((args[2], dg.sum(0)))
        return pairs
    if name in {"view", "_unsafe_view", "reshape", "_reshape_alias", "flatten", "squeeze", "unsqueeze"}:
        # Bit reinterpretations have no floating derivative.
        if op.endswith(".dtype"):
            return []
        return [(x, g.reshape(x.shape))]
    if name == "t":
        return [(x, g.t())]
    if name == "transpose":
        return [(x, g.transpose(args[1], args[2]))]
    if name == "permute":
        dims = [d % x.ndim for d in args[1]]
        return [(x, g.permute([dims.index(d) for d in range(x.ndim)]))]
    if name in {"expand", "expand_as", "broadcast_to"}:
        return [(x, g.sum_to_size(x.shape))]
    if name == "repeat":
        repeat = tuple(args[1])
        shape = (1,) * (len(repeat) - x.ndim) + tuple(x.shape)
        work = g.reshape([n for pair in zip(repeat, shape, strict=True) for n in pair])
        return [(x, work.sum(tuple(range(0, 2 * len(repeat), 2))).reshape_as(x))]
    if name in {"cat", "stack"}:
        dim = _arg(args, kwargs, 1, "dim", 0)
        pieces = g.unbind(dim) if name == "stack" else g.split([t.size(dim) for t in x], dim)
        return list(zip(x, pieces, strict=True))
    if name in {"split", "split_with_sizes", "unbind", "chunk"}:
        dim_pos = 1 if name == "unbind" else 2
        dim = _arg(args, kwargs, dim_pos, "dim", 0)
        parts = [(torch.zeros_like(y) if dy is None else dy) for y, dy in zip(out, g, strict=True)]
        return [(x, torch.stack(parts, dim) if name == "unbind" else torch.cat(parts, dim))]
    if name in {"clone", "contiguous", "alias", "lift_fresh", "lift_fresh_copy"}:
        return [(x, g)]
    if name == "_to_copy" or name == "to":
        if not (x.is_floating_point() or x.is_complex()):
            return []
        if not (out.is_floating_point() or out.is_complex()):
            return []
        if g.is_complex() and not x.is_complex():
            g = g.real
        return [(x, g.to(x))]
    if name in {"detach", "zeros_like", "ones_like", "empty_like", "full_like",
                "new_zeros", "new_ones", "new_empty", "new_full", "new_empty_strided"}:
        return []
    if name == "copy":
        source = args[1]
        if not (source.is_floating_point() or source.is_complex()):
            return []
        return [(source, g.to(source))]
    if name == "fill":
        pairs = [(x, torch.zeros_like(x))]
        if isinstance(args[1], torch.Tensor):
            pairs.append((args[1], g.sum().reshape_as(args[1])))
        return pairs
    if name == "view_as_real":
        return [(x, torch.complex(g[..., 0], g[..., 1]))]
    if name == "view_as_complex":
        return [(x, torch.stack((g.real, g.imag), -1))]
    if name in {"conj", "_conj", "conj_physical", "_conj_physical"}:
        return [(x, g.conj())]
    if name in {"resolve_conj", "resolve_neg"}:
        return [(x, g)]
    if name == "_neg_view":
        return [(x, -g)]
    if name == "real":
        return [(x, g.to(x.dtype))]
    if name == "imag":
        return [(x, torch.complex(torch.zeros_like(g), g))]
    if name in {"slice", "select", "slice_scatter", "select_scatter"}:
        scatter = name.endswith("_scatter")
        pos = 2 if scatter else 1
        dim = _arg(args, kwargs, pos, "dim", 0)
        if name.startswith("slice"):
            selection = slice(_arg(args, kwargs, pos + 1, "start", None),
                              _arg(args, kwargs, pos + 2, "end", None),
                              _arg(args, kwargs, pos + 3, "step", 1))
        else:
            selection = args[pos + 1]
        idx = _slice_index(x.ndim, dim, selection)
        if scatter:
            base_grad = g.clone()
            base_grad[idx] = 0
            return [(x, base_grad), (args[1], g[idx])]
        full = torch.zeros_like(x, memory_format=torch.contiguous_format)
        full[idx] = g
        return [(x, full)]
    if name == "as_strided":
        return [(x, _strided_input_grad(x, g, args[1], args[2],
                                        _arg(args, kwargs, 3, "storage_offset", None)))]
    if name == "as_strided_scatter":
        return _strided_overwrite(x, args[1], g, args[2], args[3], _arg(args, kwargs, 4, "storage_offset", None))
    if name == "unfold":
        dim, size, step = args[1:]
        shape, strides = list(x.shape), list(x.stride())
        if not x.ndim:
            return [(x, g.reshape_as(x))]
        shape[dim] = 1 + (x.size(dim) - size) // step
        strides[dim] *= step
        return [(x, _strided_input_grad(x, g, shape + [size], strides + [x.stride(dim)], None))]
    if name == "diagonal":
        full = torch.zeros_like(x, memory_format=torch.contiguous_format)
        full.diagonal(*args[1:], **kwargs).copy_(g)
        return [(x, full)]
    if name == "flip":
        return [(x, g.flip(args[1]))]
    if name == "roll":
        shifts = [-s for s in args[1]]
        return [(x, g.roll(shifts, args[2] if len(args) > 2 else ()))]
    if name == "index":
        dx = torch.ops.aten.index_put.default(torch.zeros_like(x), args[1], g, True)
        return [(x, dx)]
    if name == "index_select":
        return [(x, torch.zeros_like(x).index_add_(args[1], args[2], g))]
    if name == "gather":
        return [(x, torch.zeros_like(x).scatter_add_(args[1], args[2], g))]
    if name == "index_add":
        dim, index, src = args[1:4]
        return [(x, g), (src, g.index_select(dim, index) * kwargs.get("alpha", 1))]
    if name == "index_copy":
        dim, index, src = args[1:]
        dx = g.clone().index_fill_(dim, index, 0)
        return [(x, dx), (src, g.index_select(dim, index))]
    if name in {"index_put", "_index_put_impl_"}:
        indices, values = args[1:3]
        selected = torch.ops.aten.index.Tensor(g, indices)
        accumulate = _arg(args, kwargs, 3, "accumulate", False)
        dx = g if accumulate else torch.ops.aten.index_put.default(g, indices, torch.zeros_like(selected))
        return [(x, dx), (values, selected)]
    if name in {"scatter", "scatter_add"}:
        dim, indices, src = args[1:4]
        if len(args) > 4 or kwargs.get("reduce") is not None:
            return None
        pairs = [(x, g if name == "scatter_add" else g.clone().scatter_(dim, indices, 0))]
        if isinstance(src, torch.Tensor):
            selected = g.gather(dim, indices)
            if src.shape != selected.shape:
                padded = torch.zeros_like(src)
                padded[tuple(slice(n) for n in selected.shape)] = selected
                selected = padded
            pairs.append((src, selected))
        return pairs
    if name == "embedding":
        return _embedding(x, args[1], g,
                          _arg(args, kwargs, 2, "padding_idx", -1),
                          _arg(args, kwargs, 3, "scale_grad_by_freq", False))
    if name == "constant_pad_nd":
        # Cropping the padded axes (and zero-padding any forward crops) is the
        # transpose of constant padding. Preserve the incoming storage order:
        # allocating in x's layout changes the BF16 GEMM reduction used next.
        return [(x, F.pad(g, [-value for value in args[1]], value=0))]
    if name == "im2col":
        return [(x, F.fold(g, x.shape[-2:], kernel_size=args[1], dilation=args[2],
                           padding=args[3], stride=args[4]))]
    if name == "col2im":
        return [(x, F.unfold(g, kernel_size=args[2], dilation=args[3], padding=args[4], stride=args[5]))]
    return None
