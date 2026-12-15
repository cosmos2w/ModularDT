"""CUDA FP32 operations for the indexed anchored training reader.

The public reader loads this module only for the optimized training path.
The kernels combine memory accesses. PyTorch still performs all reductions
over repeated indices and projection channels in their original order.
"""

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl


@triton.jit
def _gather_add_kernel(x, y, z, w, batch, left, right, out, n, nx, ny, sb, si, sj,
                       WIDTH: tl.constexpr, EXTRA: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, WIDTH)
    valid = row < n
    b = tl.load(batch + row * sb, valid, other=0)
    i = tl.load(left + row * si, valid, other=0)
    j = tl.load(right + row * sj, valid, other=0)
    offset = row.to(tl.int64)[:, None] * WIDTH + col[None, :]
    a = tl.load(x + (b * nx + i)[:, None] * WIDTH + col[None, :], valid[:, None], other=0.)
    d = tl.load(y + (b * ny + j)[:, None] * WIDTH + col[None, :], valid[:, None], other=0.)
    result = (a + d) + tl.load(z + offset, valid[:, None], other=0.)
    if EXTRA:
        result = result + tl.load(w + offset, valid[:, None], other=0.)
    tl.store(out + offset, result, valid[:, None])


class _GatherAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, b, i, j, z, w):
        ctx.save_for_backward(b, i, j)
        ctx.shapes = x.shape, y.shape
        ctx.extra = w is not None
        out = torch.empty_like(z)
        if len(b):
            with torch.cuda.device_of(x):
                _gather_add_kernel[(triton.cdiv(len(b), 8),)](
                    x, y, z, w, b, i, j, out, len(b), x.shape[1], y.shape[1],
                    b.stride(0), i.stride(0), j.stride(0), z.shape[1], ctx.extra, 8)
        return out

    @staticmethod
    def backward(ctx, grad):
        b, i, j = ctx.saved_tensors
        # These indices can repeat. Match the two native gather gradients.
        dx = grad.new_zeros(ctx.shapes[0]).index_put_((b, i), grad, accumulate=True)
        dy = grad.new_zeros(ctx.shapes[1]).index_put_((b, j), grad, accumulate=True)
        return dx, dy, None, None, None, grad, grad if ctx.extra else None


def gather_add(x: Tensor, y: Tensor, b: Tensor, i: Tensor, j: Tensor,
               z: Tensor, w: Tensor | None = None) -> Tensor:
    """Compute ((x[b,i] + y[b,j]) + z) + optional w without two wide gathers.

    The caller supplies valid batch and slot indices. The index vectors can
    be strided columns. The projected terms are contiguous [pairs, width].
    """
    if not x.is_cuda or any(t.device != x.device or t.dtype != torch.float32
                            for t in (x, y, z, w) if t is not None):
        raise ValueError("Gather terms must be FP32 tensors on one CUDA device.")
    if (x.ndim != 3 or y.ndim != 3 or z.ndim != 2 or x.shape[0] != y.shape[0]
            or x.shape[2] != y.shape[2] or x.shape[2] != z.shape[1]
            or z.shape[1] == 0 or z.shape[1] & (z.shape[1] - 1)
            or not z.is_contiguous()
            or (w is not None and (w.shape != z.shape or not w.is_contiguous()))):
        raise ValueError("Expected matching power-of-two widths and contiguous pair projections.")
    if any(t.device != x.device or t.dtype != torch.long or t.shape != (len(z),) for t in (b, i, j)):
        raise ValueError("Expected one long batch and two long slot indices per pair on the input device.")
    return _GatherAdd.apply(x.contiguous(), y.contiguous(), b, i, j, z, w)


@triton.jit
def _indexed_product(values, weights, which, out, n, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    k = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = k < n
    row = k // WIDTH
    source = tl.load(which + row, valid, other=0)
    value = tl.load(values + source * WIDTH + k % WIDTH, valid, other=0.)
    weight = tl.load(weights + row, valid, other=0.)
    tl.store(out + k, value * weight, valid)


@triton.jit
def _blend_derivatives(values, weights, which, rows, grad, grad_values, products, n,
                       WIDTH: tl.constexpr, SUBSET: tl.constexpr, BLOCK: tl.constexpr):
    k = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = k < n
    row = k // WIDTH
    query = tl.load(rows + row, valid, other=0)
    if SUBSET:
        source = tl.load(which + row, valid, other=0)
        address = source * WIDTH + k % WIDTH
    else:
        address = k
    value = tl.load(values + address, valid, other=0.)
    weight = tl.load(weights + row, valid, other=0.)
    g = tl.load(grad + query * WIDTH + k % WIDTH, valid, other=0.)
    # A selected value appears once, even when several pairs address one query.
    tl.store(grad_values + address, g * weight, valid)
    tl.store(products + k, g * value, valid)


class _BlendedContext(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, weights, which, rows, nrows):
        ctx.save_for_backward(values, weights, which, rows)
        width = values.shape[1]
        if which is None:
            contributions = values * weights
        else:
            contributions = values.new_empty((len(rows), width))
            n = contributions.numel()
            if n:
                with torch.cuda.device_of(values):
                    _indexed_product[(triton.cdiv(n, 1024),)](
                        values, weights, which, contributions, n, width, 1024)
        return values.new_zeros((nrows, width)).index_add(0, rows, contributions)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        values, weights, which, rows = ctx.saved_tensors
        width = values.shape[1]
        dv = torch.empty_like(values) if which is None else torch.zeros_like(values)
        products = values.new_empty((len(rows), width))
        n = products.numel()
        if n:
            with torch.cuda.device_of(values):
                _blend_derivatives[(triton.cdiv(n, 1024),)](
                    values, weights, which, rows, grad.contiguous(), dv, products,
                    n, width, which is not None, 1024)
        return dv, products.sum(1, keepdim=True), None, None, None


def blended_context(values: Tensor, weights: Tensor, which: Tensor | None,
                    rows: Tensor, nrows: int) -> Tensor:
    """Sum weighted value rows into query contexts with first-order gradients.

    Values have shape [V, width]. Each of the N query indices in rows has
    one scalar weight. Use which=None for V=N in the same order. Otherwise
    which must be N distinct valid source indices from the positive subset
    matched to the cache. The caller guarantees uniqueness before dispatch.
    """
    if (not values.is_cuda or values.ndim != 2 or values.dtype != torch.float32
            or weights.dtype != torch.float32 or weights.device != values.device
            or not values.is_contiguous() or not weights.is_contiguous()):
        raise ValueError("Expected contiguous FP32 values and weights on one CUDA device.")
    if any(t.device != values.device or t.dtype != torch.long or t.ndim != 1 or not t.is_contiguous()
           for t in (rows, which) if t is not None):
        raise ValueError("Blend indices must be contiguous long vectors on the values device.")
    if (weights.shape != (len(rows), 1) or values.shape[1] == 0
            or (which is None and len(rows) != len(values))
            or (which is not None and (len(which) != len(rows) or len(which) > len(values)))):
        raise ValueError("Expected one value and one scalar weight per selected pair.")
    return _BlendedContext.apply(values, weights, which, rows, nrows)


__all__ = ["gather_add", "blended_context"]
