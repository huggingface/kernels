"""Optional Torch support: registers `relu` as a Torch custom op."""

import mlx.core as mx
import torch

from ._ops import _OPS_NAME, add_op_namespace_prefix


def _to_mx(t: torch.Tensor) -> mx.array:
    t = t.detach()
    try:
        return mx.from_dlpack(t)
    except (RuntimeError, ValueError, TypeError, BufferError):
        return mx.from_dlpack(t.cpu().contiguous())


def _to_torch(a: mx.array) -> torch.Tensor:
    mx.eval(a)
    return torch.from_dlpack(a)


@torch.library.custom_op(add_op_namespace_prefix("relu"), mutates_args=())
def _relu(x: torch.Tensor) -> torch.Tensor:
    return _to_torch(mx.maximum(_to_mx(x), 0)).to(x.device)


@_relu.register_fake
def _(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


def _setup_context(ctx, inputs, output):
    (x,) = inputs
    ctx.save_for_backward(x)


def _backward(ctx, grad: torch.Tensor) -> torch.Tensor:
    (x,) = ctx.saved_tensors
    return grad * (x > 0).to(grad.dtype)


_relu.register_autograd(_backward, setup_context=_setup_context)


def relu(x: torch.Tensor) -> torch.Tensor:
    return getattr(torch.ops, _OPS_NAME).relu(x)
