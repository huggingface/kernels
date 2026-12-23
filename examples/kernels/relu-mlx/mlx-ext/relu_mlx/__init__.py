import mlx.core as mx

__all__ = ["relu"]


def relu(x: mx.array) -> mx.array:
    return mx.maximum(x, 0)


try:
    import torch  # noqa: F401
except ImportError:
    pass
else:
    # Importing registers the Torch op.
    from ._torch import relu as relu_torch

    __all__ += ["relu_torch"]
