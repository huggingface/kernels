from typing import Optional

import torch

from ._ops import ops


def scale(x: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    if out is None:
        out = torch.empty_like(x)
    ops.scale(out, x)
    return out


def shift(x: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    if out is None:
        out = torch.empty_like(x)
    ops.shift(out, x)
    return out


__all__ = ["scale", "shift"]
