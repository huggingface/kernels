import torch


def {{ kernel_name_normalized }}(x: torch.Tensor) -> torch.Tensor:
    return x + 1.0
