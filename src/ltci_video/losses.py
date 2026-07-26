"""Training losses used for the released classifier."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def class_balanced_weights(class_counts: Sequence[int], beta: float = 0.9999) -> Tensor:
    """Compute effective-number class weights normalized to mean one."""

    if not 0.0 <= beta < 1.0:
        raise ValueError("beta must be in [0, 1)")
    counts = torch.as_tensor(class_counts, dtype=torch.float64)
    if counts.ndim != 1 or len(counts) < 2 or torch.any(counts < 1):
        raise ValueError("class_counts must be a one-dimensional sequence of positive integers")
    effective_number = (1.0 - torch.pow(beta, counts)) / (1.0 - beta)
    weights = 1.0 / effective_number
    weights *= len(counts) / weights.sum()
    return weights.to(torch.float32)


class ClassBalancedCrossEntropy(nn.Module):
    """Class-balanced cross entropy from Cui et al., CVPR 2019."""

    def __init__(self, class_counts: Sequence[int], beta: float = 0.9999) -> None:
        super().__init__()
        self.register_buffer("weights", class_balanced_weights(class_counts, beta))

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        return F.cross_entropy(logits, targets, weight=self.weights)

