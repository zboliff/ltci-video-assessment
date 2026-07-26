"""Assessment-level classification and codec-output drift metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import Tensor


def pool_episode_logits(logits: Tensor, episode_index: Tensor) -> tuple[Tensor, Tensor]:
    """Mean-pool segment logits by integer episode index."""

    if logits.ndim != 2:
        raise ValueError("logits must have shape [segments, classes]")
    if episode_index.ndim != 1 or len(episode_index) != len(logits):
        raise ValueError("episode_index must align with logits")
    if episode_index.dtype not in (torch.int32, torch.int64):
        raise ValueError("episode_index must be an integer tensor")
    unique, inverse = torch.unique(episode_index, sorted=True, return_inverse=True)
    pooled = logits.new_zeros((len(unique), logits.shape[1]))
    pooled.index_add_(0, inverse, logits)
    counts = torch.bincount(inverse, minlength=len(unique)).to(logits.dtype).unsqueeze(1)
    return pooled / counts, unique


def _pooled_labels(labels: Tensor, episode_index: Tensor) -> Tensor:
    unique = torch.unique(episode_index, sorted=True)
    values = []
    for episode in unique:
        current = labels[episode_index == episode]
        if torch.any(current != current[0]):
            raise ValueError("episode labels are inconsistent")
        values.append(current[0])
    return torch.stack(values)


def classification_metrics(
    logits: Tensor,
    labels: Tensor,
    episode_index: Tensor,
    *,
    num_classes: int = 4,
) -> dict[str, float]:
    """Return episode-level accuracy and macro-F1 after mean logit pooling."""

    pooled, _ = pool_episode_logits(logits, episode_index)
    targets = _pooled_labels(labels, episode_index)
    predictions = pooled.argmax(dim=1)
    accuracy = (predictions == targets).to(torch.float32).mean()
    f1_values = []
    for label in range(num_classes):
        true_positive = torch.sum((predictions == label) & (targets == label)).to(torch.float32)
        false_positive = torch.sum((predictions == label) & (targets != label)).to(torch.float32)
        false_negative = torch.sum((predictions != label) & (targets == label)).to(torch.float32)
        denominator = 2 * true_positive + false_positive + false_negative
        f1_values.append(torch.where(denominator > 0, 2 * true_positive / denominator, 0.0))
    return {
        "accuracy": float(accuracy.cpu()),
        "macro_f1": float(torch.stack(f1_values).mean().cpu()),
    }


def js_divergence_from_logits(reference: Tensor, candidate: Tensor) -> Tensor:
    """Jensen-Shannon divergence with natural logarithms."""

    if reference.shape != candidate.shape or reference.ndim < 2:
        raise ValueError("reference and candidate logits must have matching shapes")
    reference_probability = torch.softmax(reference, dim=-1)
    candidate_probability = torch.softmax(candidate, dim=-1)
    midpoint = 0.5 * (reference_probability + candidate_probability)
    tiny = torch.finfo(reference.dtype).tiny
    left = reference_probability * (
        torch.log(reference_probability.clamp_min(tiny)) - torch.log(midpoint.clamp_min(tiny))
    )
    right = candidate_probability * (
        torch.log(candidate_probability.clamp_min(tiny)) - torch.log(midpoint.clamp_min(tiny))
    )
    return 0.5 * (left.sum(dim=-1) + right.sum(dim=-1))


@dataclass(frozen=True)
class DriftStatistics:
    mean_episode_js: float
    q95_episode_js: float
    q95_segment_js: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def output_drift_statistics(
    source_logits: Tensor,
    decoded_logits: Tensor,
    episode_index: Tensor,
) -> DriftStatistics:
    """Compute the three output-drift statistics constrained by WS-SCRC."""

    source_pooled, source_episodes = pool_episode_logits(source_logits, episode_index)
    decoded_pooled, decoded_episodes = pool_episode_logits(decoded_logits, episode_index)
    if not torch.equal(source_episodes, decoded_episodes):
        raise RuntimeError("source and decoded episode orders differ")
    episode_js = js_divergence_from_logits(source_pooled, decoded_pooled)
    segment_js = js_divergence_from_logits(source_logits, decoded_logits)
    return DriftStatistics(
        mean_episode_js=float(episode_js.mean().cpu()),
        q95_episode_js=float(torch.quantile(episode_js, 0.95).cpu()),
        q95_segment_js=float(torch.quantile(segment_js, 0.95).cpu()),
    )

