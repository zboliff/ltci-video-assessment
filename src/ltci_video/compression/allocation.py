"""Signed-response targets and shared-budget WS-SCRC map construction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def contrast_coordinates(logits: np.ndarray) -> np.ndarray:
    """Remove additive logit freedom using the last class as the reference."""

    values = np.asarray(logits)
    if values.ndim < 1 or values.shape[-1] < 2:
        raise ValueError("logits must end in a class dimension of at least two")
    return values[..., :-1] - values[..., -1:]


def response_targets(
    source_logits: np.ndarray,
    action_bytes: np.ndarray,
    action_logits: np.ndarray,
) -> np.ndarray:
    """Build ``[log(bytes), signed contrast deltas]`` for measured codec actions."""

    source = np.asarray(source_logits, dtype=np.float64)
    byte_counts = np.asarray(action_bytes, dtype=np.float64)
    responses = np.asarray(action_logits, dtype=np.float64)
    if responses.shape[:-1] != byte_counts.shape or responses.shape[0] != len(source):
        raise ValueError("codec action arrays do not align")
    if np.any(byte_counts <= 0):
        raise ValueError("codec byte counts must be positive")
    delta = contrast_coordinates(responses) - contrast_coordinates(source)[:, None, :]
    return np.concatenate((np.log(byte_counts)[..., None], delta), axis=-1).astype(np.float32)


def retention_fraction(
    predicted_log_rates: np.ndarray,
    selected_action: int,
    *,
    qp_keep_index: int = 0,
    qp_save_index: int = 3,
) -> float:
    """Convert the selected action to a QP-endpoint-equivalent retention fraction."""

    rates = np.asarray(predicted_log_rates, dtype=np.float64)
    if rates.ndim != 1 or not np.isfinite(rates).all():
        raise ValueError("predicted_log_rates must be one finite action vector")
    if not 0 <= selected_action < len(rates):
        raise ValueError("selected_action is outside the action vector")
    if selected_action == qp_keep_index:
        return 1.0
    if selected_action == qp_save_index:
        return 0.0
    span = max(float(rates[qp_keep_index] - rates[qp_save_index]), 1e-6)
    return float(np.clip((rates[selected_action] - rates[qp_save_index]) / span, 0.0, 1.0))


def _scaled_retention(value: float, scale: float) -> float:
    if not 0.0 <= value <= 1.0 or not 0.0 < scale <= 1.0:
        raise ValueError("invalid retention value or scale")
    return value if value in (0.0, 1.0) else float(value * scale)


def signed_atom_utility(
    density: np.ndarray,
    desired_signed_correction: np.ndarray,
    *,
    orthogonal_weight: float = 0.05,
    rate_epsilon: float = 1e-8,
) -> np.ndarray:
    """Direction-aware contrast benefit per predicted local rate response."""

    values = np.asarray(density, dtype=np.float64)
    correction = np.asarray(desired_signed_correction, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 4:
        raise ValueError("density must have shape [atoms, 4]")
    if correction.shape != (3,):
        raise ValueError("desired_signed_correction must contain three contrasts")
    norm = max(float(np.linalg.norm(correction)), 1e-12)
    direction = correction / norm
    contrast = values[:, 1:]
    benefit = contrast @ direction + orthogonal_weight * np.linalg.norm(contrast, axis=1)
    rate = np.maximum(np.abs(values[:, 0]), rate_epsilon)
    return benefit / rate


def separable_score(scores: np.ndarray) -> np.ndarray:
    """Combine temporal and spatial marginals under one shared atom budget."""

    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 3 or values.size < 1 or not np.isfinite(values).all():
        raise ValueError("scores must be finite [time, rows, columns]")
    temporal = values.mean(axis=(1, 2), keepdims=True)
    spatial = values.mean(axis=0, keepdims=True)
    return temporal + spatial - float(values.mean())


def exact_budget_qp_map(
    scores: np.ndarray,
    *,
    keep_fraction: float,
    q_keep: int = 20,
    q_save: int = 48,
) -> np.ndarray:
    """Assign QP20 to the exact deterministic top budget and QP48 elsewhere."""

    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 3 or values.size < 1 or not np.isfinite(values).all():
        raise ValueError("scores must be finite [time, rows, columns]")
    if not 0.0 <= keep_fraction <= 1.0 or not 0 <= q_keep < q_save <= 51:
        raise ValueError("invalid atom budget or QP endpoints")
    count = int(round(float(keep_fraction) * values.size))
    indices = np.arange(values.size)
    order = np.lexsort((indices, -values.reshape(-1)))
    selected = np.zeros(values.size, dtype=bool)
    selected[order[:count]] = True
    return np.where(selected.reshape(values.shape), q_keep, q_save).astype(np.int16)


@dataclass(frozen=True)
class AllocationPlan:
    qp_map: np.ndarray
    signed_utility: np.ndarray
    separable_scores: np.ndarray
    base_retention: float
    scaled_retention: float


def plan_qp_map(
    *,
    local_response_density: np.ndarray,
    atom_shape: tuple[int, int, int],
    desired_signed_correction: np.ndarray,
    predicted_log_rates: np.ndarray,
    selected_action: int,
    global_budget_scale: float = 0.835,
    q_keep: int = 20,
    q_save: int = 48,
) -> AllocationPlan:
    """Construct one WS-SCRC shared temporal-spatial quantization map."""

    density = np.asarray(local_response_density, dtype=np.float64)
    if density.shape != (int(np.prod(atom_shape)), 4):
        raise ValueError("local density length does not match atom_shape")
    utility = signed_atom_utility(density, desired_signed_correction)
    scores = separable_score(utility.reshape(atom_shape))
    base = retention_fraction(predicted_log_rates, selected_action)
    scaled = _scaled_retention(base, global_budget_scale)
    qp_map = exact_budget_qp_map(scores, keep_fraction=scaled, q_keep=q_keep, q_save=q_save)
    return AllocationPlan(
        qp_map=qp_map,
        signed_utility=utility.reshape(atom_shape).astype(np.float32),
        separable_scores=scores.astype(np.float32),
        base_retention=base,
        scaled_retention=scaled,
    )

