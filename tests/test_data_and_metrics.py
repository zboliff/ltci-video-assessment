from __future__ import annotations

import numpy as np
import torch

from ltci_video.data import SegmentFeatureDataset
from ltci_video.metrics import (
    classification_metrics,
    js_divergence_from_logits,
    output_drift_statistics,
)


def test_npz_contract_and_episode_counts(tmp_path) -> None:
    path = tmp_path / "features.npz"
    np.savez(
        path,
        visual=np.ones((4, 3), dtype=np.float32),
        text=np.ones((4, 2), dtype=np.float32),
        audio=np.ones((4, 5), dtype=np.float32),
        visual_availability=np.array([1.0, 0.5, 0.2, 1.0], dtype=np.float32),
        label=np.array([0, 0, 2, 2], dtype=np.int64),
        episode_id=np.array(["a", "a", "b", "b"]),
    )
    dataset = SegmentFeatureDataset.from_npz(path)
    assert len(dataset) == 4
    assert dataset.episode_class_counts() == [1, 1, 1, 1]


def test_metrics_are_episode_level_and_drift_is_zero_for_identical_logits() -> None:
    logits = torch.tensor(
        [[4.0, 0.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0], [0.0, 0.0, 3.0, 0.0]]
    )
    labels = torch.tensor([0, 0, 2])
    episodes = torch.tensor([0, 0, 1])
    metrics = classification_metrics(logits, labels, episodes)
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 0.5
    torch.testing.assert_close(js_divergence_from_logits(logits, logits), torch.zeros(3))
    drift = output_drift_statistics(logits, logits, episodes)
    assert drift.mean_episode_js == 0.0
    assert drift.q95_episode_js == 0.0
    assert drift.q95_segment_js == 0.0

