"""Feature-level dataset contract for the public TCLSF code."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset


REQUIRED_KEYS = (
    "visual",
    "text",
    "audio",
    "visual_availability",
    "label",
    "episode_id",
)


class SegmentFeatureDataset(Dataset[dict[str, Tensor]]):
    """Validated segment features loaded from a privacy-safe NPZ archive."""

    def __init__(
        self,
        *,
        visual: np.ndarray,
        text: np.ndarray,
        audio: np.ndarray,
        visual_availability: np.ndarray,
        labels: np.ndarray,
        episode_ids: np.ndarray,
        num_classes: int = 4,
    ) -> None:
        arrays = {
            "visual": np.asarray(visual),
            "text": np.asarray(text),
            "audio": np.asarray(audio),
        }
        if any(value.ndim != 2 for value in arrays.values()):
            raise ValueError("visual, text, and audio arrays must be two-dimensional")
        count = len(arrays["visual"])
        if any(len(value) != count for value in arrays.values()):
            raise ValueError("feature arrays must contain the same number of segments")

        availability = np.asarray(visual_availability, dtype=np.float32).reshape(-1)
        labels_array = np.asarray(labels, dtype=np.int64).reshape(-1)
        ids = np.asarray(episode_ids).reshape(-1)
        if not (len(availability) == len(labels_array) == len(ids) == count):
            raise ValueError("metadata arrays must align with feature rows")
        if count < 1:
            raise ValueError("the feature archive is empty")
        if not np.isfinite(availability).all() or np.any((availability < 0) | (availability > 1)):
            raise ValueError("visual_availability must be finite and within [0, 1]")
        if np.any((labels_array < 0) | (labels_array >= num_classes)):
            raise ValueError(f"labels must be integers in [0, {num_classes - 1}]")
        if any(not np.isfinite(value.astype(np.float32, copy=False)).all() for value in arrays.values()):
            raise ValueError("feature arrays must contain only finite values")

        _, episode_index = np.unique(ids.astype(str), return_inverse=True)
        episode_index = episode_index.astype(np.int64)
        for index in range(int(episode_index.max()) + 1):
            episode_labels = np.unique(labels_array[episode_index == index])
            if len(episode_labels) != 1:
                raise ValueError("all segments in an episode must share one label")

        self.visual = torch.as_tensor(arrays["visual"], dtype=torch.float32)
        self.text = torch.as_tensor(arrays["text"], dtype=torch.float32)
        self.audio = torch.as_tensor(arrays["audio"], dtype=torch.float32)
        self.visual_availability = torch.as_tensor(availability, dtype=torch.float32)
        self.labels = torch.as_tensor(labels_array, dtype=torch.int64)
        self.episode_index = torch.as_tensor(episode_index, dtype=torch.int64)
        self.num_classes = int(num_classes)

    @classmethod
    def from_npz(cls, path: str | Path, *, num_classes: int = 4) -> "SegmentFeatureDataset":
        archive_path = Path(path)
        with np.load(archive_path, allow_pickle=False) as archive:
            missing = sorted(set(REQUIRED_KEYS) - set(archive.files))
            if missing:
                raise ValueError(f"missing NPZ arrays: {missing}")
            values = {key: np.asarray(archive[key]) for key in REQUIRED_KEYS}
        return cls(
            visual=values["visual"],
            text=values["text"],
            audio=values["audio"],
            visual_availability=values["visual_availability"],
            labels=values["label"],
            episode_ids=values["episode_id"],
            num_classes=num_classes,
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        return {
            "visual": self.visual[index],
            "text": self.text[index],
            "audio": self.audio[index],
            "visual_availability": self.visual_availability[index],
            "label": self.labels[index],
            "episode_index": self.episode_index[index],
        }

    def episode_class_counts(self) -> list[int]:
        """Return one label count per episode for class-balanced training."""

        counts = [0] * self.num_classes
        for episode in torch.unique(self.episode_index, sorted=True):
            row = torch.nonzero(self.episode_index == episode, as_tuple=False)[0, 0]
            counts[int(self.labels[row])] += 1
        return [max(value, 1) for value in counts]

