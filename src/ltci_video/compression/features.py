"""Source-only local atom features used by WS-SCRC."""

from __future__ import annotations

import math

import numpy as np


LOCAL_FEATURE_NAMES = (
    "edge_z",
    "motion_z",
    "luminance_z",
    "edge_motion_interaction",
    "time_coordinate",
    "row_coordinate",
    "column_coordinate",
    "motion_time_interaction",
)


def _block_mean(values: np.ndarray, block: int) -> np.ndarray:
    if values.ndim != 3 or block < 1:
        raise ValueError("expected [time, height, width] values and a positive block size")
    frames, height, width = values.shape
    rows, columns = math.ceil(height / block), math.ceil(width / block)
    padded = np.pad(
        values,
        ((0, 0), (0, rows * block - height), (0, columns * block - width)),
        mode="edge",
    )
    return padded.reshape(frames, rows, block, columns, block).mean(axis=(2, 4))


def _standardize(values: np.ndarray) -> np.ndarray:
    scale = max(float(values.std()), 1e-6)
    return np.clip((values - float(values.mean())) / scale, -6.0, 6.0)


def local_atom_features(frames_rgb: np.ndarray, *, block: int = 16) -> np.ndarray:
    """Return eight source-only features as ``[time, rows, columns, 8]``."""

    frames = np.asarray(frames_rgb)
    if frames.ndim != 4 or frames.shape[-1] != 3 or len(frames) < 1:
        raise ValueError("frames_rgb must have shape [time, height, width, 3]")
    values = frames.astype(np.float32, copy=False)
    gray = 0.299 * values[..., 0] + 0.587 * values[..., 1] + 0.114 * values[..., 2]

    edge = np.zeros_like(gray)
    edge[:, :, 1:] += np.abs(gray[:, :, 1:] - gray[:, :, :-1])
    edge[:, 1:, :] += np.abs(gray[:, 1:, :] - gray[:, :-1, :])
    motion = np.zeros_like(gray)
    if len(gray) > 1:
        motion[1:] = np.abs(gray[1:] - gray[:-1])
        motion[0] = motion[1]

    edge_z = _standardize(np.log1p(_block_mean(edge, block)))
    motion_z = _standardize(np.log1p(_block_mean(motion, block)))
    luminance_z = _standardize(_block_mean(gray, block) / 255.0)
    time = np.broadcast_to(
        np.linspace(-1.0, 1.0, len(gray), dtype=np.float32)[:, None, None], edge_z.shape
    )
    row = np.broadcast_to(
        np.linspace(-1.0, 1.0, edge_z.shape[1], dtype=np.float32)[None, :, None],
        edge_z.shape,
    )
    column = np.broadcast_to(
        np.linspace(-1.0, 1.0, edge_z.shape[2], dtype=np.float32)[None, None, :],
        edge_z.shape,
    )
    result = np.stack(
        (
            edge_z,
            motion_z,
            luminance_z,
            edge_z * motion_z,
            time,
            row,
            column,
            motion_z * time,
        ),
        axis=-1,
    ).astype(np.float32)
    if result.shape[-1] != len(LOCAL_FEATURE_NAMES) or not np.isfinite(result).all():
        raise RuntimeError("invalid local feature tensor")
    return result

