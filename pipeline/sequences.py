"""Loading and temporal alignment of FLAME mesh sequences."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

N_FLAME_VERTICES = 5023


def as_mesh_sequence(values, n_vertices: int = N_FLAME_VERTICES, name: str = "sequence") -> np.ndarray:
    """Return a float64 array of shape (frames, vertices, 3), or raise."""
    values = np.asarray(values)
    if values.ndim == 2 and values.shape[1] == n_vertices * 3:
        values = values.reshape(-1, n_vertices, 3)
    if values.ndim != 3 or values.shape[1:] != (n_vertices, 3) or len(values) < 2:
        raise ValueError(f"{name} must hold at least two frames of {n_vertices} XYZ vertices; got {values.shape}.")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains non-finite coordinates.")
    return values.astype(np.float64, copy=False)


def load_mesh_sequence(path: str | Path, n_vertices: int = N_FLAME_VERTICES) -> np.ndarray:
    return as_mesh_sequence(np.load(path, allow_pickle=False), n_vertices, name=str(path))


@dataclass
class AlignedPair:
    gt: np.ndarray
    pred: np.ndarray
    times: np.ndarray
    duration_gap_s: float


def align_pair(
    gt, pred, gt_fps: float, pred_fps: float,
    tolerance_frames: float = 2.0, n_vertices: int = N_FLAME_VERTICES,
) -> AlignedPair:
    """Interpolate ground truth at prediction timestamps over their shared support.

    Both sequences must start at the same instant. Durations may differ by at most
    ``tolerance_frames`` frames of the slower stream; larger gaps signal a wrong
    frame rate or a different utterance and raise.
    """
    for label, fps in (("ground-truth", gt_fps), ("prediction", pred_fps)):
        if fps is None or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Provide a verified positive {label} frame rate.")
    gt = as_mesh_sequence(gt, n_vertices, "ground truth")
    pred = as_mesh_sequence(pred, n_vertices, "prediction")
    gt_t = np.arange(len(gt)) / gt_fps
    pred_t = np.arange(len(pred)) / pred_fps
    gap = float(gt_t[-1] - pred_t[-1])
    # The epsilon keeps a gap of exactly `tolerance_frames` frames inside the rule
    # despite floating-point error (e.g. 238/60 - 117/30 > 2/30 in binary).
    if abs(gap) > tolerance_frames * max(1 / gt_fps, 1 / pred_fps) + 1e-9:
        raise ValueError(
            f"Duration mismatch: {gt_t[-1]:.3f} s vs {pred_t[-1]:.3f} s; check frame rates and utterance."
        )
    keep = pred_t <= gt_t[-1] + 1e-9
    times = pred_t[keep]
    right = np.clip(np.searchsorted(gt_t, times, side="right"), 1, len(gt_t) - 1)
    left = right - 1
    weight = np.clip((times - gt_t[left]) / (gt_t[right] - gt_t[left]), 0.0, 1.0)[:, None, None]
    aligned = gt[left] * (1 - weight) + gt[right] * weight
    return AlignedPair(aligned, pred[keep], times, gap)
