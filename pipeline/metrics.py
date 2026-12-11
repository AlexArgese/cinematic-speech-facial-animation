"""Per-sequence metrics on aligned FLAME sequences (coordinates in meters).

LVE and FDD follow CodeTalker's reference implementation (``main/cal_metric.py``):
- LVE: per frame, the maximum over lip vertices of the *squared* L2 error;
  averaged over frames. ``lve_mm`` reports the same maximum as a plain distance.
- FDD: per upper-face vertex, the standard deviation over time of the squared
  motion norm; averaged over vertices; ground truth minus prediction.
Motion is measured against a reference shape: the subject template when
available (as in the literature), otherwise each sequence's first frame.
Displacement from the template includes any constant offset between a
registration and the template; ``*_dyn_mm`` measures motion around each
sequence's own temporal mean instead.
"""
import numpy as np

MM = 1000.0


def motion(seq: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return seq - np.asarray(reference, dtype=float)[None]


def lve(gt: np.ndarray, pred: np.ndarray, lip_idx, squared: bool = True) -> float:
    err = np.sum((gt[:, lip_idx] - pred[:, lip_idx]) ** 2, axis=-1)
    per_frame = err.max(axis=1)
    return float(per_frame.mean() if squared else np.sqrt(per_frame).mean())


def upper_face_dynamics(motion_seq: np.ndarray, upper_idx) -> float:
    squared_norm = np.sum(motion_seq[:, upper_idx] ** 2, axis=-1)
    return float(squared_norm.std(axis=0).mean())


def fdd(gt_motion: np.ndarray, pred_motion: np.ndarray, upper_idx) -> float:
    return upper_face_dynamics(gt_motion, upper_idx) - upper_face_dynamics(pred_motion, upper_idx)


def mve(gt: np.ndarray, pred: np.ndarray) -> float:
    return float(np.linalg.norm(gt - pred, axis=-1).mean())


def region_curve(motion_seq: np.ndarray, idx) -> np.ndarray:
    """Mean displacement norm of a region, per frame."""
    return np.linalg.norm(motion_seq[:, idx], axis=-1).mean(axis=1)


def dynamic_displacement(seq: np.ndarray, idx) -> float:
    """Mean distance of a region from its own temporal mean: motion without static offset.

    Displacement from the template also counts any constant difference between a
    registration and the template, which is not motion.
    """
    region = seq[:, idx]
    return float(np.linalg.norm(region - region.mean(axis=0), axis=-1).mean())


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) < 1e-15 or np.std(b) < 1e-15:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def sequence_metrics(gt, pred, regions, gt_reference, pred_reference) -> dict[str, float]:
    """All per-sequence quantities E0 needs. Energies in mm, LVE/FDD as in CodeTalker."""
    gt_motion, pred_motion = motion(gt, gt_reference), motion(pred, pred_reference)
    lips, upper = regions["lips"], regions["upper_face"]
    out = {
        "frames": int(len(gt)),
        "lve_m2": lve(gt, pred, lips, squared=True),
        "lve_mm": lve(gt, pred, lips, squared=False) * MM,
        "fdd_m2": fdd(gt_motion, pred_motion, upper),
        "mve_mm": mve(gt, pred) * MM,
    }
    for name, idx in (("lips", lips), ("upper", upper)):
        gt_curve, pred_curve = region_curve(gt_motion, idx), region_curve(pred_motion, idx)
        out[f"gt_{name}_mm"] = float(gt_curve.mean() * MM)
        out[f"pred_{name}_mm"] = float(pred_curve.mean() * MM)
        out[f"corr_{name}"] = correlation(gt_curve, pred_curve)
        out[f"gt_{name}_dyn_mm"] = dynamic_displacement(gt, idx) * MM
        out[f"pred_{name}_dyn_mm"] = dynamic_displacement(pred, idx) * MM
    return out
