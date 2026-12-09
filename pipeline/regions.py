"""Facial regions as vertex index sets.

Preferred source: the region masks distributed with FLAME (``FLAME_masks.pkl``,
licence-gated at https://flame.is.tue.mpg.de). The geometric boxes from the
original notebook remain available as a clearly labelled fallback.
"""
from pathlib import Path
import pickle

import numpy as np

# Which FLAME masks make up each analysis region. "upper_face" excludes the
# eyeballs, whose motion is gaze rather than expression. Keys must match the
# masks file; a missing key raises and lists the keys that do exist.
FLAME_REGION_SPEC = {
    "lips": ("lips",),
    "upper_face": ("forehead", "eye_region"),
}
FLAME_EXCLUDE = {"upper_face": ("left_eyeball", "right_eyeball")}


def load_flame_masks(path: str | Path) -> dict[str, np.ndarray]:
    with open(path, "rb") as handle:
        masks = pickle.load(handle, encoding="latin1")
    return {str(name): np.asarray(idx, dtype=np.int64).ravel() for name, idx in masks.items()}


def regions_from_flame_masks(
    masks: dict[str, np.ndarray],
    spec: dict[str, tuple[str, ...]] = FLAME_REGION_SPEC,
    exclude: dict[str, tuple[str, ...]] = FLAME_EXCLUDE,
) -> dict[str, np.ndarray]:
    regions = {}
    for region, keys in spec.items():
        missing = [k for k in (*keys, *exclude.get(region, ())) if k not in masks]
        if missing:
            raise KeyError(f"Masks file lacks {missing}; available: {sorted(masks)}")
        idx = np.unique(np.concatenate([masks[k] for k in keys]))
        drop = [masks[k] for k in exclude.get(region, ())]
        if drop:
            idx = np.setdiff1d(idx, np.concatenate(drop))
        regions[region] = idx
    return regions


def geometric_proxy_regions(neutral: np.ndarray) -> dict[str, np.ndarray]:
    """Coordinate boxes from the original notebook (meters, original orientation).

    A proxy only: it depends on pose and scale and includes non-anatomical
    vertices. Results computed with it must be labelled as such.
    """
    x, y, z = np.asarray(neutral, dtype=float).T
    lips = (np.abs(x) < 0.035) & (y > -0.075) & (y < -0.025) & (z > -0.04)
    upper = (y > 0.015) & (np.abs(x) < 0.075) & (z > -0.06)
    return {"lips": np.flatnonzero(lips), "upper_face": np.flatnonzero(upper)}


def validate_regions(regions: dict[str, np.ndarray], n_vertices: int) -> dict[str, np.ndarray]:
    for name, idx in regions.items():
        idx = np.asarray(idx)
        if idx.ndim != 1 or idx.size == 0 or not np.issubdtype(idx.dtype, np.integer):
            raise ValueError(f"Region {name!r} must be a non-empty 1-D integer index array.")
        if idx.min() < 0 or idx.max() >= n_vertices:
            raise ValueError(f"Region {name!r} has indices outside 0..{n_vertices - 1}.")
    return regions
