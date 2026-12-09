"""Measurement pipeline for phase 1 of the redesign (experiment E0).

Ground truth and predictions go through the same steps: load, align in time,
select regions, compute metrics, aggregate with cluster bootstrap intervals.
Only NumPy is required; model inference lives in ``scripts/``.
"""

__all__ = ["naming", "sequences", "regions", "metrics", "stats", "e0"]
