"""Experiment E0: corrected repetition of the VOCASET ground truth vs. prediction comparison.

Example:
    python -m pipeline.e0 --gt-dir data/vocaset/vertices_npy \\
        --pred faceformer=data/predictions/faceformer --pred codetalker=data/predictions/codetalker \\
        --regions flame:data/flame/FLAME_masks.pkl --templates data/vocaset/templates.pkl \\
        --out results/e0

Writes per_sequence.csv, skipped.csv, summary.csv, summary.md and run_info.json.
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import pickle
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

from . import metrics, naming, regions as regions_mod, sequences, stats

SUMMARY_COLUMNS = [
    ("lips_change_pct", "Lips displacement vs. GT (%)"),
    ("upper_change_pct", "Upper-face displacement vs. GT (%)"),
    ("upper_minus_lips_pp", "Upper minus lips (pp)"),
    ("lips_dyn_change_pct", "Lips motion around own mean vs. GT (%)"),
    ("upper_dyn_change_pct", "Upper-face motion around own mean vs. GT (%)"),
    ("upper_minus_lips_dyn_pp", "Upper minus lips, motion only (pp)"),
    ("lve_mm", "LVE (mm)"),
    ("fdd_m2", "FDD (m², CodeTalker)"),
    ("mve_mm", "Mean vertex error (mm)"),
    ("corr_lips", "Lip curve correlation"),
    ("corr_upper", "Upper-face curve correlation"),
]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gt-dir", required=True, type=Path)
    p.add_argument("--pred", required=True, action="append", metavar="MODEL=DIR",
                   help="Prediction folder for one model; repeat for several models.")
    p.add_argument("--gt-fps", type=float, default=60.0, help="VOCASET registrations: 60 fps.")
    p.add_argument("--pred-fps", type=float, default=30.0, help="FaceFormer/CodeTalker on VOCASET: 30 fps.")
    p.add_argument("--regions", default="geometric",
                   help="'flame:PATH' for FLAME_masks.pkl (preferred) or 'geometric' (labelled proxy).")
    p.add_argument("--templates", type=Path, help="templates.pkl; without it motion is taken from frame 0.")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_templates(path: Path | None) -> dict[str, np.ndarray] | None:
    if path is None:
        return None
    with open(path, "rb") as handle:
        raw = pickle.load(handle, encoding="latin1")
    return {k: np.asarray(v, dtype=float).reshape(-1, 3) for k, v in raw.items()}


def build_regions(spec: str, neutral: np.ndarray) -> tuple[dict[str, np.ndarray], str]:
    if spec.startswith("flame:"):
        masks = regions_mod.load_flame_masks(spec.split(":", 1)[1])
        found = regions_mod.regions_from_flame_masks(masks)
        source = "FLAME masks"
    elif spec == "geometric":
        found = regions_mod.geometric_proxy_regions(neutral)
        source = "geometric proxy (not anatomical)"
    else:
        raise ValueError("--regions must be 'flame:PATH' or 'geometric'.")
    return regions_mod.validate_regions(found, len(neutral)), source


def evaluate(args) -> dict:
    templates = load_templates(args.templates)
    models = []
    for item in args.pred:
        name, _, folder = item.partition("=")
        if not name or not folder:
            raise ValueError(f"--pred expects MODEL=DIR, got {item!r}")
        models.append((name, Path(folder)))

    rows, skipped, inputs = [], [], {}
    region_sets, region_source, gt_cache = None, None, {}
    for model, folder in models:
        files = sorted(folder.glob("*.npy"))
        if not files:
            raise FileNotFoundError(f"No .npy predictions in {folder}")
        for path in files:
            try:
                seq_id = naming.parse_prediction(path)
                gt_path = args.gt_dir / f"{seq_id.gt_stem}.npy"
                if not gt_path.exists():
                    raise FileNotFoundError(f"missing ground truth {gt_path.name}")
                if gt_path not in gt_cache:
                    gt_cache[gt_path] = sequences.load_mesh_sequence(gt_path)
                    inputs[str(gt_path)] = sha256(gt_path)
                pair = sequences.align_pair(gt_cache[gt_path], sequences.load_mesh_sequence(path),
                                            args.gt_fps, args.pred_fps)
                inputs[str(path)] = sha256(path)
                if templates is not None:
                    if seq_id.subject not in templates:
                        raise KeyError(f"no template for {seq_id.subject}")
                    gt_ref = pred_ref = templates[seq_id.subject]
                    reference = "subject template"
                else:
                    gt_ref, pred_ref = pair.gt[0], pair.pred[0]
                    reference = "first frame"
                if region_sets is None:
                    neutral = templates[seq_id.subject] if templates is not None else pair.gt[0]
                    region_sets, region_source = build_regions(args.regions, neutral)
                values = metrics.sequence_metrics(pair.gt, pair.pred, region_sets, gt_ref, pred_ref)
                rows.append({"model": model, "subject": seq_id.subject, "sentence": seq_id.sentence,
                             "condition": seq_id.condition, "cluster": seq_id.cluster,
                             "reference": reference, "duration_gap_s": round(pair.duration_gap_s, 4),
                             **values})
            except (ValueError, KeyError, FileNotFoundError) as error:
                skipped.append({"model": model, "file": path.name, "reason": str(error)})
    if not rows:
        raise RuntimeError(f"No sequence could be evaluated; first reasons: {skipped[:3]}")
    return {"rows": rows, "skipped": skipped, "inputs": inputs,
            "regions": {k: int(len(v)) for k, v in region_sets.items()}, "region_source": region_source}


def summarise(rows: list[dict], n_boot: int, seed: int) -> list[dict]:
    lips = stats.percent_change("pred_lips_mm", "gt_lips_mm")
    lips_dyn = stats.percent_change("pred_lips_dyn_mm", "gt_lips_dyn_mm")
    upper_dyn = stats.percent_change("pred_upper_dyn_mm", "gt_upper_dyn_mm")
    upper = stats.percent_change("pred_upper_mm", "gt_upper_mm")
    statistics = {
        "lips_change_pct": lips,
        "upper_change_pct": upper,
        "upper_minus_lips_pp": stats.difference(upper, lips),
        "lips_dyn_change_pct": lips_dyn,
        "upper_dyn_change_pct": upper_dyn,
        "upper_minus_lips_dyn_pp": stats.difference(upper_dyn, lips_dyn),
        "lve_mm": stats.mean_of("lve_mm"),
        "fdd_m2": stats.mean_of("fdd_m2"),
        "mve_mm": stats.mean_of("mve_mm"),
        "corr_lips": stats.mean_of("corr_lips"),
        "corr_upper": stats.mean_of("corr_upper"),
    }
    summary = []
    for model in sorted({r["model"] for r in rows}):
        subset = [r for r in rows if r["model"] == model]
        columns = {key: np.array([r[key] for r in subset], dtype=float)
                   for key in ("pred_lips_mm", "gt_lips_mm", "pred_upper_mm", "gt_upper_mm",
                               "pred_lips_dyn_mm", "gt_lips_dyn_mm", "pred_upper_dyn_mm", "gt_upper_dyn_mm",
                               "lve_mm", "fdd_m2", "mve_mm", "corr_lips", "corr_upper")}
        clusters = [r["cluster"] for r in subset]
        entry = {"model": model, "predictions": len(subset), "recordings": len(set(clusters))}
        for key, statistic in statistics.items():
            interval = stats.cluster_bootstrap(columns, clusters, statistic, n_boot, seed)
            entry[key], entry[f"{key}_low"], entry[f"{key}_high"] = interval.estimate, interval.low, interval.high
        summary.append(entry)
    return summary


def _fmt(value: float, digits: int) -> str:
    return "n/a" if not np.isfinite(value) else f"{value:.{digits}f}" if abs(value) >= 1e-3 or value == 0 else f"{value:.2e}"


def write_outputs(result: dict, summary: list[dict], args) -> None:
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    for name, records in (("per_sequence.csv", result["rows"]), ("skipped.csv", result["skipped"]),
                          ("summary.csv", summary)):
        with open(out / name, "w", newline="") as handle:
            fields = list(records[0]) if records else ["model", "file", "reason"]
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
    lines = [
        "# E0 — corrected ground truth vs. prediction comparison", "",
        f"Regions: {result['region_source']} ({', '.join(f'{k} {v} vertices' for k, v in result['regions'].items())}). "
        f"Motion reference: {result['rows'][0]['reference']}. Frame rates: GT {args.gt_fps:g} fps, "
        f"prediction {args.pred_fps:g} fps. 95% intervals: cluster bootstrap over recordings, "
        f"{args.n_boot} draws, seed {args.seed}. Skipped files: {len(result['skipped'])}.", "",
    ]
    for entry in summary:
        lines += [f"## {entry['model']} — {entry['predictions']} predictions, {entry['recordings']} recordings", "",
                  "| Metric | Estimate | 95% interval |", "| --- | --- | --- |"]
        for key, label in SUMMARY_COLUMNS:
            low, high = entry[f"{key}_low"], entry[f"{key}_high"]
            interval = "n/a (fewer than 2 recordings)" if not np.isfinite(low) else f"{_fmt(low, 2)} to {_fmt(high, 2)}"
            lines.append(f"| {label} | {_fmt(entry[key], 2)} | {interval} |")
        lines.append("")
    (out / "summary.md").write_text("\n".join(lines))
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        changed = subprocess.run(["git", "status", "--porcelain", "--", "pipeline"], capture_output=True,
                                 text=True, check=True).stdout.split("\n")
        changed = [line[3:] for line in changed if line.strip()]
    except (OSError, subprocess.CalledProcessError):
        commit, changed = None, None
    info = {"created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "git_commit": commit,
            "pipeline_uncommitted_changes": changed,
            "arguments": {k: str(v) for k, v in vars(args).items()}, "python": sys.version.split()[0],
            "numpy": np.__version__, "platform": platform.platform(), "regions": result["regions"],
            "region_source": result["region_source"], "inputs_sha256": result["inputs"]}
    (out / "run_info.json").write_text(json.dumps(info, indent=2))


def main(argv=None) -> int:
    args = parse_args(argv)
    result = evaluate(args)
    summary = summarise(result["rows"], args.n_boot, args.seed)
    write_outputs(result, summary, args)
    print((args.out / "summary.md").read_text())
    if result["skipped"]:
        print(f"Skipped {len(result['skipped'])} files; see {args.out / 'skipped.csv'}.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
