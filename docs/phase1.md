# Phase 1 — measurement pipeline and E0

E0 repeats the VOCASET ground truth vs. prediction comparison correctly: aligned
frame rates, FLAME anatomical regions, the full test set, several models and
bootstrap intervals. Its question is whether the upper-face attenuation seen on one
sequence (FaceFormer: −63% upper face vs. −30% lips) holds across the test set.

## Status (December 2026)

| Part | State |
| --- | --- |
| Pipeline (`pipeline/`): alignment, regions, LVE, FDD, regional displacement, cluster bootstrap, CLI | Done, 26 tests pass |
| Smoke run on the KAIST FaceFormer pair | Done: reproduces −29.55% lips, −63.25% upper face |
| FaceFormer inference script (`scripts/run_faceformer_vocaset.py`) | Written, not yet run: needs VOCASET and weights |
| CodeTalker and UniTalker inference | Not started |
| E0 on the full test set | Blocked on data (below) |

## What is needed to run E0

1. **Disk space.** VOCASET's `data_verts.npy` is several GB; with FaceFormer's
   per-sequence copies, weights and wav2vec2, plan for at least 15 GB free.
2. **VOCASET** — register and download at <https://voca.is.tue.mpg.de/>:
   `data_verts.npy`, `raw_audio_fixed.pkl`, `templates.pkl`, `subj_seq_to_idx.pkl`.
   Preprocess with FaceFormer's `vocaset/process_voca_data.py` into `vertices_npy/`
   (60 fps) and `wav/`.
3. **FLAME masks** — register at <https://flame.is.tue.mpg.de/> and download
   `FLAME_masks.pkl`. The pipeline expects keys `lips`, `forehead`, `eye_region`,
   `left_eyeball`, `right_eyeball`; it raises and lists the available keys otherwise.
4. **FaceFormer weights** — `vocaset.pth` from the
   [FaceFormer README](https://github.com/EvelynFan/FaceFormer#demo).
5. **A separate Python environment for FaceFormer.** It was written for
   `transformers` 4.6 and PyTorch 1.9; the pipeline itself needs only NumPy.

Suggested layout (ignored by git): `data/vocaset/`, `data/flame/`, `data/weights/`,
`data/predictions/<model>/`, `third_party/FaceFormer/`, `results/`.

## Commands

```sh
git clone https://github.com/EvelynFan/FaceFormer third_party/FaceFormer
git -C third_party/FaceFormer checkout dfaea81983665b22b99af336a80574208cfcc099

python scripts/run_faceformer_vocaset.py --faceformer-repo third_party/FaceFormer \
    --weights data/weights/vocaset.pth --vocaset-dir data/vocaset \
    --out data/predictions/faceformer --device mps

python -m pipeline.e0 --gt-dir data/vocaset/vertices_npy \
    --pred faceformer=data/predictions/faceformer \
    --regions flame:data/flame/FLAME_masks.pkl --templates data/vocaset/templates.pkl \
    --out results/e0
```

The test set is 2 subjects × 20 sentences (21–40), each predicted under 8
conditioning subjects: 320 predictions per model. Intervals resample the 40
recordings, because the 8 predictions of one recording are not independent.

## Measurement choices

- **Timing.** Ground truth 60 fps, predictions 30 fps; ground truth is interpolated
  at prediction timestamps. A duration gap above two frames rejects the pair.
- **Motion reference.** The subject template, as in CodeTalker's metric code;
  the first frame only when no template is given (the smoke run).
- **LVE and FDD.** As in CodeTalker's `main/cal_metric.py`: LVE takes the maximum
  *squared* lip-vertex error per frame (`lve_m2`); `lve_mm` reports the same maximum
  as a distance. FDD compares the temporal standard deviation of squared upper-face
  motion.
- **Regional displacement.** Mean displacement norm per region; the change versus
  ground truth is a ratio of sums over sequences, so short or still sequences do not
  dominate.
- **Upper face.** FLAME `forehead` ∪ `eye_region`, minus the eyeballs (gaze, not
  expression). This is a choice to confirm against published VOCASET FDD regions.

## Gate at the end of phase 1

If, with FLAME regions and templates, the upper-face attenuation is not clearly
larger than the lip attenuation (the interval of "upper minus lips" includes zero),
the redesign keeps the Affect Transfer Ratio as its central measure and treats
motion suppression as secondary.
