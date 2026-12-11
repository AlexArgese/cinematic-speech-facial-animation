# Phase 1 — measurement pipeline and E0

E0 repeats the VOCASET ground truth vs. prediction comparison correctly: aligned
frame rates, FLAME anatomical regions, the full test set, several models and
bootstrap intervals. Its question is whether the upper-face attenuation seen on one
sequence (FaceFormer: −63% upper face vs. −30% lips) holds across the test set.

## Status (December 2026)

| Part | State |
| --- | --- |
| Pipeline (`pipeline/`): alignment, regions, LVE, FDD, regional displacement, cluster bootstrap, CLI | Done, 28 tests pass |
| Smoke run on the KAIST FaceFormer pair | Done: reproduces −29.55% lips, −63.25% upper face |
| FaceFormer environment (Python 3.10, transformers 4.6.1, CPU) | Done; model runs end to end on synthetic inputs |
| FaceFormer inference script (`scripts/run_faceformer_vocaset.py`) | Tested with random weights; needs VOCASET and `vocaset.pth` |
| FaceFormer `vocaset.pth` | Official link returns 404 (see below) |
| CodeTalker predictions on the VOCASET test set | Done: 320 predictions, about 3 hours on CPU |
| UniTalker inference | Not started |
| E0 with CodeTalker | Done, gate passed: see [e0_codetalker.md](e0_codetalker.md) |
| E0 with FaceFormer | Blocked: no official weights |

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
4. **FaceFormer weights** — `vocaset.pth`. The Google Drive link in the
   [FaceFormer README](https://github.com/EvelynFan/FaceFormer#demo) returns 404
   (checked 10 December 2026; see issues #90 and #93 of the FaceFormer repo).
   The only copies found are re-uploads by other users, not by the authors.
   Options: ask the authors for a new link, accept a third-party copy (load it with
   `weights_only=True`, as the script does, and record its SHA-256), or retrain
   FaceFormer on VOCASET with its `main.py`.
5. **CodeTalker weights** — `vocaset_stage1.pth.tar` and `vocaset_stage2.pth.tar`
   from the [CodeTalker README](https://github.com/Doubiiu/CodeTalker#demo), into
   `data/weights/codetalker/`. Downloaded 10 December 2026; SHA-256
   `6bf70366042e16156aeda73ff3966ae3440cb3aca88f8dd9d31184fa3d20b392` (stage 1) and
   `9fc55bfc77bae54a474ad16db531004167c372531d84f076e0a7ecd3d38be12c` (stage 2).
   Both load with `weights_only=True`.
6. **A separate Python environment for FaceFormer and CodeTalker** (recipe
   below); the pipeline itself needs only NumPy.

Suggested layout (ignored by git): `data/vocaset/`, `data/flame/`, `data/weights/`,
`data/predictions/<model>/`, `third_party/FaceFormer/`, `third_party/CodeTalker/`,
`results/`.

## Model environment (FaceFormer and CodeTalker)

FaceFormer's wav2vec2 wrapper only works with `transformers` 4.6.1: from 4.7 on,
`Wav2Vec2FeatureProjection` returns a tuple. That release depends on `tokenizers`
0.10, which no longer builds on Apple silicon, but wav2vec2 does not need it.
Tested on macOS (Apple silicon), 10 December 2026:

```sh
git clone https://github.com/EvelynFan/FaceFormer third_party/FaceFormer
git -C third_party/FaceFormer checkout dfaea81983665b22b99af336a80574208cfcc099

uv venv --python 3.10 third_party/venv-faceformer
uv pip install --python third_party/venv-faceformer/bin/python \
    "numpy==1.23.5" "torch==2.2.2" "scipy<1.12" "librosa==0.8.1" "resampy==0.4.2" \
    "numba<0.59" "setuptools<70" filelock "huggingface-hub==0.0.8" regex requests \
    sacremoses tqdm packaging
uv pip install --python third_party/venv-faceformer/bin/python --no-deps "transformers==4.6.1"

# CodeTalker, same environment (it also pins transformers 4.6.1)
git clone https://github.com/Doubiiu/CodeTalker third_party/CodeTalker
git -C third_party/CodeTalker checkout 1b7cb95a637bda670bd39369bae1bf10299b5339
uv pip install --python third_party/venv-faceformer/bin/python pyyaml einops six
```

`transformers` 4.6.1 can no longer download from the Hugging Face hub, so
wav2vec2 is fetched once into `data/weights/facebook/wav2vec2-base-960h/`
(revision `22aad52d435eb6dbaf354bdad9b0da84ce7d6156`; `config.json`,
`preprocessor_config.json`, `vocab.json`, `tokenizer_config.json`,
`special_tokens_map.json`, `pytorch_model.bin`) from
`https://huggingface.co/facebook/wav2vec2-base-960h/resolve/<revision>/<file>`.

Inference runs on CPU: the MPS backend lacks `upsample_linear1d`, which FaceFormer
uses to resample audio features from 50 to 30 fps. On CPU a sentence takes well
under a second; CodeTalker takes a few seconds. Pickles read in this environment
must come from NumPy 1.x; VOCASET's own files do.

CodeTalker's code calls `torch.load` without `map_location`, which fails without
CUDA. The runner wraps `torch.load` so every checkpoint is read on CPU with
`weights_only=True`. CodeTalker loads stage 2 with `strict=False` because that
checkpoint omits the VQ autoencoder, which comes from stage 1; the runner accepts
only those missing tensors and stops on any other mismatch.

## Commands

```sh
third_party/venv-faceformer/bin/python scripts/run_faceformer_vocaset.py \
    --faceformer-repo third_party/FaceFormer --weights data/weights/faceformer/vocaset.pth \
    --wav2vec2-dir data/weights/facebook/wav2vec2-base-960h \
    --vocaset-dir data/vocaset --out data/predictions/faceformer

third_party/venv-faceformer/bin/python scripts/run_codetalker_vocaset.py \
    --codetalker-repo third_party/CodeTalker --weights-dir data/weights/codetalker \
    --wav2vec2-dir data/weights/facebook/wav2vec2-base-960h \
    --vocaset-dir data/vocaset --out data/predictions/codetalker

python -m pipeline.e0 --gt-dir data/vocaset/vertices_npy \
    --pred faceformer=data/predictions/faceformer --pred codetalker=data/predictions/codetalker \
    --regions flame:data/flame/FLAME_masks.pkl --templates data/vocaset/templates.pkl \
    --out results/e0
```

The test set is 2 subjects × 20 sentences (21–40), each predicted under 8
conditioning subjects. VOCASET has audio but no meshes for
`FaceTalk_170809_00138_TA` sentence 32, so 39 recordings have ground truth:
312 evaluated predictions per model (the 8 predictions without ground truth are
listed in `skipped.csv`). Intervals resample the 39 recordings, because the 8
predictions of one recording are not independent.

### Preparing VOCASET

From VOCA's "Training Data" archive, put `data_verts.npy`, `raw_audio_fixed.pkl`,
`templates.pkl` and `subj_seq_to_idx.pkl` in `data/vocaset/`, then split them into
per-sequence files with the functions of CodeTalker's
`vocaset/process_voca_data.py` (FaceFormer's copy is the same apart from an unused
OpenCV import). The original opens `data_verts.npy` with `mmap_mode='r+'`; opening
it read-only gives the same output. From `data/vocaset/`:

```sh
../../third_party/venv-faceformer/bin/python -I - <<'EOF'
import argparse, importlib.util, pickle, numpy as np
spec = importlib.util.spec_from_file_location("pvd", "../../third_party/CodeTalker/vocaset/process_voca_data.py")
pvd = importlib.util.module_from_spec(spec); spec.loader.exec_module(pvd)
args = argparse.Namespace(verts_path="data_verts.npy", vertices_npy_path="vertices_npy", vertices_dim=5023 * 3,
                          raw_audio_path="raw_audio_fixed.pkl", wav_path="wav", data2array_verts_path="subj_seq_to_idx.pkl")
pvd.generate_vertices_npy(args, np.load(args.verts_path, mmap_mode="r"), pickle.load(open(args.data2array_verts_path, "rb")))
pvd.generate_wav(args, pickle.load(open(args.raw_audio_path, "rb"), encoding="latin1"))
EOF
```

This writes 478 mesh files (14 GB, 60 fps) and 475 wav files in about a minute.
Check: `vertices_npy/FaceTalk_170731_00024_TA_sentence21.npy` has SHA-256
`7839bc1aed0b785960b38cc3ccecd8e1d5f98bcb184f9e4ddc64b554c075660a`, the same as
the ground-truth example in the KAIST benchmark.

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
