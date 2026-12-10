"""Generate FaceFormer predictions for the VOCASET test set, without rendering.

Mirrors ``test_model`` in FaceFormer's demo.py (commit dfaea81) but skips the
pyrender/psbody imports so it runs headless. Output names follow the pipeline:
``<subject>_<sentence>_condition_<training subject>.npy`` (30 fps, meters).

Requirements (separate environment; see docs/phase1.md):
- a FaceFormer checkout at commit dfaea81983665b22b99af336a80574208cfcc099
- ``vocaset.pth`` (the README link is dead; see docs/phase1.md)
- a local copy of ``facebook/wav2vec2-base-960h``: transformers 4.6.1 can no
  longer download from the Hugging Face hub
- VOCASET preprocessed as in the FaceFormer README: ``wav/`` and ``templates.pkl``

Run on CPU: Apple's MPS backend lacks ``upsample_linear1d``, used by FaceFormer's
audio resampling. CPU inference takes well under a second per sentence.

Example:
    third_party/venv-faceformer/bin/python scripts/run_faceformer_vocaset.py \\
        --faceformer-repo third_party/FaceFormer --weights data/weights/faceformer/vocaset.pth \\
        --wav2vec2-dir data/weights/facebook/wav2vec2-base-960h \\
        --vocaset-dir data/vocaset --out data/predictions/faceformer
"""
import argparse
import os
import pickle
import sys
from pathlib import Path

import numpy as np

TRAIN_SUBJECTS = (
    "FaceTalk_170728_03272_TA FaceTalk_170904_00128_TA FaceTalk_170725_00137_TA FaceTalk_170915_00223_TA "
    "FaceTalk_170811_03274_TA FaceTalk_170913_03279_TA FaceTalk_170904_03276_TA FaceTalk_170912_03278_TA"
)
TEST_SUBJECTS = ("FaceTalk_170809_00138_TA", "FaceTalk_170731_00024_TA")
TEST_SENTENCES = [f"sentence{i:02d}" for i in range(21, 41)]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--faceformer-repo", required=True, type=Path)
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--vocaset-dir", required=True, type=Path, help="Folder with wav/ and templates.pkl")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--wav2vec2-dir", required=True, type=Path,
                   help="Local folder ending in facebook/wav2vec2-base-960h")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--conditions", default=TRAIN_SUBJECTS,
                   help="Space-separated training subjects to condition on (default: all 8).")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    for name in ("faceformer_repo", "weights", "vocaset_dir", "out", "wav2vec2_dir"):
        setattr(args, name, getattr(args, name).resolve())
    if args.wav2vec2_dir.parts[-2:] != ("facebook", "wav2vec2-base-960h"):
        raise SystemExit("--wav2vec2-dir must end in facebook/wav2vec2-base-960h")
    # faceformer.py loads "facebook/wav2vec2-base-960h" by name; transformers
    # resolves an existing relative folder of that name before the hub.
    os.chdir(args.wav2vec2_dir.parent.parent)
    sys.path.insert(0, str(args.faceformer_repo))
    import librosa
    import torch
    from transformers import Wav2Vec2Processor
    from faceformer import Faceformer  # noqa: E402  (FaceFormer checkout)

    model_args = argparse.Namespace(dataset="vocaset", vertice_dim=15069, feature_dim=64, period=30,
                                    train_subjects=TRAIN_SUBJECTS, device=args.device)
    model = Faceformer(model_args)
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    model = model.to(torch.device(args.device)).eval()
    processor = Wav2Vec2Processor.from_pretrained(str(args.wav2vec2_dir))

    with open(args.vocaset_dir / "templates.pkl", "rb") as handle:
        templates = pickle.load(handle, encoding="latin1")
    missing = [s for s in TEST_SUBJECTS if s not in templates]
    if missing:
        raise SystemExit(f"templates.pkl lacks test subjects {missing}")
    train_list = TRAIN_SUBJECTS.split()
    unknown = [c for c in args.conditions.split() if c not in train_list]
    if unknown:
        raise SystemExit(f"Unknown conditioning subjects {unknown}; choose from the 8 training subjects.")
    args.out.mkdir(parents=True, exist_ok=True)

    done = 0
    for subject in TEST_SUBJECTS:
        template = torch.FloatTensor(np.asarray(templates[subject]).reshape(1, -1)).to(args.device)
        for sentence in TEST_SENTENCES:
            wav = args.vocaset_dir / "wav" / f"{subject}_{sentence}.wav"
            if not wav.exists():
                print(f"missing audio: {wav.name}", file=sys.stderr)
                continue
            speech, _ = librosa.load(wav, sr=16000)
            audio = np.squeeze(processor(speech, sampling_rate=16000).input_values)
            audio = torch.FloatTensor(audio.reshape(1, -1)).to(args.device)
            for condition in args.conditions.split():
                target = args.out / f"{subject}_{sentence}_condition_{condition}.npy"
                if target.exists() and not args.overwrite:
                    continue
                one_hot = np.eye(len(train_list))[train_list.index(condition)].reshape(1, -1)
                with torch.no_grad():
                    prediction = model.predict(audio, template, torch.FloatTensor(one_hot).to(args.device))
                np.save(target, prediction.squeeze().cpu().numpy())
                done += 1
    print(f"Wrote {done} predictions to {args.out}")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
