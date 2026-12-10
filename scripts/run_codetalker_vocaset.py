"""Generate CodeTalker predictions for the VOCASET test set, without rendering.

Mirrors ``test`` in CodeTalker's main/demo.py and main/test_pred.py (commit
1b7cb95) with the VOCASET demo configuration, but runs headless on CPU. Every
checkpoint, including the one CodeTalker's model loads by itself, is read on CPU
with ``weights_only=True``. Output names follow the pipeline:
``<subject>_<sentence>_condition_<training subject>.npy`` (30 fps, meters).

Requirements: the FaceFormer environment plus ``pyyaml`` and ``einops`` (see
docs/phase1.md), a CodeTalker checkout, ``vocaset_stage1.pth.tar`` and
``vocaset_stage2.pth.tar`` from the CodeTalker README, a local
``facebook/wav2vec2-base-960h``, and VOCASET's ``wav/`` and ``templates.pkl``.

Example:
    third_party/venv-faceformer/bin/python scripts/run_codetalker_vocaset.py \\
        --codetalker-repo third_party/CodeTalker --weights-dir data/weights/codetalker \\
        --wav2vec2-dir data/weights/facebook/wav2vec2-base-960h \\
        --vocaset-dir data/vocaset --out data/predictions/codetalker
"""
import argparse
import functools
import os
import pickle
import sys
from pathlib import Path

import numpy as np

from run_faceformer_vocaset import TEST_SENTENCES, TEST_SUBJECTS, TRAIN_SUBJECTS


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--codetalker-repo", required=True, type=Path)
    p.add_argument("--weights-dir", required=True, type=Path,
                   help="Folder with vocaset_stage1.pth.tar and vocaset_stage2.pth.tar")
    p.add_argument("--wav2vec2-dir", required=True, type=Path)
    p.add_argument("--vocaset-dir", required=True, type=Path, help="Folder with wav/ and templates.pkl")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--conditions", default=TRAIN_SUBJECTS,
                   help="Space-separated training subjects to condition on (default: all 8).")
    p.add_argument("--subjects", default=" ".join(TEST_SUBJECTS))
    p.add_argument("--sentences", default=" ".join(TEST_SENTENCES))
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def safe_torch_load(torch):
    """Make every torch.load read on CPU and refuse pickled code."""
    original = torch.load

    @functools.wraps(original)
    def load(*args, **kwargs):
        kwargs.setdefault("map_location", "cpu")
        kwargs["weights_only"] = True
        return original(*args, **kwargs)

    torch.load = load


def main():
    args = parse_args()
    for name in ("codetalker_repo", "weights_dir", "wav2vec2_dir", "vocaset_dir", "out"):
        setattr(args, name, getattr(args, name).resolve())
    stage1 = args.weights_dir / "vocaset_stage1.pth.tar"
    stage2 = args.weights_dir / "vocaset_stage2.pth.tar"
    for path in (stage1, stage2, args.wav2vec2_dir / "config.json", args.vocaset_dir / "templates.pkl"):
        if not path.exists():
            raise SystemExit(f"Missing {path}")

    os.chdir(args.codetalker_repo)  # CodeTalker imports its packages relative to the checkout
    sys.path.insert(0, str(args.codetalker_repo))
    import librosa
    import torch
    from transformers import Wav2Vec2Processor
    from base.config import load_cfg_from_cfg_file
    from models import get_model

    safe_torch_load(torch)
    cfg = load_cfg_from_cfg_file("config/vocaset/demo.yaml")
    cfg.vqvae_pretrained_path = str(stage1)
    cfg.wav2vec2model_path = str(args.wav2vec2_dir)
    cfg.device = args.device
    if cfg.train_subjects.split() != TRAIN_SUBJECTS.split():
        raise SystemExit("CodeTalker's training subjects differ from FaceFormer's; check the config.")

    model = get_model(cfg)
    state = torch.load(stage2)["state_dict"]
    # CodeTalker loads stage 2 with strict=False: it omits the VQ autoencoder,
    # which the model's constructor already loaded (strictly) from stage 1.
    result = model.load_state_dict(state, strict=False)
    missing = [k for k in result.missing_keys if not k.startswith("autoencoder.")]
    if missing or result.unexpected_keys:
        raise SystemExit(f"Checkpoint mismatch: missing {missing[:5]}, unexpected {result.unexpected_keys[:5]}")
    print(f"Loaded stage 2 ({len(state)} tensors); {len(result.missing_keys)} autoencoder tensors from stage 1")
    model = model.to(args.device).eval()
    processor = Wav2Vec2Processor.from_pretrained(str(args.wav2vec2_dir))

    with open(args.vocaset_dir / "templates.pkl", "rb") as handle:
        templates = pickle.load(handle, encoding="latin1")
    subjects, conditions = args.subjects.split(), args.conditions.split()
    missing = [s for s in subjects if s not in templates]
    if missing:
        raise SystemExit(f"templates.pkl lacks test subjects {missing}")
    train_list = TRAIN_SUBJECTS.split()
    unknown = [c for c in conditions if c not in train_list]
    if unknown:
        raise SystemExit(f"Unknown conditioning subjects {unknown}; choose from the 8 training subjects.")
    args.out.mkdir(parents=True, exist_ok=True)

    done = 0
    for subject in subjects:
        template = torch.FloatTensor(np.asarray(templates[subject]).reshape(1, -1)).to(args.device)
        for sentence in args.sentences.split():
            wav = args.vocaset_dir / "wav" / f"{subject}_{sentence}.wav"
            if not wav.exists():
                print(f"missing audio: {wav.name}", file=sys.stderr)
                continue
            speech, _ = librosa.load(wav, sr=16000)
            audio = np.squeeze(processor(speech, sampling_rate=16000).input_values)
            audio = torch.FloatTensor(audio.reshape(1, -1)).to(args.device)
            for condition in conditions:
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
