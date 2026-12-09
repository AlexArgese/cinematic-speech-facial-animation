"""File-name conventions shared by FaceFormer, CodeTalker and the KAIST benchmark.

Ground truth:  ``<subject>_<sentence>.npy``, e.g. ``FaceTalk_170731_00024_TA_sentence21.npy``
Prediction:    ``<subject>_<sentence>_condition_<training subject>.npy``
"""
from dataclasses import dataclass
from pathlib import Path
import re

_SUBJECT = r"FaceTalk_\d{6}_\d{5}_TA"
_GT = re.compile(rf"^(?P<subject>{_SUBJECT})_(?P<sentence>sentence\d{{2}})$")
_PRED = re.compile(
    rf"^(?P<subject>{_SUBJECT})_(?P<sentence>sentence\d{{2}})_condition_(?P<condition>{_SUBJECT})$"
)


@dataclass(frozen=True)
class SequenceId:
    subject: str
    sentence: str
    condition: str | None = None

    @property
    def gt_stem(self) -> str:
        return f"{self.subject}_{self.sentence}"

    @property
    def cluster(self) -> str:
        """Bootstrap cluster: predictions of one recording are not independent."""
        return self.gt_stem


def parse_prediction(path: str | Path) -> SequenceId:
    stem = Path(path).stem
    match = _PRED.match(stem)
    if not match:
        raise ValueError(f"Not a prediction file name: {stem!r}")
    return SequenceId(**match.groupdict())


def parse_ground_truth(path: str | Path) -> SequenceId:
    stem = Path(path).stem
    match = _GT.match(stem)
    if not match:
        raise ValueError(f"Not a ground-truth file name: {stem!r}")
    return SequenceId(**match.groupdict())
