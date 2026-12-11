# E0 with CodeTalker on the VOCASET test set

Run on 10 December 2026. Raw outputs: [`e0_codetalker_outputs/`](e0_codetalker_outputs/)
(`per_sequence.csv`, `summary.csv`, `skipped.csv`, `run_info.json` with input hashes).

## Setup

- **Model:** CodeTalker, official VOCASET weights (stage 1 and stage 2, SHA-256 in
  [phase1.md](phase1.md)), run on CPU with `scripts/run_codetalker_vocaset.py`.
- **Data:** VOCASET test subjects `FaceTalk_170809_00138_TA` and
  `FaceTalk_170731_00024_TA`, sentences 21–40, each conditioned on all 8 training
  subjects. VOCASET has no meshes for `00138` sentence 32, so **312 predictions from
  39 recordings** are evaluated; the 8 predictions without ground truth are in
  `skipped.csv`.
- **Timing:** ground truth at 60 fps interpolated at the 30 fps prediction times.
  Predictions are 1–2 frames shorter than the ground truth, which matches the audio.
- **Regions:** FLAME masks. Lips: 250 vertices (the mask lists 254 entries, 4 of
  them duplicated). Upper face: `forehead` ∪ `eye_region` without the eyeballs,
  827 vertices.
- **Motion reference:** each subject's template. Intervals: 95%, cluster bootstrap
  over the 39 recordings, 2000 draws, seed 0.
- **Check:** the preprocessed ground truth of `00024` sentence 21 is byte-identical
  to the KAIST benchmark example used in the earlier notebook.

## Results

| Metric | Estimate | 95% interval |
| --- | --- | --- |
| Lips displacement from template vs. GT | −30.4% | −35.3 to −24.8 |
| Upper-face displacement from template vs. GT | −56.3% | −60.0 to −51.9 |
| Upper minus lips | −25.9 pp | −30.3 to −21.9 |
| Lips motion around own mean vs. GT | −22.2% | −28.9 to −14.4 |
| Upper-face motion around own mean vs. GT | −45.5% | −50.7 to −39.5 |
| Upper minus lips, motion only | −23.3 pp | −29.0 to −17.7 |
| LVE (max lip error per frame) | 5.47 mm | 5.20 to 5.74 |
| FDD (CodeTalker definition) | 4.40 × 10⁻⁷ m² | 3.32 to 5.48 × 10⁻⁷ |
| Mean vertex error | 0.87 mm | 0.83 to 0.91 |
| Correlation of lip motion curves | 0.50 | 0.44 to 0.56 |
| Correlation of upper-face motion curves | 0.01 | −0.07 to 0.09 |

LVE in CodeTalker's squared units is 3.48 × 10⁻⁵ m². The CodeTalker paper reports
LVE and FDD only on BIWI, so there is no published VOCASET value to compare with.

**Consistency.** The upper face is attenuated more than the lips in 38 of 39
recordings, for both test subjects and under all 8 conditioning subjects:

| Subset | Lips | Upper face |
| --- | --- | --- |
| `FaceTalk_170731_00024_TA` (160 predictions) | −13.4% | −45.0% |
| `FaceTalk_170809_00138_TA` (152 predictions) | −42.8% | −64.3% |
| Conditioning subjects, range | −23.0% to −40.2% | −51.2% to −63.0% |

## Two measurement corrections made during the run

1. **Duration check.** Two recordings were first rejected although their gap was
   exactly two frames, the documented limit: in binary floating point
   238/60 − 117/30 is slightly larger than 2/30. Five other recordings with the same
   gap had passed. The comparison now has a 10⁻⁹ s margin and a test for this case.
2. **Static offset.** In the ground truth, the upper face differs from the template
   by 0.57 mm on average even without moving, while its motion around its own mean
   is 0.36 mm. Displacement from the template therefore mixes registration offset
   with motion. The motion-only rows above remove that offset; they are the better
   measure of suppression, and they keep the same conclusion with smaller numbers.

## What this supports, and what it does not

- **Gate of phase 1, for CodeTalker:** passed. The interval of "upper minus lips"
  excludes zero with both definitions, so motion suppression stays a central
  measure.
- **Same pattern as the single FaceFormer sequence** (lips −30%, upper face −63%
  with the notebook's geometric regions), now on a different model, the whole test
  set and anatomical regions. The magnitudes are not directly comparable: regions,
  reference and model differ.
- **One model.** FaceFormer's official weights are unavailable (link returns 404)
  and UniTalker has not been run. The claim is about CodeTalker only.
- **Two speakers.** Intervals resample recordings, not speakers. The two speakers
  differ a lot (lips −13% vs. −43%), so nothing here generalises across speakers.
- **What is missing is not identified.** The predicted upper-face motion is
  uncorrelated in time with the real one (r ≈ 0.01). Some of the real motion is
  blinks, brow movements and registration noise that no model could predict from
  audio. E0 shows that CodeTalker produces about half the upper-face motion of the
  speaker; it does not show that the missing part is expressive. Separating the two
  is the job of the later experiments (emotional speech, Affect Transfer Ratio).
- **Region choice.** The upper-face definition is ours; it has not been checked
  against the regions used in published VOCASET FDD numbers.
