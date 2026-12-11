# E0 — corrected ground truth vs. prediction comparison

Regions: FLAME masks (lips 250 vertices, upper_face 827 vertices). Motion reference: subject template. Frame rates: GT 60 fps, prediction 30 fps. 95% intervals: cluster bootstrap over recordings, 2000 draws, seed 0. Skipped files: 8.

## codetalker — 312 predictions, 39 recordings

| Metric | Estimate | 95% interval |
| --- | --- | --- |
| Lips displacement vs. GT (%) | -30.39 | -35.25 to -24.83 |
| Upper-face displacement vs. GT (%) | -56.31 | -59.97 to -51.86 |
| Upper minus lips (pp) | -25.92 | -30.26 to -21.92 |
| Lips motion around own mean vs. GT (%) | -22.19 | -28.90 to -14.41 |
| Upper-face motion around own mean vs. GT (%) | -45.48 | -50.74 to -39.47 |
| Upper minus lips, motion only (pp) | -23.29 | -29.04 to -17.66 |
| LVE (mm) | 5.47 | 5.20 to 5.74 |
| FDD (m², CodeTalker) | 4.40e-07 | 3.32e-07 to 5.48e-07 |
| Mean vertex error (mm) | 0.87 | 0.83 to 0.91 |
| Lip curve correlation | 0.50 | 0.44 to 0.56 |
| Upper-face curve correlation | 0.01 | -0.07 to 0.09 |
