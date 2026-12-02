# Near-identical wrong top-1 among retrieval failures (`mlp_dino_clip_fb`)

1612 hit@1 failures (239 with the wrong top-1 in an adjacent scene, 1373 in a far scene). Share whose wrong top-1 has HSV histogram intersection with the anchor at or above the cutoff. `random far shot` = one random far-scene shot of the same movie per anchor (seed 0), the reference for how often a typical different-scene shot reaches the cutoff. Median similarity: wrong top-1 0.506, random far shot 0.275.

| cutoff | wrong top-1, all failures | wrong top-1 in adjacent scene | wrong top-1 in far scene | random far shot |
|---|---|---|---|---|
| 0.60 | 0.308 | 0.456 | 0.282 | 0.039 |
| 0.65 | 0.224 | 0.356 | 0.201 | 0.017 |
| 0.70 | 0.151 | 0.280 | 0.128 | 0.006 |
| 0.75 | 0.096 | 0.205 | 0.076 | 0.003 |
| 0.80 | 0.063 | 0.146 | 0.049 | 0.001 |
| 0.85 | 0.035 | 0.092 | 0.025 | 0.001 |
| 0.90 | 0.016 | 0.033 | 0.012 | 0.000 |
| 0.95 | 0.007 | 0.017 | 0.005 | 0.000 |

Color only: this is a floor on label noise (frames of one moment), not an estimate, and it cannot see same-scene frames that differ in color.
