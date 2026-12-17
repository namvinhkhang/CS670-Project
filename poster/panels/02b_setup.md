## 3 · Experimental setup

- MovieNet, 318 movies, split by movie: 190 train, 64 validation, 64 test.
- Same-scene and different-scene pairs: 33,268 test pairs.
- AUC and balanced accuracy score how well pairs are separated.
- 5 seeds; 95% CIs from resampling movies; nothing tuned on test.

<!-- sources: report Table 1 (train 190, val 64, test 64 movies; test 33,268 pairs); report Section 4 metrics (5 seeds, movie resampling, no tuning on test); results/baselines.csv (random, cosine, histogram); scripts/models/vlm_baseline.py -->
