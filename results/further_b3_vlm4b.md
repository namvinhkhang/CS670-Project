# B3: same place tag or same characters, different scene (test, main pairs)

Planned in advance (tasks.md 13 B3). Error rate = false-same rate on negatives, missed-same rate on positives, at each model's val cutoff. Histogram-similarity bins: quintiles of val main pairs (edges 0.230, 0.360, 0.469, 0.586). `shared minus different` is standardized over those bins, 95% CI from 1,000 movie resamples. Place covers 18 test movies for the place models, so compare those rows only with themselves. Caveats: place tags are coarse types (one tag covers different physical places) and exist in 25 test movies; cast ids cover only named people. 18 models x 3 groups x 2 cues are read without multiple-comparison correction.

Coverage (test movies): 25 of 64 have place tags, 50 have boxes; 71845 of 238668 boxes (0.301) carry a named pid.

## Pair counts

| cue, group | shared | different | unknown |
|---|---|---|---|
| cast, false same, far | 1035 | 1719 | 5572 |
| cast, false same, neighbor | 1121 | 1429 | 5758 |
| cast, missed same | 4129 | 2061 | 10444 |
| place, false same, far | 703 | 2171 | 5452 |
| place, false same, neighbor | 1247 | 1475 | 5586 |
| place, missed same | 5936 | 0 | 10698 |

## place: false same, neighbor

| model | pairs shared / different | movies | error shared | error different | shared minus different, in color bins |
|---|---|---|---|---|---|
| dino_cos | 1247 / 1475 | 25 | 0.281 | 0.164 | +0.077 [+0.046, +0.111] |
| vlm | 1247 / 1475 | 25 | 0.397 | 0.167 | +0.191 [+0.138, +0.242] |
| vlm4b | 1247 / 1475 | 25 | 0.357 | 0.131 | +0.189 [+0.145, +0.227] |

## place: false same, far

| model | pairs shared / different | movies | error shared | error different | shared minus different, in color bins |
|---|---|---|---|---|---|
| dino_cos | 703 / 2171 | 25 | 0.219 | 0.139 | +0.068 [+0.037, +0.099] |
| vlm | 703 / 2171 | 25 | 0.239 | 0.113 | +0.118 [+0.079, +0.161] |
| vlm4b | 703 / 2171 | 25 | 0.198 | 0.093 | +0.100 [+0.063, +0.138] |

## place: missed same

| model | pairs shared / different | movies | error shared | error different | shared minus different, in color bins |
|---|---|---|---|---|---|

## cast: false same, neighbor

| model | pairs shared / different | movies | error shared | error different | shared minus different, in color bins |
|---|---|---|---|---|---|
| dino_cos | 1121 / 1429 | 50 | 0.442 | 0.272 | +0.139 [+0.097, +0.179] |
| vlm | 1121 / 1429 | 50 | 0.531 | 0.194 | +0.303 [+0.264, +0.346] |
| vlm4b | 1121 / 1429 | 50 | 0.438 | 0.188 | +0.217 [+0.179, +0.264] |

## cast: false same, far

| model | pairs shared / different | movies | error shared | error different | shared minus different, in color bins |
|---|---|---|---|---|---|
| dino_cos | 1035 / 1719 | 50 | 0.275 | 0.242 | +0.025 [-0.008, +0.057] |
| vlm | 1035 / 1719 | 50 | 0.267 | 0.115 | +0.148 [+0.114, +0.181] |
| vlm4b | 1035 / 1719 | 50 | 0.203 | 0.104 | +0.096 [+0.063, +0.131] |

## cast: missed same

| model | pairs shared / different | movies | error shared | error different | shared minus different, in color bins |
|---|---|---|---|---|---|
| dino_cos | 4129 / 2061 | 50 | 0.248 | 0.444 | -0.118 [-0.147, -0.089] |
| vlm | 4129 / 2061 | 50 | 0.108 | 0.482 | -0.314 [-0.354, -0.276] |
| vlm4b | 4129 / 2061 | 50 | 0.117 | 0.474 | -0.303 [-0.335, -0.271] |
