# B3: same place tag or same characters, different scene (test, main pairs)

Planned in advance (tasks.md 13 B3). Error rate = false-same rate on negatives, missed-same rate on positives, at each model's val cutoff. Histogram-similarity bins: quintiles of val main pairs (edges 0.230, 0.360, 0.469, 0.586). `shared minus different` is standardized over those bins, 95% CI from 1,000 movie resamples. Place covers 18 test movies for the place models, so compare those rows only with themselves. Caveats: place tags are coarse types (one tag covers different physical places) and exist in 25 test movies; cast ids cover only named people. 18 models x 3 groups x 2 cues are read without multiple-comparison correction.

Coverage (test movies): 25 of 64 have place tags, 50 have boxes; 71845 of 238668 boxes (0.301) carry a named pid.

## Readings

- A shared place type makes different scenes look alike to the DINO, CLIP, DINO+CLIP and Qwen models and the VLM, beyond color. On neighbor negatives in the 25 tagged test movies, the false-same rate inside color bins is higher for shared-tag pairs by +0.152 to +0.235 for the learned DINO, CLIP, DINO+CLIP and Qwen models (Qwen `_fb` +0.228 [+0.186, +0.267], DINO+CLIP `_fb` +0.220 [+0.164, +0.273]) and +0.191 [+0.138, +0.242] for the VLM, against +0.077 [+0.046, +0.111] for DINO cosine. On far negatives the effect is smaller but clear (+0.096 to +0.184 for the same models, VLM +0.118; the place models, on 10 movies, +0.056 to +0.118). The models respond to the kind of place, which is the cue the task wants, and a tag cannot say whether a shared-tag neighbor is the same physical room continuing across a scene boundary.
- Shared characters matter as much, and depend on the feature family. On neighbor negatives with a character in common, CLIP (+0.269 to +0.300) and the VLM (+0.303 [+0.264, +0.346]) say "same" far more often than on pairs with named but different people; DINO about half as much (+0.122 to +0.128 learned, cosine +0.139), Qwen and DINO+CLIP in between (+0.164 to +0.183). On far negatives DINO hardly reacts (+0.025 to +0.039, two of the four CIs include 0) while CLIP (+0.148 to +0.180) and the VLM (+0.148 [+0.114, +0.181]) still do.
- The mirror image on positives: same-scene pairs whose two shots show different named people are missed far more often. Missed-same rate shared minus different: VLM -0.314 [-0.354, -0.276], CLIP -0.253 to -0.292, Qwen -0.178 to -0.191, DINO+CLIP -0.158 to -0.179, DINO MLPs -0.132 to -0.151. A different-cast positive is typically shot and reverse shot of a dialogue: same place, different face. CLIP and the VLM, which respond most to who is in the frame, lose the most there; DINO, which responds least to identity, loses the least.
- The histogram rows stay near 0 in every cell (-0.010 to +0.020) by construction, since the bins are its own score; they only show that the bins remove color.
- Caveats: tags are coarse types and the tag cues cover 25 movies; cast covers only named people (0.301 of boxes in the 50 test movies with boxes carry a pid) and needs boxes on both shots, so 0.63 to 0.69 of pairs are unknown. A shared character also implies that both frames show people, so part of the cast effect can be shot composition. 18 models x 5 cells are read without correction.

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
| hist | 1247 / 1475 | 25 | 0.394 | 0.271 | -0.007 [-0.029, +0.016] |
| vlm | 1247 / 1475 | 25 | 0.397 | 0.167 | +0.191 [+0.138, +0.242] |
| dino | 1247 / 1475 | 25 | 0.413 | 0.196 | +0.172 [+0.130, +0.209] |
| dino_fb | 1247 / 1475 | 25 | 0.388 | 0.161 | +0.184 [+0.137, +0.229] |
| dino_fbc | 1247 / 1475 | 25 | 0.397 | 0.184 | +0.165 [+0.125, +0.200] |
| clip | 1247 / 1475 | 25 | 0.429 | 0.206 | +0.198 [+0.153, +0.237] |
| clip_fb | 1247 / 1475 | 25 | 0.451 | 0.222 | +0.204 [+0.151, +0.252] |
| clip_fbc | 1247 / 1475 | 25 | 0.409 | 0.228 | +0.152 [+0.102, +0.197] |
| dino_clip | 1247 / 1475 | 25 | 0.452 | 0.201 | +0.209 [+0.160, +0.250] |
| dino_clip_fb | 1247 / 1475 | 25 | 0.443 | 0.182 | +0.220 [+0.164, +0.273] |
| dino_clip_fbc | 1247 / 1475 | 25 | 0.420 | 0.169 | +0.210 [+0.160, +0.256] |
| qwen | 1247 / 1475 | 25 | 0.489 | 0.260 | +0.197 [+0.153, +0.243] |
| qwen_fb | 1247 / 1475 | 25 | 0.451 | 0.194 | +0.228 [+0.186, +0.267] |
| qwen_fbc | 1247 / 1475 | 25 | 0.461 | 0.196 | +0.235 [+0.179, +0.294] |
| place | 509 / 410 | 10 | 0.350 | 0.154 | +0.161 [+0.063, +0.262] |
| place_fb | 509 / 410 | 10 | 0.472 | 0.280 | +0.154 [+0.029, +0.253] |
| place_fbc | 509 / 410 | 10 | 0.326 | 0.198 | +0.092 [-0.006, +0.177] |

## place: false same, far

| model | pairs shared / different | movies | error shared | error different | shared minus different, in color bins |
|---|---|---|---|---|---|
| dino_cos | 703 / 2171 | 25 | 0.219 | 0.139 | +0.068 [+0.037, +0.099] |
| hist | 703 / 2171 | 25 | 0.257 | 0.219 | +0.004 [-0.011, +0.019] |
| vlm | 703 / 2171 | 25 | 0.239 | 0.113 | +0.118 [+0.079, +0.161] |
| dino | 703 / 2171 | 25 | 0.302 | 0.154 | +0.135 [+0.091, +0.174] |
| dino_fb | 703 / 2171 | 25 | 0.257 | 0.129 | +0.117 [+0.089, +0.147] |
| dino_fbc | 703 / 2171 | 25 | 0.259 | 0.139 | +0.108 [+0.074, +0.144] |
| clip | 703 / 2171 | 25 | 0.300 | 0.174 | +0.122 [+0.077, +0.163] |
| clip_fb | 703 / 2171 | 25 | 0.314 | 0.175 | +0.133 [+0.088, +0.179] |
| clip_fbc | 703 / 2171 | 25 | 0.275 | 0.172 | +0.096 [+0.050, +0.138] |
| dino_clip | 703 / 2171 | 25 | 0.304 | 0.143 | +0.151 [+0.108, +0.194] |
| dino_clip_fb | 703 / 2171 | 25 | 0.282 | 0.129 | +0.140 [+0.101, +0.184] |
| dino_clip_fbc | 703 / 2171 | 25 | 0.240 | 0.120 | +0.108 [+0.073, +0.145] |
| qwen | 703 / 2171 | 25 | 0.398 | 0.209 | +0.184 [+0.133, +0.242] |
| qwen_fb | 703 / 2171 | 25 | 0.331 | 0.152 | +0.175 [+0.125, +0.233] |
| qwen_fbc | 703 / 2171 | 25 | 0.310 | 0.145 | +0.159 [+0.115, +0.205] |
| place | 333 / 632 | 10 | 0.240 | 0.127 | +0.108 [+0.041, +0.177] |
| place_fb | 333 / 632 | 10 | 0.354 | 0.229 | +0.118 [+0.054, +0.208] |
| place_fbc | 333 / 632 | 10 | 0.210 | 0.147 | +0.056 [+0.002, +0.127] |

## place: missed same

| model | pairs shared / different | movies | error shared | error different | shared minus different, in color bins |
|---|---|---|---|---|---|

## cast: false same, neighbor

| model | pairs shared / different | movies | error shared | error different | shared minus different, in color bins |
|---|---|---|---|---|---|
| dino_cos | 1121 / 1429 | 50 | 0.442 | 0.272 | +0.139 [+0.097, +0.179] |
| hist | 1121 / 1429 | 50 | 0.482 | 0.368 | +0.020 [-0.002, +0.042] |
| vlm | 1121 / 1429 | 50 | 0.531 | 0.194 | +0.303 [+0.264, +0.346] |
| dino | 1121 / 1429 | 50 | 0.442 | 0.281 | +0.122 [+0.079, +0.170] |
| dino_fb | 1121 / 1429 | 50 | 0.416 | 0.247 | +0.128 [+0.088, +0.173] |
| dino_fbc | 1121 / 1429 | 50 | 0.426 | 0.263 | +0.124 [+0.074, +0.176] |
| clip | 1121 / 1429 | 50 | 0.533 | 0.211 | +0.300 [+0.265, +0.338] |
| clip_fb | 1121 / 1429 | 50 | 0.532 | 0.239 | +0.269 [+0.233, +0.310] |
| clip_fbc | 1121 / 1429 | 50 | 0.530 | 0.231 | +0.279 [+0.238, +0.324] |
| dino_clip | 1121 / 1429 | 50 | 0.475 | 0.272 | +0.164 [+0.124, +0.212] |
| dino_clip_fb | 1121 / 1429 | 50 | 0.453 | 0.250 | +0.165 [+0.124, +0.214] |
| dino_clip_fbc | 1121 / 1429 | 50 | 0.450 | 0.236 | +0.179 [+0.133, +0.231] |
| qwen | 1121 / 1429 | 50 | 0.524 | 0.316 | +0.179 [+0.133, +0.225] |
| qwen_fb | 1121 / 1429 | 50 | 0.466 | 0.261 | +0.175 [+0.134, +0.218] |
| qwen_fbc | 1121 / 1429 | 50 | 0.467 | 0.260 | +0.183 [+0.142, +0.234] |
| place | 292 / 350 | 16 | 0.408 | 0.243 | +0.119 [+0.042, +0.191] |
| place_fb | 292 / 350 | 16 | 0.507 | 0.354 | +0.106 [+0.012, +0.181] |
| place_fbc | 292 / 350 | 16 | 0.449 | 0.249 | +0.155 [+0.085, +0.223] |

## cast: false same, far

| model | pairs shared / different | movies | error shared | error different | shared minus different, in color bins |
|---|---|---|---|---|---|
| dino_cos | 1035 / 1719 | 50 | 0.275 | 0.242 | +0.025 [-0.008, +0.057] |
| hist | 1035 / 1719 | 50 | 0.333 | 0.308 | +0.000 [-0.022, +0.021] |
| vlm | 1035 / 1719 | 50 | 0.267 | 0.115 | +0.148 [+0.114, +0.181] |
| dino | 1035 / 1719 | 50 | 0.239 | 0.202 | +0.029 [-0.008, +0.069] |
| dino_fb | 1035 / 1719 | 50 | 0.215 | 0.173 | +0.035 [+0.004, +0.070] |
| dino_fbc | 1035 / 1719 | 50 | 0.215 | 0.170 | +0.039 [+0.007, +0.072] |
| clip | 1035 / 1719 | 50 | 0.347 | 0.163 | +0.180 [+0.143, +0.218] |
| clip_fb | 1035 / 1719 | 50 | 0.338 | 0.186 | +0.148 [+0.110, +0.188] |
| clip_fbc | 1035 / 1719 | 50 | 0.335 | 0.173 | +0.158 [+0.112, +0.201] |
| dino_clip | 1035 / 1719 | 50 | 0.259 | 0.179 | +0.074 [+0.039, +0.110] |
| dino_clip_fb | 1035 / 1719 | 50 | 0.245 | 0.172 | +0.066 [+0.032, +0.104] |
| dino_clip_fbc | 1035 / 1719 | 50 | 0.215 | 0.148 | +0.060 [+0.030, +0.093] |
| qwen | 1035 / 1719 | 50 | 0.327 | 0.225 | +0.099 [+0.057, +0.144] |
| qwen_fb | 1035 / 1719 | 50 | 0.251 | 0.180 | +0.067 [+0.029, +0.106] |
| qwen_fbc | 1035 / 1719 | 50 | 0.244 | 0.169 | +0.072 [+0.032, +0.114] |
| place | 308 / 441 | 16 | 0.214 | 0.170 | +0.037 [-0.030, +0.102] |
| place_fb | 308 / 441 | 16 | 0.286 | 0.265 | +0.011 [-0.061, +0.082] |
| place_fbc | 308 / 441 | 16 | 0.182 | 0.143 | +0.032 [-0.016, +0.083] |

## cast: missed same

| model | pairs shared / different | movies | error shared | error different | shared minus different, in color bins |
|---|---|---|---|---|---|
| dino_cos | 4129 / 2061 | 50 | 0.248 | 0.444 | -0.118 [-0.147, -0.089] |
| hist | 4129 / 2061 | 50 | 0.189 | 0.336 | -0.010 [-0.021, +0.001] |
| vlm | 4129 / 2061 | 50 | 0.108 | 0.482 | -0.314 [-0.354, -0.276] |
| dino | 4129 / 2061 | 50 | 0.178 | 0.382 | -0.132 [-0.159, -0.105] |
| dino_fb | 4129 / 2061 | 50 | 0.173 | 0.385 | -0.136 [-0.167, -0.108] |
| dino_fbc | 4129 / 2061 | 50 | 0.158 | 0.380 | -0.151 [-0.178, -0.124] |
| clip | 4129 / 2061 | 50 | 0.216 | 0.551 | -0.292 [-0.325, -0.253] |
| clip_fb | 4129 / 2061 | 50 | 0.181 | 0.484 | -0.259 [-0.290, -0.226] |
| clip_fbc | 4129 / 2061 | 50 | 0.186 | 0.481 | -0.253 [-0.286, -0.221] |
| dino_clip | 4129 / 2061 | 50 | 0.147 | 0.379 | -0.167 [-0.194, -0.138] |
| dino_clip_fb | 4129 / 2061 | 50 | 0.141 | 0.366 | -0.158 [-0.190, -0.127] |
| dino_clip_fbc | 4129 / 2061 | 50 | 0.141 | 0.387 | -0.179 [-0.209, -0.150] |
| qwen | 4129 / 2061 | 50 | 0.120 | 0.341 | -0.183 [-0.211, -0.153] |
| qwen_fb | 4129 / 2061 | 50 | 0.127 | 0.349 | -0.178 [-0.205, -0.147] |
| qwen_fbc | 4129 / 2061 | 50 | 0.129 | 0.360 | -0.191 [-0.220, -0.159] |
| place | 1132 / 544 | 16 | 0.254 | 0.425 | -0.094 [-0.141, -0.049] |
| place_fb | 1132 / 544 | 16 | 0.170 | 0.298 | -0.067 [-0.112, -0.024] |
| place_fbc | 1132 / 544 | 16 | 0.227 | 0.364 | -0.066 [-0.104, -0.033] |
