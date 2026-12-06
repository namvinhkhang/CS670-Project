# A3: movie, scene and shot shares of feature variance (all cached shots)

Planned in advance (tasks.md 13 A3). Shares of the total sum of squares (summed over dimensions). `scene, chance` = the scene share after shuffling scene labels inside each movie (seed 0): with few cached shots per scene, part of the scene share is shot noise, so `scene minus chance` is the scene structure. `clip_full` = CLIP on the full frame (task 11).

## Readings

- Here `dino` is DINOv3 (the task 13 A3 table run on the DINOv3 shadow root) and `qwen8b` is the Qwen3-VL-Embedding-8B (4096-d, int8 g32 features); the other rows are the same files as in the 2B and DINOv3 runs.
- The 8B's movie share is modest, 0.113 of the variance (unit length, raw 0.113), between DINOv3 (0.078) and CLIP (0.177) or CLIP on the full frame (0.187), and below the 2B (0.163, `results/task14/v3/task13/further_a3.md`). Scene structure above chance is 0.196 for the 8B (raw 0.195), the same as DINOv3 (0.191) and above CLIP (0.156) and CLIP full frame (0.173); place is highest at 0.207 (98 movies only). The shot-to-shot residual is 0.520, between DINOv3 (0.553) and CLIP (0.507).
- So the 8B is not a more movie-specific feature than the 2B: its movie share fell by 0.050 while the scene share above chance rose from 0.188 (2B) to 0.196. That fits its centering result (task 16: `_fbc` minus `_fb` +0.007 [+0.004, +0.010], other-movie -0.033 [-0.042, -0.024], `results/qwen8b/t16/eval_center_test.csv`), a small gain with the usual other-movie cost; the shares themselves do not predict the gain across families (see the 2B reading in `results/further_a3.md`).
- Caveat as before: shares are of the summed variance over all dimensions, and the chance column corrects the scene share only for sampling noise, not for unequal numbers of cached shots per scene.

## Shares by family

| family, features | movies | shots | movie | scene within movie | scene, chance | scene minus chance | shot (residual) |
|---|---|---|---|---|---|---|---|
| dino, raw | 318 | 183305 | 0.078 | 0.371 | 0.178 | 0.193 | 0.551 |
| dino, unit length | 318 | 183305 | 0.078 | 0.369 | 0.178 | 0.191 | 0.553 |
| clip, raw | 318 | 183305 | 0.176 | 0.315 | 0.159 | 0.156 | 0.509 |
| clip, unit length | 318 | 183305 | 0.177 | 0.315 | 0.159 | 0.156 | 0.507 |
| clip_full, raw | 318 | 183305 | 0.187 | 0.329 | 0.157 | 0.172 | 0.484 |
| clip_full, unit length | 318 | 183305 | 0.187 | 0.330 | 0.157 | 0.173 | 0.483 |
| qwen8b, raw | 318 | 183305 | 0.113 | 0.366 | 0.171 | 0.195 | 0.520 |
| qwen8b, unit length | 318 | 183305 | 0.113 | 0.367 | 0.171 | 0.196 | 0.520 |
| place, raw | 98 | 50895 | 0.088 | 0.370 | 0.165 | 0.206 | 0.542 |
| place, unit length | 98 | 50895 | 0.089 | 0.371 | 0.164 | 0.207 | 0.539 |
