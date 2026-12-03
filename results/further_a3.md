# A3: movie, scene and shot shares of feature variance (all cached shots)

Planned in advance (tasks.md 13 A3). Shares of the total sum of squares (summed over dimensions). `scene, chance` = the scene share after shuffling scene labels inside each movie (seed 0): with few cached shots per scene, part of the scene share is shot noise, so `scene minus chance` is the scene structure. `clip_full` = CLIP on the full frame (task 11).

## Readings

- The movie share is modest, not dominant: 0.073 of the variance for DINO, 0.089 for place, 0.163 to 0.187 for CLIP, CLIP full frame and Qwen (unit-length features; raw features give the same shares to 0.002). About half or more is shot-to-shot variation inside a scene (0.483 to 0.579), and scene structure above chance is 0.156 to 0.207 (DINO 0.170, CLIP 0.156, CLIP full frame 0.173, Qwen 0.188, place 0.207).
- So "overfit to movie style" is not explained by a large movie component. DINO has the smallest movie share (0.073) and its MLP still memorizes the train movies (train AUC 0.91 to 1.00 by epoch 20, task 6); the overfit is to the 190 train movies' particular scenes and shots, which the learning curve (task 11: still rising with more movies) agrees with.
- The movie share does not predict which family gains from centering: Qwen has a high movie share (0.163) and no centering gain (+0.002, `eval_centering.md`), place a low one (0.089) and the largest gain (+0.016). It does follow the other-movie cost of centering: CLIP has the highest movie share of the families in the centering table (0.177) and loses the most other-movie accuracy (-0.052), DINO the lowest share (0.073) and the smallest loss (-0.027). The movie component is what tells movies apart, not what tells scenes apart inside a movie.
- CLIP's movie share barely changes with the full frame (0.177 cropped, 0.187 full), so the crop is not why CLIP carries more movie-level variance than DINO.
- Caveat: shares are of the summed variance over all dimensions, so a few high-variance dimensions weigh most; the chance column corrects the scene share only for sampling noise, not for the unequal number of cached shots per scene.

## Shares by family

| family, features | movies | shots | movie | scene within movie | scene, chance | scene minus chance | shot (residual) |
|---|---|---|---|---|---|---|---|
| dino, raw | 318 | 183305 | 0.073 | 0.349 | 0.178 | 0.170 | 0.578 |
| dino, unit length | 318 | 183305 | 0.073 | 0.348 | 0.178 | 0.170 | 0.579 |
| clip, raw | 318 | 183305 | 0.176 | 0.315 | 0.159 | 0.156 | 0.509 |
| clip, unit length | 318 | 183305 | 0.177 | 0.315 | 0.159 | 0.156 | 0.507 |
| clip_full, raw | 318 | 183305 | 0.187 | 0.329 | 0.157 | 0.172 | 0.484 |
| clip_full, unit length | 318 | 183305 | 0.187 | 0.330 | 0.157 | 0.173 | 0.483 |
| qwen, raw | 318 | 183305 | 0.164 | 0.349 | 0.161 | 0.188 | 0.487 |
| qwen, unit length | 318 | 183305 | 0.163 | 0.349 | 0.161 | 0.188 | 0.487 |
| place, raw | 98 | 50895 | 0.088 | 0.370 | 0.165 | 0.206 | 0.542 |
| place, unit length | 98 | 50895 | 0.089 | 0.371 | 0.164 | 0.207 | 0.539 |
