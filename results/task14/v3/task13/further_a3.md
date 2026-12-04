# A3: movie, scene and shot shares of feature variance (all cached shots)

Planned in advance (tasks.md 13 A3). Shares of the total sum of squares (summed over dimensions). `scene, chance` = the scene share after shuffling scene labels inside each movie (seed 0): with few cached shots per scene, part of the scene share is shot noise, so `scene minus chance` is the scene structure. `clip_full` = CLIP on the full frame (task 11).

## Shares by family

| family, features | movies | shots | movie | scene within movie | scene, chance | scene minus chance | shot (residual) |
|---|---|---|---|---|---|---|---|
| dino, raw | 318 | 183305 | 0.078 | 0.371 | 0.178 | 0.193 | 0.551 |
| dino, unit length | 318 | 183305 | 0.078 | 0.369 | 0.178 | 0.191 | 0.553 |
| clip, raw | 318 | 183305 | 0.176 | 0.315 | 0.159 | 0.156 | 0.509 |
| clip, unit length | 318 | 183305 | 0.177 | 0.315 | 0.159 | 0.156 | 0.507 |
| clip_full, raw | 318 | 183305 | 0.187 | 0.329 | 0.157 | 0.172 | 0.484 |
| clip_full, unit length | 318 | 183305 | 0.187 | 0.330 | 0.157 | 0.173 | 0.483 |
| qwen, raw | 318 | 183305 | 0.164 | 0.349 | 0.161 | 0.188 | 0.487 |
| qwen, unit length | 318 | 183305 | 0.163 | 0.349 | 0.161 | 0.188 | 0.487 |
| place, raw | 98 | 50895 | 0.088 | 0.370 | 0.165 | 0.206 | 0.542 |
| place, unit length | 98 | 50895 | 0.089 | 0.371 | 0.164 | 0.207 | 0.539 |
