# Data audit

Scene-labeled movies in the 1,100 list: 318 of 1100 (expected 318). Dark threshold: mean gray < 12.0 on a 32x18 resize. Caps: 4 pairs per scene, 300 groups per movie.

| split | labeled | frames on disk | usable | with boxes | scenes | scenes 2+ shots (after dark drop) | positives, all possible | positives, capped |
|---|---|---|---|---|---|---|---|---|
| train | 190 | 190 | 190 | 146 | 25170 | 17648 | 7084711 | 48979 |
| val | 64 | 64 | 64 | 51 | 8954 | 6137 | 2465043 | 16726 |
| test | 64 | 64 | 64 | 50 | 8157 | 6003 | 2734752 | 16634 |
| all | 318 | 318 | 318 | 247 | 42281 | 29788 | 12284506 | 82339 |

## Scenes and shots

- Scenes per movie: median 116.5, mean 133.0, min 26, max 537; 42281 scenes in total.
- Shots per scene (annotated, all movies pooled): median 4, mean 11.92, max 783.
- Single-shot scenes: 12050 (28.5%). Scenes with 2+ shots: 30231 (71.5%).
- After dropping near-black shots, scenes with 2+ shots: 29788.

## Keyframes and near-black frames

- Movies with a keyframe folder: 318 of 318.
- Scene shots with a middle keyframe on disk: 503840 of 503840.
- Near-black middle keyframes: 19014 (3.77% of shots on disk); movies whose shot 0 is near black: 148.
- Movies with a scene of 2+ shots before the dark drop: 318; usable after it: 318.

## Boxes and tags

- Movies with character boxes: 247 (expected 247).
- Movies with any non-null `place_tag`: 111; scenes with one: 13700 of 42281.
- Movies with any non-null `action_tag`: 111; scenes with one: 10062.

Unusable movies (0): none.
