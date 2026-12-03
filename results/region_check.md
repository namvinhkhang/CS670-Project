# D3 check: SegFormer region maps against person boxes (test main-pair shots)

36,194 test shots, 120x200 region grid, person group = ADE20K `person`. A shot counts as showing a person when person pixels cover at least 0.005 of the frame. Precision by chance = the overlap randomly placed person pixels would get. MovieNet boxes exist only for some shots and their absence does not mean no person, so that column has no negatives. Structure, nature and objects have no reference: by-eye sheet of 40 random shots (seed 0) in `region_check/sheet.jpg` (left frame, right overlay: person vermilion, structure blue, nature green, objects yellow).

## Readings

- The person group agrees with both box sources well above chance. 0.940 of SegFormer person pixels lie inside a detector box (0.697 if the same pixels were placed at random), 0.855 inside a MovieNet box (chance 0.609). Of the shots with a detector box, 0.971 get person pixels (MovieNet boxes: 0.977). Box coverage is 0.634 and 0.627 because boxes include background around each person, as expected.
- Weak spots: 0.072 of detector boxes are less than 0.1 covered (median box covered 0.682), and 0.288 of the 4,233 shots without a detector box still get person pixels. Without labels these cannot be split into detector misses (score cutoff 0.5) and SegFormer false alarms.
- By-eye check of the 40-frame sheet (one rater, Claude, at sheet resolution; an error = a region of about a tenth of the frame or more in the wrong group): 30 frames clean, 6 with a small or unclear error (2, 20, 25, 27, 29, 40), 4 with a clear error: sky or sea read as structure behind a close-up (12), a sheet over a body read as person (17), a motion-blurred frame split into spurious person and object regions (28), a person blob on a sand or fabric texture (34). Lamps, screens, cars, books and statues land in objects, walls and buildings in structure, trees, grass, rock and sea in nature. Black or very dark backgrounds are read as structure (6, 13, 15), so structure includes empty dark backdrops.
- Reading for D3: the masks are good enough to read the contrasts. Mask errors make a group's mask partly random, which shrinks g minus shift toward 0. With about one frame in ten clearly wrong that can shrink an effect but not erase it, and the person contrast built with the same pipeline is detected (retrained +0.010 AUC). So the near-zero structure, nature and objects contrasts (+0.005, -0.001, -0.001) are unlikely to hide a large effect. This is an argument, not a measurement.

## Person group against boxes

| measure | detector (score >= 0.5) | MovieNet img_1 boxes |
|---|---|---|
| shots with boxes | 31,961 | 14,507 |
| pixel precision | 0.940 | 0.855 |
| precision by chance | 0.697 | 0.609 |
| box coverage | 0.634 | 0.627 |
| shots with person pixels | 0.971 | 0.977 |
| boxes | 96,819 | 24,955 |
| median box covered | 0.682 | 0.638 |
| boxes missed (< 0.1 covered) | 0.072 | 0.042 |
| shots without boxes | 4,233 |  |
| of those with person pixels | 0.288 |  |
