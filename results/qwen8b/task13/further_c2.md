# C2 follow-up: model accuracy where the annotators agree or differ (task 10 human check)

100 test pairs, two annotators. Groups among items both answered same or different. Models at their val cutoffs; accuracy with Wilson 95% intervals. Tiny cells, descriptive only (not planned as a test).

| group | items | same-scene items | qwen_fb | dino_clip_fb | vlm |
|---|---|---|---|---|---|
| agree, both right | 54 | 26 | 49/54 = 0.907 [0.801, 0.960] | 50/54 = 0.926 [0.824, 0.971] | 48/54 = 0.889 [0.778, 0.948] |
| agree, both wrong | 12 | 9 | 1/12 = 0.083 [0.015, 0.354] | 1/12 = 0.083 [0.015, 0.354] | 2/12 = 0.167 [0.047, 0.448] |
| disagree | 9 | 4 | 4/9 = 0.444 [0.189, 0.733] | 5/9 = 0.556 [0.267, 0.811] | 3/9 = 0.333 [0.121, 0.646] |
| not both answered | 25 | 11 | 14/25 = 0.560 [0.371, 0.733] | 15/25 = 0.600 [0.407, 0.766] | 14/25 = 0.560 [0.371, 0.733] |
