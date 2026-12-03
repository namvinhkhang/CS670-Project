# C2 follow-up: model accuracy where the annotators agree or differ (task 10 human check)

100 test pairs, two annotators. Groups among items both answered same or different. Models at their val cutoffs; accuracy with Wilson 95% intervals. Tiny cells, descriptive only (not planned as a test).

| group | items | same-scene items | qwen_fb | dino_clip_fb | vlm | vlm4b |
|---|---|---|---|---|---|---|
| agree, both right | 54 | 26 | 50/54 = 0.926 [0.824, 0.971] | 48/54 = 0.889 [0.778, 0.948] | 48/54 = 0.889 [0.778, 0.948] | 46/54 = 0.852 [0.734, 0.923] |
| agree, both wrong | 12 | 9 | 2/12 = 0.167 [0.047, 0.448] | 2/12 = 0.167 [0.047, 0.448] | 2/12 = 0.167 [0.047, 0.448] | 3/12 = 0.250 [0.089, 0.532] |
| disagree | 9 | 4 | 5/9 = 0.556 [0.267, 0.811] | 6/9 = 0.667 [0.354, 0.879] | 3/9 = 0.333 [0.121, 0.646] | 6/9 = 0.667 [0.354, 0.879] |
| not both answered | 25 | 11 | 14/25 = 0.560 [0.371, 0.733] | 15/25 = 0.600 [0.407, 0.766] | 14/25 = 0.560 [0.371, 0.733] | 13/25 = 0.520 [0.335, 0.700] |
