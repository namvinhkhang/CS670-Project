## 4 · Background, not people

![](../figures/p4_blackout.png)

- Retrained without people, every model loses less than with the same mask moved (+0.007 to +0.023 AUC).
- Walls, floors and buildings carry more than an equal area (DINOv3).
- People mark the movie (its cast), not the scene.

<!-- sources: results/task14/v3/blackout_v3.md (re_person_minus_person_shift AUC: DINOv3 _fb +0.008, DINOv3+CLIP _fb +0.007); results/blackout_q.md (Qwen _fb +0.011); results/task11.md (clip_full_fb +0.023); results/task14/v3/d3 and report 5.2 (structure minus shift retrained DINOv3 _fb -0.010, DINOv3+CLIP full -0.006); results/task14/v3/task13/further_d2.md (movie AUC person minus shift -0.010 to -0.026 for CLIP, Qwen, DINOv3+CLIP) -->
