## 1 · The question

Two shots from one movie: **same scene or not?**

![](../figures/p1_task.png)

- Use: film editing and search, grouping photos taken at one place.
- Hard: shot scale changes, and next scenes reuse sets.

### Setup

- MovieNet: 318 movies, split by movie 190 / 64 / 64.
- Pairs: same scene vs. adjacent or distant scene, 1:1.
- 33,268 test pairs; balanced accuracy, AUC, 5 seeds.
- 95% CIs by resampling movies; nothing tuned on test.

<!-- sources: report Table 1 (train 190, val 64, test 64 movies; test 33,268 pairs); data/pairs.csv; CLAUDE.md experiment rules -->
