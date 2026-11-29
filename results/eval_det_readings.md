## scale
With detector boxes the shot-scale subset is 26,280 pairs (MovieNet boxes: 9,151) and the half-widths drop from about ±0.017 to ±0.011. Wide+close is now the lowest cell for every model: DINO 0.702 (same-scale `same` 0.759), CLIP 0.671 (0.713), DINO+CLIP 0.722 (0.766), Qwen 0.736 (0.760), VLM 0.730 (0.756).
This corrects the earlier reading that wide against close-up hurts only DINO-style features: Qwen and the VLM also fall about 0.04 below their wide+wide cells (0.774, 0.772), the MovieNet cells (1,685 pairs, ±0.023 to ±0.028) were too noisy to show it. The `same` against `diff` gap is still larger for DINO (0.759 to 0.731) than for Qwen (0.760 to 0.751) and the VLM (0.756 to 0.744, inside the noise).
Detector boxes include background people, so "close" here means a large person box among possibly several, not a MovieNet cast member only.

## contrast
Paired by movie, wide+close is clearly below wide+wide (-0.040 DINO, -0.066 CLIP, -0.043 DINO+CLIP, -0.039 Qwen, -0.042 VLM), wide+medium and medium+medium for all five models (every CI excludes 0). Against medium+close and close+close only the DINO-based models are clearly lower (DINO -0.035 and -0.052, DINO+CLIP -0.021 and -0.032); CLIP, Qwen and the VLM are inside the noise there.
So "wide+close is the lowest cell" holds as a point estimate for every model, but it is established against every other cell only for DINO and DINO+CLIP. Different against same scale is clear for DINO, CLIP and DINO+CLIP (-0.024 to -0.028) and not for Qwen (-0.009 [-0.023, +0.004]) or the VLM (-0.012 [-0.025, +0.000]).
People: 3+3 is clearly easier than 1+1 for CLIP, DINO+CLIP, Qwen and the VLM (+0.032 to +0.050), not for DINO (+0.019 [-0.002, +0.042]); 1+3 is below 3+3 for all five models (-0.034 to -0.047), but below 1+1 only for DINO (-0.028 [-0.043, -0.012]). 45 contrasts are screened without correction, so one or two stray exclusions of 0 are expected by chance.

## people
Pairs with many people in both shots are easiest for Qwen and the VLM: 3+3 0.775 and 0.776 against 1+1 0.730 and 0.726 (cells of 4,308 and 4,858 pairs, half-widths about ±0.02), which the MovieNet cells (417 pairs for 3+3) could not show. This replaces the earlier "no consistent trend".
One person against a crowd is the weak cell: 1+3 is 0.710 for DINO against 1+1 0.738 and 3+3 0.757. The paired contrasts below show 1+3 is below 3+3 for every model, but below 1+1 only for DINO (CLIP is flat between 1+1, 1+2 and 1+3 at 0.678 to 0.681, DINO+CLIP is 0.733 at 1+3 against 0.735 at 1+1).
The counts include background people, so this partly measures crowd scenes against empty ones, not only who is in front.
