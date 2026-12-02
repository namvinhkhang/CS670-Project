## headline
Blacking out detected people costs a model that never saw altered frames 0.089 to 0.126 balanced accuracy (`pre_person`, e.g. DINO+CLIP fallback -0.126 [-0.134, -0.118]), and a retrained model 0.035 to 0.055 (`re_person`, DINO+CLIP fallback -0.041 [-0.047, -0.034], CLIP fallback -0.055 [-0.062, -0.048]).
The control costs almost the same: `pre_random` -0.086 to -0.125, `re_random` -0.034 to -0.063. Retraining recovers about half or more of the pretrained person drop in every row (51% to 67%), so much of that drop is the model meeting black boxes it never saw, not missing information.
The blackout is heavy: on shots with a detected person it removes a mean 55.9% of the frame (see the area line above), which limits what any row can say about people alone.

## headline_auc
Same picture in ROC-AUC, so the drop is not only a shifted cutoff: DINO fallback `pre_person` -0.125 [-0.134, -0.116] against `pre_random` -0.116 [-0.123, -0.108], and after retraining -0.041 [-0.047, -0.036] against -0.039 [-0.043, -0.035].
Applying the ORIGINAL model's cutoff to altered frames is worse still (`drop_bal_origcut` in `results/blackout.csv`, DINO+CLIP fallback `pre_person` -0.174 [-0.185, -0.161] against -0.126 with its own val cutoff), so part of the pretrained loss is a shifted score scale.

## specific
Person minus random is small everywhere. Pretrained DINO and DINO+CLIP are 0.003 to 0.009 AUC worse on people (DINO fallback -0.009 [-0.013, -0.006], DINO+CLIP fallback -0.005 [-0.008, -0.002]), but the random control covers less area (mean 51.0% against 55.9%), which can account for a gap of that size.
After retraining, DINO and DINO+CLIP show no difference (-0.001 to -0.002, every CI includes 0). CLIP goes the other way: blacking out people hurts less than random boxes (+0.013 [+0.007, +0.019] plain and fallback). That CLIP result is not explained here; it is not the center crop, since inside CLIP's crop the random boxes black out about as much as the people (67.6% against 68.3%, `results/clip_crop_area.csv`).
So at this coverage there is no measurable person-specific cost for DINO-based features: removing people is about as harmful as removing the same amount of picture anywhere.

## subsets_one
The drop follows how many frames were altered. DINO plain `pre_person` AUC: -0.114 [-0.123, -0.105] when both shots were altered, -0.045 [-0.055, -0.034] when exactly one was.
Person against random differs by at most 0.014 AUC for pretrained models in both subsets (DINO fallback with one altered frame: `pre_person` -0.051 [-0.062, -0.040] against `pre_random` -0.038 [-0.047, -0.029]) and by at most 0.019 for retrained ones (the CLIP rows with both frames altered), the same story as on all pairs.

## sanity
On pairs with no altered frame the pretrained scores are unchanged (the script asserts a maximum score difference below 0.001, the AUC change is 0.0000), which confirms the masking touches only the shots it should and that the scoring path is the same for all conditions.
