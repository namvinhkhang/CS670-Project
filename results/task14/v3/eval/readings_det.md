## scale
With detector boxes (26,280 test pairs with a person on both shots) wide against close-up is the lowest shot-scale cell for every model as a point estimate: MLP DINOv3 0.737, MLP CLIP 0.671, MLP DINOv3+CLIP 0.739, MLP Qwen 0.736, VLM 0.730, against 0.784, 0.713, 0.785, 0.760 and 0.756 for same-scale pairs.
For MLP Qwen and the VLM it is only 0.001 below close+close (0.737) or medium+close (0.731), so their difficulty is close-ups in general; the contrasts below test this.

## people
Many people on both shots is easier than one person each for every model (3+3 against 1+1: MLP DINOv3 0.790 against 0.757, VLM 0.776 against 0.726), and 2+2 is the highest cell for all five models.
The MovieNet-box cells are small (417 to 3,306 pairs) and agree within their CIs.

## contrast
Paired by movie, wide+close is clearly below every other scale cell for MLP DINOv3 (-0.034 to -0.060) and MLP DINOv3+CLIP (-0.034 to -0.058), every CI below 0, as for the DINO v1 models.
For MLP CLIP, MLP Qwen and the VLM it is clearly below wide+wide, wide+medium and medium+medium only; against medium+close and close+close the CIs include 0.
Different against same scale is clear for MLP DINOv3 (-0.021), MLP CLIP (-0.024) and MLP DINOv3+CLIP (-0.020), not for MLP Qwen (-0.009 [-0.023, +0.004]) or the VLM (-0.012 [-0.025, +0.000]); 3+3 against 1+1 is clearly positive for all five (+0.028 to +0.050).
