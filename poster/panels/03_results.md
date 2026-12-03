## 3 · Results, 64 test movies

![](../figures/p3_results.png)

- **Training helps:** MLP on DINO 0.737, cosine on DINO 0.673.
- **Ties the VLM:** MLP Qwen-Emb minus VLM 4B +0.005 [−0.002, +0.011]; DINO+CLIP (two ViT-B) ties it too.
- **Different errors:** a val-fitted combiner reaches 0.771, +0.025 [+0.020, +0.029] over the VLM.
- **Search:** a same-scene shot ranks first for 75% of query shots (random 4%).

<!-- sources: results/eval_after_test.csv (dino 0.7365, dino_cos 0.6730); results/eval_vlm4b_test.csv (diff_qwen_fb_minus_vlm4b 0.0048 [-0.0018, 0.0110], diff_dino_clip_fb_minus_vlm4b -0.0005 [-0.0072, 0.0064], diff_ens3_vlm4b_minus_vlm4b 0.0248 [0.0200, 0.0293]); results/retrieval.md (DINO+CLIP _fb hit@1 0.748, random 0.037) -->
