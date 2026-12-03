> **Take-home:** an MLP on frozen image features ties a 4B vision-language model (0.75 balanced accuracy); combined, 0.77. Both use the background, not the people, and miss scenes that change place or color.

<!-- sources: results/eval_vlm4b_test.csv (qwen_fb 0.7515, vlm4b 0.7467, ens3_vlm4b 0.7715); results/blackout_b.csv, blackout_q.csv, task11/blackout_b_clipfull.csv; results/eval_vlm4b_test.csv gap and sim slices -->
