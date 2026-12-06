<!-- GENERATED FILE -- do not edit by hand.
     Regenerate with `mia-evals leaderboard --task lmd_neuron_instance_v1`, or verify with `--check`.
     Rows come from ./records/; edit a record, not this table. -->

# lmd_neuron_instance_v1

The artifact/checkpoint/view links below point to locations on the Janelia cluster and will only work on the Janelia network.

**Views:** [neuroglancer views for every row below](https://fileglancer.int.janelia.org/files/dLLjve-fpPGXhnVi/nrs/scicompsoft/orhane/mia-evals/lmd_neuron_instance_v1/views/lmd_neuron_instance_v1.html)

**Test crops:** kasthuri15_ac4 256x640x640 (sub-region); liconn_expid82 768x1152x1152 (sub-region); liconn_mouse_hippocampus 512x512x512 (sub-region); zebrafish_fish2_doublecube1 1920x1920x1920 (sub-region)

| # | model | pretraining | step | links | postprocess | voxel_instance.pq | voxel_instance.voi_merge | voxel_instance.voi_split | voxel_instance.sq | voxel_instance.rq | voxel_instance.adapted_rand_error |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | arm8_8nm_gb16_musam128_r0 | dinov3_vitl16_pretrain_lvd1689m | 200k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/sam_lmd_v1/eval/arm8_8nm_gb16_musam128_r0/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/sam_lmd_v1/runs/sam1__arm8_8nm_gb16_musam128_r0_20260916_223719/checkpoints/step_200000) | identity(min_size=5000) | 0.2786 | 2.0173 | 1.1858 | 0.6867 | 0.3951 | 0.5714 |
| 2 | arm12_8nm_gb16_musam128_sat493m_r0 | dinov3_vitl16_pretrain_sat493m | 200k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/sam_lmd_v1/eval/arm12_8nm_gb16_musam128_sat493m_r0/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/sam_lmd_v1/runs/sam1__arm12_8nm_gb16_musam128_sat493m_r0_20260923_110837/checkpoints/step_200000) | identity(min_size=5000) | 0.2775 | 2.2002 | 1.0969 | 0.6903 | 0.3880 | 0.5500 |
| 3 | arm7_8nm_gb16_musam64_r0 | dinov3_vitl16_pretrain_lvd1689m | 200k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/sam_lmd_v1/eval/arm7_8nm_gb16_musam64_r0/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/sam_lmd_v1/runs/sam1__arm7_8nm_gb16_musam64_r0_20260916_105148/checkpoints/step_200000) | identity(min_size=5000) | 0.2591 | 3.3298 | 0.8670 | 0.6893 | 0.3615 | 0.6418 |
| 4 | 1c_dinov3_simmim_ft_subpixel | lmd_ssl_v1 / 1b_dinov3_simmim_ft_interpolate / step 50k | 50k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v1/eval/neuron_artifacts/arm1/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v1/runs/lmd1__1c_dinov3_simmim_ft_subpixel_20260827_231846/checkpoints/step_50000) | identity(min_size=50000) | 0.2369 | 2.0755 | 1.3125 | 0.7078 | 0.3241 | 0.5426 |
| 5 | 2c_dinov3_lvd_ft_subpixel | lmd_ssl_v1 / 2b_dinov3_lvd_ft_interpolate / step 50k | 50k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v1/eval/arm2_eval/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v1/runs/lmd1__2c_dinov3_lvd_ft_subpixel_20260824_183919/checkpoints/step_50000) | cc_threshold(logit=+0, thr=0.5000) | 0.0031 | 6.7441 | 0.4306 | 0.5048 | 0.0044 | 0.8968 |
|  |  |  | 50k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v1/eval/arm2_eval/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v1/runs/lmd1__2c_dinov3_lvd_ft_subpixel_20260824_183919/checkpoints/step_50000) | cc_threshold(logit=+3, thr=0.6457, min_size=50000) | 0.1420 | 3.7074 | 1.0675 | 0.6507 | 0.2110 | 0.7435 |
|  |  |  | 50k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v1/eval/mws_artifacts/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v1/runs/lmd1__2c_dinov3_lvd_ft_subpixel_20260824_183919/checkpoints/step_50000) | identity(min_size=50000) | **0.2287** | 1.8565 | 1.3023 | 0.7072 | 0.3155 | 0.5380 |
| 6 | arm11_8nm_gb16_musam128_scratch_r0 | none | 200k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/sam_lmd_v1/eval/arm11_8nm_gb16_musam128_scratch_r0/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/sam_lmd_v1/runs/sam1__arm11_8nm_gb16_musam128_scratch_r0_20260923_110902/checkpoints/step_200000) | identity(min_size=5000) | 0.2254 | 3.6099 | 0.8798 | 0.6947 | 0.3129 | 0.6648 |
| 7 | arm6_8nm_gb16_musam_r0 | dinov3_vitl16_pretrain_lvd1689m | 200k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/sam_lmd_v1/eval/arm6_8nm_gb16_musam_r0/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/sam_lmd_v1/runs/sam1__arm6_8nm_gb16_musam_r0_20260915_124216/checkpoints/step_200000) | identity(min_size=5000) | 0.2244 | 3.5374 | 0.9153 | 0.6972 | 0.3111 | 0.6831 |
| 8 | arm4_8nm_gb16_r0 | dinov3_vitl16_pretrain_lvd1689m | 200k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/sam_lmd_v1/eval/arm4_8nm_gb16_r0/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/sam_lmd_v1/runs/sam1__arm4_8nm_gb16_r0_20260913_221637/checkpoints/step_200000) | identity(min_size=5000) | 0.2094 | 3.4492 | 0.9709 | 0.6909 | 0.2945 | 0.6829 |
| 9 | arm5_8nm_gb32_r0 | dinov3_vitl16_pretrain_lvd1689m | 200k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/sam_lmd_v1/eval/arm5_8nm_gb32_r0/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/sam_lmd_v1/runs/sam1__arm5_8nm_gb32_r0_20260913_223406/checkpoints/step_200000) | identity(min_size=5000) | 0.2038 | 3.9397 | 0.7063 | 0.7221 | 0.2775 | 0.6845 |
| 10 | arm9_8nm_gb64_musam32_c128_r0 | dinov3_vitl16_pretrain_lvd1689m | 200k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/sam_lmd_v1/eval/arm9_8nm_gb64_musam32_c128_r0_lattice256/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/sam_lmd_v1/runs/sam1__arm9_8nm_gb64_musam32_c128_r0_20260921_004737/checkpoints/step_200000) | identity(min_size=5000) | 0.2017 | 3.3340 | 0.9779 | 0.6943 | 0.2821 | 0.6261 |
| 11 | arm3_p8_r0 | dinov3_vitl16_pretrain_lvd1689m | 200k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/sam_lmd_v1/eval/arm3_p8_r0/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/sam_lmd_v1/runs/sam1__arm3_p8_r0_20260913_200809/checkpoints/step_200000) | identity(min_size=5000) | 0.1734 | 4.1616 | 0.9427 | 0.7112 | 0.2391 | 0.7769 |

**Runs:**

- **1. arm8_8nm_gb16_musam128_r0**
  - finetuning: sam_lmd_v1 / sam1__arm8_8nm_gb16_musam128_r0_20260916_223719 · promptable_seg · dinov3_vit3d, patch 16, window 256 · 200k steps · seed 0 · started 2026-09-16
  - base model: dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
- **2. arm12_8nm_gb16_musam128_sat493m_r0**
  - finetuning: sam_lmd_v1 / sam1__arm12_8nm_gb16_musam128_sat493m_r0_20260923_110837 · promptable_seg · dinov3_vit3d, patch 16, window 256 · 200k steps · seed 0 · started 2026-09-23
  - base model: dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth
- **3. arm7_8nm_gb16_musam64_r0**
  - finetuning: sam_lmd_v1 / sam1__arm7_8nm_gb16_musam64_r0_20260916_105148 · promptable_seg · dinov3_vit3d, patch 16, window 256 · 200k steps · seed 0 · started 2026-09-16
  - base model: dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
- **4. 1c_dinov3_simmim_ft_subpixel**
  - finetuning: lmd_ssl_v1 / lmd1__1c_dinov3_simmim_ft_subpixel_20260827_231846 · affinity_seg, subpixel decoder · dinov3_vit3d, patch 16, window 256 · 50k steps · seed 0 · started 2026-08-27
  - pretraining: lmd_ssl_v1 / lmd1__1b_dinov3_simmim_ft_interpolate_20260827_192022 / step 50k of 50k · affinity_seg, interpolate decoder · dinov3_vit3d, patch 16, window 256 · seed 0 · started 2026-08-27
  - pretraining: lmd1__1a_dinov3_simmim_pretrain_20260825_122541 / step 100k · started 2026-08-25 · run directory not found; earlier stages unknown
- **5. 2c_dinov3_lvd_ft_subpixel**
  - finetuning: lmd_ssl_v1 / lmd1__2c_dinov3_lvd_ft_subpixel_20260824_183919 · affinity_seg, subpixel decoder · dinov3_vit3d, patch 16, window 256 · 50k steps · seed 0 · started 2026-08-24
  - pretraining: lmd_ssl_v1 / lmd1__2b_dinov3_lvd_ft_interpolate_20260824_143418 / step 50k of 50k · affinity_seg, interpolate decoder · dinov3_vit3d, patch 16, window 256 · seed 0 · started 2026-08-24
  - base model: dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
- **6. arm11_8nm_gb16_musam128_scratch_r0**
  - training: sam_lmd_v1 / sam1__arm11_8nm_gb16_musam128_scratch_r0_20260923_110902 · promptable_seg · dinov3_vit3d, patch 16, window 256 · 200k steps · seed 0 · started 2026-09-23
  - base model: none (trained from scratch)
- **7. arm6_8nm_gb16_musam_r0**
  - finetuning: sam_lmd_v1 / sam1__arm6_8nm_gb16_musam_r0_20260915_124216 · promptable_seg · dinov3_vit3d, patch 16, window 256 · 200k steps · seed 0 · started 2026-09-15
  - base model: dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
- **8. arm4_8nm_gb16_r0**
  - finetuning: sam_lmd_v1 / sam1__arm4_8nm_gb16_r0_20260913_221637 · promptable_seg · dinov3_vit3d, patch 16, window 256 · 200k steps · seed 0 · started 2026-09-13
  - base model: dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
- **9. arm5_8nm_gb32_r0**
  - finetuning: sam_lmd_v1 / sam1__arm5_8nm_gb32_r0_20260913_223406 · promptable_seg · dinov3_vit3d, patch 16, window 256 · 200k steps · seed 0 · started 2026-09-13
  - base model: dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
- **10. arm9_8nm_gb64_musam32_c128_r0**
  - finetuning: sam_lmd_v1 / sam1__arm9_8nm_gb64_musam32_c128_r0_20260921_004737 · promptable_seg · dinov3_vit3d, patch 16, window 128 · 200k steps · seed 0 · started 2026-09-21
  - base model: dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
- **11. arm3_p8_r0**
  - finetuning: sam_lmd_v1 / sam1__arm3_p8_r0_20260913_200809 · promptable_seg · dinov3_vit3d, patch 8, window 256 · 200k steps · seed 0 · started 2026-09-13
  - base model: dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
