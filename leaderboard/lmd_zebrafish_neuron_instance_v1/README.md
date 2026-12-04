<!-- GENERATED FILE -- do not edit by hand.
     Regenerate with `mia-evals leaderboard --task lmd_zebrafish_neuron_instance_v1`, or verify with `--check`.
     Rows come from ./records/; edit a record, not this table. -->

# lmd_zebrafish_neuron_instance_v1

The artifact/checkpoint/view links below point to locations on the Janelia cluster and will only work on the Janelia network.

**Views:** [neuroglancer views for every row below](https://fileglancer.int.janelia.org/files/dLLjve-fpPGXhnVi/nrs/scicompsoft/orhane/mia-evals/lmd_zebrafish_neuron_instance_v1/views/lmd_zebrafish_neuron_instance_v1.html)

**Test crops:** zebrafish_fish2_doublecube1 1920x1920x1920 (sub-region)

| # | model | pretraining | step | links | voxel_instance.pq (higher is better) | postprocess | voxel_instance.voi_merge | voxel_instance.voi_split | voxel_instance.sq | voxel_instance.rq | voxel_instance.adapted_rand_error |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1c_dinov3_simmim_ft_subpixel | lmd_ssl_v1 / 1b_dinov3_simmim_ft_interpolate, step 50k | 50k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v1/eval/zebrafish_artifacts/arm1/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v1/runs/lmd1__1c_dinov3_simmim_ft_subpixel_20260827_231846/checkpoints/step_50000) | 0.0876 | identity(min_size=50000) | 3.6554 | 2.0653 | 0.7173 | 0.1221 | 0.9370 |
| 2 | 2c_dinov3_lvd_ft_subpixel | lmd_ssl_v1 / 2b_dinov3_lvd_ft_interpolate, step 50k | 50k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v1/eval/zebrafish_artifacts/arm2/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v1/runs/lmd1__2c_dinov3_lvd_ft_subpixel_20260824_183919/checkpoints/step_50000) | 0.0862 | identity(min_size=50000) | 3.1383 | 2.0274 | 0.6978 | 0.1236 | 0.9317 |
| 3 | 3c_muvit_mae_ft_subpixel | lmd_ssl_v1 / 3b_muvit_mae_ft_interpolate, step 50k | 50k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v1/eval/zebrafish_artifacts/arm3/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v1/runs/lmd1__3c_muvit_mae_ft_subpixel_20260905_074206/checkpoints/step_50000) | 0.0719 | identity(min_size=50000) | 4.6463 | 2.2950 | 0.7400 | 0.0972 | 0.9593 |

**Runs:**

- **1. 1c_dinov3_simmim_ft_subpixel**
  - lmd_ssl_v1 / lmd1__1c_dinov3_simmim_ft_subpixel_20260827_231846: affinity_seg, subpixel decoder · dinov3_vit3d, patch 16, window 256 · 50k steps · seed 0
  - from step 50k of lmd_ssl_v1 / lmd1__1b_dinov3_simmim_ft_interpolate_20260827_192022: affinity_seg, interpolate decoder · dinov3_vit3d, patch 16, window 256 · 50k steps · seed 0
  - from step 100k of lmd1__1a_dinov3_simmim_pretrain_20260825_122541 (run directory not found; earlier stages unknown)
- **2. 2c_dinov3_lvd_ft_subpixel**
  - lmd_ssl_v1 / lmd1__2c_dinov3_lvd_ft_subpixel_20260824_183919: affinity_seg, subpixel decoder · dinov3_vit3d, patch 16, window 256 · 50k steps · seed 0
  - from step 50k of lmd_ssl_v1 / lmd1__2b_dinov3_lvd_ft_interpolate_20260824_143418: affinity_seg, interpolate decoder · dinov3_vit3d, patch 16, window 256 · 50k steps · seed 0
  - from dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth (external checkpoint)
- **3. 3c_muvit_mae_ft_subpixel**
  - lmd_ssl_v1 / lmd1__3c_muvit_mae_ft_subpixel_20260905_074206: affinity_seg, subpixel decoder · muvit3d, patch 16, window 256 · 50k steps · seed 0
  - from step 50k of lmd_ssl_v1 / lmd1__3b_muvit_mae_ft_interpolate_20260904_193519: affinity_seg, interpolate decoder · muvit3d, patch 16, window 256 · 50k steps · seed 0
  - from step 80k of lmd1__3a_muvit_mae_pretrain_20260825_122541 (run directory not found; earlier stages unknown)
