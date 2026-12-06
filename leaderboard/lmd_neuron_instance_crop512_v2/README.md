<!-- GENERATED FILE -- do not edit by hand.
     Regenerate with `mia-evals leaderboard --task lmd_neuron_instance_crop512_v2`, or verify with `--check`.
     Rows come from ./records/; edit a record, not this table. -->

# lmd_neuron_instance_crop512_v2

The artifact/checkpoint/view links below point to locations on the Janelia cluster and will only work on the Janelia network.

**Views:** [neuroglancer views for every row below](https://fileglancer.int.janelia.org/files/dLLjve-fpPGXhnVi/nrs/scicompsoft/orhane/mia-evals/lmd_neuron_instance_crop512_v2/views/lmd_neuron_instance_crop512_v2.html)

**Test crops:** cns_mito_crop164_crop512 512x512x512; cremi_sample_c_crop512 512x256x256 (sub-region); flyid49_40xw006_crop512 640x256x256 (sub-region); kasthuri15_ac4_crop512 256x256x256 (sub-region); liconn_expid82_crop512 768x512x512 (sub-region); liconn_mouse_hippocampus_crop512 512x512x512 (sub-region); zebrafish_fish2_doublecube1_crop512 512x512x384 (sub-region)

| # | model | pretraining | step | links | postprocess | voxel_instance.pq | voxel_instance.voi_merge | voxel_instance.voi_split | voxel_instance.sq | voxel_instance.rq | voxel_instance.adapted_rand_error |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2f_affinity_unetr_simmim_lvd | lmd_ssl_v2 / 1a_simmim_lvd_b32 / step 100k | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2f_affinity_unetr_simmim_lvd/step100000/crop512/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2f_affinity_unetr_simmim_lvd_20261020_200659/checkpoints/step_100000) | mws(repulsive_stride=1, min_size=20000) | 0.2998 | 1.0813 | 0.7477 | 0.7523 | 0.3930 | 0.2974 |
| 2 | 2d_sam_musam128_lvd | dinov3_vitl16_pretrain_lvd1689m | 75k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2d_sam_musam128_lvd/step75000/crop512/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2d_sam_musam128_lvd_20261018_231122/checkpoints/step_75000) | identity(min_size=500) | 0.2933 | 1.6466 | 0.8547 | 0.7108 | 0.4064 | 0.5013 |
| 3 | 2h_affinity_unetr_simmim_lvd_mask60_g2 | lmd_ssl_v2 / 1c_simmim_lvd_b32_mask60_g2 / step 100k | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2h_affinity_unetr_simmim_lvd_mask60_g2/step100000/crop512/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2h_affinity_unetr_simmim_lvd_mask60_g2_20261021_071125/checkpoints/step_100000) | mws(repulsive_stride=1, min_size=20000) | 0.2891 | 1.0867 | 0.7303 | 0.7613 | 0.3745 | 0.3013 |
| 4 | 2g_affinity_unetr_simmim_scratch | lmd_ssl_v2 / 1b_simmim_scratch_b32 / step 100k | 75k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2g_affinity_unetr_simmim_scratch/step75000/crop512/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2g_affinity_unetr_simmim_scratch_20261020_124554/checkpoints/step_75000) | mws(repulsive_stride=1, min_size=20000) | 0.2811 | 1.1369 | 0.8312 | 0.7480 | 0.3689 | 0.3265 |
| 5 | 2e_mtlsd_unetr_lvd_w10 | dinov3_vitl16_pretrain_lvd1689m | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2e_mtlsd_unetr_lvd_w10/step100000/crop512/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2e_mtlsd_unetr_lvd_w10_20261019_004951/checkpoints/step_100000) | mws(repulsive_stride=1, min_size=20000) | 0.2767 | 1.2545 | 0.7881 | 0.7506 | 0.3585 | 0.3263 |
| 6 | 2a_affinity_unetr_lvd | dinov3_vitl16_pretrain_lvd1689m | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2a_affinity_unetr_lvd/step100000/crop512/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2a_affinity_unetr_lvd_20261018_215936/checkpoints/step_100000) | mws(repulsive_stride=1, min_size=20000) | 0.2711 | 1.2243 | 0.8179 | 0.7527 | 0.3526 | 0.3347 |
| 7 | 2b_affinity_unetr_scratch | none | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2b_affinity_unetr_scratch/step100000/crop512/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2b_affinity_unetr_scratch_20261018_215937/checkpoints/step_100000) | mws(repulsive_stride=1, min_size=20000) | 0.2508 | 1.4137 | 0.9018 | 0.7360 | 0.3360 | 0.4033 |
| 8 | 2c_mtlsd_unetr_lvd | dinov3_vitl16_pretrain_lvd1689m | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2c_mtlsd_unetr_lvd/step100000/crop512/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2c_mtlsd_unetr_lvd_20261018_215102/checkpoints/step_100000) | mws(repulsive_stride=1, min_size=20000) | 0.2185 | 1.4994 | 1.0359 | 0.7297 | 0.2809 | 0.4160 |

**Runs:**

- **1. 2f_affinity_unetr_simmim_lvd**
  - finetuning: lmd_ssl_v2 / lmd2__2f_affinity_unetr_simmim_lvd_20261020_200659 · affinity_seg, unetr decoder · dinov3_vit3d, patch 8, window 256 · 100k steps · seed 0 · started 2026-10-20
  - pretraining: lmd_ssl_v2 / lmd2__1a_simmim_lvd_b32_20261017_185845 / step 100k of 100k · simmim · dinov3_vit3d, patch 8, window 256 · seed 0 · started 2026-10-17
  - base model: dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
- **2. 2d_sam_musam128_lvd**
  - finetuning: lmd_ssl_v2 / lmd2__2d_sam_musam128_lvd_20261018_231122 · promptable_seg · dinov3_vit3d, patch 8, window 256 · 100k steps · seed 0 · started 2026-10-18
  - base model: dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
- **3. 2h_affinity_unetr_simmim_lvd_mask60_g2**
  - finetuning: lmd_ssl_v2 / lmd2__2h_affinity_unetr_simmim_lvd_mask60_g2_20261021_071125 · affinity_seg, unetr decoder · dinov3_vit3d, patch 8, window 256 · 100k steps · seed 0 · started 2026-10-21
  - pretraining: lmd_ssl_v2 / lmd2__1c_simmim_lvd_b32_mask60_g2_20261018_225155 / step 100k of 100k · simmim · dinov3_vit3d, patch 8, window 256 · seed 0 · started 2026-10-18
  - base model: dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
- **4. 2g_affinity_unetr_simmim_scratch**
  - finetuning: lmd_ssl_v2 / lmd2__2g_affinity_unetr_simmim_scratch_20261020_124554 · affinity_seg, unetr decoder · dinov3_vit3d, patch 8, window 256 · 100k steps · seed 0 · started 2026-10-20
  - pretraining: lmd_ssl_v2 / lmd2__1b_simmim_scratch_b32_20261017_205909 / step 100k of 100k · simmim · dinov3_vit3d, patch 8, window 256 · seed 0 · started 2026-10-17
  - base model: none (trained from scratch)
- **5. 2e_mtlsd_unetr_lvd_w10**
  - finetuning: lmd_ssl_v2 / lmd2__2e_mtlsd_unetr_lvd_w10_20261019_004951 · affinity_seg, unetr decoder · dinov3_vit3d, patch 8, window 256 · 100k steps · seed 0 · started 2026-10-19
  - base model: dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
- **6. 2a_affinity_unetr_lvd**
  - finetuning: lmd_ssl_v2 / lmd2__2a_affinity_unetr_lvd_20261018_215936 · affinity_seg, unetr decoder · dinov3_vit3d, patch 8, window 256 · 100k steps · seed 0 · started 2026-10-18
  - base model: dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
- **7. 2b_affinity_unetr_scratch**
  - training: lmd_ssl_v2 / lmd2__2b_affinity_unetr_scratch_20261018_215937 · affinity_seg, unetr decoder · dinov3_vit3d, patch 8, window 256 · 100k steps · seed 0 · started 2026-10-18
  - base model: none (trained from scratch)
- **8. 2c_mtlsd_unetr_lvd**
  - finetuning: lmd_ssl_v2 / lmd2__2c_mtlsd_unetr_lvd_20261018_215102 · affinity_seg, unetr decoder · dinov3_vit3d, patch 8, window 256 · 100k steps · seed 0 · started 2026-10-18
  - base model: dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
