<!-- GENERATED FILE -- do not edit by hand.
     Regenerate with `mia-evals leaderboard --task lmd_neuron_instance_v2`, or verify with `--check`.
     Rows come from ./records/; edit a record, not this table. -->

# lmd_neuron_instance_v2

The artifact/checkpoint/view links below point to locations on the Janelia cluster and will only work on the Janelia network.

**Views:** [neuroglancer views for every row below](https://fileglancer.int.janelia.org/files/dLLjve-fpPGXhnVi/nrs/scicompsoft/orhane/mia-evals/lmd_neuron_instance_v2/views/lmd_neuron_instance_v2.html)

**Test crops:** cns_mito_crop164 1152x1152x1792; cremi_sample_c 512x512x512 (sub-region); flyid49_40xw006 640x256x256 (sub-region); kasthuri15_ac4 256x640x640 (sub-region); liconn_expid82 768x1152x1152 (sub-region); liconn_mouse_hippocampus 512x512x512 (sub-region); zebrafish_fish2_doublecube1 1920x1920x1920 (sub-region)

| # | model | pretraining | step | links | postprocess | voxel_instance.pq | voxel_instance.voi_merge | voxel_instance.voi_split | voxel_instance.sq | voxel_instance.rq | voxel_instance.adapted_rand_error |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2f_affinity_unetr_simmim_lvd_rl_pq_finetune_keep_policy | lmd_ssl_v2 / 2f_affinity_unetr_simmim_lvd / step 100k | 200 | [artifacts](https://fileglancer.int.janelia.org/browse/groups_troidl_home/troidlj/seg-agent/experiment/rl/lmd_neuron_instance_v2/head/segmentation/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/groups_troidl_home/troidlj/seg-agent/experiment/rl_posttrain/runs/rlpt__2f_affinity_unetr_simmim_lvd_rl_pq_finetune_keep_policy_20261216_184519/checkpoints/step_200) | identity(no filter) | 0.2984 | 1.1000 | 0.9578 | 0.7415 | 0.3937 | 0.3125 |
| 2 | 2f_affinity_unetr_simmim_lvd | lmd_ssl_v2 / 1a_simmim_lvd_b32 / step 100k | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2f_affinity_unetr_simmim_lvd/step100000/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2f_affinity_unetr_simmim_lvd_20261020_200659/checkpoints/step_100000) | mws(repulsive_stride=1, min_size=20000) | 0.2771 | 1.1534 | 0.9145 | 0.7463 | 0.3630 | 0.3370 |
| 3 | 2d_sam_musam128_lvd | dinov3_vitl16_pretrain_lvd1689m | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2d_sam_musam128_lvd/step100000/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2d_sam_musam128_lvd_20261018_231122/checkpoints/step_100000) | identity(min_size=5000) | 0.2663 | 1.8480 | 1.0293 | 0.7019 | 0.3710 | 0.5322 |
| 4 | 2h_affinity_unetr_simmim_lvd_mask60_g2 | lmd_ssl_v2 / 1c_simmim_lvd_b32_mask60_g2 / step 100k | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2h_affinity_unetr_simmim_lvd_mask60_g2/step100000/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2h_affinity_unetr_simmim_lvd_mask60_g2_20261021_071125/checkpoints/step_100000) | mws(repulsive_stride=1, min_size=20000) | 0.2640 | 1.1869 | 0.9412 | 0.7479 | 0.3449 | 0.3534 |
| 5 | 2e_mtlsd_unetr_lvd_w10 | dinov3_vitl16_pretrain_lvd1689m | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2e_mtlsd_unetr_lvd_w10/step100000/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2e_mtlsd_unetr_lvd_w10_20261019_004951/checkpoints/step_100000) | mws(repulsive_stride=1, min_size=20000) | 0.2551 | 1.4273 | 1.0329 | 0.7435 | 0.3313 | 0.4154 |
| 6 | 2a_affinity_unetr_lvd | dinov3_vitl16_pretrain_lvd1689m | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2a_affinity_unetr_lvd/step100000/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2a_affinity_unetr_lvd_20261018_215936/checkpoints/step_100000) | mws(repulsive_stride=1, min_size=20000) | 0.2455 | 1.3620 | 1.0264 | 0.7434 | 0.3211 | 0.3894 |
| 7 | 2g_affinity_unetr_simmim_scratch | lmd_ssl_v2 / 1b_simmim_scratch_b32 / step 100k | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2g_affinity_unetr_simmim_scratch/step100000/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2g_affinity_unetr_simmim_scratch_20261020_124554/checkpoints/step_100000) | mws(repulsive_stride=1, min_size=20000) | 0.2410 | 1.2720 | 1.0544 | 0.7415 | 0.3162 | 0.3834 |
| 8 | 2b_affinity_unetr_scratch | none | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2b_affinity_unetr_scratch/step100000/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2b_affinity_unetr_scratch_20261018_215937/checkpoints/step_100000) | mws(repulsive_stride=1, min_size=20000) | 0.2240 | 1.6018 | 1.1764 | 0.7336 | 0.3002 | 0.4938 |
| 9 | 2c_mtlsd_unetr_lvd | dinov3_vitl16_pretrain_lvd1689m | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2c_mtlsd_unetr_lvd/step100000/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2c_mtlsd_unetr_lvd_20261018_215102/checkpoints/step_100000) | mws(repulsive_stride=1, min_size=20000) | 0.2043 | 1.6373 | 1.2736 | 0.7265 | 0.2640 | 0.4526 |

**Runs:**

- **1. 2f_affinity_unetr_simmim_lvd_rl_pq_finetune_keep_policy**
  - description: RL fine-tuning: the decoder's last layer (102 parameters), by evolution strategy, reward: panoptic quality after mutex watershed and the 20,000-voxel size filter · RL post-processing: blockwise mutex watershed (512^3 blocks), then a keep-or-drop policy for every segment of at least 1,000 voxels in place of the size filter (MLP on 8 segment features, GRPO, reward: panoptic quality) · both trained on the fit volumes only
  - finetuning: rl_posttrain / 2f_affinity_unetr_simmim_lvd_rl_pq_finetune_keep_policy · rl_panoptic_quality, unetr decoder · dinov3_vit3d, patch 8, window 256 · 200 steps · seed 0 · started 2026-12-16
  - pretraining: lmd_ssl_v2 / 2f_affinity_unetr_simmim_lvd / step 100k of 100k · affinity_seg, unetr decoder · dinov3_vit3d, patch 8, window 256 · seed 0 · started 2026-10-20
  - pretraining: lmd_ssl_v2 / 1a_simmim_lvd_b32 / step 100k of 100k · simmim · dinov3_vit3d, patch 8, window 256 · seed 0 · started 2026-10-17
  - base model: dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
- **2. 2f_affinity_unetr_simmim_lvd**
  - finetuning: lmd_ssl_v2 / 2f_affinity_unetr_simmim_lvd · affinity_seg, unetr decoder · dinov3_vit3d, patch 8, window 256 · 100k steps · seed 0 · started 2026-10-20
  - pretraining: lmd_ssl_v2 / 1a_simmim_lvd_b32 / step 100k of 100k · simmim · dinov3_vit3d, patch 8, window 256 · seed 0 · started 2026-10-17
  - base model: dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
- **3. 2d_sam_musam128_lvd**
  - finetuning: lmd_ssl_v2 / 2d_sam_musam128_lvd · promptable_seg · dinov3_vit3d, patch 8, window 256 · 100k steps · seed 0 · started 2026-10-18
  - base model: dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
- **4. 2h_affinity_unetr_simmim_lvd_mask60_g2**
  - finetuning: lmd_ssl_v2 / 2h_affinity_unetr_simmim_lvd_mask60_g2 · affinity_seg, unetr decoder · dinov3_vit3d, patch 8, window 256 · 100k steps · seed 0 · started 2026-10-21
  - pretraining: lmd_ssl_v2 / 1c_simmim_lvd_b32_mask60_g2 / step 100k of 100k · simmim · dinov3_vit3d, patch 8, window 256 · seed 0 · started 2026-10-18
  - base model: dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
- **5. 2e_mtlsd_unetr_lvd_w10**
  - finetuning: lmd_ssl_v2 / 2e_mtlsd_unetr_lvd_w10 · affinity_seg, unetr decoder · dinov3_vit3d, patch 8, window 256 · 100k steps · seed 0 · started 2026-10-19
  - base model: dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
- **6. 2a_affinity_unetr_lvd**
  - finetuning: lmd_ssl_v2 / 2a_affinity_unetr_lvd · affinity_seg, unetr decoder · dinov3_vit3d, patch 8, window 256 · 100k steps · seed 0 · started 2026-10-18
  - base model: dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
- **7. 2g_affinity_unetr_simmim_scratch**
  - finetuning: lmd_ssl_v2 / 2g_affinity_unetr_simmim_scratch · affinity_seg, unetr decoder · dinov3_vit3d, patch 8, window 256 · 100k steps · seed 0 · started 2026-10-20
  - pretraining: lmd_ssl_v2 / 1b_simmim_scratch_b32 / step 100k of 100k · simmim · dinov3_vit3d, patch 8, window 256 · seed 0 · started 2026-10-17
  - base model: none (trained from scratch)
- **8. 2b_affinity_unetr_scratch**
  - training: lmd_ssl_v2 / 2b_affinity_unetr_scratch · affinity_seg, unetr decoder · dinov3_vit3d, patch 8, window 256 · 100k steps · seed 0 · started 2026-10-18
  - base model: none (trained from scratch)
- **9. 2c_mtlsd_unetr_lvd**
  - finetuning: lmd_ssl_v2 / 2c_mtlsd_unetr_lvd · affinity_seg, unetr decoder · dinov3_vit3d, patch 8, window 256 · 100k steps · seed 0 · started 2026-10-18
  - base model: dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
