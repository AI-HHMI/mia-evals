<!-- GENERATED FILE -- do not edit by hand.
     Regenerate with `mia-evals leaderboard --task em_neuron_instance_v1`, or verify with `--check`.
     Rows come from ./records/; edit a record, not this table. -->

# em_neuron_instance_v1

The artifact/checkpoint/view links below point to locations on the Janelia cluster and will only work on the Janelia network.

**Views:** [neuroglancer views for every row below](https://fileglancer.int.janelia.org/files/dLLjve-fpPGXhnVi/nrs/scicompsoft/orhane/mia-evals/em_neuron_instance_v1/views/em_neuron_instance_v1.html)

**Test crops:** cns_mito_crop044 1152x1152x896; cns_mito_crop164 1152x1152x1792; cns_mito_crop194 896x1152x896; cremi_sample_c 512x624x624 (sub-region); fish2_doublecube1 2000x2000x1920 (sub-region); fish2_quadcube4 2000x2000x1152 (sub-region); hemibrain_al 1000x1000x1000; hemibrain_ca 1000x1000x1000; hemibrain_gl 1000x1000x1000; hemibrain_pb 1000x1000x1000; kasthuri15_ac4 256x640x640 (sub-region); manc_crop002_box1 1000x1000x1000; manc_crop002_box2 1000x1000x1000

| # | model | pretraining | step | links | postprocess | voxel_instance.pq | voxel_instance.voi_merge | voxel_instance.voi_split | voxel_instance.sq | voxel_instance.rq | voxel_instance.adapted_rand_error |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1a_base | lmd_ssl_v3 / 1a_base / step 250k | 50k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/eval/1a_base/step50000/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/runs/lmd3aff__1a_base_20261216_171622/checkpoints/step_50000) | mws(repulsive_stride=1, min_size=5000) | 0.2690 | 0.6972 | 0.8483 | 0.7984 | 0.3326 | 0.2894 |
|  |  |  | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/eval/1a_base/step100000/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/runs/lmd3aff__1a_base_20261216_171622/checkpoints/step_100000) | mws(repulsive_stride=1, min_size=5000) | 0.2814 | 0.6396 | 0.8116 | 0.8047 | 0.3455 | 0.2741 |
|  |  |  | 150k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/eval/1a_base/step150000/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/runs/lmd3aff__1a_base_20261216_171622/checkpoints/step_150000) | mws(repulsive_stride=1, min_size=5000) | 0.2826 | 0.6375 | 0.7962 | 0.8066 | 0.3458 | 0.2695 |
|  |  |  | 200k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/eval/1a_base/step200000/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/runs/lmd3aff__1a_base_20261216_171622/checkpoints/step_200000) | mws(repulsive_stride=1, min_size=5000) | 0.2916 | 0.6223 | 0.7980 | 0.8064 | 0.3572 | 0.2648 |
|  |  |  | 250k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/eval/1a_base/step250000/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/runs/lmd3aff__1a_base_20261216_171622/checkpoints/step_250000) | mws(repulsive_stride=1, min_size=5000) | **0.2916** | 0.6120 | 0.8011 | 0.8080 | 0.3565 | 0.2642 |
| 2 | 1a_base_ft_swe0.2 | lmd_ssl_v3 / 1a_base / step 250k | 50k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/eval/1a_base_ft_swe0.2/step50000/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/runs/lmd3aff__1a_base_ft_swe0.2_20261216_192903/checkpoints/step_50000) | mws(repulsive_stride=1, min_size=5000) | 0.2754 | 0.6758 | 0.8341 | 0.7997 | 0.3401 | 0.2834 |
|  |  |  | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/eval/1a_base_ft_swe0.2/step100000/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/runs/lmd3aff__1a_base_ft_swe0.2_20261216_192903/checkpoints/step_100000) | mws(repulsive_stride=1, min_size=5000) | 0.2794 | 0.6641 | 0.8359 | 0.8012 | 0.3442 | 0.2764 |
|  |  |  | 150k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/eval/1a_base_ft_swe0.2/step150000/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/runs/lmd3aff__1a_base_ft_swe0.2_20261216_192903/checkpoints/step_150000) | mws(repulsive_stride=1, min_size=5000) | 0.2884 | 0.6470 | 0.8302 | 0.8030 | 0.3550 | 0.2787 |
|  |  |  | 200k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/eval/1a_base_ft_swe0.2/step200000/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/runs/lmd3aff__1a_base_ft_swe0.2_20261216_192903/checkpoints/step_200000) | mws(repulsive_stride=1, min_size=5000) | 0.2877 | 0.6489 | 0.8307 | 0.8016 | 0.3549 | 0.2805 |
|  |  |  | 250k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/eval/1a_base_ft_swe0.2/step250000/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/runs/lmd3aff__1a_base_ft_swe0.2_20261216_192903/checkpoints/step_250000) | mws(repulsive_stride=1, min_size=5000) | **0.2909** | 0.6366 | 0.8152 | 0.8029 | 0.3584 | 0.2728 |
| 3 | 2f_affinity_unetr_simmim_lvd | lmd_ssl_v2 / 1a_simmim_lvd_b32 / step 100k | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2f_affinity_unetr_simmim_lvd/step100000/lmd_neuron_instance_v3/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2f_affinity_unetr_simmim_lvd_20261020_200659/checkpoints/step_100000) | mws(repulsive_stride=1, min_size=5000) | 0.2550 | 0.7477 | 0.9411 | 0.7896 | 0.3181 | 0.3433 |

**Runs:**

- **1. 1a_base**
  - finetuning: lmd_ssl_v3_affinity / 1a_base · affinity_seg, unetr decoder · dinov3_vit3d, patch 8, window 256 · 250k steps · seed 0 · started 2026-12-16
  - pretraining: lmd_ssl_v3 / 1a_base / step 250k of 250k · simmim · dinov3_vit3d, patch 8, window 256 · seed 0 · started 2026-11-25
  - base model: dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
- **2. 1a_base_ft_swe0.2**
  - finetuning: lmd_ssl_v3_affinity / 1a_base_ft_swe0.2 · affinity_seg, unetr decoder · dinov3_vit3d, patch 8, window 256 · 250k steps · seed 0 · started 2026-12-16
  - pretraining: lmd_ssl_v3 / 1a_base / step 250k of 250k · simmim · dinov3_vit3d, patch 8, window 256 · seed 0 · started 2026-11-25
  - base model: dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
- **3. 2f_affinity_unetr_simmim_lvd**
  - finetuning: lmd_ssl_v2 / 2f_affinity_unetr_simmim_lvd · affinity_seg, unetr decoder · dinov3_vit3d, patch 8, window 256 · 100k steps · seed 0 · started 2026-10-20
  - pretraining: lmd_ssl_v2 / 1a_simmim_lvd_b32 / step 100k of 100k · simmim · dinov3_vit3d, patch 8, window 256 · seed 0 · started 2026-10-17
  - base model: dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
