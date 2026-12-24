<!-- GENERATED FILE -- do not edit by hand.
     Regenerate with `mia-evals leaderboard --task exm_neuron_instance_v1`, or verify with `--check`.
     Rows come from ./records/; edit a record, not this table. -->

# exm_neuron_instance_v1

The artifact/checkpoint/view links below point to locations on the Janelia cluster and will only work on the Janelia network.

**Views:** [neuroglancer views for every row below](https://fileglancer.int.janelia.org/files/dLLjve-fpPGXhnVi/nrs/scicompsoft/orhane/mia-evals/exm_neuron_instance_v1/views/exm_neuron_instance_v1.html)

**Test crops:** flyid49_40xw005_box2 256x256x256 (sub-region); flyid49_40xw006 640x256x256 (sub-region); liconn_expid82_box1 1664x1152x1152 (sub-region); liconn_expid82_box2 1664x1152x1152 (sub-region); liconn_mouse_dg_box2 768x768x640 (sub-region); liconn_mouse_hippocampus 512x512x512 (sub-region); phdye19_opticlobes 256x256x256 (sub-region)

| # | model | pretraining | step | links | postprocess | voxel_instance.pq | voxel_instance.voi_merge | voxel_instance.voi_split | voxel_instance.sq | voxel_instance.rq | voxel_instance.adapted_rand_error |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1a_base | lmd_ssl_v3 / 1a_base / step 250k | 50k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/eval/1a_base/step50000/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/runs/lmd3aff__1a_base_20261216_171622/checkpoints/step_50000) | mws(repulsive_stride=1, min_size=50000) | 0.2996 | 1.0043 | 0.5747 | 0.7647 | 0.3924 | 0.3195 |
|  |  |  | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/eval/1a_base/step100000/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/runs/lmd3aff__1a_base_20261216_171622/checkpoints/step_100000) | mws(repulsive_stride=1, min_size=50000) | **0.3171** | 1.0209 | 0.6095 | 0.7629 | 0.4161 | 0.3430 |
|  |  |  | 150k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/eval/1a_base/step150000/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/runs/lmd3aff__1a_base_20261216_171622/checkpoints/step_150000) | mws(repulsive_stride=1, min_size=50000) | 0.3110 | 1.0414 | 0.5972 | 0.7621 | 0.4076 | 0.3428 |
|  |  |  | 200k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/eval/1a_base/step200000/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/runs/lmd3aff__1a_base_20261216_171622/checkpoints/step_200000) | mws(repulsive_stride=1, min_size=50000) | 0.3169 | 1.0579 | 0.5984 | 0.7571 | 0.4178 | 0.3485 |
|  |  |  | 250k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/eval/1a_base/step250000/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/runs/lmd3aff__1a_base_20261216_171622/checkpoints/step_250000) | mws(repulsive_stride=1, min_size=50000) | 0.3109 | 1.0625 | 0.5944 | 0.7586 | 0.4094 | 0.3515 |
| 2 | 1a_base_ft_swe0.2 | lmd_ssl_v3 / 1a_base / step 250k | 50k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/eval/1a_base_ft_swe0.2/step50000/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/runs/lmd3aff__1a_base_ft_swe0.2_20261216_192903/checkpoints/step_50000) | mws(repulsive_stride=1, min_size=50000) | 0.3063 | 0.9674 | 0.5842 | 0.7574 | 0.4040 | 0.3158 |
|  |  |  | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/eval/1a_base_ft_swe0.2/step100000/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/runs/lmd3aff__1a_base_ft_swe0.2_20261216_192903/checkpoints/step_100000) | mws(repulsive_stride=1, min_size=50000) | **0.3100** | 1.0435 | 0.5794 | 0.7603 | 0.4080 | 0.3314 |
|  |  |  | 150k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/eval/1a_base_ft_swe0.2/step150000/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/runs/lmd3aff__1a_base_ft_swe0.2_20261216_192903/checkpoints/step_150000) | mws(repulsive_stride=1, min_size=50000) | 0.3086 | 1.0460 | 0.5966 | 0.7576 | 0.4067 | 0.3388 |
|  |  |  | 200k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/eval/1a_base_ft_swe0.2/step200000/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/runs/lmd3aff__1a_base_ft_swe0.2_20261216_192903/checkpoints/step_200000) | mws(repulsive_stride=1, min_size=50000) | 0.3083 | 1.0355 | 0.5903 | 0.7580 | 0.4063 | 0.3310 |
|  |  |  | 250k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/eval/1a_base_ft_swe0.2/step250000/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_affinity/runs/lmd3aff__1a_base_ft_swe0.2_20261216_192903/checkpoints/step_250000) | mws(repulsive_stride=1, min_size=50000) | 0.2997 | 1.1353 | 0.5959 | 0.7543 | 0.3956 | 0.3560 |
| 3 | 2f_affinity_unetr_simmim_lvd | lmd_ssl_v2 / 1a_simmim_lvd_b32 / step 100k | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2f_affinity_unetr_simmim_lvd/step100000/lmd_neuron_instance_v3/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2f_affinity_unetr_simmim_lvd_20261020_200659/checkpoints/step_100000) | mws(repulsive_stride=1, min_size=50000) | 0.2535 | 1.3302 | 0.7300 | 0.7250 | 0.3450 | 0.4094 |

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
