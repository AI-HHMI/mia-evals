<!-- GENERATED FILE -- do not edit by hand.
     Regenerate with `mia-evals leaderboard --task zebrafinch_neurite_tracing_11um_v1`, or verify with `--check`.
     Rows come from ./records/; edit a record, not this table. -->

# zebrafinch_neurite_tracing_11um_v1

The artifact/checkpoint/view links below point to locations on the Janelia cluster and will only work on the Janelia network.

**Views:** [neuroglancer views for every row below](https://fileglancer.int.janelia.org/files/dLLjve-fpPGXhnVi/nrs/scicompsoft/orhane/mia-evals/zebrafinch_neurite_tracing_11um_v1/views/zebrafinch_neurite_tracing_11um_v1.html)

**Test crops:** zebrafinch_11um_test 540x1200x1200

| # | model | pretraining | step | links | postprocess | skeleton_erl.nerl | skeleton_erl.erl_um | skeleton_erl.voi_sum | skeleton_erl.voi_split | skeleton_erl.voi_merge | skeleton_erl.n_non0_mergers | skeleton_erl.n_splits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2f_affinity_unetr_simmim_lvd | lmd_ssl_v2 / 1a_simmim_lvd_b32 / step 100k | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2f_affinity_unetr_simmim_lvd/step100000/zebrafinch_11um/8nm/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2f_affinity_unetr_simmim_lvd_20261020_200659/checkpoints/step_100000) | Identity | **0.7860** | 14.0808 | 0.2533 | 0.1510 | 0.1023 | 21.0000 | 62.0000 |
|  |  |  | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2f_affinity_unetr_simmim_lvd/step100000/zebrafinch_11um/native/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2f_affinity_unetr_simmim_lvd_20261020_200659/checkpoints/step_100000) | mws_blockwise(repulsive_stride=1, block=[1024, 2048, 2048]) | 0.6030 | 10.8016 | 0.8117 | 0.7385 | 0.0732 | 19.0000 | 176.0000 |
| 2 | 2g_affinity_unetr_simmim_scratch | lmd_ssl_v2 / 1b_simmim_scratch_b32 / step 100k | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2g_affinity_unetr_simmim_scratch/step100000/zebrafinch_11um/8nm/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2g_affinity_unetr_simmim_scratch_20261020_124554/checkpoints/step_100000) | Identity | **0.7791** | 13.9573 | 0.2641 | 0.1618 | 0.1023 | 21.0000 | 55.0000 |
|  |  |  | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2g_affinity_unetr_simmim_scratch/step100000/zebrafinch_11um/native/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2g_affinity_unetr_simmim_scratch_20261020_124554/checkpoints/step_100000) | mws_blockwise(repulsive_stride=1, block=[1024, 2048, 2048]) | 0.4621 | 8.2790 | 1.4902 | 1.4349 | 0.0554 | 21.0000 | 360.0000 |
| 3 | 2a_affinity_unetr_lvd | dinov3_vitl16_pretrain_lvd1689m | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2a_affinity_unetr_lvd/step100000/zebrafinch_11um/8nm/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2a_affinity_unetr_lvd_20261018_215936/checkpoints/step_100000) | Identity | **0.7784** | 13.9440 | 0.2738 | 0.1715 | 0.1024 | 21.0000 | 55.0000 |
|  |  |  | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2a_affinity_unetr_lvd/step100000/zebrafinch_11um/native/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2a_affinity_unetr_lvd_20261018_215936/checkpoints/step_100000) | mws_blockwise(repulsive_stride=1, block=[1024, 2048, 2048]) | 0.5508 | 9.8673 | 1.0890 | 1.0310 | 0.0580 | 19.0000 | 243.0000 |
| 4 | 2h_affinity_unetr_simmim_lvd_mask60_g2 | lmd_ssl_v2 / 1c_simmim_lvd_b32_mask60_g2 / step 100k | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2h_affinity_unetr_simmim_lvd_mask60_g2/step100000/zebrafinch_11um/8nm/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2h_affinity_unetr_simmim_lvd_mask60_g2_20261021_071125/checkpoints/step_100000) | Identity | **0.7742** | 13.8692 | 0.2909 | 0.1887 | 0.1022 | 21.0000 | 70.0000 |
|  |  |  | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2h_affinity_unetr_simmim_lvd_mask60_g2/step100000/zebrafinch_11um/native/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2h_affinity_unetr_simmim_lvd_mask60_g2_20261021_071125/checkpoints/step_100000) | mws_blockwise(repulsive_stride=1, block=[1024, 2048, 2048]) | 0.5431 | 9.7286 | 1.0754 | 1.0090 | 0.0664 | 19.0000 | 242.0000 |
| 5 | ffn_januszewski2018 | — | — | [artifacts](https://fileglancer.int.janelia.org/browse/groups_miaai_miaai/mia-evals-data/zebrafinch_j0126/ffn_januszewski2018) | Identity | 0.7585 | 13.5876 | 0.4019 | 0.2237 | 0.1783 | 21.0000 | 18.0000 |
| 6 | 2b_affinity_unetr_scratch | none | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2b_affinity_unetr_scratch/step100000/zebrafinch_11um/8nm/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2b_affinity_unetr_scratch_20261018_215937/checkpoints/step_100000) | Identity | **0.7432** | 13.3135 | 0.3354 | 0.2330 | 0.1024 | 21.0000 | 62.0000 |
|  |  |  | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2b_affinity_unetr_scratch/step100000/zebrafinch_11um/native/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2b_affinity_unetr_scratch_20261018_215937/checkpoints/step_100000) | mws_blockwise(repulsive_stride=1, block=[1024, 2048, 2048]) | 0.4150 | 7.4347 | 1.8591 | 1.8068 | 0.0523 | 19.0000 | 462.0000 |
| 7 | 2e_mtlsd_unetr_lvd_w10 | dinov3_vitl16_pretrain_lvd1689m | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2e_mtlsd_unetr_lvd_w10/step100000/zebrafinch_11um/8nm/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2e_mtlsd_unetr_lvd_w10_20261019_004951/checkpoints/step_100000) | Identity | **0.4721** | 8.4566 | 1.2044 | 1.1361 | 0.0683 | 23.0000 | 232.0000 |
|  |  |  | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2e_mtlsd_unetr_lvd_w10/step100000/zebrafinch_11um/native/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2e_mtlsd_unetr_lvd_w10_20261019_004951/checkpoints/step_100000) | mws_blockwise(repulsive_stride=1, block=[1024, 2048, 2048]) | 0.2368 | 4.2417 | 2.6349 | 2.6006 | 0.0342 | 16.0000 | 791.0000 |
| 8 | 2d_sam_musam128_lvd | dinov3_vitl16_pretrain_lvd1689m | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2d_sam_musam128_lvd/step100000/zebrafinch_11um/native/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2d_sam_musam128_lvd_20261018_231122/checkpoints/step_100000) | Identity | **0.1715** | 3.0729 | 3.5992 | 0.9734 | 2.6258 | 45.0000 | 9.0000 |
|  |  |  | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2d_sam_musam128_lvd/step100000/zebrafinch_11um/8nm/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2d_sam_musam128_lvd_20261018_231122/checkpoints/step_100000) | Identity | 0.0587 | 1.0508 | 3.9127 | 0.5822 | 3.3305 | 52.0000 | 9.0000 |
| 9 | 2c_mtlsd_unetr_lvd | dinov3_vitl16_pretrain_lvd1689m | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2c_mtlsd_unetr_lvd/step100000/zebrafinch_11um/8nm/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2c_mtlsd_unetr_lvd_20261018_215102/checkpoints/step_100000) | Identity | **0.1465** | 2.6239 | 3.4507 | 3.4123 | 0.0384 | 17.0000 | 987.0000 |
|  |  |  | 100k | [artifacts](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/eval/2c_mtlsd_unetr_lvd/step100000/zebrafinch_11um/native/test) · [checkpoint](https://fileglancer.int.janelia.org/browse/nrs_scicompsoft/orhane/mia-train-experiments/lmd_ssl_v2/runs/lmd2__2c_mtlsd_unetr_lvd_20261018_215102/checkpoints/step_100000) | mws_blockwise(repulsive_stride=1, block=[1024, 2048, 2048]) | 0.0347 | 0.6222 | 5.0978 | 5.0919 | 0.0060 | 14.0000 | 1984.0000 |

**Runs:**

- **1. 2f_affinity_unetr_simmim_lvd**
  - finetuning: lmd_ssl_v2 / 2f_affinity_unetr_simmim_lvd · affinity_seg, unetr decoder · dinov3_vit3d, patch 8, window 256 · 100k steps · seed 0 · started 2026-10-20
  - pretraining: lmd_ssl_v2 / 1a_simmim_lvd_b32 / step 100k of 100k · simmim · dinov3_vit3d, patch 8, window 256 · seed 0 · started 2026-10-17
  - base model: dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
- **2. 2g_affinity_unetr_simmim_scratch**
  - finetuning: lmd_ssl_v2 / 2g_affinity_unetr_simmim_scratch · affinity_seg, unetr decoder · dinov3_vit3d, patch 8, window 256 · 100k steps · seed 0 · started 2026-10-20
  - pretraining: lmd_ssl_v2 / 1b_simmim_scratch_b32 / step 100k of 100k · simmim · dinov3_vit3d, patch 8, window 256 · seed 0 · started 2026-10-17
  - base model: none (trained from scratch)
- **3. 2a_affinity_unetr_lvd**
  - finetuning: lmd_ssl_v2 / 2a_affinity_unetr_lvd · affinity_seg, unetr decoder · dinov3_vit3d, patch 8, window 256 · 100k steps · seed 0 · started 2026-10-18
  - base model: dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
- **4. 2h_affinity_unetr_simmim_lvd_mask60_g2**
  - finetuning: lmd_ssl_v2 / 2h_affinity_unetr_simmim_lvd_mask60_g2 · affinity_seg, unetr decoder · dinov3_vit3d, patch 8, window 256 · 100k steps · seed 0 · started 2026-10-21
  - pretraining: lmd_ssl_v2 / 1c_simmim_lvd_b32_mask60_g2 / step 100k of 100k · simmim · dinov3_vit3d, patch 8, window 256 · seed 0 · started 2026-10-18
  - base model: dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
- **6. 2b_affinity_unetr_scratch**
  - training: lmd_ssl_v2 / 2b_affinity_unetr_scratch · affinity_seg, unetr decoder · dinov3_vit3d, patch 8, window 256 · 100k steps · seed 0 · started 2026-10-18
  - base model: none (trained from scratch)
- **7. 2e_mtlsd_unetr_lvd_w10**
  - finetuning: lmd_ssl_v2 / 2e_mtlsd_unetr_lvd_w10 · affinity_seg, unetr decoder · dinov3_vit3d, patch 8, window 256 · 100k steps · seed 0 · started 2026-10-19
  - base model: dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
- **8. 2d_sam_musam128_lvd**
  - finetuning: lmd_ssl_v2 / 2d_sam_musam128_lvd · promptable_seg · dinov3_vit3d, patch 8, window 256 · 100k steps · seed 0 · started 2026-10-18
  - base model: dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
- **9. 2c_mtlsd_unetr_lvd**
  - finetuning: lmd_ssl_v2 / 2c_mtlsd_unetr_lvd · affinity_seg, unetr decoder · dinov3_vit3d, patch 8, window 256 · 100k steps · seed 0 · started 2026-10-18
  - base model: dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
