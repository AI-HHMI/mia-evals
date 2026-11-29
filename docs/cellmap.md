# CellMap organelle semantic segmentation

Three tasks score 48-class organelle segmentation in FIB-SEM volumes, on CellMap's annotated crops.
Version 1's two tasks use the crops of the
[CellMap Segmentation Challenge](https://cellmapchallenge.janelia.org/) training release
(collection [10.25378/janelia.c.7456966](https://doi.org/10.25378/janelia.c.7456966), CC-BY-4.0;
Heinrich et al. 2021, *Nature*). Version 2 adds the crops that became usable since
(see [Version 2](#version-2)). The tasks share their classes, metric and scoring rule, and differ in
the crops a model may be fine-tuned on and is tested on:

| task | fit (fine-tuning) crops | test crops |
| --- | --- | --- |
| `cellmap_organelle_semantic_v1` | 228 (every crop not in test, partial ones included) | 43, from 16 datasets |
| `cellmap_organelle_semantic_fewshot_v1` | 17, one complete crop per dataset | 193, from 16 datasets |
| `cellmap_organelle_semantic_v2` | 330 (version 1's 228, 87 more crops and 15 label layers) | 45, from 17 datasets (version 1's 43 and 2 more) |

Version 1's two splits nest: the fewshot task's fit crops are among the large task's, and the large
task's test crops among the fewshot task's. The two tasks still rank on different test sets, so their
numbers do not compare, and a model fine-tuned on the large task's fit crops has seen fewshot test
crops: each task needs its own fine-tuned model. The same holds between versions: a model on a
version's table is fine-tuned on that version's fit crops.

## Data

In version 1 every volume is a crop of an lmd-v0.0.1 store, which holds the challenge's 22 datasets
(raw EM plus CellMap's annotations). Version 2 reads those stores, the stores lmd added since, and
CellMap's own tree; its fit split also reads label layers of three salamander stores
(see [Version 2](#version-2)):

```
/groups/miaai/miaai/lmd-v0.0.1/data/<em-...-CellMap-jrc-...>/crop-001_fullvol_tissuecrop.zarr
    raw/                                       the EM, s0 at the dataset's native voxel size
    labels/manual_gt-all_organelles-crop<N>    one crop: uint8, one leaf-class id per voxel
    classes.csv                                CellMap's 74 ids, leaves and composites
```

A crop's label array is CellMap's combined `all` array. It is placed in the store by its own OME
translation and is usually painted at half the raw's voxel size (4 nm labels on 8 nm raw, 2 nm on
4 nm). Checked on 2026-10-08:

- **The labels are exact copies.** lmd's 287 crops match `/nrs/cellmap/data` in shape, voxel size and
  per-id voxel counts.
- **`all` is enough.** Deriving every per-class array from `all` and `classes.csv` reproduces
  CellMap's own per-class arrays on 23,557 of 23,575 (crop, class) pairs. The 18 misses are `cell`
  arrays CellMap left empty.
- **The raw is the published image.** In all 17 datasets with complete crops, lmd's raw is
  byte-identical to CellMap's public S3 `fibsem-uint8`, which is what the challenge distributes. It is
  shifted by one whole-voxel offset per dataset, the tissue crop lmd made.
- **Two `/nrs` copies are inverted.** In every dataset, membranes are darker than cytosol. CellMap's
  own copies on `/nrs/cellmap/data` differ for two datasets: `jrc_sum159-4`'s `fibsem-uint8` there is
  exactly 255 minus the published one (written 2024-01, while the S3 array is from 2024-09), and
  `jrc_ctl-id8-1` there has only its uint16 detector array, of opposite polarity. A model trained on
  those copies sees bright membranes.
- **Two crops are missing from lmd:** `jrc_cos7-1a` 247 and `jrc_hela-3` 102, both partial. Neither
  task uses them.

**The challenge's own test crops are not used.** Their labels are held out by the challenge. So both
tasks' test crops come from its public training crops, and any model trained on that release (for
example a challenge entry) has seen them and cannot be scored here.

## Classes

The 48 classes the challenge scores (its `tested_classes.csv`; its site says 47) are 31 leaves and
17 composites. Each composite is the union of its leaves:

| leaves (CellMap id) |
| --- |
| `ecs` 1 extracellular space, `pm` 2 plasma membrane, `cyto` 35 cytosol |
| `mito_mem` 3, `mito_lum` 4, `mito_ribo` 5 (mitochondrial ribosomes) |
| `golgi_mem` 6, `golgi_lum` 7; `ves_mem` 8, `ves_lum` 9 (vesicles); `endo_mem` 10, `endo_lum` 11 (endosomes) |
| `lyso_mem` 12, `lyso_lum` 13; `ld_mem` 14, `ld_lum` 15 (lipid droplets); `perox_mem` 47, `perox_lum` 48 |
| `er_mem` 16, `er_lum` 17; `eres_mem` 18, `eres_lum` 19 (ER exit sites) |
| `ne_mem` 20, `ne_lum` 21 (nuclear envelope); `np_out` 22, `np_in` 23 (nuclear pores) |
| `hchrom` 24, `echrom` 26 (hetero-, euchromatin), `nucpl` 28 (nucleoplasm); `mt_out` 30, `mt_in` 36 (microtubules) |

| composite | its leaves |
| --- | --- |
| `mito` | mito_mem, mito_lum, mito_ribo |
| `golgi`, `ves`, `endo`, `lyso`, `ld`, `eres`, `perox`, `mt` | their `_mem` and `_lum` (`mt`: `_out`, `_in`) |
| `er` | er_mem, er_lum, eres_mem, eres_lum, ne_mem, ne_lum, np_out, np_in |
| `ne` | ne_mem, ne_lum, np_out, np_in |
| `np` | np_out, np_in |
| `chrom` | hchrom, echrom, and the untested nhchrom, nechrom |
| `nuc` | the nuclear envelope, pores, chromatin, nucleoplasm and nucleolus |
| `er_mem_all` | er_mem, eres_mem, ne_mem |
| `ne_mem_all` | ne_mem, np_out, np_in |
| `cell` | every intracellular leaf |

The scoring configs list each class as every id a voxel of it may carry: its own id, its leaves'
ids, and those of composites made only of its leaves. So `mito = [3, 4, 5, 50]`, where 50 is the id a
crop uses where only the whole organelle was painted. A voxel whose truth is a composite id counts for
the composite and against each of its leaves, which is how CellMap's per-class arrays count it.

Eight untested leaves also occur in the crops, each in at most ten: `bm` (basement membrane),
`cent_dapp` and `cent_sdapp` (centriole appendages), `nhchrom` and `nechrom` (two further chromatin
classes), `nucleo` (nucleolus), `vim` (vimentin) and `tbar` (synaptic T-bars). They are scored only
through the composites that contain them. The other untested classes never occur (ribosomes,
glycogen, actin, centrioles, insulin granules, plant organelles).

## Splits

This section is version 1; [Version 2](#version-2) keeps its split and adds to it.

`python -m truth.cellmap --configs configs` generated every data and scoring config of version 1's
two tasks from the stores, on 2026-10-08. The split is deterministic given its seed (0), and the
builder states its rules. Those configs are frozen: the builder reads every CellMap store of lmd and
stops on the stores added since, which carry no `classes.csv`, so it stays as the record of version
1's rules.

- **Complete crops only in test.** 224 of the 287 crops annotate all 48 classes. In the others, a 0
  means "not this class" for the few classes painted and nothing for the rest, so they are fit-only.
- **Overlapping crops stay together.** Crops whose boxes intersect form one group, and a group is
  never split between fit and test.
- **Re-annotated regions are set aside.** Six regions were painted two to four times by different
  annotators: `jrc_fly-vnc-1` 173/185, `jrc_hela-3` 101/181, `jrc_jurkat-1` 126/180/182, and
  `jrc_mus-liver` 157/183, 171/416, 172/417.
  - Voxel by voxel, 6.9-15.5% of their voxels differ, and no shift of up to 2 voxels reduces that.
  - Some differences are class decisions: one annotator's lysosomes are another's endosomes, and ER
    exit sites or mitochondrial ribosomes appear in only one annotation.
  - Picking one annotation as the truth would decide the score, so all 13 crops are used in neither
    task; they measure annotator agreement instead (below).
  - `jrc_cos7-1b` 240/291 is one region painted twice with 0.4% of voxels changed, so 240 is kept and
    291 dropped.
- **Large task:** per dataset, 20% of the complete crops (rounded, in whole groups) are test.
  - Every class must be present in at least 3 test crops and 3 fit crops.
  - Of 2,000 seeded draws meeting that, the one whose per-class test share is closest to 20% wins.
  - Fit is every other crop, partial ones included. A partial crop in a test group is dropped.
- **Fewshot task:** fit is one complete crop per dataset from the large task's fit. Crops are chosen
  greedily to cover new classes, preferring crops whose group holds no other complete crop. Together
  the 17 cover all 48 classes. Test is every other eligible complete crop outside the fit crops'
  groups.

| dataset | raw voxel (nm) | crops | complete | set aside | test | fit | fewshot fit | fewshot test |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| jrc_cos7-1a | 2 x 2 x 2 | 11 | 10 | 0 | 2 | 9 | 1 | 9 |
| jrc_cos7-1b | 2 x 2 x 2 | 11 | 10 | 1 | 2 | 8 | 1 | 8 |
| jrc_ctl-id8-1 | 3.48 x 4 x 4 | 5 | 5 | 0 | 1 | 4 | 1 | 4 |
| jrc_fly-mb-1a | 4 x 4 x 4 | 6 | 6 | 0 | 1 | 5 | 1 | 5 |
| jrc_fly-vnc-1 | 4 x 4 x 4 | 6 | 6 | 2 | 1 | 3 | 1 | 3 |
| jrc_hela-2 | 5.24 x 4 x 4 | 26 | 23 | 0 | 5 | 21 | 1 | 22 |
| jrc_hela-3 | 3.24 x 4 x 4 | 18 | 15 | 2 | 3 | 13 | 1 | 12 |
| jrc_jurkat-1 | 3.44 x 4 x 4 | 20 | 17 | 3 | 3 | 14 | 1 | 13 |
| jrc_macrophage-2 | 3.36 x 4 x 4 | 18 | 15 | 0 | 3 | 15 | 1 | 14 |
| jrc_mus-heart-1 | 8 x 8 x 8 | 2 | 0 | 0 | 0 | 2 | 0 | 0 |
| jrc_mus-kidney | 8 x 8 x 8 | 23 | 17 | 0 | 3 | 20 | 1 | 16 |
| jrc_mus-kidney-3 | 8 x 8 x 8 | 1 | 0 | 0 | 0 | 1 | 0 | 0 |
| jrc_mus-kidney-glomerulus-2 | 4 x 4 x 4 | 1 | 0 | 0 | 0 | 1 | 0 | 0 |
| jrc_mus-liver | 8 x 8 x 8 | 24 | 23 | 6 | 3 | 15 | 1 | 16 |
| jrc_mus-liver-3 | 8 x 8 x 8 | 1 | 0 | 0 | 0 | 1 | 0 | 0 |
| jrc_mus-liver-zon-1 | 8 x 8 x 8 | 42 | 24 | 0 | 5 | 36 | 1 | 23 |
| jrc_mus-liver-zon-2 | 8 x 8 x 8 | 19 | 8 | 0 | 2 | 17 | 1 | 7 |
| jrc_mus-nacc-1 | 4 x 4 x 4 | 1 | 1 | 0 | 0 | 1 | 1 | 0 |
| jrc_sum159-1 | 4.56 x 4 x 4 | 12 | 9 | 0 | 2 | 10 | 1 | 8 |
| jrc_sum159-4 | 8 x 8 x 8 | 18 | 17 | 0 | 3 | 14 | 1 | 16 |
| jrc_ut21-1413-003 | 8 x 8 x 8 | 18 | 18 | 0 | 4 | 14 | 1 | 17 |
| jrc_zf-cardiac-1 | 8 x 8 x 8 | 4 | 0 | 0 | 0 | 4 | 0 | 0 |
| **total** | | **287** | **224** | **14** | **43** | **228** | **17** | **193** |

"set aside" counts the 13 re-annotated crops and the dropped near-copy. The rarest classes in the
large task's test set are Golgi (4 crops), lipid droplets and peroxisomes (5 each), and ER exit sites
and euchromatin (6 each); the builder prints the full per-class table.

## Version 2

`cellmap_organelle_semantic_v2` (built 2026-11-29) is version 1's regular task plus every crop that
became usable since. It has no fewshot companion. `python -m truth.cellmap_v2 --configs configs`
regenerates its data and scoring configs, and states its rules.

**Where the crops come from.** The pool grew from 287 crops to 364, in 31 datasets:

- **lmd-v0.0.1, 336 crops:** version 1's 287, 48 in eight datasets lmd added in November 2026
  (`jrc_mus-cortex-2`, `-3`, `-4`, `jrc_mus-heart-4`, `-6`, `jrc_mus-kidney-4`, `jrc_mus-liver-8`,
  `jrc_mus-salivary-1`), and crop 1086 of `jrc_celegans-20250414`, a C. elegans embryo, which lmd
  holds in a store outside its CellMap folders (the builder's `ELSEWHERE`). All of the eight but
  `jrc_mus-salivary-1` store 16-bit raw.
- **CellMap's own tree, 28 crops:** the crops lmd does not hold whose labels are in CellMap's public
  bucket (`janelia-cosem-datasets`, listed 2026-11-29), in `jrc_mus-kidney` (10), `jrc_mus-liver`
  (16), `jrc_hela-3` (1) and `jrc_cos7-1a` (1). They are read in place, as zarr v2: raw
  (`recon-1/em/fibsem-uint8`) and labels (`recon-1/labels/groundtruth/crop<N>/all`) from
  `/nrs/cellmap/data/<dataset>/<dataset>.zarr`. In these four datasets that raw holds the values of
  lmd's store, so a model sees the same image either way.

Left out of the pool: `jrc_atla24-b9-2` crop 1021 (public, but its image is zarr v3 and its labels
zarr v2, which one volume entry cannot name, and lmd-configs' registry holds no intensity window for
it), and the crops of CellMap's tree whose labels are not public.

**What the 77 new crops annotate.**

| kind | crops | what is painted |
| --- | ---: | --- |
| complete | 8 | all 48 classes: `jrc_mus-salivary-1` 508, 509, 552; `jrc_mus-kidney` 558; `jrc_mus-liver` 546-549 |
| dense, not complete | 1 | `jrc_mus-salivary-1` 507: a part-level class on every voxel, but 38 of the 48 annotated (not nuclear pores, mitochondrial ribosomes or endosome lumen) |
| whole organelles | 9 | nuclei, mitochondria and lysosomes as wholes (composite ids); 54-91% of the crop unannotated |
| cell outline | 57 | extracellular space, `cell` (the composite of everything inside a cell) and basement membrane, nothing else |
| single structure | 2 | vimentin (`jrc_cos7-1a` 247), microtubules (`jrc_hela-3` 102) |

**The split.**

- **Version 1's crops keep their side.** Its 43 test crops are test crops and its 228 fit crops fit
  crops, with the same entries.
- **Test crops are complete, as before.** Two are new:
  - `jrc_mus-kidney` 558, the CellMap challenge's own test crop for that dataset, whose labels are
    in the public bucket since 2026-08-31. The challenge's two other kidney test crops (985, 989)
    are partial, so they cannot be test crops here; they are fit crops.
  - `jrc_mus-salivary-1` 509. The dataset is new and has three complete crops. A fifth of them,
    rounded, is one, and 509 is the choice that brings the per-class test shares closest to 20%,
    the measure version 1 drew by.
- **Every other usable crop is a fit crop.** That is 87 more than in version 1: the two other
  complete `jrc_mus-salivary-1` crops and its dense one, the 17 annotations of the re-annotated
  regions (next item), and 67 partial crops (57 cell outlines, 9 whole-organelle crops and the
  microtubule crop).
- **Re-annotated regions are fit crops now.** Version 1 set its six regions aside. They are still
  never test crops, because picking one annotation as the truth would decide the score, but a model
  can be trained on all of them: version 1's 13 crops, and four further annotations in CellMap's tree
  (`jrc_mus-liver` 546 and 548 on the box of 171 and 416; 547 and 549 on one box that overlaps 172
  and 417).
- **Not used (4):** the near copy `jrc_cos7-1b` 291, and three partial crops whose boxes intersect
  a test crop (`jrc_mus-liver-zon-1` 329, `jrc_sum159-4` 211, and `jrc_cos7-1a` 247, which contains
  test crop 236).

How a model uses the partial fit crops is the producer's choice: in a whole-organelle or cell-outline
crop a composite id says "one of these classes", and 0 says nothing.

| dataset | raw voxel (nm) | crops | complete | new | test | fit | not used |
|---|---|---:|---:|---:|---:|---:|---:|
| jrc_celegans-20250414 | 6 x 6 x 6 | 1 | 0 | 1 | 0 | 1 | 0 |
| jrc_cos7-1a | 2 x 2 x 2 | 12 | 10 | 1 | 2 | 9 | 1 |
| jrc_cos7-1b | 2 x 2 x 2 | 11 | 10 | 1 | 2 | 8 | 1 |
| jrc_ctl-id8-1 | 3.48 x 4 x 4 | 5 | 5 | 0 | 1 | 4 | 0 |
| jrc_fly-mb-1a | 4 x 4 x 4 | 6 | 6 | 0 | 1 | 5 | 0 |
| jrc_fly-vnc-1 | 4 x 4 x 4 | 6 | 6 | 2 | 1 | 5 | 0 |
| jrc_hela-2 | 5.24 x 4 x 4 | 26 | 23 | 0 | 5 | 21 | 0 |
| jrc_hela-3 | 3.24 x 4 x 4 | 19 | 15 | 3 | 3 | 16 | 0 |
| jrc_jurkat-1 | 3.44 x 4 x 4 | 20 | 17 | 3 | 3 | 17 | 0 |
| jrc_macrophage-2 | 3.36 x 4 x 4 | 18 | 15 | 0 | 3 | 15 | 0 |
| jrc_mus-cortex-2 | 8 x 8 x 8 | 2 | 0 | 2 | 0 | 2 | 0 |
| jrc_mus-cortex-3 | 4 x 4 x 4 | 7 | 0 | 7 | 0 | 7 | 0 |
| jrc_mus-cortex-4 | 8 x 8 x 8 | 5 | 0 | 5 | 0 | 5 | 0 |
| jrc_mus-heart-1 | 8 x 8 x 8 | 2 | 0 | 0 | 0 | 2 | 0 |
| jrc_mus-heart-4 | 8 x 8 x 8 | 4 | 0 | 4 | 0 | 4 | 0 |
| jrc_mus-heart-6 | 8 x 8 x 8 | 4 | 0 | 4 | 0 | 4 | 0 |
| jrc_mus-kidney | 8 x 8 x 8 | 33 | 18 | 10 | 4 | 29 | 0 |
| jrc_mus-kidney-3 | 8 x 8 x 8 | 1 | 0 | 0 | 0 | 1 | 0 |
| jrc_mus-kidney-4 | 8 x 8 x 8 | 6 | 0 | 6 | 0 | 6 | 0 |
| jrc_mus-kidney-glomerulus-2 | 4 x 4 x 4 | 1 | 0 | 0 | 0 | 1 | 0 |
| jrc_mus-liver | 8 x 8 x 8 | 40 | 27 | 22 | 3 | 37 | 0 |
| jrc_mus-liver-3 | 8 x 8 x 8 | 1 | 0 | 0 | 0 | 1 | 0 |
| jrc_mus-liver-8 | 8 x 8 x 8 | 10 | 0 | 10 | 0 | 10 | 0 |
| jrc_mus-liver-zon-1 | 8 x 8 x 8 | 42 | 24 | 1 | 5 | 36 | 1 |
| jrc_mus-liver-zon-2 | 8 x 8 x 8 | 19 | 8 | 0 | 2 | 17 | 0 |
| jrc_mus-nacc-1 | 4 x 4 x 4 | 1 | 1 | 0 | 0 | 1 | 0 |
| jrc_mus-salivary-1 | 8 x 8 x 8 | 10 | 3 | 10 | 1 | 9 | 0 |
| jrc_sum159-1 | 4.56 x 4 x 4 | 12 | 9 | 0 | 2 | 10 | 0 |
| jrc_sum159-4 | 8 x 8 x 8 | 18 | 17 | 1 | 3 | 14 | 1 |
| jrc_ut21-1413-003 | 8 x 8 x 8 | 18 | 18 | 0 | 4 | 14 | 0 |
| jrc_zf-cardiac-1 | 8 x 8 x 8 | 4 | 0 | 0 | 0 | 4 | 0 |
| **total** | | **364** | **232** | **93** | **45** | **315** | **4** |

"new" counts the crops that are in neither split of version 1: the 77 new to the pool, and the 16
crops version 1 set aside or dropped. The rarest classes in the test set are Golgi, lipid droplets
and peroxisomes (5 crops each), and ER exit sites and euchromatin (7 each).

**Label layers that are not CellMap crops (fit only).** The fit split also holds 15 label layers of
11 salamander annotation crops, which makes 330 fit entries. The crops are in three datasets lmd
holds since 2026-10-28 (`jrc_amphiuma-means-liver-1`, `jrc_axolotl-heart-1`, `jrc_axolotl-liver-2`;
the builder's `LAYERS`). CellMap's annotators painted them, but they are not ground-truth crops of
CellMap's tree: an annotation crop has one layer per structure instead of one combined map, a name
(`mito003`, `nucleus004`) instead of a crop number, and no list of the classes it annotates. Each
layer holds CellMap ids, and 0 where nothing is annotated, so an entry reads it like a
whole-organelle crop:

- **Six mitochondria crops**, each with its whole-mitochondria layer (`mito`, 50).
- **Five nucleus crops**, each with its nucleus layer (`nuc`, 37), painted at 64 nm on 8 nm raw.
  Four also have a chromatin layer (`hchrom` 24, `nucleo` 29, and in three `ne` 52), which is a
  second entry on the same box.

An entry is named `<dataset>_<annotation crop>`, with `_chromatin` added for a chromatin layer. The
builder takes a layer only if its metadata names CellMap ids by their CellMap meaning and its array
holds no other value, and only in a dataset that has no CellMap crop, so a layer cannot meet a test
crop. None can be a test crop: none annotates all 48 classes.

| dataset | annotation crop | raw / label voxel (nm) | entries | painted (share of the crop) |
|---|---|---|---:|---|
| jrc_amphiuma-means-liver-1 | mito001 | 8 / 8 | 1 | mito 17.56% |
| jrc_amphiuma-means-liver-1 | mito004 | 8 / 8 | 1 | mito 3.61% |
| jrc_amphiuma-means-liver-1 | nucleus001 | 8 / 64 | 2 | nuc 10.91%, hchrom 5.17%, nucleo 0.10% |
| jrc_axolotl-heart-1 | mito002 | 8 / 8 | 1 | mito 11.71% |
| jrc_axolotl-heart-1 | mito005 | 8 / 8 | 1 | mito 2.56% |
| jrc_axolotl-heart-1 | nucleus005 | 8 / 64 | 1 | nuc 5.01% |
| jrc_axolotl-heart-1 | nucleus006 | 8 / 64 | 2 | nuc 4.18%, hchrom 0.98%, nucleo 0.02%, ne 0.60% |
| jrc_axolotl-liver-2 | mito003 | 8 / 8 | 1 | mito 2.06% |
| jrc_axolotl-liver-2 | mito006 | 8 / 8 | 1 | mito 3.48% |
| jrc_axolotl-liver-2 | nucleus003 | 8 / 64 | 2 | nuc 2.92%, hchrom 0.87%, nucleo 0.17%, ne 0.24% |
| jrc_axolotl-liver-2 | nucleus004 | 8 / 64 | 2 | nuc 11.70%, hchrom 2.17%, nucleo 0.25%, ne 1.43% |

Not taken: the same crops' other layers. Their `daughter` and combined layers hold id 78
(`mito_daughter_sdm`), which `classes.csv` does not have, and their two `atomic` layers use the
annotators' own ids 1-4. One oddity is kept as it is: the nucleus layer of
`jrc_amphiuma-means-liver-1` nucleus001 holds a single voxel of `hchrom`.

**Intensity windows.** Each volume entry carries `normalize_min` / `normalize_max`: the p0.1-p99.9
window that lmd-configs' registry holds for the volume the crop was cut from (the full volume's where
it has one, else the lmd store's). Scoring does not read them. The views open the raw with them,
which the 16-bit stores need.

## Scoring

- **On the label grid.** `semantic_seg` scores each crop on its label array's own grid. The
  prediction is placed by its OME geometry, and each label voxel takes the class of the prediction
  voxel holding its centre. A model may predict at any resolution; a 2 nm crop is still scored at 2 nm,
  and two rows that predicted at different resolutions score the same voxels.
- **Whole crops.** A row's region is the crop in label voxels. It is whole only when the prediction
  covered every label voxel, and a table holds only rows that scored the same regions.
- **Metric.** One confusion matrix is pooled over all test crops. The ranking is mean IoU over the
  48 classes (all present in both test sets), with mean Dice and per-class IoU also reported. The
  pooled confusion matrix is kept in each record (`details.semantic.confusion`), so another class
  grouping can be scored without re-reading a voxel.
- **Ignored voxels.** Voxels whose truth is 0 are left out (`ignore_truth = [0]`). In complete crops,
  0 occurs in only five crops (`jrc_mus-liver-zon-1` 319, 320; `jrc_ut21-1413-003` 191, 196, 214).
  There it covers 0.5-2.4% of the crop: lipid-droplet regions CellMap marked unknown for `cyto`,
  `ld_mem` and `ld_lum`. CellMap leaves them out of those three classes only; here they are left out
  of all classes.

## Submitting

One artifact per test volume, named `<volume>.zarr` (the volume names in `data/test.yaml`), each a
single-level OME-Zarr group:

- spatial axes `z`, `y`, `x`, in nanometres, in that order, with the group's `multiscales` giving
  the voxel size and the centre of the first voxel (OME's convention, which lmd and CellMap follow);
- covering the whole crop. The crops are small (median 100 voxels per side at 8 nm), so predict over
  the crop with surrounding context and the scorer keeps the crop;
- either `kind = "class_labels"`, uint8 CellMap ids with `background_id = 0`, scored by
  `identity.toml`; or `kind = "class_scores"`, channel *k* scoring CellMap id *k*, scored by
  `argmax.toml`. Labels are about 1% of the size.

```bash
mia-evals score configs/cellmap_organelle_semantic_v2/identity.toml --test <artifacts> --run-dir <run>
```

## Reference numbers

Scored on the real configs with artifacts that hold no model (`controls/` beside each task's other
outputs on `/nrs`, `make_controls.py`). Mean IoU over the 48 classes:

| arm | what it is | `cellmap_organelle_semantic_v1` | `..._fewshot_v1` | `..._v2` |
| --- | --- | ---: | ---: | ---: |
| `truth` | the label crop itself | 1.0000 | 1.0000 | 1.0000 |
| `raw_mode` | the truth block-mode-downsampled to the raw's grid: a perfect model at the raw's resolution | 0.9040 | 0.9115 | 0.9027 |
| `8nm_mode` | the same at 8 nm | 0.8527 | 0.8596 | 0.8585 |
| `constant_cyto` | every voxel cytosol | 0.0240 | 0.0247 | 0.0243 |

- **`truth` is the pipeline check.** It confirms the grid placement end to end on every crop. In
  version 2 that includes the test crop read from CellMap's own tree.
- **The resolution arms are ceilings.** Even a perfect prediction loses about a tenth of the score at
  the raw's resolution, mostly on the thin classes: membranes and microtubules fall to about 0.8 IoU.
  It loses about a seventh at 8 nm.
- **`constant_cyto` is the floor.** It scores 0.44 in pixel accuracy, which is why the ranking is
  on IoU.
- **Cost.** Scoring a submission takes about 75 s (43 crops) or 5 min (193), and about 18 GB of
  memory.

**Annotator agreement.** In the six regions version 1 set aside, one annotation was scored against
another with the same metric: mean IoU 0.46-0.68 per pair, and 0.617 pooled over the regions (mean
Dice 0.729, 23 classes present). Those six regions come from four datasets, so this is indicative
only. If they are typical, a model that agrees with CellMap's annotators as well as they agree with
each other scores about 0.6. (Measured on version 1's 13 crops; version 2 trains on these regions.)
