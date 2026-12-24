# mia-evals

`mia-evals` scores model predictions on volumetric instance and semantic segmentation tasks, and maintains a per-task
leaderboard of the results, published at [ai-hhmi.github.io/mia-evals](https://ai-hhmi.github.io/mia-evals/).

The central idea is that `mia-evals` scores **model predictions** and does not have to know anything about
the model that generated those predictions. Model predictions are saved in a self-describing Zarr array 
called a prediction artifact, and `mia-evals` simply reads that artifact and scores it.

[`mia-train`](https://github.com/AI-HHMI/mia-train) is our sister repository that trains models and
writes prediction artifacts. The prediction artifact is the whole interface between the two repositories. 
`mia-train` trains a model and runs inference with it, writing the result to a Zarr array. `mia-evals` then 
picks up that array and does everything afterwards: post-processing it into a labelling, scoring that labelling
against ground truth, writing a record, and rendering the leaderboard.

Prediction artifacts do not have to be generated via `mia-train` as long as they satisfy a few basic requirements
(see [below](#prediction-artifacts)).

## Installation

`mia-evals` requires Python 3.11 or newer, and is developed and tested on 3.14. After cloning the
repo, install in editable mode:
```bash
pip install -e .
```

This installs everything needed to score every task in this repository, produce the figures, and 
render the leaderboard.

For development, add the `[dev]` extra, which brings in `pytest`, `ruff` and `mypy`:
```bash
pip install -e '.[dev]'
```

### `funlib.evaluate`

The `skeleton_erl` metric computes expected run length through
[`funlib.evaluate`](https://github.com/funkelab/funlib.evaluate), which is not on PyPI and cannot be
declared as a normal dependency. So, if you need to do skeleton scoring, install it explicitly:

```bash
pip install cython scipy
pip install --no-build-isolation git+https://github.com/funkelab/funlib.evaluate.git
```

### Verifying an installation

Run these from the repository root (the leaderboard commands default to the checkout's
`leaderboard/`, or to `./leaderboard/` for a non-editable install):

```bash
mia-evals --help                   # the scorer
mia-evals leaderboard --check      # confirms the committed table matches the records
pytest -m unit                     # requires the `dev` extra
```

Expect `pytest -m unit` to report a small number of skips if you have not installed
`funlib.evaluate`.

## Quick start

Scoring takes three steps. The first step typically takes place in whichever repository produced the model.

```bash
# 1. Produce prediction artifacts for both halves of the eval set. This step belongs to the producer, not to mia-evals.
python <mia-train>/src/predict.py <run_dir> --step 50000 --data-config configs/lmd_neuron_instance_v1/data/test.yaml --out <artifacts>/test
python <mia-train>/src/predict.py <run_dir> --step 50000 --data-config configs/lmd_neuron_instance_v1/data/fit.yaml  --out <artifacts>/finetune

# 2. Fit the post-processing hyperparams on the finetune half, report on the test half, and write a record.
mia-evals score configs/lmd_neuron_instance_v1/cc_threshold_size_filter.toml \
    --val <artifacts>/finetune --test <artifacts>/test --run-dir <run_dir>

# 3. Rebuild a table from its records. Scoring already does this for the task it scored; this is for after editing or removing a record by hand.
mia-evals leaderboard --task lmd_neuron_instance_v1         # one task
mia-evals leaderboard                                       # every task, plus the index
```

To visualize a prediction (which is usually the fastest way to understand a disappointing score), *e.g.*:

```bash
mia-evals-viz-segmentation --prediction <artifacts>/test/kasthuri15_ac4.zarr --logit 3 --min-size 50000   # the values the scorer fitted (postprocess.params in the record)
mia-evals-viz-segmentation --prediction <labellings>/test/kasthuri15_ac4.zarr --min-size 50000            # a stored labelling needs no --logit
```

`mia-evals`, `mia-evals-viz-affinities` and `mia-evals-viz-segmentation` are installed console
entry points, so none of them depend on the working directory.

## Prediction artifacts

An artifact is a **single-resolution Zarr array** carrying a few attributes. It may be written in either of two forms, which score identically:

- a bare Zarr array, which is what the `write_artifact` helper below produces; or
- a single-level OME-Zarr group whose `multiscales` name exactly one dataset (mia-train's
  `predict.py` writes `<volume>.zarr/s0`). The group's attributes count as the artifact's, and its
  OME voxel size and offset let a neuroglancer view place the prediction on the raw volume; a
  bare array is viewable too, but without that placement.

Zarr v2 and v3 are both readable, and any store `zarr.open` accepts will do. A multiscale *pyramid*
is rejected, even though the source volumes read through `miao` are pyramids: scoring compares one
voxel lattice against the ground truth, and a pyramid does not say which level that should be. If
your prediction is already a pyramid, point at a single level's path, such as `prediction.zarr/s0`.
Beyond the single-level `multiscales` entry, no OME-NGFF metadata is required for scoring: the
attributes below are the entire contract.

Required attributes:

| attribute | required | meaning |
| --- | --- | --- |
| `kind` | always | one of the seven kinds in the table below, which decides what may post-process it |
| `background_id` | labelling kinds only | the value meaning "no object here", commonly `0` |

`background_id` is required rather than assumed for `instances` and `class_labels` because
thresholded connected components emit `0` for "no affinity edge survived here", which happens at
real membrane and also wherever the model was merely unsure. That is a different claim from
"background", and a producer whose `0` is a genuine instance would otherwise have its largest
object scored as background, yielding a plausible-looking wrong number.

Optional attributes, each with a specific effect when present:

| attribute | default | meaning |
| --- | --- | --- |
| `origin` | all zeros | the array corner's position within the source volume, in absolute voxel coordinates; a block of a volume must state it or it is scored against the wrong region |
| `ignore_id` | none | a value meaning "unannotated, do not score", commonly `-1` |
| `convention` | empty | free text describing any transform already applied, such as `sigmoid(0.2 * logit)` |
| `source_path` | none | the store the prediction was made from; when present, scoring refuses to match the artifact to a task volume with a different path |
| `covers_full_box` | none | whether the array covers the volume's whole annotated region; decides whether a skeleton is cropped to the artifact and whether a row is labelled a sub-region |
| `run`, `step` | none | name the record (`<run>.step<step>.<route>`); the table groups the entries of one `run` and shows `step` in its own column |
| `run_dir` | none | where the producing run's `resolved_config.json` and git commit are copied from when `--run-dir` is not given, and the checkpoint link in the table |
| `pretraining` | none | what the model was initialized from, in your own words, such as `Cellpose-SAM (cpsam)`, or `none` for a model trained from scratch; shown as written in the table's `pretraining` column. A mia-train run needs none: its stages are read from its run directory |
| `description` | none | one line about the model, listed with the run under its table |
| `source_image_key` | `raw` | the image array in the source store that a neuroglancer view shows under the prediction |

Anything else you add is preserved and copied into the record, so producers are encouraged to write
whatever provenance they have, such as patch size and stride.

When an artifact is opened, two rules are enforced, so a mislabelled one fails immediately rather
than after an hour of scoring: 
- The **channel count must match the declared kind**: `affinity` needs
exactly two channels per spatial axis, `boundary` and `sdt` exactly one, and `instances` and
`class_labels` no channel axis at all. 
- The **dtype must match the declared kind**: labelling kinds
must be an integer type, because float32 represents integers exactly only below `2**24`, so a
labelling stored as float would silently merge distinct ids while still reading back as a valid
labelling.

The simplest way to produce a conforming artifact is by using the helper function `write_artifact`, *e.g.*:

```python
from artifact import write_artifact

write_artifact(
    "prediction.zarr", labels, kind="instances",
    background_id=0, origin=(0, 0, 0),
    run="my_run", step=50000,          # any extra keyword is kept as provenance
    # The following arguments are optional. These appear on the leaderboard entry and provide 
    # additional information about the model that produced these artifacts.
    pretraining="Cellpose-SAM (cpsam)", description="fine-tuned on the task's fit split",
)
```

This helper function needs the whole prediction array in memory (`labels` in the above example). If you write the zarr store yourself, for example, because your program predicts a large volume tile by tile, you must set the same attributes on it yourself. The scorer reads only the store and its attributes, so it treats both kinds of artifact the same way.

## Scoring

Every evaluation follows the same four stages, and each stage is a registry you can extend without
touching the engine.

**The artifact kind** describes what is in the file, and is recorded in the artifact's own
attributes. A **post-processor** converts that kind into one of exactly two scoreable forms: an
instance labelling or a class labelling. A **metric** attaches to one of those two canonical forms,
never to an artifact kind, which is why expected run length neither knows nor cares whether the
labelling arrived as affinities, as a watershed, or as a finished mask from a collaborator. A
**task** supplies the ground truth and decides which region is scored.

### Artifact kinds

| kind | array shape | post-processors | canonical form |
| --- | --- | --- | --- |
| `affinity` | `(2·rank, *spatial)` | `cc_threshold`, `mws` | instance labelling |
| `instances` | `(*spatial)`, integer | `identity` | instance labelling |
| `class_scores` | `(K, *spatial)` | `argmax`, `per_class_threshold` | class labelling |
| `class_labels` | `(*spatial)`, integer | `identity` | class labelling |
| `boundary` | `(1, *spatial)` | none yet | instance labelling |
| `embedding` | `(D, *spatial)` | none yet | instance labelling |
| `sdt` | `(1, *spatial)` | none yet | instance labelling |

The last three kinds are recognised but have no post-processor, so an artifact of those kinds
currently cannot be scored. Adding one is the normal way to extend the repository.

### Post-processors

| name | accepts | produces | swept parameters |
| --- | --- | --- | --- |
| `cc_threshold` | `affinity` | instances | `logits`, `min_sizes`, `fill_distances` |
| `mws` | `affinity` | instances | `repulsive_strides`, `min_affinities`, `min_sizes`, `fill_distances` |
| `identity` | `instances`, `class_labels` | either | none; `min_sizes`, `fill_distances` for `instances` |
| `argmax` | `class_scores` | classes | none |
| `per_class_threshold` | `class_scores` | classes | `thresholds` |

- `cc_threshold` thresholds the affinities and takes connected components. 
- `mws` runs a mutex watershed, which uses the long-range affinity channels. It is generally more accurate than `cc_threshold` but far more expensive: it runs on one core, and a volume takes up to 93 bytes of memory per voxel.
  `mia-evals score` goes through the volumes one after another. For a task with many or large volumes, compute the watersheds first, with one job per volume, and give the scorer the same `--scratch`, where it finds them:
  ```bash
  mia-evals watershed <config> --test <artifacts>/test --val <artifacts>/fit --scratch <dir> --volume <name>
  ```
  `min_affinities` lists minimum affinities to try: nothing merges on an affinity below the minimum. Without one (`[0]`,
  the default), weakly connected voxels around a neuron can merge into a false shell. When the watersheds are computed
  first, several minimums take about as long as one, and about 5 bytes more per voxel.
- `identity` keeps the provided segmentation as is without any changes, _i.e._ it is effectively a no-op.

The three instance post-processors take the same two add-ons, applied in this order: 
- `min_sizes` drops every segment below a voxel count 
- `fill_distances` then grows the surviving segments into the background within that many voxels (Euclidean; `"all"` for no
limit). 
Both are swept jointly with the post-processor's own settings and fitted on `[data.fit]`,
and their default, `[0]`, adds nothing.

### Metrics

| name | canonical form | ranks on | also reported |
| --- | --- | --- | --- |
| `voxel_instance` | instances | `pq` (panoptic quality) | VOI split and merge, SQ, RQ, adapted Rand error |
| `skeleton_erl` | instances | `nerl` (normalised expected run length) | VOI split and merge, merger and split counts |
| `semantic` | classes | `mean_iou` | mean Dice, pixel accuracy, classes present |

### Tasks

Currently, `mia-evals` supports `instance_seg` and `semantic_seg`. 

For instance segmentation, `[task].truth_kind` selects where the ground truth comes from:
- `skeleton`: a traced skeleton, read from `[task].skeleton_name` inside the volume's Zarr group
  (default `skeleton.pkl`; `{volume}` in it is replaced by the volume's name, so one store can hold
  one skeleton per scored volume, e.g. `skeletons/{volume}.pkl`). Node positions are absolute voxels
  of the store, in the order the graph's `axes` attribute names; a stored labelling is then read only
  at the nodes, never in full
- `instances`: a dense instance labelling, read from the volume's own label array over the region the artifact covers
- `instances_resampled`: a dense instance labelling written by the producer on the prediction's own grid

`instances_resampled` exists because a prediction is not always on the volume's own voxel grid. If
the producer resampled the image before predicting (a 6 nm volume predicted at 8 nm, say), one
prediction voxel is no longer one label voxel, and no `origin` can line the prediction up with the
volume's labels. Only the producer knows the exact grid it used, so it writes the ground truth onto
that grid as a second artifact, and the scorer compares the two arrays voxel for voxel.

`semantic_seg` has no `truth_kind`. Its truth is always the volume's label array, scored on that
array's own grid: the prediction is placed by its OME geometry, which it must therefore declare, and
each label voxel takes the class of the prediction voxel holding its centre. Truth painted at 2 nm is
then scored at 2 nm whatever resolution a model ran at; see [docs/cellmap.md](docs/cellmap.md).

## Scoring configs

Configs are laid out one directory per task, named exactly as the task: `configs/<task_name>/<route>.toml`
is a scoring config (its file name is its route) and `configs/<task_name>/data/{test,fit}.yaml` are that
task's data configs, referenced from the scoring config as `data/test.yaml`. A scoring config says which task is scored (`task_name`,
the reported volumes and the ranking metric), where the post-processing sweep is fitted, and which
post-processing route turns the artifact into a labelling; several scoring configs may score one
task through different routes, as `mws_size_filter.toml` and `cc_threshold_size_filter.toml` do. Data is referenced as `miao` YAMLs rather
than restated, so prediction and scoring read the same volume definitions.

```toml
task_name = "lmd_neuron_instance_v1"

[data.test]                                      # the reported volumes
config_path = "data/test.yaml"

[data.fit]                                       # where the sweep below is fitted; may not share a volume with test
config_path = "data/fit.yaml"

[task]
name = "instance_seg"
truth_kind = "instances_resampled"   # <volume>.gt.zarr beside each prediction, written by mia-train's predict.py

[postprocess]
name = "cc_threshold"
logits = [0, 3, 6]                   # fitted on --val, applied to --test
min_sizes = [0, 500, 5000, 50000]    # drop components below N voxels; swept like the threshold

[metric]
names = ["voxel_instance"]
rank_by = "voxel_instance"           # ranks on its `primary` key, pq; direction is the metric's own
```

The config's file name is its route: the last part of every record's identifier (see below), so a
record always says which config scored it, and two configs of one task can never collide. It is not
a setting, and a config that sets `route` is refused. A file is named for what it runs: the
post-processor, then `_min_affinity` if it sweeps `min_affinities` beyond `[0]`, `_size_filter` if it
sweeps `min_sizes`, `_fill` if it sweeps `fill_distances`, and optionally a variant after that. So
`mws_size_filter.toml` runs `mws` with a size filter, `mws_min_affinity_size_filter.toml` adds a minimum
affinity, `mws_size_filter_fill.toml` a fill, `identity_size_filter.toml`
size-filters a finished labelling, and `mws_blockwise_1024.toml` is a variant of
`mws_blockwise.toml`; `pytest -m unit` checks every config's name against its settings. The name
says what a config can apply, not what its fit chose: a row fitted at `min_size = 0` under
`mws_size_filter` applied no filter. Routes were a setting until 2026-10-10; the records of the
routes renamed then (`size_filter`, `mws`, `mws_fill`, `cc_threshold`, and `mws` over stored
labellings in the lmd tasks) were renamed with them, their scores and links unchanged.

`rank_by` names a metric rather than one of its keys. Which number ranks, and whether
higher is better, are properties of the metric class, so a config cannot declare a ranking direction
that contradicts the metric it ranks on.

## Validation and test splits

`mia-evals score` takes two sets of artifacts. It sweeps the post-processor's parameters over
`--val`, selects whichever scores best there, applies that single choice to `--test`, and reports
only the test numbers.

Which volumes form each split is declared in the scoring config: `[data.test]` names the reported
volumes and `[data.fit]` the ones the sweep is fitted on. Each names a data config and may add a
`volumes = [...]` filter to select a subset of it, so a split can be its own YAML
(`fit.yaml` beside `test.yaml` in the task's `data/`, which makes the split obvious from the file name) 
or a filter over one dataset-wide YAML. The loader refuses a fit split that shares a volume 
with the reported one, and the scorer refuses `--val` for a task that declares no `[data.fit]`. 
A task whose post-processor has a single candidate (such as `identity`) needs no fit split and may write 
a plain `[data]` with `config_path`.

## The leaderboard

Every file under `leaderboard/` is generated and should not be edited by hand. The directory holds
one subdirectory per task:

```
leaderboard/
  README.md                        index: which tasks exist, and how many entries. No scores.
  index.html                       every task's table on one sortable page; GitHub Pages serves it
  fileglancer_shares.json          untracked: this machine's fileglancer data-link keys (see below)
  <task_name>/
    README.md                      that task's table, rendered from ./records/
    records/<identifier>.json      one record per evaluation
```

**Record names.** A record is named `<run>.step<N>.<route>`, and only that way: `<run>` is the
name of the run directory that was passed to the producer's `predict.py` (which already carries the
experiment, the arm and the launch time, e.g. `gary__1a_dinov3_axial_subpixel_20260916_215544`),
`<N>` the checkpoint step, `<route>` the scoring config's file name. So
`lmd1__2c_dinov3_lvd_ft_subpixel_20260824_183919.step50000.cc_threshold_size_filter` says exactly which checkpoint was
scored and how, and its checkpoint directory can be found by name. Scoring a run, step and route that already has a record is refused rather than
overwritten; delete the old record if the new scoring supersedes it, or save the config under a
file name of its own if it is a different protocol.

**Tables.** A table lists runs. All entries of a run, meaning its checkpoints through each scoring
route, sit together, sorted by the route's name and then by step, and the run takes the rank of its
best entry, which is marked.
On the page a run is one line, and its name unfolds its entries. A table does not show record
names. Three columns state what a name holds:

| column | shows | taken from |
| --- | --- | --- |
| `model` | the run's config name, such as `1a_base_250k` | the run directory's `resolved_config.json`; without one, the artifact's `run` |
| `pretraining` | the run and step that the model was initialized from, such as `lmd_ssl_v3 / 1a_base / step 250k`; the file name of a published checkpoint; `none` for a model trained from scratch | the artifact's `pretraining` if it has one, else the run directory; `—` when neither states it |
| `step` | the checkpoint | the artifact's `step` |

For a mia-train run, `mia-evals score` follows `init.path` from run directory to run directory and
stores every stage in the record as `provenance.lineage`: the scored run, then each earlier run
with the checkpoint taken from it. The list ends at a published checkpoint, at `scratch`, or at a
run whose directory no longer exists. The stages of each run are listed under its table, and
behind the run's name on the page.

`mia-evals score` writes the record and re-renders that task's table, so the two cannot drift
apart through a forgotten second command; every other task's file is left untouched.
`mia-evals leaderboard` rebuilds everything, and `--task <name>` rebuilds a specific task. A
record carries the scores per volume and in aggregate, the producing run and step, that run's
resolved config and git commit copied inline, the stages it was initialized from, the post-processor and the parameters that won on
validation, the exact region scored, the paths of the artifacts and kept labellings, the
neuroglancer view links, and the versions of every component. Copying the provenance inline rather than
referencing it means a record stays checkable after its run directory has been deleted. Records are git-tracked, 
so a new entry arrives as a reviewable diff.

**What defines a task:** A task is defined by its name, its reported volumes together with their ground truth 
(store path, label key or skeleton, bounding box), and the metric it ranks on. The
post-processor, the route the truth is read by (`truth_kind`), the split a sweep was fitted on and
the producer are properties of a submission, recorded in full and shown as columns where they vary
within a table. `mia-evals score` refuses a record whose test set or ranking metric differs from
the records already under its `task_name`, and rendering or checking a task whose records disagree
fails the same way. Anything scored on a different set, or ranked differently, needs its own task
name.

**Archived tasks:** The page lists old tasks that are no longer actively worked on in a fold named
"Archived tasks". The fold sits below the current tasks and stays closed until its title is
clicked. `ARCHIVED` in `src/report/page.py` names these tasks, without their version. To move a
task in or out, edit that list and run `mia-evals leaderboard`. Only the page's list changes:
`mia-evals` scores an archived task and renders its table like any other.

## Task versions

Every task name ends with a version number, `<task>_v<N>`, and each version is a complete task of its own.
When more or better annotated data becomes available, the task can get a new version. The old one stays
in the repository and on the leaderboard, so a new model can still be scored against earlier
results. For example, `lmd_neuron_instance_v1` (4 test volumes) and `lmd_neuron_instance_v2` (7 test volumes)
are two versions of one task.

- **Name:** `<task>` describes the actual task, and `N` is a whole number that goes up with each update of the task. 
`mia-evals score` refuses a `task_name` without a version number, and `pytest -m unit` checks that every directory under 
`configs/` is named `<task>_v<N>`.
- **Self-contained:** A version has its own `configs/<task>_v<N>/` and `leaderboard/<task>_v<N>/` directories.
  Versions share no files.
- **Frozen:** A version's test split, fit split and ranking metric do not change after its first
  record. Adding, dropping or replacing a volume makes version `N+1`. A new post-processing route
  does not.
- **Own splits:** A model on a version's table is fine-tuned on that version's fit split and scored
  on that version's test split. A volume may change sides between versions, so a model fine-tuned
  for one version must not be scored on another. `mia-evals` does not check this.
- **No ranking across versions:** Each version has its own table, and numbers from two versions do
  not compare.

To make version `N+1`, copy `configs/<task>_v<N>/` to `configs/<task>_v<N+1>/`, change `task_name` in
its scoring configs, edit the two data configs, and score one model as described in
[Adding a task](#adding-a-task) below.

## Adding a task

A new task, meaning a new leaderboard table, needs no code if it uses an existing task type
(`[task].name`), post-processor and metric. It only takes a config directory and one scored model:

1. **Write the configs:** Create `configs/<task_name>/` as described under
   [Scoring configuration](#scoring-configuration): one `<route>.toml` per post-processing route, plus
   `data/test.yaml` and, if the post-processor sweeps parameters, `data/fit.yaml`. The directory must
   be named after the task and each scoring config after its route, and the task name must end in its
   version (`_v1` for a new task, see [Task versions](#task-versions)); `pytest -m unit` checks these
   rules.
2. **Check the ground truth:** It must be where the task's `truth_kind` reads it (see [Tasks](#tasks)),
   for example a `label_key` and `bounding_box` for each volume when `truth_kind = "instances"`. Data
   that cannot be read as released gets a builder under `src/truth/` (`python -m truth.<dataset>`).
3. **Settle the task before scoring it:** The first record fixes the task: its test volumes with their
   ground truth, its ranking metric, and the region scored in each volume, which follows from how the
   predictions were tiled. Later records that differ are refused, so changing the test volumes or
   the ranking metric afterwards needs a new version of the task (see
   [Task versions](#task-versions)), and changing the scored region needs every existing record
   re-scored.
4. **Score one model** (see [Quick start](#quick-start)): This creates `leaderboard/<task_name>/` and
   adds the task to `leaderboard/README.md` and `leaderboard/index.html`. There is no list of tasks to
   edit.
5. **Check and commit:** Run `pytest -m unit` and `mia-evals leaderboard --check`, then commit
   `configs/<task_name>/` together with the changed files under `leaderboard/`.

A task that needs a new task type, post-processor or metric also needs new code; see
[Extending `mia-evals`](#extending-mia-evals).

## Repository layout

| path | contents |
| --- | --- |
| `src/artifact.py` | reads a prediction artifact and its self-describing attributes |
| `src/config.py` | parses and validates a scoring config |
| `src/evaluate.py` | the `mia-evals` command: the scoring engine and the CLI |
| `src/components.py` | imports every implementation so the registries populate |
| `src/tasks/` | ground truth and scored region, per task type |
| `src/postprocess/` | artifact kind to canonical form, including the mutex watershed |
| `src/metrics/` | the metrics, each declaring its own primary key and direction |
| `src/report/` | the record format, the leaderboard renderer, and the fileglancer / neuroglancer links |
| `src/viz/` | the two figure commands |
| `src/truth/` | builds a task's benchmark data from a public release (`python -m truth.<dataset>`) |
| `src/utils/` | two modules recycled verbatim from BANIS; see `ACKNOWLEDGEMENTS.md` |
| `configs/<task_name>/` | one directory per task: `<route>.toml` scoring configs (task + splits + post-processing route) and `data/{test,fit}.yaml`, the `miao` data configs of that task |
| `docs/controls.md` | control experiments: baseline task metric scores without a model |
| `docs/neurite_tracing.md` | the zebrafinch neurite tracing tasks: protocol, published numbers, data, how to submit |
| `docs/cellmap.md` | the CellMap organelle semantic tasks: classes, splits, scoring, how to submit, reference numbers |
| `tests/unit/` | fast, single-process tests |

## Extending `mia-evals`

Adding a post-processor, a metric or a task requires writing a class, decorating it with the 
relevant registry, and adding an import line to `src/components.py`. The engine and the registries
themselves do not change. A post-processor declares which artifact kinds it `accepts` and which
canonical form it `produces`, and returns its parameter sweep from `search_space()`; the runner
handles fitting that sweep on the validation data. A metric declares its canonical form, its `primary` key
and its direction.

## Testing

```bash
pytest                  # everything
pytest -m unit          # fast, no large data or external packages
pytest -m parity        # pins voxel_instance's VOI to funlib.evaluate's numbers; skipped without funlib
```

## Licence

MIT, and MIT upstream. Two modules in `src/utils/` are used verbatim from BANIS, whose notice travels
with them in [`third_party_licenses/banis-MIT.txt`](third_party_licenses/banis-MIT.txt). See
[ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md) for what was recycled, from whom, and why those two files must not be tidied.