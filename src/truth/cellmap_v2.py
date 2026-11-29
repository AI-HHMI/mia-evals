"""`cellmap_organelle_semantic_v2`: its split, data configs and scoring configs.

    python -m truth.cellmap_v2 --configs configs [--dry-run]

Writes

    configs/cellmap_organelle_semantic_v2/data/{test,fit}.yaml    data configs, one volume per crop
    configs/cellmap_organelle_semantic_v2/{identity,argmax}.toml  scoring configs, 48-class table

and prints the tables docs/cellmap.md carries.

Version 2 is version 1 (`truth.cellmap`, built 2026-10-08) plus every crop that became usable
since. Its crops come from two places: lmd-v0.0.1, which gained eight CellMap datasets with
annotated crops (and holds one more CellMap crop outside its CellMap folders, `ELSEWHERE`), and
CellMap's own tree, for the crops lmd does not hold whose labels are in CellMap's public bucket
(`PUBLIC`). Its fit split also takes label layers of lmd that are not CellMap ground-truth crops
but paint CellMap's ids (`LAYERS`). There is no fewshot version 2.

**The rules** (decided with the user 2026-11-29: a test crop is fully annotated, everything else
usable is a fit crop; evidence in docs/cellmap.md):

- **Version 1's crops keep their side.** Its 43 test and 228 fit crops are read from its data
  configs, and each must come out of this builder exactly as it stands there.
- **A test crop is complete**: it annotates all 48 classes the challenge scores
  (`truth.cellmap.TESTED`). The new test crops are
  - the complete crops the CellMap challenge itself holds out as test crops (`CHALLENGE_TEST`); its
    partial test crops are fit crops, like every other partial crop (user, 2026-11-29);
  - in a dataset new to the task, `TEST_FRACTION` of its complete crops (rounded, in whole groups
    of overlapping crops): the choice that brings the per-class test shares closest to
    `TEST_FRACTION`, the measure version 1 drew by.
  A complete crop that is new in a dataset version 1 already drew from is a fit crop.
- **Every other usable crop is a fit crop**, partial ones included.
- **Regions painted more than once** (`REANNOTATED`) are never test crops: which annotation is
  "the truth" there is not ours to pick. Version 1 set them aside; here every annotation of them
  is a fit crop.
- **Not used:** version 1's dropped near copy (`truth.cellmap.NEAR_COPIES`), and any crop whose
  box intersects a test crop's.
- **Label layers that are not CellMap crops are fit entries** (user, 2026-11-29): the layers
  `LAYERS` names, one entry per layer, as lmd holds them. A layer enters only if its metadata names
  CellMap ids by their CellMap meaning (`LAYER_CLASSES`), its array holds no other value, and its
  dataset has no CellMap crop in the pool, so it cannot meet a test crop. Two layers of one
  annotation crop are two entries on the same box.
- Each volume's `bounding_box` is its crop in the raw's level-0 voxels (checked to be whole voxels,
  clipped to the raw) and its `resolutions` the raw's own voxel size, as in version 1.
  `normalize_min` / `normalize_max` are the intensity window lmd-configs' registry (`WINDOWS`)
  holds for the volume the crop was cut from: scoring does not read them, the views open the raw
  with them.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import itertools
import math
import os
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
import zarr

from .cellmap import (
    CELLMAP,
    LABEL_GROUP,
    LMD,
    MIN_CROPS_PER_CLASS,
    NEAR_COPIES,
    TEST_FRACTION,
    TESTED,
    class_table,
    read_classes,
    scoring_toml,
)

TASK = "cellmap_organelle_semantic_v2"
PREVIOUS = "cellmap_organelle_semantic_v1"
PATCH = (128, 128, 128)
IMAGE_KEY = "recon-1/em/fibsem-uint8"            # the published image in CellMap's own tree

#: The crops of CellMap's own tree that lmd does not hold and whose labels are in its public
#: bucket, `janelia-cosem-datasets` (listed 2026-11-29). Read in place: raw and labels from the
#: dataset's zarr. One more is public and left out: `jrc_atla24-b9-2` crop 1021 (nuclei at 64 nm).
#: Its image is zarr v3 and its labels zarr v2, which one volume entry cannot name, and the
#: registry holds no intensity window for it (the dataset is not in lmd).
PUBLIC = {
    "jrc_cos7-1a": (247,),
    "jrc_hela-3": (102,),
    "jrc_mus-kidney": (558, 985, 989, 1026, 1027, 1028, 1029, 1030, 1031, 1032),
    "jrc_mus-liver": (546, 547, 548, 549, 1038, 1039, 1040, 1041, 1042, 1043, 1044,
                      1118, 1119, 1120, 1121, 1122),
}
#: The CellMap challenge's own test crops among them (its `test_crop_manifest.csv`; the labels of
#: its other 13 are not released). A complete one is a test crop here, a partial one a fit crop.
CHALLENGE_TEST = {("jrc_mus-kidney", 558), ("jrc_mus-kidney", 985), ("jrc_mus-kidney", 989)}

#: Regions painted more than once by different annotators: version 1's six
#: (`truth.cellmap.REANNOTATED`), two of them with the further annotations CellMap's tree holds
#: (546, 548 on the box of 171 and 416; 547, 549 on one box that overlaps 172 and 417).
REANNOTATED = (
    ("jrc_fly-vnc-1", (173, 185)),
    ("jrc_hela-3", (101, 181)),
    ("jrc_jurkat-1", (126, 180, 182)),
    ("jrc_mus-liver", (157, 183)),
    ("jrc_mus-liver", (171, 416, 546, 548)),
    ("jrc_mus-liver", (172, 417, 547, 549)),
)

#: CellMap crops lmd holds outside its `*CellMap*` folders (found 2026-11-29): (lmd store, label
#: group, CellMap's dataset, crop number). The label group is CellMap's combined `all` array.
ELSEWHERE = (
    ("em-celegans-funceworm-jrc-20250414/crop-001.zarr",
     "manual_gt-all_organelles-cellmap_crop1086_all", "jrc_celegans-20250414", 1086),
)

#: Label layers of lmd that are not CellMap ground-truth crops but paint CellMap's ids as they
#: stand: the whole-organelle layers of the salamander annotation crops (user, 2026-11-29; mia-evals
#: issue #7). (lmd store, annotation crop, label group, suffix of the entry's name.) Each is a fit
#: entry named `<dataset>_<annotation crop><suffix>`. The crops' other layers are left out: their
#: `daughter` and combined layers hold id 78, which `classes.csv` does not have, and their `atomic`
#: layers the annotators' own ids 1-4.
_AMPHIUMA = "em-salamander-jrc-amphiuma-liver"
_HEART = "em-salamander-jrc-axolotl-heart"
_LIVER = "em-salamander-jrc-axolotl-liver"
LAYERS = (
    (f"{_AMPHIUMA}/crop-001.zarr", "mito001",
     "manual_gt-mitochondria-mito001_mito_group__mito001_group_AIPv2", ""),
    (f"{_AMPHIUMA}/crop-001.zarr", "mito004",
     "manual_gt-mitochondria-crop_mito004_mito_group__cropmito004_DZRv1", ""),
    (f"{_AMPHIUMA}/crop-001.zarr", "nucleus001",
     "manual_gt-nucleus-nucleus001__nucleus001_MBv1", ""),
    (f"{_AMPHIUMA}/crop-001.zarr", "nucleus001",
     "manual_gt-chromatin-nucleus001__nucleus001_chrom_MBv1", "_chromatin"),
    (f"{_HEART}/crop-001.zarr", "mito002",
     "manual_gt-mitochondria-mito002_group__mito002_group_JPv5", ""),
    (f"{_HEART}/crop-001.zarr", "mito005",
     "manual_gt-mitochondria-mito005_group__mito005_group_AIPv3", ""),
    (f"{_HEART}/crop-002_nucleus005.zarr", "nucleus005",
     "manual_gt-nucleus-nucleus005__nucleus005_AIPv3", ""),
    (f"{_HEART}/crop-003_nucleus006.zarr", "nucleus006",
     "manual_gt-nucleus-nucleus006__nucleus006_AIPv1", ""),
    (f"{_HEART}/crop-003_nucleus006.zarr", "nucleus006",
     "manual_gt-chromatin-nucleus006__nucleus006_chrom_AIPv1", "_chromatin"),
    (f"{_LIVER}/crop-001.zarr", "mito003",
     "manual_gt-mitochondria-mito003_group__mito003_group_MBv1", ""),
    (f"{_LIVER}/crop-001.zarr", "mito006",
     "manual_gt-mitochondria-mito006_group__mito006_group_AIPv1", ""),
    (f"{_LIVER}/crop-002_nucleus003.zarr", "nucleus003",
     "manual_gt-nucleus-nucleus003__nucleus003_AIPv1", ""),
    (f"{_LIVER}/crop-002_nucleus003.zarr", "nucleus003",
     "manual_gt-chromatin-nucleus003__nucleus003_chrom_AIPV1", "_chromatin"),
    (f"{_LIVER}/crop-003_nucleus004.zarr", "nucleus004",
     "manual_gt-nucleus-nucleus004__nucleus004_AIPv1", ""),
    (f"{_LIVER}/crop-003_nucleus004.zarr", "nucleus004",
     "manual_gt-chromatin-nucleus004__nucleus004_chrom_AIPv1", "_chromatin"),
)
#: What a layer's metadata calls a class -> CellMap's name for the id it must carry. A layer naming
#: anything else (the annotators' own ids, an id `classes.csv` lacks) is refused.
LAYER_CLASSES = {"mitochondria": "mito", "nucleus": "nuc", "heterochromatin": "hchrom",
                 "nucleolus": "nucleo", "nuclear_envelope": "ne"}

#: lmd-configs' registry of intensity windows (p0.1 / p99.9 of each volume's stored values), by lmd
#: store (`<dataset folder>/<store>`) or full volume (`<dataset folder>/full`).
WINDOWS = Path("/groups/miaai/miaai/lmd-v0.0.1/configs/corpus/windows.yaml")


def _box(name: str, label: tuple, raw: tuple) -> list[list[int]]:
    """A label array in the raw's level-0 voxels, clipped to the raw; refused unless it falls on
    whole raw voxels (`truth.cellmap.Crop.box`). `label` and `raw` are (voxel size, centre of the
    first voxel, shape)."""
    out = []
    for v_label, t_label, n_label, v, t, n in zip(*label, *raw, strict=True):
        low, high = t_label - v_label / 2, t_label + (n_label - 0.5) * v_label
        lo, hi = (low - (t - v / 2)) / v, (high - (t - v / 2)) / v
        if abs(lo - round(lo)) > 1e-6 or abs(hi - round(hi)) > 1e-6:
            raise ValueError(f"{name}: crop [{low}, {high}) is not on whole raw voxels "
                             f"({lo}, {hi})")
        lo, hi = max(0, int(round(lo))), min(n, int(round(hi)))
        if hi <= lo:
            raise ValueError(f"{name}: crop [{low}, {high}) lies outside the raw")
        out.append([lo, hi])
    return out


@dataclass
class Crop:
    """One CellMap ground-truth crop, as the store an entry reads it from holds it."""

    dataset: str
    number: int
    store: Path                      # an lmd store, or the dataset's zarr in CellMap's tree
    image_key: str
    label_key: str
    format: str
    label_voxel: tuple[float, ...]
    label_first: tuple[float, ...]
    label_shape: tuple[int, ...]
    raw_voxel: tuple[float, ...]
    raw_first: tuple[float, ...]
    raw_shape: tuple[int, ...]
    #: Physical [lo, hi) per axis in CellMap's own frame, where crops of one dataset compare
    #: whatever store holds them (an lmd store's frame starts at its tissue crop).
    world: tuple[tuple[float, float], ...]
    annotated: frozenset[str] = frozenset()
    #: label id -> voxel count; filled for complete crops only.
    counts: dict[int, int] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"{self.dataset}_crop{self.number}"

    @property
    def key(self) -> tuple[str, int]:
        return self.dataset, self.number

    @property
    def complete(self) -> bool:
        return set(TESTED) <= self.annotated

    @property
    def in_lmd(self) -> bool:
        return LMD in self.store.parents

    def box(self) -> list[list[int]]:
        """The crop in the raw's level-0 voxels (`_box`)."""
        return _box(self.name, (self.label_voxel, self.label_first, self.label_shape),
                    (self.raw_voxel, self.raw_first, self.raw_shape))

    def entry(self) -> dict:
        """The volume entry a data config holds for it, without its window."""
        return {"name": self.name, "path": str(self.store), "image_key": self.image_key,
                "label_key": self.label_key, "format": self.format,
                "resolutions": [[float(v) for v in self.raw_voxel]], "bounding_box": self.box()}


@dataclass
class Layer:
    """One label layer of an lmd store that is not a CellMap ground-truth crop (`LAYERS`): a layer
    of an annotation crop whose values are CellMap ids as they stand. Always a fit entry."""

    dataset: str
    crop: str                        # the annotation crop: mito001, nucleus003
    suffix: str                      # "" for the crop's whole-organelle layer, else "_chromatin"
    store: Path
    label_key: str
    label_voxel: tuple[float, ...]
    label_first: tuple[float, ...]
    label_shape: tuple[int, ...]
    raw_voxel: tuple[float, ...]
    raw_first: tuple[float, ...]
    raw_shape: tuple[int, ...]
    #: The CellMap ids its metadata names, by CellMap's class name.
    ids: dict[int, str] = field(default_factory=dict)
    #: label id -> voxel count.
    counts: dict[int, int] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"{self.dataset}_{self.crop}{self.suffix}"

    def box(self) -> list[list[int]]:
        return _box(self.name, (self.label_voxel, self.label_first, self.label_shape),
                    (self.raw_voxel, self.raw_first, self.raw_shape))

    def entry(self) -> dict:
        """The volume entry a data config holds for it, without its window: as a crop's."""
        return {"name": self.name, "path": str(self.store), "image_key": "raw",
                "label_key": self.label_key, "format": "zarr3",
                "resolutions": [[float(v) for v in self.raw_voxel]], "bounding_box": self.box()}


def intersects(a: Crop, b: Crop) -> bool:
    return a.dataset == b.dataset and all(
        min(ah, bh) > max(al, bl) for (al, ah), (bl, bh) in zip(a.world, b.world, strict=True))


def _level0(store: Path, key: str, fmt: str
            ) -> tuple[tuple[float, ...], tuple[float, ...], tuple[int, ...]]:
    from miao.zarr_meta import read_ome_metadata

    meta = read_ome_metadata(store, key, fmt, [0])
    if list(meta.axis_names) != ["z", "y", "x"]:
        raise ValueError(f"{store}/{key}: axes {list(meta.axis_names)}, expected z, y, x")
    level = meta.scales[0]
    return (tuple(float(v) for v in level.scale_factors),
            tuple(float(v) for v in level.translation_or_zeros()),
            tuple(int(n) for n in level.shape))


def _source(dataset: str, number: int) -> Path:
    """The crop's folder in CellMap's tree: one array per annotated class, and the combined
    `all`."""
    pattern = f"{dataset}/{dataset}.zarr/recon-*/labels/groundtruth/crop{number}"
    found = sorted(CELLMAP.glob(pattern))
    if len(found) != 1:
        raise ValueError(f"{dataset} crop{number}: {len(found)} CellMap crop directories")
    return found[0]


def _in_cellmap(source: Path) -> tuple[tuple[tuple[float, float], ...], frozenset[str]]:
    """The crop's box in CellMap's frame, and what it annotates."""
    annotated = frozenset(
        e for e in os.listdir(source)
        if not e.startswith(".") and e not in ("all", "zarr.json") and (source / e).is_dir()
    )
    root = source.parents[3]
    fmt = "zarr3" if (source / "all" / "zarr.json").exists() else "zarr2"
    voxel, first, shape = _level0(root, str((source / "all").relative_to(root)), fmt)
    world = tuple((t - v / 2, t + (n - 0.5) * v)
                  for t, v, n in zip(first, voxel, shape, strict=True))
    return world, annotated


def discover() -> tuple[list[Crop], dict[str, tuple[int, tuple[int, ...]]], str]:
    """Every crop of the pool -- lmd's, then `PUBLIC`'s -- and CellMap's class table."""
    crops: list[Crop] = []
    tables: dict[str, str] = {}
    for store in sorted(LMD.glob("*CellMap*/*.zarr")):
        groups = sorted((store / "labels").glob(f"{LABEL_GROUP}*"))
        if not groups:
            continue
        csv_path = store / "classes.csv"             # the stores lmd added in 2026-11 carry none
        if csv_path.exists():
            tables[str(csv_path)] = hashlib.sha256(csv_path.read_bytes()).hexdigest()
        raw = _level0(store, "raw", "zarr3")
        for group in groups:
            number = int(group.name[len(LABEL_GROUP):])
            dataset = str(zarr.open_group(str(group), mode="r").attrs["dataset"])
            key = f"labels/{group.name}"
            crops.append(Crop(dataset, number, store, "raw", key, "zarr3",
                              *_level0(store, key, "zarr3"), *raw,
                              *_in_cellmap(_source(dataset, number))))
    for folder, group_name, dataset, number in ELSEWHERE:
        store, key = LMD / folder, f"labels/{group_name}"
        crops.append(Crop(dataset, number, store, "raw", key, "zarr3",
                          *_level0(store, key, "zarr3"), *_level0(store, "raw", "zarr3"),
                          *_in_cellmap(_source(dataset, number))))
    for dataset, numbers in PUBLIC.items():
        root = CELLMAP / dataset / f"{dataset}.zarr"
        raw = _level0(root, IMAGE_KEY, "zarr2")
        for number in numbers:
            source = _source(dataset, number)
            key = str((source / "all").relative_to(root))
            if not key.startswith(IMAGE_KEY.split("/")[0] + "/"):
                raise ValueError(f"{dataset} crop{number}: labelled in {key}, not in the "
                                 "image's reconstruction")
            crops.append(Crop(dataset, number, root, IMAGE_KEY, key, "zarr2",
                              *_level0(root, key, "zarr2"), *raw, *_in_cellmap(source)))
    names = [c.name for c in crops]
    if len(set(names)) != len(names):
        twice = sorted({n for n in names if names.count(n) > 1})
        raise ValueError(f"crops held twice (lmd now holds a PUBLIC crop?): {twice}")
    digests = set(tables.values())
    if len(digests) != 1:
        raise ValueError(f"the stores' classes.csv differ: {tables}")
    return crops, read_classes(Path(next(iter(tables)))), digests.pop()


def discover_layers(classes: dict[str, tuple[int, tuple[int, ...]]], crops: list[Crop]
                    ) -> list[Layer]:
    """`LAYERS`, each checked: a manual semantic layer whose metadata names only CellMap ids, by
    their CellMap meaning, in a dataset that holds no CellMap crop of the pool (so it cannot meet
    a test crop). The layers of one annotation crop must share one box, the first being its
    whole-organelle layer."""
    name_of = {cid: name for name, (cid, _) in classes.items()}
    held = {c.dataset for c in crops}
    layers = []
    for folder, crop, group_name, suffix in LAYERS:
        store, key = LMD / folder, f"labels/{group_name}"
        attrs = dict(zarr.open_group(str(store / key), mode="r").attrs)
        dataset = str(attrs["dataset"])
        where = f"{folder}/{key}"
        if (attrs.get("segmentation_type"), attrs.get("provenance")) != ("semantic", "manual_gt"):
            raise ValueError(f"{where}: not a manual semantic label layer")
        if dataset in held:
            raise ValueError(f"{where}: {dataset} holds CellMap crops; a layer there could meet "
                             "a test crop, which this builder does not check")
        ids = {}
        for cid, stated in (attrs.get("classes") or {}).items():
            name = LAYER_CLASSES.get(str(stated))
            if name is None or name_of.get(int(cid)) != name:
                raise ValueError(f"{where}: id {cid} `{stated}` is not a CellMap id by that "
                                 "meaning")
            ids[int(cid)] = name
        if not ids:
            raise ValueError(f"{where}: its metadata names no class")
        layers.append(Layer(dataset, crop, suffix, store, key, *_level0(store, key, "zarr3"),
                            *_level0(store, "raw", "zarr3"), ids))
    layers.sort(key=lambda layer: (layer.dataset, layer.crop, layer.suffix))
    names = [layer.name for layer in layers] + [c.name for c in crops]
    if len(set(names)) != len(names):
        raise ValueError(f"names held twice: {sorted({n for n in names if names.count(n) > 1})}")
    by_crop = defaultdict(list)
    for layer in layers:
        by_crop[(layer.dataset, layer.crop)].append(layer)
    for (dataset, crop), own in by_crop.items():
        if own[0].suffix != "" or len({str(layer.box()) for layer in own}) != 1:
            raise ValueError(f"{dataset} {crop}: its layers need the whole-organelle layer and "
                             f"one box: {[(layer.suffix, layer.box()) for layer in own]}")
    return layers


def count_labels(crop: Crop | Layer) -> dict[int, int]:
    array = zarr.open_array(str(crop.store / crop.label_key / "s0"), mode="r")
    counts = np.zeros(256, dtype=np.int64)
    for z in range(0, array.shape[0], 64):
        counts += np.bincount(np.asarray(array[z:z + 64]).ravel(), minlength=256)
    return {int(i): int(n) for i, n in enumerate(counts) if n}


def check_reannotations(crops: list[Crop]) -> None:
    """Complete crops on identical boxes must be the ones `REANNOTATED` and `NEAR_COPIES` name,
    and each listed region must hang together, so a change in the data stops the build."""
    by_key = {c.key: c for c in crops}
    listed = [(d, set(ns)) for d, ns in REANNOTATED]
    listed += [(d, {kept, dropped}) for d, kept, dropped in NEAR_COPIES]
    boxes = defaultdict(set)
    for c in crops:
        if c.complete:
            corners = tuple(round(v, 3) for pair in c.world for v in pair)
            boxes[(c.dataset, corners)].add(c.number)
    stray = sorted((d, sorted(ns)) for (d, _), ns in boxes.items()
                   if len(ns) > 1 and not any(d == ld and ns <= lns for ld, lns in listed))
    missing = sorted((d, n) for d, ns in listed for n in ns
                     if (d, n) not in by_key or not by_key[(d, n)].complete)
    loose = sorted(
        (d, n) for d, ns in listed for n in ns if (d, n) in by_key and not any(
            intersects(by_key[(d, n)], by_key[(d, m)]) for m in ns if m != n and (d, m) in by_key)
    )
    if stray or missing or loose:
        raise ValueError(
            "regions painted more than once changed; review REANNOTATED / NEAR_COPIES:\n"
            f"  identical boxes not listed: {stray}\n  listed but absent or partial: {missing}\n"
            f"  listed but touching no other annotation of its region: {loose}"
        )


@dataclass
class Split:
    test: list[Crop]
    fit: list[Crop]
    new_test: list[tuple[Crop, str]]
    unused: list[tuple[Crop, str]]


def split(crops: list[Crop], table: dict[str, list[int]], previous: dict[str, dict[str, dict]]
          ) -> Split:
    by_name = {c.name: c for c in crops}
    old_test, old_fit = set(previous["test"]), set(previous["fit"])
    old = old_test | old_fit
    gone = sorted(old - set(by_name))
    if gone:
        raise ValueError(f"{PREVIOUS} crops no longer found: {gone}")
    for part in ("test", "fit"):                       # version 1's entries, to the letter
        for name, entry in previous[part].items():
            if by_name[name].entry() != entry:
                raise ValueError(f"{name}: {PREVIOUS} holds {entry}, this build "
                                 f"{by_name[name].entry()}")

    reannotated = {(d, n) for d, ns in REANNOTATED for n in ns}
    near_copy = {(d, dropped): kept for d, kept, dropped in NEAR_COPIES}
    test = [by_name[n] for n in sorted(old_test)]
    new_test: list[tuple[Crop, str]] = []
    unused: list[tuple[Crop, str]] = []

    for c in crops:                                    # the challenge's own complete test crops
        if c.key in CHALLENGE_TEST and c.name not in old and c.complete:
            new_test.append((c, "a test crop of the CellMap challenge"))

    def present(c: Crop) -> set[str]:
        return {name for name, ids in table.items() if any(c.counts.get(i) for i in ids)}

    # The complete crops a draw may place: version 1's (its test crops and the complete ones of
    # its fit), the challenge's, and the new ones outside the re-annotated regions.
    fresh = [c for c in crops if c.complete and c.name not in old and c.key not in reannotated
             and c.key not in near_copy and c.key not in CHALLENGE_TEST]
    placed = [c for c in crops if c.complete and c.name in old]
    eligible = placed + fresh + [c for c, _ in new_test]
    classes_of = {c.name: present(c) for c in eligible}

    def cost(chosen: list[Crop]) -> float:
        names = {c.name for c in chosen}
        total_cost = 0.0
        for name in TESTED:
            inside = sum(name in classes_of[c.name] for c in eligible if c.name in names)
            total = sum(name in classes_of[c.name] for c in eligible)
            if inside < MIN_CROPS_PER_CLASS or total - inside < MIN_CROPS_PER_CLASS:
                return math.inf
            total_cost += (inside / total - TEST_FRACTION) ** 2
        return total_cost

    drawn_from = {c.dataset for c in placed}
    for dataset in sorted({c.dataset for c in fresh} - drawn_from):
        own = [c for c in fresh if c.dataset == dataset]
        groups: list[list[Crop]] = []                  # overlapping crops stay together
        for c in own:
            touching = [g for g in groups if any(intersects(c, o) for o in g)]
            groups = [g for g in groups if g not in touching] + [[c, *sum(touching, [])]]
        target = math.floor(TEST_FRACTION * len(own) + 0.5)
        best: tuple[tuple[float, list[int]], list[Crop]] | None = None
        for size in range(len(groups) + 1):
            for combo in itertools.combinations(groups, size):
                chosen = [c for g in combo for c in g]
                if len(chosen) != target:
                    continue
                rank = (cost(test + [c for c, _ in new_test] + chosen),
                        sorted(c.number for c in chosen))
                if best is None or rank < best[0]:
                    best = (rank, chosen)
        if best is None or math.isinf(best[0][0]):
            raise ValueError(f"{dataset}: no choice of {target} of its {len(own)} complete crops "
                             f"keeps {MIN_CROPS_PER_CLASS} crops per class on each side")
        why = f"{target} of {dataset}'s {len(own)} complete crops, the dataset being new"
        new_test += [(c, why) for c in best[1]]
    test += [c for c, _ in new_test]

    taken = {c.name for c in test} | {c.name for c, _ in unused}
    fit = []
    for c in crops:
        if c.name in taken:
            continue
        hit = sorted(t.number for t in test if intersects(c, t))
        if c.key in near_copy:
            unused.append((c, f"a near copy of crop {near_copy[c.key]}"))
        elif hit:
            unused.append((c, f"its box intersects test crop {', '.join(map(str, hit))}"))
        else:
            fit.append(c)

    names = lambda cs: {c.name for c in cs}  # noqa: E731
    assert old_test <= names(test) and old_fit <= names(fit), "a version 1 crop changed side"
    assert not names(test) & names(fit) and all(c.complete for c in test)
    assert not any(c.key in reannotated for c in test)
    assert len(test) + len(fit) + len(unused) == len(crops)
    for name in TESTED:                                # every class on both sides, as in version 1
        for side in (test, [c for c in fit if c.name in classes_of]):
            held = sum(name in classes_of[c.name] for c in side)
            assert held >= MIN_CROPS_PER_CLASS, f"{name} is in only {held} crops of a side"
    return Split(sorted(test, key=_order), sorted(fit, key=_order), new_test,
                 sorted(unused, key=lambda pair: _order(pair[0])))


def _order(c: Crop) -> tuple[str, int]:
    return c.dataset, c.number


def windows_of(crops: list[Crop], layers: list[Layer]) -> dict[str, tuple[float, float]]:
    """Each crop's window: the full volume's where the registry holds one for its dataset, else
    its lmd store's (for a crop read from CellMap's tree: the dataset's one lmd store, a cut-out
    of the same array). A layer's window is found the same way from its lmd store."""
    registry = yaml.safe_load(WINDOWS.read_text())
    stores = defaultdict(set)
    for c in crops:
        if c.in_lmd:
            stores[c.dataset].add(f"{c.store.parent.name}/{c.store.name[:-len('.zarr')]}")
    out = {}
    for c in crops:
        entries = stores.get(c.dataset, set())
        folders = {e.split("/")[0] for e in entries}
        full = registry.get(f"{next(iter(folders))}/full") if len(folders) == 1 else None
        if full is not None:
            held = full
        elif c.in_lmd:
            held = registry[f"{c.store.parent.name}/{c.store.name[:-len('.zarr')]}"]
        elif len(entries) == 1:
            held = registry[next(iter(entries))]
        else:
            raise ValueError(f"{c.name}: no intensity window for {c.dataset} in {WINDOWS}")
        out[c.name] = (held["normalize_min"], held["normalize_max"])
    for layer in layers:
        folder, store = layer.store.parent.name, layer.store.name[:-len(".zarr")]
        held = registry.get(f"{folder}/full") or registry[f"{folder}/{store}"]
        out[layer.name] = (held["normalize_min"], held["normalize_max"])
    return out


def data_yaml(crops: Sequence[Crop | Layer], windows: dict[str, tuple[float, float]], header: str
              ) -> str:
    lines = [
        header,
        "# miao needs a global resolution; each volume overrides it with its raw's own voxel size.",
        "resolutions: [[8.0, 8.0, 8.0]]",
        "output_axes: lczyx",
        f"patch_size: {list(PATCH)}",
        "volumes:",
    ]
    for c in crops:
        entry = c.entry()
        low, high = windows[c.name]
        lines += [
            f"- name: {entry['name']}",
            f"  path: {entry['path']}",
            f"  image_key: {entry['image_key']}",
            f"  label_key: {entry['label_key']}",
            f"  format: {entry['format']}",
            f"  resolutions: {entry['resolutions']}",
            f"  bounding_box: {entry['bounding_box']}",
            f"  normalize_min: {low}",
            f"  normalize_max: {high}",
        ]
    return "\n".join(lines) + "\n"


def summary(result: Split, crops: list[Crop], old: set[str]) -> str:
    rows: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for key, cs in (("crops", crops), ("complete", [c for c in crops if c.complete]),
                    ("new", [c for c in crops if c.name not in old]),
                    ("test", result.test), ("fit", result.fit),
                    ("not used", [c for c, _ in result.unused])):
        for c in cs:
            rows[c.dataset][key] += 1
    columns = ("crops", "complete", "new", "test", "fit", "not used")
    lines = ["| dataset | raw voxel (nm) | " + " | ".join(columns) + " |",
             "|---|---|" + "---:|" * len(columns)]
    voxel = {c.dataset: c.raw_voxel for c in crops}
    for dataset in sorted(rows):
        size = " x ".join(f"{v:g}" for v in voxel[dataset])
        lines.append(f"| {dataset} | {size} | "
                     + " | ".join(str(rows[dataset][k]) for k in columns) + " |")
    totals = [sum(rows[d][k] for d in rows) for k in columns]
    lines.append("| **total** | | " + " | ".join(f"**{t}**" for t in totals) + " |")
    return "\n".join(lines)


def layer_summary(layers: list[Layer]) -> str:
    """Per annotation crop: its entries, and what they paint as a share of the crop (a class on
    fewer than 0.005% of the voxels is left out)."""
    lines = ["| dataset | annotation crop | raw / label voxel (nm) | entries | painted |",
             "|---|---|---|---:|---|"]
    by_crop = defaultdict(list)
    for layer in layers:
        by_crop[(layer.dataset, layer.crop)].append(layer)
    for (dataset, crop), own in sorted(by_crop.items()):
        painted = []
        for layer in own:
            total = sum(layer.counts.values())
            painted += [f"{layer.ids[i]} {n / total:.2%}" for i, n in sorted(layer.counts.items())
                        if i and n / total >= 5e-5]
        lines.append(f"| {dataset} | {crop} | {own[0].raw_voxel[0]:g} / {own[0].label_voxel[0]:g} "
                     f"| {len(own)} | {', '.join(painted)} |")
    return "\n".join(lines)


def class_summary(result: Split, table: dict[str, list[int]]) -> str:
    """Per class: how many test crops and complete fit crops hold it, and its share of the test
    voxels."""
    counted = [c for c in result.fit if c.complete]
    lines = ["| class | ids | test | fit | voxels in test |", "|---|---|---:|---:|---:|"]
    test_total = sum(n for c in result.test for i, n in c.counts.items() if i)
    for name, ids in table.items():
        cells = [str(sum(any(c.counts.get(i) for i in ids) for c in cs))
                 for cs in (result.test, counted)]
        voxels = sum(c.counts.get(i, 0) for c in result.test for i in ids)
        shown = ", ".join(map(str, ids)) if len(ids) <= 6 else f"{len(ids)} ids"
        lines.append(f"| {name} | {shown} | " + " | ".join(cells)
                     + f" | {voxels / test_total:.2%} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--configs", type=Path, required=True, help="mia-evals' configs/ directory")
    parser.add_argument("--workers", type=int,
                        default=int(os.environ.get("LSB_DJOB_NUMPROC", "8")))
    parser.add_argument("--dry-run", action="store_true", help="print the split, write nothing")
    args = parser.parse_args()

    previous = {
        part: {v["name"]: v for v in yaml.safe_load(
            (args.configs / PREVIOUS / "data" / f"{part}.yaml").read_text())["volumes"]}
        for part in ("test", "fit")
    }
    old = set(previous["test"]) | set(previous["fit"])
    crops, classes, digest = discover()
    table = class_table(classes)
    check_reannotations(crops)
    layers = discover_layers(classes, crops)
    complete = [c for c in crops if c.complete]
    counted: list[Crop | Layer] = [*complete, *layers]
    with ThreadPoolExecutor(args.workers) as pool:
        for c, counts in zip(counted, pool.map(count_labels, counted), strict=True):
            c.counts = counts
    for layer in layers:                               # a layer holds the ids it names, no other
        stray = sorted(set(layer.counts) - {0} - set(layer.ids))
        if stray:
            raise ValueError(f"{layer.name}: holds ids {stray}, its metadata names "
                             f"{sorted(layer.ids)}")
    result = split(crops, table, previous)
    windows = windows_of(result.test + result.fit, layers)
    annotation_crops = len({(layer.dataset, layer.crop) for layer in layers})

    print(f"{len(crops)} crops in {len({c.dataset for c in crops})} datasets "
          f"({sum(c.in_lmd for c in crops)} in lmd, {sum(not c.in_lmd for c in crops)} in "
          f"CellMap's tree); {len(complete)} complete; "
          f"{sum(c.name not in old for c in crops)} not in {PREVIOUS}")
    for label, cs in (("test", result.test), ("fit", result.fit)):
        print(f"  {label:5s} {len(cs):4d} crops, {len({c.dataset for c in cs}):2d} datasets, "
              f"{sum(c.complete for c in cs)} complete, {sum(c.name not in old for c in cs)} new, "
              f"{sum(not c.in_lmd for c in cs)} read from CellMap's tree")
    print(f"  fit also takes {len(layers)} label layers of {annotation_crops} annotation crops in "
          f"{len({layer.dataset for layer in layers})} more datasets: "
          f"{len(result.fit) + len(layers)} fit entries")
    for c, why in result.new_test:
        print(f"  new test crop {c.name}: {why}")
    for c, why in result.unused:
        print(f"  not used {c.name}: {why}")
    print(summary(result, crops, old))
    print(layer_summary(layers))
    print(class_summary(result, table))
    if args.dry_run:
        return

    from report.record import git_commit

    stamp = datetime.date.today().isoformat()
    commit = git_commit(Path(__file__).resolve().parents[2])
    window_digest = hashlib.sha256(WINDOWS.read_bytes()).hexdigest()[:16]
    directory = args.configs / TASK
    (directory / "data").mkdir(parents=True, exist_ok=True)
    # The fit file lists the layers among the crops, by dataset (a layer's dataset holds no crop).
    volumes: dict[str, list[Crop | Layer]] = {
        "test": list(result.test),
        "fit": sorted([*result.fit, *layers], key=lambda v: v.dataset),
    }
    for part, cs in (("test", result.test), ("fit", result.fit)):
        extra = part == "fit" and bool(layers)
        header = (
            f"# {TASK} {part}: {len(cs)} CellMap crops from "
            f"{len({c.dataset for c in cs})} datasets"
            + (f", and {len(layers)} label layers of {annotation_crops} annotation crops from "
               f"{len({layer.dataset for layer in layers})} more" if extra else "") + ".\n"
            f"# Generated by `python -m truth.cellmap_v2` on {stamp} (mia-evals {commit});\n"
            f"# edit the builder, not this file. Inputs: {LMD} "
            f"(labels/{LABEL_GROUP}<N>),\n"
            f"# {CELLMAP} (annotated classes; the public crops lmd does not hold),\n"
            f"# configs/{PREVIOUS}/data (the previous split), classes.csv sha256 {digest},\n"
            f"# {WINDOWS} sha256 {window_digest} (normalize_min / normalize_max)."
            + ("\n# The label layers are lmd's whole-organelle layers of annotation crops that "
               "are not CellMap\n# ground-truth crops (the builder's `LAYERS`): each holds CellMap "
               "ids, and 0 where nothing is annotated." if extra else "")
        )
        (directory / "data" / f"{part}.yaml").write_text(data_yaml(volumes[part], windows, header))
    for route in ("identity", "argmax"):
        header = (f"# Generated by `python -m truth.cellmap_v2` on {stamp}; edit the builder, "
                  "not this file.")
        (directory / f"{route}.toml").write_text(scoring_toml(TASK, route, table, header))
    print(f"wrote {directory}")


if __name__ == "__main__":
    main()
