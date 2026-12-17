"""What a task owns: reading ground truth, and the context a metric may not assume.

Postprocessors interpret predictions and metrics compare labellings. Neither knows where the truth
comes from, and that is deliberate -- a task is the only thing that touches the data. It exists
because ground truth for one canonical form still arrives in incompatible shapes: NISB's instance
truth is a traced skeleton pickle, the corpus' instance truth is a dense label array in an
OME-NGFF store, and semantic truth is a label array with a class vocabulary.

`context` carries what a metric needs but must not fetch for itself -- `ignore_id`, `background_id`,
the region's `origin`, whether the region is the whole annotated extent. Passed in rather than
looked up so no metric ever reaches back into an artifact or a config, which is what keeps a metric
testable with two arrays and nothing else.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from artifact import CANONICAL_FORMS, Artifact, store_ome


@dataclass(frozen=True)
class Volume:
    """One scoreable region: where the image is, where its truth is, and which part is annotated.

    Mirrors a `miao` volume entry, because that is where these come from. `bounding_box` is
    `[[lo, hi], ...]` in level-0 voxels in the data config's spatial order, and it is **not** a
    speed crop: several volumes in the corpus annotate an offset sub-box, and LICONN dentate gyrus
    and hippocampus have 0% ground-truth foreground in their own central 256^3 block. Scoring
    without the box counts unannotated space as background and returns a plausible number that
    means nothing.

    `box_axes` is the order the box is written in: the spatial axes of the data config's
    `output_axes`, e.g. "zyx". A store may save its axes in another order, so the box is used
    through `store_box`. None, for a volume built in code, says the box is in the store's order.

    `fixed_axes` pins stored axes to one index each, `{"t": 10}` for one frame of a time series
    (miao's setting of the same name). The volume is then that frame, spatial like any other.
    """

    name: str
    path: Path
    label_key: str | None = None
    image_key: str = "raw"
    bounding_box: tuple[tuple[int, int], ...] | None = None
    format: str = "zarr3"
    fixed_axes: dict[str, int] | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    box_axes: str | None = None


def store_axes(volume: Volume) -> str:
    """The spatial axes of a volume's image in the order its store saves them, e.g. "xyz".

    Read as miao reads them: from the image's OME metadata, with any pinned axis removed.
    """
    from miao.axes import spatial_axes
    from miao.zarr_meta import fix_axes, read_ome_metadata

    meta = read_ome_metadata(volume.path, volume.image_key, volume.format, [0])
    if volume.fixed_axes:
        meta = fix_axes(meta, volume.fixed_axes, f"volume {volume.name!r}: ")
    return spatial_axes("".join(meta.axis_names))


def store_box(volume: Volume) -> tuple[tuple[int, int], ...] | None:
    """A volume's `bounding_box` in the order its store saves its axes; None if it has no box.

    Artifacts, label arrays and skeleton nodes all count in the store's order, so this is the box
    to compare them with. The reordering is miao's own, which makes the region scored the region
    miao sampled and `predict.py` predicted. A store that does not name its axes is refused.
    """
    box = volume.bounding_box
    if box is None or volume.box_axes is None:
        return box
    from miao.axes import compute_permutation

    image = f"{volume.path}/{volume.image_key}"
    try:
        axes = store_axes(volume)
    except (FileNotFoundError, KeyError, ValueError) as error:
        raise ValueError(
            f"volume {volume.name!r}: its bounding_box is written in {volume.box_axes!r} order "
            f"(the data config's output_axes), but the axes of {image} could not be read, so the "
            f"box cannot be placed in the store: {error}"
        ) from error
    try:
        order = compute_permutation(volume.box_axes, axes)
    except ValueError:
        raise ValueError(
            f"volume {volume.name!r}: its bounding_box is written for axes {volume.box_axes!r} "
            f"(the data config's output_axes), but {image} stores axes {axes!r}. The two must "
            "name the same axes."
        ) from None
    return tuple(box[position] for position in order)


class BaseTask(abc.ABC):
    """A benchmark task: the canonical form it scores, and how to read its ground truth."""

    #: "instances" or "classes". A postprocessor producing the other form is a config error.
    canonical: str = ""

    def __init__(self, **settings: Any) -> None:
        self.settings = settings
        if self.canonical not in CANONICAL_FORMS:
            raise ValueError(
                f"{type(self).__name__}.canonical must be one of {CANONICAL_FORMS}, "
                f"got {self.canonical!r}"
            )

    @abc.abstractmethod
    def ground_truth(self, volume: Volume, artifact: Artifact) -> Any:
        """This volume's truth over the region the artifact covers.

        Whatever the task's metrics expect: an array for a voxel metric, a path for a skeleton one.
        """

    def check_truth(self, volume: Volume, artifact: Artifact) -> None:
        """Raise if this volume's truth cannot be read: what `ground_truth` does, short of reading.

        The runner calls this for every volume before it post-processes any of them. `ground_truth`
        runs after post-processing, so a truth that is missing or does not open would otherwise be
        reported only once a mutex watershed had finished. Nothing is checked by default.
        """

    def in_volume_frame(self) -> bool:
        """Whether this task's truth and boxes count the source volume's own voxels.

        True unless a task scores against truth written on the prediction's own lattice instead
        (`instance_seg` with `truth_kind = "instances_resampled"`), where the region is simply the
        artifact's extent and no position in the volume is needed.
        """
        return True

    def grid_ome(
        self, volume: Volume, artifact: Artifact, origin: tuple[int, ...]
    ) -> dict[str, Any] | None:
        """OME multiscales of the grid `artifact` is scored on, first voxel at `origin`, or None.

        For the scored copy of a plain array, which declares no geometry. A task that counts the
        store's own voxels scores on the store's level-0 grid.
        """
        if not self.in_volume_frame():
            return None
        return store_ome(volume.path, volume.image_key, volume.format, origin)

    def place(self, artifact: Artifact) -> Artifact:
        """The artifact at its position in the volume's own voxels, where boxes and truth count.

        An artifact says where its first voxel sits with `origin`. mia-train's `predict.py` writes
        `origin = [0, 0, 0]` and records the region it covered separately, as `native_box`, in the
        store's level-0 voxels. On the store's own lattice (`scale` 1 on every axis) that box's low
        corner *is* the first voxel's position, so the artifact is moved there: taken at its word
        it would be scored as though it started at voxel 0, every lookup landing on a real voxel --
        the wrong one -- and nothing raising. A prediction resampled to another lattice has no such
        position, since its voxels are not the store's, and is refused. An artifact without
        `native_box` (FFN's, a submitted segmentation) is taken at its word.
        """
        box = artifact.attrs.get("native_box")
        if box is None or not self.in_volume_frame():
            return artifact
        scale = [float(s) for s in artifact.attrs.get("scale") or ()]
        if len(scale) != len(box) or any(s != 1.0 for s in scale):
            raise ValueError(
                f"{artifact.path} was predicted on a lattice resampled from the store's (scale "
                f"{scale}), but {type(self).__name__} counts the volume's own voxels: its boxes "
                "and skeleton nodes have no position on that lattice. Predict at the store's "
                "resolution."
            )
        extent = [int(high) - int(low) for low, high in box]
        if extent != list(artifact.spatial_shape):
            raise ValueError(
                f"{artifact.path}: native_box {box} spans {extent} voxels, the array "
                f"{list(artifact.spatial_shape)}"
            )
        return replace(artifact, origin=tuple(int(low) for low, _ in box))

    def region(self, volume: Volume, artifact: Artifact) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """The (origin, shape) actually scored: the artifact's extent, clipped to the annotation.

        The intersection rather than either one alone. The artifact may cover a block of a larger
        volume, and the annotation may cover a sub-box of it; scoring their union would include
        voxels with no truth, and scoring only the box would fail when the artifact is smaller.
        The box is taken in the store's axis order (`store_box`), as the artifact's voxels are.
        """
        art_low = np.asarray(artifact.origin)
        art_high = art_low + np.asarray(artifact.spatial_shape)
        box = store_box(volume)
        if box is None:
            return tuple(int(v) for v in art_low), tuple(int(v) for v in art_high - art_low)

        box_low = np.asarray([low for low, _ in box])
        box_high = np.asarray([high for _, high in box])
        low = np.maximum(art_low, box_low)
        high = np.minimum(art_high, box_high)
        if np.any(high <= low):
            raise ValueError(
                f"volume {volume.name!r}: the artifact covers "
                f"[{art_low.tolist()}, {art_high.tolist()}) but its annotation covers "
                f"[{box_low.tolist()}, {box_high.tolist()}); they do not overlap, so there is "
                "nothing to score. Predict over the annotated region."
            )
        return tuple(int(v) for v in low), tuple(int(v) for v in (high - low))

    def read_window(
        self, volume: Volume, artifact: Artifact
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """The block of the artifact to post-process, in `Artifact.read`'s coordinates.

        The scored region itself wherever prediction and truth share one grid, which is every task
        but one whose truth is painted on a grid of its own (`semantic_seg`): there the region is
        counted in label voxels and this is the block of prediction voxels that covers it.
        """
        return self.region(volume, artifact)

    def align(self, prediction: np.ndarray, volume: Volume, artifact: Artifact) -> np.ndarray:
        """The post-processed `read_window` block, on the truth's grid. Already there by default."""
        return prediction

    def context(self, volume: Volume, artifact: Artifact) -> dict[str, Any]:
        """Everything a metric may need about this region, resolved by the task.

        `whole_region` is never claimed without evidence. It previously read

            whole = volume.bounding_box is None or (origin == ... and shape == ...)

        which treats "this data config declares no bounding box" as "the artifact covers the whole
        volume". Those are different claims: the absence of a box says the volume is *annotated*
        throughout, and says nothing about how much of it the *artifact* covers. NISB cubes are
        fully annotated and so declare no box, so a 512^3 prediction over one cube reported
        `whole_region = True` -- which made `skeleton_erl` hand `funlib` an uncropped 784,783-node
        skeleton in absolute coordinates and raise `IndexError: index 865 is out of bounds for axis
        2 with size 512`.

        The crash was the mild half. `whole_region` is also what the leaderboard groups on, and nERL
        is not comparable across extents (0.3045 over a whole cube against 0.4192 on a 512^3 block
        of it), so the same bug could publish a sub-region score labelled as a whole-cube one and
        rank it against genuine whole-cube numbers.

        The artifact's own extent cannot in general be checked against the source store, because a
        data config's `bounding_box` counts native voxels while a resampled prediction lives on a
        different lattice -- see `region()`. So the producer declares it, and absent a declaration
        the answer is no: under-claiming crops a skeleton that did not need cropping (a no-op, since
        every node is inside) and labels a row as a sub-region, while over-claiming corrupts a
        published number. A prediction `place` has positioned on the store's own lattice is the
        exception: its extent is in the box's units, so the region is compared with the box, and
        the producer's `covers_full_box` -- which describes the box it was *predicted* over, often
        the scored one plus a margin -- is not consulted.
        """
        origin, shape = self.region(volume, artifact)
        placed = self.in_volume_frame() and "native_box" in artifact.attrs
        declared = None if placed else artifact.attrs.get("covers_full_box")
        if declared is not None:
            whole = bool(declared)
        elif (box := store_box(volume)) is not None:
            whole = (origin == tuple(low for low, _ in box)
                     and shape == tuple(high - low for low, high in box))
        else:
            whole = False
        return {
            "origin": origin,
            "shape": shape,
            "whole_region": whole,
            "ignore_id": artifact.ignore_id,
            "background_id": 0 if artifact.background_id is None else artifact.background_id,
            "volume": volume.name,
            "axes": artifact.axes,
        }

    def truth_digest(self, volume: Volume) -> str | None:
        """A content hash of this volume's ground truth, when it is one file; None otherwise.

        Recorded per volume and compared as part of the task's identity, so ground truth that was
        rebuilt differently cannot join a table scored against the old one. A label array is not
        hashed (terabytes, and its store path and key already name it); a skeleton file is.
        """
        return None
