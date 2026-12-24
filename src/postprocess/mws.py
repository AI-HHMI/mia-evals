"""Mutex watershed: affinities -> instances with no threshold at all.

Moved here from the repository root, where it was a standalone script. The algorithm is ours,
written from the paper -- Wolf et al., *The Mutex Watershed* (ECCV 2018) -- because the reference
implementation `affogato` is CMake-only and does not pip-install, and the PyPI package of that name
is an unrelated project. `tests/unit/test_mws.py` checks it against cases whose answers follow from
the definition rather than from a reference.

Why it exists beside `cc_threshold`: the model is trained on six channels and measurement showed
the three that thresholded components discards are its *better* predictions -- the long-range
channels separate same-object from different-object more confidently (+0.40 to +0.46) than the
short-range ones (+0.35), because a 10-voxel relationship is a contextual question a ViT answers
well while a 1-voxel one needs localisation a 16x-upsampled head cannot express. Mutex watershed
uses both: short-range as *attractive* edges, long-range as *repulsive* ones, and no threshold
anywhere -- repulsion does the separating.

**Measured worse on this task, so far.** On a 512^3 block of seed100 with the best available
checkpoint it scored 0.024 nERL against thresholded components' 0.584, with 242 mergers against 4.
Most of that is `repulsive_stride = 4` discarding 64x of the repulsive edges (at stride 1 it
recovers to 0.380), but components still win by 2x. It is kept because the reasoning above is
sound and the failure is a tuning story, not because it is currently the better choice.

**One production path, one oracle.** `mutex_watershed_reference` below is the algorithm written as
plainly as possible, in Python: the definition, and the oracle the compiled kernels are tested
against. Nothing scores with it. `segment()` is what the post-processor calls. It holds the volume
in memory and walks its attractive edges in the reference's order, merging the two clusters of an
edge unless a repulsive edge that comes earlier joins them -- which it reads from the volume,
instead of storing a mutex for every repulsive edge (`mws_kernel.process_volume`, where the
argument is). It returns the reference's labels exactly -- the unit tests require it -- so how it
is computed decides the time and memory of a scoring job, never its numbers.

History. Until 2026-09-23 `segment()` ran the Python reference: about 2.5 hours per 896^3 block,
against about 20 minutes for a compiled loop over every edge, on a node of its own (measured that
day on all seven gary_comparison mws records; a second memory-heavy job on the same node made it
two to five times slower). Since 2026-12-19 a float16 volume's edges are put in order by a
counting sort instead of a stable argsort of the built edge list: the same order, edge for edge,
in 31 s instead of 642 s on such a block, which then took about 7 minutes and 109 GB. Until
2026-12-20 a volume above 8 G edges had its edges streamed through disk in priority bands
(`mws_stream.py`, deleted): the zebrafish doublecube took 11 hours and 2.97 TB that way. Since
then only the attractive edges are walked, and a volume takes 85 to 93 bytes a voxel: the
doublecube 1.5 hours and 0.61 TB on a CPU node, the 896^3 block 5 minutes and 61 GB, the 512^3
LICONN hippocampus 64 s and 12 GB where it took 184 s and 57 GB. It is not faster everywhere: its
time follows the volume's size, the old kernel's followed the mutexes it stored. CREMI C 512^3,
where those were few, takes 68 s where it took 64 s, and the hippocampus at strides 3 and 4 takes
39 s and 36 s where it took 35 s and 32 s.

Clusters are numbered in the order of their first voxel, by `segment()` and by the reference alike,
so the two return the same array. Until 2026-12-20 `segment()` numbered them in the order of their
roots, a permutation of the same clusters. No metric depends on numbering, but VOI sums its terms
in label order, so a record scored before a change of numbering can differ from a re-score in VOI's
15th digit: re-scoring the seven records above reproduced every pq, choice and partition bit for
bit, and VOI to within 6e-15.
"""

from __future__ import annotations

import bisect
import functools
import hashlib
import math
import os
import shutil
import socket
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from .base import BasePostprocess
from .registry import PostprocessRegistry
from .mws_kernel import (
    cluster_rings,
    compact_roots,
    finalize,
    make_state,
    run_volume,
    visit_edges,
    volume_capacities,
)
from .size_filter import drop_small_components, fill_holes, nearest_segment

SHORT_OFFSETS = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
LONG = 10
LONG_OFFSETS = ((LONG, 0, 0), (0, LONG, 0), (0, 0, LONG))


def build_edges(
    affinities: np.ndarray, repulsive_stride: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(6, X, Y, Z) affinities -> flat edge arrays (u, v, priority, attractive).

    Priority is what the algorithm sorts on, and it differs by edge type. For an attractive edge
    the affinity *is* the merge evidence, so priority = a. For a repulsive edge the evidence is
    that the two voxels are *different*, which is strong when the affinity is low, so
    priority = 1 - a. Sorting both by priority descending puts the most confident assertion of
    either kind first, which is exactly what mutex watershed requires.

    `repulsive_stride` subsamples the long-range edges. Every voxel contributing three repulsive
    edges is affordable at small volumes and not at large ones, and the repulsive edges exist to
    place constraints rather than to cover every pair -- taking every k-th voxel keeps the
    constraint field while cutting the edge count by k^3.
    """
    shape = affinities.shape[1:]
    index = np.arange(int(np.prod(shape)), dtype=np.int64).reshape(shape)

    us, vs, priorities, attractive = [], [], [], []
    for channel, offset in enumerate(SHORT_OFFSETS + LONG_OFFSETS):
        is_attractive = channel < len(SHORT_OFFSETS)
        # max(s - o, 0): a negative stop would wrap and silently produce a `u` and `v` of
        # different lengths, which is reachable whenever an axis is shorter than the long-range
        # offset -- true of any block under 10 voxels deep.
        overlap = tuple(slice(0, max(s - o, 0)) for s, o in zip(shape, offset, strict=True))
        shifted = tuple(slice(o, o + max(s - o, 0)) for s, o in zip(shape, offset, strict=True))
        a = affinities[channel][overlap]
        u, v = index[overlap], index[shifted]

        if not is_attractive and repulsive_stride > 1:
            keep = tuple(slice(None, None, repulsive_stride) for _ in shape)
            a, u, v = a[keep], u[keep], v[keep]

        us.append(u.ravel())
        vs.append(v.ravel())
        priorities.append((a if is_attractive else 1.0 - a).ravel())
        attractive.append(np.full(u.size, is_attractive, dtype=bool))

    return (
        np.concatenate(us),
        np.concatenate(vs),
        np.concatenate(priorities).astype(np.float32),
        np.concatenate(attractive),
    )


def check_offsets(artifact: Any, expected: tuple[tuple[int, ...], ...]) -> None:
    """Refuse affinities whose declared per-channel offsets are not `expected`, channel by channel.

    The watershed reads channel i as the edge to the voxel `OFFSETS[i]` away, along the
    artifact's own axes. mia-train's predict.py declares what its channels are (`offsets`, along
    the store's axes); an artifact that does not is taken at its channel order, as before.
    """
    declared = artifact.attrs.get("offsets")
    if declared is None:
        return
    have = [tuple(int(v) for v in o) for o in declared][: len(expected)]
    if have != [tuple(o) for o in expected]:
        raise ValueError(
            f"{artifact.path} declares affinity offsets {have} for its first {len(expected)} "
            f"channels, but this post-processor reads them as {list(expected)}: a different "
            "neighbourhood, or the same one in another order, would be watershed as the wrong edges"
        )


def _channel_edges(shape: tuple[int, ...], repulsive_stride: int) -> list[int]:
    """How many edges `build_edges` emits for each channel of this shape and stride."""
    counts = []
    for channel, offset in enumerate(SHORT_OFFSETS + LONG_OFFSETS):
        extents = [max(int(s) - o, 0) for s, o in zip(shape, offset, strict=True)]
        if channel >= len(SHORT_OFFSETS) and repulsive_stride > 1:
            extents = [-(-e // repulsive_stride) for e in extents]
        counts.append(int(np.prod(extents)))
    return counts


def count_edges(shape: tuple[int, ...], repulsive_stride: int) -> int:
    """How many edges `build_edges` would emit for this shape and stride, without building them."""
    return sum(_channel_edges(shape, repulsive_stride))


def offset_steps(shape: tuple[int, ...]) -> np.ndarray:
    """Linear-index distance from a source voxel to its target, per channel."""
    strides = [int(np.prod(shape[axis + 1:])) for axis in range(len(shape))]
    return np.array([int(np.dot(strides, offset)) for offset in SHORT_OFFSETS + LONG_OFFSETS],
                    dtype=np.int64)


def _ranks_of(affinity: np.ndarray) -> tuple[np.ndarray, int]:
    """(rank[kind, i], number of ranks): where the priority of float32 value `affinity[i]` falls
    in descending order, as an attractive (kind 0) and as a repulsive (kind 1) edge.

    The priorities are `build_edges`' own on float32 affinities, ranked by the stable argsort
    itself, so values it cannot tell apart share a rank: -0.0 and 0.0, and NaNs, which it puts last.
    """
    with np.errstate(all="ignore"):
        key = -np.concatenate([affinity, 1.0 - affinity]).astype(np.float32)
        order = np.argsort(key, kind="stable")
        ordered = key[order]
        apart = (ordered[:-1] < ordered[1:]) | (np.isnan(ordered[1:]) & ~np.isnan(ordered[:-1]))
    rank = np.empty(key.size, dtype=np.int32 if key.size < 2**31 else np.int64)
    rank[order] = np.concatenate([[0], np.cumsum(apart)])
    return rank.reshape(2, -1), int(rank.max()) + 1


@functools.lru_cache(maxsize=1)
def _priority_ranks() -> tuple[np.ndarray, int]:
    """`_ranks_of` every float16 value, indexed by its bit pattern."""
    return _ranks_of(np.arange(1 << 16, dtype=np.uint16).view(np.float16).astype(np.float32))


def _coded(affinities: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """(codes, rank[kind, code], number of ranks): the affinities as integer codes, C-contiguous,
    and each code's priority rank as an attractive (kind 0) and as a repulsive (kind 1) edge.

    A float16, which is what artifacts store, is its own code: its bit pattern. Any other dtype is
    read as float32 and coded by its place among the distinct values (all NaNs are one value, and
    so are -0.0 and 0.0). Either way an edge's rank is the one the stable argsort of
    `build_edges`' priorities gives it, so the two give the same order.
    """
    if affinities.dtype == np.float16:
        return (np.ascontiguousarray(affinities).view(np.uint16), *_priority_ranks())
    flat = np.asarray(affinities, dtype=np.float32).reshape(-1)
    order = np.argsort(flat, kind="stable")
    ordered = flat[order]
    new = np.ones(flat.size, dtype=bool)                   # the first of each distinct value
    new[1:] = (ordered[1:] != ordered[:-1]) & ~(np.isnan(ordered[1:]) & np.isnan(ordered[:-1]))
    codes = np.empty(flat.size, dtype=np.uint32)
    codes[order] = np.cumsum(new, dtype=np.uint32) - np.uint32(1)
    return (codes.reshape(affinities.shape), *_ranks_of(ordered[new]))


def ordered_attractive(
    codes: np.ndarray, rank: np.ndarray, n_ranks: int, inside: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """The attractive edges in the reference's order, as (source voxel, channel): what
    `mws_kernel.process_volume` takes.

    `codes` and `rank` are `_coded`'s. The edges are placed by a counting sort over their ranks
    (`visit_edges`, two passes, 9 bytes an edge), which keeps edges of equal priority in
    `build_edges`' order, as the stable argsort keeps them: the list is the attractive part of
    the reference's order. With `inside` (the spatial shape, True inside), an edge with an end
    outside it is left out.
    """
    shape = tuple(int(s) for s in codes.shape[1:])
    extents = np.array([[max(s - o, 0) for s, o in zip(shape, offset, strict=True)]
                        for offset in SHORT_OFFSETS], dtype=np.int64)
    walk = (codes, rank, extents, np.ones(len(SHORT_OFFSETS), dtype=np.int64),
            offset_steps(shape)[: len(SHORT_OFFSETS)], len(SHORT_OFFSETS),
            np.zeros(1, dtype=bool) if inside is None else inside.reshape(-1), inside is not None)
    cursor = np.zeros(n_ranks, dtype=np.int64)
    visit_edges(*walk, cursor, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.uint8), False)
    total = int(cursor.sum())
    cursor = np.cumsum(cursor) - cursor                    # where each rank's edges start
    source = np.empty(total, dtype=np.int64)
    channel = np.empty(total, dtype=np.uint8)
    visit_edges(*walk, cursor, source, channel, True)
    return source, channel


def long_range_edges(
    shape: tuple[int, ...], repulsive_stride: int, inside: np.ndarray | None = None
) -> tuple[np.ndarray, int]:
    """(a byte per voxel saying which repulsive edges it has, how many repulsive edges there are).

    Bit k: the voxel is the source of the edge along axis k; bit 3 + k: it is the target. The
    edges are `build_edges`': sources on every `repulsive_stride`-th voxel of the window that
    leaves room for the offset and, with `inside`, both ends inside it.
    """
    present = np.zeros(shape, dtype=np.uint8)
    edges = 0
    for k, offset in enumerate(LONG_OFFSETS):
        source = tuple(slice(0, max(s - o, 0), repulsive_stride)
                       for s, o in zip(shape, offset, strict=True))
        target = tuple(slice(o, o + max(s - o, 0), repulsive_stride)
                       for s, o in zip(shape, offset, strict=True))
        if inside is None:
            present[source] |= np.uint8(1 << k)
            present[target] |= np.uint8(8 << k)
            edges += int(present[source].size)
        else:
            there = inside[source] & inside[target]
            present[source] |= there.astype(np.uint8) << np.uint8(k)
            present[target] |= there.astype(np.uint8) << np.uint8(3 + k)
            edges += int(np.count_nonzero(there))
    return present.reshape(-1), edges


def mutex_watershed_reference(
    u: np.ndarray, v: np.ndarray, priority: np.ndarray, attractive: np.ndarray, n_nodes: int
) -> np.ndarray:
    """Mutex watershed: edges in descending priority -> a label per node. The reference.

    The algorithm as plainly as it can be written, and the oracle `mws_kernel` is tested against;
    nothing scores with it. It walks about 0.3 M edges per second, against 2.3 M compiled.

    Union-find, plus a set of forbidden partners per cluster. Walking edges from most to least
    confident:

      * an **attractive** edge merges its two clusters, unless a mutex forbids it;
      * a **repulsive** edge records a mutex between them, so no later (weaker) attractive edge can
        join them.

    No threshold appears anywhere. Every attractive edge would eventually merge if left alone, so
    it is the repulsive constraints that carve the partition -- which is why the long-range
    channels matter and why discarding them forces a threshold to do their job.
    """
    parent = np.arange(n_nodes, dtype=np.int64)
    forbidden: dict[int, set[int]] = {}

    def find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:      # path compression
            parent[x], x = root, parent[x]
        return int(root)

    order = np.argsort(-priority, kind="stable")
    for e in order:
        ru, rv = find(int(u[e])), find(int(v[e]))
        if ru == rv:
            continue
        if attractive[e]:
            if rv in forbidden.get(ru, ()):
                continue
            # Union by set size, so the mutex sets merge in the cheaper direction.
            big, small = (
                (ru, rv) if len(forbidden.get(ru, ())) >= len(forbidden.get(rv, ()))
                else (rv, ru)
            )
            parent[small] = big
            moved = forbidden.pop(small, set())
            if moved:
                target = forbidden.setdefault(big, set())
                for other in moved:
                    target.add(other)
                    partners = forbidden.get(other)
                    if partners is not None:
                        partners.discard(small)
                        partners.add(big)
        else:
            forbidden.setdefault(ru, set()).add(rv)
            forbidden.setdefault(rv, set()).add(ru)

    # Clusters are numbered 1, 2, ... in the order of their first node, as `compact_roots` numbers
    # them: by the clusters alone, whichever node the loop above left as a cluster's root.
    roots = np.array([find(i) for i in range(n_nodes)], dtype=np.int64)
    _, first, cluster = np.unique(roots, return_index=True, return_inverse=True)
    number = np.empty(first.size, dtype=np.uint32)
    number[np.argsort(first)] = np.arange(1, first.size + 1, dtype=np.uint32)
    return number[cluster]


def mergeable(affinities: Any, min_affinity: float) -> Any:
    """Whether attractive edges of these affinities may merge: those of `min_affinity` or more,
    both read as float32, so a NaN never. With no minimum, 0, every edge may."""
    if not min_affinity:
        return np.ones(np.shape(affinities), dtype=bool)
    return np.asarray(affinities, dtype=np.float32) >= np.float32(min_affinity)


def segment(
    affinities: np.ndarray,
    repulsive_stride: int,
    mask: np.ndarray | None = None,
    *,
    min_affinity: float = 0.0,
    info: dict[str, Any] | None = None,
) -> np.ndarray:
    """(6, X, Y, Z) affinities -> (X, Y, Z) instance labels 1..k, by the compiled kernel.

    The labels are the reference's: its clusters, numbered in the order of their first voxel.
    With `mask` (the spatial shape, True inside), an edge with an end outside it is left out and
    a voxel outside it is 0. So is an attractive edge whose affinity is under `min_affinity`:
    nothing merges on it. The affinities are read as float32, whatever their dtype. `info`,
    when given, receives how the labelling was computed: `edges` counts every edge of the
    watershed, of both kinds, and `pair_insertions` the mutexes stored.
    """
    [(_, labels, how)] = segment_each(affinities, repulsive_stride, [min_affinity], mask)
    if info is not None:
        info.update(how)
    return labels


def segment_each(
    affinities: np.ndarray,
    repulsive_stride: int,
    min_affinities: Iterable[float],
    mask: np.ndarray | None = None,
) -> Iterator[tuple[float, np.ndarray, dict[str, Any]]]:
    """`segment` at each of these minimum affinities, for the time of the lowest alone:
    (minimum, labels, info), the highest minimum first.

    The attractive edges are walked strongest first, so the watershed at a minimum is the walk
    stopped at the first edge under it. From there the same walk goes on to the next minimum down.
    """
    start, seconds = time.perf_counter(), 0.0
    shape = tuple(int(s) for s in affinities.shape[1:])
    n_nodes = int(np.prod(shape))
    inside = None if mask is None else np.ascontiguousarray(mask, dtype=bool)
    if inside is not None and inside.shape != shape:
        raise ValueError(f"the mask is {inside.shape}, the affinities' volume {shape}")
    codes, rank, n_ranks = _coded(affinities[: len(SHORT_OFFSETS + LONG_OFFSETS)])
    source, channel = ordered_attractive(codes, rank, n_ranks, inside)
    present, repulsive = long_range_edges(shape, repulsive_stride, inside)
    codes = codes.reshape(codes.shape[0], -1)
    pairs, pool = volume_capacities(n_nodes)
    state = make_state(np.int64(n_nodes), np.int64(pairs), np.int64(pool))
    rings, done, growths = cluster_rings(present), 0, 0
    minima = sorted({float(m) for m in min_affinities}, reverse=True)
    for minimum in minima:
        stop = _count_mergeable(affinities, source, channel, minimum)
        state, grown = run_volume(state, source[:stop], channel[:stop], offset_steps(shape), codes,
                                  rank, present, rings, done)
        done, growths = stop, growths + grown
        parent, stored = state[0], int(state[-1][3])
        if minimum == minima[-1]:                      # the walk is over: freed before the labels
            del source, channel, present, codes, state, rings
        labels, _ = compact_roots(finalize(parent).reshape(shape), inside)
        seconds += time.perf_counter() - start         # not the caller's time between two minima
        yield minimum, labels, dict(implementation="compiled kernel, mutexes read from the volume",
                                    seconds=round(seconds, 1), edges=stop + repulsive,
                                    pair_insertions=stored, growths=growths)
        start = time.perf_counter()


def _count_mergeable(affinities: np.ndarray, source: np.ndarray, channel: np.ndarray,
                     min_affinity: float) -> int:
    """How many of the attractive edges, ordered strongest first, may merge."""
    shape = affinities.shape[1:]

    def under(i: int) -> bool:
        value = affinities[(channel[i], *np.unravel_index(source[i], shape))]
        return not mergeable(value, min_affinity)

    return bisect.bisect_left(range(source.size), True, key=under)


def computed_from(artifact: Any, origin: tuple[int, ...], shape: tuple[int, ...]) -> dict[str, Any]:
    """What a stored watershed is the watershed of: an artifact, as written then, and a region."""
    array = Path(artifact.array_path or artifact.path)
    metadata = array / "zarr.json" if (array / "zarr.json").is_file() else array / ".zarray"
    return {"affinities": str(Path(artifact.path).resolve()),
            "written": metadata.stat().st_mtime_ns,
            "region": [[int(o) for o in origin], [int(s) for s in shape]]}


def parse_min_affinities(values: Any, owner: str) -> tuple[float, ...]:
    """A `min_affinities` setting, checked and sorted; `[0]`, no minimum, is every caller's
    default."""
    if not values:
        raise ValueError(
            f"{owner} with an empty `min_affinities` has nothing to sweep. Use `[0]` for no "
            "minimum, which is the default."
        )
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1
           for v in values):
        raise ValueError(f"min_affinities must be affinities from 0 to 1, got {list(values)}")
    return tuple(sorted({float(v) for v in values}))


def watershed_points(strides: tuple[int, ...], min_affinities: tuple[float, ...]
                     ) -> list[dict[str, Any]]:
    """The candidate settings that each need a watershed of their own. A config that sweeps no
    minimum does not name one, so its records stay as they were."""
    if min_affinities == (0.0,):
        return [{"repulsive_stride": stride} for stride in strides]
    return [{"repulsive_stride": stride, "min_affinity": minimum}
            for stride in strides for minimum in min_affinities]


def watershed_folder(stride: int, min_affinity: float) -> str:
    """Where a scratch directory keeps the watersheds of these settings."""
    return f"repulsive_stride{stride}" + (f"_min_affinity{min_affinity}" if min_affinity else "")


@PostprocessRegistry.register("mws")
class MutexWatershed(BasePostprocess):
    """Six-channel affinities -> instances, with the repulsive edges doing the separating.

    `repulsive_strides`, `min_affinities` and `min_sizes` are the sweep, and `search_space()` is
    their cross-product.
    Subsampling the long-range edges is what makes this affordable on a large block -- every voxel
    contributing three repulsive edges is fine at 128^3 and not at 2000^3 -- but it is also the
    setting that decides the result, so it is fitted on validation rather than defaulted and
    forgotten. Stride 1 keeps every repulsive edge.

    **`min_sizes` matters more here than the name suggests.** Measured on `kasthuri15_ac4`, mutex
    watershed at stride 1 recovered 192 of 273 true objects at SQ 0.733 and cut `voi_merge` from
    6.753 to 0.550 against thresholded components -- it very nearly removes the merge errors. Its
    PQ was still 0.0049, because it also returned 57,350 single-figure fragments and PQ counts each
    as a false positive regardless of size. Without a size filter the metric hides the improvement
    almost completely.

    **`min_affinities` keeps the watershed from merging on weak evidence.** Without a minimum, any
    affinity merges where no mutex forbids it. Just outside a neuron, where the model is unsure of
    the surface, long-range edges part the voxels from the neuron, and the weak edges among them
    then glue them into a false shell around it. With a minimum they stay specks, which the size
    filter drops; too high a minimum breaks up neurons. On seven ExM volumes and one model, .5
    took pq from .321 to .346, and .6 was worse on the largest (2026-12-24). The default, `[0]`, is
    no minimum.

    **`fill_distances` grows the surviving segments back into the holes the size filter leaves**:
    every background voxel within that many voxels (Euclidean) of a segment takes its nearest
    segment's label, `"all"` filling every one (`size_filter.fill_holes`). It is the inference half
    of training on eroded labels -- the gap such a model predicts between neurons becomes specks the
    filter deletes -- and it is swept jointly with `min_sizes`, innermost, so one distance transform
    serves every distance of a given size filter. The default `[0]` adds nothing to the sweep, so a
    config without it scores exactly as before.

    **A watershed can be computed ahead of the scorer** (`compute_ahead`, the command
    `mia-evals watershed`). It runs on one core and the scorer takes its volumes one after another,
    so a task of many or large volumes is scored fastest with a job per volume first. Each result is
    kept in `<--scratch>/mws/<watershed_folder>/<volume>.zarr`, where the scorer, given the same
    --scratch, reads it (`from_artifact`). What is not there it computes itself, in memory. Ahead of
    the scorer, all `min_affinities` come out of one watershed (`segment_each`).
    """

    accepts = ("affinity",)
    produces = "instances"

    def __init__(
        self,
        repulsive_strides: tuple[int, ...] | list[int] = (1, 2, 4),
        min_affinities: tuple[float, ...] | list[float] = (0,),
        min_sizes: tuple[int, ...] | list[int] = (0,),
        fill_distances: tuple[int | str, ...] | list[int | str] = (0,),
        **settings: Any,
    ) -> None:
        super().__init__(
            repulsive_strides=repulsive_strides, min_affinities=min_affinities,
            min_sizes=min_sizes, fill_distances=fill_distances, **settings
        )
        self._last_run: dict[str, Any] | None = None
        self._scratch: Path | None = None
        if not repulsive_strides:
            raise ValueError("mws with an empty `repulsive_strides` has nothing to sweep")
        bad = sorted(s for s in repulsive_strides if int(s) < 1)
        if bad:
            raise ValueError(f"repulsive_strides must all be >= 1, got {bad}; 1 keeps every edge")
        self.repulsive_strides = tuple(int(s) for s in repulsive_strides)
        self.min_affinities = parse_min_affinities(min_affinities, "mws")
        if not min_sizes:
            raise ValueError(
                "mws with an empty `min_sizes` has nothing to sweep. Use `[0]` for no size filter, "
                "which is the default."
            )
        if any(int(v) < 0 for v in min_sizes):
            raise ValueError(f"min_sizes must be non-negative voxel counts, got {list(min_sizes)}")
        self.min_sizes = tuple(sorted({int(v) for v in min_sizes}))
        if not fill_distances:
            raise ValueError(
                "mws with an empty `fill_distances` has nothing to sweep. Use `[0]` for no filling, "
                "which is the default."
            )
        bad = [v for v in fill_distances
               if v != "all" and (isinstance(v, bool) or not isinstance(v, int) or v < 0)]
        if bad:
            raise ValueError(
                f'fill_distances must be non-negative voxel counts or "all", got {bad}'
            )
        self.fill_distances: tuple[int | str, ...] = tuple(
            sorted({int(v) for v in fill_distances if v != "all"})
        ) + (("all",) if "all" in fill_distances else ())
        #: The last size-filtered labelling that was filled and its distance transform, keyed by
        #: (the watershed's own key, min_size): the candidates of one min_size are adjacent in
        #: `search_space()`, so one entry is enough, and each entry is ~28 GB on a 1000^3 block.
        self._filled_basis: tuple[tuple, np.ndarray, tuple[np.ndarray, np.ndarray]] | None = None
        # The watershed depends on the affinities, the stride and the minimum affinity only; the
        # size filter is applied on top. Sweeping `min_sizes` therefore needs ONE watershed per
        # volume, stride and minimum, not one per candidate -- at 896^3 a watershed is 4 G edges and
        # about two hours, so four candidates would have cost eight. Keyed by a content fingerprint
        # rather than object identity because the scorer re-reads the artifact for every candidate;
        # one computed ahead, by its path.
        self._labellings: OrderedDict[tuple, tuple[np.ndarray, dict[str, Any]]] = OrderedDict()

    #: The int64 labellings kept, by total size rather than count. The scorer runs every fit volume
    #: for each candidate, so the cache has to hold the whole fit split at once: a 4-entry cache
    #: recomputed every watershed for every candidate of an 8-volume fit split. 896^3 is ~5.8 GB.
    CACHE_BYTES = 128 * 2**30

    def check_artifact(self, artifact: Any) -> None:
        check_offsets(artifact, SHORT_OFFSETS + LONG_OFFSETS)

    def run_info(self) -> dict[str, Any] | None:
        """How the labelling behind the last call was computed: implementation, edges, seconds."""
        return None if self._last_run is None else dict(self._last_run)

    @staticmethod
    def _fingerprint(affinities: np.ndarray) -> str:
        flat = affinities.reshape(-1)
        step = max(1, flat.size // 1_000_000)
        digest = hashlib.blake2b(digest_size=16)
        digest.update(np.ascontiguousarray(flat[::step]).tobytes())
        digest.update(np.ascontiguousarray(flat[-1024:]).tobytes())
        return f"{affinities.shape}:{affinities.dtype}:{digest.hexdigest()}"

    def use_scratch(self, directory: str | Path) -> None:
        self._scratch = Path(directory)

    def _stored_at(self, artifact: Any, stride: int, min_affinity: float) -> Path:
        assert self._scratch is not None
        name = artifact.path.name
        name = name if name.endswith(".zarr") else f"{name}.zarr"
        return self._scratch / "mws" / watershed_folder(stride, min_affinity) / name

    def _stored(self, artifact: Any, origin: tuple[int, ...], shape: tuple[int, ...],
                stride: int, min_affinity: float) -> Any:
        """The labelling `compute_ahead` left for this region, opened but not read, or None."""
        from artifact import open_artifact

        if self._scratch is None:
            return None
        path = self._stored_at(artifact, stride, min_affinity)
        if not path.exists():
            return None
        stored = open_artifact(path)
        if stored.attrs.get("computed_from") != computed_from(artifact, origin, shape):
            print(f"  not used: {stored.path} is the watershed of another prediction or region",
                  flush=True)
            return None
        return stored

    def compute_ahead(self, artifact: Any, origin: tuple[int, ...],
                      shape: tuple[int, ...]) -> bool:
        from artifact import write_scored

        if self._scratch is None:
            raise ValueError("a watershed computed ahead needs a scratch directory to go to")
        for stride in self.repulsive_strides:
            missing = []
            for minimum in self.min_affinities:
                if self._stored(artifact, origin, shape, stride, minimum) is None:
                    missing.append(minimum)
                else:
                    print(f"  {self._stored_at(artifact, stride, minimum)} is there already",
                          flush=True)
            if not missing:
                continue
            source = computed_from(artifact, origin, shape)     # before the read, not after it
            affinities = artifact.read(origin, shape, self.reads_channels())
            for minimum, labels, info in segment_each(affinities, stride, missing):
                self._say(info)
                path = self._stored_at(artifact, stride, minimum)
                path.parent.mkdir(parents=True, exist_ok=True)
                # Under a name of its own until it is whole: the scorer may be looking.
                partial = path.with_name(f".{path.name}.{socket.gethostname()}.{os.getpid()}")
                write_scored(partial, labels, artifact, tuple(origin), computed_from=source,
                             watershed=info, convention=self.describe(
                                 {"repulsive_stride": stride, "min_affinity": minimum}))
                if path.exists():                                # another prediction's, see above
                    shutil.rmtree(path)
                partial.rename(path)
                print(f"  wrote {path}", flush=True)
        return True

    def from_artifact(self, artifact: Any, origin: tuple[int, ...], shape: tuple[int, ...],
                      **params: Any) -> np.ndarray | None:
        """`__call__`'s labelling from a watershed computed ahead, or None when there is none."""
        stride, minimum = int(params["repulsive_stride"]), float(params.get("min_affinity", 0))
        stored = self._stored(artifact, origin, shape, stride, minimum)
        if stored is None:
            return None

        def read() -> tuple[np.ndarray, dict[str, Any]]:
            info = dict(stored.attrs["watershed"])
            print(f"  mws watershed of {artifact.path.stem}: computed ahead, in "
                  f"{info['seconds']:.0f} s", flush=True)
            return stored.load().astype(np.int64), info

        key = (stride, str(stored.path))
        return self._filtered(self._kept(key, read), key, params)

    @staticmethod
    def _say(info: dict[str, Any]) -> None:
        print(f"  mws watershed: {info['edges']:,} edges, {info['implementation']}, "
              f"{info['seconds']:.0f} s, {info['pair_insertions']:,} mutexes stored, "
              f"{info['growths']} growth(s)", flush=True)

    def _watershed(self, affinities: np.ndarray, stride: int, min_affinity: float
                   ) -> tuple[np.ndarray, dict[str, Any]]:
        info: dict[str, Any] = {}
        labels = segment(affinities, stride, min_affinity=min_affinity, info=info).astype(np.int64)
        self._say(info)
        return labels, info

    def _labelling(self, affinities: np.ndarray, stride: int, min_affinity: float) -> np.ndarray:
        return self._kept((stride, min_affinity, self._fingerprint(affinities)),
                          lambda: self._watershed(affinities, stride, min_affinity))

    def _kept(self, key: tuple, compute: Callable[[], tuple[np.ndarray, dict[str, Any]]]
              ) -> np.ndarray:
        """The labelling under `key`: computed once, then kept for the sweep's other candidates."""
        cached = self._labellings.get(key)
        if cached is None:
            cached = compute()
            self._labellings[key] = cached
            while (len(self._labellings) > 1 and
                   sum(kept.nbytes for kept, _ in self._labellings.values()) > self.CACHE_BYTES):
                self._labellings.popitem(last=False)
        else:
            self._labellings.move_to_end(key)
        self._last_run = cached[1]
        return cached[0]

    def search_space(self) -> list[dict[str, Any]]:
        space = [
            {**watershed, "min_size": min_size}
            for watershed in watershed_points(self.repulsive_strides, self.min_affinities)
            for min_size in self.min_sizes
        ]
        if self.fill_distances == (0,):
            return space              # no `fill_distance` key: earlier configs' records stay identical
        return [{**point, "fill_distance": fill} for point in space for fill in self.fill_distances]

    def _filtered(self, labels: np.ndarray, key: tuple, params: dict[str, Any]) -> np.ndarray:
        """`labels`, the watershed kept under `key`, after the size filter and the filling."""
        min_size = int(params.get("min_size", 0))
        fill = params.get("fill_distance", 0)
        if not fill:
            return drop_small_components(labels.copy(), min_size)
        basis = (*key, min_size)
        if self._filled_basis is None or self._filled_basis[0] != basis:
            self._filled_basis = None                    # free the previous ~28 GB first
            filtered = drop_small_components(labels.copy(), min_size)
            self._filled_basis = (basis, filtered, nearest_segment(filtered))
        _, filtered, nearest = self._filled_basis
        filled = fill_holes(filtered, math.inf if fill == "all" else int(fill), nearest)
        # Always a fresh array, as the unfilled path returns: the basis serves the next distance.
        return filled.copy() if filled is filtered else filled

    def __call__(self, array: np.ndarray, **params: Any) -> np.ndarray:
        if array.shape[0] < 6:
            raise ValueError(
                f"mutex watershed needs all six affinity channels -- three attractive and three "
                f"repulsive -- but this artifact has {array.shape[0]}. With only the short-range "
                "half there are no repulsive edges, so it would degenerate to connected components "
                "over the attractive graph; use cc_threshold for that."
            )
        # float16, which is what artifacts store, is watershed as it is: `segment` reads it as
        # float32 without making the copy. Any other dtype is cast, as before.
        affinities = array if array.dtype == np.float16 else np.asarray(array, dtype=np.float32)
        stride, minimum = int(params["repulsive_stride"]), float(params.get("min_affinity", 0))
        labels = self._labelling(affinities, stride, minimum)
        return self._filtered(labels, (stride, minimum, self._fingerprint(affinities)), params)

    def describe(self, params: dict[str, Any]) -> str:
        text = f"mws(repulsive_stride={params['repulsive_stride']}"
        minimum = float(params.get("min_affinity", 0))
        min_size = int(params.get("min_size", 0))
        fill = params.get("fill_distance", 0)
        return (text + (f", min_affinity={minimum:g}" if minimum else "")
                + (f", min_size={min_size}" if min_size else "")
                + (f", fill={fill}" if fill else "") + ")")
