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
plainly as possible, in Python: the definition, and the oracle the compiled kernel is tested
against. Nothing scores with it. `segment()` is what the post-processor calls. It runs the compiled
kernel (`mws_kernel.py`) with every edge in memory, or, above `MAX_IN_MEMORY_EDGES`, streams the
edges through disk in priority bands (`mws_stream.py`) into the same kernel. Both reproduce the
reference's partition exactly -- the unit tests require it -- so which one runs decides the time
and memory of a scoring job, never its numbers. Until 2026-09-23 `segment()` ran the Python
reference: about 2.5 hours per 896^3 block, against about 20 minutes compiled on a node of its own
(measured that day on all seven gary_comparison mws records; a second memory-heavy job on the same
node made it two to five times slower). Since 2026-12-19 a float16 volume's edges are put in order
by a counting sort (`ordered_edges`) instead of a stable argsort of the built edge list: the same
order, edge for edge, in 31 s instead of 642 s on such a block, which now takes about 7 minutes and
109 GB.

Clusters are numbered in the order of their first voxel, by `segment()` and by the reference alike,
so the two return the same array. Until 2026-12-20 `segment()` numbered them in the order of their
roots, a permutation of the same clusters. No metric depends on numbering, but VOI sums its terms
in label order, so a record scored before a change of numbering can differ from a re-score in VOI's
15th digit: re-scoring the seven records above reproduced every pq, choice and partition bit for
bit, and VOI to within 6e-15.
"""

from __future__ import annotations

import functools
import hashlib
import math
import shutil
import tempfile
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

from .base import BasePostprocess
from .registry import PostprocessRegistry
from .mws_kernel import (
    compact_roots,
    finalize,
    initial_capacities,
    make_state,
    run_ordered,
    visit_edges,
)
from .size_filter import drop_small_components, fill_holes, nearest_segment

SHORT_OFFSETS = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
LONG = 10
LONG_OFFSETS = ((LONG, 0, 0), (0, LONG, 0), (0, 0, LONG))

#: Above this many edges, `segment()` streams them through disk instead of holding them. Held in
#: memory, the ordered edges of a float16 volume take 9 bytes each (`ordered_edges`): 39 GB for an
#: 896^3 block at stride 1 (4.3 G edges), 72 GB at this limit. Another dtype is sorted, at about 42
#: bytes an edge. Streaming holds one priority band at a time instead, at the price of writing
#: every edge to disk and reading it back. Both feed the same kernel in the same order, so the
#: limit changes time and memory only; a scoring config can move it with `max_in_memory_edges`
#: under `[postprocess]`.
MAX_IN_MEMORY_EDGES = 8_000_000_000
#: Streaming block edge, in voxels. Rounded down to a multiple of the repulsive stride, so that the
#: sources each block keeps are exactly the ones `build_edges` keeps for the whole volume.
STREAM_BLOCK = 256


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


@functools.lru_cache(maxsize=1)
def _priority_ranks() -> tuple[np.ndarray, int]:
    """(rank[kind, bit pattern], number of ranks): where the priority of each float16 value falls
    in descending order, as an attractive (kind 0) and as a repulsive (kind 1) edge.

    The priorities are `build_edges`' own on float32 affinities, ranked by the stable argsort
    itself, so values it cannot tell apart share a rank: -0.0 and 0.0, and NaNs, which it puts last.
    """
    affinity = np.arange(1 << 16, dtype=np.uint16).view(np.float16).astype(np.float32)
    with np.errstate(all="ignore"):
        key = -np.concatenate([affinity, 1.0 - affinity]).astype(np.float32)
        order = np.argsort(key, kind="stable")
        ordered = key[order]
        apart = (ordered[:-1] < ordered[1:]) | (np.isnan(ordered[1:]) & ~np.isnan(ordered[:-1]))
    rank = np.empty(key.size, dtype=np.int32)
    rank[order] = np.concatenate([[0], np.cumsum(apart)])
    return rank.reshape(2, -1), int(rank.max()) + 1


def _sorted_edges(
    affinities: np.ndarray, repulsive_stride: int, inside: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """`ordered_edges` for float32 affinities: every edge built, then put in order by the stable
    argsort the reference uses."""
    u, v, priority, _ = build_edges(affinities, repulsive_stride)
    channel = np.repeat(np.arange(len(SHORT_OFFSETS + LONG_OFFSETS), dtype=np.uint8),
                        _channel_edges(affinities.shape[1:], repulsive_stride))
    if inside is not None:
        keep = inside[u] & inside[v]
        u, priority, channel = u[keep], priority[keep], channel[keep]
    del v
    # Equal priorities are abundant (affinities are float16 on disk), and the partition depends on
    # how those ties are broken: by position in `build_edges`' output.
    order = np.argsort(-priority, kind="stable")
    del priority
    return u[order], channel[order]


def ordered_edges(
    affinities: np.ndarray, repulsive_stride: int, mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """(6, X, Y, Z) affinities -> every edge in the kernel's order, as (source voxel, channel).

    The order is the reference's: descending priority, equal priorities by position in
    `build_edges`' output. float16 affinities, which is what artifacts store, take few distinct
    values, so their edges are placed by a counting sort straight from the array (`visit_edges`):
    two passes and 9 bytes an edge. Any other dtype is cast to float32, built and sorted, at about
    42 bytes an edge. Both read the affinities as float32 and give the same order. With `mask`
    (the spatial shape, True inside), an edge with an end outside it is left out.
    """
    shape = tuple(int(s) for s in affinities.shape[1:])
    inside = None if mask is None else np.ascontiguousarray(mask, dtype=bool).reshape(-1)
    if affinities.dtype != np.float16:
        return _sorted_edges(np.asarray(affinities, dtype=np.float32), repulsive_stride, inside)
    offsets = SHORT_OFFSETS + LONG_OFFSETS
    extents = np.array([[max(s - o, 0) for s, o in zip(shape, offset, strict=True)]
                        for offset in offsets], dtype=np.int64)
    strides = np.array([1 if channel < len(SHORT_OFFSETS) else repulsive_stride
                        for channel in range(len(offsets))], dtype=np.int64)
    rank, n_ranks = _priority_ranks()
    walk = (affinities.view(np.uint16), rank, extents, strides, offset_steps(shape),
            len(SHORT_OFFSETS), inside if inside is not None else np.zeros(1, dtype=bool),
            inside is not None)
    cursor = np.zeros(n_ranks, dtype=np.int64)
    visit_edges(*walk, cursor, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.uint8), False)
    total = int(cursor.sum())
    cursor = np.cumsum(cursor) - cursor                    # where each rank's edges start
    source = np.empty(total, dtype=np.int64)
    channel = np.empty(total, dtype=np.uint8)
    visit_edges(*walk, cursor, source, channel, True)
    return source, channel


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


def _in_memory(affinities: np.ndarray, repulsive_stride: int) -> tuple[np.ndarray, dict[str, Any]]:
    """Every edge put in order (`ordered_edges`) and fed to the compiled kernel at once."""
    shape = tuple(int(s) for s in affinities.shape[1:])
    n_nodes = int(np.prod(shape))
    source, channel = ordered_edges(affinities, repulsive_stride)
    n_edges = int(source.size)
    pairs, pool = initial_capacities(n_nodes)
    state = make_state(np.int64(n_nodes), np.int64(pairs), np.int64(pool))
    state, growths = run_ordered(state, source, channel, offset_steps(shape), len(SHORT_OFFSETS))
    del source, channel
    parent, insertions = state[0], int(state[-1][3])
    del state
    labels, _ = compact_roots(finalize(parent).reshape(shape))
    return labels, {"edges": n_edges, "pair_insertions": insertions, "growths": growths}


def _streamed(
    affinities: np.ndarray, repulsive_stride: int, scratch: Path
) -> tuple[np.ndarray, dict[str, Any]]:
    """The edges written to disk in priority bands and fed to the same kernel band by band."""
    from .mws_stream import segment_streaming      # imports this module's offsets

    shape = tuple(int(s) for s in affinities.shape[1:])
    block = max(repulsive_stride, (STREAM_BLOCK // repulsive_stride) * repulsive_stride)

    def read_block(origin: tuple[int, ...], size: tuple[int, ...]) -> np.ndarray:
        window = tuple(slice(o, o + n) for o, n in zip(origin, size, strict=True))
        return affinities[(slice(None), *window)]

    scratch.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="mws_stream_", dir=scratch))
    try:
        labels, stats = segment_streaming(
            read_block, shape, work, block=block, repulsive_stride=repulsive_stride
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return labels, {k: stats[k] for k in ("edges", "pair_insertions", "growths")}


def segment(
    affinities: np.ndarray,
    repulsive_stride: int,
    *,
    max_in_memory_edges: int = MAX_IN_MEMORY_EDGES,
    scratch: str | Path | None = None,
    info: dict[str, Any] | None = None,
) -> np.ndarray:
    """(6, X, Y, Z) affinities -> (X, Y, Z) instance labels 1..k, by the compiled kernel.

    In memory when the block has at most `max_in_memory_edges` edges, streamed through `scratch`
    otherwise. The labels are the reference's either way: its clusters, numbered in the order of
    their first voxel. The affinities are read as float32, whatever their dtype. `info`, when
    given, receives how the labelling was computed.
    """
    shape = tuple(int(s) for s in affinities.shape[1:])
    n_edges = count_edges(shape, repulsive_stride)
    start = time.perf_counter()
    if n_edges <= max_in_memory_edges:
        labels, stats = _in_memory(affinities, repulsive_stride)
        how = "compiled kernel, edges in memory"
    else:
        if scratch is None:
            raise ValueError(
                f"this block has {n_edges:,} edges, more than max_in_memory_edges="
                f"{max_in_memory_edges:,}, so its edges must be streamed through disk -- but no "
                "scratch directory was given. `mia-evals score` passes its --scratch; a direct "
                "caller passes `scratch=` (or calls `use_scratch` on the post-processor)."
            )
        labels, stats = _streamed(affinities, repulsive_stride, Path(scratch))
        how = "compiled kernel, edges streamed through disk"
    if info is not None:
        info.update(implementation=how, seconds=round(time.perf_counter() - start, 1), **stats)
    return labels


@PostprocessRegistry.register("mws")
class MutexWatershed(BasePostprocess):
    """Six-channel affinities -> instances, with the repulsive edges doing the separating.

    `repulsive_strides` and `min_sizes` are the sweep, and `search_space()` is their cross-product.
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

    **`fill_distances` grows the surviving segments back into the holes the size filter leaves**:
    every background voxel within that many voxels (Euclidean) of a segment takes its nearest
    segment's label, `"all"` filling every one (`size_filter.fill_holes`). It is the inference half
    of training on eroded labels -- the gap such a model predicts between neurons becomes specks the
    filter deletes -- and it is swept jointly with `min_sizes`, innermost, so one distance transform
    serves every distance of a given size filter. The default `[0]` adds nothing to the sweep, so a
    config without it scores exactly as before.
    """

    accepts = ("affinity",)
    produces = "instances"

    def __init__(
        self,
        repulsive_strides: tuple[int, ...] | list[int] = (1, 2, 4),
        min_sizes: tuple[int, ...] | list[int] = (0,),
        fill_distances: tuple[int | str, ...] | list[int | str] = (0,),
        max_in_memory_edges: int = MAX_IN_MEMORY_EDGES,
        **settings: Any,
    ) -> None:
        super().__init__(
            repulsive_strides=repulsive_strides, min_sizes=min_sizes,
            fill_distances=fill_distances, max_in_memory_edges=max_in_memory_edges, **settings
        )
        if int(max_in_memory_edges) < 0:
            raise ValueError(f"max_in_memory_edges must be >= 0, got {max_in_memory_edges}")
        self.max_in_memory_edges = int(max_in_memory_edges)
        self._scratch: Path | None = None
        self._last_run: dict[str, Any] | None = None
        if not repulsive_strides:
            raise ValueError("mws with an empty `repulsive_strides` has nothing to sweep")
        bad = sorted(s for s in repulsive_strides if int(s) < 1)
        if bad:
            raise ValueError(f"repulsive_strides must all be >= 1, got {bad}; 1 keeps every edge")
        self.repulsive_strides = tuple(int(s) for s in repulsive_strides)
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
        #: (stride, affinities fingerprint, min_size): the candidates of one min_size are adjacent in
        #: `search_space()`, so one entry is enough, and each entry is ~28 GB on a 1000^3 block.
        self._filled_basis: tuple[tuple, np.ndarray, tuple[np.ndarray, np.ndarray]] | None = None
        # The watershed depends on the affinities and the stride only; the size filter is applied on
        # top. Sweeping `min_sizes` therefore needs ONE watershed per (volume, stride), not one per
        # candidate -- at 896^3 a watershed is 4 G edges and about two hours, so four candidates
        # would have cost eight. Keyed by a content fingerprint rather than object identity because
        # the scorer re-reads the artifact for every candidate.
        self._labellings: OrderedDict[tuple, tuple[np.ndarray, dict[str, Any]]] = OrderedDict()

    #: The int64 labellings kept, by total size rather than count. The scorer runs every fit volume
    #: for each candidate, so the cache has to hold the whole fit split at once: a 4-entry cache
    #: recomputed every watershed for every candidate of an 8-volume fit split. 896^3 is ~5.8 GB.
    CACHE_BYTES = 128 * 2**30

    def check_artifact(self, artifact: Any) -> None:
        check_offsets(artifact, SHORT_OFFSETS + LONG_OFFSETS)

    def use_scratch(self, directory: str | Path) -> None:
        """Where to stream edges for a block above `max_in_memory_edges`."""
        self._scratch = Path(directory) / "mws"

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

    def _labelling(self, affinities: np.ndarray, stride: int) -> np.ndarray:
        key = (stride, self._fingerprint(affinities))
        cached = self._labellings.get(key)
        if cached is None:
            info: dict[str, Any] = {}
            labels = segment(
                affinities, stride, max_in_memory_edges=self.max_in_memory_edges,
                scratch=self._scratch, info=info,
            ).astype(np.int64)
            print(f"  mws watershed: {info['edges']:,} edges, {info['implementation']}, "
                  f"{info['seconds']:.0f} s, {info['pair_insertions']:,} pair insertions, "
                  f"{info['growths']} growth(s)", flush=True)
            cached = (labels, info)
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
            {"repulsive_stride": stride, "min_size": min_size}
            for stride in self.repulsive_strides
            for min_size in self.min_sizes
        ]
        if self.fill_distances == (0,):
            return space              # no `fill_distance` key: earlier configs' records stay identical
        return [{**point, "fill_distance": fill} for point in space for fill in self.fill_distances]

    def _filled(self, affinities: np.ndarray, labels: np.ndarray, stride: int, min_size: int,
                fill: int | str) -> np.ndarray:
        key = (stride, self._fingerprint(affinities), min_size)
        if self._filled_basis is None or self._filled_basis[0] != key:
            self._filled_basis = None                    # free the previous ~28 GB first
            filtered = drop_small_components(labels.copy(), min_size)
            self._filled_basis = (key, filtered, nearest_segment(filtered))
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
        stride = int(params["repulsive_stride"])
        labels = self._labelling(affinities, stride)
        min_size = int(params.get("min_size", 0))
        fill = params.get("fill_distance", 0)
        if not fill:
            return drop_small_components(labels.copy(), min_size)
        return self._filled(affinities, labels, stride, min_size, fill)

    def describe(self, params: dict[str, Any]) -> str:
        text = f"mws(repulsive_stride={params['repulsive_stride']}"
        min_size = int(params.get("min_size", 0))
        fill = params.get("fill_distance", 0)
        return (text + (f", min_size={min_size}" if min_size else "")
                + (f", fill={fill}" if fill else "") + ")")
