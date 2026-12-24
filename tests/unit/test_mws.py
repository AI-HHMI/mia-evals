"""Mutex watershed, checked against cases whose answers follow from the definition.

Ported from `mia_score_mws.py --self-test`, which was a function inside a script and therefore ran
only when someone remembered to pass the flag. The cases are unchanged; what changed is that they
now run in CI.

Written from the paper rather than checked against a reference implementation, because the
reference (`affogato`) is CMake-only and does not pip-install -- so these cases are the only thing
standing between the implementation and a plausible-looking partition.
"""

from __future__ import annotations

import json
import shutil
import textwrap

import numpy as np
import pytest
import zarr
from conftest import name_axes

import evaluate
from artifact import open_artifact, write_artifact
from postprocess.mws import (
    LONG, build_edges, count_edges, mutex_watershed_reference, segment, segment_each,
)

pytestmark = pytest.mark.unit


def test_definitional_cases():
    # 1. Two nodes, one attractive edge -> one cluster.
    out = mutex_watershed_reference(np.array([0]), np.array([1]), np.array([0.9]), np.array([True]), 2)
    assert len(set(out.tolist())) == 1, out

    # 2. The same pair, but a stronger repulsive edge first -> two clusters. This is the whole
    #    point: repulsion seen earlier blocks a later merge.
    out = mutex_watershed_reference(np.array([0, 0]), np.array([1, 1]), np.array([0.9, 0.5]),
                          np.array([False, True]), 2)
    assert len(set(out.tolist())) == 2, out

    # 3. Weaker repulsion, stronger attraction -> merged, because the merge is processed first and
    #    the mutex arrives too late to undo it.
    out = mutex_watershed_reference(np.array([0, 0]), np.array([1, 1]), np.array([0.9, 0.2]),
                          np.array([True, False]), 2)
    assert len(set(out.tolist())) == 1, out

    # 4. Transitivity of the constraint: a-b merge, b-c mutex, then a-c attractive must be blocked.
    out = mutex_watershed_reference(
        np.array([0, 1, 0]), np.array([1, 2, 2]), np.array([0.9, 0.8, 0.7]),
        np.array([True, False, True]), 3)
    assert out[0] == out[1] != out[2], out

    # NOTE both remaining cases use a volume LARGER than the long-range offset. At 8^3 with
    # LONG=10 there are no long-range edges at all, so a test there would pass or fail for
    # reasons that have nothing to do with repulsion.
    side = 3 * LONG

    # 5. Repulsive channels at affinity 1 mean repulsion 0, i.e. no constraints, so every
    #    connected component collapses to one label -- MWS degenerates to connected components
    #    over the attractive graph, as it must.
    rng = np.random.default_rng(0)
    aff = np.zeros((6, side, side, side), dtype=np.float32)
    aff[:3] = rng.random((3, side, side, side))    # arbitrary attractive weights
    aff[3:] = 1.0
    labels = segment(aff, 1)
    assert len(np.unique(labels)) == 1, np.unique(labels)

    # 6. A plane of repulsion across x splits the volume. The short-range x edge at the plane is
    #    cut, and every long-range x pair straddling it repels.
    cut = side // 2
    aff = np.zeros((6, side, side, side), dtype=np.float32)
    aff[:3] = 0.9
    aff[3:] = 1.0
    aff[0, cut] = 0.0                              # attractive x edge across the plane: no pull
    aff[3, max(cut - LONG + 1, 0) : cut + 1] = 0.0  # long-range x pairs straddling it: full push
    labels = segment(aff, 1)
    assert len(np.unique(labels)) >= 2, f"expected a split, got {np.unique(labels)}"

    # 7. A minimum affinity: an attractive edge under it merges nothing, one at it does, and
    #    without a minimum the weakest edge merges what no mutex keeps apart.
    aff = np.zeros((6, 1, 1, 4), dtype=np.float16)
    aff[2, 0, 0] = [0.9, 0.25, 0.5, 0.0]                      # the edges 0-1, 1-2 and 2-3
    assert segment(aff, 1).ravel().tolist() == [1, 1, 1, 1]
    assert segment(aff, 1, min_affinity=0.5).ravel().tolist() == [1, 1, 2, 2]


def test_mws_search_space_is_the_cross_product_and_names_min_size():
    """The size filter matters more for mws than for cc_threshold; see the class docstring.

    On kasthuri15_ac4 mws recovered 192/273 objects and cut voi_merge 6.753 -> 0.550, yet scored
    PQ 0.0049 because it also returned 57,350 tiny fragments. The parameter must therefore be
    swept and must appear in the description, or a leaderboard row cannot be read.
    """
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from postprocess.mws import MutexWatershed

    processor = MutexWatershed(repulsive_strides=[1, 2], min_sizes=[500, 0])
    assert processor.search_space() == [
        {"repulsive_stride": 1, "min_size": 0},
        {"repulsive_stride": 1, "min_size": 500},
        {"repulsive_stride": 2, "min_size": 0},
        {"repulsive_stride": 2, "min_size": 500},
    ]
    assert "min_size" not in processor.describe({"repulsive_stride": 1, "min_size": 0})
    assert "min_size=500" in processor.describe({"repulsive_stride": 1, "min_size": 500})


def test_mws_default_applies_no_size_filter():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from postprocess.mws import MutexWatershed

    assert MutexWatershed(repulsive_strides=[1]).search_space() == [
        {"repulsive_stride": 1, "min_size": 0}
    ]


# --- the production path must return the reference's labels --------------------------------------
#
# `segment()` scores every mws record. It walks the attractive edges only and reads the mutexes
# from the volume (`mws_kernel.process_volume`), and it must return exactly the array the Python
# reference returns over every edge: the same clusters, numbered in the order of their first
# voxel, 0 outside a mask.

IMPLEMENTATION = "compiled kernel, mutexes read from the volume"
KINDS = ("uniform", "saturated", "levels", "bits", "special", "boxes", "float32", "float64",
         "uint8")
MASKS = ("none", "random", "half")


def _float16_affinities(shape, seed):
    """float16-quantised like the artifacts on disk, which makes exact ties abundant."""
    rng = np.random.default_rng(seed)
    return rng.random((6, *shape), dtype=np.float32).astype(np.float16).astype(np.float32)


def _affinities(kind, shape, rng):
    """Six channels of one kind of values; float16 unless the kind names another dtype."""
    full = (6, *shape)
    if kind == "uniform":
        return rng.random(full, dtype=np.float32).astype(np.float16)
    if kind == "saturated":                                  # long runs of ties at both ends
        aff = rng.random(full, dtype=np.float32).astype(np.float16)
        aff[rng.random(full) < 0.3] = 1.0
        aff[rng.random(full) < 0.1] = 0.0
        return aff
    if kind == "levels":                                     # five values: ties across both kinds
        return rng.choice(np.linspace(0, 1, 5, dtype=np.float32), size=full).astype(np.float16)
    if kind == "bits":                                       # any float16 at all
        return rng.integers(0, 1 << 16, size=full, dtype=np.uint16).view(np.float16)
    if kind == "special":
        aff = rng.random(full, dtype=np.float32).astype(np.float16)
        odd = np.array([np.nan, np.inf, -np.inf, -0.0, 0.0, 1.5, 3.0, -0.25, -2.0, 6e-8, 65504.0,
                        1.0, 0.5], dtype=np.float16)
        hit = rng.random(full) < 0.3
        aff[hit] = rng.choice(odd, size=int(hit.sum()))
        return aff
    if kind == "boxes":                                      # objects: mutexes handed on at merges
        cells = rng.integers(3, 8, size=3)
        grid = np.indices(shape)
        objects = (grid[0] // cells[0]) * 10_000 + (grid[1] // cells[1]) * 100 + grid[2] // cells[2]
        aff = np.empty(full, dtype=np.float32)
        for channel, offset in enumerate(mws_offsets()):
            same = objects == np.roll(objects, [-o for o in offset], axis=(0, 1, 2))
            aff[channel] = np.clip(0.1 + 0.8 * same + rng.normal(0, 0.15, shape), 0, 1)
        return aff.astype(np.float16)
    if kind == "float32":                                    # values no float16 holds
        aff = rng.random(full, dtype=np.float32)
        odd = np.array([np.nan, np.inf, -np.inf, -0.0, 1e8, 1e-9, 0.1, 0.9, 0.30000001],
                       dtype=np.float32)
        hit = rng.random(full) < 0.2
        aff[hit] = rng.choice(odd, size=int(hit.sum()))
        return aff
    if kind == "float64":
        return rng.random(full)
    assert kind == "uint8"
    return rng.integers(0, 4, size=full, dtype=np.uint8)


def _mask(kind, shape, rng):
    if kind == "none":
        return None
    if kind == "random":
        return rng.random(shape) < 0.8
    grid = np.indices(shape)                                 # a half-space plus speckles
    return (grid[0] / shape[0] + grid[1] / shape[1] < 1.3) & (rng.random(shape) > 0.08)


def _edges(aff, stride, mask=None, min_affinity=0):
    """`build_edges`' edges on the float32 reading, less those with an end outside the mask and
    the attractive ones under the minimum affinity, which is an attractive edge's priority."""
    with np.errstate(all="ignore"):
        u, v, priority, attractive = build_edges(np.asarray(aff, dtype=np.float32), stride)
    keep = np.ones(u.size, dtype=bool)
    if mask is not None:
        keep &= mask.reshape(-1)[u] & mask.reshape(-1)[v]
    if min_affinity:
        keep &= ~attractive | (priority >= np.float32(min_affinity))
    return u[keep], v[keep], priority[keep], attractive[keep]


def _by_first_voxel(labels, mask=None):
    """Any labelling's clusters numbered in the order of their first voxel, 0 outside the mask."""
    labels = np.asarray(labels).reshape(-1)
    inside = np.arange(labels.size) if mask is None else np.flatnonzero(mask.reshape(-1))
    out = np.zeros(labels.size, dtype=np.uint32)
    _, first, cluster = np.unique(labels[inside], return_index=True, return_inverse=True)
    number = np.empty(first.size, dtype=np.uint32)
    number[np.argsort(first)] = np.arange(1, first.size + 1, dtype=np.uint32)
    out[inside] = number[cluster]
    return out


def _reference_labels(aff, stride, mask=None, min_affinity=0):
    """The Python reference over every edge: its own array, and with a mask its clusters inside
    it (a voxel outside it has no edge, so it is alone and becomes 0)."""
    shape = aff.shape[1:]
    with np.errstate(all="ignore"):
        labels = mutex_watershed_reference(*_edges(aff, stride, mask, min_affinity),
                                           int(np.prod(shape)))
    return (labels if mask is None else _by_first_voxel(labels, mask)).reshape(shape)


def test_the_reference_numbers_clusters_by_their_first_node():
    """Nodes 0 and 5 merge last and into node 5's side; the cluster still takes number 1."""
    u = np.array([1, 3, 5], dtype=np.int64)
    v = np.array([2, 4, 0], dtype=np.int64)
    labels = mutex_watershed_reference(u, v, np.array([0.9, 0.8, 0.7], dtype=np.float32),
                                       np.array([True, True, True]), 6)
    assert labels.dtype == np.uint32 and labels.tolist() == [1, 2, 2, 3, 3, 1]


@pytest.mark.parametrize("shape", [(12, 12, 12), (5, 17, 9), (20, 8, 14), (3, 3, 3)])
@pytest.mark.parametrize("stride", [1, 2, 3])
def test_count_edges_matches_build_edges(shape, stride):
    aff = np.zeros((6, *shape), dtype=np.float32)
    assert count_edges(shape, stride) == build_edges(aff, stride)[0].size


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("shape", [(14, 14, 14), (6, 23, 11), (18, 9, 21)])
@pytest.mark.parametrize("stride", [1, 2, 3])
def test_segment_returns_the_references_labels(seed, shape, stride):
    aff = _float16_affinities(shape, seed)
    info = {}
    labels = segment(aff, stride, info=info)
    assert info["implementation"] == IMPLEMENTATION
    assert info["edges"] == count_edges(shape, stride)
    assert labels.shape == shape and labels.min() == 1 and labels.dtype == np.uint32
    assert np.array_equal(_reference_labels(aff, stride), labels)


@pytest.mark.parametrize("mask_kind", MASKS)
@pytest.mark.parametrize("stride", [1, 2, 3])
@pytest.mark.parametrize("shape", [(12, 13, 11), (6, 23, 11)])
@pytest.mark.parametrize("kind", KINDS)
def test_segment_returns_the_references_labels_on_any_values_stride_and_mask(kind, shape, stride,
                                                                           mask_kind):
    """Every kind of value (ties everywhere, NaN, infinities, -0.0, values outside [0, 1], any
    bit pattern, three other dtypes) at every stride, with and without a mask."""
    rng = np.random.default_rng([KINDS.index(kind), MASKS.index(mask_kind), stride, *shape])
    aff = _affinities(kind, shape, rng)
    mask = _mask(mask_kind, shape, rng)
    info = {}
    labels = segment(aff, stride, mask, info=info)
    assert labels.shape == shape and labels.dtype == np.uint32
    assert np.array_equal(_reference_labels(aff, stride, mask), labels)
    assert info["edges"] == _edges(aff, stride, mask)[0].size
    if mask is not None:
        assert not labels[~mask].any() and labels[mask].all()


MINIMA = (0.75, 0.0, 0.3, 1.0, 0.5)


@pytest.mark.parametrize("room", ["as shipped", "for one mutex"])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("kind", KINDS)
def test_a_minimum_affinity_leaves_out_the_weaker_attractive_edges(kind, stride, masked, room,
                                                                  monkeypatch):
    """`segment` with a minimum is the reference without those edges, on every kind of value, and
    `segment_each` gives the same labels and counts for every minimum in one walk, which passes
    each edge once and goes on wherever the mutex store has to grow in between."""
    if room == "for one mutex":
        monkeypatch.setattr(mws_module, "volume_capacities", lambda n_nodes: (3, 2))
    passed = []
    real = mws_module.run_volume
    monkeypatch.setattr(mws_module, "run_volume", lambda state, source, *rest: (
        passed.append(source.size - rest[-1]) or real(state, source, *rest)))
    rng = np.random.default_rng([KINDS.index(kind), stride, masked])
    shape = (12, 13, 11)
    aff = _affinities(kind, shape, rng)
    mask = _mask("half", shape, rng) if masked else None
    walked = list(segment_each(aff, stride, MINIMA, mask))
    assert [minimum for minimum, _, _ in walked] == [1.0, 0.75, 0.5, 0.3, 0.0]
    assert sum(passed) == np.count_nonzero(_edges(aff, stride, mask)[3])
    for minimum, labels, each in walked:
        expected = _reference_labels(aff, stride, mask, minimum)
        alone = {}
        assert np.array_equal(segment(aff, stride, mask, min_affinity=minimum, info=alone),
                              expected)
        assert np.array_equal(labels, expected) and labels.dtype == expected.dtype
        assert alone["edges"] == _edges(aff, stride, mask, minimum)[0].size
        for count in ("edges", "pair_insertions", "growths", "implementation"):
            assert each[count] == alone[count], (minimum, count)
    clusters = [int(labels.max()) for _, labels, _ in walked]
    assert clusters == sorted(clusters, reverse=True) and clusters[0] > clusters[-1]


def test_segment_matches_on_smooth_affinities_with_large_clusters():
    """Random affinities give small clusters; a smooth field gives few large ones, the regime where
    scans walk long rings and merges hand mutexes on."""
    rng = np.random.default_rng(3)
    z, y, x = np.meshgrid(*[np.linspace(0, 3 * np.pi, 24)] * 3, indexing="ij")
    field = (np.sin(z) * np.cos(y) + np.sin(x)) / 2
    aff = np.clip(0.5 + 0.45 * field[None] + 0.05 * rng.standard_normal((6, 24, 24, 24)), 0, 1)
    aff = aff.astype(np.float16).astype(np.float32)
    for stride in (1, 2):
        assert np.array_equal(_reference_labels(aff, stride), segment(aff, stride))


@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("growth", ["as shipped", "the least room"])
def test_a_mutex_store_that_starts_with_room_for_one_grows_and_keeps_the_labels(monkeypatch,
                                                                              stride, growth):
    """The store only repeats what a scan finds, so neither its size nor how it grows may move a
    label. Started with room for one mutex; then, grown by the least room every time, the kernel
    stops for room at nearly every mutex it stores and resumes at that very edge."""
    from postprocess import mws as module
    from postprocess import mws_kernel

    def least(state):
        parent, key_a, key_b, head, chain_len, pool_val, pool_next, counters = state
        need = int(counters[2])
        live = int(mws_kernel._count_live(key_a, key_b, parent))
        key_a, key_b = mws_kernel._rehash(key_a, key_b, parent, np.int64(2 * (live + need) | 1))
        counters[0] = live
        used = int(counters[1])
        if used + 2 * need > pool_val.shape[0]:
            pool_val = mws_kernel._longer(pool_val, used, used + 2 * need)
            pool_next = mws_kernel._longer(pool_next, used, used + 2 * need)
        counters[2] = 0
        return parent, key_a, key_b, head, chain_len, pool_val, pool_next, counters

    monkeypatch.setattr(module, "volume_capacities", lambda n_nodes: (3, 2))
    if growth == "the least room":
        monkeypatch.setattr(mws_kernel, "grow_state", least)
    rng = np.random.default_rng(stride)
    aff = _affinities("boxes", (13, 12, 14), rng)
    mask = _mask("half", (13, 12, 14), rng)
    for inside in (None, mask):
        info = {}
        labels = segment(aff, stride, inside, info=info)
        assert np.array_equal(_reference_labels(aff, stride, inside), labels)
        assert info["pair_insertions"] > 5, "the draw must store mutexes"
        assert info["growths"] >= (info["pair_insertions"] // 4 if growth == "the least room"
                                   else 2)


@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("kind", ["levels", "special", "boxes"])
def test_the_rule_segment_applies_is_the_reference(kind, stride):
    """What `mws_kernel.process_volume` rests on, applied as plainly as it can be and with no
    kernel code: walk the attractive edges in the stable argsort's order, and merge two clusters
    unless a repulsive edge at an EARLIER POSITION of that order joins them."""
    shape = (5, 13, 12)
    aff = _affinities(kind, shape, np.random.default_rng([stride, KINDS.index(kind)]))
    u, v, priority, attractive = _edges(aff, stride)
    with np.errstate(all="ignore"):
        order = np.argsort(-priority, kind="stable")
    position = np.empty(order.size, dtype=np.int64)
    position[order] = np.arange(order.size)
    ur, vr, earlier = u[~attractive], v[~attractive], position[~attractive]
    cluster = np.arange(int(np.prod(shape)))
    for edge in order[attractive[order]]:
        a, b = cluster[u[edge]], cluster[v[edge]]
        if a == b:
            continue
        ca, cb = cluster[ur], cluster[vr]
        joined = ((ca == a) & (cb == b)) | ((ca == b) & (cb == a))
        if not np.any(joined & (earlier < position[edge])):
            cluster[cluster == b] = a
    expected = _reference_labels(aff, stride)
    assert 1 < expected.max() < expected.size, "the draw must both merge and keep apart"
    assert np.array_equal(_by_first_voxel(cluster).reshape(shape), expected)
    assert np.array_equal(segment(aff, stride), expected)


def test_segment_reads_the_first_six_channels_of_any_layout_and_refuses_a_misshapen_mask():
    rng = np.random.default_rng(11)
    aff = _affinities("saturated", (12, 11, 13), rng)
    view = np.concatenate([aff, aff])[:, ::-1][2:9]          # neither contiguous nor six channels
    six = np.ascontiguousarray(view[:6])
    mask = _mask("half", (12, 11, 13), rng)
    for stride in (1, 2):
        assert np.array_equal(segment(view, stride), _reference_labels(six, stride))
        assert np.array_equal(segment(view, stride, mask[::-1]),
                              _reference_labels(six, stride, np.ascontiguousarray(mask[::-1])))
    with pytest.raises(ValueError, match="mask"):
        segment(aff, 1, np.ones((12, 11, 12), dtype=bool))


# --- the edge order: the reference's --------------------------------------------------------------
#
# The watershed is defined by one order of the edges: `build_edges`, then a stable argsort of the
# priorities, so that equal priorities keep `build_edges`' order. `_stable_argsort_order` writes
# that order out; what `segment` walks is checked against it below, ties included, on every value
# float16 can hold.


def _stable_argsort_order(aff32, stride, mask=None):
    """(source, channel) in the reference's order: `build_edges`, then a stable argsort."""
    u, v, priority, attractive = build_edges(aff32, stride)
    counts = []
    for channel, offset in enumerate(mws_offsets()):
        step = 1 if channel < 3 else stride
        counts.append(int(np.prod([len(range(0, max(s - o, 0), step))
                                   for s, o in zip(aff32.shape[1:], offset, strict=True)])))
    channel = np.repeat(np.arange(6, dtype=np.uint8), counts)
    assert channel.size == u.size and np.array_equal(channel < 3, attractive)
    if mask is not None:
        keep = mask.reshape(-1)[u] & mask.reshape(-1)[v]
        u, priority, channel = u[keep], priority[keep], channel[keep]
    order = np.argsort(-priority, kind="stable")
    return u[order], channel[order]


def mws_offsets():
    from postprocess.mws import LONG_OFFSETS, SHORT_OFFSETS
    return SHORT_OFFSETS + LONG_OFFSETS


@pytest.mark.parametrize("stride", [1, 2])
def test_every_float16_value_is_ranked_as_the_stable_argsort_ranks_it(stride):
    """All 65,536 bit patterns in every channel: NaNs of every payload, both infinities, both
    zeros, subnormals, and values outside [0, 1], where 1 - a rounds in float32. Once as float16,
    ranked by bit pattern, and once as their float32 copy, coded as any other dtype is."""
    rng = np.random.default_rng(stride)
    shape = (16, 64, 64)                                     # 65,536 voxels
    aff16 = np.stack([rng.permutation(1 << 16).astype(np.uint16).view(np.float16).reshape(shape)
                      for _ in range(6)])
    with np.errstate(all="ignore"):
        source, channel = _stable_argsort_order(aff16.astype(np.float32), stride)
        for affinities in (aff16, aff16.astype(np.float32)):
            _ranks_sort_as_the_stable_argsort(affinities, stride, None, source, channel)


# --- what `segment` walks: the attractive edges in that order, and each edge's rank --------------
#
# `segment` codes the affinities (`_coded`: a float16 is its own code, any other dtype is coded by
# a sort), ranks the codes, and places the attractive edges by a counting sort over the ranks
# (`ordered_attractive`). The kernel compares a repulsive edge's rank with an attractive edge's,
# so the ranks of BOTH kinds must order every edge exactly as the stable argsort does.


def _ranks_sort_as_the_stable_argsort(affinities, stride, mask, source, channel):
    """(source, channel) is the reference's order of every edge. The attractive list must be its
    attractive part, and sorting every edge by its rank must give that order back."""
    from postprocess.mws import _coded, ordered_attractive

    codes, rank, n_ranks = _coded(affinities)
    assert codes.flags.c_contiguous and rank.shape == (2, rank.shape[1]) and rank.max() < n_ranks
    short = channel < 3
    walked = ordered_attractive(codes, rank, n_ranks, mask)
    assert walked[0].dtype == np.int64 and walked[1].dtype == np.uint8
    assert np.array_equal(walked[0], source[short]) and np.array_equal(walked[1], channel[short])
    own = rank[(~short).astype(np.intp), codes.reshape(6, -1)[channel, source]]
    assert np.all(np.diff(own) >= 0), "ranks never fall along the reference's order"
    # Equal ranks hold equal priorities, and there the reference goes by channel, then source.
    position = channel.astype(np.int64) * codes[0].size + source
    assert np.array_equal(np.lexsort((position, own)), np.arange(own.size))


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("stride", [1, 2, 3])
@pytest.mark.parametrize("kind", ["saturated", "levels", "special", "float32", "uint8"])
@pytest.mark.parametrize("shape", [(14, 14, 14), (6, 23, 11), (3, 3, 3), (1, 12, 25), (11, 1, 1)])
def test_the_ranks_order_every_edge_as_the_stable_argsort_does(shape, kind, stride, masked):
    rng = np.random.default_rng([sum(shape), stride, KINDS.index(kind)])
    aff = _affinities(kind, shape, rng)
    mask = (rng.random(shape) > 0.2) if masked else None
    with np.errstate(all="ignore"):
        source, channel = _stable_argsort_order(np.asarray(aff, dtype=np.float32), stride, mask)
        _ranks_sort_as_the_stable_argsort(aff, stride, mask, source, channel)


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("stride", [1, 2, 3, 4, 7])
@pytest.mark.parametrize("shape", [(14, 14, 14), (6, 23, 11), (10, 10, 10), (3, 3, 3), (1, 12, 25),
                                   (11, 1, 1)])
def test_the_byte_of_repulsive_edges_names_exactly_the_references(shape, stride, masked):
    """`long_range_edges` tells the kernel which repulsive edges a voxel has, as their source and
    as their target: they must be `build_edges`' repulsive edges, no more and no fewer."""
    from postprocess.mws import long_range_edges

    rng = np.random.default_rng([sum(shape), stride])
    mask = (rng.random(shape) > 0.2) if masked else None
    u, v, _, attractive = build_edges(np.zeros((6, *shape), dtype=np.float32), stride)
    counts = [int(np.prod([len(range(0, max(s - o, 0), 1 if c < 3 else stride))
                           for s, o in zip(shape, offset, strict=True)]))
              for c, offset in enumerate(mws_offsets())]
    channel = np.repeat(np.arange(6), counts)
    keep = ~attractive if mask is None else ~attractive & mask.reshape(-1)[u] & mask.reshape(-1)[v]
    present, edges = long_range_edges(shape, stride, mask)
    assert present.dtype == np.uint8 and present.shape == (int(np.prod(shape)),)
    assert edges == int(keep.sum()) and not np.any(present >> 6)
    for axis in range(3):
        along = keep & (channel == 3 + axis)
        assert np.array_equal(np.flatnonzero(present & (1 << axis)), np.sort(u[along]))
        assert np.array_equal(np.flatnonzero(present & (8 << axis)), np.sort(v[along]))


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("stride", [1, 2, 3])
def test_a_clusters_ring_holds_exactly_its_voxels_that_have_a_repulsive_edge(stride, masked):
    """What a scan relies on. The kernel walks a cluster's ring from its root, so the ring must
    hold every voxel of the cluster that has a repulsive edge, `size` must count them, and the
    root of a cluster that has any must be one of them."""
    from postprocess.mws import _coded, long_range_edges, offset_steps, ordered_attractive
    from postprocess.mws_kernel import (
        finalize,
        grow_state,
        make_state,
        process_volume,
        volume_capacities,
    )

    shape = (13, 12, 14)
    rng = np.random.default_rng([stride, int(masked)])
    aff = _affinities("boxes", shape, rng)
    mask = _mask("half", shape, rng) if masked else None
    codes, rank, n_ranks = _coded(aff)
    source, channel = ordered_attractive(codes, rank, n_ranks, mask)
    present, _ = long_range_edges(shape, stride, mask)
    n_nodes = int(np.prod(shape))
    state = make_state(np.int64(n_nodes), *(np.int64(c) for c in volume_capacities(n_nodes)))
    size = (present != 0).astype(np.int64)
    ring = np.arange(n_nodes, dtype=np.int64)
    done = 0
    while done < source.size:
        done = int(process_volume(source, channel, np.int64(done), offset_steps(shape),
                                  codes.reshape(6, -1), rank[0], rank[1], present, *state, size,
                                  ring))
        if done < source.size:
            state = grow_state(state)
    roots = finalize(state[0])
    assert np.array_equal(_by_first_voxel(roots, mask).reshape(shape),
                          _reference_labels(aff, stride, mask))
    off_ring = 0                                             # voxels of a cluster not on its ring
    for root in np.unique(roots):
        cluster = roots == root
        members = np.flatnonzero(cluster & (present != 0))
        assert size[root] == members.size
        off_ring += int(cluster.sum()) - members.size
        if members.size == 0:
            continue
        assert present[root] != 0, "the root of a cluster with a ring is on it"
        walked, voxel = [int(root)], int(ring[root])
        while voxel != root:
            walked.append(voxel)
            voxel = int(ring[voxel])
        assert sorted(walked) == members.tolist()
    assert off_ring > n_nodes // 8, "the draw must hold voxels that have no repulsive edge"


@pytest.mark.parametrize("stride", [1, 2])
def test_segment_reads_float16_as_its_float32_copy(stride):
    """What the scorer hands over since the float32 copy went: the labels must not move, and
    neither may a decision -- a float16 is ranked by its bit pattern, its float32 copy by a sort."""
    aff32 = _float16_affinities((18, 13, 22), 5)
    aff16 = aff32.astype(np.float16)
    info16, info32 = {}, {}
    labels16 = segment(aff16, stride, info=info16)
    labels32 = segment(aff32, stride, info=info32)
    assert np.array_equal(labels16, labels32)
    for key in ("implementation", "edges", "pair_insertions", "growths"):
        assert info16[key] == info32[key]


def test_the_postprocessor_watersheds_float16_without_a_float32_copy(monkeypatch):
    from postprocess import mws as module
    from postprocess.mws import MutexWatershed

    seen = []
    real = module.segment
    monkeypatch.setattr(module, "segment",
                        lambda aff, *args, **kwargs: seen.append(aff) or real(aff, *args, **kwargs))
    aff32 = _float16_affinities((12, 12, 12), 2)
    aff16 = aff32.astype(np.float16)
    from16 = MutexWatershed(repulsive_strides=[1])(aff16, repulsive_stride=1, min_size=0)
    from32 = MutexWatershed(repulsive_strides=[1])(aff32, repulsive_stride=1, min_size=0)
    from64 = MutexWatershed(repulsive_strides=[1])(aff32.astype(np.float64), repulsive_stride=1,
                                                   min_size=0)
    assert seen[0] is aff16 and seen[1].dtype == np.float32 and seen[2].dtype == np.float32
    assert np.array_equal(from16, from32) and np.array_equal(from64, from32)


def test_the_postprocessor_says_how_the_watershed_was_computed(tmp_path):
    from postprocess.mws import MutexWatershed

    aff = _float16_affinities((12, 11, 13), 1)
    processor = MutexWatershed(repulsive_strides=[1])
    processor.use_scratch(tmp_path)                          # the scorer always passes one
    labels = processor(aff.copy(), repulsive_stride=1, min_size=0)
    info = processor.run_info()
    assert set(info) == {"implementation", "seconds", "edges", "pair_insertions", "growths"}
    assert info["implementation"] == IMPLEMENTATION
    assert info["edges"] == count_edges((12, 11, 13), 1)
    assert np.array_equal(labels, _reference_labels(aff, 1))
    assert not any(tmp_path.iterdir()), "mws writes nothing to the scratch directory"
    with pytest.raises(ValueError, match="unknown key"):
        MutexWatershed(max_in_memory_edges=0)                # went with the streamed path


# --- growing the segments back into the size filter's holes --------------------------------------

from postprocess import mws as mws_module  # noqa: E402
from postprocess.mws import MutexWatershed  # noqa: E402


def test_fill_distances_join_the_sweep_innermost_and_name_themselves():
    processor = MutexWatershed(repulsive_strides=[1], min_sizes=[0, 500], fill_distances=[2, "all", 0])
    assert processor.search_space() == [
        {"repulsive_stride": 1, "min_size": min_size, "fill_distance": fill}
        for min_size in (0, 500) for fill in (0, 2, "all")
    ]
    assert "fill" not in processor.describe({"repulsive_stride": 1, "min_size": 500, "fill_distance": 0})
    assert "fill=2" in processor.describe({"repulsive_stride": 1, "min_size": 500, "fill_distance": 2})
    assert "fill=all" in processor.describe({"repulsive_stride": 1, "min_size": 0, "fill_distance": "all"})


@pytest.mark.parametrize("bad", [[], [-1], [1.5], [True], ["inf"]])
def test_rejects_an_unusable_fill_distances(bad):
    with pytest.raises(ValueError, match="fill_distances"):
        MutexWatershed(repulsive_strides=[1], fill_distances=bad)


def test_min_affinities_join_the_sweep_between_stride_and_size_and_name_themselves():
    processor = MutexWatershed(repulsive_strides=[1, 2], min_affinities=[0.5, 0, 0.25],
                               min_sizes=[0, 500])
    assert processor.search_space() == [
        {"repulsive_stride": stride, "min_affinity": minimum, "min_size": min_size}
        for stride in (1, 2) for minimum in (0.0, 0.25, 0.5) for min_size in (0, 500)
    ]
    point = {"repulsive_stride": 1, "min_affinity": 0.5, "min_size": 500}
    assert processor.describe(point) == "mws(repulsive_stride=1, min_affinity=0.5, min_size=500)"
    assert processor.describe({**point, "min_affinity": 0.0}) == processor.describe(
        {"repulsive_stride": 1, "min_size": 500}) == "mws(repulsive_stride=1, min_size=500)"


@pytest.mark.parametrize("bad", [[], [-0.1], [1.5], [True], ["0.5"], [float("nan")], [None]])
def test_rejects_an_unusable_min_affinities(bad):
    from postprocess.mws_blockwise import BlockwiseMutexWatershed

    for route in (MutexWatershed, BlockwiseMutexWatershed):
        with pytest.raises(ValueError, match="min_affinities"):
            route(min_affinities=bad)


def test_the_speck_the_filter_drops_is_filled_by_its_neighbours(monkeypatch):
    """One transform per size filter; every call returns a fresh array."""
    watershed = np.array([1, 1, 1, 3, 2, 2, 2], dtype=np.int64).reshape(-1, 1, 1)
    processor = MutexWatershed(repulsive_strides=[1], min_sizes=[2], fill_distances=[0, 1])
    monkeypatch.setattr(processor, "_labelling", lambda affinities, *settings: watershed)
    transforms = []
    real = mws_module.nearest_segment
    monkeypatch.setattr(mws_module, "nearest_segment", lambda labels: transforms.append(1) or real(labels))
    affinities = np.zeros((6, 7, 1, 1), dtype=np.float32)

    unfilled = processor(affinities, repulsive_stride=1, min_size=2, fill_distance=0)
    assert unfilled.ravel().tolist() == [1, 1, 1, 0, 2, 2, 2]
    filled = processor(affinities, repulsive_stride=1, min_size=2, fill_distance=1)
    assert filled.ravel()[3] in (1, 2) and 0 not in filled.ravel().tolist()
    filled[...] = 9
    again = processor(affinities, repulsive_stride=1, min_size=2, fill_distance=1)
    assert 9 not in again.ravel().tolist() and len(transforms) == 1
    assert watershed.ravel().tolist() == [1, 1, 1, 3, 2, 2, 2], "the cached watershed must stay intact"


def test_affinities_declaring_another_layout_are_refused(tmp_path):
    """mia-train declares what each affinity channel is (`offsets`, along the store's axes). The
    routes read channel i as one fixed offset; a different neighbourhood, or the same one in another
    order -- what a transposed prediction would declare -- must be refused, not watershed as the
    wrong edges. An artifact declaring nothing is read as before."""
    from artifact import open_artifact, write_artifact
    from postprocess.cc_threshold import ConnectedComponentThreshold
    from postprocess.mws import MutexWatershed
    from postprocess.mws_blockwise import BlockwiseMutexWatershed

    affinities = np.zeros((6, 4, 4, 4), dtype=np.float16)
    six = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [10, 0, 0], [0, 10, 0], [0, 0, 10]]

    def stored(name, offsets):
        attrs = {} if offsets is None else {"offsets": offsets}
        return open_artifact(write_artifact(tmp_path / f"{name}.zarr", affinities, "affinity",
                                            **attrs))

    routes = (MutexWatershed(repulsive_strides=[1]), BlockwiseMutexWatershed(),
              ConnectedComponentThreshold())
    for processor in routes:
        processor.check_artifact(stored(f"canonical_{type(processor).__name__}", six))
        processor.check_artifact(stored(f"undeclared_{type(processor).__name__}", None))
    swapped = [six[2], six[1], six[0], six[5], six[4], six[3]]
    eight = six[:3] + [[8, 0, 0], [0, 8, 0], [0, 0, 8]]
    for processor in routes:
        with pytest.raises(ValueError, match="reads them as"):
            processor.check_artifact(stored(f"swapped_{type(processor).__name__}", swapped))
    for processor in routes[:2]:
        with pytest.raises(ValueError, match="reads them as"):
            processor.check_artifact(stored(f"eight_{type(processor).__name__}", eight))
    routes[2].check_artifact(stored("eight_cc", eight))        # reads the short-range block only


@pytest.mark.parametrize("minima", [[0], [0, 0.5]])
def test_a_sweep_computes_each_volumes_watershed_once_however_many_volumes(monkeypatch, minima):
    """The scorer runs every fit volume for each candidate, so the cache must hold the whole fit
    split: with eight volumes, a cache of four entries recomputed all eight per candidate. A
    minimum affinity is a watershed of its own."""
    calls = []
    real = mws_module.segment
    monkeypatch.setattr(mws_module, "segment",
                        lambda *args, **kwargs: calls.append(1) or real(*args, **kwargs))
    processor = MutexWatershed(repulsive_strides=[1], min_affinities=minima, min_sizes=[0, 3])
    volumes = [_float16_affinities((6, 6, 6), seed) for seed in range(8)]
    for candidate in processor.search_space():                  # as the scorer loops
        for aff in volumes:
            processor(aff, **candidate)
    assert len(calls) == len(minima) * len(volumes)

    monkeypatch.setattr(MutexWatershed, "CACHE_BYTES", 0)       # the newest entry always stays
    tight = MutexWatershed(repulsive_strides=[1], min_sizes=[0, 3])
    first = tight(volumes[0], repulsive_stride=1, min_size=0)
    assert np.array_equal(tight(volumes[0], repulsive_stride=1, min_size=0), first)
    assert len(tight._labellings) == 1


# ---------------------------------------------------------- watersheds computed ahead of the scorer


def _task_on_disk(tmp_path, postprocess):
    """Two volumes with truth and affinities, and a scoring config that reports `alpha` and fits on
    `beta`: (config path, the arguments the commands share)."""
    entries = []
    shape = (14, 18, 12)
    grid = np.indices(shape)
    truth = (grid[0] // 7) * 10_000 + (grid[1] // 9) * 100 + grid[2] // 6
    for name, split, seed in (("alpha", "test", 6), ("beta", "val", 7)):
        store = zarr.open_group(str(tmp_path / f"{name}.zarr"), mode="w")
        store.create_array("labels/gt/s0", shape=shape, dtype="i8", chunks=shape)[:] = truth
        name_axes(tmp_path / f"{name}.zarr", "zyx", shape)
        box = "\n".join(f"  - - 0\n    - {s}" for s in shape)
        entries.append(f"- name: {name}\n  path: {tmp_path / f'{name}.zarr'}\n  image_key: raw\n"
                       f"  label_key: labels/gt\n  format: zarr3\n  bounding_box:\n{box}")
        (tmp_path / split).mkdir()
        write_artifact(tmp_path / split / f"{name}.zarr", _float16_affinities(shape, seed),
                       "affinity", origin=(0, 0, 0), run="unit_run", step=1)
    data = tmp_path / "data.yaml"
    data.write_text("resolutions: [[8.0, 8.0, 8.0]]\npatch_size: [4, 4, 4]\noutput_axes: lczyx\n"
                    "volumes:\n" + "\n".join(entries) + "\n")
    config = tmp_path / "mws_size_filter.toml"
    config.write_text(textwrap.dedent(f"""\
        task_name = "unit_task_v1"
        [data.test]
        config_path = "{data}"
        volumes = ["alpha"]
        [data.fit]
        config_path = "{data}"
        volumes = ["beta"]
        [task]
        name = "instance_seg"
        truth_kind = "instances"
        [metric]
        names = ["voxel_instance"]
        [postprocess]
        """) + postprocess)
    return config, {"config": config, "test": tmp_path / "test", "val": tmp_path / "val"}


def _command(function, shared, **own):
    function(type("Args", (), {**shared, **own})())


@pytest.mark.parametrize("minima, folders", [
    ("", [""]), ("min_affinities = [0, 0.4, 0.6]\n", ["", "_min_affinity0.4", "_min_affinity0.6"]),
])
def test_the_scorer_reads_watersheds_computed_ahead_and_writes_the_same_record(tmp_path,
                                                                               monkeypatch,
                                                                               minima, folders):
    """`mia-evals watershed`, one volume at a time and before the other is predicted, then `score`
    with the same --scratch: no watershed runs in the scorer, and the record and the scored
    labelling are those of a scorer that computed everything itself. Several minimum affinities
    come out of one watershed per volume and stride."""
    _, shared = _task_on_disk(
        tmp_path, 'name = "mws"\nrepulsive_strides = [1, 2]\nmin_sizes = [0, 12, 40]\n' + minima)
    walks = []
    real = mws_module.ordered_attractive
    monkeypatch.setattr(mws_module, "ordered_attractive",
                        lambda *args: walks.append(1) or real(*args))
    scoring = {"run_dir": None, "scored_out": None, "no_scored": False}
    _command(evaluate.cmd_score, shared, **scoring, leaderboard=tmp_path / "board_alone",
             scratch=tmp_path / "alone")

    ahead = tmp_path / "ahead"
    walks.clear()
    (tmp_path / "test" / "alpha.zarr").rename(tmp_path / "alpha_not_predicted_yet")
    _command(evaluate.cmd_watershed, shared, scratch=ahead, volume=["beta"])
    (tmp_path / "alpha_not_predicted_yet").rename(tmp_path / "test" / "alpha.zarr")
    _command(evaluate.cmd_watershed, shared, scratch=ahead, volume=[])      # beta is there already
    assert sorted(p.relative_to(ahead / "mws").as_posix() for p in (ahead / "mws").glob("*/*")) == (
        sorted(f"repulsive_stride{s}{folder}/{name}.zarr" for s in (1, 2) for folder in folders
               for name in ("alpha", "beta")))
    assert len(walks) == 4, "one watershed per volume and stride"

    def refuse(*args, **kwargs):
        raise AssertionError("the scorer computed a watershed it had been given")

    monkeypatch.setattr(mws_module, "segment_each", refuse)
    _command(evaluate.cmd_score, shared, **scoring, leaderboard=tmp_path / "board_ahead",
             scratch=ahead)

    records = []
    for board, scratch in (("board_alone", "alone"), ("board_ahead", "ahead")):
        [path] = (tmp_path / board).rglob("records/*.json")
        record = json.loads(path.read_text().replace(str(tmp_path / scratch), "SCRATCH"))
        for volume in record["region"]["volumes"].values():
            assert volume["postprocess_run"].pop("seconds") >= 0
        records.append((path.name, record))
        stored = zarr.open(str(tmp_path / scratch / "scored" / "alpha.zarr"), mode="r")
        records.append(np.asarray((stored["s0"] if hasattr(stored, "keys") else stored)[:]))
    assert records[0][0] == records[2][0] == "unit_run.step1.mws_size_filter.json"
    for key in ("task_name", "config", "scores", "per_volume", "postprocess", "region", "ranking",
                "producer"):
        assert records[0][1][key] == records[2][1][key], key
    assert ("min_affinity" in records[0][1]["postprocess"]["params"]) == bool(minima)
    assert np.array_equal(records[1], records[3]) and records[1].dtype == records[3].dtype


def test_a_watershed_computed_ahead_serves_every_candidate_of_a_sweep(tmp_path):
    """Strides, minimum affinities, size filters and fillings: `from_artifact` is `__call__`,
    dtype included."""
    settings = {"repulsive_strides": [1, 3], "min_affinities": [0, 0.5], "min_sizes": [0, 12],
                "fill_distances": [0, 2, "all"]}
    artifact = open_artifact(write_artifact(
        tmp_path / "v.zarr", _float16_affinities((12, 11, 13), 3), "affinity", origin=(5, 0, 2)))
    region = ((6, 0, 2), (11, 11, 12))
    ahead, alone = MutexWatershed(**settings), MutexWatershed(**settings)
    assert ahead.from_artifact(artifact, *region, repulsive_stride=1) is None      # no scratch
    ahead.use_scratch(tmp_path / "scratch")
    assert ahead.from_artifact(artifact, *region, repulsive_stride=1) is None      # nothing there
    assert ahead.compute_ahead(artifact, *region)
    for candidate in alone.search_space():
        got = ahead.from_artifact(artifact, *region, **candidate)
        want = alone(artifact.read(*region), **candidate)
        assert np.array_equal(got, want) and got.dtype == want.dtype, candidate
        assert ahead.run_info()["edges"] == alone.run_info()["edges"]


def test_a_watershed_of_another_region_or_prediction_is_not_used(tmp_path, capsys):
    shape = (12, 11, 13)
    path = write_artifact(tmp_path / "v.zarr", _float16_affinities(shape, 3), "affinity",
                          origin=(0, 0, 0))
    processor = MutexWatershed(repulsive_strides=[1])
    processor.use_scratch(tmp_path / "scratch")
    processor.compute_ahead(open_artifact(path), (0, 0, 0), shape)
    assert processor.from_artifact(open_artifact(path), (0, 0, 0), shape,
                                   repulsive_stride=1) is not None
    assert processor.from_artifact(open_artifact(path), (0, 0, 0), (12, 11, 12),
                                   repulsive_stride=1) is None

    shutil.rmtree(path)                                   # the same volume, predicted again
    again = _float16_affinities(shape, 4)
    path = write_artifact(tmp_path / "v.zarr", again, "affinity", origin=(0, 0, 0))
    assert processor.from_artifact(open_artifact(path), (0, 0, 0), shape,
                                   repulsive_stride=1) is None
    assert "another prediction or region" in capsys.readouterr().out
    processor = MutexWatershed(repulsive_strides=[1])
    processor.use_scratch(tmp_path / "scratch")
    processor.compute_ahead(open_artifact(path), (0, 0, 0), shape)        # replaces the old one
    got = processor.from_artifact(open_artifact(path), (0, 0, 0), shape, repulsive_stride=1)
    assert np.array_equal(got, segment(again, 1))


def test_the_watershed_command_names_what_it_cannot_do(tmp_path):
    _, shared = _task_on_disk(tmp_path, 'name = "cc_threshold"\nlogits = [0.0]\n')
    with pytest.raises(SystemExit, match="gamma"):
        _command(evaluate.cmd_watershed, shared, scratch=tmp_path / "s", volume=["gamma"])
    with pytest.raises(SystemExit, match="nothing to compute ahead"):
        _command(evaluate.cmd_watershed, shared, scratch=tmp_path / "s", volume=["alpha"])
