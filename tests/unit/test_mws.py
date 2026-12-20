"""Mutex watershed, checked against cases whose answers follow from the definition.

Ported from `mia_score_mws.py --self-test`, which was a function inside a script and therefore ran
only when someone remembered to pass the flag. The cases are unchanged; what changed is that they
now run in CI.

Written from the paper rather than checked against a reference implementation, because the
reference (`affogato`) is CMake-only and does not pip-install -- so these cases are the only thing
standing between the implementation and a plausible-looking partition.
"""

from __future__ import annotations

import numpy as np
import pytest

from postprocess.mws import (
    LONG, build_edges, count_edges, mutex_watershed_reference, segment,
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


# --- the production path must reproduce the reference, partition for partition ------------------
#
# `segment()` scores every mws record. It runs the compiled kernel, in memory or with the edges
# streamed through disk, and both must give exactly the partition the Python reference gives: the
# labels may be numbered differently, which no metric sees, but no voxel may change cluster.


def _canonical(labels) -> np.ndarray:
    """Relabel by order of first appearance, so only the partition matters."""
    labels = np.asarray(labels).ravel()
    _, first_index, inverse = np.unique(labels, return_index=True, return_inverse=True)
    remap = np.empty(first_index.size, dtype=np.int64)
    remap[np.argsort(first_index)] = np.arange(first_index.size)
    return remap[inverse]


def _float16_affinities(shape, seed):
    """float16-quantised like the artifacts on disk, which makes exact ties abundant."""
    rng = np.random.default_rng(seed)
    return rng.random((6, *shape), dtype=np.float32).astype(np.float16).astype(np.float32)


def _reference_labels(aff, stride):
    u, v, priority, attractive = build_edges(aff, stride)
    return mutex_watershed_reference(u, v, priority, attractive, int(np.prod(aff.shape[1:])))


@pytest.mark.parametrize("shape", [(12, 12, 12), (5, 17, 9), (20, 8, 14), (3, 3, 3)])
@pytest.mark.parametrize("stride", [1, 2, 3])
def test_count_edges_matches_build_edges(shape, stride):
    aff = np.zeros((6, *shape), dtype=np.float32)
    assert count_edges(shape, stride) == build_edges(aff, stride)[0].size


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("shape", [(14, 14, 14), (6, 23, 11), (18, 9, 21)])
@pytest.mark.parametrize("stride", [1, 2, 3])
@pytest.mark.parametrize("path", ["memory", "stream"])
def test_segment_reproduces_the_reference_partition(monkeypatch, tmp_path, seed, shape, stride,
                                                   path):
    aff = _float16_affinities(shape, seed)
    info = {}
    if path == "memory":
        labels = segment(aff, stride, info=info)
        assert info["implementation"] == "compiled kernel, edges in memory"
    else:
        # Small blocks, so every volume here is several blocks per axis and the per-block stride
        # subsampling has to line up with the whole-volume one (the block is a multiple of it).
        from postprocess import mws as module
        monkeypatch.setattr(module, "STREAM_BLOCK", 8)
        labels = segment(aff, stride, max_in_memory_edges=0, scratch=tmp_path, info=info)
        assert info["implementation"] == "compiled kernel, edges streamed through disk"
        assert not any(tmp_path.rglob("bucket_*")), "the streamed edges must be cleaned up"
    assert info["edges"] == count_edges(shape, stride)
    assert labels.shape == shape and labels.min() == 1
    assert np.array_equal(_canonical(_reference_labels(aff, stride)), _canonical(labels))


def test_segment_matches_on_smooth_affinities_with_large_clusters():
    """Random affinities give small clusters; a smooth field gives few large ones, the regime where
    merges move long partner chains and the tables grow."""
    rng = np.random.default_rng(3)
    z, y, x = np.meshgrid(*[np.linspace(0, 3 * np.pi, 24)] * 3, indexing="ij")
    field = (np.sin(z) * np.cos(y) + np.sin(x)) / 2
    aff = np.clip(0.5 + 0.45 * field[None] + 0.05 * rng.standard_normal((6, 24, 24, 24)), 0, 1)
    aff = aff.astype(np.float16).astype(np.float32)
    for stride in (1, 2):
        expected = _canonical(_reference_labels(aff, stride))
        assert np.array_equal(expected, _canonical(segment(aff, stride)))


def test_streaming_without_a_scratch_directory_is_refused():
    aff = _float16_affinities((6, 6, 6), 0)
    with pytest.raises(ValueError, match="scratch"):
        segment(aff, 1, max_in_memory_edges=0)


# --- the edge order: a counting sort for float16, and it must be the stable argsort's ------------
#
# `ordered_edges` places a float16 volume's edges by a counting sort and sorts any other dtype as
# the reference does. The watershed is defined by this order, so the two must agree edge for edge,
# ties included, on every value float16 can hold.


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


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("stride", [1, 2, 3])
@pytest.mark.parametrize("shape", [(14, 14, 14), (6, 23, 11), (18, 9, 21), (3, 3, 3), (1, 12, 25),
                                   (11, 1, 1)])
def test_float16_edges_are_placed_in_the_stable_argsort_order(shape, stride, masked):
    from postprocess.mws import ordered_edges

    rng = np.random.default_rng(sum(shape) + stride)
    aff16 = rng.random((6, *shape), dtype=np.float32).astype(np.float16)
    aff16[rng.random(aff16.shape) < 0.3] = 1.0              # saturated values: long runs of ties
    aff16[rng.random(aff16.shape) < 0.1] = 0.0
    mask = (rng.random(shape) > 0.2) if masked else None
    source, channel = _stable_argsort_order(aff16.astype(np.float32), stride, mask)

    counted = ordered_edges(aff16, stride, mask)
    assert counted[0].dtype == np.int64 and counted[1].dtype == np.uint8
    assert np.array_equal(counted[0], source) and np.array_equal(counted[1], channel)
    sorted_ = ordered_edges(aff16.astype(np.float32), stride, mask)
    assert np.array_equal(sorted_[0], source) and np.array_equal(sorted_[1], channel)
    view = np.concatenate([aff16, aff16])[:, ::-1][2:9]     # neither contiguous nor six channels
    again = ordered_edges(view, stride, None if mask is None else mask[::-1])
    expected = _stable_argsort_order(np.ascontiguousarray(view[:6]).astype(np.float32), stride,
                                     None if mask is None else mask[::-1])
    assert np.array_equal(again[0], expected[0]) and np.array_equal(again[1], expected[1])


@pytest.mark.parametrize("stride", [1, 2])
def test_every_float16_value_is_ranked_as_the_stable_argsort_ranks_it(stride):
    """All 65,536 bit patterns in every channel: NaNs of every payload, both infinities, both
    zeros, subnormals, and values outside [0, 1], where 1 - a rounds in float32."""
    from postprocess.mws import ordered_edges

    rng = np.random.default_rng(stride)
    shape = (16, 64, 64)                                     # 65,536 voxels
    aff16 = np.stack([rng.permutation(1 << 16).astype(np.uint16).view(np.float16).reshape(shape)
                      for _ in range(6)])
    with np.errstate(all="ignore"):
        source, channel = _stable_argsort_order(aff16.astype(np.float32), stride)
    counted = ordered_edges(aff16, stride)
    assert np.array_equal(counted[0], source) and np.array_equal(counted[1], channel)


@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("path", ["memory", "stream"])
def test_segment_reads_float16_as_its_float32_copy(monkeypatch, tmp_path, stride, path):
    """What the scorer hands over since the float32 copy went: the labels must not move."""
    from postprocess import mws as module

    aff32 = _float16_affinities((18, 13, 22), 5)
    aff16 = aff32.astype(np.float16)
    monkeypatch.setattr(module, "STREAM_BLOCK", 8)
    limit = {} if path == "memory" else {"max_in_memory_edges": 0, "scratch": tmp_path}
    info16, info32 = {}, {}
    labels16 = segment(aff16, stride, info=info16, **limit)
    labels32 = segment(aff32, stride, info=info32, **limit)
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


def test_the_postprocessor_streams_through_its_scratch_and_says_so(tmp_path):
    from postprocess.mws import MutexWatershed

    aff = _float16_affinities((10, 10, 10), 1)
    in_memory = MutexWatershed(repulsive_strides=[1])
    held = in_memory(aff.copy(), repulsive_stride=1, min_size=0)
    assert in_memory.run_info()["implementation"] == "compiled kernel, edges in memory"

    streaming = MutexWatershed(repulsive_strides=[1], max_in_memory_edges=0)
    streaming.use_scratch(tmp_path)
    streamed = streaming(aff.copy(), repulsive_stride=1, min_size=0)
    assert streaming.run_info()["implementation"] == "compiled kernel, edges streamed through disk"
    assert np.array_equal(_canonical(held), _canonical(streamed))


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


def test_the_speck_the_filter_drops_is_filled_by_its_neighbours(monkeypatch):
    """One transform per size filter; every call returns a fresh array."""
    watershed = np.array([1, 1, 1, 3, 2, 2, 2], dtype=np.int64).reshape(-1, 1, 1)
    processor = MutexWatershed(repulsive_strides=[1], min_sizes=[2], fill_distances=[0, 1])
    monkeypatch.setattr(processor, "_labelling", lambda affinities, stride: watershed)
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


def test_a_sweep_computes_each_volumes_watershed_once_however_many_volumes(monkeypatch):
    """The scorer runs every fit volume for each candidate, so the cache must hold the whole fit
    split: with eight volumes, a cache of four entries recomputed all eight per candidate."""
    calls = []
    real = mws_module.segment
    monkeypatch.setattr(mws_module, "segment",
                        lambda *args, **kwargs: calls.append(1) or real(*args, **kwargs))
    processor = MutexWatershed(repulsive_strides=[1], min_sizes=[0, 3])
    volumes = [_float16_affinities((6, 6, 6), seed) for seed in range(8)]
    for candidate in processor.search_space():                  # as the scorer loops
        for aff in volumes:
            processor(aff, **candidate)
    assert len(calls) == len(volumes)

    monkeypatch.setattr(MutexWatershed, "CACHE_BYTES", 0)       # the newest entry always stays
    tight = MutexWatershed(repulsive_strides=[1], min_sizes=[0, 3])
    first = tight(volumes[0], repulsive_stride=1, min_size=0)
    assert np.array_equal(tight(volumes[0], repulsive_stride=1, min_size=0), first)
    assert len(tight._labellings) == 1
