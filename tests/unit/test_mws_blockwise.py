"""Blockwise mutex watershed: exactly mutex watershed under one change of order, on any cut.

`postprocess.mws_blockwise` decides every edge inside a block before any edge that crosses a block
face, and is otherwise the algorithm `mws.segment` runs. On volumes small enough for the Python
reference to run the modified order directly, these pin that down: one block covering the region is
`mws.segment` label for label; any cut, with or without a mask and at any repulsive stride, is the
reference's partition on the modified order; and the machinery around it -- a mask placed by OME
geometry, workers, markers, a finisher, a plan refusing a different run, the scorer's lazy path --
leaves the numbers alone.
"""

from __future__ import annotations

import json
import os
import pickle
import shutil
import textwrap
from dataclasses import replace
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
import zarr
from conftest import name_axes

from artifact import write_artifact
from postprocess.mws import build_edges, mutex_watershed_reference, segment
from postprocess.mws_blockwise import (
    OFFSETS,
    ArraySource,
    BlockwiseRun,
    Source,
    block_boxes,
    lattice_mask,
    segment_block,
    stitch,
)

pytestmark = pytest.mark.unit

SHAPE = (36, 34, 32)
CHUNK = 4                                  # small chunks, so small blocks are legal


def _affinities(seed: int = 0, shape: tuple[int, ...] = SHAPE) -> np.ndarray:
    """Six float16 channels from a blocky labelling plus noise: clusters that cross block faces,
    and float16's ties, which the canonical order has to break."""
    rng = np.random.default_rng(seed)
    grid = np.indices(shape)
    labels = (grid[0] // 7) * 10_000 + (grid[1] // 9) * 100 + grid[2] // 6
    affinities = np.empty((6, *shape), dtype=np.float32)
    for channel, offset in enumerate(OFFSETS):
        same = labels == np.roll(labels, [-o for o in offset], axis=(0, 1, 2))
        affinities[channel] = np.clip(0.1 + 0.8 * same + rng.normal(0, 0.15, shape), 0, 1)
    return affinities.astype(np.float16)


def _mask(seed: int = 1) -> np.ndarray:
    """A half-space plus speckles: masked slabs and isolated holes, across block faces."""
    rng = np.random.default_rng(seed)
    grid = np.indices(SHAPE)
    return (grid[0] + grid[1] < 52) & (rng.random(SHAPE) > 0.08)


def _reference(affinities: np.ndarray, block: tuple[int, ...], stride: int,
               mask: np.ndarray | None, min_affinity: float = 0) -> np.ndarray:
    """The Python reference on the modified order: within-block edges first, then crossing ones,
    each in the canonical order (descending priority, then offset, then source). An attractive
    edge under the minimum affinity is left out."""
    u, v, priority, attractive = build_edges(affinities.astype(np.float32), stride)
    keep = ~attractive | (priority >= np.float32(min_affinity))
    if mask is not None:
        inside = mask.reshape(-1)
        keep &= inside[u] & inside[v]
    u, v, priority, attractive = u[keep], v[keep], priority[keep], attractive[keep]
    size = [min(b, s) for b, s in zip(block, SHAPE, strict=True)]
    cu = np.stack(np.unravel_index(u, SHAPE)) // np.asarray(size)[:, None]
    cv = np.stack(np.unravel_index(v, SHAPE)) // np.asarray(size)[:, None]
    crossing = np.any(cu != cv, axis=0)
    canonical = np.argsort(-priority, kind="stable")
    order = np.concatenate([canonical[~crossing[canonical]], canonical[crossing[canonical]]])
    ranks = np.arange(order.size, 0, -1, dtype=np.float64)        # the reference keeps this order
    labels = mutex_watershed_reference(u[order], v[order], ranks, attractive[order],
                                       int(np.prod(SHAPE)))
    return labels.reshape(SHAPE)


def _same_partition(a: np.ndarray, b: np.ndarray, where: np.ndarray) -> bool:
    pairs = np.unique(np.stack([a[where], b[where]]), axis=1)
    return pairs.shape[1] == np.unique(a[where]).size == np.unique(b[where]).size


def _blockwise(tmp_path, affinities, block, stride=1, mask=None, processes=1, min_affinity=0.0):
    run = BlockwiseRun(ArraySource(affinities, mask), tmp_path / "labels.zarr", block, stride,
                       chunk=CHUNK, min_affinity=min_affinity)
    run.run(processes=processes)
    return run.read(), run


@pytest.mark.parametrize("min_affinity", [0, 0.5])
@pytest.mark.parametrize("stride", [1, 2])
def test_one_block_is_mws_segment_label_for_label(tmp_path, stride, min_affinity):
    affinities = _affinities()
    labels, _ = _blockwise(tmp_path, affinities, SHAPE, stride, min_affinity=min_affinity)
    assert np.array_equal(labels, segment(affinities.astype(np.float32), stride,
                                          min_affinity=min_affinity))


@pytest.mark.parametrize("min_affinity", [0, 0.5])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("stride", [1, 2])
def test_a_block_hands_over_its_segment_labels_and_the_mutexes_of_its_boundary_clusters(
        stride, masked, min_affinity):
    """Stage 1, block by block. The local labels are `mws.segment`'s over the block and its mask.
    The carried mutexes are the pairs of boundary clusters that a repulsive edge of the block
    joins: checked here against the mutexes the kernel that stores one per repulsive edge holds
    between those clusters after every edge of the block, which is what the stitch must start
    from."""
    from postprocess.mws_kernel import EMPTY, finalize, initial_capacities, make_state, run_edges

    affinities = _affinities(seed=4)
    mask = _mask(seed=5) if masked else None
    source = ArraySource(affinities, mask)
    carried = 0
    for low, high in block_boxes(SHAPE, (12, 12, 12), stride, CHUNK):
        window = tuple(slice(lo, h) for lo, h in zip(low, high, strict=True))
        raw = np.ascontiguousarray(affinities[(slice(None), *window)])
        inside = None if mask is None else np.ascontiguousarray(mask[window])
        data = segment_block(source, low, high, SHAPE, stride, min_affinity)
        labels = data["labels"]
        info = {}
        assert np.array_equal(labels, segment(raw, stride, inside, min_affinity=min_affinity,
                                              info=info))
        assert labels.dtype == np.uint32 and int(data["clusters"]) == int(labels.max())
        assert data["stats"].tolist() == [info["edges"], info["growths"]]

        # The clusters that touch a face with a neighbour, read off the planes handed over.
        boundary = np.zeros(int(labels.max()) + 1, dtype=bool)
        for key, plane in data.items():
            if key.startswith(("source_labels_", "target_labels_")):
                boundary[plane] = True
        boundary[0] = False

        # Every edge of the block through the kernel that stores a mutex per repulsive edge.
        u, v, priority, attractive = build_edges(raw.astype(np.float32), stride)
        keep = ~attractive | (priority >= np.float32(min_affinity))
        if inside is not None:
            keep &= inside.reshape(-1)[u] & inside.reshape(-1)[v]
        u, v, priority, attractive = u[keep], v[keep], priority[keep], attractive[keep]
        order = np.argsort(-priority, kind="stable")
        state = make_state(np.int64(labels.size), *map(np.int64, initial_capacities(labels.size)))
        state, _ = run_edges(state, u[order], v[order], attractive[order])
        roots, key_a, key_b = finalize(state[0]), state[1], state[2]
        held = key_a != EMPTY
        a, b = key_a[held], key_b[held]
        live = (roots[a] == a) & (roots[b] == b)             # both ends are still clusters
        la, lb = labels.reshape(-1)[a[live]], labels.reshape(-1)[b[live]]
        between = boundary[la] & boundary[lb]
        expected = {(int(min(x, y)), int(max(x, y)))
                    for x, y in zip(la[between], lb[between], strict=True)}

        mutex = data["mutex"]
        assert mutex.dtype == np.uint32 and mutex.shape == (len(expected), 2)
        assert {(int(x), int(y)) for x, y in mutex} == expected
        assert np.all(mutex[:, 0] < mutex[:, 1])
        carried += len(expected)
    assert carried > 20, "the draw must carry mutexes"


def test_the_stitch_numbers_final_clusters_by_their_smallest_block_cluster():
    """Block clusters 2 and 5 are joined, and the kernel keeps 5 as their root, because 5 holds
    the mutexes. The final cluster still takes its number from 2, its smallest member: numbered
    by root it would come after clusters 3 and 4."""
    crossing = (np.array([2]), np.array([5]), np.array([0.9], dtype=np.float32),
                np.array([0], dtype=np.uint8), np.array([0]))
    table, stats = stitch([crossing], [np.array([[3, 5], [5, 6]])], 6)
    assert table.tolist() == [0, 1, 2, 3, 4, 2, 5] and stats["segments"] == 5
    untouched, stats = stitch([], [], 4)
    assert untouched.tolist() == [0, 1, 2, 3, 4] and stats["segments"] == 4


@pytest.mark.parametrize("min_affinity", [0, 0.2, 0.5])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("block", [(12, 12, 12), (16, 20, 12), (12, 36, 16), SHAPE])
def test_any_cut_is_the_reference_on_the_blocks_first_order(tmp_path, block, stride, masked,
                                                            min_affinity):
    affinities = _affinities()
    mask = _mask() if masked else None
    labels, run = _blockwise(tmp_path, affinities, block, stride, mask, min_affinity=min_affinity)
    inside = np.ones(SHAPE, dtype=bool) if mask is None else mask
    assert np.all(labels[~inside] == 0) and np.all(labels[inside] > 0)
    assert _same_partition(labels, _reference(affinities, block, stride, mask, min_affinity),
                           inside)
    if block != SHAPE:
        # The cut is real: clusters were joined across faces, not merely left alone.
        assert run.stats["crossing_pairs"] > 0
        assert run.stats["segments"] < run.stats["clusters"]


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("stride", [1, 2])
def test_float16_blocks_are_labelled_as_their_float32_copy(tmp_path, stride, masked):
    """A float16 is ranked by its bit pattern and any other dtype by a sort (`mws._coded`); the
    labelling must be the same, label for label."""
    affinities = _affinities(seed=2)
    mask = _mask() if masked else None
    stored, _ = _blockwise(tmp_path / "f16", affinities, (12, 12, 12), stride, mask)
    cast, _ = _blockwise(tmp_path / "f32", affinities.astype(np.float32), (12, 12, 12), stride,
                         mask)
    assert affinities.dtype == np.float16 and np.array_equal(stored, cast)


def test_a_pool_changes_nothing(tmp_path):
    affinities = _affinities(seed=3)
    alone, _ = _blockwise(tmp_path / "one", affinities, (12, 12, 12))
    pooled, _ = _blockwise(tmp_path / "pool", affinities, (12, 12, 12), processes=3)
    assert np.array_equal(alone, pooled)


def test_blocks_must_not_share_a_chunk_or_be_shallower_than_the_long_offset():
    with pytest.raises(ValueError, match="multiple of 4"):
        block_boxes(SHAPE, (14, 12, 12), 1, CHUNK)
    with pytest.raises(ValueError, match="at least 10"):
        block_boxes(SHAPE, (8, 12, 12), 1, CHUNK)
    with pytest.raises(ValueError, match="repulsive stride 3"):
        block_boxes(SHAPE, (16, 12, 12), 3, CHUNK)
    boxes = block_boxes(SHAPE, (12, 36, 16), 1, CHUNK)            # 36 >= 34 spans its axis
    assert len(boxes) == 3 * 1 * 2 and boxes[-1] == ((24, 0, 16), (36, 34, 32))


def _ome_group(path, array, axes, scale, translation, channel=False):
    """A single-level OME 0.5 group around `array`, as mia-train's predict.py writes one."""
    group = zarr.open_group(str(path), mode="w", zarr_format=3)
    group.create_array(name="s0", shape=array.shape, dtype=array.dtype)[:] = array
    names = [{"name": a, "type": "space", "unit": "nanometer"} for a in axes]
    if channel:
        names.insert(0, {"name": "c", "type": "channel"})
        scale, translation = [1.0, *scale], [0.0, *translation]
    group.attrs.update(ome={"version": "0.5", "multiscales": [{
        "axes": names, "datasets": [{"path": "s0", "coordinateTransformations": [
            {"type": "scale", "scale": list(scale)},
            {"type": "translation", "translation": list(translation)}]}]}]})
    return path


def test_a_mask_is_placed_by_both_sides_ome_geometry(tmp_path):
    """A 20 x 18 x 18 nm mask on a 20 x 9 x 9 nm lattice that starts two z planes into it: each
    lattice voxel takes the mask voxel its centre falls in, as the zebrafinch neuropil mask is."""
    from artifact import open_artifact

    rng = np.random.default_rng(0)
    mask = (rng.random((12, 8, 8)) > 0.5).astype(np.uint8)
    _ome_group(tmp_path / "mask.zarr", mask, "zyx", [20.0, 18.0, 18.0], [0.0, 4.5, 4.5])
    lattice = np.zeros((6, 8, 16, 16), dtype=np.float16)
    path = _ome_group(tmp_path / "aff.zarr", lattice, "zyx", [20.0, 9.0, 9.0],
                      [40.0, 0.0, 0.0], channel=True)
    zarr.open_group(str(path), mode="a").attrs.update(kind="affinity")
    artifact = open_artifact(path)

    placed = lattice_mask(artifact, tmp_path / "mask.zarr", (1, 2, 4), (6, 10, 8))
    expected = np.repeat(np.repeat(mask, 2, axis=1), 2, axis=2)[2:][1:7, 2:12, 4:12] != 0
    assert placed.dtype == bool and np.array_equal(placed, expected)
    with pytest.raises(ValueError, match="does not cover the region"):
        lattice_mask(artifact, tmp_path / "mask.zarr", (5, 0, 0), (6, 16, 16))
    moved = replace(artifact, origin=(100, 200, 300))      # as `BaseTask.place` moves a prediction
    assert np.array_equal(lattice_mask(moved, tmp_path / "mask.zarr", (101, 202, 304), (6, 10, 8)),
                          placed)


def _source(tmp_path, affinities, origin=(5, 6, 7)):
    path = write_artifact(tmp_path / "aff.zarr", affinities, "affinity", origin=origin)
    return Source(str(path), origin, SHAPE)


def test_workers_share_the_blocks_and_one_finisher_completes(tmp_path):
    affinities = _affinities(seed=2)
    source = _source(tmp_path, affinities)
    out = tmp_path / "out" / "v.zarr"
    out.parent.mkdir()

    def run(**kwargs):
        return BlockwiseRun(source, out, (12, 12, 12), 1, chunk=CHUNK).run(**kwargs)

    assert run(worker=0, workers=2) is None and not out.exists()
    assert run(worker=1, workers=2) is None
    assert run() == out                                   # the finisher: nothing left to segment
    assert not out.with_name("v.zarr.partial").exists()
    assert not out.with_name("v.zarr.blocks").exists()
    expected, _ = _blockwise(tmp_path / "memory", affinities, (12, 12, 12))
    assert np.array_equal(np.asarray(zarr.open_array(str(out / "s0"), mode="r")[:]), expected)
    assert run() == out                                   # complete: left alone


def test_a_worker_that_loses_the_race_to_make_the_partial_joins_the_winners(tmp_path, monkeypatch):
    """Workers started together all find no partial, and each makes one (2026-10-05, NISB: one of
    nine lost zarr's look-then-create race and crashed; in a stress test, a second creator found
    the other workers' segmented blocks and deleted the partial they were writing into). Replays
    the worst order: another worker publishes its partial, and segments its share into it, while
    this one is still building its own. This one's copy must be discarded and the other's used,
    and the labelling must be the one a single worker makes."""
    affinities = _affinities(seed=2)
    source = _source(tmp_path, affinities)
    out = tmp_path / "out" / "v.zarr"
    out.parent.mkdir()

    def run(**kwargs):
        return BlockwiseRun(source, out, (12, 12, 12), 1, chunk=CHUNK).run(**kwargs)

    real = BlockwiseRun._make_partial
    built = []

    def make(self, where):
        built.append(where)
        if len(built) == 1:                     # the worker started alongside gets there first
            assert run(worker=1, workers=2) is None
        real(self, where)

    monkeypatch.setattr(BlockwiseRun, "_make_partial", make)
    assert run(worker=0, workers=2) is None
    assert len(built) == 2 and not any(where.exists() for where in built)
    assert not list(out.parent.glob(".v.zarr.partial.*"))
    assert run() == out
    expected, _ = _blockwise(tmp_path / "memory", affinities, (12, 12, 12))
    assert np.array_equal(np.asarray(zarr.open_array(str(out / "s0"), mode="r")[:]), expected)


def test_the_plan_is_written_once_and_never_replaced(tmp_path):
    """Every worker that finds no plan writes one. Replacing a plan that is there would swap the
    file under a worker on another node reading it, which NFS answers with ESTALE (seen in the
    stress test, 2026-10-05): the first plan stays, the same file, and no temporary is left."""
    from postprocess.mws_blockwise import _write_json_once

    path = tmp_path / "plan.json"
    _write_json_once(path, {"plan": 1})
    inode = path.stat().st_ino
    _write_json_once(path, {"plan": 2})
    assert json.loads(path.read_text()) == {"plan": 1} and path.stat().st_ino == inode
    assert [p.name for p in tmp_path.iterdir()] == ["plan.json"]


def _held(root) -> list[str]:
    """Files under `root` this process holds open or memory-mapped."""
    held = []
    for fd in Path("/proc/self/fd").iterdir():
        try:
            held.append(os.readlink(fd))
        except OSError:
            continue
    held += [line.split(maxsplit=5)[5].strip() for line in
             Path("/proc/self/maps").read_text().splitlines() if len(line.split()) >= 6]
    return sorted({p for p in held if p.startswith(str(root))})


def test_nothing_is_held_open_when_the_work_is_deleted(tmp_path, monkeypatch):
    """On NFS a file deleted while still open or mapped stays as a hidden `.nfs*` entry and its
    directory cannot be removed -- the finisher once held the stitched table mapped and failed
    there. Local disks hide it, so the handles are checked at the moment of deletion."""
    probe = tmp_path / "probe.npy"                      # the check sees a mapping, as it must
    np.save(probe, np.zeros(4096))
    mapped = np.load(probe, mmap_mode="r")
    assert _held(tmp_path) == [str(probe)]
    del mapped
    assert _held(tmp_path) == []
    real = shutil.rmtree

    def checked(path, *args, **kwargs):
        held = _held(path)
        assert not held, f"{held} still held while {path} is deleted"
        return real(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", checked)
    BlockwiseRun(ArraySource(_affinities()), tmp_path / "labels.zarr", (12, 12, 12), 1,
                 chunk=CHUNK).run()
    assert not (tmp_path / "labels.zarr.blocks").exists()


def test_a_partial_run_is_continued_only_by_the_same_watershed(tmp_path):
    source = _source(tmp_path, _affinities())
    out = tmp_path / "v.zarr"
    BlockwiseRun(source, out, (12, 12, 12), 1, chunk=CHUNK).run(worker=0, workers=2)
    with pytest.raises(SystemExit, match="different watershed"):
        BlockwiseRun(source, out, (16, 12, 12), 1, chunk=CHUNK).run(worker=1, workers=2)
    with pytest.raises(SystemExit, match="different watershed"):
        BlockwiseRun(source, out, (12, 12, 12), 1, chunk=CHUNK,
                     min_affinity=0.5).run(worker=1, workers=2)
    shutil.rmtree(out.with_name("v.zarr.partial"))           # the labels gone, the markers left
    with pytest.raises(SystemExit, match="was missing"):
        BlockwiseRun(source, out, (12, 12, 12), 1, chunk=CHUNK).run(worker=1, workers=2)
    assert not out.with_name("v.zarr.partial").exists()      # the partial made to find out: gone
    assert not list(tmp_path.glob(".v.zarr.partial.*"))


@pytest.mark.parametrize("placed", [False, True])
def test_the_scorer_builds_the_labelling_once_and_reads_only_what_the_skeleton_touches(
        tmp_path, placed):
    """`mia-evals score` with route mws_blockwise: the labelling is built under the scratch
    directory over the scored region only, the record names it, and the score is the one the same
    labelling gets in memory -- whether the affinities state their position as `origin` or, as
    mia-train's predict.py writes them, as `native_box` (`BaseTask.place`), which the pool
    processes that reopen them must honour too."""
    pytest.importorskip("funlib.evaluate")
    import evaluate
    from metrics.skeleton import SkeletonExpectedRunLength

    affinities = _affinities(seed=4)
    origin, box = (5, 6, 7), [[9, 33], [8, 40], [7, 39]]       # the region: inside the artifact
    name = "cube_test"
    store = tmp_path / "store.zarr"
    (store / "skeletons").mkdir(parents=True)
    name_axes(store, "zyx", SHAPE, zarr_format=2)       # the box is placed by the store's axes
    graph, node = nx.Graph(axes="zyx"), 0
    for component, (z, y) in enumerate(((12, 15), (20, 30)), start=1):
        for x in range(10, 36):
            graph.add_node(node, id=component, index_position=(z, y, x),
                           nm_position=(z * 20.0, y * 9.0, x * 9.0))
            if x > 10:
                graph.add_edge(node - 1, node)
            node += 1
    (store / "skeletons" / f"{name}.pkl").write_bytes(pickle.dumps(graph))
    data = tmp_path / "data.yaml"
    data.write_text(textwrap.dedent(f"""\
        resolutions: [[20.0, 9.0, 9.0]]
        patch_size: [4, 4, 4]
        output_axes: lczyx
        volumes:
          - name: {name}
            path: {store}
            image_key: raw
            format: zarr2
            bounding_box: {json.dumps(box)}
        """))
    config = tmp_path / "mws_blockwise.toml"
    config.write_text(textwrap.dedent(f"""\
        task_name = "unit_tracing_v1"

        [data]
        config_path = "{data}"

        [task]
        name = "instance_seg"
        truth_kind = "skeleton"
        skeleton_name = "skeletons/{{volume}}.pkl"

        [postprocess]
        name = "mws_blockwise"
        block = [12, 12, 12]
        chunk = {CHUNK}

        [metric]
        names = ["skeleton_erl"]
        rank_by = "skeleton_erl"
        """))
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    if placed:
        write_artifact(artifacts / f"{name}.zarr", affinities, "affinity", run="unit_run",
                       step=1, scale=[1.0, 1.0, 1.0], covers_full_box=False,
                       native_box=[[o, o + s] for o, s in zip(origin, SHAPE, strict=True)])
    else:
        write_artifact(artifacts / f"{name}.zarr", affinities, "affinity", origin=origin,
                       run="unit_run", step=1)
    scratch = tmp_path / "scratch"
    args = type("Args", (), {
        "config": config, "test": artifacts, "val": None, "leaderboard": tmp_path / "board",
        "run_dir": None, "scored_out": None, "no_scored": False, "scratch": scratch,
    })()
    evaluate.cmd_score(args)

    [written] = list((tmp_path / "board").rglob("records/*.json"))
    payload = json.loads(written.read_text())
    built = scratch / "mws_blockwise" / "repulsive_stride1" / f"{name}.zarr"
    assert payload["region"]["volumes"][name]["scored_artifact"] == str(built / "s0")
    assert written.name == "unit_run.step1.mws_blockwise.json"

    window = tuple(slice(lo - o, hi - o) for (lo, hi), o in zip(box, origin, strict=True))
    region = affinities[(slice(None), *window)]
    expected, _ = _blockwise(tmp_path / "memory", region, (12, 12, 12))
    stored = np.asarray(zarr.open_array(str(built / "s0"), mode="r")[:])
    assert np.array_equal(stored, expected)
    context = {"origin": tuple(lo for lo, _ in box), "shape": expected.shape,
               "whole_region": True, "axes": None, "scratch_dir": tmp_path / "metric"}
    in_memory = SkeletonExpectedRunLength()(expected, graph, **context)
    assert payload["ranking"]["value"] == pytest.approx(in_memory["nerl"])


def test_a_size_filter_is_swept_over_one_watershed_per_region(tmp_path, monkeypatch):
    """`from_artifact`, the voxel-metric path: every `min_size` candidate reuses the one run on disk,
    so each block is segmented once per region, not once per candidate, and each candidate is the
    unfiltered labelling through `drop_small_components`. A lazy read refuses a size filter."""
    import postprocess.mws_blockwise as blockwise
    from artifact import open_artifact
    from postprocess.size_filter import drop_small_components

    processor = blockwise.BlockwiseMutexWatershed(block=(12, 12, 12), min_sizes=[40, 0],
                                                  chunk=CHUNK)
    assert processor.search_space() == [{"repulsive_stride": 1, "min_size": 0},
                                        {"repulsive_stride": 1, "min_size": 40}]
    assert blockwise.BlockwiseMutexWatershed().search_space() == [{"repulsive_stride": 1}]
    assert (processor.describe({"repulsive_stride": 1, "min_size": 40})
            == "mws_blockwise(repulsive_stride=1, block=[12, 12, 12], min_size=40)")
    assert (processor.describe({"repulsive_stride": 1})
            == "mws_blockwise(repulsive_stride=1, block=[12, 12, 12])")

    affinities = _affinities(seed=5)
    expected, _ = _blockwise(tmp_path / "memory", affinities, (12, 12, 12))
    sizes = np.bincount(expected.ravel())[1:]
    median = int(np.median(sizes[sizes > 0]))                     # drops about half the segments
    processor = blockwise.BlockwiseMutexWatershed(block=(12, 12, 12), min_sizes=[0, median],
                                                  chunk=CHUNK)
    path = write_artifact(tmp_path / "cube.zarr", affinities, "affinity", origin=(0, 0, 0),
                          run="unit_run", step=1)
    artifact = open_artifact(path)
    processor.use_scratch(tmp_path / "scratch")
    calls = []
    segment = blockwise.segment_block
    monkeypatch.setattr(blockwise, "segment_block",
                        lambda *args, **kwargs: calls.append(1) or segment(*args, **kwargs))

    unfiltered = processor.from_artifact(artifact, (0, 0, 0), SHAPE, repulsive_stride=1,
                                         min_size=0)
    filtered = processor.from_artifact(artifact, (0, 0, 0), SHAPE, repulsive_stride=1,
                                       min_size=median)
    assert len(calls) == len(block_boxes(SHAPE, (12, 12, 12), 1, CHUNK))
    assert np.array_equal(unfiltered, expected)
    assert np.array_equal(filtered, drop_small_components(expected.copy(), median))
    assert 0 < np.count_nonzero(filtered == 0) < filtered.size     # the filter removed something
    assert processor.run_info()["blocks"] == len(calls)
    assert np.array_equal(processor(affinities, repulsive_stride=1, min_size=median), filtered)
    with pytest.raises(ValueError, match="size filter"):
        processor.lazy(artifact, (0, 0, 0), SHAPE, repulsive_stride=1, min_size=median)


def test_a_minimum_affinity_is_a_run_of_its_own_in_the_sweep(tmp_path):
    """Each minimum has its own directory, labelling and plan; without one, all three are what
    they were before the setting existed. Skeleton metrics read it lazily, as any run."""
    import postprocess.mws_blockwise as blockwise
    from artifact import open_artifact
    from postprocess.size_filter import drop_small_components

    settings = {"block": (12, 12, 12), "chunk": CHUNK}
    assert blockwise.BlockwiseMutexWatershed(min_affinities=[0.5, 0]).search_space() == [
        {"repulsive_stride": 1, "min_affinity": 0.0}, {"repulsive_stride": 1, "min_affinity": 0.5}]
    processor = blockwise.BlockwiseMutexWatershed(min_affinities=[0, 0.5], min_sizes=[0, 40],
                                                  **settings)
    affinities = _affinities(seed=5)
    artifact = open_artifact(write_artifact(tmp_path / "cube.zarr", affinities, "affinity",
                                            origin=(0, 0, 0), run="unit_run", step=1))
    processor.use_scratch(tmp_path / "scratch")
    for candidate in processor.search_space():
        minimum = candidate["min_affinity"]
        expected, _ = _blockwise(tmp_path / f"memory_{minimum}", affinities, (12, 12, 12),
                                 min_affinity=minimum)
        expected = drop_small_components(expected.copy(), candidate["min_size"])
        assert np.array_equal(processor.from_artifact(artifact, (0, 0, 0), SHAPE, **candidate),
                              expected)
        plan = processor.run_info()
        assert plan.get("min_affinity", 0) == minimum and ("min_affinity" in plan) == (minimum > 0)
        assert np.array_equal(processor(affinities, **candidate), expected)
    lazy = processor.lazy(artifact, (0, 0, 0), SHAPE, repulsive_stride=1, min_affinity=0.5)
    assert np.array_equal(np.asarray(lazy.artifact.load()), processor.from_artifact(
        artifact, (0, 0, 0), SHAPE, repulsive_stride=1, min_affinity=0.5))
    runs = tmp_path / "scratch" / "mws_blockwise"
    assert sorted(p.name for p in runs.iterdir()) == ["repulsive_stride1",
                                                      "repulsive_stride1_min_affinity0.5"]
    assert processor.describe({"repulsive_stride": 1, "min_affinity": 0.5, "min_size": 40}) == (
        "mws_blockwise(repulsive_stride=1, min_affinity=0.5, block=[12, 12, 12], min_size=40)")


def test_the_scorer_fits_a_size_filter_over_blockwise_labellings_built_once(tmp_path,
                                                                           monkeypatch):
    """`mia-evals score` on a voxel metric with route mws_blockwise: the labellings are built under
    the scratch directory from the artifacts (never read in memory by the scorer), once per volume
    for the whole sweep, and the scored labelling is the fitted candidate's."""
    import evaluate
    import postprocess.mws_blockwise as blockwise
    from postprocess.size_filter import drop_small_components

    grid = np.indices(SHAPE)
    truth = (grid[0] // 7) * 10_000 + (grid[1] // 9) * 100 + grid[2] // 6   # _affinities' objects
    entries, artifacts = [], {}
    for name, seed in (("alpha", 6), ("beta", 7)):
        store = zarr.open_group(str(tmp_path / f"{name}.zarr"), mode="w")
        store.create_array("labels/gt/s0", shape=SHAPE, dtype="i8", chunks=SHAPE)[:] = truth
        name_axes(tmp_path / f"{name}.zarr", "zyx", SHAPE)
        box = "\n".join(f"  - - 0\n    - {s}" for s in SHAPE)
        entries.append(f"- name: {name}\n  path: {tmp_path / f'{name}.zarr'}\n  image_key: raw\n"
                       f"  label_key: labels/gt\n  format: zarr3\n  bounding_box:\n{box}")
        split = tmp_path / ("test" if name == "alpha" else "val")
        split.mkdir(exist_ok=True)
        artifacts[name] = _affinities(seed=seed)
        write_artifact(split / f"{name}.zarr", artifacts[name], "affinity", origin=(0, 0, 0),
                       run="unit_run", step=1)
    data = tmp_path / "data.yaml"
    data.write_text("resolutions: [[8.0, 8.0, 8.0]]\npatch_size: [4, 4, 4]\noutput_axes: lczyx\n"
                    "volumes:\n" + "\n".join(entries) + "\n")
    config = tmp_path / "mws_blockwise_size_filter.toml"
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

        [postprocess]
        name = "mws_blockwise"
        block = [12, 12, 12]
        chunk = {CHUNK}
        min_sizes = [0, 40]

        [metric]
        names = ["voxel_instance"]
        """))
    calls = []
    segment = blockwise.segment_block
    monkeypatch.setattr(blockwise, "segment_block",
                        lambda *args, **kwargs: calls.append(1) or segment(*args, **kwargs))
    scratch = tmp_path / "scratch"
    evaluate.cmd_score(type("Args", (), {
        "config": config, "test": tmp_path / "test", "val": tmp_path / "val",
        "leaderboard": tmp_path / "board", "run_dir": None, "scored_out": None,
        "no_scored": False, "scratch": scratch,
    })())

    assert len(calls) == 2 * len(block_boxes(SHAPE, (12, 12, 12), 1, CHUNK))  # once per volume
    for name in ("alpha", "beta"):
        assert (scratch / "mws_blockwise" / "repulsive_stride1" / f"{name}.zarr").is_dir()
    [written] = list((tmp_path / "board").rglob("records/*.json"))
    payload = json.loads(written.read_text())
    assert written.name == "unit_run.step1.mws_blockwise_size_filter.json"
    params = payload["postprocess"]["params"]
    assert set(params) == {"repulsive_stride", "min_size"} and params["min_size"] in (0, 40)
    expected, _ = _blockwise(tmp_path / "memory", artifacts["alpha"], (12, 12, 12))
    expected = drop_small_components(expected, params["min_size"])
    scored = payload["region"]["volumes"]["alpha"]["scored_artifact"]
    stored = zarr.open_group(scored, mode="r") if (Path(scored) / "s0").exists() else None
    stored = np.asarray((stored["s0"] if stored is not None else zarr.open_array(scored))[:])
    assert np.array_equal(stored, expected)
