"""The compiled mutex-watershed kernel must produce the same partition as the reference.

There is no external oracle for this algorithm. BANIS stubs it out (`raise NotImplementedError`),
PyPI's `affogato` is an unrelated package, and the real C++ affogato is CMake-only. So the readable
Python implementation in `postprocess.mws` *is* the specification, and these tests are the entire
correctness argument for the compiled version.

Partitions are compared invariant to representative choice. The union-by-size heuristic is free to
keep either member of a merged pair as the root, so two correct implementations can label the same
clusters differently. An earlier version of this comparison sorted by root id and reported 11
failures against a kernel whose partitions were in fact identical -- hence `canonical` below, and
hence a test for `canonical` itself.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from postprocess.mws import mutex_watershed_reference  # noqa: E402
from postprocess.mws_kernel import compact_roots, mutex_watershed_kernel  # noqa: E402

pytestmark = pytest.mark.unit


def canonical(labels) -> np.ndarray:
    """Relabel by order of first appearance, so only the partition matters."""
    labels = np.asarray(labels)
    _, first_index, inverse = np.unique(labels, return_index=True, return_inverse=True)
    by_appearance = np.argsort(first_index)
    remap = np.empty_like(by_appearance)
    remap[by_appearance] = np.arange(by_appearance.size)
    return remap[inverse]


def run_kernel(u, v, priority, attractive, n_nodes):
    order = np.argsort(-priority, kind="stable").astype(np.int64)
    want = max(64, 8 * int(u.size))
    capacity = 1
    while capacity < want:
        capacity <<= 1
    parent, _, _ = mutex_watershed_kernel(
        u.astype(np.int64), v.astype(np.int64), order, attractive.astype(np.bool_),
        np.int64(n_nodes), np.int64(capacity), np.int64(want))
    return parent


def test_canonical_ignores_which_member_became_the_representative():
    """Guards the comparison itself, using roots from a real disagreement that turned out not to
    be one."""
    reference_roots = [0, 1, 2, 3, 4, 5, 4, 7, 8, 5, 10]
    kernel_roots = [0, 1, 2, 3, 6, 5, 6, 7, 8, 5, 10]   # same clusters, different reps
    assert np.array_equal(canonical(reference_roots), canonical(kernel_roots))


def test_canonical_still_detects_a_different_partition():
    assert not np.array_equal(canonical([0, 0, 1, 1]), canonical([0, 1, 0, 1]))


@pytest.mark.parametrize("seed", range(12))
def test_kernel_matches_reference_on_random_graphs(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(4, 40))
    m = int(rng.integers(n, 6 * n))
    u = rng.integers(0, n, size=m).astype(np.int64)
    v = rng.integers(0, n, size=m).astype(np.int64)
    keep = u != v
    u, v = u[keep], v[keep]
    if u.size == 0:
        pytest.skip("degenerate draw: no edges after removing self-loops")
    priority = rng.random(u.size).astype(np.float32)
    attractive = rng.random(u.size) < 0.6
    reference = mutex_watershed_reference(u, v, priority, attractive, n)
    parent = run_kernel(u, v, priority, attractive, n)
    assert np.array_equal(canonical(reference), canonical(parent))
    # Numbered by first node, the kernel's labels are the reference's own array.
    labels, count = compact_roots(parent)
    assert count == int(reference.max()) and np.array_equal(labels, reference)


def test_a_repulsive_edge_blocks_a_later_attractive_one():
    """The algorithm's defining behaviour, stated directly rather than via a random draw."""
    u = np.array([0, 0], dtype=np.int64)
    v = np.array([1, 1], dtype=np.int64)
    priority = np.array([0.9, 0.5], dtype=np.float32)   # repulsive first, so it wins
    attractive = np.array([False, True])
    parent = run_kernel(u, v, priority, attractive, 2)
    assert canonical(parent).tolist() == [0, 1], "the mutex should have prevented the merge"


def test_an_attractive_edge_merges_when_nothing_forbids_it():
    u = np.array([0], dtype=np.int64)
    v = np.array([1], dtype=np.int64)
    parent = run_kernel(u, v, np.array([0.9], dtype=np.float32), np.array([True]), 2)
    assert canonical(parent).tolist() == [0, 0]


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("repulsive_share", [1.0, 0.5])
def test_a_table_that_starts_far_too_small_grows_and_keeps_the_partition(seed, repulsive_share):
    """Capacity is grown, not assumed, and growing must not change a single decision.

    Starting at 3 slots and 2 pool entries forces dozens of growths, each of which rehashes the
    pair table and drops its stale pairs. A lost live pair would silently let through a merge a
    mutex should have blocked -- a plausible partition, not an error -- so the result is checked
    against the reference, and the all-repulsive draws maximise pair insertions.
    """
    rng = np.random.default_rng(seed)
    n, m = 200, 2000
    u = rng.integers(0, n, size=m).astype(np.int64)
    v = rng.integers(0, n, size=m).astype(np.int64)
    keep = u != v
    u, v = u[keep], v[keep]
    priority = rng.random(u.size).astype(np.float32)
    attractive = rng.random(u.size) >= repulsive_share
    order = np.argsort(-priority, kind="stable").astype(np.int64)
    expected = canonical(mutex_watershed_reference(u, v, priority, attractive, n))
    parent, pairs, _ = mutex_watershed_kernel(
        u, v, order, attractive, np.int64(n), np.int64(3), np.int64(2))
    assert np.array_equal(expected, canonical(parent))
    assert pairs > 3, "the table must actually have been outgrown"


def test_growth_resumes_exactly_where_the_kernel_stopped():
    """`process_edges` stops before the edge it has no room for, reports the headroom, and the run
    continues from that edge once the state has grown."""
    from postprocess.mws_kernel import make_state, process_edges, run_edges

    u = np.array([0, 2, 0], dtype=np.int64)
    v = np.array([1, 3, 3], dtype=np.int64)
    attractive = np.array([False, False, False])
    state = make_state(np.int64(4), np.int64(3), np.int64(2))   # room for one pair
    done = process_edges(u, v, attractive, *state)
    assert done == 1 and state[-1][2] == 1, "the second mutex needs one more pair"
    assert state[-1][3] == 1, "nothing of the refused edge may have been applied"
    state, growths = run_edges(state, u[done:], v[done:], attractive[done:])
    assert growths >= 1 and state[-1][3] == 3 and state[-1][2] == 0


@pytest.mark.parametrize("chunk", [1, 7, 1 << 24])
def test_edges_held_as_source_and_channel_run_as_the_same_edges_in_one_call(monkeypatch, chunk):
    """`run_ordered` derives targets and kinds a chunk at a time; wherever the chunks fall, the
    kernel must end in the very state one `run_edges` call over the whole list leaves."""
    from postprocess import mws_kernel
    from postprocess.mws import offset_steps, ordered_edges
    from postprocess.mws_kernel import finalize, make_state, run_edges, run_ordered

    shape = (9, 12, 14)
    rng = np.random.default_rng(4)
    aff = rng.random((6, *shape), dtype=np.float32).astype(np.float16)
    source, channel = ordered_edges(aff, 1)
    steps, nodes = offset_steps(shape), int(np.prod(shape))

    whole = make_state(np.int64(nodes), np.int64(3), np.int64(2))     # far too small: both grow
    whole, whole_growths = run_edges(whole, source, source + steps[channel], channel < 3)
    monkeypatch.setattr(mws_kernel, "ORDERED_CHUNK", chunk)
    chunked = make_state(np.int64(nodes), np.int64(3), np.int64(2))
    chunked, chunked_growths = run_ordered(chunked, source, channel, steps, 3)

    assert chunked_growths == whole_growths > 0
    assert np.array_equal(chunked[-1], whole[-1]), "pairs, pool entries and insertions"
    assert np.array_equal(finalize(chunked[0]), finalize(whole[0]))


# --- the partner pool grows without a second copy of itself ------------------------------------
#
# Copying the pool into a larger array held the old and the new one together, which set the peak
# memory of the largest volumes. It now grows as a longer view of an array with room to spare.


@pytest.mark.parametrize("repulsive_share", [1.0, 0.5])
def test_pool_growth_gives_the_same_state_whatever_room_it_keeps_spare(monkeypatch,
                                                                       repulsive_share):
    """With a reserve of 1 every growth copies, as it always did; with more, most are views. The
    kernel must not be able to tell: same roots, counters, pool entries and number of growths."""
    from postprocess import mws_kernel
    from postprocess.mws_kernel import finalize, make_state, run_edges

    rng = np.random.default_rng(21)
    n, m = 200, 2000
    u = rng.integers(0, n, size=m).astype(np.int64)
    v = rng.integers(0, n, size=m).astype(np.int64)
    keep = u != v
    u, v = u[keep], v[keep]
    priority = rng.random(u.size).astype(np.float32)
    attractive = rng.random(u.size) >= repulsive_share
    order = np.argsort(-priority, kind="stable")
    u, v, attractive = u[order], v[order], attractive[order]
    expected = canonical(mutex_watershed_reference(u, v, np.arange(u.size, 0, -1.0), attractive, n))

    runs = []
    for reserve in (1, 2, 8):
        monkeypatch.setattr(mws_kernel, "POOL_RESERVE", reserve)
        state, growths = run_edges(make_state(np.int64(n), np.int64(3), np.int64(2)), u, v,
                                   attractive)
        used = int(state[-1][1])
        runs.append((finalize(state[0]).copy(), state[-1].copy(), state[5][:used].copy(),
                     state[6][:used].copy(), state[5].shape[0], growths))
    assert runs[0][-1] > 5, "the pool must actually have been outgrown, several times"
    assert np.array_equal(canonical(runs[0][0]), expected)
    for run in runs[1:]:
        for copied, viewed in zip(runs[0], run, strict=True):
            assert np.array_equal(copied, viewed)


def test_a_pool_with_room_to_spare_grows_as_a_longer_view_of_itself(monkeypatch):
    from postprocess import mws_kernel
    from postprocess.mws_kernel import _longer

    monkeypatch.setattr(mws_kernel, "POOL_RESERVE", 8)
    pool = np.arange(4, dtype=np.int64)
    first = _longer(pool, 4, 6)                           # no room in `pool`: copied, with reserve
    assert first.shape == (6,) and first.base.shape == (48,) and first[:4].tolist() == [0, 1, 2, 3]
    first[4:] = [4, 5]
    second = _longer(first, 6, 9)                         # room to spare: nothing is copied
    assert second.shape == (9,) and second.base is first.base and np.shares_memory(second, first)
    assert second[:6].tolist() == [0, 1, 2, 3, 4, 5]
    third = _longer(second, 9, 49)                        # past the reserve: copied again
    assert third.shape == (49,) and third.base is not first.base
    assert third[:6].tolist() == [0, 1, 2, 3, 4, 5]

    monkeypatch.setattr(mws_kernel, "POOL_RESERVE", 1 << 56)      # more than any machine has
    exact = _longer(pool, 4, 6)
    assert exact.shape == (6,) and exact.base.shape == (6,) and exact[:4].tolist() == [0, 1, 2, 3]


# --- clusters are numbered in the order of their first voxel -----------------------------------
#
# `compact_roots` numbers the clusters 1, 2, ... in the order of each cluster's first voxel, 0
# outside the mask. The numbering depends on the clusters alone: whichever voxel a kernel leaves
# as a cluster's root, the labels come out the same, and they are the reference's.


def _numbered_by_first_voxel(roots, inside=None):
    """The same numbering by sorting: each cluster's first voxel, then the clusters by it."""
    roots = np.asarray(roots).reshape(-1)
    where = np.arange(roots.size) if inside is None else np.flatnonzero(inside.reshape(-1))
    labels = np.zeros(roots.size, dtype=np.int64)
    _, first, cluster = np.unique(roots[where], return_index=True, return_inverse=True)
    number = np.empty(first.size, dtype=np.int64)
    number[np.argsort(first)] = np.arange(1, first.size + 1)
    labels[where] = number[cluster]
    return labels, int(first.size)


def _clustered(seed, n, inside=None):
    """Roots as the kernel leaves them for a random graph whose edges stay inside the mask."""
    from postprocess.mws_kernel import finalize, make_state, run_edges

    rng = np.random.default_rng(seed)
    u = rng.integers(0, n, size=3 * n).astype(np.int64)
    v = rng.integers(0, n, size=3 * n).astype(np.int64)
    keep = u != v
    if inside is not None:
        keep &= inside[u] & inside[v]
    u, v = u[keep], v[keep]
    attractive = rng.random(u.size) < 0.25
    room = 4 * u.size + 64
    state, _ = run_edges(make_state(np.int64(n), np.int64(room + 1), np.int64(room)), u, v,
                         attractive)
    return finalize(state[0])


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("seed", range(5))
def test_clusters_are_numbered_in_the_order_of_their_first_voxel(seed, masked):
    n = 6 * 7 * 8
    inside = (np.random.default_rng(100 + seed).random(n) > 0.3) if masked else None
    roots = _clustered(seed, n, inside)
    expected, clusters = _numbered_by_first_voxel(roots, inside)
    labels, count = compact_roots(roots, inside)
    assert 1 < clusters < n, "the draw must hold both merged and single nodes"
    assert count == clusters and labels.dtype == np.uint32 and np.array_equal(labels, expected)
    # Each new number appears for the first time right after all the smaller ones did.
    numbers = labels[labels > 0]
    first = np.unique(numbers, return_index=True)[1]
    assert np.array_equal(first, np.sort(first)) and int(numbers.max()) == count
    shaped, _ = compact_roots(roots.reshape(6, 7, 8),
                              None if inside is None else inside.reshape(6, 7, 8))
    assert shaped.shape == (6, 7, 8) and np.array_equal(shaped.ravel(), expected)
    assert np.array_equal(roots, _clustered(seed, n, inside)), "the roots are only read"


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("seed", range(5))
def test_the_numbering_ignores_which_voxel_is_a_clusters_root(seed, masked):
    """Two kernels that agree on the clusters may leave different roots; the labels must agree."""
    n = 6 * 7 * 8
    rng = np.random.default_rng(200 + seed)
    inside = (rng.random(n) > 0.3) if masked else None
    roots = _clustered(seed, n, inside)
    # Give every cluster another of its voxels as its root: the last one instead of the kernel's.
    last = np.zeros(n, dtype=np.int64)
    last[roots] = np.arange(n)                             # the largest index written wins
    other = last[roots]
    assert np.array_equal(other[other], other) and not np.array_equal(other, roots)
    labels, count = compact_roots(roots, inside)
    again, count_again = compact_roots(other, inside)
    assert count == count_again and np.array_equal(labels, again)


def test_numbering_by_hand():
    """Clusters {0, 5}, {1, 2}, {3, 4} with roots 5, 2 and 3: numbered by root they would be
    3, 1, 1, 2, 2, 3; by first voxel they are 1, 2, 2, 3, 3, 1."""
    roots = np.array([5, 2, 2, 3, 3, 5], dtype=np.int64)
    labels, count = compact_roots(roots)
    assert count == 3 and labels.tolist() == [1, 2, 2, 3, 3, 1]
    masked, count = compact_roots(roots, np.array([False, True, True, True, True, False]))
    assert count == 2 and masked.tolist() == [0, 1, 1, 2, 2, 0]


def test_a_mask_that_hides_everything_or_nothing():
    roots = _clustered(3, 200)
    everything, count = compact_roots(roots, np.ones(200, dtype=bool))
    assert count > 0 and np.array_equal(everything, _numbered_by_first_voxel(roots)[0])
    assert np.array_equal(everything, compact_roots(roots)[0])
    single = np.arange(50, dtype=np.int64)                 # no edges at all: every node its own
    nothing, count = compact_roots(single, np.zeros(50, dtype=bool))
    assert count == 0 and not nothing.any()
    alone, count = compact_roots(single)
    assert count == 50 and alone.tolist() == list(range(1, 51))


def test_a_cluster_on_both_sides_of_the_mask_is_refused():
    """Edges with an end outside the mask are never built, so this cannot arise; if it did, a
    cluster would be half labelled, and it says so instead of going on."""
    for roots, inside in (([0, 0, 2], [True, False, True]),      # the root inside, a voxel outside
                          ([1, 1, 2], [True, False, True]),      # the root outside, a voxel inside
                          ([2, 1, 2], [False, True, True])):     # the first voxel outside
        with pytest.raises(ValueError, match="both sides of the mask"):
            compact_roots(np.array(roots, dtype=np.int64), np.array(inside))


# --- the pair table no longer needs a power-of-two capacity ------------------------------------
#
# It reduces by modulo rather than masking. The constraint was expensive at scale: the zebrafish
# doublecube needs 49.5 G slots, which a power of two rounds to 68.72 G, taking the whole run from
# 1,754 GB to 2,062 GB against a 1.945 TB node.
#
# These tests exist because the ones above cannot catch a regression here -- every one of them
# passes a power-of-two capacity, so a broken probe sequence would be invisible to them. And the
# failure mode is quiet: a probe that fails to find an existing pair drops a mutex constraint and
# lets through a merge that should have been blocked, which yields a plausible partition rather
# than an error.


@pytest.mark.parametrize("capacity", [999, 1001, 4097, 12345, 65537, 1_000_003])
def test_partition_is_independent_of_table_capacity(capacity):
    """Any capacity large enough must give the same partition as a power-of-two one."""
    rng = np.random.default_rng(7)
    n, m = 60, 400
    u = rng.integers(0, n, size=m).astype(np.int64)
    v = rng.integers(0, n, size=m).astype(np.int64)
    keep = u != v
    u, v = u[keep], v[keep]
    priority = rng.random(u.size).astype(np.float32)
    attractive = rng.random(u.size) < 0.6
    order = np.argsort(-priority, kind="stable").astype(np.int64)

    expected = canonical(mutex_watershed_reference(u, v, priority, attractive, n))
    parent, _, _ = mutex_watershed_kernel(
        u, v, order, attractive.astype(np.bool_),
        np.int64(n), np.int64(capacity), np.int64(8 * m))
    assert np.array_equal(expected, canonical(parent)), (
        f"capacity {capacity} gives a different partition"
    )


def test_a_nearly_full_odd_table_still_finds_every_pair():
    """Long probe sequences are where a wrap bug shows up, so run the table close to its limit.

    All-repulsive edges maximise insertions, and the capacity is set just above twice that, so the
    table sits near the half-full ceiling and probe runs are long.
    """
    rng = np.random.default_rng(11)
    n, m = 120, 900
    u = rng.integers(0, n, size=m).astype(np.int64)
    v = rng.integers(0, n, size=m).astype(np.int64)
    keep = u != v
    u, v = u[keep], v[keep]
    priority = rng.random(u.size).astype(np.float32)
    attractive = np.zeros(u.size, dtype=bool)          # every edge inserts a pair
    order = np.argsort(-priority, kind="stable").astype(np.int64)

    distinct = len({(min(a, b), max(a, b)) for a, b in zip(u, v, strict=True)})
    capacity = (2 * distinct + 3) | 1                  # just past half full
    expected = canonical(mutex_watershed_reference(u, v, priority, attractive, n))
    parent, pairs, _ = mutex_watershed_kernel(
        u, v, order, attractive, np.int64(n), np.int64(capacity), np.int64(8 * m))
    assert pairs == distinct, f"inserted {pairs} pairs, expected {distinct} distinct"
    assert np.array_equal(expected, canonical(parent))


def test_capacity_one_less_than_a_power_of_two_wraps_correctly():
    """The specific shape a masking implementation would get wrong."""
    rng = np.random.default_rng(13)
    n, m = 40, 260
    u = rng.integers(0, n, size=m).astype(np.int64)
    v = rng.integers(0, n, size=m).astype(np.int64)
    keep = u != v
    u, v = u[keep], v[keep]
    priority = rng.random(u.size).astype(np.float32)
    attractive = rng.random(u.size) < 0.5
    order = np.argsort(-priority, kind="stable").astype(np.int64)
    expected = canonical(mutex_watershed_reference(u, v, priority, attractive, n))
    for capacity in (2**12 - 1, 2**13 - 1, 2**14 - 1):
        parent, _, _ = mutex_watershed_kernel(
            u, v, order, attractive.astype(np.bool_),
            np.int64(n), np.int64(capacity), np.int64(8 * m))
        assert np.array_equal(expected, canonical(parent)), f"capacity {capacity} differs"
