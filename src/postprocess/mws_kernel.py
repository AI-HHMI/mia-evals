"""The mutex watershed inner loops, compiled.

Split out from `mws.py` because they are the part that must not drift from the reference:
`mutex_watershed_reference` in `mws.py` stays as the readable definition of the algorithm, and the
unit tests require what is here to return *its* labels. There is no other oracle available -- BANIS
stubs mutex watershed out with `NotImplementedError`, PyPI's `affogato` is an unrelated package,
and the real C++ affogato is CMake-only -- so agreement with the reference implementation is the
whole of the correctness story.

Two kernels over one mutex store:

  `process_edges`   every edge of any graph, in order. An attractive edge merges its two clusters
                    unless a mutex between them is stored; a repulsive edge stores one. The
                    stitch of `mws_blockwise` runs it over a graph of block clusters (and, for
                    now, so do its blocks).
  `process_volume`  a volume: its attractive edges only, in the same order. What `mws.segment()`
                    runs.

**`process_volume` is the same algorithm, asked differently.** A mutex between clusters A and B is
stored exactly when a repulsive edge that comes *earlier* in the order has one end in A and the
other in B: that edge found its ends in different clusters (they still are), so it stored a
mutex, merges hand mutexes on, and a mutex arises in no other way. A repulsive edge comes earlier
than an attractive one exactly when its priority rank is strictly lower, because equal priorities
are taken channel by channel and the attractive channels come first. So the algorithm is: walk the
attractive edges in order, and merge the two clusters of an edge of rank r unless a repulsive edge
of rank below r joins them. `scan` answers that from the volume, by walking the smaller cluster's
voxels that have a repulsive edge (its *ring*). No repulsive edge is put in a list, and no mutex is
stored for one: on liconn_mouse_hippocampus 512^3 the kernel takes 60 s where `process_edges` took
177 s, and stores 6.4 M mutexes where that stored 444 M. The price is the scans, which look at a
repulsive edge about five times where `process_edges` handled it once: with the upkeep of the
rings they cost 43 s at stride 1 on both 512^3 volumes measured, so where `process_edges` had few
mutexes to store this kernel is no faster (CREMI C 512^3: 61 s against 53 s).

**What `process_volume` stores cannot change a result.** A pair of clusters that a scan found
joined is stored as a mutex, in the same store and handed on at merges in the same way, so that
the next edge between the two is refused without a scan. A stored pair names two roots, and a root
that merges away is never a root again, so a pair is only ever found for two clusters that contain
the two it was stored for -- which the same earlier edge still joins. The result therefore rests
on three things only: the order of the attractive edges, the scan, and the union-find.

Why compile it at all, measured on a 256^3 block of liconn_mouse_hippocampus (98.5 M edges) with
every edge fed to a Python loop:

    build_edges     4.99 s    1.3%
    argsort        10.72 s    2.7%
    union-find    377.07 s   96.0%      0.26 M edges/s
    total         392.8 s = 23.4 us/voxel,  peak RSS 9.4 GB

At that rate the zebrafish doublecube (7.078 G voxels, 41.6 G edges) is 46 hours. And of the 9.4 GB
peak only 3.3 GB is arrays: the other 6.1 GB is the Python `dict[int, set[int]]` holding mutex
partners, which at full volume scale would be some 2.6 TB. So compiling the loop is not only a
speed fix, it removes the dominant memory term as well.

`mws.segment()` is the one entry point the scorer uses, and it holds the whole volume: about 90
bytes a voxel, of which 27 are the ordered attractive edges (`mws.ordered_attractive`). A region
too large for that goes through `mws_blockwise`, which changes the order in one stated respect.
The Python reference is never used for scoring.

**Capacity grows instead of being guessed.** Measured pair insertions of `process_edges` run from
0.43 per voxel on the hemibrain crop to 3.5 on the zebrafish cubes, an 8x spread that no size
chosen up front fits: sized for zebrafish, a hemibrain block reserves ten times what it uses; sized
lower, zebrafish raised "pair table too small" hours into a run. So both kernels stop *before* the
first edge they lack headroom for -- having changed nothing for that edge except path compression,
which never changes the partition -- and `run_edges` / `run_volume` grow the state (`grow_state`)
and resume at that very edge. Every decision is taken in the same order and against the same state
as in an uninterrupted run, so the partition is identical. Growing the pair table rehashes it and
drops stale pairs, those naming a cluster that has since been merged into another: lookups only
ever ask about current roots, and a cluster that stops being a root never becomes one again, so a
stale pair can never be found. The partner pool grows as a longer view of an array with room to
spare (`_longer`), so a growth never holds two pools.

Mutex storage: partners live in one flat pool with a per-root singly-linked chain, and membership is
tested against a global open-addressed hash set of packed root pairs. The two structures answer the
two different questions the loops ask -- "iterate this root's partners" when merging, and "are
these two roots forbidden" on every attractive edge -- and neither is fast at the other. Measured
decision mix of `process_edges` on that block: 57% same-root, 21% mutex added, 17% merged, 4%
blocked, so the membership test runs about 21 M times and must be O(1).
"""

from __future__ import annotations

import numba
import numpy as np
from numba import njit

#: Empty slot marker for the pair hash. Node ids are non-negative, so -1 cannot collide.
EMPTY = np.int64(-1)


@njit(cache=True, nogil=True)
def _find(parent: np.ndarray, x: np.int64) -> np.int64:
    """Union-find root with full path compression."""
    root = x
    while parent[root] != root:
        root = parent[root]
    while parent[x] != root:
        nxt = parent[x]
        parent[x] = root
        x = nxt
    return root


@njit(inline="always")
def _ordered(a: np.int64, b: np.int64) -> tuple[np.int64, np.int64]:
    """The pair with the smaller root first, so lookups are order-independent."""
    if a < b:
        return a, b
    return b, a


@njit(inline="always")
def _hash_pair(a: np.int64, b: np.int64, capacity: np.int64) -> np.int64:
    """Fibonacci-mixed hash of an ordered pair, reduced into [0, capacity).

    The pair is hashed rather than packed into a single key. `a * n_nodes + b` overflows int64 once
    n_nodes exceeds about 3 G -- at 7.08 G voxels the largest key would be ~5e19 against int64's
    9.2e18 -- so a packed key silently aliases distinct pairs at exactly the scale this is for.
    Mixing both components separately has no such ceiling.

    Reduced with `%` rather than `& (capacity - 1)` so the table need not be a power of two. That
    constraint was expensive at scale rather than cosmetic: the zebrafish doublecube needs 49.5 G
    slots, which a power of two rounds to 68.72 G, taking the pair table from 792 GB to 1,100 GB and
    the whole run from 1,754 GB to 2,062 GB against a 1.945 TB node. One division per lookup buys
    that back -- about 9 G divisions over the run, roughly 90 seconds against twelve hours.

    Callers should pass an odd capacity. Masking kept only the low bits, so it depended entirely
    on the hash being well mixed; modulo instead depends on the capacity sharing no factor with
    residual structure in the hash, and odd suffices given two odd multipliers and the xor-fold.
    """
    h = np.uint64(a) * np.uint64(11400714819323198485)
    h ^= np.uint64(b) * np.uint64(14029467366897019727)
    h ^= h >> np.uint64(29)
    return np.int64(h % np.uint64(capacity))


@njit(cache=True, nogil=True)
def _pair_find(
    key_a: np.ndarray, key_b: np.ndarray, a: np.int64, b: np.int64, capacity: np.int64
) -> np.int64:
    """Slot holding the ordered pair (a, b), or the first empty slot for inserting it.

    Both components are compared, so a hash collision costs a probe rather than a wrong answer. A
    64-bit hash alone would alias about three pairs in a 10^10-pair run, and each alias would be a
    spurious mutex silently blocking a legitimate merge.
    """
    slot = _hash_pair(a, b, capacity)
    while True:
        if key_a[slot] == EMPTY:
            return slot
        if key_a[slot] == a and key_b[slot] == b:
            return slot
        # Linear probe with an explicit wrap. Only the initial hash pays a division; the step is a
        # compare, as cheap as the mask it replaces.
        slot += 1
        if slot == capacity:
            slot = 0


@njit(cache=True, nogil=True)
def make_state(
    n_nodes: np.int64, pair_capacity: np.int64, pool_capacity: np.int64
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
           np.ndarray]:
    """Allocate the union-find and mutex structures.

    Returned as a tuple of arrays rather than a class so the state can be threaded through repeated
    `process_edges` calls: whole-volume runs feed edges in priority-ordered batches and must carry
    the partition across them, since the algorithm is defined on one global ordering.

    `counters` holds [slots_used, pool_used, headroom_needed, pair_insertions]. `slots_used` is what
    the half-full ceiling is checked against and falls back to the live pair count whenever
    `grow_state` rehashes; `pair_insertions` only ever counts up, for reporting.
    """
    parent = np.arange(n_nodes, dtype=np.int64)
    key_a = np.full(pair_capacity, EMPTY, dtype=np.int64)
    key_b = np.full(pair_capacity, EMPTY, dtype=np.int64)
    head = np.full(n_nodes, -1, dtype=np.int64)
    chain_len = np.zeros(n_nodes, dtype=np.int64)
    pool_val = np.empty(pool_capacity, dtype=np.int64)
    pool_next = np.empty(pool_capacity, dtype=np.int64)
    counters = np.zeros(4, dtype=np.int64)
    return parent, key_a, key_b, head, chain_len, pool_val, pool_next, counters


@njit(cache=True, nogil=True)
def process_edges(
    u: np.ndarray,
    v: np.ndarray,
    attractive: np.ndarray,
    parent: np.ndarray,
    key_a: np.ndarray,
    key_b: np.ndarray,
    head: np.ndarray,
    chain_len: np.ndarray,
    pool_val: np.ndarray,
    pool_next: np.ndarray,
    counters: np.ndarray,
) -> np.int64:
    """Consume edges, already in descending priority order, updating the state; how many it took.

    Edges must arrive in globally descending priority across all calls. The algorithm's result is
    defined by that order, so a batch containing an edge weaker than one in a later batch changes
    the answer -- which is why the streaming driver buckets by priority rather than by position.

    Returns early, at the first edge whose worst case would not fit -- one pair for a new mutex,
    one per entry of the smaller cluster's partner chain for a merge -- with that headroom in
    `counters[2]` and nothing of that edge applied. `run_edges` grows the state and calls again
    from that edge. A return equal to `u.shape[0]` means the whole batch was consumed.
    """
    capacity = np.int64(key_a.shape[0])
    pair_room = capacity // 2
    pool_room = np.int64(pool_val.shape[0])
    for i in range(u.shape[0]):
        ru = _find(parent, u[i])
        rv = _find(parent, v[i])
        if ru == rv:
            continue

        lo, hi = _ordered(ru, rv)
        slot = _pair_find(key_a, key_b, lo, hi, capacity)
        forbidden = key_a[slot] != EMPTY

        if attractive[i]:
            if forbidden:
                continue
            if chain_len[ru] >= chain_len[rv]:
                big = ru
                small = rv
            else:
                big = rv
                small = ru
            need = chain_len[small]
            if counters[0] + need > pair_room or counters[1] + 2 * need > pool_room:
                counters[2] = need
                return np.int64(i)
            parent[small] = big

            node = head[small]
            while node != -1:
                other = _find(parent, pool_val[node])
                nxt = pool_next[node]
                if other != big:
                    nlo, nhi = _ordered(big, other)
                    nslot = _pair_find(key_a, key_b, nlo, nhi, capacity)
                    if key_a[nslot] == EMPTY:
                        if counters[0] + 1 > key_a.shape[0] // 2:
                            raise RuntimeError("mws: pair table too small")
                        key_a[nslot] = nlo
                        key_b[nslot] = nhi
                        counters[0] += 1
                        counters[3] += 1
                        if counters[1] + 2 > pool_val.shape[0]:
                            raise RuntimeError("mws: partner pool too small")
                        pool_val[counters[1]] = other
                        pool_next[counters[1]] = head[big]
                        head[big] = counters[1]
                        chain_len[big] += 1
                        counters[1] += 1
                        pool_val[counters[1]] = big
                        pool_next[counters[1]] = head[other]
                        head[other] = counters[1]
                        chain_len[other] += 1
                        counters[1] += 1
                node = nxt
            head[small] = -1
            chain_len[small] = 0
        else:
            if not forbidden:
                if counters[0] + 1 > pair_room or counters[1] + 2 > pool_room:
                    counters[2] = 1
                    return np.int64(i)
                key_a[slot] = lo
                key_b[slot] = hi
                counters[0] += 1
                counters[3] += 1
                if counters[1] + 2 > pool_val.shape[0]:
                    raise RuntimeError("mws: partner pool too small")
                pool_val[counters[1]] = rv
                pool_next[counters[1]] = head[ru]
                head[ru] = counters[1]
                chain_len[ru] += 1
                counters[1] += 1
                pool_val[counters[1]] = ru
                pool_next[counters[1]] = head[rv]
                head[rv] = counters[1]
                chain_len[rv] += 1
                counters[1] += 1
    counters[2] = 0
    return np.int64(u.shape[0])


@njit(cache=True, nogil=True)
def _count_live(key_a: np.ndarray, key_b: np.ndarray, parent: np.ndarray) -> np.int64:
    """Pairs whose two clusters are both still roots -- the only pairs a lookup can ever find."""
    live = np.int64(0)
    for s in range(key_a.shape[0]):
        a = key_a[s]
        if a != EMPTY and parent[a] == a and parent[key_b[s]] == key_b[s]:
            live += 1
    return live


@njit(cache=True, nogil=True)
def _rehash(
    key_a: np.ndarray, key_b: np.ndarray, parent: np.ndarray, capacity: np.int64
) -> tuple[np.ndarray, np.ndarray]:
    """The live pairs of a table, reinserted into a fresh one of `capacity` slots (odd)."""
    new_a = np.full(capacity, EMPTY, dtype=np.int64)
    new_b = np.full(capacity, EMPTY, dtype=np.int64)
    for s in range(key_a.shape[0]):
        a = key_a[s]
        if a == EMPTY:
            continue
        b = key_b[s]
        if parent[a] != a or parent[b] != b:
            continue                          # stale: one side has merged away
        slot = _pair_find(new_a, new_b, a, b, capacity)
        new_a[slot] = a
        new_b[slot] = b
    return new_a, new_b


#: Room a partner pool is given when it first outgrows its array, as a multiple of the room asked
#: for: enough for five more growths of 1.5x, which then cost nothing (`_longer`).
POOL_RESERVE = 8


def _longer(pool: np.ndarray, used: int, size: int) -> np.ndarray:
    """`pool` with room for `size` entries, its first `used` entries kept.

    A longer view of the same array when that array has the room, which copies nothing: the old
    and the new pool never exist side by side. Otherwise a copy into a new array with
    `POOL_RESERVE` times the room asked for. Room not yet written to is address space only; it
    takes no memory until an entry lands there.
    """
    whole = pool.base if isinstance(pool.base, np.ndarray) else pool
    if size <= whole.shape[0]:
        return whole[:size]
    try:
        whole = np.empty(POOL_RESERVE * size, dtype=pool.dtype)
    except MemoryError:                       # no address space to spare: the room asked for only
        whole = np.empty(size, dtype=pool.dtype)
    whole[:used] = pool[:used]
    return whole[:size]


def grow_state(state: tuple, pool_growth: float = 1.5) -> tuple:
    """Make room for the headroom `process_edges` asked for in `counters[2]`; the new state.

    The pair table is rehashed whenever it is short, which also drops stale pairs, and is only
    enlarged if the live pairs plus the request would not sit at a quarter full or less: after a
    rehash the table has room to double before the next one. The partner pool is given more room
    when it is short (`_longer`); its entries are chain links addressed by index, so they keep
    their places and are never rehashed.
    """
    parent, key_a, key_b, head, chain_len, pool_val, pool_next, counters = state
    need = int(counters[2])
    capacity = int(key_a.shape[0])
    if int(counters[0]) + need > capacity // 2:
        live = int(_count_live(key_a, key_b, parent))
        target = 4 * (live + need)
        new_capacity = (capacity if target <= capacity else max(2 * capacity, target)) | 1
        key_a, key_b = _rehash(key_a, key_b, parent, np.int64(new_capacity))
        counters[0] = live
    used = int(counters[1])
    if used + 2 * need > pool_val.shape[0]:
        size = max(int(pool_val.shape[0] * pool_growth), used + 2 * need)
        pool_val, pool_next = _longer(pool_val, used, size), _longer(pool_next, used, size)
    counters[2] = 0
    return parent, key_a, key_b, head, chain_len, pool_val, pool_next, counters


def run_edges(
    state: tuple, u: np.ndarray, v: np.ndarray, attractive: np.ndarray
) -> tuple[tuple, int]:
    """Feed edges, in descending priority, through the kernel; the final state and its growths.

    The state is returned because growing it replaces arrays: callers must use the returned tuple.
    """
    total, done, growths = int(u.shape[0]), 0, 0
    while True:
        done += int(process_edges(u[done:], v[done:], attractive[done:], *state))
        if done >= total:
            return state, growths
        state = grow_state(state)
        growths += 1


#: Edges turned into the kernel's (u, v, attractive) form at a time: 16.7 M, 150 MB of buffers.
ORDERED_CHUNK = 1 << 24


@njit(cache=True, nogil=True)
def _targets(
    source: np.ndarray,
    channel: np.ndarray,
    steps: np.ndarray,
    n_attractive: np.int64,
    target: np.ndarray,
    attractive: np.ndarray,
) -> None:
    """Each edge's target voxel and kind, from its source voxel and channel."""
    for i in range(source.shape[0]):
        c = channel[i]
        target[i] = source[i] + steps[c]
        attractive[i] = c < n_attractive


def run_ordered(
    state: tuple, source: np.ndarray, channel: np.ndarray, steps: np.ndarray, n_attractive: int
) -> tuple[tuple, int]:
    """`run_edges` over edges held as (source voxel, channel), in descending priority.

    The channel gives the target (`steps`, its distance in linear index) and the kind (the first
    `n_attractive` channels attract), so both are derived a chunk at a time, never for the list.
    """
    growths = 0
    room = min(ORDERED_CHUNK, int(source.shape[0]))
    target, attractive = np.empty(room, dtype=np.int64), np.empty(room, dtype=np.bool_)
    for lo in range(0, int(source.shape[0]), ORDERED_CHUNK):
        u = source[lo: lo + ORDERED_CHUNK]
        v, kind = target[: u.shape[0]], attractive[: u.shape[0]]
        _targets(u, channel[lo: lo + ORDERED_CHUNK], steps, n_attractive, v, kind)
        state, grown = run_edges(state, u, v, kind)
        growths += grown
    return state, growths


@njit(cache=True, nogil=True)
def scan(
    parent: np.ndarray,
    ring: np.ndarray,
    start: np.int64,
    other: np.int64,
    rank: np.int64,
    codes: np.ndarray,
    rank_repulsive: np.ndarray,
    present: np.ndarray,
    steps: np.ndarray,
) -> bool:
    """Does a repulsive edge of rank below `rank` join the cluster whose ring passes through
    `start` to the cluster rooted at `other`?

    A cluster's ring holds its voxels that have a repulsive edge. `present[x]` says which ones
    voxel x has: bit k as the source of the edge along axis k, bit 3 + k as its target
    (`mws.long_range_edges`). An edge's affinity sits at its source, in channel 3 + k.
    """
    x = start
    while True:
        flags = present[x]
        for k in range(3):
            if flags & (1 << k):                          # x is the source of the edge
                if rank_repulsive[codes[3 + k, x]] < rank:
                    if _find(parent, x + steps[3 + k]) == other:
                        return True
            if flags & (8 << k):                          # x is its target
                y = x - steps[3 + k]
                if rank_repulsive[codes[3 + k, y]] < rank:
                    if _find(parent, y) == other:
                        return True
        x = ring[x]
        if x == start:
            return False


@njit(inline="always")
def _store(
    slot: np.int64,
    a: np.int64,
    b: np.int64,
    key_a: np.ndarray,
    key_b: np.ndarray,
    head: np.ndarray,
    chain_len: np.ndarray,
    pool_val: np.ndarray,
    pool_next: np.ndarray,
    counters: np.ndarray,
) -> None:
    """Store the mutex between roots `a` and `b` in `slot`, the empty slot found for the pair."""
    if a < b:
        key_a[slot] = a
        key_b[slot] = b
    else:
        key_a[slot] = b
        key_b[slot] = a
    counters[0] += 1
    counters[3] += 1
    top = counters[1]
    pool_val[top] = b
    pool_next[top] = head[a]
    head[a] = top
    chain_len[a] += 1
    pool_val[top + 1] = a
    pool_next[top + 1] = head[b]
    head[b] = top + 1
    chain_len[b] += 1
    counters[1] = top + 2


@njit(cache=True, nogil=True)
def process_volume(
    source: np.ndarray,
    channel: np.ndarray,
    first: np.int64,
    steps: np.ndarray,
    codes: np.ndarray,
    rank_attractive: np.ndarray,
    rank_repulsive: np.ndarray,
    present: np.ndarray,
    parent: np.ndarray,
    key_a: np.ndarray,
    key_b: np.ndarray,
    head: np.ndarray,
    chain_len: np.ndarray,
    pool_val: np.ndarray,
    pool_next: np.ndarray,
    counters: np.ndarray,
    size: np.ndarray,
    ring: np.ndarray,
) -> np.int64:
    """Consume a volume's attractive edges from `first` on, already in descending priority order;
    where it stopped.

    `source` and `channel` are the ordered list (`mws.ordered_attractive`), `codes[channel, voxel]`
    the affinities as integer codes, and `rank_attractive` / `rank_repulsive` a code's priority
    rank as an edge of that kind (`mws._coded`). `size[root]` counts a cluster's voxels that have
    a repulsive edge and `ring` links them; a root whose cluster has any is one of them, because a
    merge keeps the root of the longer ring.

    Returns early, as `process_edges` does, at the first edge whose worst case would not fit --
    one pair for a mutex a scan finds, one per entry of the smaller cluster's partner chain for a
    merge -- with that headroom in `counters[2]` and nothing of that edge applied. A return equal
    to `source.shape[0]` means the list was consumed.
    """
    capacity = np.int64(key_a.shape[0])
    pair_room = capacity // 2
    pool_room = np.int64(pool_val.shape[0])
    for i in range(first, source.shape[0]):
        u = source[i]
        c = channel[i]
        ru = _find(parent, u)
        rv = _find(parent, u + steps[c])
        if ru == rv:
            continue

        lo, hi = _ordered(ru, rv)
        slot = _pair_find(key_a, key_b, lo, hi, capacity)
        if key_a[slot] != EMPTY:                          # a mutex between them is stored
            continue

        if size[ru] <= size[rv]:
            small = ru
            big = rv
        else:
            small = rv
            big = ru
        # An empty ring: no repulsive edge touches the smaller cluster, so none joins the two.
        if size[small] != 0 and scan(parent, ring, small, big,
                                     np.int64(rank_attractive[codes[c, u]]), codes,
                                     rank_repulsive, present, steps):
            if counters[0] + 1 > pair_room or counters[1] + 2 > pool_room:
                counters[2] = 1
                return np.int64(i)
            _store(slot, ru, rv, key_a, key_b, head, chain_len, pool_val, pool_next, counters)
            continue

        need = chain_len[small]
        if counters[0] + need > pair_room or counters[1] + 2 * need > pool_room:
            counters[2] = need
            return np.int64(i)
        parent[small] = big
        if size[small] != 0:                              # two rings become one
            after = ring[big]
            ring[big] = ring[small]
            ring[small] = after
            size[big] += size[small]

        node = head[small]
        while node != -1:                                 # the merged cluster inherits the mutexes
            other = _find(parent, pool_val[node])
            nxt = pool_next[node]
            if other != big:
                nlo, nhi = _ordered(big, other)
                nslot = _pair_find(key_a, key_b, nlo, nhi, capacity)
                if key_a[nslot] == EMPTY:
                    _store(nslot, big, other, key_a, key_b, head, chain_len, pool_val, pool_next,
                           counters)
            node = nxt
        head[small] = -1
        chain_len[small] = 0
    counters[2] = 0
    return np.int64(source.shape[0])


def run_volume(
    state: tuple, source: np.ndarray, channel: np.ndarray, steps: np.ndarray, codes: np.ndarray,
    rank: np.ndarray, present: np.ndarray
) -> tuple[tuple, int]:
    """Feed a volume's ordered attractive edges through `process_volume`; the final state and its
    growths.

    `rank` is `rank[kind, code]` and `present` the byte per voxel that says which repulsive edges
    it has. A cluster starts as one voxel, on its ring if that voxel has a repulsive edge.
    """
    size = (present != 0).astype(np.int64)
    ring = np.arange(present.shape[0], dtype=np.int64)
    done, growths = 0, 0
    while True:
        done = int(process_volume(source, channel, np.int64(done), steps, codes, rank[0], rank[1],
                                  present, *state, size, ring))
        if done >= source.shape[0]:
            return state, growths
        state = grow_state(state)
        growths += 1


def volume_capacities(n_nodes: int) -> tuple[int, int]:
    """Starting pair-table and pool sizes for `process_volume`: room for one stored mutex per
    eight voxels.

    It stores one per 19 to 61 voxels on the four volumes measured (zebrafish doublecube, LICONN
    hippocampus, CNS crop164, hemibrain), so none of them grows. Odd, because the table reduces
    by modulo.
    """
    room = max(1024, n_nodes // 4)
    return room | 1, room


@njit(cache=True, nogil=True)
def visit_edges(
    bits: np.ndarray,
    rank: np.ndarray,
    extents: np.ndarray,
    strides: np.ndarray,
    steps: np.ndarray,
    n_attractive: np.int64,
    mask: np.ndarray,
    use_mask: bool,
    cursor: np.ndarray,
    source: np.ndarray,
    channel: np.ndarray,
    place: bool,
) -> None:
    """Count the edges on each priority rank, or with `place` write each one at its rank's cursor.

    Both passes walk the edges in `build_edges`' order, channel then source voxel, so placing is a
    stable counting sort: edges of equal priority keep that order, as the stable argsort keeps it.
    `bits` are the float16 affinities' bit patterns and `rank[kind, pattern]` that value's priority
    rank as an attractive (0) or repulsive (1) edge. Channel c has its sources in
    `[0, extents[c])` on every `strides[c]`-th voxel; with `use_mask`, both ends must be in `mask`.
    """
    size_y = bits.shape[2]
    size_z = bits.shape[3]
    for c in range(extents.shape[0]):
        table = rank[0] if c < n_attractive else rank[1]
        step = steps[c]
        stride = strides[c]
        for x in range(0, extents[c, 0], stride):
            for y in range(0, extents[c, 1], stride):
                row = (x * size_y + y) * size_z
                for z in range(0, extents[c, 2], stride):
                    voxel = row + z
                    if use_mask and not (mask[voxel] and mask[voxel + step]):
                        continue
                    r = table[bits[c, x, y, z]]
                    if place:
                        at = cursor[r]
                        source[at] = voxel
                        channel[at] = c
                        cursor[r] = at + 1
                    else:
                        cursor[r] += 1


def initial_capacities(n_nodes: int) -> tuple[int, int]:
    """Starting pair-table and pool sizes: room for one pair insertion per voxel.

    That covers the hemibrain crop (0.43 per voxel) with no growth at all, and reaches the zebrafish
    cubes' 3.5 in two or three growths. Odd, because the table reduces by modulo.
    """
    return max(1025, 2 * n_nodes) | 1, max(1024, 2 * n_nodes)


@njit(cache=True, nogil=True)
def _count_roots(roots: np.ndarray, inside: np.ndarray, masked: bool) -> np.int64:
    """How many nodes are their own root (and, with a mask, inside it)."""
    count = np.int64(0)
    for i in range(roots.shape[0]):
        if roots[i] == i and (not masked or inside[i]):
            count += 1
    return count


@njit(cache=True, nogil=True)
def _number_clusters(
    roots: np.ndarray, inside: np.ndarray, masked: bool, labels: np.ndarray
) -> np.int64:
    """Write every node's label into `labels`, which comes in all zero; how many clusters.

    The clusters take 1, 2, ... in the order of their first node: a node whose root has no
    number yet opens the next one. With a mask, a node outside it stays 0.
    """
    count = np.int64(0)
    for i in range(roots.shape[0]):
        root = roots[i]
        if masked:
            if inside[i] != inside[root]:
                raise ValueError("mws: a cluster lies on both sides of the mask")
            if not inside[i]:
                continue
        if labels[root] == 0:
            count += 1
            labels[root] = count
        labels[i] = labels[root]
    return count


def compact_roots(roots: np.ndarray, inside: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """Roots as `finalize` leaves them -> (labels 1..k in the order of each cluster's first
    voxel, k).

    The numbering depends on the clusters alone, not on which voxel the kernel left as a
    cluster's root, so two kernels that agree on the clusters agree on the labels. Numbered from
    1, never 0: mutex watershed assigns every voxel to a cluster, so there is no background, and
    a metric reading `background_id = 0` would silently drop a real cluster. Only a voxel outside
    `inside`, a mask of `roots`' shape, is 0. uint32 while k allows. Compacting also keeps later
    consumers on the metrics' counting path, which needs the id span under 2**31 -- raw root ids
    reach the voxel count. One linear pass (`_number_clusters`).
    """
    flat = roots.reshape(-1)
    masked = inside is not None
    within = (np.ascontiguousarray(inside, dtype=np.bool_).reshape(-1) if masked
              else np.zeros(1, dtype=np.bool_))
    limit = np.iinfo(np.uint32).max
    wide = flat.shape[0] >= limit and _count_roots(flat, within, masked) >= limit
    labels = np.zeros(flat.shape[0], dtype=np.int64 if wide else np.uint32)
    count = _number_clusters(flat, within, masked, labels)
    return labels.reshape(roots.shape), int(count)


@njit(cache=True, nogil=True)
def finalize(parent: np.ndarray) -> np.ndarray:
    """Resolve every node to its root, so the caller sees a flat labelling."""
    for i in range(parent.shape[0]):
        parent[i] = _find(parent, i)
    return parent


def mutex_watershed_kernel(
    u: np.ndarray,
    v: np.ndarray,
    order: np.ndarray,
    attractive: np.ndarray,
    n_nodes: np.int64,
    pair_capacity: np.int64,
    pool_capacity: np.int64,
) -> tuple[np.ndarray, np.int64, np.int64]:
    """One-shot form: all edges at once, `order` giving descending priority.

    Returns (roots per node, pair insertions, pool entries used). The capacities are starting
    sizes: the state grows when they run short. What the tests compare against the Python
    reference; `mws.segment()` does the same with the edge arrays gathered in place, to hold one
    copy of them rather than two.

    The edge arrays are gathered into priority order rather than indirected through `order` inside
    the loop. Indirection costs three random reads per edge into arrays of 10^8 elements; the
    gather is one sequential pass and the loop then reads sequentially.
    """
    state = make_state(n_nodes, pair_capacity, pool_capacity)
    state, _ = run_edges(
        state,
        np.ascontiguousarray(u[order]),
        np.ascontiguousarray(v[order]),
        np.ascontiguousarray(attractive[order]),
    )
    counters = state[-1]
    return finalize(state[0]), counters[3], counters[1]


def _numba_version() -> str:
    return numba.__version__
