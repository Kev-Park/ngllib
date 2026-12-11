"""Edits applied locally over a read-only chunkedgraph: merge, split, undo, redo.

A segment the sandbox creates is a graph whose nodes are whole base roots,
level-2 nodes, or supervoxels. A split expands the segment's roots into their
level-2 graphs and refines only the chunks the split points fall in down to
supervoxels, so connectivity after a cut is exact at a small fraction of the
supervoxel graph. Sandbox ids start at SYNTHETIC_BASE, which no chunkedgraph
issues (real roots are below 2**60).

The cut is a minimum cut over the refined supervoxel graph. Public tables give
no affinities (and refuse split_preview), so it is UNWEIGHTED there and can
differ from the server's affinity-weighted cut; when the graph allows
split_preview the server's own partition is used instead.

Everything read from the graph is immutable at the base timestamp, so it is
cached, and `prefetch_*` fetch it in the background before an edit needs it:
the supervoxels around the view, a selected segment's level-2 graph, and the
supervoxel detail of the chunk a first edit click lands in.
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

from .chunkedgraph import EditError, EditResult, Point
from .geometry import ChunkGeometry

logger = logging.getLogger(__name__)

SYNTHETIC_BASE = 1 << 63
Node = tuple[str, int]                      # ("root" | "l2" | "sv", id)


def _edge(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a <= b else (b, a)


@dataclass(frozen=True)
class _Segment:
    nodes: frozenset[Node]
    l2_edges: frozenset[tuple[int, int]] = frozenset()
    sv_edges: frozenset[tuple[int, int]] = frozenset()   # refined regions + merge edges
    base_roots: frozenset[int] = frozenset()


@dataclass
class _Op:
    kind: str
    removed: dict[int, _Segment]
    added: dict[int, _Segment]
    implicit: set[int] = field(default_factory=set)       # removed ids that were unedited base roots


class LocalEdits:
    can_edit = True     # sandboxed edits are allowed at any base timestamp

    def __init__(self, graph, geometry: ChunkGeometry, *, timestamp: float | None = None,
                 refine_pad: int = 0, server_cut: bool = True, prefetch_workers: int = 4):
        self.graph = graph
        self.geom = geometry
        self.refine_pad = int(refine_pad)
        self.server_cut = server_cut
        self.version = 0
        self._lock = threading.RLock()
        # Two pools so an edit never queues behind prefetches: `_bg` runs
        # prefetches, `_fg` the parallel fetches an edit itself waits on.
        self._bg = ThreadPoolExecutor(max(1, prefetch_workers), thread_name_prefix="proofread-bg")
        self._fg = ThreadPoolExecutor(8, thread_name_prefix="proofread-fg")
        self._inflight: dict = {}
        self._prefetched: set = set()
        self.timestamp = timestamp
        self._clear_reads()
        self._clear_edits()
        self._next = SYNTHETIC_BASE

    def _clear_reads(self) -> None:
        self._base: dict[int, int] = {0: 0}
        self._l2: dict[int, int] = {}
        self._l2_root: dict[int, int] = {}
        self._l2_graphs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._chunk_detail: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        self._l2_svs: dict[int, set[int]] = {}
        self._affinity: dict[tuple[int, int], float] = {}
        self._prefetched = set()

    def _clear_edits(self) -> None:
        self._segments: dict[int, _Segment] = {}
        self._owner: dict[Node, int] = {}
        self._touched: dict[int, int] = {}        # base root -> edited segments holding it
        self._undo: list[_Op] = []
        self._redo: list[_Op] = []

    def reset(self, max_cached: int | None = None) -> None:
        """Drop every edit. The lookup caches stay (the base graph is fixed),
        unless they hold more than `max_cached` entries: they only ever grow,
        by a neuron's whole level-2 graph for each segment touched, and an
        agent resets thousands of times in one process."""
        with self._lock:
            self._clear_edits()
            if max_cached is not None and self.cached_entries() > max_cached:
                self._clear_reads()
            self.version += 1

    def cached_entries(self) -> int:
        """Entries held by the read caches (supervoxel and level-2 maps, graphs)."""
        return (len(self._base) + len(self._l2) + len(self._l2_root) + len(self._affinity)
                + sum(len(a) + len(b) for a, b in self._l2_graphs.values())
                + sum(len(a) + len(b) for a, b in self._chunk_detail.values()))

    def set_timestamp(self, timestamp: float | None) -> None:
        """View (and edit) the segmentation as of `timestamp` (None = latest).
        Edits made against another time are dropped with the caches."""
        with self._lock:
            if timestamp == self.timestamp:
                return
            self.timestamp = timestamp
            self._clear_reads()
            self._clear_edits()
            self.version += 1

    # ------------------------------------------------------------------ lookups

    def _lookup(self, cache: dict[int, int], svids, **kw) -> np.ndarray:
        sv = np.asarray(svids, dtype=np.uint64).reshape(-1)
        missing = [int(s) for s in np.unique(sv) if s and int(s) not in cache]
        if missing:
            got = self.graph.roots(np.asarray(missing, dtype=np.uint64),
                                   timestamp=self.timestamp, **kw)
            with self._lock:
                cache.update(zip(missing, (int(r) for r in got)))
        return np.fromiter((cache.get(int(s), 0) for s in sv), dtype=np.uint64, count=sv.size)

    def base_roots(self, svids) -> np.ndarray:
        return self._lookup(self._base, svids)

    def _l2_of(self, svids) -> np.ndarray:
        return self._lookup(self._l2, svids, stop_layer=2)

    def is_local(self, segment_id: int) -> bool:
        return int(segment_id) >= SYNTHETIC_BASE

    def resolvable(self, svids) -> bool:
        """Whether `resolve(svids)` would answer from cache, with no request."""
        with self._lock:
            base, l2, touched, owner = self._base, self._l2, self._touched, self._owner
            for s in np.asarray(svids, dtype=np.uint64).reshape(-1):
                s = int(s)
                if not s:
                    continue
                r = base.get(s)
                if r is None or (r in touched and ("root", r) not in owner and s not in l2):
                    return False
        return True

    def prefetch_parents(self, svids, roots) -> None:
        """Level-2 parents of the supervoxels of `roots` among `svids` -- what
        re-labelling the view needs after a split of one of those roots."""
        sv = np.asarray(svids, dtype=np.uint64).reshape(-1)
        roots = {int(r) for r in roots}

        def run():
            base = self.base_roots(sv)
            mine = sv[np.isin(base, np.fromiter(roots, dtype=np.uint64))]
            if mine.size:
                self._l2_of(mine)
        self._bg.submit(run)

    def resolve_async(self, svids):
        """`resolve` on the edit pool (never queued behind prefetches)."""
        return self._fg.submit(self.resolve, svids)

    def resolve(self, svids) -> np.ndarray:
        """Current segment of each supervoxel (0 stays 0).

        Thread-safe against concurrent edits: graph lookups happen outside the
        lock, then the whole mapping is read in ONE locked section, so it never
        mixes ownership from before and after an edit (a background mapping
        racing an undo once saw a supervoxel with no owner). If an edit in
        between made new lookups necessary, it fetches them and maps again.
        """
        sv = np.asarray(svids, dtype=np.uint64).reshape(-1)
        base = self.base_roots(sv)
        for _ in range(4):
            with self._lock:
                out, need = self._map_locked(sv, base)
            if need is None:
                return out
            self._l2_of(need)
        raise RuntimeError("supervoxel mapping kept changing under concurrent edits")

    def _map_locked(self, sv: np.ndarray, base: np.ndarray):
        """(segments, None), or (None, supervoxels needing a level-2 lookup).
        Caller holds the lock."""
        out = base.copy()
        if not self._touched:
            return out, None
        hit = np.isin(out, np.fromiter(self._touched, dtype=np.uint64))
        if not hit.any():
            return out, None
        need = []
        for i in np.nonzero(hit)[0]:
            s, r = int(sv[i]), int(out[i])
            # A root held whole (merged, never split) owns all its supervoxels.
            seg = self._owner.get(("root", r)) or self._owner.get(("sv", s))
            if seg is None:
                p = self._l2.get(s)
                if p is None:
                    need.append(s)
                    continue
                seg = self._owner.get(("l2", p))
            if seg is None:
                raise RuntimeError(f"supervoxel {s} of edited root {r} has no owner")
            out[i] = seg
        if need:
            return None, np.asarray(need, dtype=np.uint64)
        return out, None

    def segment_base_roots(self, segment_id: int) -> frozenset[int]:
        """The base roots a segment draws supervoxels from."""
        return self._segment(segment_id).base_roots

    def _segment(self, segment_id: int) -> _Segment:
        sid = int(segment_id)
        if sid in self._segments:
            return self._segments[sid]
        return _Segment(frozenset({("root", sid)}), base_roots=frozenset({sid}))

    def mesh_parts(self, segment_id: int) -> dict[str, list[int]]:
        """What this segment's mesh is assembled from: whole base roots, and
        level-2 nodes (each has its own mesh fragment). A level-2 node a cut
        ran through goes to the piece holding most of its supervoxels."""
        seg = self._segments.get(int(segment_id))
        if seg is None:
            # A synthetic id no longer held (undone, or from another sandbox)
            # has nothing to draw and must not be asked of the mesh server.
            return {"roots": [] if self.is_local(segment_id) else [int(segment_id)], "l2": []}
        roots = sorted(i for k, i in seg.nodes if k == "root")
        l2 = {i for k, i in seg.nodes if k == "l2"}
        with self._lock:
            parents: dict[int, int] = {}
            for k, s in seg.nodes:
                if k == "sv" and s in self._l2:
                    parents[self._l2[s]] = parents.get(self._l2[s], 0) + 1
            for p, mine in parents.items():
                counts: dict[int, int] = {}
                for s in self._l2_svs.get(p, ()):
                    o = self._owner.get(("sv", s))
                    if o is not None:
                        counts[o] = counts.get(o, 0) + 1
                best = max(counts.items(), key=lambda kv: (kv[1], -kv[0]))[0] if counts else None
                if best == int(segment_id):
                    l2.add(p)
        return {"roots": roots, "l2": sorted(l2)}

    def has_splits(self) -> bool:
        """Whether any segment is held at a finer grain than whole base roots
        (a split, or a merge after one): only then does the segment of a
        voxel depend on its supervoxel and not just on its base root."""
        with self._lock:
            return any(k != "root" for seg in self._segments.values() for k, _ in seg.nodes)

    def map_roots(self, roots) -> np.ndarray:
        """Current segment of each BASE ROOT -- for callers that already know
        the base root of what they draw (a static export of a frozen graph).
        Exact while `has_splits()` is False; needs no request."""
        out = np.asarray(roots, dtype=np.uint64).reshape(-1).copy()
        with self._lock:
            if self._touched:
                hit = np.isin(out, np.fromiter(self._touched, dtype=np.uint64))
                for i in np.nonzero(hit)[0]:
                    seg = self._owner.get(("root", int(out[i])))
                    if seg is not None:
                        out[i] = seg
        return out

    def fragment_bundles(self, segment_id: int) -> list[tuple[int, list[int]]]:
        """(base root, every level-2 node of it) for the roots this segment
        holds level-2 nodes of -- how a mesh cache groups their fragments.
        Only roots whose level-2 graph is already loaded (a split loads it)."""
        seg = self._segments.get(int(segment_id))
        if seg is None or not any(k != "root" for k, _ in seg.nodes):
            return []
        with self._lock:
            return [(int(r), [int(x) for x in self._l2_graphs[r][0]])
                    for r in sorted(seg.base_roots) if r in self._l2_graphs]

    # ------------------------------------------------------------------ prefetch

    def _shared(self, key, fn, *args):
        """fn(*args), run once however many threads ask at the same time: a
        caller arriving while another (often a prefetch) is fetching the same
        thing waits for that result instead of fetching it again."""
        with self._lock:
            fut = self._inflight.get(key)
            owner = fut is None
            if owner:
                fut = self._inflight[key] = Future()
        if owner:
            try:
                fut.set_result(fn(*args))
            except BaseException as e:  # noqa: BLE001 - delivered to every waiter
                fut.set_exception(e)
            finally:
                with self._lock:
                    self._inflight.pop(key, None)
        return fut.result()

    def _background(self, key, fn, *args) -> None:
        with self._lock:
            if key in self._prefetched:
                return
            self._prefetched.add(key)

        def run():
            try:
                fn(*args)
            except Exception as e:  # noqa: BLE001 - a failed prefetch just costs the cold path
                logger.warning("proofread prefetch %s failed: %s", key[0], e)
                with self._lock:
                    self._prefetched.discard(key)
        self._bg.submit(run)

    def prefetch_supervoxels(self, svids) -> None:
        sv = np.unique(np.asarray(svids, dtype=np.uint64))
        with self._lock:
            sv = np.asarray([s for s in sv if s and int(s) not in self._base], dtype=np.uint64)
        if sv.size:
            self._bg.submit(self._lookup, self._base, sv)

    def prefetch_view(self, segment_id: int, lo_nm, hi_nm, max_chunks: int = 16) -> None:
        """Supervoxel detail of every chunk of the segment inside a box (the
        view): an edit tool is on, so its next click is most likely there."""
        lo_nm, hi_nm = np.asarray(lo_nm, float), np.asarray(hi_nm, float)
        key = ("view", int(segment_id), *np.round(lo_nm / 1000).astype(int), *np.round(hi_nm / 1000).astype(int))

        def run():
            if not self._exists(segment_id):       # retired by an undo since it was queued
                return
            seg = self._segment(segment_id)
            l2 = [i for k, i in seg.nodes if k == "l2"]
            for _, r in (n for n in seg.nodes if n[0] == "root"):
                l2.extend(int(x) for x in self._l2_graph(r)[0])
            if not l2:
                return
            ch = self.geom.chunk(np.asarray(l2, dtype=np.uint64))
            res = np.asarray(self.geom.resolution_nm)
            size = np.asarray(self.geom.chunk_size)
            start = (np.asarray(self.geom.voxel_offset) + ch * size) * res
            stop = start + size * res
            inside = np.all((start <= hi_nm) & (stop >= lo_nm), axis=1)
            jobs = sorted({(self._l2_root[int(x)], tuple(int(v) for v in c))
                           for x, c in zip(np.asarray(l2)[inside], ch[inside])})[:max_chunks]
            for job in jobs:
                self._bg.submit(self._quiet_detail, *job)
        self._background(key, run)

    def _quiet_detail(self, root, chunk) -> None:
        try:
            self._detail(root, chunk)
        except Exception as e:  # noqa: BLE001 - prefetch only
            logger.warning("proofread chunk prefetch failed: %s", e)

    def _exists(self, segment_id: int) -> bool:
        """A sandbox id is only a segment while its edit is applied (an undo
        retires it); every other id is a server root."""
        return not self.is_local(segment_id) or int(segment_id) in self._segments

    def prefetch_segment(self, segment_id: int) -> None:
        """The level-2 graphs a split of this segment will expand."""
        if not self._exists(segment_id):
            return
        for _, r in (n for n in self._segment(segment_id).nodes if n[0] == "root"):
            self._background(("l2graph", r), self._l2_graph, r)

    def prefetch_point(self, sv: int) -> None:
        """Supervoxel detail of the chunk an edit click landed in."""
        def fetch():
            root = int(self.base_roots([sv])[0])
            chunk = tuple(int(c) for c in self.geom.chunk(self._l2_of([sv]))[0])
            self._l2_graph(root)
            self._detail(root, chunk)
        self._background(("point", int(sv)), fetch)

    # ------------------------------------------------------------------ bookkeeping

    def _new_id(self) -> int:
        self._next += 1
        return self._next

    def _remove(self, sid: int) -> None:
        seg = self._segments.pop(sid, None)
        if seg is None:
            return
        for n in seg.nodes:
            if self._owner.get(n) == sid:
                del self._owner[n]
        for r in seg.base_roots:
            self._touched[r] -= 1
            if not self._touched[r]:
                del self._touched[r]

    def _add(self, sid: int, seg: _Segment) -> None:
        self._segments[sid] = seg
        for n in seg.nodes:
            self._owner[n] = sid
        for r in seg.base_roots:
            self._touched[r] = self._touched.get(r, 0) + 1

    def _swap(self, removed: dict[int, _Segment], added: dict[int, _Segment],
              implicit: set[int]) -> None:
        with self._lock:
            for sid in removed:
                self._remove(sid)
            for sid, seg in added.items():
                if sid not in implicit:
                    self._add(sid, seg)
            self.version += 1

    def _apply(self, kind: str, removed: dict[int, _Segment], added: dict[int, _Segment],
               t0: float) -> EditResult:
        op = _Op(kind, removed, added, {sid for sid in removed if sid not in self._segments})
        self._swap(removed, added, set())
        self._undo.append(op)
        self._redo.clear()
        return EditResult(kind, tuple(removed), tuple(added), len(self._undo),
                          time.monotonic() - t0)

    def undo(self) -> EditResult:
        if not self._undo:
            raise EditError("Nothing to undo")
        t0 = time.monotonic()
        op = self._undo.pop()
        self._swap(op.added, op.removed, op.implicit)
        self._redo.append(op)
        return EditResult("undo", tuple(op.added), tuple(op.removed), None, time.monotonic() - t0)

    def redo(self) -> EditResult:
        if not self._redo:
            raise EditError("Nothing to redo")
        t0 = time.monotonic()
        op = self._redo.pop()
        self._swap(op.removed, op.added, set())
        self._undo.append(op)
        return EditResult("redo", tuple(op.removed), tuple(op.added), None, time.monotonic() - t0)

    # ------------------------------------------------------------------ merge

    def merge(self, a: Point, b: Point) -> EditResult:
        t0 = time.monotonic()
        sva, svb = int(a[0]), int(b[0])
        ra, rb = (int(r) for r in self.resolve([sva, svb]))
        if not ra or not rb:
            raise EditError("The selected point is not associated with any segment")
        if ra == rb:
            raise EditError("Requested merge contains at least 1 self-loop.")
        A, B = self._segment(ra), self._segment(rb)
        merged = _Segment(A.nodes | B.nodes, A.l2_edges | B.l2_edges,
                          A.sv_edges | B.sv_edges | {_edge(sva, svb)},
                          A.base_roots | B.base_roots)
        return self._apply("merge", {ra: A, rb: B}, {self._new_id(): merged}, t0)

    # ------------------------------------------------------------------ split

    def split(self, sources: Sequence[Point], sinks: Sequence[Point]) -> EditResult:
        t0 = time.monotonic()
        src = [int(p[0]) for p in sources]
        snk = [int(p[0]) for p in sinks]
        if not src or not snk:
            raise EditError("A split needs at least one source and one sink")
        if set(src) & set(snk):
            raise EditError("A supervoxel cannot be both a source and a sink")
        roots = {int(r) for r in self.resolve(src + snk)}
        if len(roots) != 1 or 0 in roots:
            raise EditError("All split points must be on the same segment")
        sid = roots.pop()
        original = self._segment(sid)
        seg = self._refine_connected(self._expand_roots(original), src, snk)
        cut = self._cut(seg, sources, sinks)
        comps = self._components(seg, cut)
        side = dict(zip(src + snk, self._component_of(seg, comps, src + snk)))
        if {side[s] for s in src} & {side[s] for s in snk}:
            raise EditError("Split could not separate the sources from the sinks")
        added = {self._new_id(): c for c in comps.values()}
        return self._apply("split", {sid: original}, added, t0)

    def split_preview(self, sources: Sequence[Point], sinks: Sequence[Point]):
        """(sides, illegal): the pieces a split would make, without making it.
        `sides(svids)` maps supervoxels to 1 (the sources' piece), 2 (the
        sinks' piece) or 0 (neither, or not resolvable from cache); `illegal`
        means the cut could not separate the points."""
        src = [int(p[0]) for p in sources]
        snk = [int(p[0]) for p in sinks]
        if not src or not snk:
            raise EditError("A split needs at least one source and one sink")
        roots = {int(r) for r in self.resolve(src + snk)}
        if len(roots) != 1 or 0 in roots:
            raise EditError("All split points must be on the same segment")
        seg = self._refine_connected(self._expand_roots(self._segment(roots.pop())), src, snk)
        comps = self._components(seg, self._cut(seg, sources, sinks))
        labs = self._component_of(seg, comps, src + snk)
        src_labs, snk_labs = set(labs[:len(src)]), set(labs[len(src):])
        side_of: dict[Node, int] = {}
        for lab in snk_labs:
            side_of.update((n, 2) for n in comps[lab].nodes)
        for lab in src_labs:
            side_of.update((n, 1) for n in comps[lab].nodes)
        l2, base = self._l2, self._base

        def sides(svids) -> np.ndarray:
            out = np.zeros(len(svids), dtype=np.uint8)
            for i, s in enumerate(int(v) for v in svids):
                k = side_of.get(("sv", s))
                if k is None and s in l2:
                    k = side_of.get(("l2", l2[s]))
                if k is None and s in base:
                    k = side_of.get(("root", base[s]))
                out[i] = k or 0
            return out
        return sides, bool(src_labs & snk_labs)

    def _expand_roots(self, seg: _Segment) -> _Segment:
        """Replace every whole-root node by that root's level-2 graph."""
        nodes, l2_edges = set(seg.nodes), set(seg.l2_edges)
        roots = [r for k, r in seg.nodes if k == "root"]
        for r, (l2, edges) in zip(roots, self._fg.map(self._l2_graph, roots)):
            nodes.discard(("root", r))
            nodes.update(("l2", int(x)) for x in l2)
            l2_edges.update(_edge(int(a), int(b)) for a, b in edges)
        return _Segment(frozenset(nodes), frozenset(l2_edges), seg.sv_edges, seg.base_roots)

    def _l2_graph(self, root: int) -> tuple[np.ndarray, np.ndarray]:
        hit = self._l2_graphs.get(root)
        if hit is not None:
            return hit
        return self._shared(("l2graph", root, self.timestamp), self._fetch_l2_graph, root)

    def _fetch_l2_graph(self, root: int) -> tuple[np.ndarray, np.ndarray]:
        # Write into the caches this fetch STARTED with: if set_timestamp
        # replaced them meanwhile, the result belongs to the old time and must
        # land in the discarded dicts, not the new ones.
        graphs, l2_root = self._l2_graphs, self._l2_root
        hit = graphs.get(root)
        if hit is not None:
            return hit
        edges = np.asarray(self.graph.l2_edges(root), dtype=np.uint64).reshape(-1, 2)
        if edges.size:
            l2 = np.unique(edges)
        else:   # a single level-2 node has no edges; find it from a leaf
            l2 = np.unique(self._l2_of(self.graph.leaves(root)[:1]))
        with self._lock:
            graphs[root] = (l2, edges)
            l2_root.update((int(x), root) for x in l2)
        return l2, edges

    def _detail(self, root: int, chunk: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
        """(supervoxels of `root` in `chunk`, its supervoxel edges within one
        chunk of it), cached per (root, chunk) so a prefetch is reused."""
        key = (root, chunk, self.timestamp)
        hit = self._chunk_detail.get(key)
        if hit is not None:
            return hit
        return self._shared(("detail",) + key, self._fetch_detail, root, chunk, key)

    def _fetch_detail(self, root, chunk, key):
        # The caches this fetch started with (see _fetch_l2_graph).
        details, base, l2_svs, affinity = (self._chunk_detail, self._base, self._l2_svs,
                                           self._affinity)
        hit = details.get(key)
        if hit is not None:
            return hit
        c = np.asarray(chunk)
        leaves = np.asarray(self.graph.leaves(root, self.geom.bounds(c, c)), dtype=np.uint64)
        ring = self.geom.bounds(c - 1, c + 1)
        if hasattr(self.graph, "subgraph"):
            edges, aff = self.graph.subgraph(root, ring)
        else:
            edges, aff = self.graph.atomic_edges(root, ring), None
        edges = np.asarray(edges, dtype=np.uint64).reshape(-1, 2)
        if aff is not None:
            with self._lock:
                affinity.update(((_edge(int(a), int(b)), float(w)) for (a, b), w in zip(edges, aff)))
        parents = self._l2_of(leaves) if leaves.size else np.zeros(0, np.uint64)
        if edges.size:
            self._l2_of(edges.reshape(-1))
        with self._lock:
            base.update((int(s), root) for s in leaves)
            base.update((int(s), root) for s in edges.reshape(-1))
            for s, p in zip(leaves, parents):
                l2_svs.setdefault(int(p), set()).add(int(s))
            details[key] = (leaves, edges)
        return leaves, edges

    def _refine_connected(self, seg: _Segment, src: list[int], snk: list[int]) -> _Segment:
        """`_refine` with the box grown (up to 4 chunks) until the points are
        connected through its supervoxel graph: points joined only outside it
        (two cross-sections of one branch) leave the cut nothing to cut."""
        for extra in (0, 1, 2, 4):
            out = self._refine(seg, src + snk, self.refine_pad + extra)
            local = [e for e in out.sv_edges if ("sv", e[0]) in out.nodes and ("sv", e[1]) in out.nodes]
            if _connected(local, src, snk):
                return out
        raise EditError("Sources and sinks are not connected through the local graph. "
                        "Try points closer together.")

    def _refine(self, seg: _Segment, point_svs: list[int], pad: int | None = None) -> _Segment:
        """Supervoxel detail in the chunks the points fall in (plus `pad`,
        default refine_pad);
        level-2 everywhere else. Edges to the one-chunk ring around that box
        are kept at supervoxel level and mapped to their level-2 node later."""
        pc = self.geom.chunk(self._l2_of(point_svs))
        pad = self.refine_pad if pad is None else int(pad)
        lo, hi = pc.min(axis=0) - pad, pc.max(axis=0) + pad
        l2_nodes = np.asarray([i for k, i in seg.nodes if k == "l2"], dtype=np.uint64)
        if not l2_nodes.size:
            return seg
        ch = self.geom.chunk(l2_nodes)
        sel = np.all((ch >= lo) & (ch <= hi), axis=1)
        inner = {int(x) for x in l2_nodes[sel]}
        if not inner:
            return seg
        jobs = sorted({(self._l2_root[int(x)], tuple(int(v) for v in c))
                       for x, c in zip(l2_nodes[sel], ch[sel])})
        details = list(self._fg.map(lambda j: self._detail(*j), jobs))
        inner_arr = np.fromiter(inner, dtype=np.uint64)
        nodes, sv_edges = set(seg.nodes), set(seg.sv_edges)
        for leaves, edges in details:
            if leaves.size:
                keep = np.isin(self._l2_of(leaves), inner_arr)
                nodes.update(("sv", int(s)) for s in leaves[keep])
            if edges.size:
                l2e = self._l2_of(edges.reshape(-1)).reshape(-1, 2)
                any_inner = np.isin(l2e, inner_arr).any(axis=1)
                sv_edges.update(_edge(int(a), int(b)) for a, b in edges[any_inner])
        nodes.difference_update(("l2", i) for i in inner)
        l2_edges = {e for e in seg.l2_edges if e[0] not in inner and e[1] not in inner}
        return _Segment(frozenset(nodes), frozenset(l2_edges), frozenset(sv_edges), seg.base_roots)

    def _cut(self, seg: _Segment, sources: Sequence[Point], sinks: Sequence[Point]) -> set:
        """Supervoxel edges to remove: the server's partition when it will
        give one, else an unweighted minimum cut over the refined region."""
        local = [e for e in seg.sv_edges if ("sv", e[0]) in seg.nodes and ("sv", e[1]) in seg.nodes]
        if self.server_cut and hasattr(self.graph, "split_preview"):
            try:
                ccs, illegal = self.graph.split_preview(sources, sinks)
                if not illegal and len(ccs) >= 2:
                    a = {int(s) for s in ccs[0]}
                    b = {int(s) for s in ccs[1]}
                    return {e for e in local if (e[0] in a and e[1] in b) or (e[0] in b and e[1] in a)}
            except Exception:  # noqa: BLE001 - public tables refuse previews (401)
                self.server_cut = False
        # Cut over the whole segment as `_components` will see it: supervoxel
        # edges (inside the box, and those crossing into it) can be cut;
        # level-2 connections outside it cannot. Cutting only inside the box
        # left points joined around it (two cross-sections of one branch).
        # Affinity-weighted, as the server's own cut is, where the graph gave
        # affinities; an edge the server sent none for counts as 1.
        nodes, _, sv_edges, ends = self._graph(seg)
        index = {n: i for i, n in enumerate(nodes)}
        cap: dict[tuple[int, int], float] = {}
        members: dict[tuple[int, int], list] = {}
        for k, e in enumerate(sv_edges):
            a, b = index.get(ends[2 * k]), index.get(ends[2 * k + 1])
            if a is None or b is None or a == b:
                continue
            pair = (min(a, b), max(a, b))
            w = self._affinity.get(e, 1.0) if self._affinity else 1.0
            cap[pair] = cap.get(pair, 0.0) + (1.0 if np.isnan(w) else w)
            members.setdefault(pair, []).append(e)
        for a, b in seg.l2_edges:
            ia, ib = index[("l2", a)], index[("l2", b)]
            cap[(min(ia, ib), max(ia, ib))] = float("inf")
        ends_pts = self._node_of(seg, [int(p[0]) for p in sources] + [int(p[0]) for p in sinks])
        pts = [index[n] for n in ends_pts]
        cut = _min_cut(list(cap), pts[:len(sources)], pts[len(sources):], cap)
        return {e for pair in cut for e in members.get(pair, ())}

    def _node_of(self, seg: _Segment, svids: Iterable[int]) -> list[Node]:
        svids = [int(s) for s in svids]
        need = [s for s in svids if ("sv", s) not in seg.nodes]
        if need:
            self._l2_of(need)
            self.base_roots(need)
        out = []
        for s in svids:
            if ("sv", s) in seg.nodes:
                out.append(("sv", s))
            elif ("l2", self._l2[s]) in seg.nodes:
                out.append(("l2", self._l2[s]))
            else:
                out.append(("root", self._base[s]))
        return out

    def _graph(self, seg: _Segment, cut: set = frozenset()):
        """(nodes, sparse adjacency, sv edges kept, their endpoint nodes)."""
        nodes = sorted(seg.nodes)
        index = {n: i for i, n in enumerate(nodes)}
        sv_edges = [e for e in seg.sv_edges if e not in cut]
        ends = self._node_of(seg, [s for e in sv_edges for s in e])
        rows, cols = [], []
        for a, b in seg.l2_edges:
            rows.append(index[("l2", a)]); cols.append(index[("l2", b)])
        for k in range(len(sv_edges)):
            ia, ib = index.get(ends[2 * k]), index.get(ends[2 * k + 1])
            if ia is not None and ib is not None:
                rows.append(ia); cols.append(ib)
        g = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(nodes),) * 2)
        return nodes, g.tocsr(), sv_edges, ends

    def _components(self, seg: _Segment, cut: set) -> dict[int, _Segment]:
        nodes, g, sv_edges, ends = self._graph(seg, cut)
        n, labels = csgraph.connected_components(g, directed=False)
        groups: dict[int, set[Node]] = {}
        for node, lab in zip(nodes, labels):
            groups.setdefault(int(lab), set()).add(node)
        comps = {}
        for lab, members in groups.items():
            l2e = frozenset(e for e in seg.l2_edges if ("l2", e[0]) in members)
            sve = frozenset(e for k, e in enumerate(sv_edges) if ends[2 * k] in members)
            roots = frozenset(self._l2_root[i] if kind == "l2" else
                              (self._base[i] if kind == "sv" else i) for kind, i in members)
            comps[lab] = _Segment(frozenset(members), l2e, sve, roots)
        return comps

    def _component_of(self, seg: _Segment, comps: dict[int, _Segment], svids) -> list[int]:
        ends = self._node_of(seg, svids)
        return [next(lab for lab, c in comps.items() if n in c.nodes) for n in ends]

    # ------------------------------------------------------------------ find path

    def find_path(self, a: Point, b: Point) -> np.ndarray:
        """(n, 3) nm points along a shortest path through the segment between
        two of its points -- level-2 chunk centres between the two clicks, so
        as rough as FlyWire's own. Raises if they are not on one segment."""
        ends, l2 = self.find_path_nodes(a, b)
        if not l2:
            return ends
        mid = self.geom.chunk_center_nm(np.asarray(l2, dtype=np.uint64)).reshape(-1, 3)
        return np.vstack([ends[:1], mid, ends[1:]])

    def find_path_nodes(self, a: Point, b: Point) -> tuple[np.ndarray, list[int]]:
        """(the two click positions (2, 3) nm, the level-2 nodes strictly
        between them along a shortest path) -- for precision mode, which
        places each node at its mesh fragment instead of its chunk centre."""
        ra, rb = (int(r) for r in self.resolve([a[0], b[0]]))
        if not ra or ra != rb:
            raise EditError("Both path points must be on the same segment")
        ends = np.vstack([np.asarray(a[1], float), np.asarray(b[1], float)])
        la, lb = (int(x) for x in self._l2_of([a[0], b[0]]))
        if la == lb:
            return ends, []
        if ra not in self._segments:
            return ends, _array_path_nodes(*self._l2_graph(ra), la, lb)
        seg = self._expand_roots(self._segment(ra))
        nodes, g, _, _ = self._graph(seg)
        index = {n: i for i, n in enumerate(nodes)}
        ia, ib = (index[n] for n in self._node_of(seg, [int(a[0]), int(b[0])]))
        _, pred = csgraph.shortest_path(g, directed=False, unweighted=True, indices=ia,
                                        return_predecessors=True)
        if pred[ib] < 0 and ia != ib:
            raise EditError("No path between the two points")
        chain, i = [], ib
        while i >= 0:
            chain.append(i)
            i = pred[i] if i != ia else -9999
        chain.reverse()
        l2 = [nodes[i][1] if nodes[i][0] == "l2" else self._l2[nodes[i][1]] for i in chain]
        return ends, [int(x) for x in l2[1:-1]]


def _array_path_nodes(l2: np.ndarray, edges: np.ndarray, la: int, lb: int) -> list[int]:
    """The level-2 nodes strictly between la and lb on a shortest path:
    breadth-first search straight on the edge array (no per-node Python
    objects; big neurons have tens of thousands of level-2 nodes)."""
    nodes = np.unique(np.concatenate([l2, np.asarray([la, lb], dtype=np.uint64)]))
    e = np.searchsorted(nodes, edges.reshape(-1)).reshape(-1, 2)
    g = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(nodes),) * 2).tocsr()
    ia, ib = (int(np.searchsorted(nodes, np.uint64(x))) for x in (la, lb))
    _, pred = csgraph.breadth_first_order(g, ia, directed=False, return_predecessors=True)
    if pred[ib] < 0:
        raise EditError("No path between the two points")
    chain, i = [], int(pred[ib])
    while i != ia:
        chain.append(i)
        i = int(pred[i])
    return [int(x) for x in nodes[chain[::-1]]]


def _connected(edges, sources: list[int], sinks: list[int]) -> bool:
    """Whether some source reaches some sink through `edges`."""
    verts = sorted({v for e in edges for v in e} | set(sources) | set(sinks))
    idx = {v: i for i, v in enumerate(verts)}
    rows = [idx[a] for a, _ in edges]
    cols = [idx[b] for _, b in edges]
    g = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(verts),) * 2)
    _, lab = csgraph.connected_components(g, directed=False)
    return bool({lab[idx[s]] for s in sources} & {lab[idx[t]] for t in sinks})


def _min_cut(edges, sources: list[int], sinks: list[int], weights=None) -> set:
    """Minimum cut separating sources from sinks; unit capacities, or
    `weights` per edge (scaled to integers, as max-flow needs)."""
    verts = sorted({v for e in edges for v in e} | set(sources) | set(sinks))
    idx = {v: i for i, v in enumerate(verts)}
    n = len(verts)
    edges = list(edges)
    if weights is None:
        finite = {e: 1 for e in edges}
    else:
        # PyChunkedGraph marks edges that must never be cut with an infinite
        # affinity (the Sandbox sends them); NaN means "unknown" -> 1.
        raw = {}
        for e in edges:
            w = float(weights[e])
            if np.isnan(w):
                w = 1.0
            if np.isfinite(w):
                raw[e] = max(w, 0.0)
        # Integer capacities for max-flow (int32): scale so ALL finite edges
        # together stay below 2**30, whatever range a server's affinities use
        # (the Sandbox's exceed 1; a fixed x1000 overflowed, validation 1108893).
        scale = min(1000.0, 2 ** 30 / max(sum(raw.values()), 1e-12))
        finite = {e: max(1, int(w * scale)) for e, w in raw.items()}
    # Larger than every finite edge together: no minimum cut takes one.
    big = sum(finite.values()) + 1
    sources, sinks = sorted(set(sources)), sorted(set(sinks))
    cap_of = lambda e: finite.get(e, big)                      # noqa: E731
    s, t = n, n + 1
    rows, cols, caps = [], [], []
    for a, b in edges:
        c = cap_of((a, b))
        rows += [idx[a], idx[b]]; cols += [idx[b], idx[a]]; caps += [c, c]
    for v in sources:
        rows.append(s); cols.append(idx[v]); caps.append(big)
    for v in sinks:
        rows.append(idx[v]); cols.append(t); caps.append(big)
    cap = sparse.csr_matrix((np.asarray(caps, dtype=np.int32), (rows, cols)), shape=(n + 2, n + 2))
    flow = csgraph.maximum_flow(cap, s, t).flow
    residual = (cap - flow).tocsr()
    residual.data = (residual.data > 0).astype(np.int8)
    residual.eliminate_zeros()
    reach = set(csgraph.breadth_first_order(residual, s, directed=True,
                                            return_predecessors=False).tolist())
    return {e for e in edges if (idx[e[0]] in reach) != (idx[e[1]] in reach)}
