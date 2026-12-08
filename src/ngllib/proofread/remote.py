"""Edits written to a chunkedgraph server; segments resolve to its latest roots
(or to `timestamp`'s, read-only, as FlyWire's time control does)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

from .chunkedgraph import ChunkedGraph, EditError, EditResult, Point
from .geometry import ChunkGeometry


class RemoteEdits:
    def __init__(self, graph: ChunkedGraph, geometry: ChunkGeometry | None = None):
        if not graph.allow_writes:
            raise ValueError("RemoteEdits needs a ChunkedGraph built with allow_writes=True")
        self.graph = graph
        self.geom = geometry
        self.version = 0
        self.timestamp: float | None = None
        self._roots: dict[int, int] = {}
        self._done: list[int] = []
        self._undone: list[int] = []
        self._pool = ThreadPoolExecutor(2, thread_name_prefix="proofread-remote")

    @property
    def can_edit(self) -> bool:
        return self.timestamp is None

    def set_timestamp(self, timestamp: float | None) -> None:
        self.timestamp = timestamp
        self._roots.clear()
        self.version += 1

    def _lookup(self, svids) -> np.ndarray:
        sv = np.asarray(svids, dtype=np.uint64).reshape(-1)
        missing = [int(s) for s in np.unique(sv) if s and int(s) not in self._roots]
        if missing:
            got = self.graph.roots(np.asarray(missing, dtype=np.uint64), timestamp=self.timestamp)
            self._roots.update(zip(missing, (int(r) for r in got)))
        return np.fromiter((self._roots.get(int(s), 0) for s in sv), dtype=np.uint64, count=sv.size)

    def resolve(self, svids) -> np.ndarray:
        return self._lookup(svids)

    def resolvable(self, svids) -> bool:
        roots = self._roots
        return all(not s or int(s) in roots for s in np.asarray(svids, dtype=np.uint64).reshape(-1))

    def resolve_async(self, svids):
        return self._pool.submit(self._lookup, svids)

    def prefetch_supervoxels(self, svids) -> None:
        self._pool.submit(self._lookup, svids)

    def prefetch_segment(self, segment_id: int) -> None:
        pass   # server edits need no client-side graph

    def prefetch_point(self, sv: int) -> None:
        pass

    def is_local(self, segment_id: int) -> bool:
        return False

    def mesh_parts(self, segment_id: int) -> dict[str, list[int]]:
        return {"roots": [int(segment_id)], "l2": []}

    def _check(self) -> None:
        if not self.can_edit:
            raise EditError("Operation can not be performed with the segmentation at an older state.")

    def _settle(self, result: EditResult, *, forget_all: bool = False) -> EditResult:
        if forget_all:
            self._roots.clear()
        else:
            gone = set(result.removed)
            self._roots = {s: r for s, r in self._roots.items() if r not in gone}
        self.version += 1
        return result

    def merge(self, a: Point, b: Point) -> EditResult:
        self._check()
        ra, rb = (int(r) for r in self.resolve([a[0], b[0]]))
        if not ra or not rb:
            raise EditError("The selected point is not associated with any segment")
        if ra == rb:
            raise EditError("Requested merge contains at least 1 self-loop.")
        result = self.graph.merge(a, b, removed=(ra, rb))
        self._done.append(result.operation_id)
        self._undone.clear()
        return self._settle(result)

    def split(self, sources, sinks) -> EditResult:
        self._check()
        roots = {int(r) for r in self.resolve([p[0] for p in list(sources) + list(sinks)])}
        if len(roots) != 1 or 0 in roots:
            raise EditError("All split points must be on the same segment")
        result = self.graph.split(sources, sinks, removed=(roots.pop(),))
        self._done.append(result.operation_id)
        self._undone.clear()
        return self._settle(result)

    def undo(self) -> EditResult:
        self._check()
        if not self._done:
            raise EditError("Nothing to undo")
        op = self._done.pop()
        self._undone.append(op)
        return self._settle(self.graph.undo(op), forget_all=True)

    def redo(self) -> EditResult:
        self._check()
        if not self._undone:
            raise EditError("Nothing to redo")
        op = self._undone.pop()
        self._done.append(op)
        return self._settle(self.graph.redo(op), forget_all=True)

    def find_path(self, a: Point, b: Point) -> np.ndarray:
        """As LocalEdits.find_path, over the server root's level-2 graph."""
        if self.geom is None:
            raise EditError("find_path needs the graph geometry (RemoteEdits(graph, geometry))")
        ra, rb = (int(r) for r in self.resolve([a[0], b[0]]))
        if not ra or ra != rb:
            raise EditError("Both path points must be on the same segment")
        edges = np.asarray(self.graph.l2_edges(ra), dtype=np.uint64).reshape(-1, 2)
        la, lb = (int(x) for x in self.graph.roots([a[0], b[0]], timestamp=self.timestamp, stop_layer=2))
        nodes = np.unique(np.concatenate([edges.reshape(-1), np.asarray([la, lb], dtype=np.uint64)]))
        idx = {int(n): i for i, n in enumerate(nodes)}
        rows = [idx[int(x)] for x in edges[:, 0]]
        cols = [idx[int(x)] for x in edges[:, 1]]
        g = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(nodes),) * 2).tocsr()
        _, pred = csgraph.shortest_path(g, directed=False, unweighted=True, indices=idx[la],
                                        return_predecessors=True)
        chain, i = [], idx[lb]
        while i >= 0:
            chain.append(i)
            i = pred[i] if i != idx[la] else -9999
        mid = self.geom.chunk_center_nm(nodes[chain[::-1]])[1:-1]
        return np.vstack([np.asarray(a[1], float), mid.reshape(-1, 3), np.asarray(b[1], float)])
