"""Edits written to a chunkedgraph server; segments resolve to its latest roots."""

from __future__ import annotations

import numpy as np

from .chunkedgraph import ChunkedGraph, EditError, EditResult, Point


class RemoteEdits:
    def __init__(self, graph: ChunkedGraph):
        if not graph.allow_writes:
            raise ValueError("RemoteEdits needs a ChunkedGraph built with allow_writes=True")
        self.graph = graph
        self.version = 0
        self._roots: dict[int, int] = {}
        self._done: list[int] = []
        self._undone: list[int] = []

    def resolve(self, svids) -> np.ndarray:
        sv = np.asarray(svids, dtype=np.uint64).reshape(-1)
        missing = [int(s) for s in np.unique(sv) if s and int(s) not in self._roots]
        if missing:
            got = self.graph.roots(np.asarray(missing, dtype=np.uint64))
            self._roots.update(zip(missing, (int(r) for r in got)))
        return np.fromiter((self._roots.get(int(s), 0) for s in sv), dtype=np.uint64, count=sv.size)

    def is_local(self, segment_id: int) -> bool:
        return False

    def mesh_parts(self, segment_id: int) -> list[int]:
        return [int(segment_id)]

    def _settle(self, result: EditResult, *, forget_all: bool = False) -> EditResult:
        if forget_all:
            self._roots.clear()
        else:
            gone = set(result.removed)
            self._roots = {s: r for s, r in self._roots.items() if r not in gone}
        self.version += 1
        return result

    def merge(self, a: Point, b: Point) -> EditResult:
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
        roots = {int(r) for r in self.resolve([p[0] for p in list(sources) + list(sinks)])}
        if len(roots) != 1 or 0 in roots:
            raise EditError("All split points must be on the same segment")
        result = self.graph.split(sources, sinks, removed=(roots.pop(),))
        self._done.append(result.operation_id)
        self._undone.clear()
        return self._settle(result)

    def undo(self) -> EditResult:
        if not self._done:
            raise EditError("Nothing to undo")
        op = self._done.pop()
        self._undone.append(op)
        return self._settle(self.graph.undo(op), forget_all=True)

    def redo(self) -> EditResult:
        if not self._undone:
            raise EditError("Nothing to redo")
        op = self._undone.pop()
        self._done.append(op)
        return self._settle(self.graph.redo(op), forget_all=True)
