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
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

from .chunkedgraph import EditError, EditResult, Point
from .geometry import ChunkGeometry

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
    def __init__(self, graph, geometry: ChunkGeometry, *, timestamp: float | None = None,
                 refine_pad: int = 0, server_cut: bool = True):
        self.graph = graph
        self.geom = geometry
        self.timestamp = timestamp
        self.refine_pad = int(refine_pad)
        self.server_cut = server_cut
        self.version = 0
        self._segments: dict[int, _Segment] = {}
        self._owner: dict[Node, int] = {}
        self._touched: dict[int, int] = {}        # base root -> edited segments holding it
        self._base: dict[int, int] = {0: 0}
        self._l2: dict[int, int] = {}
        self._l2_root: dict[int, int] = {}
        self._l2_graphs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._undo: list[_Op] = []
        self._redo: list[_Op] = []
        self._next = SYNTHETIC_BASE

    # ------------------------------------------------------------------ lookups

    def _lookup(self, cache: dict[int, int], svids, **kw) -> np.ndarray:
        sv = np.asarray(svids, dtype=np.uint64).reshape(-1)
        missing = [int(s) for s in np.unique(sv) if s and int(s) not in cache]
        if missing:
            got = self.graph.roots(np.asarray(missing, dtype=np.uint64),
                                   timestamp=self.timestamp, **kw)
            cache.update(zip(missing, (int(r) for r in got)))
        return np.fromiter((cache.get(int(s), 0) for s in sv), dtype=np.uint64, count=sv.size)

    def base_roots(self, svids) -> np.ndarray:
        return self._lookup(self._base, svids)

    def _l2_of(self, svids) -> np.ndarray:
        return self._lookup(self._l2, svids, stop_layer=2)

    def is_local(self, segment_id: int) -> bool:
        return int(segment_id) >= SYNTHETIC_BASE

    def resolve(self, svids) -> np.ndarray:
        """Current segment of each supervoxel (0 stays 0)."""
        sv = np.asarray(svids, dtype=np.uint64).reshape(-1)
        out = self.base_roots(sv)
        if not self._touched:
            return out
        hit = np.isin(out, np.fromiter(self._touched, dtype=np.uint64))
        if hit.any():
            idx = np.nonzero(hit)[0]
            l2 = self._l2_of(sv[idx])
            for k, i in enumerate(idx):
                s = int(sv[i])
                seg = (self._owner.get(("sv", s)) or self._owner.get(("l2", int(l2[k])))
                       or self._owner.get(("root", int(out[i]))))
                if seg is None:
                    raise RuntimeError(f"supervoxel {s} of edited root {int(out[i])} has no owner")
                out[i] = seg
        return out

    def mesh_parts(self, segment_id: int) -> list[int] | None:
        """Base roots whose meshes make up this segment, or None when it holds
        part of a root (a split piece) and so has no whole-root mesh."""
        seg = self._segments.get(int(segment_id))
        if seg is None:
            return [int(segment_id)]
        if any(kind != "root" for kind, _ in seg.nodes):
            return None
        return sorted(i for _, i in seg.nodes)

    def _segment(self, segment_id: int) -> _Segment:
        sid = int(segment_id)
        if sid in self._segments:
            return self._segments[sid]
        return _Segment(frozenset({("root", sid)}), base_roots=frozenset({sid}))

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

    def reset(self) -> None:
        """Drop every edit (lookup caches stay: the base graph is fixed)."""
        self._segments.clear()
        self._owner.clear()
        self._touched.clear()
        self._undo.clear()
        self._redo.clear()
        self.version += 1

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
        seg = self._expand_roots(original)
        seg = self._refine(seg, src + snk)
        cut = self._cut(seg, sources, sinks)
        comps = self._components(seg, cut)
        side = dict(zip(src + snk, self._component_of(seg, comps, src + snk)))
        if {side[s] for s in src} & {side[s] for s in snk}:
            raise EditError("Split could not separate the sources from the sinks")
        added = {self._new_id(): c for c in comps.values()}
        return self._apply("split", {sid: original}, added, t0)

    def _expand_roots(self, seg: _Segment) -> _Segment:
        """Replace every whole-root node by that root's level-2 graph."""
        nodes, l2_edges = set(seg.nodes), set(seg.l2_edges)
        for kind, r in seg.nodes:
            if kind != "root":
                continue
            l2, edges = self._l2_graph(r)
            nodes.discard(("root", r))
            nodes.update(("l2", int(x)) for x in l2)
            l2_edges.update(_edge(int(a), int(b)) for a, b in edges)
        return _Segment(frozenset(nodes), frozenset(l2_edges), seg.sv_edges, seg.base_roots)

    def _l2_graph(self, root: int) -> tuple[np.ndarray, np.ndarray]:
        if root not in self._l2_graphs:
            edges = np.asarray(self.graph.l2_edges(root), dtype=np.uint64).reshape(-1, 2)
            if edges.size:
                l2 = np.unique(edges)
            else:   # a single level-2 node has no edges; find it from a leaf
                l2 = np.unique(self._l2_of(self.graph.leaves(root)[:1]))
            self._l2_graphs[root] = (l2, edges)
            self._l2_root.update((int(x), root) for x in l2)
        return self._l2_graphs[root]

    def _refine(self, seg: _Segment, point_svs: list[int]) -> _Segment:
        """Supervoxel detail in the chunks the points fall in (plus refine_pad);
        level-2 everywhere else. Edges to the one-chunk ring around that box
        are kept at supervoxel level and mapped to their level-2 node later."""
        lo = self.geom.chunk(self._l2_of(point_svs)).min(axis=0) - self.refine_pad
        hi = self.geom.chunk(self._l2_of(point_svs)).max(axis=0) + self.refine_pad
        l2_nodes = np.asarray([i for k, i in seg.nodes if k == "l2"], dtype=np.uint64)
        if not l2_nodes.size:
            return seg
        ch = self.geom.chunk(l2_nodes)
        inner = {int(x) for x in l2_nodes[np.all((ch >= lo) & (ch <= hi), axis=1)]}
        if not inner:
            return seg
        roots = {self._l2_root[i] for i in inner}
        nodes, sv_edges = set(seg.nodes), set(seg.sv_edges)
        inner_box, ring_box = self.geom.bounds(lo, hi), self.geom.bounds(lo - 1, hi + 1)
        for r in roots:
            leaves = np.asarray(self.graph.leaves(r, inner_box), dtype=np.uint64)
            if leaves.size:
                self._base.update((int(s), r) for s in leaves)
                keep = np.isin(self._l2_of(leaves), np.fromiter(inner, dtype=np.uint64))
                nodes.update(("sv", int(s)) for s in leaves[keep])
            edges = np.asarray(self.graph.atomic_edges(r, ring_box), dtype=np.uint64).reshape(-1, 2)
            if edges.size:
                self._base.update((int(s), r) for s in edges.reshape(-1))
                l2e = self._l2_of(edges.reshape(-1)).reshape(-1, 2)
                any_inner = np.isin(l2e, np.fromiter(inner, dtype=np.uint64)).any(axis=1)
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
        return _min_cut(local, [int(p[0]) for p in sources], [int(p[0]) for p in sinks])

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

    def _components(self, seg: _Segment, cut: set) -> dict[int, _Segment]:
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


def _min_cut(edges, sources: list[int], sinks: list[int]) -> set:
    """Unit-capacity minimum cut separating sources from sinks."""
    verts = sorted({v for e in edges for v in e} | set(sources) | set(sinks))
    idx = {v: i for i, v in enumerate(verts)}
    n = len(verts)
    s, t, big = n, n + 1, len(edges) + 1
    rows, cols, caps = [], [], []
    for a, b in edges:
        rows += [idx[a], idx[b]]; cols += [idx[b], idx[a]]; caps += [1, 1]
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
