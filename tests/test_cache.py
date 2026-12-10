"""The optional disk cache: graph reads and split-piece mesh fragments."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from ngllib.proofread import cache
from ngllib.proofread.cached_graph import BUCKET_SHIFT, CachedGraph


class CountingGraph:
    def __init__(self):
        self.calls = []

    def roots(self, svids, *, timestamp=None, stop_layer=None):
        self.calls.append(("roots", len(svids)))
        return np.asarray(svids, dtype=np.uint64) + np.uint64(1000 if stop_layer is None else 2000)

    def l2_edges(self, root):
        self.calls.append(("l2_edges", int(root)))
        return np.asarray([[root, root + 1]], dtype=np.uint64)

    def leaves(self, root, bounds=None):
        self.calls.append(("leaves", int(root), bounds is not None))
        return np.asarray([root + (5 if bounds is None else 7)], dtype=np.uint64)

    def subgraph(self, root, bounds):
        self.calls.append(("subgraph", int(root)))
        return np.asarray([[1, 2]], dtype=np.uint64), None

    def split_preview(self, sources, sinks):
        return "preview"


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("NGL_APP_CACHE_DIR", str(tmp_path))
    return tmp_path


def test_node_reads_are_asked_once_across_instances(cache_dir):
    g = CountingGraph()
    box = np.asarray([[0, 8], [0, 8], [0, 2]])
    for _ in range(2):                                   # the second wrapper is another process
        c = CachedGraph(g, "graphene://x")
        assert c.l2_edges(7).tolist() == [[7, 8]]
        assert c.leaves(7).tolist() == [12] and c.leaves(7, box).tolist() == [14]
        edges, aff = c.subgraph(7, box)
        assert edges.tolist() == [[1, 2]] and aff is None
    assert sorted(g.calls) == [("l2_edges", 7), ("leaves", 7, False), ("leaves", 7, True), ("subgraph", 7)]
    assert c.split_preview([], []) == "preview"          # everything else passes through
    assert not hasattr(c, "atomic_edges")                # as the wrapped graph


def test_roots_are_cached_only_where_they_cannot_change(cache_dir):
    g = CountingGraph()
    live = CachedGraph(g, "graphene://x")
    live.roots([1, 2])
    live.roots([1, 2])
    assert g.calls == [("roots", 2), ("roots", 2)]       # latest roots of a live table: never cached
    g.calls.clear()
    far = (5 << BUCKET_SHIFT) + 3                         # another file
    for c in (CachedGraph(g, "graphene://x", frozen=True), CachedGraph(g, "graphene://x", frozen=True)):
        assert c.roots([2, 1, far, 2]).tolist() == [1002, 1001, far + 1000, 1002]
    assert g.calls == [("roots", 3)]
    assert c.roots([1, 9]).tolist() == [1001, 1009] and g.calls[-1] == ("roots", 1)   # only the new one
    assert c.roots([1, 9, 2]).tolist() == [1001, 1009, 1002] and len(g.calls) == 2
    assert c.roots([1], stop_layer=2).tolist() == [2001]                               # its own key
    assert live.roots([1], timestamp=5.0).tolist() == [1001] and live.roots([1], timestamp=5.0).tolist() == [1001]
    assert g.calls[-1] == ("roots", 1) and len(g.calls) == 4


def test_split_pieces_are_drawn_from_one_bundle_per_root(cache_dir, monkeypatch):
    tri = np.asarray([[0, 1, 2]], dtype="i4")

    def frag(k):
        return (np.asarray([[k, 0, 0], [k, 1, 0], [k, 0, 1]], dtype="f4"), tri)

    class Store:
        asked = []

        def get_each(self, ids):
            Store.asked.append(sorted(int(i) for i in ids))
            return {int(i): frag(int(i)) for i in ids if int(i) != 13}     # node 13 has no fragment

    monkeypatch.setattr(cache, "_fragment_store", lambda source: Store())
    source = SimpleNamespace(dataset=SimpleNamespace(seg_url="graphene://x", mesh_url=None))
    bundles = [(500, [11, 12, 13, 14])]
    v, vn, f = cache.cached_mesh_parts(source, [], [11, 14], 0, bundles)
    assert v[:, 0].tolist() == [11, 11, 11, 14, 14, 14] and f.tolist() == [[0, 1, 2], [3, 4, 5]] and vn.shape == v.shape
    v, _, _ = cache.cached_mesh_parts(source, [], [12, 13], 0, bundles)    # the other piece: no fetch
    assert v[:, 0].tolist() == [12, 12, 12] and Store.asked == [[11, 12, 13, 14]]
