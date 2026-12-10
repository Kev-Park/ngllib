"""A chunked graph whose immutable reads are kept in the disk cache.

`LocalEdits` reads the graph through five calls. Four are immutable:

    l2_edges(root)  leaves(root, bounds)  subgraph / atomic_edges(root, bounds)

A root id names one fixed version of a segment, so these never change and
are stored per call. The fifth, `roots(svids, timestamp, stop_layer)`, maps
supervoxels to their root or level-2 parent AT A TIME: it is stored only
when the table is frozen (a released snapshot) or a timestamp is given, in
files of supervoxels grouped by their high bits (their chunk), since no two
calls ask for the same set.

With the cache warm, a sandboxed merge or split of a place seen before -- by
any process sharing the directory -- makes no request at all. Everything else
(writes, split_preview, ...) passes straight through.
"""

from __future__ import annotations

import hashlib
import logging
import time

import numpy as np

from . import cache

logger = logging.getLogger(__name__)
SLOW_S = 5.0
BUCKET_SHIFT = 24        # supervoxels sharing these high bits share a file (a chunk, or a few)


class CachedGraph:
    def __init__(self, graph, source: str, *, frozen: bool = False):
        self._graph = graph
        self._source = source
        self._frozen = frozen

    def __getattr__(self, name):
        attr = getattr(self._graph, name)           # AttributeError when the server lacks it
        if name in ("l2_edges", "leaves", "atomic_edges", "subgraph"):
            return lambda node, bounds=None: self._node_read(name, attr, node, bounds)
        return attr

    def _timed(self, what: str, fn, *args, **kwargs):
        t0 = time.monotonic()
        out = fn(*args, **kwargs)
        if time.monotonic() - t0 > SLOW_S:
            logger.warning("slow graph read: %s took %.1f s", what, time.monotonic() - t0)
        return out

    def _node_read(self, name: str, fn, node, bounds):
        key = f"{int(node)}_{name}"
        if bounds is not None:
            key += "_" + hashlib.sha1(np.asarray(bounds, dtype=np.int64).tobytes()).hexdigest()[:16]
        path = cache.path("graph", self._source, f"{int(node) % 1000:03d}", key)
        got = cache.load(path)
        if got is not None:
            if name == "subgraph":
                return got["edges"], (got["aff"] if "aff" in got else None)
            return got["a"]
        out = self._timed(f"{name}({int(node)})", fn, node) if bounds is None \
            else self._timed(f"{name}({int(node)}, bounds)", fn, node, bounds)
        if name == "subgraph":
            edges, aff = out
            arrays = {"edges": np.asarray(edges, dtype=np.uint64)}
            if aff is not None:
                arrays["aff"] = np.asarray(aff)
            cache.save(path, **arrays)
        else:
            cache.save(path, a=np.asarray(out, dtype=np.uint64))
        return out

    def roots(self, svids, *, timestamp: float | None = None, stop_layer: int | None = None) -> np.ndarray:
        sv = np.asarray(svids, dtype=np.uint64).reshape(-1)
        if not (self._frozen or timestamp is not None) or cache.root() is None or not sv.size:
            return self._timed(f"roots({sv.size})", self._graph.roots, sv, timestamp=timestamp, stop_layer=stop_layer)
        out = np.zeros(sv.size, dtype=np.uint64)
        known = np.zeros(sv.size, dtype=bool)
        buckets = sv >> np.uint64(BUCKET_SHIFT)
        files = {}
        for b in np.unique(buckets).tolist():
            path = cache.path("roots", f"{self._source}@{timestamp}/{stop_layer}", f"{b % 1000:03d}", b)
            got = cache.load(path)
            files[b] = (path, got)
            if got is None or not got["sv"].size:
                continue
            mine = np.nonzero(buckets == np.uint64(b))[0]
            at = np.searchsorted(got["sv"], sv[mine])
            at[at == got["sv"].size] = 0
            hit = got["sv"][at] == sv[mine]
            out[mine[hit]] = got["val"][at[hit]]
            known[mine[hit]] = True
        miss = np.nonzero(~known)[0]
        if miss.size:
            ask = np.unique(sv[miss])
            val = self._timed(f"roots({ask.size}, stop_layer={stop_layer})", self._graph.roots, ask,
                              timestamp=timestamp, stop_layer=stop_layer)
            val = np.asarray(val, dtype=np.uint64)
            out[miss] = val[np.searchsorted(ask, sv[miss])]
            ask_b = ask >> np.uint64(BUCKET_SHIFT)
            for b in np.unique(ask_b).tolist():
                path, got = files[b]
                m = ask_b == np.uint64(b)
                s, v = ask[m], val[m]
                if got is not None and got["sv"].size:       # merge; a racing writer costs entries, never correctness
                    s = np.concatenate([got["sv"], s])
                    v = np.concatenate([got["val"], v])
                    s, first = np.unique(s, return_index=True)
                    v = v[first]
                cache.save(path, sv=s, val=v)
        return out
