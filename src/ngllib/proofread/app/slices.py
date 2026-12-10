"""Cross-section data for the interactive viewer, as fixed-size cached tiles.

The RL renderer fetches one exact cutout per pane, which is right for a
fixed-size observation but wrong for a person panning: every move refetches
the whole pane. Here a pane is covered by tiles keyed (layer, mip, axis,
section, tu, tv) -- Neuroglancer's chunk streaming -- so a pan fetches only
the tiles coming into view, and anything already seen is drawn at once.

Tiles are fetched on a spawned process pool (chunk decode is GIL-heavy and
would stall the render loop on threads) and live in a byte-bounded LRU.
Segmentation tiles hold SUPERVOXEL ids for graphene sources, palette-packed:
mapping them to segments is a lookup on the palette, so an edit re-tints
every tile without refetching any.

This module is imported by the fetch workers; keep its top level light.
"""

from __future__ import annotations

import math
import os
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from .. import cache

TILE = 256                        # in-plane tile edge, voxels of the tile's mip
AXES = {"xy": (0, 1, 2), "xz": (0, 2, 1), "yz": (2, 1, 0)}   # (u, v, w): screen right, screen down, normal


@dataclass(frozen=True)
class Scale:
    resolution: tuple[float, float, float]      # nm per voxel
    lo: tuple[int, int, int]                    # voxel bounds [lo, hi)
    hi: tuple[int, int, int]


def tile_shape(res, u: int, v: int) -> tuple[int, int]:
    """Voxels per tile along (u, v): TILE along the finest in-plane axis, and
    about the same nm extent along a coarser one (z is 40 nm against 8-16 nm
    in x/y, so a square-in-voxels xz tile would be 5x taller than wide)."""
    fine = min(res[u], res[v])

    def n(axis):
        k = TILE * fine / res[axis]
        return int(max(8, 2 ** round(math.log2(k))))
    return n(u), n(v)


# ---------------------------------------------------------------------------
# Worker side

_VOLS: dict = {}
LRU_BYTES = int(os.environ.get("NGL_APP_CHUNK_LRU_MB", "256")) << 20


def _volume(url: str, kind: str, mip: int):
    key = (url, kind, mip)
    vol = _VOLS.get(key)
    if vol is None:
        from cloudvolume import CloudVolume

        kw = dict(mip=mip, use_https=True, progress=False, fill_missing=True,
                  bounded=False, cache=False)
        if kind == "segmentation" and url.startswith("graphene://"):
            kw["agglomerate"] = False      # supervoxels; the edits map them
        try:
            vol = CloudVolume(url, lru_bytes=LRU_BYTES, **kw)
        except TypeError:                  # cloud-volume without lru_bytes
            vol = CloudVolume(url, **kw)
        _VOLS[key] = vol
    return vol


def _tile_path(url, kind, mip, axis, w, tu, tv, shape):
    return cache.path("tiles", f"{kind}:{url}", mip, axis, w, f"{tu}_{tv}_{shape[0]}x{shape[1]}")


def _cutout(url, kind, mip, axis, w, tu0, tv0, tu1, tv1, shape) -> np.ndarray:
    """Section `w` over tiles [tu0, tu1) x [tv0, tv1), as (rows=v, cols=u)."""
    u, v, wa = AXES[axis]
    lo = [0, 0, 0]
    hi = [0, 0, 0]
    lo[u], hi[u] = tu0 * shape[0], tu1 * shape[0]
    lo[v], hi[v] = tv0 * shape[1], tv1 * shape[1]
    lo[wa], hi[wa] = w, w + 1
    vol = _volume(url, kind, mip)
    arr = np.asarray(vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]])[..., 0]
    arr = np.squeeze(arr, axis=wa)                    # (u|v ordered by xyz)
    if u > v:
        arr = arr.T
    return np.ascontiguousarray(arr.T)                # rows = v, cols = u


def _pack(arr: np.ndarray, kind: str, path):
    """A tile's stored form, written to the disk cache when that is on."""
    if kind == "image":
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        arr = np.ascontiguousarray(arr)
        cache.save(path, a=arr)
        return arr
    pal, inv = np.unique(arr, return_inverse=True)
    idx = inv.reshape(arr.shape).astype(np.uint16 if pal.size <= 65536 else np.uint32)
    pal = pal.astype(np.uint64)
    cache.save(path, compressed=True, pal=pal, idx=idx)
    return pal, idx


def _cached(path, kind):
    got = cache.load(path)
    if got is None:
        return None
    return got["a"] if kind == "image" else (got["pal"], got["idx"])


def fetch_tile(url: str, kind: str, mip: int, axis: str, w: int, tu: int, tv: int,
               shape: tuple[int, int]):
    """One tile: uint8 (rows=v, cols=u) for an image, (palette uint64,
    index uint16|uint32) for a segmentation."""
    path = _tile_path(url, kind, mip, axis, w, tu, tv, shape)
    got = _cached(path, kind)
    if got is not None:
        return got
    return _pack(_cutout(url, kind, mip, axis, w, tu, tv, tu + 1, tv + 1, shape), kind, path)


def fetch_tiles(url: str, kind: str, mip: int, axis: str, w: int, tiles, shape: tuple[int, int]) -> list:
    """Several tiles of one section, as `fetch_tile` each, from ONE cutout of
    their bounding box: a view the viewer has never shown is one download
    (its chunks in parallel) instead of a queue of tile-sized ones."""
    tiles = [(int(tu), int(tv)) for tu, tv in tiles]
    paths = [_tile_path(url, kind, mip, axis, w, tu, tv, shape) for tu, tv in tiles]
    out = [_cached(p, kind) for p in paths]
    need = [i for i, got in enumerate(out) if got is None]
    if not need:
        return out
    tus, tvs = [tiles[i][0] for i in need], [tiles[i][1] for i in need]
    box = (max(tus) - min(tus) + 1) * (max(tvs) - min(tvs) + 1)
    # A new view is a full rectangle; a diagonal pan brings in an L (a row
    # and a column), whose bounding box would download the view again.
    rects = [need] if box <= 1.5 * len(need) else [[i for i in need if tiles[i][1] == tv] for tv in sorted(set(tvs))]
    su, sv = shape
    for rect in rects:
        tu0, tv0 = min(tiles[i][0] for i in rect), min(tiles[i][1] for i in rect)
        tu1, tv1 = max(tiles[i][0] for i in rect) + 1, max(tiles[i][1] for i in rect) + 1
        big = _cutout(url, kind, mip, axis, w, tu0, tv0, tu1, tv1, shape)
        for i in rect:
            tu, tv = tiles[i]
            part = big[(tv - tv0) * sv:(tv - tv0 + 1) * sv, (tu - tu0) * su:(tu - tu0 + 1) * su]
            out[i] = _pack(part, kind, paths[i])
    return out


def warm_worker(url_kinds) -> bool:
    """Open the volume handles (info fetches, auth) before the first view."""
    for url, kind in url_kinds:
        try:
            _volume(url, kind, 0)
        except Exception:  # noqa: BLE001 - surfaced by the first real fetch
            pass
    return True


# ---------------------------------------------------------------------------
# Client side


def read_scales(url: str, kind: str) -> list[Scale]:
    from cloudvolume import CloudVolume

    kw = dict(use_https=True, progress=False)
    if kind == "segmentation" and url.startswith("graphene://"):
        kw["agglomerate"] = False
    info = CloudVolume(url, **kw).info
    out = []
    for s in info["scales"]:
        lo = tuple(int(c) for c in s.get("voxel_offset", (0, 0, 0)))
        out.append(Scale(tuple(float(r) for r in s["resolution"]), lo,
                         tuple(a + int(n) for a, n in zip(lo, s["size"]))))
    return out


class _Part:
    """One tile of a batched fetch, with the Future methods TileCache uses."""

    def __init__(self, batch, index: int, group: list):
        self.batch = batch            # the pool's future: a list of tiles
        self._index = index
        self._group = group           # every part of the batch
        self.dropped = False

    def done(self) -> bool:
        return self.batch.done()

    def cancelled(self) -> bool:
        return self.batch.cancelled()

    def cancel(self) -> bool:
        """Drop this tile if its download has not started (as a Future's
        cancel); the download itself is cancelled once no tile of it is wanted."""
        if self.batch.running() or self.batch.done():
            return False
        self.dropped = True
        if all(p.dropped for p in self._group):
            self.batch.cancel()
        return True

    def result(self):
        return self.batch.result()[self._index]


class TileCache:
    """Requested tiles in flight on the pool, landed tiles in a byte LRU.

    `want(keys, owner)` is called every frame a pane is drawn with the tiles
    it needs, most important first: tiles that owner no longer wants are
    cancelled if not started (and no other pane wants them), and new ones
    submitted up to the in-flight cap, so a fast scroll through sections
    never queues a backlog of stale fetches. Ownership matters: a pane is
    redrawn only when something of its own changes, so one pane cancelling
    another's queued tiles would leave that pane waiting for tiles nobody
    is fetching. For the same reason an owner whose tiles did not fit under
    the cap is listed in `starved`, for the caller to ask again once a slot
    frees. `spare` keeps that many slots free (for fetches that can wait).

    New tiles of one section go to the pool as ONE fetch (`fetch_tiles`), and
    the cap counts fetches, not tiles: a jump to a place never shown costs a
    download per layer, where a pan still fetches only the strip coming in.
    """

    def __init__(self, pool, layers: dict[str, tuple[str, str]], *,
                 budget_bytes: int = 1 << 30, max_inflight: int = 8):
        self._pool = pool
        self._layers = layers                     # name -> (url, kind)
        self._tiles: OrderedDict = OrderedDict()
        self._futs: dict = {}
        self._owners: dict = {}                   # in-flight key -> the panes that want it
        self.starved: set = set()                 # owners with tiles left out at the cap
        self._bytes = 0
        self._budget = budget_bytes
        self._cap = max_inflight
        self.failures = 0
        self.last_error: str | None = None

    @staticmethod
    def _nbytes(data) -> int:
        if isinstance(data, tuple):
            return sum(a.nbytes for a in data)
        return data.nbytes

    def get(self, key):
        data = self._tiles.get(key)
        if data is not None:
            self._tiles.move_to_end(key)
        return data

    def has(self, key) -> bool:
        return key in self._tiles

    def pending(self) -> int:
        return len(self._futs)

    def _tasks(self) -> int:
        return len({id(getattr(f, "batch", f)) for f in self._futs.values()})

    def has_room(self) -> bool:
        return self._tasks() < self._cap

    def want(self, keys, owner=None, spare: int = 0) -> None:
        wanted = set(keys)
        self.starved.discard(owner)
        for k in [k for k in self._futs if k not in wanted]:
            owners = self._owners[k]
            owners.discard(owner)
            if not owners and self._futs[k].cancel():
                del self._futs[k], self._owners[k]
        groups: dict = {}                         # (layer, mip, axis, section, shape) -> new keys, most important first
        for key in keys:
            if key in self._tiles:
                continue
            if key in self._futs:
                self._owners[key].add(owner)
                continue
            layer, mip, axis, w, tu, tv, shape = key
            groups.setdefault((layer, mip, axis, w, shape), []).append(key)
        tasks = self._tasks()
        for (layer, mip, axis, w, shape), group in groups.items():
            if tasks >= self._cap - spare:
                self.starved.add(owner)
                break
            url, kind = self._layers[layer]
            if len(group) == 1:
                tu, tv = group[0][4], group[0][5]
                self._futs[group[0]] = self._pool.submit(fetch_tile, url, kind, mip, axis, w, tu, tv, shape)
            else:
                batch = self._pool.submit(fetch_tiles, url, kind, mip, axis, w, [(k[4], k[5]) for k in group], shape)
                parts: list = []
                parts.extend(_Part(batch, i, parts) for i in range(len(group)))
                for k, part in zip(group, parts):
                    self._futs[k] = part
            for k in group:
                self._owners[k] = {owner}
            tasks += 1

    def waitables(self) -> list:
        """The pool futures in flight (to sleep on)."""
        return list({id(b): b for b in (getattr(f, "batch", f) for f in self._futs.values())}.values())

    def poll(self) -> list:
        """Move finished fetches into the cache; the keys that landed."""
        landed = []
        for key in [k for k, f in self._futs.items() if f.done()]:
            fut = self._futs.pop(key)
            self._owners.pop(key, None)
            if fut.cancelled():
                continue
            try:
                data = fut.result()
            except Exception as e:  # noqa: BLE001 - the tile is retried when next wanted
                self.failures += 1
                self.last_error = f"{type(e).__name__}: {e}"
                continue
            self._tiles[key] = data
            self._bytes += self._nbytes(data)
            landed.append(key)
        while self._bytes > self._budget and len(self._tiles) > 1:
            _, old = self._tiles.popitem(last=False)
            self._bytes -= self._nbytes(old)
        return landed

    def clear(self) -> None:
        for f in self._futs.values():
            f.cancel()
        self._futs.clear()
        self._owners.clear()
        self.starved.clear()
        self._tiles.clear()
        self._bytes = 0
