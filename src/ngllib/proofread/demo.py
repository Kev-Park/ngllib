"""An offline dataset: a small synthetic volume, its supervoxel graph and
meshes, generated once into a local cache. It needs no network and no CAVE
token, so the viewer and its end-to-end test run anywhere (CI included).

The world: tubes ("neurites") through a 2 x 2 x 1 um block, the space between
filled with small cells, all cut into supervoxels per graph chunk. Ids use the
chunked-graph layout (layer, chunk, counter), so LocalEdits works on it as on
FlyWire. Two deliberate errors to proofread: neurites 0 and 1 share a root (a
false merge where they touch) and neurite 2 is two roots (a false split).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .geometry import ChunkGeometry

VERSION = 2
SHAPE = (512, 512, 24)                  # voxels at mip 0
RES = (4.0, 4.0, 40.0)                  # nm per voxel at mip 0
CHUNK = (128, 128, 8)                   # graph chunk, mip-0 voxels
GEOM = ChunkGeometry(CHUNK, (0, 0, 0), {1: 8, 2: 8, 10: 1}, RES)
N_TUBES = 12
FALSE_MERGE = (0, 1)                    # neurites drawn as one root
FALSE_SPLIT = 2                         # neurite drawn as two roots


def root_id(k: int) -> int:
    """The k-th root (1-based counter in the single layer-10 chunk)."""
    return GEOM.node_id(10, (0, 0, 0), k)


def cache_dir() -> Path:
    base = os.environ.get("NGLLIB_DEMO_DIR")
    return Path(base) if base else Path.home() / ".cache" / "ngllib" / f"demo-v{VERSION}"


def _url(path: Path) -> str:
    return "precomputed://file://" + path.resolve().as_posix()


def ensure(path: Path | None = None) -> dict:
    """Generate the dataset if it is not there yet; its spec fields."""
    path = Path(path) if path else cache_dir()
    if not (path / "done").exists():
        _generate(path)
    return {"em": _url(path / "em"), "seg": _url(path / "seg"), "mesh": None,
            "graph_tables": str(path / "graph.npz")}


# ---------------------------------------------------------------------- generation

def _tubes(rng):
    """(polyline nm (n, 3), radius nm) per neurite."""
    ext = np.asarray(SHAPE) * np.asarray(RES)
    out = []
    for k in range(N_TUBES):
        a = rng.uniform(0.05, 0.95, 3) * ext
        b = rng.uniform(0.05, 0.95, 3) * ext
        a[k % 2] = 0.0 if k % 4 < 2 else ext[k % 2]           # enter through a face
        b[k % 2] = ext[k % 2] - a[k % 2]
        if k == FALSE_MERGE[1]:                                  # touches neurite 0 mid-way
            a = out[FALSE_MERGE[0]][0][len(out[FALSE_MERGE[0]][0]) // 2].copy()
        mid = (a + b) / 2 + rng.normal(0, 250, 3) * np.asarray([1, 1, 0.3])
        t = np.linspace(0, 1, 120)[:, None]
        pts = (1 - t) ** 2 * a + 2 * (1 - t) * t * mid + t ** 2 * b
        out.append((pts, float(rng.uniform(70, 150))))
    return out


def _labels(rng) -> np.ndarray:
    """Cell label per voxel: 1..N_TUBES neurites, larger numbers small cells."""
    X, Y, Z = SHAPE
    lab = np.zeros(SHAPE, dtype=np.int32)
    # Small cells: 3D Voronoi of random seeds (anisotropic distance in nm).
    seeds = rng.uniform(0, 1, (100, 3)) * np.asarray(SHAPE) * np.asarray(RES)
    xs = (np.arange(X) + 0.5) * RES[0]
    ys = (np.arange(Y) + 0.5) * RES[1]
    for z in range(Z):
        zc = (z + 0.5) * RES[2]
        best = np.full((X, Y), np.inf, dtype=np.float32)
        arg = np.zeros((X, Y), dtype=np.int32)
        for i, s in enumerate(seeds):
            d = ((xs[:, None] - s[0]) ** 2 + (ys[None, :] - s[1]) ** 2 + (zc - s[2]) ** 2).astype(np.float32)
            m = d < best
            best[m] = d[m]
            arg[m] = i
        lab[:, :, z] = N_TUBES + 1 + arg
    # Neurites stamped over them as discs along their centre lines.
    for k, (pts, r) in enumerate(_tubes(rng)):
        dense = np.concatenate([np.linspace(p, q, 8, endpoint=False) for p, q in zip(pts[:-1], pts[1:])])
        for c in dense:
            z0, z1 = int((c[2] - r) // RES[2]), int((c[2] + r) // RES[2]) + 1
            for z in range(max(z0, 0), min(z1, Z)):
                dz = (z + 0.5) * RES[2] - c[2]
                rr = r * r - dz * dz
                if rr <= 0:
                    continue
                rx = np.sqrt(rr) / RES[0]
                cx, cy = c[0] / RES[0], c[1] / RES[1]
                x0, x1 = max(int(cx - rx), 0), min(int(cx + rx) + 2, X)
                y0, y1 = max(int(cy - rx), 0), min(int(cy + rx) + 2, Y)
                if x0 >= x1 or y0 >= y1:
                    continue
                gx = (np.arange(x0, x1) + 0.5 - cx)[:, None]
                gy = (np.arange(y0, y1) + 0.5 - cy)[None, :]
                lab[x0:x1, y0:y1, z][gx * gx + gy * gy <= rx * rx] = k + 1
    return lab


def _supervoxels(lab: np.ndarray, rng):
    """(sv id volume uint64, sv table: ids, cell label of each)."""
    X, Y, Z = SHAPE
    # Cut cells per graph chunk and on a jittered 48-voxel grid within it.
    gx = (np.arange(X) // CHUNK[0]).astype(np.int64)
    gy = (np.arange(Y) // CHUNK[1]).astype(np.int64)
    gz = (np.arange(Z) // CHUNK[2]).astype(np.int64)
    sx = ((np.arange(X) + rng.integers(0, 48)) // 48).astype(np.int64)
    sy = ((np.arange(Y) + rng.integers(0, 48)) // 48).astype(np.int64)
    sz = (np.arange(Z) // 4).astype(np.int64)
    # key = cell * 1e7 + chunk (< 100) * 1e5 + sub-cell (< 1e5)
    key = (lab.astype(np.int64) * 10_000_000
           + (gx[:, None, None] * 16 + gy[None, :, None] * 4 + gz[None, None, :]) * 100_000
           + sx[:, None, None] * 400 + sy[None, :, None] * 20 + sz[None, None, :])
    uniq, inv = np.unique(key, return_inverse=True)
    inv = inv.reshape(SHAPE)
    cell = (uniq // 10_000_000).astype(np.int32)
    chunk_flat = (uniq // 100_000) % 100
    chunks = np.stack([chunk_flat // 16, (chunk_flat // 4) % 4, chunk_flat % 4], axis=1)
    ids = np.zeros(len(uniq), dtype=np.uint64)
    counters: dict[tuple, int] = {}
    for i, c in enumerate(map(tuple, chunks)):
        counters[c] = counters.get(c, 0) + 1
        ids[i] = GEOM.node_id(1, c, counters[c])
    return ids[inv], ids, cell, chunks


def _graph(sv_vol, ids, cell, chunks, lab):
    """Roots and level-2 nodes per supervoxel, and the supervoxel edges."""
    # Root per cell, with the two planted errors.
    cells = np.unique(cell)
    root_of_cell = {}
    k = 0
    for c in cells:
        if c == FALSE_MERGE[1] + 1:
            continue
        k += 1
        root_of_cell[int(c)] = root_id(k)
    root_of_cell[FALSE_MERGE[1] + 1] = root_of_cell[FALSE_MERGE[0] + 1]
    split_root = root_id(k + 1)
    root = np.asarray([root_of_cell[int(c)] for c in cell], dtype=np.uint64)
    # The false split: half of neurite FALSE_SPLIT's chunks go to a second root.
    sel = np.nonzero(cell == FALSE_SPLIT + 1)[0]
    if sel.size:
        ck = chunks[sel, 0] * 100 + chunks[sel, 1] * 10 + chunks[sel, 2]
        u = np.unique(ck)
        if len(u) > 1:
            root[sel[np.isin(ck, u[len(u) // 2:])]] = split_root
    # Level-2: one node per (root, chunk).
    l2 = np.zeros(len(ids), dtype=np.uint64)
    counters: dict[tuple, int] = {}
    seen: dict[tuple, int] = {}
    for i in range(len(ids)):
        c = tuple(int(v) for v in chunks[i])
        key = (int(root[i]), c)
        if key not in seen:
            counters[c] = counters.get(c, 0) + 1
            seen[key] = GEOM.node_id(2, c, counters[c])
        l2[i] = seen[key]
    # Edges: face-adjacent supervoxels of the same root.
    pairs = []
    for axis in range(3):
        a = np.moveaxis(sv_vol, axis, 0)
        u, v = a[:-1].ravel(), a[1:].ravel()
        m = u != v
        pairs.append(np.stack([u[m], v[m]], axis=1))
    e = np.unique(np.sort(np.concatenate(pairs), axis=1), axis=0)
    order = np.argsort(ids)
    ri = order[np.searchsorted(ids[order], e[:, 0])]
    rj = order[np.searchsorted(ids[order], e[:, 1])]
    same = root[ri] == root[rj]
    return root, l2, e[same]


def _em(lab: np.ndarray, rng) -> np.ndarray:
    """Membrane-like image: dark cell boundaries, textured interiors."""
    bound = np.zeros(SHAPE, dtype=bool)
    for axis in (0, 1):
        d = np.diff(lab, axis=axis) != 0
        sl = [slice(None)] * 3
        sl[axis] = slice(1, None)
        bound[tuple(sl)] |= d
        sl[axis] = slice(None, -1)
        bound[tuple(sl)] |= d
    tone = rng.uniform(150, 205, lab.max() + 1).astype(np.float32)
    img = tone[lab] - 110 * bound + rng.normal(0, 12, SHAPE).astype(np.float32)
    for axis in (0, 1):                       # soften: two box passes in-plane
        for _ in range(2):
            img = (np.roll(img, 1, axis) + img + np.roll(img, -1, axis)) / 3
    return np.clip(img, 0, 255).astype(np.uint8)


def _write(url: str, data_mips, layer_type: str, dtype: str, mesh: bool = False) -> None:
    from cloudvolume import CloudVolume

    info = CloudVolume.create_new_info(
        num_channels=1, layer_type=layer_type, data_type=dtype, encoding="raw",
        resolution=list(RES), voxel_offset=[0, 0, 0], chunk_size=[64, 64, 8],
        volume_size=list(SHAPE))
    if mesh:
        info["mesh"] = "mesh"
    vol = CloudVolume(url, info=info, progress=False)
    for _ in data_mips[1:]:
        vol.add_scale((2, 2, 1), chunk_size=[64, 64, 8])
    vol.commit_info()
    for mip, arr in enumerate(data_mips):
        CloudVolume(url, mip=mip, progress=False, compress="gzip")[:, :, :] = arr[..., None]


def _surface(mask: np.ndarray, res) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (nm) and triangles of a voxel mask's exposed faces."""
    m = np.pad(mask, 1)
    quads = []
    corners = {0: ((0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)),
               1: ((0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 0, 0)),
               2: ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))}
    for axis in range(3):
        for side in (0, 1):
            nb = np.roll(m, -1 if side else 1, axis)
            face = m & ~nb
            v = np.argwhere(face) - 1                      # voxel coords
            if side:
                v[:, axis] += 1
            cs = np.asarray(corners[axis])
            q = v[:, None, :] + cs[None]
            if side:
                q = q[:, ::-1]                             # outward winding
            quads.append(q)
    q = np.concatenate(quads).reshape(-1, 3)
    verts, inv = np.unique(q, axis=0, return_inverse=True)
    inv = inv.reshape(-1, 4)
    faces = np.concatenate([inv[:, [0, 1, 2]], inv[:, [0, 2, 3]]]).astype(np.uint32)
    return (verts * np.asarray(res)).astype(np.float32), faces


def _write_meshes(seg_dir: Path, sv1: np.ndarray, root_of_sv: dict, res1) -> None:
    """Multi-resolution Draco meshes (one level, one fragment) per root, from
    the mip-1 labels. The legacy format's `{id}:0` names are not valid file
    names on Windows."""
    import DracoPy
    from cloudvolume.datasource.precomputed.mesh.multilod import MultiLevelPrecomputedMeshManifest

    bits = 16
    q = 2 ** bits - 1
    extent = np.asarray(SHAPE, dtype=np.float64) * np.asarray(RES)      # nm; model space = nm
    mdir = seg_dir / "mesh"
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "info").write_text(json.dumps({
        "@type": "neuroglancer_multilod_draco", "vertex_quantization_bits": bits,
        "transform": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0], "lod_scale_multiplier": 1.0}))
    flat = sv1.ravel()
    uniq, inv = np.unique(flat, return_inverse=True)
    roots = np.asarray([root_of_sv.get(int(s), 0) for s in uniq], dtype=np.uint64)[inv].reshape(sv1.shape)
    for r in np.unique(roots):
        if r == 0:
            continue
        v, f = _surface(roots == r, res1)
        stored = np.clip(np.round(v / extent * q), 0, q)
        frag = DracoPy.encode(stored.astype(np.float32), f.astype(np.uint32), quantization_bits=bits,
                              quantization_range=float(q), quantization_origin=[0.0, 0.0, 0.0])
        manifest = MultiLevelPrecomputedMeshManifest(
            segment_id=int(r), chunk_shape=extent, grid_origin=np.zeros(3), num_lods=1,
            lod_scales=np.ones(1), vertex_offsets=np.zeros((1, 3)), num_fragments_per_lod=[1],
            fragment_positions=[np.zeros((1, 3))], fragment_offsets=[len(frag)])
        (mdir / f"{int(r)}.index").write_bytes(manifest.to_binary())
        (mdir / str(int(r))).write_bytes(frag)


def _generate(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    lab = _labels(rng)
    sv_vol, ids, cell, chunks = _supervoxels(lab, rng)
    root, l2, edges = _graph(sv_vol, ids, cell, chunks, lab)
    em0 = _em(lab, rng)
    em1 = em0.reshape(SHAPE[0] // 2, 2, SHAPE[1] // 2, 2, SHAPE[2]).mean(axis=(1, 3)).astype(np.uint8)
    sv1 = sv_vol[::2, ::2, :]
    _write(_url(path / "em"), [em0, em1], "image", "uint8")
    _write(_url(path / "seg"), [sv_vol, sv1], "segmentation", "uint64", mesh=True)
    _write_meshes(path / "seg", sv1, dict(zip(ids.tolist(), root.tolist())), (RES[0] * 2, RES[1] * 2, RES[2]))
    np.savez(path / "graph.npz", ids=ids, l2=l2, root=root, edges=edges)
    centre = [SHAPE[0] / 2, SHAPE[1] / 2, SHAPE[2] / 2]
    (path / "start.json").write_text(json.dumps({"position": centre}))
    (path / "done").write_text(str(VERSION))


# ---------------------------------------------------------------------- the graph

@dataclass
class DemoGraph:
    """The chunkedgraph reads LocalEdits makes, answered from the tables."""
    ids: np.ndarray
    l2: np.ndarray
    root: np.ndarray
    edges: np.ndarray

    @classmethod
    def load(cls, path: str) -> "DemoGraph":
        z = np.load(path)
        order = np.argsort(z["ids"])
        return cls(z["ids"][order], z["l2"][order], z["root"][order], z["edges"])

    def _rows(self, svids) -> tuple[np.ndarray, np.ndarray]:
        s = np.asarray(svids, dtype=np.uint64).ravel()
        i = np.clip(np.searchsorted(self.ids, s), 0, len(self.ids) - 1)
        return i, self.ids[i] == s

    def roots(self, svids, timestamp=None, stop_layer=None) -> np.ndarray:
        i, ok = self._rows(svids)
        table = self.l2 if stop_layer == 2 else self.root
        return np.where(ok, table[i], np.uint64(0)).astype(np.uint64)

    def _in(self, svs: np.ndarray, bounds) -> np.ndarray:
        if bounds is None:
            return np.ones(len(svs), dtype=bool)
        start = GEOM.chunk(svs) * np.asarray(GEOM.chunk_size)
        b = np.asarray(bounds)
        return np.all((start >= b[:, 0]) & (start < b[:, 1]), axis=1)

    def leaves(self, node, bounds=None) -> np.ndarray:
        node = np.uint64(int(node))
        sel = self.ids[(self.root == node) | (self.l2 == node)]
        return sel[self._in(sel, bounds)] if len(sel) else sel

    def _edges_of(self, root) -> np.ndarray:
        r = self.roots(self.edges[:, 0])
        return self.edges[r == np.uint64(int(root))]

    def l2_edges(self, root) -> np.ndarray:
        e = self._edges_of(root)
        a, b = self.roots(e[:, 0], stop_layer=2), self.roots(e[:, 1], stop_layer=2)
        m = a != b
        out = np.unique(np.sort(np.stack([a[m], b[m]], axis=1), axis=1), axis=0)
        return out.astype(np.uint64).reshape(-1, 2)

    def atomic_edges(self, root, bounds) -> np.ndarray:
        e = self._edges_of(root)
        if len(e) == 0:
            return e.reshape(-1, 2)
        keep = self._in(e[:, 0], bounds) & self._in(e[:, 1], bounds)
        return e[keep].reshape(-1, 2)
