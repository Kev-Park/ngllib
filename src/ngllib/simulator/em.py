"""CloudVolume access for the simulator: EM z-slice tiles, label masks, meshes.

Promoted from the parity spike harness (ngllib-agent native/render_pairs.py)
after the 2D-pane SSIM 0.898 / pixel-exact-registration result — the tile and
filter chains here are calibrated against browser captures; change them only
with a re-run of the parity harness.

Which volumes, and what a voxel measures, come from the `DatasetSpec` parsed
out of the start URL (`ngllib.dataset`) -- the same URL Chrome navigates to --
so repointing it can no longer leave the simulator on a different dataset.
"""

from __future__ import annotations

import multiprocessing
import os
from dataclasses import dataclass

import numpy as np
from PIL import Image

from ..dataset import DatasetSpec


@dataclass(frozen=True)
class Source:
    """Where a fetch worker reads from: the dataset plus an optional LOCAL-disk
    CloudVolume cache dir (None = no disk cache, the default; see EMTiles).
    Hashable, so workers key their per-source handles on it."""

    dataset: DatasetSpec
    cache_dir: str | None = None

    @property
    def voxel_nm(self) -> np.ndarray:
        return np.asarray(self.dataset.voxel_nm, dtype=np.float64)

    @property
    def canonical_nm(self) -> float:
        """NG's canonical voxel: the finest display dimension (4 nm here).
        crossSectionScale and projectionScale are in these units."""
        return float(min(self.dataset.voxel_nm))

    @classmethod
    def calibrated(cls, cache_dir: str | None = None) -> "Source":
        """The dataset the parity constants were fitted on (pane2d) -- what the
        calibration probes read."""
        from .pane2d import CALIBRATED_DATASET

        return cls(CALIBRATED_DATASET, cache_dir)


class EMTiles:
    """z-slice tiles around a position from the public FlyWire EM volume.

    Real data starts at mip1 (8x8x40nm; mip0 is a placeholder). The mip is
    chosen per request so the tile stays <= max_px, mirroring NG's use of
    coarse mips for the 3D section plane.
    """

    RES_XY = [8, 16, 32, 64, 128]  # nm, mips 1..5

    # In-RAM chunk LRU per volume handle. Chrome keeps the episode's chunk
    # working set hot in memory; without this every revisit pays disk-cache
    # decode (or worse, network), and the synchronous step blocks on it.
    LRU_BYTES = 256 << 20  # per volume handle; envs each hold a few handles

    @classmethod
    def lru_bytes(cls) -> int:
        """Per-handle chunk budget, sizable per node via NGL_NATIVE_CHUNK_LRU_MB.

        The bound is per HANDLE and an EMTiles opens up to ~10 (one per EM mip
        touched, one per seg scale); a runner carries one EMTiles per fetch
        worker plus one for picking. So the node total is
        handles x processes x this -- 64 runners x 2 envs x FW=2 reached
        ~108 GB per GPU step within an hour (2026-09-12) and was cgroup-killed
        with no traceback, while production 32x1 FW=1 runs a third of the
        processes and never gets there. Size it as
        host_RAM_MB / (processes_on_node x 10).
        """
        mb = os.environ.get("NGL_NATIVE_CHUNK_LRU_MB")
        return (int(mb) << 20) if mb else cls.LRU_BYTES

    def __init__(self, source: Source):
        from cloudvolume import CloudVolume

        self.source = source
        self.dataset = source.dataset
        self._vols: dict = {}
        self._CloudVolume = CloudVolume
        # Disk cache DEFAULT OFF (2026-08-28): on bucket NFS the cache's
        # write-through metadata ops taxed every cold fetch 4-30x (measured:
        # EM tile 3-7s cached vs 0.8-1.4s uncached; mesh 10-40s vs 0.7s).
        # The in-RAM chunk LRU covers repeats; pass a LOCAL-disk dir only.
        self._cache = source.cache_dir or False

    def _open(self, url: str, **kw):
        base = dict(use_https=True, cache=self._cache, progress=False,
                    fill_missing=True, bounded=False)
        try:
            return self._CloudVolume(url, lru_bytes=self.lru_bytes(),
                                     **base, **kw)
        except TypeError:  # older cloud-volume without lru_bytes
            return self._CloudVolume(url, **base, **kw)

    def _vol(self, mip: int):
        if mip not in self._vols:
            self._vols[mip] = self._open(self.dataset.em_url, mip=mip)
        return self._vols[mip]

    def _seg_vol(self, target_res_nm: float):
        """Seg volume at the coarsest mip still at/below target_res_nm per
        px — fetching labels at native resolution over-fetches ~64x in area
        for typical pane extents."""
        if "seg_scales" not in self._vols:
            try:
                base = self._open(self.dataset.seg_url, agglomerate=False)
                self._vols["seg_scales"] = [
                    s["resolution"][0] for s in base.info["scales"]]
                self._vols[("seg", 0)] = base
            except Exception:
                self._vols["seg_scales"] = None
        scales = self._vols["seg_scales"]
        if scales is None:
            return None
        mip = 0
        for i, r in enumerate(scales):
            if r <= target_res_nm:
                mip = i
            else:
                break
        if ("seg", mip) not in self._vols:
            self._vols[("seg", mip)] = self._open(
                self.dataset.seg_url, agglomerate=False, mip=mip)
        return self._vols[("seg", mip)]

    def _label_cutout(self, pos_nm, extent_x_nm, extent_y_nm, out_px):
        """Raw segmentation ids on the z-slice covering the pane, or None if
        the static label chunks are unreadable. Shared by the per-segment
        masks and the show-all id tile."""
        vol = self._seg_vol(extent_x_nm / out_px[0])
        if vol is None:
            return None
        res = vol.resolution  # nm per voxel
        cx = int(pos_nm[0] / res[0]); cy = int(pos_nm[1] / res[1])
        z = int(pos_nm[2] / res[2])
        hx = int(extent_x_nm / res[0] / 2); hy = int(extent_y_nm / res[1] / 2)
        if hx < 1 or hy < 1:
            return None
        cut = vol[cx - hx:cx + hx, cy - hy:cy + hy, z:z + 1]
        return np.asarray(cut)[:, :, 0, 0].T

    def label_ids(self, pos_nm, extent_x_nm, extent_y_nm, out_px=(450, 433)):
        """Segmentation ids per output pixel, for NG's SHOW_ALL_SEGMENTS mode.

        When `visibleSegments` is empty and `ignoreNullVisibleSet` is on (the
        default), the shader forces `has = true` for every voxel
        (sliceview/volume/segmentation_renderlayer.ts), so the pane colours the
        WHOLE slice at selectedAlpha instead of showing bare EM. Reproducing
        that needs the ids themselves, not a per-segment mask.
        """
        try:
            lab = self._label_cutout(pos_nm, extent_x_nm, extent_y_nm, out_px)
            if lab is None:
                return None
            # Nearest-neighbour by index, NOT through PIL: segment ids run to
            # ~7e17 and PIL's integer mode "I" is int32, which would silently
            # mangle every id. Ids must never be interpolated either.
            h, w = lab.shape
            rows = np.minimum((np.arange(out_px[1]) * h) // out_px[1], h - 1)
            cols = np.minimum((np.arange(out_px[0]) * w) // out_px[0], w - 1)
            return lab[rows][:, cols]
        except Exception:
            return None

    def label_tile(self, pos_nm, extent_x_nm, extent_y_nm, root_id,
                   out_px=(450, 433)):
        """Boolean mask of the root segment on the z-slice, or None if the
        static label chunks aren't readable from the m783 bucket.

        `root_id` may be a sequence, in which case a {root_id: mask} dict is
        returned from a SINGLE volume read -- Neuroglancer's `select` builds a
        set of segments and each needs its own mask, but they all live in the
        same cutout.
        """
        multi = not isinstance(root_id, (int, str, np.integer))
        try:
            lab = self._label_cutout(pos_nm, extent_x_nm, extent_y_nm, out_px)
            if lab is None:
                return None

            def _mask_for(rid):
                mask = (lab == int(rid)).astype(np.uint8) * 255
                m = Image.fromarray(mask).resize(out_px, Image.NEAREST)
                return np.asarray(m) > 127

            if multi:
                return {int(r): _mask_for(r) for r in root_id}
            return _mask_for(root_id)
        except Exception:
            return None

    def segment_at(self, pos_nm, target_res_nm: float | None = None):
        """Root id of the segment at a world point, or None for background.

        Backs Neuroglancer's `select` (bound to dblclick0): the 2D pane needs
        to answer "which segment is under this pixel". The m783 volume stores
        ROOT ids directly -- `label_tile` compares `lab == root_id` with
        `agglomerate=False` -- so a single-voxel read is the whole query, no
        supervoxel->root graph lookup.

        `target_res_nm` selects the mip the same way `label_tile` does, so a
        pick resolves to the segment the user can actually SEE at the current
        zoom rather than one only visible at full resolution.
        """
        try:
            vol = self._seg_vol(target_res_nm if target_res_nm is not None
                                else 0.0)   # 0.0 => finest available mip
            if vol is None:
                return None
            res = vol.resolution
            cx = int(pos_nm[0] / res[0])
            cy = int(pos_nm[1] / res[1])
            z = int(pos_nm[2] / res[2])
            cut = np.asarray(vol[cx:cx + 1, cy:cy + 1, z:z + 1])
            rid = int(cut.reshape(-1)[0])
            return rid or None          # 0 is background, not a segment
        except Exception:
            return None

    def segment_patch(self, pos_nm, half_vox=(3, 3, 1)):
        """(ids, centres_nm) of the finest-mip segmentation voxels in a small
        box around a world point -- for picking near a mesh surface, where the
        exact point sits on a boundary between supervoxels."""
        vol = self._seg_vol(0.0)
        if vol is None:
            return None, None
        res = np.asarray(vol.resolution, dtype=np.float64)
        c = (np.asarray(pos_nm, dtype=np.float64) / res).astype(int)
        h = np.asarray(half_vox, dtype=int)
        lo, hi = c - h, c + h + 1
        cut = np.asarray(vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]])[..., 0]
        grid = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing="ij"), -1)
        return cut.reshape(-1), (grid.reshape(-1, 3) + 0.5) * res

    def tile(self, pos_nm, extent_x_nm, extent_y_nm=None, max_px=1024,
             subpixel: bool = False):
        """EM z-slice tile. With subpixel=True, the fractional texel phase
        of the requested center is preserved via an affine resample (integer
        snapping costs up to half a texel — visible at membrane scale)."""
        if extent_y_nm is None:
            extent_y_nm = extent_x_nm
        mip = 1
        for i, r in enumerate(self.RES_XY):
            mip = i + 1
            if max(extent_x_nm, extent_y_nm) / r <= max_px:
                break
        res = self.RES_XY[mip - 1]
        vol = self._vol(mip)
        fx, fy = pos_nm[0] / res, pos_nm[1] / res
        cx, cy = int(fx), int(fy)
        z = int(pos_nm[2] / self.dataset.voxel_nm[2])
        hx = int(extent_x_nm / res / 2)
        hy = int(extent_y_nm / res / 2)
        pad = 2 if subpixel else 0
        cut = vol[cx - hx - pad:cx + hx + pad,
                  cy - hy - pad:cy + hy + pad, z:z + 1]
        img = np.asarray(cut)[:, :, 0, 0].T.astype(np.uint8)  # row=y, col=x
        if subpixel:
            dx, dy = fx - cx, fy - cy
            im = Image.fromarray(img).transform(
                (img.shape[1], img.shape[0]), Image.AFFINE,
                (1, 0, dx, 0, 1, dy), resample=Image.BILINEAR)
            img = np.asarray(im)[pad:-pad or None, pad:-pad or None]
        return img


# ---------------------------------------------------------------------------
# Process-pool fetch workers. Chunk download+decode is GIL-heavy (numpy
# assembly, zlib) -- done on threads it starves the env stepping threads
# (measured: M=8 aggregate DROPPED vs M=4). Each worker process holds one
# EMTiles per Source; envs sharing a worker share its in-RAM chunk LRU.

_WORKER_EM: dict = {}


def _worker_em(source: Source) -> EMTiles:
    em = _WORKER_EM.get(source)
    if em is None:
        em = _WORKER_EM[source] = EMTiles(source)
    return em


def worker_tile(source, pos_nm, extent_x_nm, extent_y_nm, max_px,
                subpixel):
    return _worker_em(source).tile(
        np.asarray(pos_nm), extent_x_nm, extent_y_nm, max_px, subpixel)


def pack_ids(ids):
    """Palette-compress an id tile for the trip back from the worker process.

    Root ids are 64-bit and a pane holds only a few hundred distinct ones, so
    shipping uint16 indices plus the table costs ~390 KB instead of ~1.6 MB.
    Falls back to the raw array in the (unseen) case of >65535 segments.
    """
    if ids is None:
        return None
    uniq, inv = np.unique(ids, return_inverse=True)
    if uniq.size > 65535:
        return ("raw", ids)
    return ("pal", uniq, inv.reshape(ids.shape).astype(np.uint16))


def unpack_ids(payload):
    if payload is None:
        return None
    if payload[0] == "raw":
        return payload[1]
    _, uniq, idx = payload
    return uniq[idx]


def worker_warm(source, pos, xs_scale, factor=1.6, max_px=1024):
    """Pull a region LARGER than the pane into this worker's chunk LRU, and
    throw the pixels away.

    Nothing rendered ever comes from here, which is the point: the pane is
    still produced by the ordinary exact fetch, so the observation is
    bit-identical. Only the cache state changes. Measured (probe_tile_locality):
    a 15% move costs 0.20 s cold but 0.03 s -- resample only -- once a 1.6x
    region has been pulled, because the move's cost is almost entirely new
    EDGE chunks.

    This is the opposite trade to cropping an overscanned raster, which was
    just as fast but scored 0.7713 against Chrome where a direct fetch scores
    0.8877: rounding the crop to whole raster pixels misregisters the grid by
    about a pixel, and EM texture at membrane scale does not forgive it.
    """
    from . import pane2d

    em = _worker_em(source)
    pos_nm = np.asarray(pos, dtype=np.float64) * source.voxel_nm
    ext = pane2d.pane_extents_nm(xs_scale, source.canonical_nm)
    k = max(1.0, float(factor))
    try:
        em.tile(pos_nm, ext[0] * k, ext[1] * k, int(max_px * k), False)
        em.label_ids(pos_nm, ext[0] * k, ext[1] * k,
                     tuple(int(n * k) for n in pane2d.LABEL_SIZE))
    except Exception:  # noqa: BLE001 - best effort; a miss just costs latency
        pass
    return True


def worker_em_plane(source, pos, xs_scale, max_px=1024):
    """(EM raster, 3D plane tile) -- the EM half of the pane, on its own.

    Kept together deliberately: the plane is read at the unshifted centre but
    from the SAME EM chunks the tile just pulled, so it costs 0.01 s here and
    would cost a full 0.84 s in a worker that had not just read them
    (probe_parts_breakdown).
    """
    from . import pane2d

    em = _worker_em(source)
    pos_nm = np.asarray(pos, dtype=np.float64) * source.voxel_nm
    ext = pane2d.pane_extents_nm(xs_scale, source.canonical_nm)
    shifted = pane2d.shifted_fetch_center_nm(pos_nm, ext)
    tile = em.tile(shifted, ext[0], ext[1], max_px, True)
    plane = em.tile(pos_nm, ext[0], ext[1], max_px, False)
    return pane2d.resample_em(tile, pane2d.LABEL_SIZE), plane


def worker_ids(source, pos, xs_scale):
    """Packed segmentation id map, on its own.

    Split from the EM read because it hits a DIFFERENT volume and shares no
    chunks with it: measured 0.92 s against the EM tile's 0.84 s, and running
    them back to back made the 2D pane wait 1.77 s for 0.92 s of work.
    """
    from . import pane2d

    em = _worker_em(source)
    pos_nm = np.asarray(pos, dtype=np.float64) * source.voxel_nm
    ext = pane2d.pane_extents_nm(xs_scale, source.canonical_nm)
    shifted = pane2d.shifted_fetch_center_nm(pos_nm, ext)
    return pack_ids(em.label_ids(shifted, ext[0], ext[1],
                                 pane2d.LABEL_SIZE))


def worker_pane_parts(source, pos, xs_scale, max_px=1024,
                      with_label=True):
    """(EM raster, packed id map, 3D section-plane tile) in ONE worker call:
    all three share the same EM chunks, so a single job reuses the in-worker
    chunk LRU and keeps the client to one pool dispatch per position change.

    Deliberately returns the pane's PARTS rather than a composed canvas, and
    takes no segment argument at all. The tint is applied by the client from
    the id map, so changing the selection re-renders with NO fetch -- which is
    what Neuroglancer does, since the segmentation chunk it needs is already
    loaded. Composing here instead put the selection in the fetch key and cost
    a click a step of lag, or never resolved at all on the deselect-to-
    SHOW_ALL transition (probe_select_dynamics, 883367).

    `max_px` is the resolution dial -- EMTiles.tile picks the coarsest mip
    whose extent/res fits in max_px, so 256 fetches ~16x fewer voxels than
    1024 and lands proportionally sooner. `with_label=False` additionally
    skips the segmentation cutout. Together they make the cheap PREVIEW stage
    of the progressive pipeline (see SimulatorRenderer._fetch_tiles): Chrome
    streams coarse mips first and paints segmentation after the EM, so a
    blurry untinted preview of the RIGHT location is closer to it than a sharp
    view of the previous one.
    """
    from . import pane2d

    em = _worker_em(source)
    pos_nm = np.asarray(pos, dtype=np.float64) * source.voxel_nm
    ext = pane2d.pane_extents_nm(xs_scale, source.canonical_nm)
    shifted = pane2d.shifted_fetch_center_nm(pos_nm, ext)
    tile = em.tile(shifted, ext[0], ext[1], max_px, True)
    ids = (em.label_ids(shifted, ext[0], ext[1], pane2d.LABEL_SIZE)
           if with_label else None)
    plane = em.tile(pos_nm, ext[0], ext[1], max_px, False)
    return pane2d.resample_em(tile, pane2d.LABEL_SIZE), pack_ids(ids), plane


_WORKER_MESHES: dict = {}


def worker_mesh(source: Source, root_id: str, lod: int = 0):
    """Fetch + decode a mesh AND its smooth vertex normals in the worker
    process (reset-ahead prefetch): download/Draco/np.add.at are the ~30s
    reset tail, all GIL-heavy — none of it belongs on the env thread.

    `lod` requests a coarser level; see MeshStore.get. Returns
    (vertices_nm f4 [N,3], normals f4 [N,3], faces i4 [M,3])."""
    store = _WORKER_MESHES.get(source)
    if store is None:
        store = _WORKER_MESHES[source] = MeshStore(source)
    entry = store.get(root_id, lod)
    v, f = entry[0], entry[1]
    full = store.is_full(root_id, lod)
    store.drop(root_id, lod)  # worker-side RAM cache would only grow
    vn = entry[2] if len(entry) > 2 else _normals_and_faces(v, f)[0]   # graphene: decoded with them
    return (v, vn, f, full)


def worker_mesh_warm(source: Source) -> bool:
    """Build this worker's mesh store (data handles, decode processes) now,
    so the first selection does not pay for it."""
    store = _WORKER_MESHES.get(source)
    if store is None:
        store = _WORKER_MESHES[source] = MeshStore(source)
    # Only where meshes actually come from the graphene source: with a static
    # export (mesh_url) the graphene fetcher is a rare fallback, and warming
    # it starts its decode processes in every mesh worker for nothing.
    if source.dataset.seg_url.startswith("graphene://") and not source.dataset.mesh_url:
        store._graphene().warm()
    return True


_WORKER_FRAGMENTS: dict = {}


def worker_l2_centroids(source: Source, l2_ids) -> np.ndarray:
    """(n, 3) nm: per level-2 node, the vertex of its mesh fragment nearest
    the fragment's centroid (NaN where a node has no fragment) -- Find
    Path's precision mode, as PyChunkedGraph's mesh centroids."""
    store = _WORKER_FRAGMENTS.get(source)
    if store is None:
        store = _WORKER_FRAGMENTS[source] = FragmentStore(source)
    ids = [int(i) for i in l2_ids]
    store.get(ids)
    out = np.full((len(ids), 3), np.nan)
    for k, i in enumerate(ids):
        got = store._cache.get(i)
        if got is not None and len(got[0]):
            v = np.asarray(got[0], dtype=np.float64)
            out[k] = v[np.argmin(((v - v.mean(axis=0)) ** 2).sum(axis=1))]
    return out


def worker_mesh_parts(source: Source, root_ids, l2_ids=(), lod: int = 0):
    """One mesh for an edited segment: whole-root meshes (a local merge) plus
    level-2 fragment meshes (a split piece), concatenated, as in worker_mesh."""
    parts = [worker_mesh(source, str(r), lod)[:3] for r in root_ids]
    if len(l2_ids):
        store = _WORKER_FRAGMENTS.get(source)
        if store is None:
            store = _WORKER_FRAGMENTS[source] = FragmentStore(source)
        v, f = store.get(l2_ids)
        if len(f):
            parts.append((v, *_normals_and_faces(v, f)))
    if not parts:
        raise ValueError("segment has no mesh parts")
    offsets = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
    return (np.concatenate([p[0] for p in parts]),
            np.concatenate([p[1] for p in parts]),
            np.concatenate([p[2] + o for p, o in zip(parts, offsets)]).astype("i4"))


def worker_region_svs(source: Source, pos, xs_scale, factor: float = 1.6):
    """Distinct supervoxels in a region `factor` times the 2D pane, for the
    edits to map ahead of a pan (live segmentation only)."""
    from . import pane2d

    em = _worker_em(source)
    pos_nm = np.asarray(pos, dtype=np.float64) * source.voxel_nm
    ext = pane2d.pane_extents_nm(xs_scale, source.canonical_nm)
    k = max(1.0, float(factor))
    ids = em.label_ids(pos_nm, ext[0] * k, ext[1] * k, tuple(int(n * k) for n in pane2d.LABEL_SIZE))
    return None if ids is None else np.unique(ids)


def _decode_draco(blobs) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """(vertices, faces, vertex normals) per fragment. Fragments share no
    vertices, so per-fragment normals equal those of the concatenated mesh --
    computed here, in parallel, instead of in one pass afterwards."""
    import DracoPy

    out = []
    for b in blobs:
        try:
            d = DracoPy.decode(b)
        except Exception:  # noqa: BLE001 - a corrupt fragment is skipped
            continue
        v = np.asarray(d.points, dtype="f4").reshape(-1, 3)
        f = np.asarray(d.faces, dtype="i4").reshape(-1, 3)
        out.append((v, f, _normals_and_faces(v, f)[0]))
    return out


class GrapheneMeshFetcher:
    """A whole segment's mesh from a graphene source, loaded the way the
    browser loads it: one manifest, many parallel (byte-range) downloads, and
    decoding (with normals) spread over processes -- no stitching.

    CloudVolume's `mesh.get` decodes fragments one by one and stitches them,
    which took 31.7 s for a 523-fragment Sandbox neuron that FlyWire shows in
    ~4.5 s; this path takes 3.4-3.7 s (2026-12-09).
    The manifest must be VERIFIED: that is when the server adds the byte
    offsets of sharded fragments (unverified, every sharded name failed to
    parse).
    """

    def __init__(self, seg_url: str, threads: int = 64, decode_procs: int = 6):
        from cloudvolume import CloudVolume

        self._cv = CloudVolume(seg_url, use_https=True, progress=False)
        self._threads = threads
        self._procs = decode_procs
        self._pool = None

    def _decode_pool(self):
        """Draco decoding holds the GIL (threads gave no speed-up), hence
        processes -- in a multiprocessing.Pool, whose workers are DAEMONS:
        they end with this process. A ProcessPoolExecutor's non-daemon
        workers made every mesh worker wait on them at exit, even with a
        shutdown finalizer (meshlat jobs 1110110, 1110131 hung until killed)."""
        if self._pool is None:
            self._pool = multiprocessing.get_context("spawn").Pool(self._procs)
        return self._pool

    def warm(self) -> None:
        """Start the decode processes (and their imports) now, off the
        critical path of the first mesh."""
        self._decode_pool().map(_decode_draco, [[]] * self._procs)

    def _requests(self, root: int) -> list[tuple[str, dict]]:
        m, meta = self._cv.mesh, self._cv.meta
        level = min(meta.decode_layer_id(root), getattr(meta, "max_meshed_layer", 99))
        manifest = m.fetch_manifest(root, level=level, return_segids=True, verify=True)
        base = m.meta.join(meta.cloudpath, m.meta.mesh_path)
        if hasattr(m, "parse_manifest_filenames"):          # sharded: initial byte ranges + dynamic files
            lists = m.parse_manifest_filenames(manifest)
            dyn = m.meta.join(base, m.meta.unsharded_mesh_dir)
            ini = m.meta.join(base, m.meta.sharded_mesh_dir)
            return ([(dyn, {"path": f}) for f in lists["dynamic"]]
                    + [(ini, {"path": m.meta.join(layer, f), "start": s, "end": s + n})
                       for layer, f, s, n, _ in lists["initial"]])
        return [(base, {"path": f}) for f in manifest["fragments"] if f]

    def get(self, root: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(vertices, faces, vertex normals). One bulk parallel download, then
        decoding split evenly over the processes: 3.4-3.7 s on the 523-fragment
        neuron, against 5.0 s when batches were decoded as they landed (the
        batched downloads ran slower than one bulk get)."""
        from cloudfiles import CloudFiles

        secrets = self._cv.mesh.config.secrets
        reqs = self._requests(int(root))
        blobs = []
        for path in {p for p, _ in reqs}:
            got = CloudFiles(path, secrets=secrets, num_threads=self._threads).get(
                [r for p, r in reqs if p == path])
            blobs += [f["content"] for f in got if f["content"]]
        n = max(1, min(len(blobs), 2 * self._procs))
        parts = [p for res in self._decode_pool().map(_decode_draco, [blobs[i::n] for i in range(n)])
                 for p in res]
        if not parts:
            raise IndexError(f"no mesh fragments for segment {root}")
        offsets = np.cumsum([0] + [len(v) for v, _, _ in parts[:-1]])
        return (np.concatenate([v for v, _, _ in parts]),
                np.concatenate([f + o for (_, f, _), o in zip(parts, offsets)]).astype("i4"),
                np.concatenate([n for _, _, n in parts]))


class FragmentStore:
    """Level-2 mesh fragments of a graphene source, with a byte-bounded LRU.

    A split piece has no mesh of its own on any server; it is drawn from the
    fragments of its level-2 nodes. A few nodes have no fragment (empty
    nodes: 15 of 421 on one FlyWire root), which are skipped. CloudVolume
    fetches one id per call, so the fetches run on a thread pool.
    """

    LRU_BYTES = 256 << 20

    def __init__(self, source: Source, workers: int = 16):
        from collections import OrderedDict

        from cloudvolume import CloudVolume

        self._vol = CloudVolume(source.dataset.seg_url, use_https=True, progress=False,
                                cache=source.cache_dir or False)
        self._cache: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._bytes = 0
        self._workers = workers

    def _fetch(self, l2: int):
        try:
            m = self._vol.mesh.get([l2], bypass=True, allow_missing=True,
                                   deduplicate_chunk_boundaries=False)
        except Exception:  # noqa: BLE001 - a missing or undecodable fragment is skipped
            return None
        mesh = m.get(l2) if hasattr(m, "get") else m
        if mesh is None:
            return None
        return np.asarray(mesh.vertices, dtype="f4"), np.asarray(mesh.faces, dtype="i4")

    def get_each(self, l2_ids) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """{node: (vertices, faces)} for the nodes that have a fragment."""
        from concurrent.futures import ThreadPoolExecutor

        ids = [int(i) for i in l2_ids]
        missing = [i for i in ids if i not in self._cache]
        if missing:
            with ThreadPoolExecutor(self._workers) as pool:
                for i, got in zip(missing, pool.map(self._fetch, missing)):
                    if got is not None:
                        self._cache[i] = got
                        self._bytes += got[0].nbytes + got[1].nbytes
        return {i: self._cache[i] for i in ids if i in self._cache}

    def get(self, l2_ids) -> tuple[np.ndarray, np.ndarray]:
        ids = [int(i) for i in l2_ids]
        self.get_each(ids)
        parts = [self._cache[i] for i in ids if i in self._cache]
        for i in ids:
            if i in self._cache:
                self._cache.move_to_end(i)
        while self._bytes > self.LRU_BYTES and len(self._cache) > len(ids):
            _, old = self._cache.popitem(last=False)
            self._bytes -= old[0].nbytes + old[1].nbytes
        if not parts:
            return np.zeros((0, 3), "f4"), np.zeros((0, 3), "i4")
        offsets = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
        return (np.concatenate([p[0] for p in parts]),
                np.concatenate([p[1] + o for p, o in zip(parts, offsets)]))


def _normals_and_faces(v, f):
    """(smooth vertex normals f4, faces) for a mesh."""
    e1 = v[f[:, 1]] - v[f[:, 0]]
    e2 = v[f[:, 2]] - v[f[:, 0]]
    fn = np.cross(e1, e2)
    # bincount, not np.add.at: same scatter-add, but add.at takes an unbuffered
    # slow path and was a large share of the fetch-to-screen latency for meshes
    # of 50-340k vertices. Each face normal accumulates onto its three corners,
    # so the face list flattens against fn repeated three times.
    idx = f.reshape(-1)
    w = np.repeat(fn, 3, axis=0)
    vn = np.empty((len(v), 3), dtype=np.float64)
    for axis in range(3):
        vn[:, axis] = np.bincount(idx, weights=w[:, axis], minlength=len(v))
    vn /= (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-9)
    return vn.astype("f4"), f


class MeshStore:
    """Sharded-Draco mesh fetch (CloudVolume) with an LRU decoded-mesh cache.

    No disk cache (see EMTiles note): uncached mesh.get is ~0.7s; the NFS
    write-through cache made it 10-40s.

    The cache is byte-BOUNDED (2026-08-31). It used to be an unbounded dict,
    so every root_id ever visited stayed resident: a 32-env single-node run
    reached 206 GiB RSS and was cgroup-killed at iteration 410 of 740 with no
    traceback. Budget is PER STORE, and local mode builds one per env, so
    scale it with the env count on the node (NGL_NATIVE_MESH_LRU_MB).
    A miss just refetches (~0.7s), so this trades a rare stall for a bound.
    """

    MESH_LRU_BYTES = 512 << 20

    def __init__(self, source: Source, lru_bytes: int | None = None):
        from collections import OrderedDict

        from cloudvolume import CloudVolume

        self.source = source
        self._vol = CloudVolume(source.dataset.mesh_url or source.dataset.seg_url, use_https=True,
                                cache=source.cache_dir or False, progress=False)
        self._meshes: OrderedDict[str, tuple[np.ndarray, np.ndarray]] = (
            OrderedDict())
        self._fallback = None
        self._coarse: set = set()
        self._bytes = 0
        if lru_bytes is None:
            mb = os.environ.get("NGL_NATIVE_MESH_LRU_MB")
            lru_bytes = (int(mb) << 20) if mb else self.MESH_LRU_BYTES
        self._budget = int(lru_bytes)

    def get(self, root_id: str, lod: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """(vertices_nm float32 [N,3], faces int32 [M,3]) at a level of detail.

        The source is multi-resolution (`neuroglancer_multilod_draco`), and
        which levels a segment has varies -- measured ranges were 0..1 and
        0..2. `lod` is a REQUEST for the coarsest level at or below it: the
        fetch walks down until one decodes, so a caller can ask for a coarse
        mesh without knowing the segment's depth.

        Latency scales with it, which is the point: 0.71 s median at lod 0
        against 0.29-0.48 s at the coarsest, where Chrome's own mesh misses
        land in ~0.08-0.35 s.
        """
        key = (root_id, lod)
        hit = self._meshes.get(key)
        if hit is not None:
            self._meshes.move_to_end(key)
            return hit
        mesh = entry = None
        full = True                # ended at full resolution (no finer level to fetch)
        dataset = getattr(getattr(self, "source", None), "dataset", None)
        graphene = dataset is not None and dataset.seg_url.startswith("graphene://")
        if graphene and not dataset.mesh_url:
            # Graphene meshes have one level; load them as the browser does.
            entry = self._graphene().get(int(root_id))
        else:
            for want in range(lod, -1, -1):
                try:
                    m = self._vol.mesh.get(int(root_id), lod=want)
                except Exception:      # noqa: BLE001 - level absent for this id
                    continue
                mesh = m[int(root_id)] if hasattr(m, "get") or isinstance(m, dict) else m
                full = want == 0
                break
            if mesh is None:
                try:
                    m = self._vol.mesh.get(int(root_id))
                    mesh = m[int(root_id)] if hasattr(m, "get") or isinstance(m, dict) else m
                except Exception:
                    # A static export (mesh_url) lacks roots made after it --
                    # e.g. ones from an older timestamp; graphene has them all.
                    if not graphene:
                        raise
                    entry = self._graphene().get(int(root_id))
        if entry is None:
            entry = (np.asarray(mesh.vertices, dtype="f4"),
                     np.asarray(mesh.faces, dtype="i4"))
        if not full:
            self.__dict__.setdefault("_coarse", set()).add(key)
        self._meshes[key] = entry
        self._bytes += entry[0].nbytes + entry[1].nbytes
        # Never evict the entry just inserted, even if it alone exceeds the
        # budget — the caller is about to render it.
        while self._bytes > self._budget and len(self._meshes) > 1:
            _, old = self._meshes.popitem(last=False)
            self._bytes -= old[0].nbytes + old[1].nbytes
        return entry

    def is_full(self, root_id: str, lod: int = 0) -> bool:
        """Whether get(root_id, lod) returned the finest level there is."""
        return (root_id, lod) not in getattr(self, "_coarse", ())

    def _graphene(self) -> "GrapheneMeshFetcher":
        if self._fallback is None:
            self._fallback = GrapheneMeshFetcher(self.source.dataset.seg_url)
        return self._fallback

    def drop(self, root_id: str, lod: int = 0) -> None:
        getattr(self, "_coarse", set()).discard((root_id, lod))
        old = self._meshes.pop((root_id, lod), None)
        if old is not None:
            self._bytes -= old[0].nbytes + old[1].nbytes

    @property
    def cached_bytes(self) -> int:
        return self._bytes
