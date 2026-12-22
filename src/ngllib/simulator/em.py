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

import functools
import os
from dataclasses import dataclass

import numpy as np
from PIL import Image

from ..dataset import DatasetSpec


def load_flip_table(path: str) -> tuple[np.ndarray, np.ndarray]:
    """(flip, allow) sorted uint64 arrays from a flip-table .npz (empty if absent):
    `flip`  -- seg_url segments drawn in their older (erroneous) state;
    `allow` -- the older snapshot's segments those cover (see compose_flip)."""
    with np.load(path) as z:
        get = lambda k: np.unique(np.asarray(z[k], dtype=np.uint64)) if k in z else np.zeros(0, np.uint64)
        return get("flip"), get("allow")


def load_flip_pairs(path: str) -> dict[tuple[int, int], int]:
    """Local flips: {(old label, new label): drawn label} from a flip table's
    `pair_old` / `pair_new` / `pair_out` arrays ({} when absent).

    One recorded edit rearranges only a few ATOMS -- pieces of tissue with one
    old-snapshot and one new-snapshot segment. Drawing just those atoms in
    their pre-edit grouping shows that one error and nothing else: a missing
    merge's detached piece keeps its old label (pair_out = old), a wrong
    merge's split-off piece takes the label of the object it was wrongly part
    of (pair_out = that new segment). The only boundary that changes is the
    edit's own seam, which exists in the old snapshot."""
    with np.load(path) as z:
        if "pair_old" not in z:
            return {}
        return {(int(a), int(b)): int(c) for a, b, c in
                zip(z["pair_old"], z["pair_new"], z["pair_out"])}


def compose_pairs(new, old, pairs: dict[tuple[int, int], int]):
    """Labels with every listed (old, new) atom redrawn as its pair_out."""
    new = np.asarray(new); old = np.asarray(old)
    if not pairs:
        return new
    # distinct (old, new) pairs through three 1-D uniques: np.unique(axis=0) on
    # the stacked labels cost ~250 ms per pane tile (2026-12-10), this ~10x less
    un, i_n = np.unique(new.reshape(-1), return_inverse=True)
    uo, i_o = np.unique(old.reshape(-1), return_inverse=True)
    key, inv = np.unique(i_o.reshape(-1).astype(np.int64) * len(un) + i_n.reshape(-1), return_inverse=True)
    out_u = np.array([pairs.get((int(a), int(b)), int(b)) for a, b in zip(uo[key // len(un)], un[key % len(un)])],
                     dtype=new.dtype)
    return out_u[inv.reshape(-1)].reshape(new.shape)


def flip_sv_dir(table_path: str) -> str:
    """Sidecar directory of a flip table's supervoxel rules: <stem>_sv/."""
    return os.path.splitext(table_path)[0] + "_sv"


def load_flip_svs(table_path: str):
    """Supervoxel rules (ids, new, out) or None: sorted `ids.npy`, with per
    supervoxel the v783 segment it must lie in (`new.npy`) and the label it is
    drawn with (`out.npy`). Memory-mapped -- a whole-history table is ~10^8
    supervoxels, shared through the page cache by every process on a node
    instead of copied into each."""
    d = flip_sv_dir(table_path)
    if not os.path.isdir(d):
        return None
    load = lambda k: np.load(os.path.join(d, f"{k}.npy"), mmap_mode="r")
    return load("ids"), load("new"), load("out")


def flip_sv_patterns(table_path: str) -> set[tuple[int, int]]:
    """The distinct (fixed v783 segment, drawn label) pairs of a supervoxel
    table: what a correct flip may change a pixel to/from. From `pat.npy`
    when the builder wrote it (a whole-history table has ~10^8 rules but only
    ~10^6 pairs), else computed from the rules."""
    p = os.path.join(flip_sv_dir(table_path), "pat.npy")
    if os.path.exists(p):
        pat = np.load(p)
    else:
        _, new, out = load_flip_svs(table_path)
        pat = np.unique(np.stack([np.asarray(new), np.asarray(out)], 1), axis=0)
    return set(map(tuple, pat.tolist()))


def compose_svs(new, sv, svs):
    """Labels with every listed supervoxel drawn as its recorded label.

    A recorded edit moved a set of supervoxels between objects; drawing that
    set with its pre-edit label shows the error and nothing else, at ANY edit
    time -- the rest of the world stays at `new`. A rule fires only where the
    pixel's `new` label is the one recorded for the supervoxel: always true at
    the finest mip, while at coarser mips (supervoxel and segment layers were
    downsampled independently) it keeps a neighbour's pixel from taking the
    rule (the same guard as compose_flip's `allow`)."""
    new = np.asarray(new); sv = np.asarray(sv)
    ids, want, out = svs
    if not len(ids):
        return new
    pairs, inv = np.unique(np.stack([sv.reshape(-1), new.reshape(-1)], 1), axis=0, return_inverse=True)
    i = np.minimum(np.searchsorted(ids, pairs[:, 0]), len(ids) - 1)
    hit = (np.asarray(ids[i]) == pairs[:, 0]) & (np.asarray(want[i]) == pairs[:, 1])
    lab = np.where(hit, np.asarray(out[i]), pairs[:, 1]).astype(new.dtype)
    return lab[inv.reshape(-1)].reshape(new.shape)


def load_flip_parts(path: str) -> dict[str, list[int]]:
    """Old segments a PARTIAL flip cuts -> the level-2 nodes drawn of them.

    Flipping only some of a unit's new segments draws an old segment that
    straddles the subset truncated (only its voxels inside the flipped region
    show). Its whole-root mesh would then disagree with the 2D pane, so the
    table lists, per cut segment, the level-2 nodes inside the region
    (`cut_roots`, `cut_offsets`, `cut_l2`: CSR). Empty when absent."""
    with np.load(path) as z:
        if "cut_roots" not in z:
            return {}
        roots, off, l2 = z["cut_roots"], z["cut_offsets"], z["cut_l2"]
        return {str(int(r)): [int(x) for x in l2[off[i]:off[i + 1]]] for i, r in enumerate(roots)}


def compose_flip(new, old, flip, allow, exact: bool):
    """Labels of the flipped view: `old` where `new`'s segment is flipped.

    Keyed on the NEW snapshot's segment, so every boundary drawn exists in one
    of the two snapshots. At the finest mip (`exact`) this is the whole rule:
    a flipped unit's two states cover the same voxels. Coarser mips of the two
    snapshots were downsampled independently, so a boundary pixel can carry a
    NEIGHBOUR's old label (2026-12-04: 10% of sites speckled at 32 nm, 0 at
    16 nm); there an old label is kept only if it is one of the flipped units'
    own old segments (`allow`), else the new label stays.
    """
    new = np.asarray(new); old = np.asarray(old)
    take = np.isin(new, flip)
    if not exact:
        take &= np.isin(old, allow)
    return np.where(take, old, new)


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


@functools.lru_cache(maxsize=None)
def coordinate_bounds(source: Source) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """NG's global coordinate-space bounds, (lower, upper) in the dataset's
    voxel units: the union of the image and segmentation layers' scale-0 boxes
    (`voxel_offset` .. `voxel_offset + size`, resolution-scaled). The wheel
    clamps to these (`state.wheel_scroll`). Two info reads, once per source."""
    from cloudvolume import CloudVolume

    voxel = source.voxel_nm
    lower = np.full(3, np.inf)
    upper = np.full(3, -np.inf)
    for url in (source.dataset.em_url, source.dataset.seg_url):
        scale = CloudVolume(url, use_https=True, progress=False).info["scales"][0]
        res = np.asarray(scale["resolution"], dtype=np.float64)
        offset = np.asarray(scale.get("voxel_offset", (0, 0, 0)), dtype=np.float64)
        size = np.asarray(scale["size"], dtype=np.float64)
        lower = np.minimum(lower, offset * res / voxel)
        upper = np.maximum(upper, (offset + size) * res / voxel)
    return tuple(lower.tolist()), tuple(upper.tolist())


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

    def _seg_vol(self, target_res_nm: float, which: str = "seg"):
        """Seg volume at the coarsest mip still at/below target_res_nm per
        px — fetching labels at native resolution over-fetches ~64x in area
        for typical pane extents. `which="flip"` opens the flip snapshot
        (dataset.flip_seg_url) at the same mip."""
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
        if which == "sv":
            return self._sv_vol(scales[mip])
        if (which, mip) not in self._vols:
            url = self.dataset.seg_url if which == "seg" else self.dataset.flip_seg_url
            self._vols[(which, mip)] = self._open(url, agglomerate=False, mip=mip)
        return self._vols[(which, mip)]

    def _sv_vol(self, res_nm: float):
        """Supervoxel layer at the SAME resolution as the segment mip (its scale
        list is its own, so mips are matched by resolution, not index)."""
        if ("sv", res_nm) not in self._vols:
            if "sv_base" not in self._vols:
                self._vols["sv_base"] = self._open(self.dataset.flip_sv_url, agglomerate=False)
            base = self._vols["sv_base"]
            match = [i for i, s in enumerate(base.info["scales"]) if s["resolution"][0] == res_nm]
            if not match:
                raise ValueError(f"supervoxel layer has no {res_nm} nm scale")
            self._vols[("sv", res_nm)] = self._open(self.dataset.flip_sv_url, agglomerate=False, mip=match[0])
        return self._vols[("sv", res_nm)]

    def _flip(self):
        """(flip, allow, pairs, svs, pair_new) for this dataset, or None when it
        has no flip. `pair_new`: the sorted new-snapshot labels some atom redraws."""
        ds_ = self.dataset
        if not (ds_.flip_table and (ds_.flip_seg_url or ds_.flip_sv_url)):
            return None
        if "flip_table" not in self._vols:
            pairs = load_flip_pairs(ds_.flip_table)
            self._vols["flip_table"] = (*load_flip_table(ds_.flip_table), pairs,
                                        load_flip_svs(ds_.flip_table) if ds_.flip_sv_url else None,
                                        np.unique(np.array([b for _, b in pairs], dtype=np.uint64)))
        return self._vols["flip_table"]

    def _read(self, vol, sl):
        return np.asarray(vol[sl])

    def _labels(self, target_res_nm: float, sl):
        """Segment ids in a voxel box at the chosen mip, flip applied."""
        vol = self._seg_vol(target_res_nm)
        if vol is None:
            return None, None
        lab = self._read(vol, sl)
        fl = self._flip()
        if fl is not None:
            new = lab
            # An atom redraws a pixel only where its NEW label is some pair's, so
            # a tile holding none of them needs no old snapshot at all (most
            # tiles: saves the second read and its chunk-LRU memory).
            atoms = bool(fl[2]) and bool(np.isin(np.unique(new), fl[4], assume_unique=True).any())
            if self.dataset.flip_seg_url and (len(fl[0]) or atoms):
                old = self._read(self._seg_vol(target_res_nm, "flip"), sl)
                if len(fl[0]):
                    lab = compose_flip(new, old, fl[0], fl[1], exact=vol.mip == 0)
                if atoms:
                    # Atoms key on BOTH labels, so they are evaluated on the raw
                    # snapshots and override the whole-segment rule.
                    atom = compose_pairs(new, old, fl[2])
                    lab = np.where(atom != new, atom, lab)
            if fl[3] is not None:
                sv = self._read(self._seg_vol(target_res_nm, "sv"), sl)
                drawn = compose_svs(new, sv, fl[3])
                lab = np.where(drawn != new, drawn, lab)
        return lab, vol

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
        cut, _ = self._labels(extent_x_nm / out_px[0],
                              np.s_[cx - hx:cx + hx, cy - hy:cy + hy, z:z + 1])
        return cut[:, :, 0, 0].T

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
            target = target_res_nm if target_res_nm is not None else 0.0  # 0.0 => finest mip
            vol = self._seg_vol(target)
            if vol is None:
                return None
            res = vol.resolution
            cx = int(pos_nm[0] / res[0])
            cy = int(pos_nm[1] / res[1])
            z = int(pos_nm[2] / res[2])
            cut, _ = self._labels(target, np.s_[cx:cx + 1, cy:cy + 1, z:z + 1])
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
        cut, _ = self._labels(0.0, np.s_[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]])
        cut = cut[..., 0]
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
    v, f = store.get(root_id, lod)
    store.drop(root_id, lod)  # worker-side RAM cache would only grow
    return (v, *_normals_and_faces(v, f))


def worker_mesh_file(path: str):
    """A prebuilt mesh (.npz: vertices, faces, optional normals) as
    (vertices_nm f4, normals f4, faces i4), like worker_mesh."""
    with np.load(path) as z:
        v = np.asarray(z["vertices"], dtype="f4")
        f = np.asarray(z["faces"], dtype="i4")
        if "normals" in z:
            return v, np.asarray(z["normals"], dtype="f4"), f
    return (v, *_normals_and_faces(v, f))


def subtract_near(v, f, points, radius_nm: float):
    """Drop faces of mesh (v, f) whose centroid lies within radius_nm of any
    point -- removing a level-2 atom's surface (its fragment vertices) from a
    static mesh that still contains it. Unreferenced vertices are dropped."""
    from scipy.spatial import cKDTree

    v = np.asarray(v, dtype="f4"); f = np.asarray(f, dtype="i4")
    if len(points) == 0 or len(f) == 0:
        return v, f
    cen = v[f].mean(axis=1)
    d, _ = cKDTree(np.asarray(points, dtype="f4")).query(cen, distance_upper_bound=radius_nm)
    keep = ~np.isfinite(d)
    f = f[keep]
    used = np.unique(f)
    remap = np.full(len(v), -1, dtype="i4"); remap[used] = np.arange(len(used), dtype="i4")
    return v[used], remap[f]


_WORKER_FRAGMENTS: dict = {}


def worker_mesh_parts(source: Source, root_ids, l2_ids=(), lod: int = 0):
    """One mesh for an edited segment: whole-root meshes (a local merge) plus
    level-2 fragment meshes (a split piece), concatenated, as in worker_mesh."""
    parts = [worker_mesh(source, str(r), lod) for r in root_ids]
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

        ds_ = source.dataset
        # Fragments live on the graphene source: seg_url in live mode, the
        # mesh fallback when segmentation is a static export (flip datasets).
        url = ds_.seg_url if ds_.seg_url.startswith("graphene") else (ds_.mesh_fallback_url or ds_.seg_url)
        self._vol = CloudVolume(url, use_https=True, progress=False,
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

    def get(self, l2_ids) -> tuple[np.ndarray, np.ndarray]:
        from concurrent.futures import ThreadPoolExecutor

        ids = [int(i) for i in l2_ids]
        missing = [i for i in ids if i not in self._cache]
        if missing:
            with ThreadPoolExecutor(self._workers) as pool:
                for i, got in zip(missing, pool.map(self._fetch, missing)):
                    if got is not None:
                        self._cache[i] = got
                        self._bytes += got[0].nbytes + got[1].nbytes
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
        self._flip_vol = None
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
        mesh = None
        for want in range(lod, -1, -1):
            try:
                m = self._vol.mesh.get(int(root_id), lod=want)
            except Exception:      # noqa: BLE001 - level absent for this id
                continue
            mesh = m[int(root_id)] if hasattr(m, "get") or isinstance(m, dict) else m
            break
        if mesh is None and self.source.dataset.flip_seg_url:
            # A flipped segment is drawn in its OLDER snapshot's state, whose
            # ids only the flip snapshot's own mesh export has.
            if self._flip_vol is None:
                from cloudvolume import CloudVolume

                self._flip_vol = CloudVolume(self.source.dataset.flip_seg_url, use_https=True,
                                             cache=self.source.cache_dir or False, progress=False)
            for want in range(lod, -1, -1):
                try:
                    m = self._flip_vol.mesh.get(int(root_id), lod=want)
                except Exception:      # noqa: BLE001 - level/id absent there too
                    continue
                mesh = m[int(root_id)] if hasattr(m, "get") or isinstance(m, dict) else m
                break
        if mesh is None:
            try:
                m = self._vol.mesh.get(int(root_id))
            except Exception:
                # A static export (mesh_url) lacks roots made after it -- e.g.
                # ones from an older timestamp -- and tiny historical fragments;
                # the graphene source meshes them all.
                ds_ = self.source.dataset
                fallback = ds_.mesh_fallback_url or (ds_.seg_url if ds_.mesh_url else None)
                if not fallback:
                    raise
                if self._fallback is None:
                    from cloudvolume import CloudVolume

                    self._fallback = CloudVolume(fallback, use_https=True, progress=False)
                m = self._fallback.mesh.get(int(root_id))
            mesh = m[int(root_id)] if hasattr(m, "get") or isinstance(m, dict) else m
        entry = (np.asarray(mesh.vertices, dtype="f4"),
                 np.asarray(mesh.faces, dtype="i4"))
        self._meshes[key] = entry
        self._bytes += entry[0].nbytes + entry[1].nbytes
        # Never evict the entry just inserted, even if it alone exceeds the
        # budget — the caller is about to render it.
        while self._bytes > self._budget and len(self._meshes) > 1:
            _, old = self._meshes.popitem(last=False)
            self._bytes -= old[0].nbytes + old[1].nbytes
        return entry

    def drop(self, root_id: str, lod: int = 0) -> None:
        old = self._meshes.pop((root_id, lod), None)
        if old is not None:
            self._bytes -= old[0].nbytes + old[1].nbytes

    @property
    def cached_bytes(self) -> int:
        return self._bytes
