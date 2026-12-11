"""The interactive proofreading viewer: state, input bindings, data and frames.

One engine thread owns everything mutable -- the viewer state, the GL context
(EGL/WGL/CGL contexts are current on the thread that made them), the tile and
mesh caches and the edit tools -- and the front end only posts messages to it
and receives frames and UI snapshots back. Nothing here knows about HTTP.

Input semantics are FlyWire's (Neuroglancer's default bindings plus the
graph tools), from the 2026-11-30 survey (out/2026-11-30_flywire-ui-survey):

  slice panes   drag translate, wheel z +-1 (Shift x10, Ctrl+Shift x100),
                Ctrl+wheel zoom about the cursor, right click move-to,
                double click select / deselect
  3D pane       drag rotate, Shift+drag translate, wheel zoom, right click
                move-to (mesh or slice under the cursor), double click select
  tools         m merge, c cut (click two points), multicut and find path
                place points with Ctrl+click while armed, g switch group,
                Ctrl+S shatter, Esc cancel, Ctrl+Shift+click refresh mesh
  global        Ctrl+Z / Ctrl+Shift+Z viewer-state undo / redo, space layout,
                arrows x/y +-1, ,/. z -+1, Ctrl+=/- zoom, r/e rotate,
                s slices, a axis lines, b scale bar, l recolor,
                Ctrl+Shift+X clear segments, i/u segmentation opacity, x
                dismiss status, 1-9 toggle layer, h help
"""

from __future__ import annotations

import copy
import io
import json
import logging
import math
import multiprocessing
import os
import queue
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
from typing import Any, Callable

import numpy as np

from ...dataset import DatasetSpec
from ...simulator.colors import segment_colors
from ..chunkedgraph import EditError
from ..session import Pick, ProofreadingSession, apply_edit
from .. import cache
from .slices import AXES, TileCache, read_scales, tile_shape

logger = logging.getLogger(__name__)

EM_BOSSDB = "precomputed://https://bossdb-open-data.s3.amazonaws.com/flywire/fafbv14"
DATASETS: dict[str, dict[str, Any]] = {
    "public": {
        "title": "Public Release 783",
        "image_name": "Maryland (USA)-image",
        "seg_name": "Public Release 783-segmentation",
        "em": EM_BOSSDB,
        "seg": "graphene://middleauth+https://prodv1.flywire-daf.com/segmentation/1.0/flywire_public",
        # A released snapshot: its roots never change, so their mapping may be cached on disk.
        "frozen": True,
        # Static export of the same roots: much faster meshes than graphene's.
        "mesh": "precomputed://gs://flywire_v141_m783",
        # ... and its segmentation volume, root ids per voxel (see Viewer(static_roots=)).
        "static_seg": "precomputed://gs://flywire_v141_m783",
        "voxel_nm": (4.0, 4.0, 40.0),
        # The bossdb EM's mip 0 (4 nm) is an empty placeholder; data starts at 8 nm.
        "em_min_mip": 1,
        "writable": False,
        "start": {"position": [174232.0, 68224.0, 3870.0], "crossSectionScale": 1.0,
                  "projectionScale": 20000.0, "segments": ["720575940629945091"]},
    },
    "sandbox": {
        "title": "Sandbox",
        "image_name": "Maryland (USA)-image",
        "seg_name": "Sandbox-segmentation-FOR PRACTICE ONLY",
        "em": EM_BOSSDB,
        "seg": "graphene://https://minnie.microns-daf.com/segmentation/table/fly_training_v2_x1",
        "mesh": None,
        "voxel_nm": (4.0, 4.0, 40.0),
        "em_min_mip": 1,
        "writable": True,
        "start": {"position": [158581.0, 72226.0, 2189.0], "crossSectionScale": 1.0,
                  "projectionScale": 20000.0, "segments": []},
    },
    # Generated locally on first use (ngllib.proofread.demo): no network, no
    # token. For trying the viewer offline and for CI.
    "demo": {
        "title": "Offline demo",
        "image_name": "Demo-image",
        "seg_name": "Demo-segmentation",
        "demo": True,
        "em": None, "seg": None, "mesh": None,
        "voxel_nm": (4.0, 4.0, 40.0),
        "em_min_mip": 0,
        "writable": False,
        "start": {"position": [256.0, 256.0, 12.0], "crossSectionScale": 0.5,
                  "projectionScale": 3000.0, "segments": [str((10 << 56) | 1)]},
    },
}

LAYOUTS = ("xy-3d", "4panel", "xy", "3d")
PANES = {"xy-3d": ("xy", "3d"), "4panel": ("xy", "xz", "3d", "yz"),
         "xy": ("xy",), "3d": ("3d",), "xz": ("xz",), "yz": ("yz",)}
AXIS_RGB = ((255, 0, 0), (0, 255, 0), (0, 0, 255))     # x, y, z lines (NG colours)
BOUNDS_RGB = (255, 255, 0)                                  # default annotations (volume bounds)
IDENTITY = [0.0, 0.0, 0.0, 1.0]
CLICK_SLOP_PX = 4
COARSEST_LOD = 2            # the level a mesh is first shown at (0 = full)


def default_settings() -> dict[str, Any]:
    return {
        "image": {"visible": True, "opacity": 1.0},
        "segmentation": {"visible": True, "selectedAlpha": 0.5, "notSelectedAlpha": 0.0,
                         "saturation": 1.0, "objectAlpha": 1.0, "meshes": True,
                         "hideSegmentZero": True, "hoverHighlight": True,
                         "colorSeed": 0, "segmentColors": {}, "multicutOpacity": 0.3,
                         "ignoreSegmentInteractions": False, "sliceResolution": 1,
                         "pathColor": "#ffff00", "pathPrecision": False, "meshResolution": "full",
                         "skeletons": True},
        # FlyWire defaults: unfilled yellow points, no segment linking.
        "annotation": {"fillOpacity": 0.0, "color": "#ffff00", "selectSegmentsOnImport": False,
                       "bracketShowsSegmentation": False, "selectionShowsSegmentation": False},
        "showSlices": True, "showAxisLines": True, "showScaleBar": True, "orthographic": False,
        "lightBackground": False, "showDefaultAnnotations": False,
    }


def merge_settings(given) -> dict[str, Any]:
    """Defaults overlaid with `given` (a saved state may predate a setting)."""
    out = default_settings()
    for k, v in (given or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    return out


def visible(segments) -> list[str]:
    return [str(s) for s in segments if not str(s).startswith("!")]


# ---------------------------------------------------------------------------
# quaternions ([x, y, z, w], Neuroglancer order)

def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz]


def quat_axis(axis, angle):
    s = math.sin(angle / 2)
    return [axis[0] * s, axis[1] * s, axis[2] * s, math.cos(angle / 2)]


def quat_norm(q):
    n = math.sqrt(sum(c * c for c in q)) or 1.0
    return [c / n for c in q]


def quat_mat(q) -> np.ndarray:
    x, y, z, w = quat_norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def snap_quat(q):
    """Nearest axis-aligned orientation (Neuroglancer's `z` snap)."""
    m = quat_mat(q)
    out = np.zeros((3, 3))
    used = set()
    for col in range(3):
        order = np.argsort(-np.abs(m[:, col]))
        row = next(int(r) for r in order if int(r) not in used)
        used.add(row)
        out[row, col] = np.sign(m[row, col]) or 1.0
    if np.linalg.det(out) < 0:
        out[:, 2] *= -1
    t = np.trace(out)
    if t > -0.999:
        w = math.sqrt(max(0.0, 1 + t)) / 2
        return quat_norm([(out[2, 1] - out[1, 2]) / (4 * w), (out[0, 2] - out[2, 0]) / (4 * w),
                          (out[1, 0] - out[0, 1]) / (4 * w), w])
    i = int(np.argmax(np.diag(out)))
    v = [0.0, 0.0, 0.0]
    v[i] = 1.0
    return quat_axis(v, math.pi)


def _is_hex(v) -> bool:
    try:
        return isinstance(v, str) and len(v) == 7 and v[0] == "#" and int(v[1:], 16) >= 0
    except ValueError:
        return False


def _hex_rgb(v: str) -> tuple[int, int, int]:
    return int(v[1:3], 16), int(v[3:5], 16), int(v[5:7], 16)


def _dim(gray: np.ndarray, opacity) -> np.ndarray:
    return gray if opacity == 1 else (gray * float(opacity)).astype(np.uint8)


def _blend(gray: np.ndarray, gidx: np.ndarray, premul: list, alphas: list) -> np.ndarray:
    """gray*(1-a) + premultiplied rgb per pixel, from palette entries gidx.
    One gather of a packed little-endian word (r, g, b, 255*(1-a)), then
    single-channel integer maths; the float version gathered 16 bytes a pixel
    and was most of a drag frame. Everything is floored, so per byte
    rgb + shade <= 255*a + 255*(1-a) and the packed add never carries."""
    rgb = np.floor(np.concatenate(premul)).clip(0, 255).astype(np.uint32)
    inv = np.floor(255.0 * (1 - np.concatenate(alphas))).clip(0, 255).astype(np.uint32)
    lut = rgb[:, 0] | (rgb[:, 1] << 8) | (rgb[:, 2] << 16) | (inv << 24)
    px = lut[gidx]
    t = (px >> 24).astype(np.uint16)
    t *= gray
    t //= 255                                   # floor(gray * inv / 255)
    px &= 0xFFFFFF
    px += t.astype(np.uint32) * 0x010101
    return px.astype("<u4", copy=False).view(np.uint8).reshape(gidx.shape + (4,))[..., :3].copy()


# ---------------------------------------------------------------------------


class Pane:
    """A data panel as the client lays it out: CSS size and render scale."""

    def __init__(self, name: str):
        self.name = name
        self.css = (1, 1)
        self.scale = 1.0
        self.seq = 0
        self.inflight = 0
        self.slice_rgb = None          # last composed slice (no overlays), for the 3D plane
        self.last_frame = 0.0          # monotonic time of the last frame sent

    @property
    def px(self) -> tuple[int, int]:
        return (max(1, int(round(self.css[0] * self.scale))),
                max(1, int(round(self.css[1] * self.scale))))

    @property
    def axis(self) -> str | None:
        return self.name if self.name in AXES else None


class Recorder:
    """Every input, command, state change and edit, one JSON object per line."""

    def __init__(self, path: str, frames_dir: str | None = None):
        self._f = open(path, "a", encoding="utf-8", buffering=1)
        self.frames_dir = frames_dir
        if frames_dir:
            os.makedirs(frames_dir, exist_ok=True)
        self.t0 = time.monotonic()

    def write(self, kind: str, **data) -> None:
        rec = {"t": time.time(), "mono": round(time.monotonic() - self.t0, 4), "kind": kind, **data}
        self._f.write(json.dumps(rec, default=str) + "\n")

    def frame(self, pane: str, seq: int, jpeg: bytes) -> None:
        if self.frames_dir:
            with open(os.path.join(self.frames_dir, f"{pane}_{seq:07d}.jpg"), "wb") as f:
                f.write(jpeg)

    def close(self) -> None:
        self._f.close()


def make_edits(spec: dict[str, Any], mode: str, token: str | None = None):
    """LocalEdits (sandboxed, default) or RemoteEdits (writes to the server;
    only for a dataset marked writable, i.e. FlyWire's Sandbox)."""
    from cloudvolume import CloudVolume

    from ..chunkedgraph import ChunkedGraph
    from ..geometry import ChunkGeometry
    from ..local import LocalEdits
    from ..remote import RemoteEdits

    remote = mode == "remote"
    if remote and not spec.get("writable"):
        raise ValueError(f"{spec['title']} is read-only; use local (sandboxed) edits")
    if spec.get("graph_tables"):                       # the offline demo
        from .. import demo
        return LocalEdits(demo.DemoGraph.load(spec["graph_tables"]), demo.GEOM)
    graph = ChunkedGraph.from_source(spec["seg"], token, allow_writes=remote)
    if cache.root() is not None and not remote:
        from ..cached_graph import CachedGraph
        graph = CachedGraph(graph, spec["seg"], frozen=bool(spec.get("frozen")))
    cv = CloudVolume(spec["seg"].replace("middleauth+", ""), use_https=True, progress=False)
    geom = ChunkGeometry.from_cloudvolume(cv)
    return RemoteEdits(graph, geom) if remote else LocalEdits(graph, geom)


class Viewer:
    """The engine. `post(msg)` from any thread; frames and UI snapshots go to
    the `sink` callback (from the engine thread)."""

    def __init__(self, dataset: str = "public", edits: str = "local", *,
                 state: dict[str, Any] | None = None, record: str | None = None,
                 record_frames: str | None = None, fetch_workers: int | None = None,
                 jpeg_quality: int = 90, edits_backend=None, tile_budget_mb: int = 1024,
                 static_roots: bool = False, prefetch_edits: bool = True,
                 mesh_budget_mb: int = 1024, mesh_slots: int = 64):
        if dataset not in DATASETS:
            raise ValueError(f"dataset must be one of {sorted(DATASETS)}")
        self.dataset_key = dataset
        self.spec = DATASETS[dataset]
        self.edit_mode = edits
        self._edits_backend = edits_backend
        self._start_state = state
        self.recorder = Recorder(record, record_frames) if record else None
        cpus = os.cpu_count() or 4
        self._fetch_workers = fetch_workers or max(2, min(6, cpus // 2))
        self.jpeg_quality = int(jpeg_quality)
        self._tile_budget = int(tile_budget_mb) << 20
        # static_roots: tint the cross-sections from the dataset's static
        # root-id volume while nothing needs supervoxels (see _seg_layer).
        # prefetch_edits: warm every selected segment's graph for a later cut.
        # Meshes on the GPU: up to `mesh_slots` at once within `mesh_budget_mb`
        # (enforced: the least recently drawn give way). The driver mirrors
        # this storage in host memory, so it bounds both.
        self._mesh_budget = int(mesh_budget_mb) << 20
        self._mesh_slots = int(mesh_slots)
        self._want_static_roots = bool(static_roots)
        self._prefetch_edits = bool(prefetch_edits)
        self.sink: Callable[[str, Any], None] | None = None
        self._inbox: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._running = False
        self.ready = threading.Event()
        self.error: str | None = None

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._run, name="viewer-engine", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        self._inbox.put(None)
        if self._thread is not None:
            self._thread.join(timeout=10)
        if self.recorder is not None:
            self.recorder.close()

    def post(self, msg: dict[str, Any]) -> None:
        self._inbox.put(msg)

    def _emit(self, kind: str, payload) -> None:
        if self.sink is not None:
            try:
                self.sink(kind, payload)
            except Exception as e:  # noqa: BLE001 - a dropped client must not kill the engine
                logger.debug("sink failed: %s", e)

    def _record(self, kind: str, **data) -> None:
        if self.recorder is not None:
            self.recorder.write(kind, **data)

    # ------------------------------------------------------------------ setup (engine thread)

    def _setup(self) -> None:
        from ...simulator.em import Source, worker_mesh_warm
        from ...simulator.render3d import MeshRenderer

        spec = self.spec
        if spec.get("demo"):
            from .. import demo
            spec = self.spec = {**spec, **demo.ensure()}
        self.voxel_nm = np.asarray(spec["voxel_nm"], dtype=np.float64)
        self.canonical_nm = float(self.voxel_nm.min())
        self.source = Source(DatasetSpec(em_url=spec["em"], seg_url=spec["seg"],
                                         voxel_nm=tuple(spec["voxel_nm"]), mesh_url=spec["mesh"]))
        self.scales = {"image": read_scales(spec["em"], "image")[spec.get("em_min_mip", 0):],
                       "segmentation": read_scales(spec["seg"], "segmentation")}
        self._mip_offset = {"image": spec.get("em_min_mip", 0), "segmentation": 0}
        layers = {"image": (spec["em"], "image"), "segmentation": (spec["seg"], "segmentation")}
        self._static_roots = bool(self._want_static_roots and spec.get("static_seg"))
        if self._static_roots:
            self.scales["roots"] = read_scales(spec["static_seg"], "segmentation")
            self._mip_offset["roots"] = 0
            layers["roots"] = (spec["static_seg"], "segmentation")
        ctx = multiprocessing.get_context("spawn")
        self._tile_pool = ProcessPoolExecutor(self._fetch_workers, mp_context=ctx)
        self.tiles = TileCache(self._tile_pool, layers,
                               max_inflight=3 * self._fetch_workers, budget_bytes=self._tile_budget)
        self._mesh_pool = ProcessPoolExecutor(2, mp_context=ctx)
        for _ in range(2):
            self._mesh_pool.submit(worker_mesh_warm, self.source)
        self.gl_error = None
        try:
            self.gl = MeshRenderer(64, 64, mesh_budget_bytes=self._mesh_budget,
                                   mesh_slots=self._mesh_slots, strict_budget=True)
            logger.info("viewer GL: %s", self.gl.ctx.info.get("GL_RENDERER"))
        except Exception as e:  # noqa: BLE001 - the 2D panes and edits work without GL
            # No OpenGL 3.3 (a VM, Remote Desktop, or a missing driver):
            # proofread in 2D; the 3D pane says why it is empty.
            self.gl = None
            self.gl_error = (f"3D view unavailable: no OpenGL 3.3 ({e}). Update the graphics "
                             "driver; on Linux without a GPU, install Mesa (libegl1, "
                             "libgl1-mesa-dri). Proofreading in 2D still works.")
            logger.warning(self.gl_error)
        self.edits = self._edits_backend or make_edits(spec, self.edit_mode)
        self.session = ProofreadingSession(self.edits)
        self._edit_pool = ThreadPoolExecutor(1, thread_name_prefix="viewer-edit")
        self._edit_fut = None
        self._io_pool = ThreadPoolExecutor(2, thread_name_prefix="viewer-io")
        self._pick_em = None
        self._sv_volume = None           # supervoxel volume handle for point picks (static_roots)
        self._root_volumes: dict = {}    # level -> static root volume handle, for point picks

        st = {"position": [0.0, 0.0, 0.0], "crossSectionScale": 1.0, "projectionScale": 20000.0,
              "projectionOrientation": list(IDENTITY), "crossSectionOrientation": list(IDENTITY),
              "layout": "xy-3d", "segments": [],
              "annotations": [], **copy.deepcopy(spec["start"])}
        st.update(copy.deepcopy(self._start_state or {}))
        st["settings"] = merge_settings(st.get("settings"))
        self.state = st
        self.panes: dict[str, Pane] = {n: Pane(n) for n in ("xy", "xz", "yz", "3d")}
        self._dirty: set[str] = set(self.panes)
        self._ui_dirty = True
        self._last_ui = 0.0
        self.status = ("", 0.0)
        self.cursor_nm = None
        self.hover = None                # (sv, root) under the cursor
        self._hover_pane = None
        self._drag = None
        self._tool = None                # armed Ctrl+click tool: "multicut" | "path" | "annotation"
        self._history: list[dict] = []
        self._future: list[dict] = []
        self._committed = self._snapshot()
        self._changed_at = 0.0
        self._mesh_futs: dict[str, tuple[int, Any]] = {}
        self._mesh_coarse: set[str] = set()
        self._mesh_level: dict[str, int] = {}     # level of detail of each mesh on the GPU
        self._mesh_zmax: dict[str, float] = {}    # highest z (voxels) of each mesh that has loaded
        self._mesh_failed: dict[str, float] = {}
        self._tile_roots: dict = {}       # seg tile key -> (edits version, roots)
        self._roots_pending: dict = {}    # seg tile key -> mapping future
        self._map_wanted: dict = {}       # seg tile key -> palette, to be asked for together
        self._busy: str | None = None
        self._loading = None
        self._last_prefetch = 0.0
        self._last_input = 0.0
        self._input_pane: str | None = None   # the pane the latest pointer input went to
        self._selected_annotation = None  # Ctrl+right-click
        self._prefetch_key = None
        self._view_pals = {}             # slice pane -> {tile key: palette} drawn last frame
        self._missing: dict = {}         # (pane, layer) -> tiles of the view not loaded yet
        self._ahead = None               # a state being loaded ahead of its use (prefetch_state)
        self._ahead_roots: dict = {}     # its seg tile key -> mapping future, or True once mapped
        self._preview = None             # (points key, edits version, sides fn, per-tile cache)
        self.perf: dict[str, float] = {}
        self.deleted_layers: list[str] = []
        self._record("start", dataset=self.dataset_key, edits=self.edit_mode, state=self.state)

    # ------------------------------------------------------------------ loop

    def _run(self) -> None:
        try:
            self._setup()
        except Exception as e:  # noqa: BLE001 - reported to the client
            logger.exception("viewer setup failed")
            self.error = f"{type(e).__name__}: {e}"
            self.ready.set()
            self._emit("ui", {"error": self.error})
            return
        self.ready.set()
        try:
            self._loop()
        finally:
            self.close()

    def close(self) -> None:
        """Release the worker processes and the GL context. Call it on the
        thread that ran `_setup` (the GL context belongs to it)."""
        for name in ("_tile_pool", "_mesh_pool", "_edit_pool", "_io_pool"):
            pool = getattr(self, name, None)
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)
                setattr(self, name, None)
        if getattr(self, "gl", None) is not None:
            try:
                self.gl.close()
            except Exception:  # noqa: BLE001 - the process may be exiting
                logger.debug("GL close failed", exc_info=True)
            self.gl = None

    def _loop(self) -> None:
        frame_interval = 1 / 60
        last_frame = 0.0
        while self._running:
            timeout = 0.005 if (self._dirty or self.tiles.pending() or self._mesh_futs) else 0.05
            msgs = []
            try:
                m = self._inbox.get(timeout=timeout)
                msgs.append(m)
                while True:
                    msgs.append(self._inbox.get_nowait())
            except queue.Empty:
                pass
            for m in msgs:
                if m is None:
                    return
                try:
                    self._handle(m)
                except Exception as e:  # noqa: BLE001 - one bad message must not kill the viewer
                    logger.exception("message %r failed", m)
                    self._set_status(f"Error: {type(e).__name__}: {e}")
            try:
                self._poll()
                loading = (self.tiles.pending(), len(self._mesh_futs), self.tiles.failures)
                if loading != self._loading:
                    self._loading = loading
                    self._ui_dirty = True
                now = time.monotonic()
                if self._dirty and now - last_frame >= frame_interval:
                    self._render_dirty()
                    last_frame = now
                self._commit_history(now)
                if now - self._last_prefetch > 0.5:
                    self._last_prefetch = now
                    self._prefetch_visible()
                    self._prefetch_ahead()
                if self._ui_dirty and now - self._last_ui > 1 / 30:
                    self._emit("ui", self.ui())
                    self._ui_dirty = False
                    self._last_ui = now
            except Exception as e:  # noqa: BLE001
                logger.exception("engine tick failed")
                self._set_status(f"Error: {type(e).__name__}: {e}")
                time.sleep(0.05)

    def _touch(self, panes=None) -> None:
        self._dirty |= set(panes or self.panes)
        self._ui_dirty = True
        self._changed_at = time.monotonic()

    def _set_status(self, text: str) -> None:
        self.status = (text, time.time())
        self._ui_dirty = True
        if text:
            self._record("status", text=text)

    # ------------------------------------------------------------------ messages

    def _handle(self, m: dict[str, Any]) -> None:
        t = m.get("t")
        if t == "ack":
            p = self.panes.get(m.get("pane"))
            if p is not None:
                p.inflight = max(0, p.inflight - 1)
            return
        if t in ("move", "wheel", "key", "down"):
            self._last_input = time.monotonic()
            self._input_pane = m.get("pane") if t != "key" else None
        if t == "move":                    # the bulk of a recording: keep it compact
            self._record("move", pane=m.get("pane"), x=m.get("x"), y=m.get("y"),
                         b=m.get("buttons", 0), s=int(bool(m.get("shift"))))
        else:
            self._record("input", **m)
        if t == "resize":
            for name, (w, h) in m.get("panes", {}).items():
                if name in self.panes:
                    self.panes[name].css = (max(1, int(w)), max(1, int(h)))
                    self.panes[name].scale = float(m.get("scale", 1.0))
                    self.panes[name].inflight = 0
            self._touch()
        elif t == "hello":
            for p in self.panes.values():
                p.inflight = 0
            self._touch()
        elif t in ("down", "up", "move", "dblclick", "wheel", "leave"):
            self._mouse(m)
        elif t == "key":
            self._key(m)
        elif t == "cmd":
            self._command(m.get("name"), m.get("args") or {})

    # ------------------------------------------------------------------ geometry

    @property
    def layout_panes(self) -> tuple[str, ...]:
        return PANES.get(self.state["layout"], PANES["xy-3d"])

    def pos_nm(self) -> np.ndarray:
        return np.asarray(self.state["position"], dtype=np.float64) * self.voxel_nm

    def _bounds_nm(self):
        """(lo, hi) nm of the segmentation volume, or None."""
        s = (self.scales.get("segmentation") or [None])[0]
        if s is None:
            return None
        res = np.asarray(s.resolution, dtype=np.float64)
        return np.asarray(s.lo) * res, np.asarray(s.hi) * res

    def set_pos_nm(self, nm) -> None:
        self.state["position"] = [float(v) for v in np.asarray(nm, dtype=np.float64) / self.voxel_nm]
        self._touch()

    def px_nm(self, pane: Pane) -> float:
        """nm per RENDERED pixel of a slice pane."""
        return float(self.state["crossSectionScale"]) * self.canonical_nm / pane.scale

    def oblique(self) -> bool:
        """Whether the cross-sections are rotated off the volume axes."""
        q = self.state.get("crossSectionOrientation") or IDENTITY
        return abs(abs(float(q[3])) - 1.0) > 1e-9

    def basis(self, pane: Pane):
        """(U, V, N): world directions of a slice pane's screen right, screen
        down and normal, under the cross-section orientation."""
        u, v, w = AXES[pane.axis]
        eye = np.eye(3)
        if not self.oblique():
            return eye[u], eye[v], eye[w]
        r = quat_mat(self.state["crossSectionOrientation"])
        return r @ eye[u], r @ eye[v], r @ eye[w]

    def _rotate_sections(self, pane: Pane, local_axis: int, angle: float) -> None:
        """Rotate every cross-section about one of this pane's own axes (0 =
        screen right, 1 = screen down, 2 = normal), as Neuroglancer does."""
        axis = self.basis(pane)[local_axis]
        q = self.state.get("crossSectionOrientation") or IDENTITY
        self.state["crossSectionOrientation"] = quat_norm(quat_mul(quat_axis(axis, angle), q))
        self._touch()

    def slice_world_nm(self, pane: Pane, x_css: float, y_css: float) -> np.ndarray:
        U, V, _ = self.basis(pane)
        s = float(self.state["crossSectionScale"]) * self.canonical_nm
        return (self.pos_nm() + (x_css - pane.css[0] / 2) * s * U
                + (y_css - pane.css[1] / 2) * s * V)

    def slice_screen(self, pane: Pane, p_nm, half_nm: float | None = None):
        """(x, y) css pixels of a world point in a slice pane, or None when it
        lies more than `half_nm` (default half a section) off the plane."""
        U, V, N = self.basis(pane)
        rel = np.asarray(p_nm, dtype=np.float64) - self.pos_nm()
        half = self.voxel_nm[AXES[pane.axis][2]] / 2 if half_nm is None else half_nm
        if abs(float(rel @ N)) > half:
            return None
        s = float(self.state["crossSectionScale"]) * self.canonical_nm
        return pane.css[0] / 2 + float(rel @ U) / s, pane.css[1] / 2 + float(rel @ V) / s

    # ------------------------------------------------------------------ mouse

    def _mouse(self, m: dict[str, Any]) -> None:
        t = m["t"]
        pane = self.panes.get(m.get("pane"))
        if t == "leave":
            self._hover_pane = None
            self.cursor_nm = None
            self._set_hover(None)
            return
        if pane is None:
            return
        x, y = float(m.get("x", 0)), float(m.get("y", 0))
        ctrl, shift, alt = bool(m.get("ctrl")), bool(m.get("shift")), bool(m.get("alt"))
        if t == "move":
            self._hover_pane = pane.name
            self._mouse_move(pane, x, y, m)
            return
        if t == "wheel":
            self._wheel(pane, x, y, float(m.get("dy", 0)), ctrl, shift, alt)
            return
        if t == "dblclick":
            if not ctrl and not shift:
                self._select_at(pane, x, y)
            return
        button = int(m.get("button", 0))
        if t == "down":
            if button == 2:
                ann = self._annotation_at(pane, x, y) if ctrl else None
                if ctrl and alt:
                    if ann is not None:
                        self.state["annotations"].pop(ann)
                        self._selected_annotation = None
                        self._set_status("Annotation deleted.")
                        self._touch()
                elif ctrl:
                    self._select_annotation(ann, move=False)
                else:
                    self._move_to(pane, x, y)
                return
            if button == 0:
                self._drag = {"pane": pane.name, "x0": x, "y0": y, "x": x, "y": y,
                              "moved": False, "ctrl": ctrl, "shift": shift, "alt": alt,
                              # Alt+drag on an annotation moves it
                              "annotation": self._annotation_at(pane, x, y) if alt else None}
            return
        if t == "up" and button == 0 and self._drag is not None:
            d = self._drag
            if d["pane"] == pane.name:
                # The release point ends the drag even if the last move
                # before it never arrived.
                self._mouse_move(pane, x, y, {"buttons": 1, "shift": shift})
            self._drag = None
            if not d["moved"] and d["pane"] == pane.name:
                self._click(pane, x, y, d["ctrl"], d["shift"], d["alt"])

    def _mouse_move(self, pane: Pane, x: float, y: float, m) -> None:
        d = self._drag
        if d is not None and int(m.get("buttons", 0)) & 1 and d["pane"] == pane.name:
            dx, dy = x - d["x"], y - d["y"]
            if not d["moved"] and math.hypot(x - d["x0"], y - d["y0"]) < CLICK_SLOP_PX:
                return
            d["moved"] = True
            d["x"], d["y"] = x, y
            if d.get("annotation") is not None and d["annotation"] < len(self.state["annotations"]):
                a = self.state["annotations"][d["annotation"]]
                p = self.slice_world_nm(pane, x, y) / self.voxel_nm
                a["point"] = [float(c) for c in p]
                self._touch([q for q in self.layout_panes if q != "3d"] + ["3d"])
                return
            shift = bool(m.get("shift"))
            if pane.axis is not None:
                if shift:
                    # Neuroglancer's slice-view Shift+drag: rotate about the
                    # pane's down axis by dx/4 and its right axis by dy/4 degrees.
                    self._rotate_sections(pane, 1, -dx / 4 * math.pi / 180)
                    self._rotate_sections(pane, 0, dy / 4 * math.pi / 180)
                else:
                    self._translate_slice(pane, dx, dy)
            elif shift:
                self._translate_3d(pane, dx, dy)
            else:
                self._rotate_3d(dx, dy)
            return
        if d is not None and not (int(m.get("buttons", 0)) & 1):
            self._drag = None
        if pane.axis is not None:
            self.cursor_nm = self.slice_world_nm(pane, x, y)
            if self._seg_layer() == "roots":
                self._set_hover_root(self._root_at(pane, x, y))
            else:
                self._set_hover(self._sv_at(pane, x, y))
        else:
            self.cursor_nm = None
            self._set_hover(None)
        self._ui_dirty = True

    def _set_hover(self, sv) -> None:
        if sv is None or not sv:
            new = None
        else:
            root = self._root_cached(sv)
            new = (int(sv), root)
        if new != self.hover:
            old_root = self.hover[1] if self.hover else None
            self.hover = new
            self._ui_dirty = True
            new_root = new[1] if new else None
            if new_root != old_root and self.state["settings"]["segmentation"]["hoverHighlight"]:
                self._touch([p for p in self.layout_panes if p != "3d"])
            if new is not None:
                pick = Pick(new[0], new[1] or 0, tuple(self.cursor_nm)) if self.cursor_nm is not None else None
                if pick is not None:
                    self.session.hover(pick)

    def _set_hover_root(self, root) -> None:
        """`_set_hover` when the segment is known but its supervoxel is not
        (static root tiles): the highlight follows; the edit hint has no
        supervoxel to warm."""
        new = (0, int(root)) if root else None
        if new != self.hover:
            old_root = self.hover[1] if self.hover else None
            self.hover = new
            self._ui_dirty = True
            if (new[1] if new else None) != old_root and self.state["settings"]["segmentation"]["hoverHighlight"]:
                self._touch([p for p in self.layout_panes if p != "3d"])

    def _root_cached(self, sv) -> int | None:
        if self.edits.resolvable([sv]):
            return int(self.edits.resolve([sv])[0]) or None
        self.edits.prefetch_supervoxels([sv])
        return None

    def _select_annotation(self, i, move: bool = True, bracket: bool = False) -> None:
        """Select annotation i (None clears); optionally move there and, per
        the Annotations tab, show only its linked segments."""
        anns = self.state.get("annotations", [])
        if i is None or not 0 <= i < len(anns):
            self._selected_annotation = None
        else:
            self._selected_annotation = i
            a = anns[i]
            if move:
                self.state["position"] = [float(c) for c in a["point"]]
            cfg = self.state["settings"]["annotation"]
            if a.get("segments") and cfg.get(
                    "bracketShowsSegmentation" if bracket else "selectionShowsSegmentation"):
                self.state["segments"] = [str(s) for s in a["segments"]]
        self._ui_dirty = True
        self._touch()

    def _annotation_at(self, pane: Pane, x: float, y: float, radius: float = 8.0) -> int | None:
        """Index of the point annotation drawn nearest (x, y) in a slice pane,
        within `radius` css pixels."""
        if pane.axis is None:
            return None
        best, best_d = None, radius
        for i, a in enumerate(self.state.get("annotations", [])):
            q = self.slice_screen(pane, np.asarray(a["point"], dtype=np.float64) * self.voxel_nm)
            if q is None:
                continue
            d = math.hypot(q[0] - x, q[1] - y)
            if d <= best_d:
                best, best_d = i, d
        return best

    def _translate_slice(self, pane: Pane, dx: float, dy: float) -> None:
        U, V, _ = self.basis(pane)
        s = float(self.state["crossSectionScale"]) * self.canonical_nm
        self.set_pos_nm(self.pos_nm() - (dx * U + dy * V) * s)

    def _rotate_3d(self, dx: float, dy: float) -> None:
        # Neuroglancer's perspective drag: rotateRelative about the view's
        # y axis by -dx/4 degrees and its x axis by dy/4 degrees.
        q = self.state["projectionOrientation"]
        q = quat_mul(q, quat_axis((0, 1, 0), -dx / 4 * math.pi / 180))
        q = quat_mul(q, quat_axis((1, 0, 0), dy / 4 * math.pi / 180))
        self.state["projectionOrientation"] = quat_norm(q)
        self._touch(["3d"])

    def _translate_3d(self, pane: Pane, dx: float, dy: float) -> None:
        r = quat_mat(self.state["projectionOrientation"])
        s = float(self.state["projectionScale"]) * self.canonical_nm / pane.css[1]
        self.set_pos_nm(self.pos_nm() - (r[:, 0] * dx + r[:, 1] * dy) * s)

    def _wheel(self, pane: Pane, x: float, y: float, dy: float, ctrl: bool, shift: bool, alt: bool) -> None:
        if dy == 0:
            return
        sign = 1 if dy > 0 else -1
        if pane.axis is None:
            # Perspective view: the wheel zooms.
            self.state["projectionScale"] = float(np.clip(
                self.state["projectionScale"] * math.exp(sign * 0.1), 10.0, 1e7))
            self._touch(["3d"])
            return
        if ctrl and not shift:
            # Zoom about the cursor: the point under it stays put.
            before = self.slice_world_nm(pane, x, y)
            self.state["crossSectionScale"] = float(np.clip(
                self.state["crossSectionScale"] * math.exp(sign * 0.1), 0.05, 512.0))
            after = self.slice_world_nm(pane, x, y)
            self.set_pos_nm(self.pos_nm() + before - after)
            return
        k = 1000 if (ctrl and shift and alt) else 100 if (ctrl and shift) else 10 if shift else 1
        self._step_pane(pane, 2, sign * k)

    def _step_pane(self, pane: Pane, local_axis: int, n: float) -> None:
        """Move n sections along a slice pane's right / down / normal axis."""
        if not self.oblique():
            self._step_axis(AXES[pane.axis][local_axis], n)
            return
        d = self.basis(pane)[local_axis]
        self.set_pos_nm(self.pos_nm() + d * n * float(self.voxel_nm[AXES[pane.axis][local_axis]]))

    def _step_axis(self, axis: int, n: float) -> None:
        pos = list(self.state["position"])
        pos[axis] = float(pos[axis]) + n
        self.state["position"] = pos
        self._touch()

    def _move_to(self, pane: Pane, x: float, y: float) -> None:
        if pane.axis is not None:
            self.set_pos_nm(self.slice_world_nm(pane, x, y))
            return
        hit = self._world_under_3d(pane, x, y, include_plane=True)
        if hit is not None:
            self.set_pos_nm(hit)

    # ------------------------------------------------------------------ picking

    def _seg_level(self, pane: Pane) -> int:
        return self._level("segmentation", pane)

    def _seg_layer(self) -> str:
        """The tiles the cross-sections' segmentation is drawn from.

        "segmentation" is the supervoxel volume, mapped to segments through
        the graph: exact under any edit, but a zoomed-out view holds hundreds
        of thousands of supervoxels and the graph server takes 10-40 s to map
        them (0.7 s at full resolution). With `static_roots` on a dataset
        that has a static export, "roots" is that export -- root ids per
        voxel, nothing to map, no graph server -- used whenever the picture
        does not depend on supervoxels: no split in the sandbox, no edit tool
        or multicut engaged, no shatter, sections not rotated. Whole-root
        merges are applied to it (`map_roots`). Coarse levels of the two
        volumes were downsampled separately, so they differ by a pixel at
        segment borders there."""
        if not self._static_roots or self.oblique():
            return "segmentation"
        s = self.session
        if (s.mode is not None or s.multicut.root is not None or s.path_points or self._tool
                or self.state["settings"]["segmentation"].get("shatter")
                or not hasattr(self.edits, "map_roots") or self.edits.has_splits()):
            return "segmentation"
        return "roots"

    def _root_at(self, pane: Pane, x: float, y: float) -> int | None:
        """Segment under a slice-pane point, from the static root tiles."""
        world = self.slice_world_nm(pane, x, y)
        u, v, w = AXES[pane.axis]
        scales = self.scales["roots"]
        for level in range(self._level("roots", pane), len(scales)):
            res = scales[level].resolution
            shp = tile_shape(res, u, v)
            iu, iv, iw = (int(math.floor(world[a] / res[a])) for a in (u, v, w))
            data = self.tiles.get(("roots", level, pane.axis, iw, iu // shp[0], iv // shp[1], shp))
            if data is None:
                continue
            pal, idx = data
            root = int(pal[idx[iv % shp[1], iu % shp[0]]])
            return int(self.edits.map_roots([root])[0]) or None
        return None

    def _root_point(self, pane: Pane, world_nm) -> int | None:
        """Segment at a point, read from the static root volume itself (one
        voxel, at the level the pane draws so the pick agrees with the tint)."""
        level = self._level("roots", pane)
        vol = self._root_volumes.get(level)
        if vol is None:
            from cloudvolume import CloudVolume

            vol = self._root_volumes[level] = CloudVolume(
                self.spec["static_seg"], mip=level, use_https=True, progress=False,
                fill_missing=True, bounded=False, cache=False)
        res = self.scales["roots"][level].resolution
        i = [int(math.floor(world_nm[a] / res[a])) for a in range(3)]
        root = int(np.asarray(vol[i[0]:i[0] + 1, i[1]:i[1] + 1, i[2]:i[2] + 1]).reshape(-1)[0])
        return int(self.edits.map_roots([root])[0]) or None

    def _sv_point(self, world_nm) -> int | None:
        """Supervoxel at a point, read from the supervoxel volume itself (one
        voxel): a pick made while the static root tiles are what is loaded."""
        if self._sv_volume is None:
            from cloudvolume import CloudVolume

            kw = dict(mip=0, use_https=True, progress=False, fill_missing=True, bounded=False, cache=False)
            if self.spec["seg"].startswith("graphene://"):
                kw["agglomerate"] = False
            self._sv_volume = CloudVolume(self.spec["seg"], **kw)
        res = self.scales["segmentation"][0].resolution
        i = [int(math.floor(world_nm[a] / res[a])) for a in range(3)]
        return int(np.asarray(self._sv_volume[i[0]:i[0] + 1, i[1]:i[1] + 1, i[2]:i[2] + 1]).reshape(-1)[0]) or None

    def _sv_at(self, pane: Pane, x: float, y: float) -> int | None:
        """Supervoxel under a slice-pane point, read from the loaded tiles (the
        one drawn there; Neuroglancer picks from what it rendered)."""
        world = self.slice_world_nm(pane, x, y)
        if self.oblique():
            scales = self.scales["segmentation"]
            for level in range(self._level_xy("segmentation", pane), len(scales)):
                groups = self._oblique_groups("segmentation", level, world[None, :])
                data = self.tiles.get(groups[0][0]) if groups else None
                if data is not None:
                    pal, idx = data
                    return int(pal[idx[groups[0][2][0], groups[0][3][0]]]) or None
            return None
        u, v, w = AXES[pane.axis]
        scales = self.scales["segmentation"]
        start = self._seg_level(pane)
        for level in range(start, len(scales)):
            res = scales[level].resolution
            shp = tile_shape(res, u, v)
            iu, iv, iw = (int(math.floor(world[a] / res[a])) for a in (u, v, w))
            key = ("segmentation", level, pane.axis, iw, iu // shp[0], iv // shp[1], shp)
            data = self.tiles.get(key)
            if data is None:
                continue
            pal, idx = data
            return int(pal[idx[iv % shp[1], iu % shp[0]]]) or None
        return None

    def _pick_slice(self, pane: Pane, x: float, y: float) -> Pick | None:
        sv = self._sv_at(pane, x, y)
        if not sv and self._static_roots:
            # The supervoxel tiles may not be loaded: the view was drawn from
            # the static roots until this tool was turned on.
            sv = self._sv_point(self.slice_world_nm(pane, x, y))
        if not sv:
            return None
        root = int(self.edits.resolve([sv])[0])
        if not root:
            return None
        return Pick(sv, root, tuple(float(c) for c in self.slice_world_nm(pane, x, y)))

    def _pick_em(self):
        if self._pick_em is None:
            from ...simulator.em import EMTiles

            self._pick_em = EMTiles(self.source)
        return self._pick_em

    def _pick_3d(self, pane: Pane, x: float, y: float) -> Pick | None:
        rid = self._segment_under_3d(pane, x, y)
        if rid is None:
            return None
        hit = self._world_under_3d(pane, x, y, include_plane=False)
        if hit is None:
            return None
        ids, centres = self._pick_em().segment_patch(hit, (24, 24, 4))
        if ids is None or not ids.any():
            return None
        uniq, inv = np.unique(ids, return_inverse=True)
        segs = self.edits.resolve(uniq)[inv.reshape(-1)]
        mine = np.nonzero(segs == np.uint64(int(rid)))[0]
        if not mine.size:
            return None
        k = mine[np.argmin(np.linalg.norm(centres[mine] - hit, axis=1))]
        return Pick(int(ids[k]), int(rid), tuple(float(c) for c in hit))

    def pick(self, pane: Pane, x: float, y: float) -> Pick | None:
        return self._pick_slice(pane, x, y) if pane.axis is not None else self._pick_3d(pane, x, y)

    def _camera(self, pane: Pane):
        from ...simulator.camera import projection_camera

        w, h = pane.px
        return projection_camera(self.pos_nm(), self.state["projectionOrientation"],
                                 float(self.state["projectionScale"]) * self.canonical_nm, w, h)

    def _depth(self, pane: Pane, ids, include_plane: bool):
        w, h = pane.px
        if self.gl is None:
            return np.ones((h, w), np.float32), np.eye(4), np.eye(4)
        self.gl.resize(w, h)
        self.gl.orthographic = bool(self.state["settings"].get("orthographic"))
        ext = self._plane_extent() if include_plane and self.state["settings"]["showSlices"] else None
        return self.gl.pick_depth(ids, self.pos_nm(), self.state["projectionOrientation"],
                                  float(self.state["projectionScale"]) * self.canonical_nm,
                                  plane_extent_nm=ext)

    def _window(self, depth, ix, iy, r=3):
        h, w = depth.shape
        y0, y1 = max(0, iy - r), min(h, iy + r + 1)
        x0, x1 = max(0, ix - r), min(w, ix + r + 1)
        win = depth[y0:y1, x0:x1]
        if win.size == 0 or not (win < 0.9999).any():
            return None
        yy, xx = np.unravel_index(np.argmin(win), win.shape)
        return float(win[yy, xx]), x0 + xx, y0 + yy

    def _world_under_3d(self, pane: Pane, x: float, y: float, include_plane: bool):
        ids = self._draw_ids()[0]
        depth, view, proj = self._depth(pane, ids, include_plane)
        ix, iy = int(x * pane.scale), int(y * pane.scale)
        got = self._window(depth, ix, iy)
        if got is None:
            return None
        d, px, py = got
        w, h = pane.px
        ndc = np.array([2 * (px + 0.5) / w - 1, 1 - 2 * (py + 0.5) / h, 2 * d - 1, 1.0])
        p = np.linalg.inv(proj @ view) @ ndc
        return p[:3] / p[3]

    def _segment_under_3d(self, pane: Pane, x: float, y: float) -> int | None:
        """The front-most visible segment's mesh under a 3D-pane point."""
        ix, iy = int(x * pane.scale), int(y * pane.scale)
        best, best_d = None, 0.9999
        for seg in visible(self.state["segments"]):
            ids = self._mesh_ids(seg)
            depth, _, _ = self._depth(pane, ids, False)
            got = self._window(depth, ix, iy)
            if got is not None and got[0] < best_d:
                best, best_d = int(seg), got[0]
        return best

    # ------------------------------------------------------------------ actions

    def _click(self, pane: Pane, x: float, y: float, ctrl: bool, shift: bool, alt: bool) -> None:
        s = self.session
        if ctrl and shift:
            pick = self.pick(pane, x, y)
            if pick is not None:
                self._refresh_mesh(pick.root)
            return
        if ctrl:
            if self._tool is None:
                self._set_status("Ctrl+click places a point for the armed tool "
                                 "(multicut: Set split point; Find Path: Select source and target).")
                return
            pick = self.pick(pane, x, y)
            if self._tool == "multicut":
                self._set_status(s.add_split_point(pick, self.state))
            elif self._tool == "path":
                self._set_status(s.add_path_point(pick, self.state))
            elif self._tool == "annotation":
                p = pick.position_nm if pick is not None else (
                    tuple(self.slice_world_nm(pane, x, y)) if pane.axis else None)
                if p is not None:
                    self.state["annotations"].append(
                        {"point": [float(c) for c in np.asarray(p) / self.voxel_nm],
                         "segments": [str(pick.root)] if pick is not None else []})
                    self._set_status("Point annotation added.")
            self._touch()
            return
        if s.mode is not None:
            if self._busy:
                self._set_status(f"{self._busy} in progress...")
                return
            pick = self.pick(pane, x, y)
            if pick is not None:
                self._prefetch_mesh(pick.root)
            if s.source is None or pick is None or not pick.root:
                _, msg, _ = s.pick(pick, self.state)
                self._set_status(msg)
                self._touch()
                return
            word = "Merge" if s.mode == "merge" else "Split"
            self._run_edit(word, lambda st: s.pick(pick, st))

    def _run_edit(self, word: str, fn) -> None:
        """Run a tool call that may block on the graph (a merge or cut) off the
        engine thread; its result is applied to the state current at the end."""
        self._busy = word
        self._set_status(f"{word} in progress...")
        snapshot = copy.deepcopy(self.state)
        t0 = time.monotonic()

        def job():
            return fn(snapshot)
        self._edit_fut = (word, t0, self._edit_pool.submit(job))

    def _select_at(self, pane: Pane, x: float, y: float) -> None:
        if self.state["settings"]["segmentation"].get("ignoreSegmentInteractions"):
            return
        if pane.axis is not None and self._seg_layer() == "roots":
            root = self._root_at(pane, x, y)
            if root is None:
                # Its tile has not landed (a view just jumped to): read the
                # one voxel, as the simulator backend selects -- there a click
                # is a point query, not a lookup in what happens to be drawn.
                root = self._root_point(pane, self.slice_world_nm(pane, x, y))
        elif pane.axis is not None:
            sv = self._sv_at(pane, x, y)
            if not sv:
                return
            root = int(self.edits.resolve([sv])[0])
        else:
            root = self._segment_under_3d(pane, x, y)
        if not root:
            return
        segs = [str(s) for s in self.state["segments"]]
        rid = str(root)
        if rid in segs:
            segs[segs.index(rid)] = "!" + rid
        elif "!" + rid in segs:
            segs[segs.index("!" + rid)] = rid
        else:
            segs.append(rid)
        self.state["segments"] = segs
        self._touch()

    def _toggle_tool(self, tool: str | None) -> None:
        self._tool = None if self._tool == tool else tool
        self._ui_dirty = True

    def _cancel(self) -> None:
        s = self.session
        if s.mode is not None:
            self._set_status(s.toggle(s.mode))
        self._tool = None
        self._ui_dirty = True

    # ------------------------------------------------------------------ keys

    def _key(self, m: dict[str, Any]) -> None:
        key = str(m.get("key", ""))
        code = str(m.get("code", ""))
        ctrl, shift, alt = bool(m.get("ctrl")), bool(m.get("shift")), bool(m.get("alt"))
        k = key.lower()
        pane = self.panes.get(self._hover_pane or "") or self.panes[self.layout_panes[0]]
        slice_pane = pane if pane.axis else self.panes["xy"]
        if ctrl and k == "z":
            self._command("redo_view" if shift else "undo_view", {})
        elif ctrl and k == "s" and not shift:
            self._command("shatter", {})
        elif ctrl and shift and k == "x":
            self._command("clear_segments", {})
        elif ctrl and k == "m" and not shift:
            # FlyWire's graph layer refuses merge-selected (Ctrl+M).
            self._set_status("Graph-enabled segmentation layers only support 2-point-merge.")
        elif ctrl and k in ("=", "+"):
            self._zoom(pane, -1)
        elif ctrl and k in ("-", "_"):
            self._zoom(pane, 1)
        elif ctrl:
            return
        elif k == "m":
            self._command("merge_mode", {})
        elif k == "c":
            self._command("cut_mode", {})
        elif k == "g":
            self._command("switch_group", {})
        elif k == "escape":
            self._cancel()
        elif code == "Space":
            self._command("cycle_layout", {"reverse": shift})
        elif code in ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"):
            lr = code in ("ArrowLeft", "ArrowRight")
            sign = -1 if code in ("ArrowLeft", "ArrowUp") else 1
            if shift and pane.axis is not None:
                # Rotate the cross-sections about the pane's down / right axis.
                self._rotate_sections(pane, 1 if lr else 0, sign * math.pi / 180 * 5)
            elif shift:
                self._rotate_about((0, 1, 0) if lr else (1, 0, 0), sign * math.pi / 180 * 5)
            else:
                self._step_pane(slice_pane, 0 if lr else 1, sign)
        elif code in ("Comma", "Period"):
            n = 1000 if (shift and alt and ctrl) else 10 if shift else 1
            self._step_pane(slice_pane, 2, -n if code == "Comma" else n)
        elif k == "z":
            if pane.axis is not None:          # snap the cross-sections to the volume axes
                self.state["crossSectionOrientation"] = snap_quat(
                    self.state.get("crossSectionOrientation") or IDENTITY)
                self._touch()
            else:
                self.state["projectionOrientation"] = snap_quat(self.state["projectionOrientation"])
                self._touch(["3d"])
        elif k in ("r", "e"):
            angle = (1 if k == "r" else -1) * math.pi / 180 * 5
            if pane.axis is not None:
                self._rotate_sections(pane, 2, angle)
            else:
                self._rotate_about((0, 0, 1), angle)
        elif k == "s":
            self._command("toggle", {"key": "showSlices"})
        elif k == "a":
            self._command("toggle", {"key": "showAxisLines"})
        elif k == "b":
            self._command("toggle", {"key": "showDefaultAnnotations" if shift else "showScaleBar"})
        elif k == "l":
            self._command("recolor", {})
        elif k == "i":
            self._command("seg_opacity", {"delta": -0.1})
        elif k == "u":
            self._command("seg_opacity", {"delta": 0.1})
        elif k == "x":
            self._set_status("")
        elif k == "o":
            self._command("toggle", {"key": "orthographic"})
        elif key in ("[", "]") and self.state.get("annotations"):
            n = len(self.state["annotations"])
            cur = self._selected_annotation
            if cur is None:
                i = 0 if key == "]" else n - 1
            else:
                i = (cur + (1 if key == "]" else -1)) % n
            self._select_annotation(i, bracket=True)
        elif key.isdigit() and key != "0":
            names = ["image", "segmentation"]
            i = int(key) - 1
            if i < len(names):
                self._command("layer_visible", {"layer": names[i]})

    def _zoom(self, pane: Pane, sign: int) -> None:
        if pane.axis is None:
            self.state["projectionScale"] = float(self.state["projectionScale"] * math.exp(sign * 0.3))
        else:
            self.state["crossSectionScale"] = float(np.clip(
                self.state["crossSectionScale"] * math.exp(sign * 0.3), 0.05, 512.0))
        self._touch()

    def _rotate_about(self, axis, angle) -> None:
        q = quat_mul(self.state["projectionOrientation"], quat_axis(axis, angle))
        self.state["projectionOrientation"] = quat_norm(q)
        self._touch(["3d"])

    # ------------------------------------------------------------------ commands (buttons)

    def _command(self, name: str, a: dict[str, Any]) -> None:
        s = self.session
        st = self.state
        seg = st["settings"]["segmentation"]
        if name == "merge_mode":
            self._set_status(s.toggle("merge"))
        elif name == "cut_mode":
            self._set_status(s.toggle("cut"))
        elif name == "split_point_tool":
            self._toggle_tool("multicut")
            self._set_status("Ctrl+click on a selected segment to set a split point."
                             if self._tool == "multicut" else "")
        elif name == "switch_group":
            self._set_status(s.switch_group())
        elif name == "multicut":
            if self._busy:
                self._set_status(f"{self._busy} in progress...")
                return
            self._run_edit("Multi-Cut", lambda snap: s.perform(snap))
        elif name == "abort":
            self._set_status(s.abort())
            if self._tool == "multicut":
                self._tool = None
        elif name == "split_preview":
            self._split_preview()
        elif name == "path_tool":
            self._toggle_tool("path")
            self._set_status("Ctrl+click two points of one segment: source, then target."
                             if self._tool == "path" else "")
        elif name == "find_path":
            self._find_path()
        elif name == "clear_path":
            self._set_status(s.clear_path())
        elif name == "annotation_tool":
            self._toggle_tool("annotation")
        elif name == "delete_annotation":
            i = int(a.get("index", -1))
            if 0 <= i < len(st["annotations"]):
                st["annotations"].pop(i)
                self._selected_annotation = None
        elif name == "select_annotation":
            self._select_annotation(int(a.get("index", -1)))
        elif name == "annotation_tags":
            i = int(a.get("index", -1))
            if 0 <= i < len(st["annotations"]):
                tags = [str(t).strip() for t in a.get("tags", []) if str(t).strip()]
                st["annotations"][i]["tags"] = list(dict.fromkeys(tags))
        elif name == "import_annotations":
            pick_segs = st["settings"]["annotation"].get("selectSegmentsOnImport")
            tags = a.get("tags") or []
            for j, p in enumerate(a.get("points", [])):
                segs = [str(x) for x in (p[3:] if len(p) > 3 else []) if str(x).isdigit()]
                ann = {"point": [float(c) for c in p[:3]], "segments": segs}
                if j < len(tags) and tags[j]:
                    ann["tags"] = [str(t) for t in tags[j]]
                st["annotations"].append(ann)
                if pick_segs:
                    for sid in segs:
                        if sid not in visible(st["segments"]):
                            st["segments"] = [x for x in st["segments"] if str(x).lstrip("!") != sid] + [sid]
        elif name == "shatter":
            seg["shatter"] = not seg.get("shatter", False)
            self._set_status(f"Shatter {'on' if seg['shatter'] else 'off'}.")
        elif name == "undo_edit":
            self._run_edit("Undo", lambda snap: s.undo(snap))
        elif name == "redo_edit":
            self._run_edit("Redo", lambda snap: s.redo(snap))
        elif name == "undo_view":
            self._undo_view()
            return
        elif name == "redo_view":
            self._redo_view()
            return
        elif name == "cycle_layout":
            cur = st["layout"]
            i = LAYOUTS.index(cur) if cur in LAYOUTS else 0
            st["layout"] = LAYOUTS[(i + (-1 if a.get("reverse") else 1)) % len(LAYOUTS)]
        elif name == "layout":
            if a.get("layout") in PANES:
                st["layout"] = a["layout"]
        elif name == "toggle":
            key = a.get("key")
            if key in ("showSlices", "showAxisLines", "showScaleBar", "orthographic", "lightBackground",
                       "showDefaultAnnotations"):
                st["settings"][key] = not st["settings"].get(key)
        elif name == "layer_visible":
            layer = a.get("layer")
            if layer in ("image", "segmentation"):
                cfg = st["settings"][layer]
                cfg["visible"] = not cfg["visible"] if "value" not in a else bool(a["value"])
        elif name == "delete_layer":
            layer = a.get("layer")
            if layer in ("image", "segmentation") and layer not in self.deleted_layers:
                self.deleted_layers.append(layer)
                st["settings"][layer]["visible"] = False
        elif name == "restore_layer":
            layer = a.get("layer")
            if layer in self.deleted_layers:
                self.deleted_layers.remove(layer)
                st["settings"][layer]["visible"] = True
        elif name == "set":
            self._set_setting(a.get("layer"), a.get("key"), a.get("value"))
        elif name == "seg_opacity":
            seg["selectedAlpha"] = float(np.clip(seg["selectedAlpha"] + float(a.get("delta", 0)), 0, 1))
        elif name == "recolor":
            seg["colorSeed"] = int(np.random.randint(0, 2 ** 31 - 1))
        elif name == "add_segments":
            for sid in a.get("ids", []):
                sid = str(sid).strip().lstrip("!")
                if sid.isdigit() and sid not in visible(st["segments"]):
                    st["segments"] = [x for x in st["segments"] if str(x).lstrip("!") != sid] + [sid]
        elif name == "remove_segment":
            sid = str(a.get("id"))
            st["segments"] = [x for x in st["segments"] if str(x).lstrip("!") != sid]
        elif name == "segment_visible":
            sid = str(a.get("id"))
            st["segments"] = [(sid if a.get("value") else "!" + sid) if str(x).lstrip("!") == sid else x
                              for x in st["segments"]]
        elif name == "all_visible":
            st["segments"] = [str(x).lstrip("!") if a.get("value") else "!" + str(x).lstrip("!")
                              for x in st["segments"]]
        elif name == "clear_segments":
            st["segments"] = []
        elif name == "segment_color":
            sid, col = str(a.get("id")), a.get("color")
            if col:
                seg["segmentColors"][sid] = col
            else:
                seg["segmentColors"].pop(sid, None)
        elif name == "set_position":
            p = a.get("position")
            if p and len(p) == 3:
                st["position"] = [float(c) for c in p]
        elif name == "set_state":
            new = a.get("state")
            if isinstance(new, dict):
                keep = st["settings"]
                st.clear()
                st.update(new)
                st["settings"] = merge_settings(st.get("settings") or keep)
                st.setdefault("annotations", [])
                st.setdefault("projectionOrientation", list(IDENTITY))
        elif name == "timestamp":
            self._set_timestamp(a.get("value"))
        elif name == "refresh_meshes":
            for sid in visible(st["segments"]):
                self._refresh_mesh(int(sid))
        elif name == "dismiss_status":
            self._set_status("")
        else:
            raise ValueError(f"unknown command {name!r}")
        self._touch()

    def _set_setting(self, layer, key, value) -> None:
        if layer == "image":
            cfg = self.state["settings"]["image"]
            if key == "opacity":
                cfg[key] = float(np.clip(float(value), 0, 1))
        elif layer == "segmentation":
            cfg = self.state["settings"]["segmentation"]
            if key in ("selectedAlpha", "notSelectedAlpha", "saturation", "objectAlpha", "multicutOpacity"):
                cfg[key] = float(np.clip(float(value), 0, 1))
            elif key in ("meshes", "skeletons", "hideSegmentZero", "hoverHighlight", "ignoreSegmentInteractions",
                         "pathPrecision"):
                cfg[key] = bool(value)
            elif key == "sliceResolution" and value in (1, 2, 4, 8):
                cfg[key] = int(value)
            elif key == "meshResolution" and value in ("full", "coarse"):
                cfg[key] = value
                if value == "coarse" and self.gl is not None:
                    # Swap resident full meshes for the coarse level.
                    for mid in self._draw_ids()[0]:
                        if (not self.edits.is_local(int(mid)) and self.gl.has_mesh(mid)
                                and mid not in self._mesh_coarse):
                            self._submit_mesh(mid, force=True)
            elif key == "pathColor" and _is_hex(value):
                cfg[key] = value
        elif layer == "annotation":
            cfg = self.state["settings"]["annotation"]
            if key == "fillOpacity":
                cfg[key] = float(np.clip(float(value), 0, 1))
            elif key in ("selectSegmentsOnImport", "bracketShowsSegmentation",
                         "selectionShowsSegmentation"):
                cfg[key] = bool(value)
            elif key == "color" and _is_hex(value):
                cfg[key] = value

    def _set_timestamp(self, value) -> None:
        ts = None if value in (None, "", 0) else float(value)
        self.edits.set_timestamp(ts)
        self._tile_roots.clear()
        self.session = ProofreadingSession(self.edits)
        if ts is None:
            self._set_status("Viewing the latest segmentation.")
        else:
            self._set_status(time.strftime("Viewing the segmentation as of %Y-%m-%d %H:%M:%S",
                                           time.localtime(ts)))
        self.state["timestamp"] = ts

    def _split_preview(self) -> None:
        red, blue = self.session.multicut.groups
        if not red or not blue:
            self._set_status("Split preview needs at least one red and one blue point.")
            return
        local = getattr(self.edits, "split_preview", None)           # LocalEdits
        server = getattr(getattr(self.edits, "graph", None), "split_preview", None)
        if local is None and server is None:
            self._set_status("Split preview is not available for this dataset.")
            return
        srcs, snks = [p.point for p in red], [p.point for p in blue]
        key, version = self._preview_key(), getattr(self.edits, "version", 0)

        def job(_snap):
            try:
                if local is not None:
                    sides, illegal = local(srcs, snks)
                else:
                    ccs, illegal = server(srcs, snks)
                    a, b = (np.asarray(c, dtype=np.uint64) for c in ccs[:2])

                    def sides(svids, a=a, b=b):
                        s = np.asarray(svids, dtype=np.uint64)
                        return np.where(np.isin(s, a), 1, np.where(np.isin(s, b), 2, 0)).astype(np.uint8)
            except Exception as e:  # noqa: BLE001
                return None, f"Split preview failed: {e}", None
            self._preview = (key, version, sides, {})
            return None, ("Split preview: illegal split, the red and blue points stay connected." if illegal
                          else "Split preview: red and blue show the two pieces."), None
        self._run_edit("Split preview", job)

    def _preview_key(self):
        red, blue = self.session.multicut.groups
        return tuple(p.sv for p in red), tuple(p.sv for p in blue)

    def _preview_sides(self, key, pal):
        """Preview piece (0/1/2) per palette entry while the preview still
        matches the multicut points and the segmentation."""
        pv = self._preview
        if pv is None:
            return None
        if pv[0] != self._preview_key() or pv[1] != getattr(self.edits, "version", 0):
            self._preview = None
            return None
        cache = pv[3]
        got = cache.get(key)
        if got is None:
            got = cache[key] = pv[2](pal)
        return got

    # ------------------------------------------------------------------ viewer-state history

    def _snapshot(self) -> dict[str, Any]:
        return copy.deepcopy({k: v for k, v in self.state.items() if k != "timestamp"})

    def _commit_history(self, now: float) -> None:
        """Neuroglancer groups rapid changes into one undo step: commit a
        snapshot once the state has been still for a moment."""
        if now - self._changed_at < 0.4:
            return
        snap = self._snapshot()
        if snap != self._committed:
            self._history.append(self._committed)
            self._history = self._history[-200:]
            self._future.clear()
            self._committed = snap
            self._record("state", state=snap)

    def _restore(self, snap) -> None:
        ts = self.state.get("timestamp")
        self.state = copy.deepcopy(snap)
        if ts is not None:
            self.state["timestamp"] = ts
        self._committed = copy.deepcopy(snap)
        self._touch()
        self._changed_at = 0.0

    def _undo_view(self) -> None:
        self._commit_history(float("inf"))
        if not self._history:
            return
        self._future.append(self._committed)
        self._restore(self._history.pop())

    def _redo_view(self) -> None:
        if not self._future:
            return
        self._history.append(self._committed)
        self._restore(self._future.pop())

    # ------------------------------------------------------------------ polling

    def _flush_mapping(self) -> None:
        """One mapping request for every tile drawn untinted since the last:
        a new view's tiles land together, and the graph server answers one
        large lookup much sooner than a dozen queued small ones."""
        if not self._map_wanted:
            return
        wanted, self._map_wanted = self._map_wanted, {}
        pals = list(wanted.values())
        fut = self.edits.resolve_async(pals[0] if len(pals) == 1 else np.unique(np.concatenate(pals)))
        for key in wanted:
            self._roots_pending[key] = fut

    def _poll(self) -> None:
        self._flush_mapping()
        landed = self.tiles.poll()
        if landed:
            names = {k[2] for k in landed}
            panes = [p for p in self.layout_panes if p in names]
            if panes and self.state["settings"]["showSlices"]:
                panes.append("3d")
            self._touch(panes)
        if self.tiles.starved and self.tiles.has_room():
            # A pane whose tiles did not fit under the in-flight cap asks again.
            panes = [p for p in self.layout_panes if p in self.tiles.starved]
            if panes:
                self._touch(panes)
        mapped = False
        for key in [k for k, f in self._roots_pending.items() if f.done()]:
            fut = self._roots_pending.pop(key)
            try:
                fut.result()
            except Exception as e:  # noqa: BLE001 - retried when next drawn
                logger.warning("supervoxel mapping failed: %s", e)
                self.tiles.failures += 1
                self.tiles.last_error = f"supervoxel mapping: {e}"
            mapped = True
        if mapped:
            self._touch([p for p in self.layout_panes])
        if self._edit_fut is not None and self._edit_fut[2].done():
            word, t0, fut = self._edit_fut
            self._edit_fut = None
            self._busy = None
            try:
                _, msg, result = fut.result()
            except Exception as e:  # noqa: BLE001
                msg, result = f"{word} failed: {type(e).__name__}: {e}", None
            if result is not None:
                self.state = apply_edit(self.state, result)
                self._record("edit", verb=word, result=asdict(result), seconds=time.monotonic() - t0)
                for r in result.added:
                    self._prefetch_mesh(int(r))
            self._set_status(msg)
            self._touch()
        if self._poll_meshes():
            self._touch(["3d"])

    # ------------------------------------------------------------------ meshes

    def _mesh_ids(self, segment) -> list[str]:
        """Meshes drawing a segment: a sandboxed merge of whole roots is drawn
        from its parts' own meshes, anything else is its own mesh."""
        sid = int(segment)
        if self.edits.is_local(sid):
            parts = self.edits.mesh_parts(sid)
            if parts["roots"] and not parts["l2"]:
                return [str(r) for r in parts["roots"]]
        return [str(sid)]

    def mesh_zmax(self, segment) -> float | None:
        """Highest z (voxel units, as `position`) of a segment whose mesh has
        loaded, else None; a finer level overwrites the coarse estimate."""
        zs = [self._mesh_zmax[m] for m in self._mesh_ids(segment) if m in self._mesh_zmax]
        return max(zs) if zs else None

    def _draw_ids(self):
        ids, colors = [], []
        if not (self.state["settings"]["segmentation"]["visible"]
                and self.state["settings"]["segmentation"]["meshes"]):
            return ids, colors
        for seg in visible(self.state["segments"]):
            col = self._color_of(int(seg))
            for mid in self._mesh_ids(seg):
                ids.append(mid)
                colors.append(col)
        return ids, colors

    def _prefetch_visible(self) -> None:
        """Warm the edit caches the way the env does: every visible segment's
        graph (a cut is then local work), and while an edit tool is on, the
        supervoxel detail of the view and the parents a split relabels."""
        edits, s = self.edits, self.session
        vis = [int(v) for v in visible(self.state["segments"])]
        tool_on = bool(s.mode or s.multicut.root is not None or s.path_points or self._tool)
        splitting = s.mode == "cut" or s.multicut.root is not None
        version = getattr(edits, "version", 0)
        box = None
        if tool_on and "xy" in self.layout_panes:
            pane = self.panes["xy"]
            lo = self.slice_world_nm(pane, 0, 0)
            hi = self.slice_world_nm(pane, *pane.css)
            dz = 2 * float(self.voxel_nm[2])
            lo[2] -= dz
            hi[2] += dz
            box = (lo, hi)
        key = (tuple(vis), tool_on, splitting, version,
               None if box is None else tuple(np.round(np.concatenate(box) / 1000).astype(int)))
        if key == self._prefetch_key:
            return
        self._prefetch_key = key
        try:
            if hasattr(edits, "prefetch_segment") and (self._prefetch_edits or tool_on):
                for sid in vis:
                    edits.prefetch_segment(sid)
            if box is not None and hasattr(edits, "prefetch_view"):
                for sid in vis:
                    edits.prefetch_view(sid, *box)
            pals = [p for d in self._view_pals.values() for p in d.values()]
            if splitting and vis and pals and hasattr(edits, "prefetch_parents"):
                roots = set()
                for sid in vis:
                    roots.update(edits.segment_base_roots(sid))
                svs = np.unique(np.concatenate(pals))
                edits.prefetch_parents(svs[svs != 0], roots)
        except Exception:  # noqa: BLE001 - warming is best effort
            logger.debug("prefetch failed", exc_info=True)

    def prefetch_state(self, state: dict[str, Any] | None) -> None:
        """Start loading what `state` will show -- its section tiles, their
        segment mapping and its meshes -- while the current view stays up, so
        a later `set_state` to it draws at once (an agent's next episode).
        None stops."""
        self._ahead_roots = {}
        if state is None:
            self._ahead = None
            self.tiles.want([], "ahead")
            return
        st = copy.deepcopy(state)
        st["settings"] = merge_settings(st.get("settings") or self.state["settings"])
        st.setdefault("crossSectionOrientation", list(IDENTITY))
        st.setdefault("layout", self.state["layout"])
        self._ahead = st

    def _prefetch_ahead(self) -> bool:
        """One tick of `prefetch_state`; True once everything it needs is loaded."""
        st = self._ahead
        if st is None:
            return True
        cur, self.state = self.state, st          # plan the tiles as that state will
        try:
            keys = []
            if not self.oblique():
                for name in self.layout_panes:
                    pane = self.panes[name]
                    if pane.axis is None:
                        continue
                    W, H = pane.px
                    for layer in ("image", "segmentation"):
                        if st["settings"][layer]["visible"]:
                            if layer == "segmentation":
                                layer = self._seg_layer()
                            plan, _ = self._plan(layer, self._level(layer, pane), pane, self.pos_nm(), W, H)
                            keys.extend(p[0] for p in plan)
        finally:
            self.state = cur
        missing = [k for k in keys if not self.tiles.has(k)]
        # The view on screen comes first: leave it a share of the fetch slots.
        self.tiles.want(missing, "ahead", spare=self._fetch_workers)
        ready = not missing
        unmapped = {}
        for k in keys:
            if k[0] != "segmentation" or self._ahead_roots.get(k) is True:
                continue
            data = self.tiles.get(k)
            if data is None:
                continue
            fut = self._ahead_roots.get(k)
            if fut is None:
                if self.edits.resolvable(data[0]):
                    self._ahead_roots[k] = True
                else:
                    unmapped[k] = data[0]
                    ready = False
            elif fut.done():
                self._ahead_roots[k] = True
            else:
                ready = False
        if unmapped:                                  # one request for all of them
            pals = list(unmapped.values())
            fut = self.edits.resolve_async(pals[0] if len(pals) == 1 else np.unique(np.concatenate(pals)))
            for k in unmapped:
                self._ahead_roots[k] = fut
        for seg in visible(st.get("segments", [])):
            for mid in self._mesh_ids(seg):
                self._submit_mesh(mid)
                if mid in self._mesh_futs:
                    ready = False
        return ready

    def _prefetch_mesh(self, root) -> None:
        for mid in self._mesh_ids(root):
            self._submit_mesh(mid)

    def _submit_mesh(self, mid: str, force: bool = False) -> None:
        if self.gl is None or mid in self._mesh_futs:
            return
        # Levels of detail run 0 (full) .. COARSEST_LOD. The settings pick the
        # level a mesh ends at; it is always FIRST shown at the coarsest one,
        # which for a large neuron is on screen in a fraction of the time (as
        # Neuroglancer and the simulator backend show it). Asking for the
        # final level at once left such a neuron out of the 3D view for many
        # seconds -- nothing to look at, and nothing for a click to land on.
        target = 1 if self.state["settings"]["segmentation"].get("meshResolution") == "coarse" else 0
        have = self._mesh_level.get(mid) if self.gl.has_mesh(mid) else None
        if have is not None and not force and have <= target:
            return
        if time.monotonic() - self._mesh_failed.get(mid, -1e9) < 30:
            return
        sid = int(mid)
        if self.edits.is_local(sid):
            parts = self.edits.mesh_parts(sid)
            if not parts["roots"] and not parts["l2"]:
                return
            bundles = self.edits.fragment_bundles(sid) if hasattr(self.edits, "fragment_bundles") else []
            fut = self._mesh_pool.submit(cache.cached_mesh_parts, self.source, parts["roots"], parts["l2"], 0, bundles)
            self._mesh_futs[mid] = (0, fut)
            return
        lod = COARSEST_LOD if have is None and not force else target
        self._mesh_futs[mid] = (lod, self._mesh_pool.submit(cache.cached_mesh, self.source, mid, lod))

    def _refresh_mesh(self, root) -> None:
        for mid in self._mesh_ids(root):
            fut = self._mesh_futs.pop(mid, None)
            if fut is not None:
                fut[1].cancel()
            self._mesh_failed.pop(mid, None)
            self._mesh_coarse.add(mid)       # forces a full-resolution refetch
            self._submit_mesh(mid, force=True)
        self._set_status(f"Refreshing mesh of {root}.")

    def _poll_meshes(self) -> bool:
        changed = False
        for mid in self._draw_ids()[0]:
            self._submit_mesh(mid)
        for mid, (lod, fut) in list(self._mesh_futs.items()):
            if not fut.done():
                continue
            del self._mesh_futs[mid]
            try:
                out = fut.result()
            except Exception as e:  # noqa: BLE001
                logger.warning("mesh %s failed: %s", mid, e)
                self._mesh_failed[mid] = time.monotonic()
                continue
            v, vn, f = out[:3]
            full = lod == 0 or (len(out) > 3 and bool(out[3]))     # the source may have fewer levels
            self.gl.load_mesh(mid, v, f, normals=vn, replace=True)
            self._mesh_level[mid] = 0 if full else lod
            if len(v):
                if len(self._mesh_zmax) > 50000:
                    self._mesh_zmax.clear()
                self._mesh_zmax[mid] = float(np.asarray(v)[:, 2].max()) / float(self.voxel_nm[2])
            if full:
                self._mesh_coarse.discard(mid)
            else:
                self._mesh_coarse.add(mid)
            changed = True
        return changed

    # ------------------------------------------------------------------ colours

    def _color_of(self, root: int) -> tuple[float, float, float]:
        seg = self.state["settings"]["segmentation"]
        hexcol = seg["segmentColors"].get(str(root))
        if hexcol:
            h = hexcol.lstrip("#")
            return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
        rgb = segment_colors([root], seg["colorSeed"])[0]
        k = seg["saturation"]
        return tuple(float(1 - k * (1 - c)) for c in rgb)

    def segment_hex(self, root: int) -> str:
        return "#" + "".join(f"{int(round(c * 255)):02x}" for c in self._color_of(root))

    # ------------------------------------------------------------------ slices

    def _res_factor(self) -> float:
        """The Rendering tab's slice resolution: 2 draws from data twice as coarse."""
        return float(self.state["settings"]["segmentation"].get("sliceResolution", 1))

    def _level(self, layer: str, pane: Pane) -> int:
        """The coarsest scale with at least one voxel per rendered pixel
        along the pane's horizontal axis (Neuroglancer's choice at its default
        render scale)."""
        u = AXES[pane.axis][0]
        px = self.px_nm(pane)
        best = 0
        for i, sc in enumerate(self.scales[layer]):
            if sc.resolution[u] <= px * self._res_factor() * 1.0001:
                best = i
        return best

    def _plan(self, layer: str, level: int, pane: Pane, pos_nm, W: int, H: int):
        """Tiles covering the pane at one scale: [(key, rows, cols, lv, lu)]
        with empty (out-of-volume) tiles left out."""
        sc = self.scales[layer][level]
        res = sc.resolution
        u, v, w = AXES[pane.axis]
        shp = tile_shape(res, u, v)
        px = self.px_nm(pane)
        iw = int(math.floor(pos_nm[w] / res[w]))
        if not (sc.lo[w] <= iw < sc.hi[w]):
            return [], shp
        cols = np.floor((pos_nm[u] + (np.arange(W) + 0.5 - W / 2) * px) / res[u]).astype(np.int64)
        rows = np.floor((pos_nm[v] + (np.arange(H) + 0.5 - H / 2) * px) / res[v]).astype(np.int64)
        tus, tvs = cols // shp[0], rows // shp[1]
        out = []
        ucut = np.flatnonzero(np.diff(tus)) + 1
        vcut = np.flatnonzero(np.diff(tvs)) + 1
        cu = np.split(np.arange(W), ucut)
        cv = np.split(np.arange(H), vcut)
        mip = level + self._mip_offset[layer]
        for rr in cv:
            tv = int(tvs[rr[0]])
            if (tv + 1) * shp[1] <= sc.lo[v] or tv * shp[1] >= sc.hi[v]:
                continue
            for cc in cu:
                tu = int(tus[cc[0]])
                if (tu + 1) * shp[0] <= sc.lo[u] or tu * shp[0] >= sc.hi[u]:
                    continue
                key = (layer, mip, pane.axis, iw, tu, tv, shp)
                out.append((key, slice(rr[0], rr[-1] + 1), slice(cc[0], cc[-1] + 1),
                            rows[rr] - tv * shp[1], cols[cc] - tu * shp[0]))
        return out, shp

    def _tile_lut(self, key, pal: np.ndarray):
        """(rgb float32 (n,3), alpha float32 (n,)) for a segmentation tile's
        palette under the current selection, edits and tools; None while its
        supervoxels are still being mapped."""
        version = getattr(self.edits, "version", 0)
        entry = self._tile_roots.get(key)
        if key[0] == "roots" and (entry is None or entry[0] != version):
            if len(self._tile_roots) > 20000:
                self._tile_roots.clear()
            entry = self._tile_roots[key] = (version, self.edits.map_roots(pal))    # root ids: nothing to ask
        if entry is None or entry[0] != version:
            if key in self._roots_pending or key in self._map_wanted:
                return None
            if not self.edits.resolvable(pal):
                # Never wait on the graph server in a frame: draw the tile
                # untinted until its mapping lands (_poll re-renders then).
                # Asked for with the frame's other tiles, in one request.
                self._map_wanted[key] = pal
                return None
            if len(self._tile_roots) > 20000:
                self._tile_roots.clear()
            entry = self._tile_roots[key] = (version, self.edits.resolve(pal))
        roots = entry[1]
        cfg = self.state["settings"]["segmentation"]
        vis = visible(self.state["segments"])
        vis_arr = np.asarray([int(s) for s in vis], dtype=np.uint64)
        mc = self.session.multicut
        sel = cfg["selectedAlpha"]
        if vis_arr.size:
            on = np.isin(roots, vis_arr)
            alpha = np.where(on, sel, cfg["notSelectedAlpha"]).astype(np.float32)
        else:
            on = np.ones(roots.shape, bool)       # empty selection shows every segment
            alpha = np.full(roots.shape, sel, np.float32)
        if cfg.get("shatter"):
            ids = np.where(on, pal, roots)
        else:
            ids = roots
        rgb = segment_colors(ids, cfg["colorSeed"]).astype(np.float32)
        k = cfg["saturation"]
        rgb = 1 - k * (1 - rgb)
        for sid, hexcol in cfg["segmentColors"].items():
            h = hexcol.lstrip("#")
            m = roots == np.uint64(int(sid))
            if m.any():
                rgb[m] = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
        if mc.root is not None:
            # Multicut view: surrounding segments fade; the chosen supervoxels
            # show red / blue, and after a preview, the pieces they would make.
            other = roots != np.uint64(mc.root)
            alpha[other] *= cfg["multicutOpacity"]
            sides = self._preview_sides(key, pal)
            if sides is not None:
                for k, col in ((1, (1.0, 0.45, 0.45)), (2, (0.45, 0.6, 1.0))):
                    m = sides == k
                    rgb[m] = col
                    alpha[m] = max(sel, 0.6)
            for group, col in ((mc.groups[0], (1, 0, 0)), (mc.groups[1], (0, 0, 1))):
                if group:
                    m = np.isin(pal, np.asarray([p.sv for p in group], dtype=np.uint64))
                    rgb[m] = col
                    alpha[m] = max(sel, 0.8)
        if (self.hover is not None and self.hover[1] and cfg["hoverHighlight"]
                and not cfg.get("ignoreSegmentInteractions")):
            m = roots == np.uint64(self.hover[1])
            if m.any():
                rgb[m] = 0.5 + 0.5 * rgb[m]
                alpha[m] = np.maximum(alpha[m], min(1.0, sel + 0.25))
        if cfg["hideSegmentZero"]:
            alpha[roots == 0] = 0
        return rgb, alpha

    # ------------------------------------------------------------------ rotated cross-sections

    def _level_xy(self, layer: str, pane: Pane) -> int:
        """`_level` for a rotated section, which samples the xy tiles."""
        px = self.px_nm(pane)
        best = 0
        for i, sc in enumerate(self.scales[layer]):
            if min(sc.resolution[0], sc.resolution[1]) <= px * self._res_factor() * 1.0001:
                best = i
        return best

    def _oblique_groups(self, layer: str, level: int, world: np.ndarray):
        """[(key, pixels, rows, cols)]: the xy tiles at one scale holding the
        points `world` (P, 3 nm), each with the indices of its points and
        their positions inside the tile. A rotated section crosses many z
        sections, so it samples each from that section's xy tile."""
        sc = self.scales[layer][level]
        res = np.asarray(sc.resolution, dtype=np.float64)
        vox = np.floor(world / res).astype(np.int64)
        inside = np.all((vox >= np.asarray(sc.lo)) & (vox < np.asarray(sc.hi)), axis=1)
        pix = np.flatnonzero(inside)
        if not pix.size:
            return []
        shp = tile_shape(sc.resolution, 0, 1)
        vv = vox[pix]
        tu, tv, iz = vv[:, 0] // shp[0], vv[:, 1] // shp[1], vv[:, 2]
        span = [int(a.max() - a.min() + 1) for a in (iz, tu, tv)]
        code = ((iz - iz.min()) * span[1] + (tu - tu.min())) * span[2] + (tv - tv.min())
        _, first, inv = np.unique(code, return_index=True, return_inverse=True)
        order = np.argsort(inv, kind="stable")
        bounds = np.cumsum(np.bincount(inv))[:-1]
        mip = level + self._mip_offset[layer]
        out = []
        for f, sel in zip(first, np.split(order, bounds)):
            a, b, z = int(tu[f]), int(tv[f]), int(iz[f])
            key = (layer, mip, "xy", z, a, b, shp)
            out.append((key, pix[sel], vv[sel, 1] - b * shp[1], vv[sel, 0] - a * shp[0]))
        return out

    def _oblique_layer(self, layer: str, pane: Pane, world: np.ndarray, wants: list, put) -> None:
        """Draw one layer of a rotated section: coarser scales under the
        finest wherever its tiles are still loading."""
        nlev = len(self.scales[layer])
        level = self._level_xy(layer, pane)
        fine = self._oblique_groups(layer, level, world)
        missing = [g for g in fine if not self.tiles.has(g[0])]
        passes = []
        if missing:
            for lv in range(min(nlev - 1, level + 3), level, -1):
                passes.append(self._oblique_groups(layer, lv, world))
            if passes:
                wants.extend(g[0] for g in passes[0] if not self.tiles.has(g[0]))
            wants.extend(g[0] for g in sorted(missing, key=lambda g: -len(g[1])))
        passes.append(fine)
        for groups in passes:
            for key, pix, rows, cols in groups:
                data = self.tiles.get(key)
                if data is not None:
                    put(key, data, pix, rows, cols)

    def _compose_oblique(self, pane: Pane) -> np.ndarray:
        W, H = pane.px
        U, V, _ = self.basis(pane)
        s = self.px_nm(pane)
        xs = (np.arange(W) + 0.5 - W / 2) * s
        ys = (np.arange(H) + 0.5 - H / 2) * s
        world = (self.pos_nm()[None, None, :] + ys[:, None, None] * V[None, None, :]
                 + xs[None, :, None] * U[None, None, :]).reshape(-1, 3)
        cfg = self.state["settings"]
        wants = []
        gray = np.zeros(H * W, dtype=np.uint8)
        if cfg["image"]["visible"]:
            def put_image(key, data, pix, rows, cols):
                gray[pix] = data[rows, cols]
            self._oblique_layer("image", pane, world, wants, put_image)
        base = _dim(gray, cfg["image"]["opacity"])
        if not cfg["segmentation"]["visible"]:
            self.tiles.want(wants, pane.name)
            return np.repeat(base.reshape(H, W, 1), 3, axis=2)
        pals = self._view_pals[pane.name] = {}
        gidx = np.zeros(H * W, dtype=np.int32)
        premul, alphas, count = [np.zeros((1, 3), np.float32)], [np.zeros(1, np.float32)], [1]

        def put_seg(key, data, pix, rows, cols):
            pal, idx = data
            pals[key] = pal
            lut = self._tile_lut(key, pal)
            if lut is None:
                return
            rgb, alpha = lut
            gidx[pix] = idx[rows, cols].astype(np.int32) + count[0]
            premul.append(rgb * (255.0 * alpha)[:, None])
            alphas.append(alpha)
            count[0] += len(alpha)
        self._oblique_layer("segmentation", pane, world, wants, put_seg)
        self.tiles.want(wants, pane.name)
        return _blend(base, gidx, premul, alphas).reshape(H, W, 3)

    def _compose_slice(self, pane: Pane) -> np.ndarray:
        """The pane's image (H, W, 3) uint8, from whatever tiles are loaded,
        coarser scales standing in for missing finer ones."""
        if self.oblique():
            return self._compose_oblique(pane)
        W, H = pane.px
        pos = self.pos_nm()
        cfg = self.state["settings"]
        wants = []
        prefetch = []
        gray = np.zeros((H, W), dtype=np.uint8)
        if cfg["image"]["visible"]:
            self._draw_layer("image", pane, pos, W, H, wants, prefetch,
                             lambda rr, cc, data, lv, lu: gray.__setitem__(
                                 (rr, cc), data[np.ix_(lv, lu)]))
        base = _dim(gray, cfg["image"]["opacity"])
        if not cfg["segmentation"]["visible"]:
            self.tiles.want(wants + prefetch, pane.name)
            return np.repeat(base[..., None], 3, axis=2)
        # Each pixel keeps the palette entry of the finest tile drawn over it
        # (coarse tiles go first); one blend at the end, so a coarse tile
        # under a fine one never tints twice. Entry 0 is transparent.
        pals = self._view_pals[pane.name] = {}
        seg = self._seg_layer()
        self._missing[(pane.name, "roots" if seg == "segmentation" else "segmentation")] = 0
        gidx = np.zeros((H, W), dtype=np.int32)
        premul, alphas, count = [np.zeros((1, 3), np.float32)], [np.zeros(1, np.float32)], [1]

        def put(rr, cc, data, lv, lu, key=None):
            pal, idx = data
            if seg == "segmentation":
                pals[key] = pal          # supervoxels of the view, for the edit prefetches
            lut = self._tile_lut(key, pal)
            if lut is None:
                return                  # untinted until its mapping lands
            rgb, alpha = lut
            if not alpha.any():
                gidx[rr, cc] = 0
                return
            gidx[rr, cc] = idx[np.ix_(lv, lu)].astype(np.int32) + count[0]
            premul.append(rgb * (255.0 * alpha)[:, None])
            alphas.append(alpha)
            count[0] += len(alpha)
        self._draw_layer(seg, pane, pos, W, H, wants, prefetch, put, pass_key=True)
        self.tiles.want(wants + prefetch, pane.name)
        self._flush_mapping()
        return _blend(base, gidx, premul, alphas)

    def _draw_layer(self, layer, pane, pos, W, H, wants, prefetch, put, pass_key=False) -> None:
        nlev = len(self.scales[layer])
        level = self._level(layer, pane)
        plan, _ = self._plan(layer, level, pane, pos, W, H)
        missing = [p for p in plan if not self.tiles.has(p[0])]
        self._missing[(pane.name, layer)] = len(missing)
        levels = [(level, plan)]
        if missing:
            # Coarser scales fill in under the missing tiles, as Neuroglancer
            # shows a blurry section before the sharp one.
            for lv in range(level + 1, min(nlev, level + 4)):
                cplan, _ = self._plan(layer, lv, pane, pos, W, H)
                levels.insert(0, (lv, cplan))
            coarse = levels[0][1]
            wants.extend(k for k, *_ in coarse if not self.tiles.has(k))
        centre = (H / 2, W / 2)

        def dist(p):
            rr, cc = p[1], p[2]
            return abs((rr.start + rr.stop) / 2 - centre[0]) + abs((cc.start + cc.stop) / 2 - centre[1])
        wants.extend(p[0] for p in sorted(missing, key=dist))
        for _, pl in levels:
            for key, rr, cc, lv, lu in pl:
                data = self.tiles.get(key)
                if data is None:
                    continue
                if pass_key:
                    put(rr, cc, data, lv, lu, key=key)
                else:
                    put(rr, cc, data, lv, lu)
        if not missing:
            # Neighbouring sections next: the likeliest next view.
            w = AXES[pane.axis][2]
            for dz in (1, -1, 2, -2):
                p2 = pos.copy()
                p2[w] += dz * self.voxel_nm[w]
                nplan, _ = self._plan(layer, level, pane, p2, W, H)
                prefetch.extend(k for k, *_ in nplan if not self.tiles.has(k))

    def _path_rgb(self) -> tuple[int, int, int]:
        h = str(self.state["settings"]["segmentation"].get("pathColor", "#ffff00")).lstrip("#")
        try:
            return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
        except ValueError:
            return (255, 255, 0)

    def _find_path(self) -> None:
        """Find Path off the engine thread (a cold level-2 graph takes
        seconds). Precision mode places each level-2 node at its mesh
        fragment (PyChunkedGraph's precision mode) instead of its chunk
        centre, so the path runs through the neuron."""
        from ...simulator.em import worker_l2_centroids

        s = self.session
        if len(s.path_points) != 2:
            self._set_status("Select a source and target to find a (very rough) path between the two.")
            return
        a, b = (p.point for p in s.path_points)
        precise = bool(self.state["settings"]["segmentation"].get("pathPrecision"))
        nodes = getattr(self.edits, "find_path_nodes", None)

        def job(_snap):
            try:
                if precise and nodes is not None:
                    ends, l2 = nodes(a, b)
                    if l2:
                        rough = self.edits.geom.chunk_center_nm(np.asarray(l2, dtype=np.uint64)).reshape(-1, 3)
                        cent = self._mesh_pool.submit(worker_l2_centroids, self.source, l2).result(timeout=120)
                        mid = np.where(np.isnan(cent), rough, cent)
                        path = np.vstack([ends[:1], mid, ends[1:]])
                    else:
                        path = ends
                else:
                    path = self.edits.find_path(a, b)
            except Exception as e:  # noqa: BLE001
                return None, f"Find path failed: {e}", None
            s.path = path
            return None, f"Path found ({len(path)} points{', precision mode' if precise else ''}).", None
        self._run_edit("Find path", job)

    def _overlay_slice(self, pane: Pane, img: np.ndarray) -> np.ndarray:
        from PIL import Image, ImageDraw

        H, W = img.shape[:2]
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im)
        u, v, w = AXES[pane.axis]
        if self.state["settings"]["showAxisLines"]:
            cx, cy = W / 2, H / 2
            n = 0.375 * min(W, H)
            dr.line([(cx, cy), (cx + n, cy)], fill=AXIS_RGB[u], width=1)
            dr.line([(cx, cy), (cx, cy + n)], fill=AXIS_RGB[v], width=1)
        def to_px(p):
            q = self.slice_screen(pane, p)
            return None if q is None else (q[0] * pane.scale, q[1] * pane.scale)

        def dot(p, col, r=5, outline=None):
            q = to_px(p)
            if q is not None:
                dr.ellipse([q[0] - r, q[1] - r, q[0] + r, q[1] + r], fill=col, outline=outline)
        bounds = self._bounds_nm() if self.state["settings"].get("showDefaultAnnotations") else None
        if bounds is not None and not self.oblique():
            # Neuroglancer's default annotation: the volume's bounding box,
            # here its outline where this section cuts it.
            lo, hi = bounds
            pos = self.pos_nm()
            if lo[w] <= pos[w] <= hi[w]:
                corners = []
                for cu, cv in ((lo[u], lo[v]), (hi[u], lo[v]), (hi[u], hi[v]), (lo[u], hi[v]), (lo[u], lo[v])):
                    p = pos.copy()
                    p[u], p[v] = cu, cv
                    corners.append(to_px(p))
                if all(c is not None for c in corners):
                    dr.line(corners, fill=BOUNDS_RGB, width=1)
        anns = self.state.get("annotations", [])
        if anns:
            # Point annotations: a ring in the layer colour, filled at the
            # Annotations tab's opacity.
            acfg = self.state["settings"]["annotation"]
            fill = int(round(255 * float(acfg.get("fillOpacity", 0.0))))
            col = _hex_rgb(acfg.get("color") or "#ffff00")
            ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
            od = ImageDraw.Draw(ov)
            for i, a in enumerate(anns):
                q = to_px(np.asarray(a["point"]) * self.voxel_nm)
                if q is None:
                    continue
                sel = i == self._selected_annotation
                r = 6 if sel else 4
                od.ellipse([q[0] - r, q[1] - r, q[0] + r, q[1] + r], fill=(*col, fill),
                           outline=(255, 255, 255, 255) if sel else (*col, 255), width=2)
            im = Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB")
            dr = ImageDraw.Draw(im)
        s = self.session
        for group, col in ((s.multicut.groups[0], (255, 40, 40)), (s.multicut.groups[1], (60, 90, 255))):
            for p in group:
                dot(p.position_nm, col, 6, outline=(255, 255, 255))
        if s.source is not None:
            dot(s.source.position_nm, (255, 200, 0), 6, outline=(0, 0, 0))
        pc = self._path_rgb()
        for p in s.path_points:
            dot(p.position_nm, pc, 6, outline=(0, 0, 0))
        if s.path is not None:
            pts = [to_px(p) for p in s.path]
            for a, b in zip(pts[:-1], pts[1:]):
                if a is not None and b is not None:
                    dr.line([a, b], fill=pc, width=2)
        return np.asarray(im)

    # ------------------------------------------------------------------ 3D

    def _no_gl_image(self, w: int, h: int) -> np.ndarray:
        from PIL import Image, ImageDraw
        import textwrap

        im = Image.new("RGB", (w, h), (0, 0, 0))
        dr = ImageDraw.Draw(im)
        lines = textwrap.wrap(self.gl_error or "", max(20, w // 7))
        y = max(8, h // 2 - 7 * len(lines))
        for line in lines:
            dr.text((10, y), line, fill=(200, 200, 200))
            y += 14
        return np.asarray(im)

    def _plane_extent(self):
        xy = self.panes["xy"]
        s = float(self.state["crossSectionScale"]) * self.canonical_nm
        return (xy.css[0] * s, xy.css[1] * s)

    def _render_3d(self, pane: Pane) -> np.ndarray:
        w, h = pane.px
        if self.gl is None:
            return self._no_gl_image(w, h)
        self.gl.resize(w, h)
        self.gl.orthographic = bool(self.state["settings"].get("orthographic"))
        ids, colors = self._draw_ids()
        cfg = self.state["settings"]
        em_tile = ext = None
        if cfg["showSlices"]:
            xy = self.panes["xy"]
            if "xy" not in self.layout_panes or xy.slice_rgb is None:
                if xy.css == (1, 1):
                    xy.css = (512, 512)
                xy.slice_rgb = self._compose_slice(xy)
            em_tile, ext = xy.slice_rgb, self._plane_extent()
        planes = []
        if em_tile is not None and self.oblique():      # rotated: drawn along its basis
            planes.append((em_tile, ext, self.basis(self.panes["xy"])))
            em_tile = None
        if cfg["showSlices"]:
            s_nm = float(self.state["crossSectionScale"]) * self.canonical_nm
            for name in ("xz", "yz"):
                p = self.panes[name]
                if name in self.layout_panes and p.slice_rgb is not None:
                    planes.append((p.slice_rgb, (p.css[0] * s_nm, p.css[1] * s_nm),
                                   self.basis(p) if self.oblique() else AXES[name]))
        s = self.session
        markers = [(p.position_nm, (1, 0.15, 0.15, 1)) for p in s.multicut.groups[0]]
        markers += [(p.position_nm, (0.25, 0.35, 1, 1)) for p in s.multicut.groups[1]]
        markers += [(p.position_nm, (*(c / 255 for c in self._path_rgb()), 1)) for p in s.path_points]
        acol = (*(c / 255 for c in _hex_rgb(cfg["annotation"].get("color") or "#ffff00")), 1)
        markers += [(np.asarray(a["point"]) * self.voxel_nm, acol)
                    for a in self.state.get("annotations", [])]
        pc = self._path_rgb()
        lines = [(s.path, (*(c / 255 for c in pc), 1))] if s.path is not None else []
        bounds = self._bounds_nm() if cfg.get("showDefaultAnnotations") else None
        if bounds is not None:
            lo, hi = bounds
            c = [np.where([i & 1, i & 2, i & 4], hi, lo) for i in range(8)]
            bcol = (*(x / 255 for x in BOUNDS_RGB), 1)
            for a, b in ((0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7),
                         (0, 4), (1, 5), (2, 6), (3, 7)):
                lines.append((np.stack([c[a], c[b]]), bcol))
        self.gl.background = (1.0, 1.0, 1.0) if cfg.get("lightBackground") else (0.0, 0.0, 0.0)
        return self.gl.render(ids, self.pos_nm(), self.state["projectionOrientation"],
                              float(self.state["projectionScale"]) * self.canonical_nm, colors,
                              em_tile=em_tile, em_extent_nm=ext, axis_lines=cfg["showAxisLines"],
                              markers=markers, polylines=lines,
                              mesh_alpha=float(cfg["segmentation"]["objectAlpha"]), planes=planes)

    # ------------------------------------------------------------------ frames

    def _defer(self, name: str, now: float) -> bool:
        """Whether to hold back a pane other than the one under the pointer
        while input keeps coming: a slow 3D pane (software GL: 100+ ms) to
        twice a second, and the other panes to five times a second when
        drawing every changed pane would fall under 30 frames/s (a slow CPU).
        The pane being driven stays at full rate; all of them catch up as
        soon as input pauses."""
        if now - self._last_input >= 0.25 or name == self._input_pane:
            return False
        since = now - self.panes[name].last_frame
        if name == "3d" and self.perf.get("3d", 0) > 30:
            return since < 0.5
        if self._input_pane is None:
            return False
        cost = sum(self.perf.get(n, 0) for n in self._dirty if n in self.layout_panes)
        return cost > 33 and since < 0.2

    def _render_dirty(self) -> None:
        from PIL import Image

        order = [p for p in self.layout_panes if p != "3d"] + (["3d"] if "3d" in self.layout_panes else [])
        for name in order:
            if name not in self._dirty:
                continue
            pane = self.panes[name]
            if pane.inflight >= 2 or pane.css == (1, 1):
                continue
            if self._defer(name, time.monotonic()):
                continue
            self._dirty.discard(name)
            t0 = time.perf_counter()
            if pane.axis is not None:
                img = self._compose_slice(pane)
                pane.slice_rgb = img
                img = self._overlay_slice(pane, img)
            else:
                img = self._render_3d(pane)
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, format="JPEG", quality=self.jpeg_quality, subsampling=0)
            pane.seq += 1
            pane.inflight += 1
            pane.last_frame = time.monotonic()
            data = buf.getvalue()
            self.perf[name] = round((time.perf_counter() - t0) * 1000, 1)
            # The view the frame shows (centre nm, nm per pixel): the client
            # draws frames shifted to its predicted position during a drag.
            view = (*(float(c) for c in self.pos_nm()),
                    float(self.state["crossSectionScale"]) * self.canonical_nm)
            self._emit("frame", (name, pane.seq, data, view))
            if self.recorder is not None and self.recorder.frames_dir:
                self.recorder.frame(name, pane.seq, data)
        # Panes not in the layout carry no work.
        self._dirty &= set(self.layout_panes)

    # ------------------------------------------------------------------ UI snapshot

    def ui(self) -> dict[str, Any]:
        st = self.state
        s = self.session
        text, when = self.status
        segs = []
        for x in st["segments"]:
            sid = str(x).lstrip("!")
            try:
                col = self.segment_hex(int(sid))
            except ValueError:
                continue
            segs.append({"id": sid, "visible": not str(x).startswith("!"), "color": col,
                         "local": bool(self.edits.is_local(int(sid)))})
        xy = self.panes["xy"]
        return {
            "dataset": self.dataset_key, "datasets": {k: v["title"] for k, v in DATASETS.items()},
            "title": self.spec["title"], "edits": self.edit_mode,
            "layers": [{"key": "image", "name": self.spec["image_name"], "type": "image"},
                       {"key": "segmentation", "name": self.spec["seg_name"], "type": "segmentation"}],
            "deleted": list(self.deleted_layers),
            "voxel": [float(v) for v in self.voxel_nm],
            # Each layer's finest scale, for the Transform tab.
            "sources": {k: {"resolution": [float(r) for r in s[0].resolution],
                            "lo": [int(c) for c in s[0].lo], "hi": [int(c) for c in s[0].hi]}
                        for k, s in self.scales.items() if s},
            "position": [float(v) for v in st["position"]],
            "crossSectionScale": st["crossSectionScale"], "projectionScale": st["projectionScale"],
            "layout": st["layout"], "panes": list(self.layout_panes),
            "nm_per_css_px": float(st["crossSectionScale"]) * self.canonical_nm,
            "cursor": None if self.cursor_nm is None else [float(c) for c in self.cursor_nm / self.voxel_nm],
            "hover": None if self.hover is None else {
                "sv": str(self.hover[0]), "root": None if not self.hover[1] else str(self.hover[1]),
                "selected": bool(self.hover[1]) and str(self.hover[1]) in visible(st["segments"])},
            "segments": segs,
            "settings": st["settings"], "annotations": st.get("annotations", []),
            "selected_annotation": self._selected_annotation,
            "status": {"text": text, "time": when},
            "tool": self._tool, "busy": self._busy,
            "proofread": s.summary(),
            "timestamp": st.get("timestamp"),
            "can_undo": bool(self._history) or self._snapshot() != self._committed,
            "can_redo": bool(self._future),
            "slice_px": list(xy.px), "render_ms": dict(self.perf),
            "gl": None if self.gl is None else self.gl.ctx.info.get("GL_RENDERER"),
            "gl_error": self.gl_error,
            "oblique": self.oblique(),
            "loading": {"tiles": self.tiles.pending(), "meshes": len(self._mesh_futs),
                        "tile_errors": self.tiles.failures, "last_error": self.tiles.last_error,
                        "coarse_meshes": sum(1 for m in self._draw_ids()[0] if m in self._mesh_coarse)},
            "state": self._snapshot(),
        }
