"""Simulator renderer: CloudVolume + moderngl/EGL, no browser.

Same panes as Chrome -- a 2D xy EM slice on the left, the 3D projection on
the right -- produced from the data directly instead of through Neuroglancer.
The environment owns the state; this class holds the copy it renders from,
answers what Neuroglancer would do to a click (`pick`, `select`), and streams
tiles and meshes the way Chrome streams chunks.

Parity provenance (2026-08-27..09-10 campaigns, against a Chrome baseline that
reproduces itself exactly on settled frames):
- input parity 72/72 (same state + same click pixel -> same selection, both
  panes); rotate/zoom state edits bit-exact.
- 2D pane block-SSIM 0.970 interior / 0.899 whole; 3D pane 0.836 whole,
  0.40 over content blocks (NG's per-chunk mesh LOD, not implemented here);
  mesh silhouette IoU 0.58, section plane IoU 0.75.
Calibrated constants live in pane2d with the measurement that fixes each.

Geometry is calibrated at window 1800x900 CSS, capture_scale 0.5 -> two
450x450 panes with 17 captured px of toolbar. Other geometries render but warn.

Operational knobs stay environment variables (they are per-process or per-node
budgets set by launchers, not per-env choices): NGL_NATIVE_FETCH_WORKERS,
NGL_NATIVE_MESH_LRU_MB, NGL_NATIVE_FINE_MAX_PX, NGL_NATIVE_COARSE_MAX_PX,
NGL_NATIVE_WARM_FACTOR, NGL_NATIVE_PARALLEL_PARTS, NGL_NATIVE_MESH_LAG_STEPS.
"""

from __future__ import annotations

import copy
import logging
import multiprocessing
import os
import threading
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from concurrent.futures.process import BrokenProcessPool
from typing import Any, Literal

import numpy as np

from .. import state as S
from ..auth import (
    cave_token_from_config,
    cloudvolume_secret_exists,
    ensure_cave_secret,
    read_cave_token,
)
from ..dataset import (
    DatasetSpec,
    default_start_url,
    load_config,
    ngl_state_from_viewer,
    split_state_url,
)
from ..errors import RendererError
from ..events import EventLog
from ..renderer import PaneLayout
from .colors import segment_color
from .em import (
    MeshStore,
    Source,
    unpack_ids,
    worker_em_plane,
    worker_ids,
    worker_mesh,
    worker_mesh_parts,
    worker_mesh_warm,
    worker_pane_parts,
    worker_region_svs,
    worker_tile,
    worker_warm,
)
from . import pane2d as pane2d_mod
from .pane2d import (
    CALIBRATED_DATASET,
    CSS_PANE,
    EM_GAIN,
    PANE,
    PANE_H,
    PANE_H_3D,
    PANEL_CX_CLICK,
    PANEL_CY_CLICK,
    PANEL_TOP_CLICK,
    SCALE_CAL_NM,
    TOOLBAR,
    TOOLBAR_3D,
    compose_left_parts,
    pane_extents_nm,
    tint_plane,
)
from .render3d import MeshRenderer

logger = logging.getLogger(__name__)

PaneMode = Literal["atomic", "progressive", "concurrent", "random", "fresh",
                   "meshblock"]
# "fresh" (zmax-left, 2026-09-25): NO staleness — every observe blocks on the
# exact fine tiles AND on full-res (lod0) meshes for every visible segment, so
# the frame is always the NG-settled state. Costs wall-time per step (warm move
# 0.03-0.5s, cold 0.2-4s, mesh 0.7-3.8s); train it wide (high envs-per-runner,
# extra fetch workers) so blocked env threads hide each other's waits.
# MEASURED (smoke 991695, 40x4x4GPU FW=3): ~7-18 sps — every move blocks on a
# ~1s+ two-pane tile group and the fetch pool queues; impractical for training.
#
# "meshblock": the middle ground — tiles stay atomic (the validated, cheap
# staleness) but waits for a COARSE mesh for newly selected neurons. Fine
# refinement remains asynchronous, avoiding prolonged post-selection blindness.
PANE_MODES = ("atomic", "progressive", "concurrent", "random", "fresh",
              "meshblock")


def resolve_id_payload(payload, resolve) -> np.ndarray | None:
    """A packed supervoxel tile (see em.pack_ids) mapped through `resolve`,
    one lookup per distinct supervoxel."""
    if payload is None:
        return None
    if payload[0] == "pal":
        _, uniq, idx = payload
    else:
        uniq, idx = np.unique(payload[1], return_inverse=True)
        idx = idx.reshape(payload[1].shape)
    return np.asarray(resolve(uniq), dtype=np.uint64)[idx]


class SimulatorRenderer:
    """Browser-free backend for `ngllib.Environment`.

    `pane_mode` is the 2D-pane fill policy after a move -- the one controlled
    experiment this project has on pane dynamics (plan 7.2, four modes trained
    at pace740's config, k=5 on the 200-pair holdout):
      atomic      one fine fetch, swapped in when it lands; the PREVIOUS
                  location shows meanwhile. Default: 94.0% on Chrome.
      random      atomic plus a per-episode random adopt delay (0-4 steps),
                  i.e. domain randomization over fetch latency. 92.9%.
      concurrent  coarse and fine fetched together, as Neuroglancer does
                  (filterVisibleSources yields every scale). 92.3%.
      progressive coarse preview, then fine, sequentially. 81.5% at k=1:
                  the policy preferred a sharp stale pane to a blurry current
                  one. The mechanism is the DURATION of a degraded pane.
    Fidelity to Chrome's fill behaviour does not predict transfer, so the
    criterion for a mode is measured transfer, not resemblance.

    `cache_dir` opts into a CloudVolume DISK cache. Default None: on bucket
    NFS the cache's write-through metadata taxed every cold fetch 4-30x
    (2026-08-28); the in-RAM chunk LRU covers repeats. Pass a LOCAL-disk dir
    only. `mesh_budget_bytes` sizes the GPU mesh slot pool (None = the
    `NGL_NATIVE_VAO_LRU_MB` node knob, else 2 GB; see `MeshRenderer`).

    `edits` (an `ngllib.proofread` LocalEdits / RemoteEdits) turns on live
    segmentation: the dataset's segmentation must then be a graphene source,
    whose tiles hold SUPERVOXEL ids, and every tile is mapped through
    `edits.resolve` -- so an edit re-tints both panes from data already in hand.
    Default None keeps the training path unchanged.
    """

    # The simulator's warm work is a background prefetch; nothing is gained by
    # delaying it, so the environment warms right after reset.
    warm_after_steps = 0

    # Live segmentation off unless the constructor gets `edits` (class-level so
    # every code path, including partially built test doubles, sees them).
    edits = None
    shatter = False

    # One fetch pool per PROCESS, shared by all renderers in it (a runner hosts
    # many threaded envs): GIL-isolates chunk download/decode. Spawn context --
    # fork would inherit CUDA/EGL state.
    _TILE_POOLS: list | None = None
    _MESH_POOLS: list | None = None
    _POOL_SEQ: int = 0

    # Coarse level requested first; MeshStore.get walks down to whatever the
    # segment actually has. NG streams meshes the same way.
    #
    # 1, not 2, even though 2 is coarser: the walk-down costs a failed
    # round-trip when a level is absent, and segments vary (measured ranges
    # 0..1 and 0..2). Requesting lod<=2 measured 0.52 s against lod<=1 at
    # 0.44 s -- asking for the coarsest level available anywhere is slower on
    # average than asking for one every segment has.
    MESH_COARSE_LOD = 1

    def __init__(
        self,
        *,
        window_size: tuple[int, int] = (1800, 900),
        capture_scale: float = 0.5,
        image_size: tuple[int, int] | None = None,
        left_pane: bool = False,
        right_pane: bool = True,
        cache_dir: str | None = None,
        mesh_budget_bytes: int | None = None,
        pane_mode: PaneMode = "atomic",
        dataset: DatasetSpec | None = None,
        config_path: str | None = None,
        cave_secret: str | None = None,
        click_grid: tuple[int, int] | None = None,
        click_bounds: tuple[float, float, float, float] = (0, 23, 1800, 876),
        edits: Any = None,
    ):
        if pane_mode not in PANE_MODES:
            raise ValueError(f"`pane_mode` must be one of {PANE_MODES}; got {pane_mode!r}")
        self.layout = PaneLayout(
            window_size=window_size, capture_scale=capture_scale, image_size=image_size,
            left_pane=left_pane, right_pane=right_pane)
        self.layout.warn_if_uncalibrated("SimulatorRenderer")
        self.events = EventLog(path_template="")  # replaced by the environment
        self.pane_mode: str = pane_mode
        # Opt-in discrete-action picking: search only the selected cell, never
        # a radius that can reach into neighbouring cells. Legacy picking stays default.
        self.click_grid = tuple(click_grid) if click_grid is not None else None
        self.click_bounds = tuple(click_bounds)
        if self.click_grid is not None:
            rows, cols = self.click_grid
            x0, y0, x1, y1 = self.click_bounds
            if rows <= 0 or cols <= 0 or x1 <= x0 or y1 <= y0:
                raise ValueError("click_grid and click_bounds must have positive extents")

        # Deployment identity: the same start URL Chrome navigates to. The
        # dataset is what the simulator reads; the URL's viewer state is the
        # default start state, exactly as for Chrome.
        self._config_path = config_path
        self.cave_secret = cave_secret
        self._url_prefix, self._base_state = split_state_url(default_start_url(config_path))
        self.dataset = dataset or DatasetSpec.from_state(self._base_state)
        if self.dataset != CALIBRATED_DATASET:
            warnings.warn(
                f"SimulatorRenderer: dataset {self.dataset} is not the one the parity "
                f"constants were fitted on ({CALIBRATED_DATASET}); it will render, but "
                "no parity claim holds.", stacklevel=2)
        self.edits = edits
        self.shatter = False      # FlyWire Ctrl+S: colour visible segments by supervoxel
        self._mesh_missing: set[str] = set()
        self._region_fut = None
        self.source = Source(self.dataset, cache_dir)
        self._voxel_nm = self.source.voxel_nm
        self._canonical_nm = self.source.canonical_nm

        # GL/data backends are lazy (open()) so construction stays cheap and
        # importable off-GPU.
        self._renderer: MeshRenderer | None = None
        self._meshes: MeshStore | None = None
        self._mesh_budget = mesh_budget_bytes
        self._pick_em = None

        # Stable shard for this renderer, so its fetches keep landing on the
        # same worker and that worker's chunk LRU stays relevant to it.
        cls = type(self)
        self._pool_shard = cls._POOL_SEQ
        cls._POOL_SEQ += 1
        self._parallel_parts = os.environ.get("NGL_NATIVE_PARALLEL_PARTS", "1") != "0"
        # Stage resolutions. Defaults are the shipping values; both are levers
        # for an A/B the pane-mode campaign could not run, because mip
        # selection is DISCRETE and it only ever tested the extremes.
        # Measured against the browser frames (probe_mip_tradeoff):
        #
        #   max_px <=384   block_ssim 0.7394   sharpness 0.47x Chrome
        #   max_px 512-768            0.8730             0.75x
        #   max_px 1024               0.8877             0.86x
        #
        # 512 and 768 resolve to the SAME mip, as do 256 and 384 -- so there
        # are three operating points, not five.
        self._fine_px = int(os.environ.get("NGL_NATIVE_FINE_MAX_PX", "1024"))
        self._coarse_px = int(os.environ.get("NGL_NATIVE_COARSE_MAX_PX", "256"))
        # Background chunk-cache warming: costs bandwidth, changes no pixel.
        self._warm_factor = float(os.environ.get("NGL_NATIVE_WARM_FACTOR", "1.6"))
        # NGL_NATIVE_MESH_LAG_STEPS: hold a landed mesh until this many steps
        # after the selection. Default 0 -- show it as soon as it arrives.
        #
        # Mesh lag CANNOT be matched to Chrome in both units at once. Measured
        # (probe_select_dynamics 883469, probe_mesh_latency): our cold fetch is
        # 0.77 s median against Chrome's ~0.67 s end-to-end, so in WALL TIME
        # the two already agree -- but a simulator step costs 0.007 s against
        # Chrome's 0.031 s, so the same latency spans ~110 of our steps and
        # ~21 of Chrome's. Steps are what the policy experiences. Closing that
        # means either slowing the simulator down, which defeats its purpose,
        # or modelling the lag in step units, which is what this lever does.
        # Off by default: the pane-mode campaign found fidelity to Chrome's
        # streaming does not by itself predict transfer.
        self._mesh_lag = int(os.environ.get("NGL_NATIVE_MESH_LAG_STEPS", "0"))

        self._state: dict[str, Any] | None = None
        self._steps = 0
        self._block_next = False
        # Tile pipeline: `_tiles` is the last COMPLETED tile set (memo-keyed);
        # `_pending` is an in-flight fetch group. The first observation after
        # reset_to blocks on it (exact); a step observation adopts it when done
        # and renders with the previous tiles meanwhile -- Neuroglancer-
        # equivalent semantics (Chrome renders whatever chunks are loaded).
        self._tile_key = None
        self._tiles: dict[str, Any] = {}
        self._pending: tuple | None = None  # (key, {name: Fut}, ext, stage, t0)
        self._tile_stage: str = "fine"
        self._coarse_pending: tuple | None = None
        self._adopt_delay: int = 0   # random mode: steps still to wait
        self._warm_fut = None
        # root_id -> in-flight mesh fetch; a selected segment appears in the
        # 3D pane on whichever step its mesh lands, the way Chrome streams.
        self._mesh_futs: dict[str, Any] = {}
        self._mesh_due: dict[str, int] = {}
        self._mesh_t0: dict[str, tuple] = {}
        # Segments showing a COARSE mesh, still owed the full-resolution one.
        self._mesh_fine: set[str] = set()
        # Live mode: full-resolution fetches started alongside the coarse one
        # (on the other mesh worker), and the segments they have put on screen.
        self._fine_futs: dict[str, Any] = {}
        self._fine_loaded: set[str] = set()
        # Speculative candidate prefetch (zmax-left v3): coarse meshes for the
        # largest on-slice 2D-pane segments, fetched BEFORE any selection so a
        # hop's visual payoff isn't delayed by the fetch. Futures are claimed
        # by _ensure_meshes when a candidate is actually selected. 0 = off
        # (default). Mesh fetches always use their own worker pool.
        spec_k = int(os.environ.get("NGL_NATIVE_MESH_PREFETCH", "0"))
        if int(os.environ.get("NGL_NATIVE_MESH_WORKERS", "2")) < 1:
            raise ValueError("NGL_NATIVE_MESH_WORKERS must be at least 1; meshes use a dedicated pool")
        self._spec_k = spec_k
        self._spec_futs: dict[str, Any] = {}
        # Intrinsic per-mesh z extent (VOXEL units, from loaded vertices) for
        # the zmax-left exploration reward. Cached across episodes: a root
        # id's geometry never changes.
        self._mesh_zmax: dict[str, float] = {}
        # Reset-ahead prefetch for the state the environment said comes next:
        # measured 38 s reset tail = mesh download/decode/normals + cold tiles,
        # all prefetchable during the current episode.
        self._prefetch: dict[str, Any] | None = None

    # ------------------------------------------------------------------ protocol

    def open(self) -> None:
        self._ensure_credentials()
        if self._renderer is None:
            self._renderer = MeshRenderer(PANE, PANE_H, self._mesh_budget)
            logger.info("simulator GL: %s", self._renderer.ctx.info["GL_RENDERER"])
        if self._meshes is None:
            self._meshes = MeshStore(self.source)
            if self.edits is not None:
                # Live (proofreading) mode: start every mesh worker's data
                # handles and decode processes now, so the first selection
                # costs a fetch, not process start-up (~2-3 s measured).
                for pool in self._mesh_pools():
                    try:
                        pool.submit(worker_mesh_warm, self.source)
                    except Exception as e:  # noqa: BLE001 - warm-up only
                        logger.warning("mesh worker warm-up failed (%s)", e)

    def _ensure_credentials(self) -> None:
        """Make a CAVE token reachable by CloudVolume and its fetch workers.

        Only for sources that need one: a public dataset needs no token, and
        asking for one would turn a working public setup into an error. A token
        already in CloudVolume's own secrets file is left alone; one configured
        inline is materialised into a private directory (see ngllib.auth),
        because the workers are spawned processes that can only read files.
        """
        if not self._needs_cave_token() or cloudvolume_secret_exists():
            return
        token = (read_cave_token(self.cave_secret) if self.cave_secret
                 else cave_token_from_config(load_config(self._config_path)))
        if not token:
            raise RendererError(
                f"{self.dataset.seg_url} is a middleauth source but no CAVE token was "
                "found: set `cave_token` in your config, pass cave_secret=, or write "
                "~/.cloudvolume/secrets/cave-secret.json")
        path = ensure_cave_secret(token)
        logger.info("CAVE token materialised for CloudVolume at %s/secrets", path)

    def _needs_cave_token(self) -> bool:
        urls = (self.dataset.seg_url or "", self.dataset.em_url or "")
        return any("middleauth" in u or u.startswith("graphene://") for u in urls)

    def close(self) -> None:
        # The class-level tile pools outlive individual renderers on purpose
        # (shared by the process's env fleet; reaped at interpreter exit).
        self._pending = None
        self._prefetch = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        self._meshes = None

    def default_state(self) -> dict[str, Any]:
        return ngl_state_from_viewer(self._base_state)

    def warm(self, state: dict[str, Any]) -> None:
        """Start the next episode's mesh and tile fetches now."""
        if self._renderer is None:
            return
        try:
            rid = self._first_segment(state)
            mesh_fut = (None if rid is None or self._renderer.has_mesh(rid) or self._is_local(rid)
                        else self._mesh_pool().submit(worker_mesh, self.source, rid))
            tiles = self._submit_tile_group(state["position"], state["crossSectionScale"])
        except Exception as e:
            logger.warning("reset-ahead prefetch submit failed (%s)", e)
            return
        self._prefetch = {"state": state, "mesh_fut": mesh_fut, "tiles": tiles}

    def reset_to(self, state: dict[str, Any] | str) -> None:
        if isinstance(state, str):
            state = ngl_state_from_viewer(split_state_url(state)[1])
        st = S.coerce(state)
        self.open()
        pf = self._prefetch
        self._prefetch = None
        if pf is not None and pf["state"] != st:
            pf = None  # warmed something else; pay the cold path
        self._state = st
        self._tile_key = None
        self._coarse_pending = None
        # Cancel, don't just drop: an abandoned mesh fetch would keep a pool
        # worker busy for the new episode's first seconds.
        for _lod, fut in self._mesh_futs.values():
            fut.cancel()
        self._mesh_futs.clear()
        for fut in self._spec_futs.values():
            fut.cancel()
        self._spec_futs.clear()
        self._mesh_due.clear()
        self._mesh_t0.clear()
        self._mesh_fine.clear()
        for fut in self._fine_futs.values():
            fut.cancel()
        self._fine_futs.clear()
        self._fine_loaded.clear()
        if self._warm_fut is not None:
            self._warm_fut.cancel()
            self._warm_fut = None
        self._steps = 0
        # RANDOM mode: one latency draw per episode, so an episode has a
        # consistent "network speed" rather than per-step jitter. Seeded from
        # the state itself, so a seeded eval replays the same draw for the
        # same episode without the renderer needing the environment's rng.
        self._adopt_delay = 0
        if self.pane_mode == "random":
            seed = hash((tuple(st["position"]), tuple(st["segments"]))) & 0xFFFFFFFF
            self._adopt_delay = int(np.random.default_rng(seed).integers(0, 5))

        rid = self._first_segment(st)
        if rid is not None and not self._renderer.has_mesh(rid) and not self._is_local(rid):
            v = vn = f = None
            if pf is not None and pf.get("mesh_fut") is not None:
                try:
                    v, vn, f, *_ = pf["mesh_fut"].result(timeout=240)
                except Exception as e:
                    logger.warning("prefetched mesh failed (%s); inline fetch", e)
                    v = None
            if v is None:
                v, f = self._meshes.get(rid)
                vn = None
            self._renderer.load_mesh(rid, v, f, normals=vn)
            self._record_mesh_zmax(rid, v)
        # A reset state may already carry several selected segments; only
        # the first one has a prefetched mesh.
        self._ensure_meshes(st["segments"], block=True)
        if pf is not None and pf.get("tiles") is not None:
            # Adopt the prefetched tile group; the blocking observe resolves
            # it (usually already done).
            self._pending = pf["tiles"]
        self._block_next = True

    def set_state(self, state: dict[str, Any]) -> None:
        self._state = S.coerce(state)

    def click(self, kind: str, x: float, y: float, modifiers: str) -> None:
        """NG bindings on a rendered data panel (default_input_event_bindings):
        `at:mousedown0` (left_click) -> a DRAG binding, so a click with no
        drag is a state no-op on both panes; `at:mousedown2` (right_click) ->
        move-to-mouse-position; `at:dblclick0` (double_click) -> select.
        Background = no-op. Modifiers are accepted for signature parity with
        Chrome and ignored: no default binding on these events uses them."""
        if kind == "left_click":
            return
        if y < PANEL_TOP_CLICK:
            return
        st = self._state
        if kind == "double_click":
            rid = (self._segment_under_3d(x, y) if x >= CSS_PANE
                   else self._segment_under_2d(x, y))
            if rid is not None:
                self._state = S.toggle_select(st, rid)
            return
        if kind != "right_click":
            raise ValueError(f"unknown click kind {kind!r}")
        if x >= CSS_PANE:
            hit = self._pick_3d_world(x, y)
            if hit is not None:
                self._state = S.move_to(st, hit)
        else:
            # 2D xy slice: orthographic -- clicked point maps linearly to the
            # z-plane at crossSectionScale canonical units per CSS px, about
            # the PANEL centre in click coordinates (see pane2d).
            xs = float(st["crossSectionScale"])
            self._state = S.move_to(st, [
                st["position"][0] + (x - PANEL_CX_CLICK) * xs,
                st["position"][1] + (y - PANEL_CY_CLICK) * xs,
                st["position"][2]])

    def observe(self) -> tuple[dict[str, Any], np.ndarray]:
        first = self._block_next
        self._block_next = False
        if not first:
            self._steps += 1
        # "fresh" blocks EVERY observe on the exact tiles (and _render_right
        # blocks on lod0 meshes), not just the first one after a reset.
        block = first or self.pane_mode == "fresh"
        return copy.deepcopy(self._state), self._render(block_tiles=block)

    @property
    def state(self) -> dict[str, Any] | None:
        """The state currently rendered from (a copy)."""
        return copy.deepcopy(self._state)

    @staticmethod
    def _first_segment(state: dict[str, Any]) -> str | None:
        """The segment whose mesh a reset needs first: the first VISIBLE one,
        else the first listed (hidden), else none."""
        vis = S.visible_segments(state["segments"])
        if vis:
            return vis[0]
        return str(state["segments"][0]).lstrip("!") if state["segments"] else None

    def _is_local(self, rid) -> bool:
        return self.edits is not None and self.edits.is_local(int(rid))

    def _mesh_ids(self, segment_ids) -> list[str]:
        """The meshes that draw these segments. A local merge of whole roots
        is drawn from its parts' own meshes (in the merged colour), which are
        usually already resident -- no fetch at all; anything else is its own
        mesh."""
        out: list[str] = []
        for rid in segment_ids:
            if self._is_local(rid):
                parts = self.edits.mesh_parts(int(rid))
                if parts["roots"] and not parts["l2"]:
                    out += [str(r) for r in parts["roots"]]
                    continue
            out.append(str(rid))
        return out

    def prefetch_mesh(self, segment_id) -> None:
        """Start fetching a segment's coarse mesh before it is selected or
        merged (an edit's first click names it), so it is resident when shown."""
        for rid in self._mesh_ids([segment_id]):
            if (self._renderer is None or self._is_local(rid) or self._renderer.has_mesh(rid)
                    or rid in self._mesh_futs or rid in self._spec_futs):
                continue
            try:
                self._spec_futs[rid] = self._mesh_pool().submit(
                    worker_mesh, self.source, rid, self.MESH_COARSE_LOD)
            except Exception as e:  # noqa: BLE001 - prefetch only
                logger.warning("mesh prefetch for %s failed (%s)", rid, e)

    def _set_labels(self, tiles: dict[str, Any], payload) -> None:
        """Store a fetched id tile. In live mode map supervoxels to segments
        (only the palette: a few thousand lookups, cached by the edits) and drop
        every memo derived from the old mapping."""
        if self.edits is None:
            tiles["ids"] = unpack_ids(payload)
            return
        tiles["sv_payload"] = payload
        tiles["seg_version"] = self.edits.version
        tiles["sv_ids"] = unpack_ids(payload)
        tiles.pop("ids_fut", None)
        uniq = payload[1] if payload is not None and payload[0] == "pal" else (
            None if payload is None else np.unique(payload[1]))
        if uniq is None or self.edits.resolvable(uniq):
            tiles["ids"] = resolve_id_payload(payload, self.edits.resolve)
        else:
            # Never wait on the graph server inside a step: draw the EM
            # untinted until the mapping lands (Neuroglancer likewise paints
            # segmentation after imagery); _render swaps it in.
            tiles["ids"] = None
            tiles["ids_fut"] = self.edits.resolve_async(uniq)
        for k in ("left_canvas", "left_vis", "plane_key", "plane_rgb", "spec_done", "shatter"):
            tiles.pop(k, None)

    def _tint_inputs(self, tiles: dict[str, Any], vis: tuple[str, ...]):
        """(id map, visible set) to tint with. Shatter swaps each visible
        segment's pixels for their supervoxel ids, so every supervoxel gets
        its own colour."""
        ids = tiles.get("ids")
        sv = tiles.get("sv_ids")
        if not self.shatter or ids is None or sv is None or not vis:
            return ids, vis
        cached = tiles.get("shatter")
        if cached is not None and cached[0] == vis:   # shared by the 2D pane and the plane
            return cached[1], cached[2]
        mask = np.isin(ids, np.asarray([int(v) for v in vis], dtype=np.uint64))
        shattered = np.where(mask, sv, 0).astype(np.uint64)
        out = (shattered, tuple(str(int(s)) for s in np.unique(shattered[shattered != 0])))
        tiles["shatter"] = (vis, *out)
        return out

    def view_supervoxels(self) -> np.ndarray:
        """Distinct supervoxels in the current 2D tile (live segmentation)."""
        sv = self._tiles.get("sv_ids") if self._tiles else None
        if sv is None:
            return np.zeros(0, dtype=np.uint64)
        u = np.unique(sv)
        return u[u != 0]

    def view_box_nm(self) -> tuple[np.ndarray, np.ndarray]:
        """(lo, hi) nm of what the 2D pane shows, one section deep either
        side: where an edit tool's next click will most likely land."""
        st = self._state
        pos_nm = np.asarray(st["position"], dtype=np.float64) * self._voxel_nm
        ext = pane_extents_nm(st["crossSectionScale"], self._canonical_nm)
        half = np.asarray([ext[0] / 2, ext[1] / 2, self._voxel_nm[2]])
        return pos_nm - half, pos_nm + half

    def pick(self, x_css: float, y_css: float):
        """The `ngllib.proofread.Pick` under a click: supervoxel, its current
        segment, and the point in nm -- what an edit tool consumes. None for
        background or without live segmentation.

        3D: the front-most visible mesh under the cursor names the segment;
        the surface point sits on a boundary between supervoxels, so the
        supervoxel is the nearest one of THAT segment in a small box of
        finest-mip voxels around it."""
        from ..proofread.session import Pick

        if self.edits is None or y_css < PANEL_TOP_CLICK:
            return None
        if x_css >= CSS_PANE:
            rid = self._segment_under_3d(x_css, y_css)
            hit = self._pick_3d_world(x_css, y_css) if rid is not None else None
            if hit is None:
                return None
            pos_nm = np.asarray(hit, dtype=np.float64) * self._voxel_nm
            # One wide read: the drawn (coarse) mesh surface can sit well off
            # the segmentation boundary -- +-3 voxels found the segment for
            # only 8 of 25 mesh-pixel picks, +-24 for 24 (audits 1100420/1),
            # and a single read costs one round trip where narrowing boxes
            # cost up to three.
            ids, centres = self._pick_em_tiles().segment_patch(pos_nm, (24, 24, 4))
            if ids is None or not ids.any():
                return None
            uniq, inv = np.unique(ids, return_inverse=True)
            segs = self.edits.resolve(uniq)[inv.reshape(-1)]
            mine = np.nonzero(segs == np.uint64(int(rid)))[0]
            if not mine.size:
                return None
            k = mine[np.argmin(np.linalg.norm(centres[mine] - pos_nm, axis=1))]
            return Pick(int(ids[k]), int(rid), tuple(float(v) for v in pos_nm))
        st = self._state
        xs = float(st["crossSectionScale"])
        world = np.asarray([st["position"][0] + (x_css - PANEL_CX_CLICK) * xs,
                            st["position"][1] + (y_css - PANEL_CY_CLICK) * xs,
                            st["position"][2]], dtype=np.float64)
        pos_nm = world * self._voxel_nm
        sv = self._pick_em_tiles().segment_at(pos_nm, xs * self._canonical_nm)
        if sv is None:
            return None
        root = int(self.edits.resolve([sv])[0])
        return Pick(int(sv), root, tuple(float(v) for v in pos_nm)) if root else None

    # ------------------------------------------------------------------ pools

    @classmethod
    def _pools(cls) -> list:
        """N single-worker pools, NOT one N-worker pool.

        The chunk LRU lives in the worker PROCESS, so which worker serves a
        fetch decides whether a move costs 0.03 s (chunks resident) or 0.20 s+
        (refetch). Sharing one N-worker pool scatters an env's consecutive
        fetches across all N, and the cache is useless. Measured with the verb
        sweep at n=8, 2D response to move-to-mouse-position:

          shared 6-worker pool   32.5 steps  (21-35)
          one worker, affine     5.0  steps  (5,5,5,5,6,5,5,5)

        Partitioning keeps the SAME total worker count -- no extra processes --
        while giving each env a stable worker, so its own chunk history is
        worth something. Envs sharing a shard still interleave, which is why
        this is a shard count and not a global switch.
        """
        if cls._TILE_POOLS is None:
            n = max(1, int(os.environ.get("NGL_NATIVE_FETCH_WORKERS", "6")))
            cls._TILE_POOLS = [
                ProcessPoolExecutor(
                    max_workers=1, mp_context=multiprocessing.get_context("spawn"))
                for _ in range(n)]
        return cls._TILE_POOLS

    @classmethod
    def _mesh_pools(cls) -> list:
        """Dedicated mesh fetch lane (zmax-left, 2026-09-25).

        Under select-heavy tasks, mesh fetches queued behind tile/warm jobs on
        the shared shards pushed mesh ARRIVAL from its intrinsic 0.3-3.8s to
        10-100s (200-300 steps of an invisible selected neuron — measured in
        jobs 991673/991186). A separate per-process lane keeps mesh latency at
        fetch cost without blocking anything. Sized by NGL_NATIVE_MESH_WORKERS
        (default 2); meshes have no chunk-LRU affinity concern (each fetch is
        one segment's own mesh), so shards only bound concurrency.
        """
        if cls._MESH_POOLS is None:
            n = int(os.environ.get("NGL_NATIVE_MESH_WORKERS", "2"))
            if n < 1:
                raise ValueError("NGL_NATIVE_MESH_WORKERS must be at least 1")
            cls._MESH_POOLS = [
                ProcessPoolExecutor(
                    max_workers=1,
                    mp_context=multiprocessing.get_context("spawn"))
                for _ in range(n)]
        return cls._MESH_POOLS

    def _tile_pool(self) -> ProcessPoolExecutor:
        pools = self._pools()
        return pools[self._pool_shard % len(pools)]

    def _mesh_pool(self, offset: int = 0) -> ProcessPoolExecutor:
        pools = self._mesh_pools()
        return pools[(self._pool_shard + offset) % len(pools)]

    def _concurrent_fine(self) -> bool:
        """Live mode on a multi-level mesh source: fetch the full level at the
        same time as the coarse one instead of after it. Sequentially the two
        waits added up (coarse 1.1 s, then full 1.9 s on one FlyWire neuron);
        in parallel the full mesh is on screen after the slower of the two.
        Graphene-only sources have one level, so nothing to overlap."""
        if self.edits is None:
            return False
        ds = self.dataset
        return bool(ds.mesh_url) or not ds.seg_url.startswith("graphene://")

    _POOL_HEAL_LOCK = threading.Lock()

    @classmethod
    def _heal_mesh_pools(cls, exc: BaseException) -> None:
        """Rebuild the mesh lane after a worker OOM-kill breaks its pool.

        A ProcessPoolExecutor whose child was killed abruptly is permanently
        unusable (BrokenProcessPool on every submit) — observed 2026-09-27
        (job 995571): one OOM-killed Draco decode turned a runner into a
        meshless zombie spamming half a million submit warnings. Recreating
        the pools makes worker death a hiccup instead of a fleet degradation.
        Tile workers are independent and are not replaced by this recovery.
        """
        if not isinstance(exc, BrokenProcessPool):
            return
        with cls._POOL_HEAL_LOCK:
            pools = cls._MESH_POOLS
            if pools is None:
                return
            cls._MESH_POOLS = None
            for p in pools:
                try:
                    p.shutdown(wait=False, cancel_futures=True)
                except Exception:  # noqa: BLE001
                    pass
            logger.warning("mesh pool broken by worker death; lane rebuilt")

    # ------------------------------------------------------------------ picking

    def _cell_sample(self, valid, x_css, y_css, *, pane_x, toolbar, display_shape=None):
        """Nearest valid displayed pixel inside the clicked half-open cell."""
        rows, cols = self.click_grid
        x0, y0, x1, y1 = self.click_bounds
        if not (x0 <= x_css < x1 and y0 <= y_css < y1):
            return None
        cw, ch = (x1 - x0) / cols, (y1 - y0) / rows
        col, row = int((x_css - x0) / cw), int((y_css - y0) / ch)
        scale = self.layout.capture_scale
        # Pixel centres in the displayed composite, expressed in click CSS units.
        height, width = valid.shape if display_shape is None else display_shape
        xs = ((np.arange(valid.shape[1]) + 0.5) * width / valid.shape[1] + pane_x) / scale
        ys = ((np.arange(valid.shape[0]) + 0.5) * height / valid.shape[0] + toolbar) / scale
        in_x = (xs >= x0 + col * cw) & (xs < x0 + (col + 1) * cw)
        in_y = (ys >= y0 + row * ch) & (ys < y0 + (row + 1) * ch)
        yy, xx = np.nonzero(valid & in_y[:, None] & in_x[None, :])
        if not len(xx):
            return None
        k = np.argmin((xs[xx] - x_css) ** 2 + (ys[yy] - y_css) ** 2)
        return int(yy[k]), int(xx[k])

    def _segment_under_2d(self, x_css: float, y_css: float):
        """Segment id under a 2D-pane pixel via a point query on the
        segmentation volume, at the SAME mip the pane displays (label_tile
        uses extent/out_px) so a pick agrees with the tint that is drawn."""
        if self.click_grid is not None:
            # Use the adopted label map, including when it lags the camera:
            # an unseen freshly fetched segment must not become a click target.
            ids = self._tiles.get("ids") if self._tiles else None
            if ids is None or self._tiles.get("em") is None:
                return None
            sample = self._cell_sample(ids != 0, x_css, y_css, pane_x=0, toolbar=TOOLBAR,
                                       display_shape=(PANE_H, PANE))
            return int(ids[sample]) if sample is not None else None
        st = self._state
        xs = float(st["crossSectionScale"])
        world = [st["position"][0] + (x_css - PANEL_CX_CLICK) * xs,
                 st["position"][1] + (y_css - PANEL_CY_CLICK) * xs,
                 st["position"][2]]
        # NG picks against the slice it RENDERS, which is the CSS-resolution
        # pane (900 px wide), not the downscaled capture -- so the pick mip is
        # canonical*xs nm/px, also used by the CSS-resolution displayed labels.
        res_nm = xs * self._canonical_nm
        hit = self._pick_em_tiles().segment_at(
            np.asarray(world, dtype=np.float64) * self._voxel_nm, res_nm)
        if hit is None or self.edits is None:
            return hit
        return int(self.edits.resolve([hit])[0]) or None

    def _segment_under_3d(self, x_css: float, y_css: float):
        """Segment id under a 3D-pane pixel: the front-most SELECTED mesh at
        that pixel. Only selected segments have meshes in the pane, so a 3D
        double-click can only ever deselect -- which is exactly what NG does.

        Depth-per-segment rather than a volume query at the unprojected point:
        the hit lies ON a mesh surface, where a single-voxel lookup easily
        lands in the neighbouring segment or in background.
        """
        st = self._state
        ix = int(round(x_css * self.layout.capture_scale - PANE))
        iy = int(round(y_css * self.layout.capture_scale - TOOLBAR_3D))
        if not (0 <= ix < PANE and 0 <= iy < PANE_H_3D):
            return None
        ids = S.visible_segments(st["segments"])
        if not ids:
            return None
        self._ensure_meshes(ids)   # non-blocking: pick what has arrived
        pos_nm = np.asarray(st["position"], dtype=np.float64) * self._voxel_nm
        zoom_nm = float(st["projectionScale"]) * SCALE_CAL_NM
        best, best_d = None, 0.9999
        best_distance = float("inf")
        for rid in ids:
            depth, _, _ = self._renderer.pick_depth(
                self._mesh_ids([rid]), pos_nm, st["projectionOrientation"], zoom_nm)
            if self.click_grid is not None:
                sample = self._cell_sample(depth[:PANE_H_3D] < 0.9999, x_css, y_css,
                                           pane_x=PANE, toolbar=TOOLBAR_3D)
                if sample is not None:
                    py, px = sample
                    distance = ((px + PANE + 0.5 - x_css * self.layout.capture_scale) ** 2
                                + (py + TOOLBAR_3D + 0.5 - y_css * self.layout.capture_scale) ** 2)
                    d = float(depth[py, px])
                    if (distance, d) < (best_distance, best_d):
                        best, best_distance, best_d = rid, distance, d
                continue
            # NG picks over a small radius; take the front-most hit nearby.
            y0, y1 = max(0, iy - 3), min(PANE_H_3D, iy + 4)
            x0, x1 = max(0, ix - 3), min(PANE, ix + 4)
            d = float(depth[y0:y1, x0:x1].min())
            if d < best_d:
                best, best_d = rid, d
        return best

    def _pick_em_tiles(self):
        """EMTiles handle for client-side point queries (selecting is rare, so
        this deliberately does not go through the fetch pool)."""
        if self._pick_em is None:
            from .em import EMTiles

            self._pick_em = EMTiles(self.source)
        return self._pick_em

    def _pick_3d_world(self, x_css: float, y_css: float):
        """World point (voxels) under a 3D-pane pixel, or None for background.

        Shared by move-to-mouse-position and select so the two cannot drift on
        what "under the cursor" means.

        NOTE (2026-09-18): the capture offset is now TOOLBAR_3D (fitted), which
        moves every 3D pick 3 capture px with it -- the render and the pick share
        one MeshRenderer, so they cannot disagree. The click-geometry question
        below is separate and still open.

        NOTE (2026-09-10): the `- TOOLBAR` below carries the same off-by-17-CSS-px
        error the 2D branch had before PANEL_*_CLICK -- the DOM measurement says
        a panel starts at click y=23 and is 853 CSS px tall, so the row should be
        (y_css - 23) * PANE_H / 853, which puts the panel centre at PANE_H/2
        rather than ~8.7 rows above it. Left alone deliberately: it changes where
        every 3D click lands and so alters every existing run, and unlike the 2D
        pick it has no measurement backing it yet. Fix behind its own gate.
        """
        st = self._state
        pos_nm = np.asarray(st["position"], dtype=np.float64) * self._voxel_nm
        quat = st["projectionOrientation"]
        zoom_nm = float(st["projectionScale"]) * SCALE_CAL_NM
        ext = pane_extents_nm(st["crossSectionScale"], self._canonical_nm)
        depth, view, proj = self._renderer.pick_depth(
            self._mesh_ids(S.visible_segments(st["segments"])), pos_nm, quat, zoom_nm,
            plane_extent_nm=ext)
        fx = x_css * self.layout.capture_scale - PANE
        fy = y_css * self.layout.capture_scale - TOOLBAR_3D
        ix, iy = int(round(fx)), int(round(fy))
        if not (0 <= ix < PANE and 0 <= iy < PANE_H_3D):
            return None
        d = depth[iy, ix]
        px, py = ix, iy
        if self.click_grid is not None:
            sample = self._cell_sample(depth[:PANE_H_3D] < 0.9999, x_css, y_css,
                                       pane_x=PANE, toolbar=TOOLBAR_3D)
            if sample is None:
                return None
            py, px = sample
            d = depth[py, px]
        elif d >= 0.9999:
            # NG issues the pick over a small radius; take the front-most hit
            # in a 3px window (matches the browser-validated harness).
            y0, y1 = max(0, iy - 3), min(PANE_H_3D, iy + 4)
            x0, x1 = max(0, ix - 3), min(PANE, ix + 4)
            win = depth[y0:y1, x0:x1]
            if not (win < 0.9999).any():
                return None  # background: no-op
            yy, xx = np.unravel_index(np.argmin(win), win.shape)
            d, px, py = win[yy, xx], x0 + xx, y0 + yy
        ndc = np.array([2 * (px + 0.5) / PANE - 1,
                        1 - 2 * (py + 0.5) / PANE_H_3D,
                        2 * d - 1, 1.0])
        w = np.linalg.inv(proj @ view) @ ndc
        return [float(v) for v in (w[:3] / w[3]) / self._voxel_nm]

    # ------------------------------------------------------------------ tiles

    def _tile_key_for(self, pos, xs):
        """GEOMETRY only -- deliberately not the selection.

        The fetched parts (EM raster, id map, plane tile) depend on where the
        viewer is, not on which segments are highlighted; the tint is applied
        client-side in _render_left. Keying on the selection instead forced a
        full refetch per click.
        """
        return (round(pos[0], 2), round(pos[1], 2), round(pos[2], 2),
                round(float(xs), 5), self.layout.left_pane)

    def _tile_state_key(self):
        st = self._state
        return self._tile_key_for(st["position"], st["crossSectionScale"])

    def _submit_tile_group(self, pos, xs, stage: str = "fine") -> tuple:
        """(key, futs, ext, stage, t0) for an arbitrary state -- used for the
        current state and for reset-ahead prefetch. stage='coarse' fetches
        the fast low-mip untinted preview; 'fine' the full tile."""
        pos_nm = np.asarray(pos, dtype=np.float64) * self._voxel_nm
        ext = pane_extents_nm(xs, self._canonical_nm)
        pool = self._tile_pool()
        src = self.source
        mx = self._coarse_px if stage == "coarse" else self._fine_px
        if self.layout.left_pane:
            # TWO jobs, run in PARALLEL, adopted independently. They read
            # different volumes and share no chunks -- 0.84 s for the EM half
            # and 0.92 s for the ids -- so running them back to back made the
            # 2D pane wait 1.77 s for 0.92 s of work (probe_parts_breakdown).
            # The plane stays with the EM tile: it reuses those chunks and
            # costs 0.01 s there against 0.84 s anywhere else. Two jobs fit one
            # wave through a 2-worker pool; the three-way split that preceded
            # this needed two and left the pane never refreshing (1ee8cef).
            if self._parallel_parts:
                futs = {"emplane": pool.submit(worker_em_plane, src, list(pos), float(xs), mx)}
                if stage != "coarse":
                    futs["ids"] = pool.submit(worker_ids, src, list(pos), float(xs))
            else:
                # NGL_NATIVE_PARALLEL_PARTS=0: the old single bundled job, kept
                # so the split can be A/B'd on identical states rather than
                # argued from the fetch timings alone.
                futs = {"parts": pool.submit(
                    worker_pane_parts, src, list(pos), float(xs), mx, stage != "coarse")}
        else:
            futs = {"plane": pool.submit(worker_tile, src, pos_nm, ext[0], ext[1], mx, False)}
        return (self._tile_key_for(pos, xs), futs, ext, stage, time.monotonic())

    def _submit_tile_fetch(self, stage: str = "fine"):
        st = self._state
        self._pending = self._submit_tile_group(st["position"], st["crossSectionScale"], stage)

    def _adopt_pending(self, timeout_s: float = 180.0) -> None:
        self._adopt_group(*self._pending, timeout_s=timeout_s)
        self._pending = None

    def _adopt_group(self, key, futs, ext, stage, t0=None, timeout_s: float = 180.0) -> None:
        tiles: dict[str, Any] = {"ext": ext, "plane": None, "em": None, "ids": None}
        for name, fut in futs.items():
            try:
                if name == "parts":
                    em_gray, ids_packed, tiles["plane"] = fut.result(timeout=timeout_s)
                    tiles["em"] = em_gray
                    self._set_labels(tiles, ids_packed)
                elif name == "emplane":
                    tiles["em"], tiles["plane"] = fut.result(timeout=timeout_s)
                elif name == "ids":
                    self._set_labels(tiles, fut.result(timeout=timeout_s))
                else:
                    tiles[name] = fut.result(timeout=timeout_s)
            except FuturesTimeout:
                logger.warning("EM %s tile fetch timed out; skipped", name)
            except Exception as e:
                logger.warning("EM %s tile fetch failed (%s); skipped", name, e)
        self._tile_key, self._tiles = key, tiles
        self._tile_stage = stage
        if t0 is not None:
            # submit -> on screen for the 2D pane, readable at production
            # density where several envs share a shard.
            logger.info("tiles %s on screen after %.2fs", stage, time.monotonic() - t0)
        self._schedule_warm()

    def _schedule_warm(self) -> None:
        """Pull the region AROUND the pane into the worker's chunk cache.

        A move's cost is almost all new edge chunks: 0.20 s for a 15% move
        cold, 0.03 s once a 1.6x region is resident (probe_tile_locality). This
        buys that without touching a pixel -- the pane is still produced by the
        exact fetch, and the warm job's output is discarded. One in flight at a
        time, and never in place of a real fetch.
        """
        if self._warm_factor <= 1.0:
            return
        if self._warm_fut is not None and not self._warm_fut.done():
            return
        st = self._state
        try:
            self._warm_fut = self._tile_pool().submit(
                worker_warm, self.source, list(st["position"]),
                float(st["crossSectionScale"]), self._warm_factor)
            # Live segmentation: map the supervoxels around the view before a
            # pan brings them in (the first mapping of a view costs ~0.4 s).
            if self.edits is not None and self._region_fut is None:
                self._region_fut = self._tile_pool().submit(
                    worker_region_svs, self.source, list(st["position"]),
                    float(st["crossSectionScale"]), self._warm_factor)
        except Exception as e:  # noqa: BLE001
            logger.warning("warm submit failed (%s)", e)

    def _fetch_tiles(self, block: bool) -> dict[str, Any]:
        """Tiles for the current state. block=True (reset) waits for exact
        tiles; block=False (step) returns the last completed set while the
        fetch streams in -- see the pipeline note in __init__."""
        key = self._tile_state_key()
        # Drain a finished fetch FIRST, whatever else happens: it refreshes the
        # plane and adds its region to the cache, and leaving it pending would
        # block every later fetch (only one is in flight at a time).
        if (self._pending is not None
                and all(f.done() for f in self._pending[1].values())):
            self._adopt_pending()
        if key == self._tile_key and self._tile_stage == "fine":
            return self._tiles  # settled at full resolution
        if self._pending is not None and self._pending[0] != key:
            # Superseded in-flight fetch: adopt it only if it already
            # finished (warms the LRU either way), then refetch.
            if all(f.done() for f in self._pending[1].values()):
                self._adopt_pending()
                if key == self._tile_key and self._tile_stage == "fine":
                    return self._tiles
            elif block:
                self._adopt_pending()  # drain before the exact fetch
            else:
                return self._tiles  # keep rendering stale; let it land
        mode = self.pane_mode
        # CONCURRENT: a coarse companion fetch runs ALONGSIDE the fine one
        # (Neuroglancer's filterVisibleSources yields every scale at once),
        # so the preview does not delay the full tile the way the sequential
        # 'progressive' staging did.
        if mode == "concurrent" and not block and self._coarse_pending is not None:
            ck, cfuts, cext, cstage, ct0 = self._coarse_pending
            if ck != key:
                self._coarse_pending = None          # superseded; drop it
            elif all(f.done() for f in cfuts.values()):
                if not (self._tile_key == key and self._tile_stage == "fine"):
                    self._adopt_group(ck, cfuts, cext, cstage, ct0)
                self._coarse_pending = None
        if self._pending is None:
            stage = "fine" if (block or mode in ("atomic", "random", "concurrent",
                                                 "meshblock")) else "coarse"
            self._submit_tile_fetch(stage)
            if mode == "concurrent" and not block:
                st = self._state
                self._coarse_pending = self._submit_tile_group(
                    st["position"], st["crossSectionScale"], "coarse")
        if block or all(f.done() for f in self._pending[1].values()):
            # RANDOM: hold a landed tile for a per-episode number of extra
            # steps. Fetch latency is a networking artifact -- Chrome's own
            # step-0 fidelity spans 38-80% on identical states -- so train
            # across the distribution instead of one fixed lag. Panes stay
            # SHARP: 'progressive' showed that a blurry current pane costs
            # 11pp against a sharp stale one.
            if not block and mode == "random" and self._adopt_delay > 0:
                self._adopt_delay -= 1
                return self._tiles
            self._adopt_pending()
            if (not block and mode == "progressive"
                    and self._tile_key == key and self._tile_stage == "coarse"):
                self._submit_tile_fetch("fine")
        return self._tiles

    # ------------------------------------------------------------------ meshes

    def _ensure_meshes(self, segments, block: bool = False) -> None:
        """Make selected segments' meshes resident, STREAMING like Chrome:
        a COARSE level first, refined when the full one lands.

        Both halves are measured. Fetching inline made the simulator strictly
        faster than Chrome (response step 0 against ~9); fetching only the full
        mesh made it much slower -- 71.5 steps against Chrome's 2.0 under
        production stepping, ~1.0 s against ~0.08 s (883638). The cause is that
        NG requests the coarsest adequate level of the multi-resolution mesh
        and refines later, while we fetched 73k-340k vertices every time:
        measured 0.71 s median at lod 0 against 0.29-0.48 s at the coarsest,
        and Chrome's own misses land in ~0.08-0.35 s.

        So a select shows a coarse mesh at roughly Chrome's latency and sharpens
        after, instead of showing nothing for a second. `block=True` at reset
        goes straight to the full mesh: the first observation has to be
        complete, and Chrome has likewise settled before an episode starts.
        """
        # meshblock (zmax-left): block only until SOMETHING is visible — the
        # coarse mesh at ~0.3-0.5s — and refine async as usual. Blocking on the
        # FULL lod0 (0.7-3.8s) for every select collapsed under the exploration
        # select-storm (job 991740, same mechanism as the "fresh" tile collapse).
        # `block` (resets, "fresh") keeps full-res semantics: settled = lod0.
        coarse_block = self.pane_mode == "meshblock" and not block
        for rid in self._mesh_ids(S.visible_segments(segments)):
            if rid in self._mesh_futs or (self._renderer.has_mesh(rid)
                                          and rid not in self._mesh_fine):
                continue
            # lod 0 when blocking (reset) or when this is the refinement
            # pass for a segment already showing its coarse level.
            lod = 0 if (block or rid in self._mesh_fine) else self.MESH_COARSE_LOD
            # Claim a speculative slice-candidate fetch when one is already in
            # flight (or done) for this segment at the level we want.
            spec = (self._spec_futs.pop(rid, None)
                    if lod == self.MESH_COARSE_LOD else None)
            parts = None
            if spec is None and self._is_local(rid):
                parts = self.edits.mesh_parts(int(rid))
                if not parts["roots"] and not parts["l2"]:
                    if rid not in self._mesh_missing:
                        logger.warning("segment %s has no mesh parts", rid)
                        self._mesh_missing.add(rid)
                    continue
                # Fragments have one resolution, so a piece is fetched once, final.
                if parts["l2"]:
                    lod = 0
            try:
                if spec is not None:
                    fut = spec
                elif parts is not None:
                    fut = self._mesh_pool().submit(worker_mesh_parts, self.source,
                                                   parts["roots"], parts["l2"], lod)
                else:
                    fut = self._mesh_pool().submit(worker_mesh, self.source, rid, lod)
                if (lod != 0 and parts is None and rid not in self._fine_futs
                        and self._concurrent_fine()):
                    self._fine_futs[rid] = self._mesh_pool(1).submit(
                        worker_mesh, self.source, rid, 0)
                self._mesh_futs[rid] = (lod, fut)
                self._mesh_due[rid] = self._steps + self._mesh_lag
                self._mesh_t0[rid] = (time.monotonic(), self._steps)
            except Exception as e:  # noqa: BLE001
                logger.warning("mesh submit for %s failed (%s)", rid, e)
                self._heal_mesh_pools(e)
        for rid in list(self._fine_futs):
            fut = self._fine_futs[rid]
            if not (fut.done() or block):
                continue
            del self._fine_futs[rid]
            try:
                v, vn, f, *_ = fut.result(timeout=240)
            except Exception as e:  # noqa: BLE001 - the coarse path still refines
                logger.warning("full mesh fetch for segment %s failed (%s)", rid, e)
                continue
            self._renderer.load_mesh(rid, v, f, normals=vn, replace=True)
            self._record_mesh_zmax(rid, v)
            self._mesh_fine.discard(rid)
            self._fine_loaded.add(rid)
            pending = self._mesh_futs.pop(rid, None)      # the coarse one is now moot
            if pending is not None:
                pending[1].cancel()
                self._mesh_due.pop(rid, None)
                self._mesh_t0.pop(rid, None)
        for rid in list(self._mesh_futs):
            lod, fut = self._mesh_futs[rid]
            # meshblock waits only for segments with NO mesh at all; in-flight
            # lod0 refinements of already-visible segments stay asynchronous.
            must_wait = block or (coarse_block
                                  and not self._renderer.has_mesh(rid))
            if not (must_wait or fut.done()):
                continue
            if not must_wait and self._steps < self._mesh_due.get(rid, 0):
                continue      # landed early; hold it to the modelled lag
            del self._mesh_futs[rid]
            self._mesh_due.pop(rid, None)
            t0 = self._mesh_t0.pop(rid, None)
            if t0 is not None:
                logger.info("mesh %s lod%d on screen after %.2fs / %d steps",
                            rid, lod, time.monotonic() - t0[0], self._steps - t0[1])
            try:
                v, vn, f, *rest = fut.result(timeout=240 if must_wait else None)
                # A coarse request can come back at full resolution (graphene
                # meshes have one level; some roots lack coarse levels):
                # then there is nothing to refine, and refetching it doubled
                # the time to a settled mesh.
                full = lod == 0 or bool(rest and rest[0])
                if rid in self._fine_loaded and self._renderer.has_mesh(rid):
                    continue                  # the full level landed first; keep it
                self._renderer.load_mesh(rid, v, f, normals=vn, replace=full)
                self._record_mesh_zmax(rid, v)
            except Exception as e:  # noqa: BLE001
                logger.warning("mesh fetch for segment %s failed (%s)", rid, e)
                continue
            if full:
                dup = self._fine_futs.pop(rid, None)   # its twin full request is now moot
                if dup is not None:
                    dup.cancel()
            if full or rid in self._fine_futs:   # nothing left to refine, or already on its way
                self._mesh_fine.discard(rid)
            else:
                # Coarse level is on screen; queue the refinement.
                self._mesh_fine.add(rid)

    def _record_mesh_zmax(self, rid: str, vertices_nm) -> None:
        """Cache the mesh's intrinsic z extent in VOXEL units (matching the
        obs position). lod0 refinements overwrite the coarse estimate."""
        try:
            znm = float(np.asarray(vertices_nm)[:, 2].max())
            vz = np.asarray(self._voxel_nm).reshape(-1)
            self._mesh_zmax[str(rid)] = znm / float(vz[2] if vz.size >= 3 else vz[0])
        except Exception:  # noqa: BLE001  advisory cache; never break a load
            pass

    def mesh_zmax(self, rid) -> float | None:
        """Intrinsic z-max (voxel units) of a segment whose mesh has loaded,
        else None. Backs the zmax-left exploration reward."""
        return self._mesh_zmax.get(str(rid))

    # ------------------------------------------------------------------ frames

    def _render_left(self, tiles: dict[str, Any]) -> np.ndarray:
        """2D xy EM pane, composed from the cached raster + id map.

        Memoized on the VISIBLE SET, not just on the tiles: a selection change
        re-tints from data already in hand, with no fetch, which is what
        Neuroglancer does. The EM resample (the priciest per-step CPU) already
        happened in the fetch worker, so this is a mask-and-blend.
        """
        vis = S.visible_segments(self._state["segments"])
        cached = tiles.get("left_canvas")
        if cached is not None and tiles.get("left_vis") == (vis, self.shatter):
            return cached
        ids, tint_vis = self._tint_inputs(tiles, vis)
        canvas = compose_left_parts(tiles.get("em"), ids, tint_vis)
        tiles["left_canvas"], tiles["left_vis"] = canvas, (vis, self.shatter)
        return canvas

    def _render_right(self, tiles: dict[str, Any]) -> np.ndarray:
        st = self._state
        ids = S.visible_segments(st["segments"])
        # A segment selected mid-episode (double-click) has no mesh yet.
        # "fresh": block until the FULL mesh is resident (settled = lod0).
        # "meshblock": _ensure_meshes waits only until the COARSE mesh is
        # visible (never-invisible at ~0.3-0.5s), refining async as usual.
        self._ensure_meshes(ids, block=self.pane_mode == "fresh")
        draw, colors = [], []
        for r in ids:
            parts = self._mesh_ids([r])
            draw += parts
            colors += [segment_color(int(r))] * len(parts)
        pos_nm = np.asarray(st["position"], dtype=np.float64) * self._voxel_nm
        plane = tiles["plane"]
        if plane is not None and tiles.get("ids") is not None:
            key = ("plane_rgb", ids, self.shatter)
            if tiles.get("plane_key") != key:
                tint_ids, tint_vis = self._tint_inputs(tiles, ids)
                tiles["plane_rgb"] = tint_plane(plane, tint_ids, tint_vis)
                tiles["plane_key"] = key
            plane = tiles["plane_rgb"]
        pane = self._renderer.render(
            draw, pos_nm, st["projectionOrientation"],
            float(st["projectionScale"]) * SCALE_CAL_NM,
            colors,
            em_tile=plane,
            em_extent_nm=(tiles["ext"][0] * pane2d_mod.PLANE_EXT_SCALE,
                          tiles["ext"][1] * pane2d_mod.PLANE_EXT_SCALE),
            em_gain=EM_GAIN)
        out = np.zeros((PANE, PANE, 3), dtype=np.uint8)
        # Composited TOOLBAR_3D rows down (the 3D panel's own origin), the last
        # PANE_3D_SHIFT rendered rows falling off the bottom.
        out[TOOLBAR_3D:] = pane[:PANE_H_3D]
        return out

    def _render(self, block_tiles: bool) -> np.ndarray:
        tiles = self._fetch_tiles(block=block_tiles)
        fut = tiles.get("ids_fut")
        if fut is not None and (fut.done() or block_tiles):
            # Mapping landed (or this observation must be exact): it is now
            # cached, so re-labelling answers without a request.
            tiles.pop("ids_fut", None)
            try:
                fut.result()
            except Exception as e:  # noqa: BLE001 - relabel retries the lookup
                logger.warning("supervoxel mapping failed (%s); retrying", e)
            self._set_labels(tiles, tiles["sv_payload"])
            if block_tiles and tiles.get("ids_fut") is not None:
                tiles.pop("ids_fut").result()
                self._set_labels(tiles, tiles["sv_payload"])
        if (self.edits is not None and tiles.get("sv_payload") is not None
                and tiles.get("seg_version") != self.edits.version):
            self._set_labels(tiles, tiles["sv_payload"])
            if block_tiles and tiles.get("ids_fut") is not None:
                tiles.pop("ids_fut").result()
                self._set_labels(tiles, tiles["sv_payload"])
        if self._region_fut is not None and self._region_fut.done():
            fut, self._region_fut = self._region_fut, None
            try:
                svs = fut.result()
                if svs is not None:
                    self.edits.prefetch_supervoxels(svs)
            except Exception as e:  # noqa: BLE001 - prefetch only
                logger.warning("region supervoxel prefetch failed (%s)", e)
        self._prefetch_slice_candidates(tiles)
        panes = []
        if self.layout.left_pane:
            panes.append(self._render_left(tiles))
        if self.layout.right_pane:
            panes.append(self._render_right(tiles))
        return panes[0] if len(panes) == 1 else np.concatenate(panes, axis=1)

    def _prefetch_slice_candidates(self, tiles: dict[str, Any]) -> None:
        """Speculatively fetch coarse meshes for the largest segments on the
        current 2D slice — the candidates a left-pane double-click can select.

        Runs once per adopted tile set (memoized on the tiles dict), only when
        no REAL selection fetch is pending (speculation never queues ahead of
        one), and keeps at most a bounded set of unclaimed futures. Claimed by
        _ensure_meshes on selection, so a hop pays no fetch latency when its
        target was on-slice long enough for the speculation to land.
        """
        k = self._spec_k
        if (not k or not tiles or tiles.get("spec_done")
                or tiles.get("ids") is None or self._mesh_futs):
            return
        tiles["spec_done"] = True
        ids_map = tiles["ids"]
        uniq, counts = np.unique(ids_map, return_counts=True)
        min_px = ids_map.size * 0.001
        submitted = 0
        for i in np.argsort(counts)[::-1]:
            if counts[i] < min_px or int(uniq[i]) == 0:
                continue
            rid = str(int(uniq[i]))
            if (rid in self._spec_futs or rid in self._mesh_futs
                    or self._renderer.has_mesh(rid) or self._is_local(rid)):
                continue
            try:
                self._spec_futs[rid] = self._mesh_pool().submit(
                    worker_mesh, self.source, rid, self.MESH_COARSE_LOD)
            except Exception as e:  # noqa: BLE001
                logger.warning("candidate prefetch submit failed (%s)", e)
                self._heal_mesh_pools(e)
                return
            submitted += 1
            if submitted >= k:
                break
        # Evict oldest unclaimed speculation beyond the retention bound; a
        # done future just holds decoded arrays until GC, cancel is a no-op.
        while len(self._spec_futs) > 3 * k:
            self._spec_futs.pop(next(iter(self._spec_futs))).cancel()
