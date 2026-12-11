"""The proofreading viewer engine as an `Environment` backend.

`ViewerRenderer` is a `ngllib.renderer.Renderer` over `HeadlessViewer`: the
engine a proofreader's browser talks to draws the agent's observation, and the
agent's clicks go through the same bindings a mouse does. Everything else --
spaces, rewards, episode bookkeeping, the wrappers and policies built on
`Environment` -- is unchanged, so an agent trained on the other backends runs
here and the reverse.

The frame keeps the shared capture geometry (`PaneLayout`): the cross-section
on the left half, the 3D view on the right, under a band the height of
Neuroglancer's toolbar (black: the viewer's own chrome is HTML, not pixels the
engine draws).

By default an observation waits until everything it shows has loaded, so it
does not depend on timing; with the disk cache (`ngllib.proofread.cache`) a
place seen before costs no request. That is only fast where places repeat: a
jump to a place never seen is a round trip to the data servers (1-2 s
measured on FlyWire). `wait=False` returns what is loaded, as a person sees a
view fill in and as the simulator backend's 2D pane does; `step_timeout`
bounds the wait instead (0.1 = at most 100 ms per step). The first
observation of an episode always waits. `incomplete / observations` says how
often a frame was drawn with something still loading.

`static_roots` (on by default here, off in the interactive viewer) tints the
sections from the dataset's static root-id volume while no edit needs
supervoxels -- what the simulator backend shows, with no graph-server lookup
(`Viewer._seg_layer`). `prefetch_edits=False` stops warming every selected
segment's graph, for tasks that never cut.
"""

from __future__ import annotations

import copy
import logging
import os
import time
from typing import Any

import numpy as np

from ... import state as S
from ...dataset import DatasetSpec, ngl_state_from_viewer, split_state_url
from ...errors import RendererError
from ...events import EventLog
from ...renderer import PaneLayout
from .headless import HeadlessViewer
from .viewer import DATASETS

logger = logging.getLogger(__name__)
TOOLBAR_CSS = 34            # Neuroglancer's layer bar: 17 captured px at the calibrated 0.5
VIEW_KEYS = ("position", "crossSectionScale", "projectionScale", "projectionOrientation", "segments")


class ViewerRenderer:
    warm_after_steps = 0    # warming is background fetches: start at once

    def __init__(self, *, window_size: tuple[int, int] = (1800, 900), capture_scale: float = 0.5,
                 image_size: tuple[int, int] | None = None, left_pane: bool = False,
                 right_pane: bool = True, dataset: str = "public", wait: bool = True,
                 step_timeout: float = 15.0, reset_timeout: float = 60.0,
                 coarse_meshes: bool = True, fetch_workers: int = 2, tile_budget_mb: int = 128,
                 static_roots: bool = True, prefetch_edits: bool = True, start_timeout: float = 300.0,
                 settings: dict[str, Any] | None = None, mesh_budget_mb: int = 384, mesh_slots: int = 32):
        self.layout = PaneLayout(window_size=window_size, capture_scale=capture_scale,
                                 image_size=image_size, left_pane=left_pane, right_pane=right_pane)
        if dataset not in DATASETS:
            raise ValueError(f"dataset must be one of {sorted(DATASETS)}")
        self.dataset_key = dataset
        spec = DATASETS[dataset]
        self.dataset = DatasetSpec(em_url=spec["em"], seg_url=spec["seg"],
                                   voxel_nm=tuple(spec["voxel_nm"]), mesh_url=spec["mesh"])
        self.wait = wait
        self.step_timeout = float(step_timeout)
        self.reset_timeout = float(reset_timeout)
        self._coarse = coarse_meshes
        self._fetch_workers = int(fetch_workers)
        self._tile_budget_mb = int(tile_budget_mb)
        self._static_roots = bool(static_roots)
        self._prefetch_edits = bool(prefetch_edits)
        self.start_timeout = float(start_timeout)
        # Per environment, and a node runs dozens: 32 (coarse) meshes at once, 384 MB of them.
        self._mesh_budget_mb, self._mesh_slots = int(mesh_budget_mb), int(mesh_slots)
        # The viewer's own settings (the Rendering tab and the menu toggles),
        # e.g. {"showSlices": False, "segmentation": {"meshes": False}}.
        self._settings = copy.deepcopy(settings or {})
        self.events = EventLog(path_template="")     # replaced by the environment
        self.hv: HeadlessViewer | None = None
        self._after_reset = False
        self.timeouts = 0                            # observations returned before they were complete
        self.timeout_kinds: dict[str, int] = {}      # what they were still waiting for
        self.wait_seconds = 0.0                      # time spent waiting for views to complete
        self.wait_by_kind: dict[str, float] = {}     # seconds until each kind of data was last pending
        self.observations = 0
        self.incomplete = 0                          # observations drawn while something was still loading
        self.incomplete_kinds: dict[str, int] = {}   # ... by what was loading

    # ------------------------------------------------------------------ geometry

    @property
    def _pane_css(self) -> tuple[int, int]:
        W, H = self.layout.window_size
        return W // 2, H - TOOLBAR_CSS

    def _pane_at(self, x: float, y: float):
        """(pane name, x, y in that pane's CSS px), or None on the toolbar."""
        if y < TOOLBAR_CSS:
            return None
        half = self.layout.window_size[0] // 2
        return ("xy", x, y - TOOLBAR_CSS) if x < half else ("3d", x - half, y - TOOLBAR_CSS)

    # ------------------------------------------------------------------ state

    def _viewer_state(self, state: dict[str, Any]) -> dict[str, Any]:
        st = S.coerce(state)
        out = copy.deepcopy(self._base)
        out.update({k: copy.deepcopy(st[k]) for k in VIEW_KEYS})
        return out

    def default_state(self) -> dict[str, Any]:
        return S.coerce({k: copy.deepcopy(v) for k, v in DATASETS[self.dataset_key]["start"].items()
                         if k in VIEW_KEYS})

    # ------------------------------------------------------------------ lifecycle

    def open(self) -> None:
        if self.hv is not None:
            return
        settings = copy.deepcopy(self._settings)
        if self._coarse:
            settings.setdefault("segmentation", {}).setdefault("meshResolution", "coarse")
        # Memory is per ENVIRONMENT here, and a node runs dozens: a person's
        # viewer keeps 1 GB of tiles and, in each fetch worker, 256 MB of
        # chunks per resolution level per layer -- 32 environments of that
        # passed 300 GB in 18 minutes of training. The workers read the chunk
        # budget from the environment variable when they start.
        os.environ.setdefault("NGL_APP_CHUNK_LRU_MB", "16")
        # Starting reads the dataset's description from its servers. They have
        # short outages (FlyWire's graph server: 502/503 for a few minutes,
        # twice in one night), and an environment that gives up after seconds
        # takes its whole runner down with it: keep trying for a few minutes.
        delay, deadline = 5.0, time.monotonic() + self.start_timeout
        while True:
            try:
                self.hv = HeadlessViewer(self.dataset_key, panes={"xy": self._pane_css, "3d": self._pane_css},
                                         scale=self.layout.capture_scale, layout="xy-3d",
                                         state={"settings": settings}, fetch_workers=self._fetch_workers,
                                         tile_budget_mb=self._tile_budget_mb, static_roots=self._static_roots,
                                         prefetch_edits=self._prefetch_edits,
                                         mesh_budget_mb=self._mesh_budget_mb, mesh_slots=self._mesh_slots)
                break
            except Exception as e:  # noqa: BLE001 - one error type for the environment
                if time.monotonic() + delay > deadline:
                    raise RendererError(f"viewer engine failed to start: {type(e).__name__}: {e}") from e
                logger.warning("viewer engine start failed (%s: %s); retrying in %.0f s", type(e).__name__, e, delay)
                time.sleep(delay)
                delay = min(delay * 2, 60.0)
        v = self.hv.viewer
        if v.gl is None:
            raise RendererError(v.gl_error or "viewer engine has no OpenGL context")
        # What a state from the environment does not carry: layout and settings.
        self._base = {k: copy.deepcopy(val) for k, val in v.state.items() if k not in VIEW_KEYS}

    def close(self) -> None:
        if self.hv is not None:
            self.hv.close()
            self.hv = None

    def warm(self, state: dict[str, Any]) -> None:
        if self.hv is None:
            return
        try:
            self.hv.prefetch(self._viewer_state(state))
        except Exception as e:  # noqa: BLE001 - a hint only
            logger.warning("viewer warm failed (%s)", e)

    def reset_to(self, state: dict[str, Any] | str) -> None:
        if isinstance(state, str):
            state = ngl_state_from_viewer(split_state_url(state)[1])
        self.open()
        self.hv.reset(self._viewer_state(state))
        self._after_reset = True

    def set_state(self, state: dict[str, Any]) -> None:
        self.hv.send({"t": "cmd", "name": "set_state", "args": {"state": self._viewer_state(state)}})

    def click(self, kind: str, x: float, y: float, modifiers: str) -> None:
        at = self._pane_at(float(x), float(y))
        if at is None:
            return
        pane, px, py = at
        mods = {m.strip().lower() for m in (modifiers or "").split(",") if m.strip()}
        keys = {"ctrl": "ctrl" in mods or "control" in mods, "shift": "shift" in mods, "alt": "alt" in mods}
        base = {"pane": pane, "x": px, "y": py, **keys}
        if kind == "double_click":
            self.hv.send({"t": "dblclick", **base})
        elif kind in ("left_click", "right_click"):
            button = 0 if kind == "left_click" else 2
            self.hv.send({"t": "down", "button": button, **base}, {"t": "up", "button": button, **base})
        else:
            raise ValueError(f"unknown click kind {kind!r}")

    def observe(self) -> tuple[dict[str, Any], np.ndarray]:
        hv = self.hv
        if self.wait or self._after_reset:
            t0 = time.monotonic()
            done = self._settle(self.reset_timeout if self._after_reset else self.step_timeout)
            self.wait_seconds += time.monotonic() - t0
            if not done:
                self.timeouts += 1
                kinds = "+".join(k for k, on in hv.pending().items() if on) or "redraw"
                self.timeout_kinds[kinds] = self.timeout_kinds.get(kinds, 0) + 1
                if self.timeouts <= 5:
                    st = hv.viewer.state
                    logger.warning("view incomplete after %.0f s (%s): position=%s xs=%.3g proj=%.4g segments=%d "
                                   "tiles in flight=%d failures=%d last=%s",
                                   time.monotonic() - t0, kinds, [round(c) for c in st["position"]],
                                   st["crossSectionScale"], st["projectionScale"], len(st["segments"]),
                                   hv.viewer.tiles.pending(), hv.viewer.tiles.failures, hv.viewer.tiles.last_error)
        self._after_reset = False
        panes = hv.render()
        self.observations += 1
        pend = [k for k, on in hv.pending().items() if on]
        self.incomplete += bool(pend)
        for k in pend:
            self.incomplete_kinds[k] = self.incomplete_kinds.get(k, 0) + 1
        if self.observations % 500 == 0:
            n = self.observations
            logger.info("viewer backend: %d observations, %.1f%% drawn while still loading (%s), %.0f ms mean wait, %d timeouts",
                        n, 100 * self.incomplete / n,
                        ", ".join(f"{k} {100 * c / n:.0f}%" for k, c in sorted(self.incomplete_kinds.items())),
                        1000 * self.wait_seconds / n, self.timeouts)
        state = S.coerce({k: copy.deepcopy(hv.viewer.state[k]) for k in VIEW_KEYS if k in hv.viewer.state})
        return state, self._frame(panes)

    def mesh_zmax(self, rid) -> float | None:
        """Intrinsic z-max (voxel units) of a segment whose mesh has loaded,
        else None -- the optional backend method the simulator also provides,
        which climbing tasks read as metadata (never an observation). Without
        it such a task's reward silently loses the terms built on it."""
        if self.hv is None:
            return None
        try:
            return self.hv.viewer.mesh_zmax(int(str(rid).lstrip("!")))
        except ValueError:
            return None

    def _settle(self, timeout: float) -> bool:
        """`HeadlessViewer.settle`, also adding to `wait_by_kind` how long the
        view waited for each kind of data (they overlap: tiles and meshes
        load at the same time)."""
        hv = self.hv
        t0 = time.monotonic()
        last: dict[str, float] = {}
        while True:
            hv.render()
            pend = hv.pending()
            now = time.monotonic() - t0
            for k, on in pend.items():
                if on:
                    last[k] = now
            done = not any(pend.values()) and not hv.viewer._dirty
            if done or now > timeout:
                break
            hv.idle()
        for k, t in last.items():
            self.wait_by_kind[k] = self.wait_by_kind.get(k, 0.0) + t
        return done

    def _frame(self, panes: dict[str, np.ndarray]) -> np.ndarray:
        H, W, _ = self.layout.frame_shape
        both = self.layout.left_pane and self.layout.right_pane
        pw = W // 2 if both else W
        top = round(TOOLBAR_CSS * self.layout.capture_scale)
        frame = np.zeros((H, W, 3), dtype=np.uint8)
        names = [n for n, on in (("xy", self.layout.left_pane), ("3d", self.layout.right_pane)) if on]
        for i, name in enumerate(names):
            img = panes[name]
            h, w = min(img.shape[0], H - top), min(img.shape[1], pw)
            frame[top:top + h, i * pw:i * pw + w] = img[:h, :w]
        return frame
