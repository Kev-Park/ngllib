"""The viewer engine without a browser or a server, stepped by the caller.

The same state, tools, bindings and pixels a proofreader gets, for agents
(one observation per action) and for benchmarks. Messages are the client's:

    hv = HeadlessViewer("public", panes={"xy": (640, 640), "3d": (640, 640)}, scale=0.5)
    obs = hv.step([{"t": "wheel", "pane": "xy", "x": 320, "y": 320, "dy": 100}])
    obs["xy"]          # (320, 320, 3) uint8: the 640 CSS px view at half resolution

`scale` is the browser's device pixel ratio: it sets the resolution of the
frames, not what they show, so an agent can see a proofreader's field of view
in fewer pixels. Mouse coordinates stay in CSS pixels.

Frames are drawn from the tiles and meshes loaded so far, as a person sees
them arrive; `settle()` waits until the view is complete.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import FIRST_COMPLETED
from concurrent.futures import wait as wait_any
from typing import Any

import numpy as np

from ..session import ProofreadingSession
from .viewer import Viewer


logger = logging.getLogger(__name__)


class HeadlessViewer:
    def __init__(self, dataset: str = "public", *, panes: dict[str, tuple[int, int]] | None = None,
                 scale: float = 1.0, layout: str = "xy-3d", state: dict[str, Any] | None = None, **kwargs):
        self.viewer = v = Viewer(dataset=dataset, state={"layout": layout, **(state or {})}, **kwargs)
        v._setup()
        self._frames: dict[str, np.ndarray] = {}
        self.ahead_ready = True
        self.errors = 0
        self.max_cached_graph = 2_000_000     # read-cache entries the edits keep across episodes
        self._last_ahead = 0.0
        self.seconds = {"handle": 0.0, "poll": 0.0, "slices": 0.0, "3d": 0.0}
        panes = panes or {n: (640, 640) for n in v.layout_panes}
        self.send({"t": "resize", "panes": {n: list(wh) for n, wh in panes.items()}, "scale": scale})

    def send(self, *msgs: dict[str, Any]) -> None:
        """Apply the client's messages. One that fails (a data server's 502
        under a click) is dropped with the error in the status line, exactly
        as the interactive engine treats it; `errors` counts them."""
        t0 = time.perf_counter()
        for m in msgs:
            try:
                self.viewer._handle(m)
            except Exception as e:  # noqa: BLE001 - one bad message must not end the episode
                self.errors += 1
                logger.warning("message %s failed: %s: %s", m.get("t"), type(e).__name__, e)
                self.viewer._set_status(f"Error: {type(e).__name__}: {e}")
        self.seconds["handle"] += time.perf_counter() - t0

    def reset(self, state: dict[str, Any]) -> None:
        """Start an episode at `state`: sandboxed edits, tool modes and the
        undo history of the last one are dropped (edits written to a server
        stay). An edit still running is finished first, so its result cannot
        land in the new episode."""
        v = self.viewer
        if v._edit_fut is not None:
            wait_any([v._edit_fut[2]])
            v._edit_fut = None
            v._busy = None
        if hasattr(v.edits, "reset"):
            v.edits.reset(max_cached=self.max_cached_graph)
        if len(v._tile_roots) > 4000:
            v._tile_roots.clear()
        v.session = ProofreadingSession(v.edits)
        v._tool = v._drag = v._preview = None
        v._history.clear()
        v._future.clear()
        self.prefetch(None)
        self.send({"t": "cmd", "name": "set_state", "args": {"state": state}})
        v._committed = v._snapshot()

    def loading(self) -> bool:
        """Whether the view still lacks tiles, segment colours, meshes or an
        edit's result (tiles fetched ahead of the view do not count)."""
        return any(self.pending().values())

    def pending(self) -> dict[str, bool]:
        """What the view is waiting for, by kind."""
        v = self.viewer
        slices = [n for n in v.layout_panes if n != "3d"]
        return {"image": any(v._missing.get((n, "image")) for n in slices),
                "segmentation": any(v._missing.get((n, layer)) for n in slices for layer in ("segmentation", "roots")),
                "mapping": bool(v._roots_pending or v._map_wanted),
                "mesh": any(mid in v._mesh_futs for mid in v._draw_ids()[0]),
                "edit": v._edit_fut is not None}

    def prefetch(self, state: dict[str, Any] | None) -> None:
        """Load a state ahead of its use (the next episode) while this one
        runs; `ahead_ready` turns True when a `set_state` to it would draw
        complete at once."""
        self.viewer.prefetch_state(state)
        self.ahead_ready = state is None

    def render(self) -> dict[str, np.ndarray]:
        """Every pane of the layout, (H, W, 3) uint8. Only panes whose content
        changed are redrawn. The arrays are the engine's: copy to keep one."""
        v = self.viewer
        t0 = time.perf_counter()
        v._poll()
        now = time.monotonic()
        v._commit_history(now)
        if now - v._last_prefetch > 0.5:
            v._last_prefetch = now
            v._prefetch_visible()
        if v._ahead is not None and now - self._last_ahead >= 0.02:
            self._last_ahead = now
            self.ahead_ready = v._prefetch_ahead()
        t1 = time.perf_counter()
        self.seconds["poll"] += t1 - t0
        names = v.layout_panes
        for name in [n for n in names if n != "3d"] + [n for n in names if n == "3d"]:
            if name not in v._dirty and name in self._frames:
                continue
            pane = v.panes[name]
            t = time.perf_counter()
            if pane.axis is not None:
                pane.slice_rgb = v._compose_slice(pane)
                self._frames[name] = v._overlay_slice(pane, pane.slice_rgb)
                self.seconds["slices"] += time.perf_counter() - t
            else:
                self._frames[name] = v._render_3d(pane)
                self.seconds["3d"] += time.perf_counter() - t
        v._dirty.clear()
        return {n: self._frames[n] for n in names}

    def settle(self, timeout: float = 30.0) -> bool:
        """Draw until the view is complete; False if it was not in time.
        Sleeps on the fetches in flight, so a waiting environment uses no CPU."""
        t0 = time.monotonic()
        while True:
            self.render()
            if not self.loading() and not self.viewer._dirty:
                return True
            if time.monotonic() - t0 > timeout:
                return False
            self.idle()

    def idle(self, timeout: float = 0.05) -> None:
        """Sleep until a fetch in flight lands (or `timeout`)."""
        v = self.viewer
        futs = [*v.tiles.waitables(), *v._roots_pending.values(), *(f for _, f in v._mesh_futs.values()),
                *(f for f in v._ahead_roots.values() if f is not True)]
        if v._edit_fut is not None:
            futs.append(v._edit_fut[2])
        if futs:
            wait_any(futs, timeout=timeout, return_when=FIRST_COMPLETED)
        else:
            time.sleep(0.002)

    def step(self, msgs, *, wait: bool = False, timeout: float = 30.0) -> dict[str, np.ndarray]:
        """Apply one action's messages and draw. `wait` holds the frame until
        the view is complete, so the observation does not depend on timing."""
        self.send(*msgs)
        if wait:
            self.settle(timeout)
        return self.render()

    def close(self) -> None:
        self.viewer.close()
        if self.viewer.recorder is not None:
            self.viewer.recorder.close()
