"""`Environment` plus FlyWire's edit tools.

Actions 0-3 keep their meaning, except that a left click (0) picks while merge
or cut mode is on -- exactly as in FlyWire, where `m`/`c` turn plain clicks
into edit picks. The added action types are the tools' keys and buttons:

    4 merge mode (m)     5 cut mode (c)      6 split point (Ctrl+click, tool armed)
    7 switch group (g)   8 perform multicut  9 abort multicut
    10 undo              11 redo             12 path point (Ctrl+click, Find Path armed)
    13 find path         14 clear path       15 shatter (Ctrl+S)

Picks work in both panes. `info["proofread"]` carries the tool state (including
a found path) and `info["proofread_event"]` the verb, status message and edit
result of the step, so a recording holds every edit. Time control is a reset
option, `options={"timestamp": unix_seconds}` (None = latest). The base env's
checkpoints do not load here, and this env never changes the base one.
"""

from __future__ import annotations

import dataclasses

from gymnasium import spaces

from .. import state as S
from ..environment import Environment
from .session import ProofreadingSession

VERBS = {4: "merge_mode", 5: "cut_mode", 6: "split_point", 7: "switch_group",
         8: "multicut", 9: "abort", 10: "undo", 11: "redo", 12: "path_point",
         13: "find_path", 14: "clear_path", 15: "shatter"}


class ProofreadingEnvironment(Environment):
    def __init__(self, *, backend, reset_edits: bool = True, **kwargs):
        """`backend` must provide live segmentation (`SimulatorRenderer(edits=...)`).
        `reset_edits` clears sandboxed edits at every reset; server edits persist."""
        if getattr(backend, "edits", None) is None or not hasattr(backend, "pick"):
            raise TypeError("ProofreadingEnvironment needs a renderer with live segmentation, "
                            "e.g. SimulatorRenderer(edits=LocalEdits(...))")
        self.session = ProofreadingSession(backend.edits)
        self.reset_edits = reset_edits
        self._event = None
        super().__init__(backend=backend, **kwargs)

    def _build_action_space(self) -> spaces.Dict:
        space = super()._build_action_space()
        space.spaces["action_type"] = spaces.Discrete(4 + len(VERBS))
        return space

    def reset(self, *, seed=None, options=None):
        edits = self.session.backend
        options = dict(options or {})
        if "timestamp" in options and hasattr(edits, "set_timestamp"):
            edits.set_timestamp(options.pop("timestamp"))
        if self.reset_edits and hasattr(edits, "reset"):
            edits.reset()
        self.session = ProofreadingSession(edits)
        obs, info = super().reset(seed=seed, options=options or None)
        self._prefetch_visible(info["json_state"])
        info["proofread"] = self.session.summary()
        return obs, info

    def _prefetch_visible(self, state) -> None:
        """Fetch each visible segment's graph in the background: a cut on it
        is then local work only. While an edit tool is on, also fetch the
        supervoxel detail of the view, where its next click will land."""
        edits = self.session.backend
        visible = [int(s) for s in S.visible_segments(state.get("segments", []))]
        if hasattr(edits, "prefetch_segment"):
            for sid in visible:
                edits.prefetch_segment(sid)
        s = self.session
        tool_on = s.mode is not None or s.multicut.root is not None or s.path_points
        if tool_on and hasattr(edits, "prefetch_view") and hasattr(self._renderer, "view_box_nm"):
            lo, hi = self._renderer.view_box_nm()
            for sid in visible:
                edits.prefetch_view(sid, lo, hi)
        splitting = s.mode == "cut" or s.multicut.root is not None
        if (splitting and hasattr(edits, "prefetch_parents")
                and hasattr(self._renderer, "view_supervoxels") and visible):
            key = (tuple(visible), getattr(edits, "version", 0))
            if key != getattr(self, "_parents_key", None):
                self._parents_key = key
                roots = set()
                for sid in visible:
                    roots.update(edits.segment_base_roots(sid))
                edits.prefetch_parents(self._renderer.view_supervoxels(), roots)

    def _apply_action(self, action) -> None:
        kind = int(action["action_type"])
        if kind < 4 and not (kind == 0 and self.session.mode):
            return super()._apply_action(action)
        x, y = (float(v) for v in action["mouse_xy"])
        state, s = self._state, self.session
        verb = "pick" if kind == 0 else VERBS[kind]
        result = None

        def picked():
            """The pick under the click; its mesh starts loading now, since an
            edit on it (a merge, a cut) is about to show it."""
            p = self._renderer.pick(x, y)
            if p is not None and hasattr(self._renderer, "prefetch_mesh"):
                self._renderer.prefetch_mesh(p.root)
            return p

        if verb == "pick":
            state, msg, result = s.pick(picked(), state)
        elif verb in ("merge_mode", "cut_mode"):
            msg = s.toggle("merge" if verb == "merge_mode" else "cut")
        elif verb == "split_point":
            msg = s.add_split_point(picked(), state)
        elif verb == "switch_group":
            msg = s.switch_group()
        elif verb == "multicut":
            state, msg, result = s.perform(state)
        elif verb == "abort":
            msg = s.abort()
        elif verb == "path_point":
            msg = s.add_path_point(picked(), state)
        elif verb == "find_path":
            msg = s.find_path()
        elif verb == "clear_path":
            msg = s.clear_path()
        elif verb == "shatter":
            self._renderer.shatter = not getattr(self._renderer, "shatter", False)
            msg = f"Shatter {'on' if self._renderer.shatter else 'off'}."
        else:
            state, msg, result = (s.undo if verb == "undo" else s.redo)(state)
        if result is not None:
            self._renderer.set_state(state)
        self._event = {"verb": verb, "xy": [x, y], "message": msg,
                       "edit": dataclasses.asdict(result) if result is not None else None}

    def step(self, action):
        self._event = None
        obs, reward, terminated, truncated, info = super().step(action)
        self._prefetch_visible(info["json_state"])
        info["proofread"] = self.session.summary()
        info["proofread_event"] = self._event
        return obs, reward, terminated, truncated, info
