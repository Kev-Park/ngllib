"""`Environment` plus FlyWire's edit tools.

Actions 0-3 keep their meaning, except that a left click (0) picks while merge
or cut mode is on -- exactly as in FlyWire, where `m`/`c` turn plain clicks
into edit picks. The added action types are the tools' keys and buttons:

    4 merge mode (m)    5 cut mode (c)     6 split point (Ctrl+click, tool armed)
    7 switch group (g)  8 perform multicut 9 abort multicut
    10 undo             11 redo

`info["proofread"]` carries the tool state and `info["proofread_event"]` the
verb, status message and edit result of the step, so a recording holds every
edit. The base action space is a prefix of this one, so the base env's
checkpoints do not load here and this env never changes the base one.
"""

from __future__ import annotations

import dataclasses

from gymnasium import spaces

from ..environment import Environment
from .session import ProofreadingSession

VERBS = {4: "merge_mode", 5: "cut_mode", 6: "split_point", 7: "switch_group",
         8: "multicut", 9: "abort", 10: "undo", 11: "redo"}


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
        if self.reset_edits and hasattr(edits, "reset"):
            edits.reset()
        self.session = ProofreadingSession(edits)
        obs, info = super().reset(seed=seed, options=options)
        info["proofread"] = self.session.summary()
        return obs, info

    def _apply_action(self, action) -> None:
        kind = int(action["action_type"])
        if kind < 4 and not (kind == 0 and self.session.mode):
            return super()._apply_action(action)
        x, y = (float(v) for v in action["mouse_xy"])
        state, s = self._state, self.session
        verb = "pick" if kind == 0 else VERBS[kind]
        result = None
        if verb == "pick":
            state, msg, result = s.pick(self._renderer.pick(x, y), state)
        elif verb in ("merge_mode", "cut_mode"):
            msg = s.toggle("merge" if verb == "merge_mode" else "cut")
        elif verb == "split_point":
            msg = s.add_split_point(self._renderer.pick(x, y), state)
        elif verb == "switch_group":
            msg = s.switch_group()
        elif verb == "multicut":
            state, msg, result = s.perform(state)
        elif verb == "abort":
            msg = s.abort()
        else:
            state, msg, result = (s.undo if verb == "undo" else s.redo)(state)
        if result is not None:
            self._renderer.set_state(state)
        self._event = {"verb": verb, "xy": [x, y], "message": msg,
                       "edit": dataclasses.asdict(result) if result is not None else None}

    def step(self, action):
        self._event = None
        obs, reward, terminated, truncated, info = super().step(action)
        info["proofread"] = self.session.summary()
        info["proofread_event"] = self._event
        return obs, reward, terminated, truncated, info
