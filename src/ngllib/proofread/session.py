"""FlyWire's edit tools as a state machine over picks, independent of any UI.

Behaviour follows ngl.flywire.ai as surveyed on 2026-11-30 (see
out/2026-11-30_flywire-ui-survey/SURVEY.md): `m` toggles two-point merge and
`c` two-point cut, each cancelling the other; with one on, the first pick is the
source and the second executes. Multicut collects red then blue split points --
only on visible segments, all on one root, never the same supervoxel twice --
switches groups, and performs or aborts. Every call returns the status message
FlyWire would show, so any front end can display it.

A front end turns clicks into `Pick`s (supervoxel, its current segment, the
point in nm) and applies the returned state; this module never renders.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

from .chunkedgraph import EditError, EditResult, Point


@dataclass(frozen=True)
class Pick:
    sv: int
    root: int
    position_nm: tuple[float, float, float]

    @property
    def point(self) -> Point:
        return (self.sv, self.position_nm)


def apply_edit(state: dict[str, Any], result: EditResult) -> dict[str, Any]:
    """The state after an edit: removed roots leave the segment list and the
    new ones take the first removed root's place, visible (as FlyWire does for
    both merges and cuts)."""
    st = copy.deepcopy(state)
    removed = {int(r) for r in result.removed}
    added = [str(r) for r in result.added]
    out, placed = [], False
    for s in st.get("segments", []):
        if int(str(s).lstrip("!")) in removed:
            if not placed:
                out.extend(added)
                placed = True
            continue
        out.append(str(s))
    if not placed and added:
        out.extend(added)
    st["segments"] = out
    return st


def _visible(state) -> set[int]:
    return {int(s) for s in state.get("segments", []) if not str(s).startswith("!")}


@dataclass
class _Multicut:
    groups: tuple[list[Pick], list[Pick]] = field(default_factory=lambda: ([], []))
    active: int = 0                 # 0 = red (sources), 1 = blue (sinks)

    @property
    def root(self) -> int | None:
        pts = self.groups[0] + self.groups[1]
        return pts[0].root if pts else None


class ProofreadingSession:
    MODES = ("merge", "cut")

    def __init__(self, backend):
        self.backend = backend
        self.mode: str | None = None
        self.source: Pick | None = None
        self.multicut = _Multicut()
        self.path_points: list[Pick] = []
        self.path = None                # (n, 3) nm once found

    def _hint(self, pick: Pick) -> None:
        """Tell the backend where an edit is starting, so it can fetch the
        graph detail there while the user picks the second point."""
        prefetch = getattr(self.backend, "prefetch_point", None)
        if prefetch is not None:
            prefetch(pick.sv)

    def hover(self, pick: Pick | None) -> None:
        """For a front end with a cursor: while a tool is on, what is under
        the mouse is the likely next click, so fetch its graph detail now."""
        if pick is not None and pick.root and (self.mode or self.multicut.root or self.path_points):
            self._hint(pick)

    # ------------------------------------------------------------------ two-point tools

    def toggle(self, mode: str) -> str:
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}; got {mode!r}")
        self.source = None
        if self.mode == mode:
            self.mode = None
            return f"{mode.title() if mode == 'merge' else 'Split'} mode deactivated."
        self.mode = mode
        return f"{'Merge' if mode == 'merge' else 'Split'} mode activated."

    def pick(self, pick: Pick | None, state: dict[str, Any]):
        """(state, message, result | None) for a click while a two-point tool is on."""
        if self.mode is None:
            return state, "", None
        word = "merge" if self.mode == "merge" else "split"
        if pick is None or not pick.root:
            return state, "The selected point is not associated with any segment", None
        if self.source is None:
            self.source = pick
            self._hint(pick)
            return state, f"Selected {pick.sv} as source for {word}. Pick a sink.", None
        source, self.source = self.source, None
        try:
            if self.mode == "merge":
                result = self.backend.merge(source.point, pick.point)
            else:
                result = self.backend.split([source.point], [pick.point])
        except EditError as e:
            return state, f"{word.title()} failed: {e}", None
        return apply_edit(state, result), f"{word.title()} done.", result

    # ------------------------------------------------------------------ multicut

    def add_split_point(self, pick: Pick | None, state: dict[str, Any]) -> str:
        mc = self.multicut
        if pick is None or not pick.root:
            return "The selected point is not associated with any segment"
        if pick.root not in _visible(state):
            return "The selected supervoxel is of an unselected segment"
        if mc.root is not None and pick.root != mc.root:
            return (f"The selected supervoxel has root segment {pick.root}, but the supervoxels "
                    f"already selected have root {mc.root}")
        if any(p.sv == pick.sv for p in mc.groups[0] + mc.groups[1]):
            return f"Supervoxel {pick.sv} has already been selected"
        mc.groups[mc.active].append(pick)
        self._hint(pick)
        return f"set graph {'red' if mc.active == 0 else 'blue'} split point"

    def switch_group(self) -> str:
        self.multicut.active ^= 1
        return f"set graph {'red' if self.multicut.active == 0 else 'blue'} split point"

    def abort(self) -> str:
        self.multicut = _Multicut()
        return "Multicut aborted."

    def perform(self, state: dict[str, Any]):
        red, blue = self.multicut.groups
        if not red or not blue:
            return state, "Multicut needs at least one red and one blue point", None
        try:
            result = self.backend.split([p.point for p in red], [p.point for p in blue])
        except EditError as e:
            return state, f"Split failed: {e}", None
        self.multicut = _Multicut()
        return apply_edit(state, result), "Split done.", result

    # ------------------------------------------------------------------ find path

    def add_path_point(self, pick: Pick | None, state: dict[str, Any]) -> str:
        """Source, then target (Ctrl+click with Find Path armed); a third
        point starts a new pair."""
        if pick is None or not pick.root:
            return "The selected point is not associated with any segment"
        if pick.root not in _visible(state):
            return "The selected supervoxel is of an unselected segment"
        if len(self.path_points) >= 2:
            self.path_points, self.path = [], None
        if self.path_points and self.path_points[0].root != pick.root:
            return "Source and target must be on the same segment"
        self.path_points.append(pick)
        return "Path source set." if len(self.path_points) == 1 else "Path target set."

    def find_path(self) -> str:
        if len(self.path_points) != 2:
            return "Select a source and target to find a (very rough) path between the two."
        try:
            self.path = self.backend.find_path(*(p.point for p in self.path_points))
        except EditError as e:
            return f"Find path failed: {e}"
        return f"Path found ({len(self.path)} points)."

    def clear_path(self) -> str:
        self.path_points, self.path = [], None
        return "Path cleared."

    # ------------------------------------------------------------------ history

    def undo(self, state: dict[str, Any]):
        try:
            result = self.backend.undo()
        except EditError as e:
            return state, str(e), None
        return apply_edit(state, result), "Undone.", result

    def redo(self, state: dict[str, Any]):
        try:
            result = self.backend.redo()
        except EditError as e:
            return state, str(e), None
        return apply_edit(state, result), "Redone.", result

    def summary(self) -> dict[str, Any]:
        """Tool state for observations, recordings and any front end."""
        def pts(group):
            return [{"sv": p.sv, "root": p.root, "nm": list(p.position_nm)} for p in group]
        return {
            "mode": self.mode,
            "source": None if self.source is None else {"sv": self.source.sv, "root": self.source.root},
            "multicut": {"red": pts(self.multicut.groups[0]), "blue": pts(self.multicut.groups[1]),
                         "active": "red" if self.multicut.active == 0 else "blue"},
            "path": {"points": pts(self.path_points),
                     "nm": None if self.path is None else self.path.tolist()},
        }
