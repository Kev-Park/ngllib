"""Pure viewer-state math shared by every backend.

Chrome is normative for state and action semantics: what lives here is what
Neuroglancer does, written once so the simulator cannot drift from it and so
the environment can drive Chrome with states Neuroglancer will accept. Every
function returns a new state and leaves its input untouched.

An NglState is the five-field dict `providers.NglState` describes: position
(voxels), crossSectionScale, projectionOrientation (quaternion x,y,z,w),
projectionScale, segments (strings; a leading "!" marks selected-but-hidden).
"""

from __future__ import annotations

import copy
import math
from typing import Any, Iterable, Literal

import numpy as np

from .utils.geom import euler_to_quaternion, quaternion_to_euler

Orientation = Literal["quaternion", "euler"]

REQUIRED_FIELDS = ("position", "crossSectionScale", "projectionScale")
IDENTITY_QUAT = [0.0, 0.0, 0.0, 1.0]

# Upper bound the harness has always applied to projectionScale.
PROJECTION_SCALE_MAX = 500_000.0
# The 2D pane's zoom, in canonical voxels per CSS px (~2.03 on the calibrated
# FlyWire start state, i.e. a pane ~7 um wide). Neuroglancer imposes no upper
# bound -- it accepted 1e6 verbatim (probe_xs_boundary, job 972299) -- so this
# is ours: 64 makes the pane ~230 um, already wider than any structure an
# episode navigates, and it stops a random walk from zooming out to a fetch of
# the whole volume.
CROSS_SECTION_SCALE_MAX = 64.0


def coerce(state: dict[str, Any]) -> dict[str, Any]:
    """A deep copy with the optional fields defaulted and the required ones
    checked, so every backend starts from the same shape."""
    st = copy.deepcopy(state)
    st.setdefault("projectionOrientation", list(IDENTITY_QUAT))
    st.setdefault("segments", [])
    missing = [k for k in REQUIRED_FIELDS if k not in st]
    if missing:
        raise ValueError(f"state missing required field(s) {missing}")
    st["position"] = [float(v) for v in st["position"]]
    st["segments"] = [str(s) for s in st["segments"]]
    return st


def visible_segments(segments: Iterable[Any]) -> tuple[str, ...]:
    """The VISIBLE subset, as a stable hashable key.

    NG keeps two sets (layer/segmentation/index.ts): `selectedSegments`,
    everything in the list, and `visibleSegments`, the subset that is drawn.
    `select` toggles visibility, and a selected-but-hidden segment serializes
    as "!<id>" rather than being dropped.
    """
    return tuple(str(s) for s in segments if not str(s).startswith("!"))


def normalized_quaternion(q: Iterable[float]) -> list[float]:
    """NG normalizes on both restoreState() and toJSON() (navigation_state.ts),
    so a Chrome readback is always unit length. Applied in the shared math so
    the simulator's state is too -- in `orientation="quaternion"` mode the raw
    component adds below would otherwise drift off the sphere."""
    v = [float(x) for x in q]
    n = math.sqrt(sum(x * x for x in v))
    if n == 0.0:
        return list(IDENTITY_QUAT)
    return [x / n for x in v]


def next_cross_section_scale(previous: float, requested: float) -> float:
    """The 2D pane's zoom, under the same rule as the 3D pane's.

    MEASURED 2026-09-24 (native/probe_xs_boundary, job 972299): a
    crossSectionScale of 0 or -2 leaves `viewer.state` unreadable exactly as a
    non-positive projectionScale does -- only projectionOrientation survives,
    for as long as we watched -- so a policy that zoomed the 2D pane past zero
    would kill the episode. The same keep-previous rule gives both backends a
    defined, identical answer.

    Unlike the 3D zoom there is NO upper clamp: the same probe set 1e6 and
    Neuroglancer accepted it verbatim. CROSS_SECTION_SCALE_MAX is ours, not
    NG's -- it bounds how far a random walk can zoom out, where the simulator
    would otherwise fetch a pane hundreds of microns wide.
    """
    if not (requested > 0.0) or not math.isfinite(requested):
        return float(previous)
    return float(min(CROSS_SECTION_SCALE_MAX, requested))


def next_projection_scale(previous: float, requested: float) -> float:
    """NG's `TrackableZoom.restoreState` runs `verifyFinitePositiveFloat`, so a
    zoom of 0 or below is REJECTED outright and the viewer keeps the value it
    had (7.1). The clamp the simulator used to carry (`max(1.0, ...)`) was a
    different rule, and Chrome carried none at all: navigating to a URL with a
    non-positive zoom just failed to parse. Both backends now get this.

    MEASURED 2026-09-11 (native/probe_zoom_boundary, job 883828): Neuroglancer
    does neither "reject only the zoom" nor "reject the whole edit". A URL
    with projectionScale 0 or -500 leaves `viewer.state` with NO position and
    no scales for as long as we watched (10 s), so the old Chrome env never had
    a state transition here at all -- it raised "viewer state missing fields"
    and truncated the episode (part of its KeyError('position') glitch class).
    Keeping the previous zoom is therefore not a faithful copy of Chrome; it is
    the one rule under which both backends have a defined, identical answer,
    and it removes an episode-killing failure from Chrome training. The
    partial-vs-whole question is moot.
    """
    if not (requested > 0.0) or not math.isfinite(requested):
        return float(previous)
    return float(min(PROJECTION_SCALE_MAX, requested))


def apply_state_edit(state: dict[str, Any], action: dict[str, Any],
                     orientation: Orientation) -> dict[str, Any]:
    """action_type 3: add the deltas to position, crossSectionScale,
    orientation and projectionScale. Identical arithmetic on both backends
    (rotate and zoom were bit-exact against Chrome before the seam; the
    normalization and the zoom rule are the two deliberate changes)."""
    st = copy.deepcopy(state)
    dpos = action["delta_pos"]
    st["position"] = [st["position"][i] + float(dpos[i]) for i in range(3)]
    st["crossSectionScale"] = next_cross_section_scale(
        float(st["crossSectionScale"]),
        float(st["crossSectionScale"]) + float(action["delta_xs_scale"][0]))

    d = action["delta_orient"]
    if orientation == "euler":
        old = quaternion_to_euler(st["projectionOrientation"])
        q = euler_to_quaternion([old[i] + float(d[i]) for i in range(3)])
    else:
        q = [float(st["projectionOrientation"][i]) + float(d[i]) for i in range(4)]
    st["projectionOrientation"] = normalized_quaternion(q)

    st["projectionScale"] = next_projection_scale(
        float(st["projectionScale"]),
        float(st["projectionScale"]) + float(action["delta_proj_scale"][0]))
    return st


# Slices per wheel notch: NG binds `at:wheel` -> z+1-via-wheel and
# `at:shift+wheel` -> z+10-via-wheel on every data panel.
WHEEL_SLICES = 1
SHIFT_WHEEL_SLICES = 10


def _snap_to_voxel(value: float, voxel_center_at_integer: bool) -> float:
    """NG `clampAndRoundCoordinateToVoxelCenter` after the bounds clamp."""
    return float(round(value)) if voxel_center_at_integer else math.floor(value) + 0.5


def wheel_axis(pane: Literal["2d", "3d"], state: dict[str, Any]) -> np.ndarray:
    """The panel's view axis in voxels, as NG's `translateVoxelsRelative`
    computes it: gl-matrix `vec3.transformQuat([0, 0, 1], q)` on a float32
    quaternion, stored to a float32 vector. The 2D pane is the xy section
    (identity orientation); the 3D pane uses projectionOrientation. Exact zeros
    matter: NG moves -- and so snaps -- only the components that are nonzero."""
    if pane == "2d":
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)
    qx, qy, qz, qw = (float(v) for v in np.asarray(
        state.get("projectionOrientation", IDENTITY_QUAT), dtype=np.float32))
    # transformQuat with a = (0, 0, 1): uv = q.xyz x a, uuv = q.xyz x uv.
    uvx, uvy = qy, -qx
    uuvx, uuvy, uuvz = -qz * uvy, qz * uvx, qx * uvy - qy * uvx
    return np.array([2 * qw * uvx + 2 * uuvx, 2 * qw * uvy + 2 * uuvy, 1 + 2 * uuvz],
                    dtype=np.float32)


def wheel_scroll(state: dict[str, Any], pane: Literal["2d", "3d"], direction: int,
                 shift: bool = False, *, bounds: tuple[Iterable[float], Iterable[float]] | None = None,
                 voxel_center_at_integer: bool = False) -> dict[str, Any]:
    """One wheel notch over a data panel (NG `z+1-via-wheel` /
    `z+10-via-wheel`, rendered_data_panel.ts).

    NG reads only the SIGN of the wheel delta: `direction` +1 is wheel up
    (deltaY < 0), which moves +1 slice along the panel's view axis; -1 is wheel
    down. Shift makes it 10 slices. Each nonzero component of the move is then
    clamped to the coordinate-space bounds (`[lower, upper - 1]`, `bounds` as
    (lower, upper) per dimension, None = unbounded) and snapped to a voxel
    centre; components that did not move keep their exact value.
    """
    if direction not in (1, -1):
        raise ValueError(f"direction must be +1 or -1; got {direction!r}")
    amount = (SHIFT_WHEEL_SLICES if shift else WHEEL_SLICES) * direction
    step = wheel_axis(pane, state) * np.float32(amount)
    st = copy.deepcopy(state)
    pos = [float(v) for v in st["position"]]
    lower, upper = (list(bounds[0]), list(bounds[1])) if bounds is not None else (None, None)
    for i, d in enumerate(step):
        if d == 0:
            continue
        v = pos[i] + float(d)
        if upper is not None and math.isfinite(upper[i]):
            v = min(v, float(upper[i]) - 1)
        if lower is not None and math.isfinite(lower[i]):
            v = max(v, float(lower[i]))
        # NG's position is a Float32Array.
        pos[i] = float(np.float32(_snap_to_voxel(v, voxel_center_at_integer)))
    st["position"] = pos
    return st


def move_to(state: dict[str, Any], position: Iterable[float]) -> dict[str, Any]:
    """NG `move-to-mouse-position` (right-click on a rendered data panel)."""
    st = copy.deepcopy(state)
    st["position"] = [float(v) for v in position]
    return st


def toggle_select(state: dict[str, Any], root_id: Any) -> dict[str, Any]:
    """NG `select` (double-click): toggle VISIBILITY of the segment under the
    cursor. A visible segment becomes hidden ("!"-prefixed, still selected), a
    hidden one becomes visible, an unknown one is appended visible."""
    st = copy.deepcopy(state)
    segs = [str(s) for s in st["segments"]]
    rid = str(root_id)
    if rid in segs:
        segs[segs.index(rid)] = "!" + rid
    elif "!" + rid in segs:
        segs[segs.index("!" + rid)] = rid
    else:
        segs.append(rid)
    st["segments"] = segs
    return st


def orientation_obs(state: dict[str, Any], orientation: Orientation) -> np.ndarray:
    q = state.get("projectionOrientation", IDENTITY_QUAT)
    if orientation == "euler":
        return np.asarray(quaternion_to_euler(q), dtype=np.float32)
    return np.asarray(q, dtype=np.float32)


def modifiers_to_str(modifiers: Iterable[Any]) -> str:
    """[shift, ctrl, alt] -> the "Shift, Ctrl" form the click handlers take."""
    names = ("Shift", "Ctrl", "Alt")
    return ", ".join(n for n, m in zip(names, modifiers) if int(m))


CLICK_KINDS = {0: "left_click", 1: "right_click", 2: "double_click"}
WHEEL_ACTION = 4
# action["wheel"] -> direction (+1 = wheel up, deltaY < 0).
WHEEL_DIRECTIONS = (1, -1)
