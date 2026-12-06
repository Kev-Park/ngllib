"""NG `notSelectedAlpha` in the simulator's 2D tinting (pane2d._tint)."""

import numpy as np

from ngllib.simulator.pane2d import _tint, tint_visible
from ngllib.simulator.colors import segment_color

A, B = 720575940000000001, 720575940000000002


def _img():
    ids = np.array([[A, B], [B, 0]], np.uint64)
    rgb = np.full((2, 2, 3), 100.0, np.float32)
    return ids, rgb


def test_default_is_selection_only():
    ids, rgb = _img()
    ref = rgb.copy()
    tint_visible(ref, ids, [A])
    _tint(rgb, ids, [A], 0.0)
    assert np.array_equal(rgb, ref)                       # unchanged behaviour
    assert np.allclose(rgb[0, 1], 100.0)                  # B untouched


def test_not_selected_segments_blend_at_their_alpha():
    ids, rgb = _img()
    _tint(rgb, ids, [A], 0.25)
    cb = np.asarray(segment_color(B), np.float32) * 255.0
    ca = np.asarray(segment_color(A), np.float32) * 255.0
    assert np.allclose(rgb[0, 1], 0.25 * cb + 0.75 * 100.0, atol=1e-3)   # B at 0.25
    assert np.allclose(rgb[0, 0], 0.5 * ca + 0.5 * 100.0, atol=1e-3)     # A at 0.5, not twice
    assert np.allclose(rgb[1, 1], 100.0)                                 # background stays EM


def test_empty_selection_is_show_all():
    ids, rgb = _img()
    _tint(rgb, ids, [], 0.25)
    cb = np.asarray(segment_color(B), np.float32) * 255.0
    assert np.allclose(rgb[0, 1], 0.5 * cb + 0.5 * 100.0, atol=1e-3)     # SHOW_ALL at 0.5
