"""SHOW_ALL tint: the fast path must reproduce the per-id blend exactly."""

import numpy as np

from ngllib.simulator.colors import segment_color
from ngllib.simulator.pane2d import _unique_inverse, tint_all


def _tint_all_reference(rgb, ids, alpha=0.5):
    """The original implementation: sort every pixel, one colour per id in Python."""
    uniq, inv = np.unique(ids, return_inverse=True)
    lut = np.zeros((uniq.size, 3), dtype=np.float32)
    for k, seg in enumerate(uniq):
        if seg:
            lut[k] = segment_color(int(seg))
    col = lut[inv].reshape(ids.shape + (3,)) * 255.0
    nz = ids != 0
    rgb[nz] = alpha * col[nz] + (1.0 - alpha) * rgb[nz]


def _blocky_ids(rng, shape=(96, 120), n=40):
    """Run-structured tile of 18-digit ids with a background of zeros."""
    pool = np.concatenate([[0], rng.integers(720575940600000000, 720575940700000000, n)]).astype(np.uint64)
    coarse = pool[rng.integers(0, len(pool), (shape[0] // 8, shape[1] // 8))]
    return np.repeat(np.repeat(coarse, 8, axis=0), 8, axis=1)


def test_unique_inverse_matches_numpy_on_runs_and_noise():
    rng = np.random.default_rng(0)
    for ids in (_blocky_ids(rng), rng.integers(0, 50, (33, 17)).astype(np.uint64),
                np.zeros((4, 5), np.uint64), np.zeros((0, 3), np.uint64)):
        u, inv = _unique_inverse(ids)
        ru, rinv = np.unique(ids, return_inverse=True)
        assert np.array_equal(u, ru) and np.array_equal(inv, rinv.reshape(-1))


def test_tint_all_is_pixel_identical_to_the_per_id_blend():
    rng = np.random.default_rng(1)
    for alpha in (0.5, 0.3):
        ids = _blocky_ids(rng)
        base = rng.integers(0, 256, ids.shape).astype(np.float32)
        a = np.repeat(base[..., None], 3, axis=2)
        b = a.copy()
        tint_all(a, ids, alpha)
        _tint_all_reference(b, ids, alpha)
        assert np.array_equal(a, b)
        assert np.array_equal(a[ids == 0], np.repeat(base[..., None], 3, axis=2)[ids == 0])   # background untouched
