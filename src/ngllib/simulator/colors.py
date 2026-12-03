"""Exact port of Neuroglancer's segment coloring.

Sources (google/neuroglancer @ master, retrieved 2026-08-27):
- src/gpu_hash/hash_function.ts  (hashCombine: murmur-style mix)
- src/segment_color.ts           (hash -> HSV mapping)

Color = HSV(h, s, 1.0) where, with H = hashCombine(hashCombine(seed, lo32),
hi32) over the two 32-bit halves of the uint64 segment id:
    hue        = (H & 0xff) / 255
    saturation = 0.5 + 0.5 * ((H >> 8) & 0xff) / 255
The default segmentation layer color seed is 0 (no "colorSeed" in our layer
JSON). Value is fixed at 1.0.
"""

from __future__ import annotations

import colorsys

import numpy as np

_M = 0xFFFFFFFF
_K1 = 0xCC9E2D51
_K2 = 0x1B873593


def _imul32(a: int, b: int) -> int:
    """JS Math.imul: 32-bit truncated multiply (unsigned view)."""
    return (a * b) & _M


def _rotl(v: int, n: int) -> int:
    return ((v << n) | (v >> (32 - n))) & _M


def hash_combine(state: int, value: int) -> int:
    """murmur3-style combine, bit-exact with NG's hashCombine."""
    value = _imul32(value & _M, _K1)
    value = _rotl(value, 15)
    value = _imul32(value, _K2)
    state = (state ^ value) & _M
    state = _rotl(state, 13)
    return (state * 5 + 0xE6546B64) & _M


def _hash_combine_np(state: np.ndarray, value: np.ndarray) -> np.ndarray:
    """hash_combine over uint64 arrays (products of two 32-bit values fit)."""
    m = np.uint64(_M)

    def rotl(v, n):
        return ((v << np.uint64(n)) | (v >> np.uint64(32 - n))) & m

    value = ((value & m) * np.uint64(_K1)) & m
    value = rotl(value, 15)
    value = (value * np.uint64(_K2)) & m
    state = (state ^ value) & m
    state = rotl(state, 13)
    return (state * np.uint64(5) + np.uint64(0xE6546B64)) & m


def segment_colors(segment_ids, seed: int = 0) -> np.ndarray:
    """(n, 3) RGB floats in [0, 1]: segment_color for many ids at once,
    bit-identical (the same integer hash and colorsys's float steps)."""
    ids = np.asarray(segment_ids, dtype=np.uint64).reshape(-1)
    m = np.uint64(_M)
    h = _hash_combine_np(np.full(ids.shape, seed & _M, dtype=np.uint64), ids & m)
    h = _hash_combine_np(h, (ids >> np.uint64(32)) & m)
    hue = (h & np.uint64(0xFF)).astype(np.float64) / 255.0
    sat = 0.5 + 0.5 * ((h >> np.uint64(8)) & np.uint64(0xFF)).astype(np.float64) / 255.0
    # colorsys.hsv_to_rgb with v = 1.0 (s >= 0.5, so never the s == 0 branch)
    i = (hue * 6.0).astype(np.int64)
    f = (hue * 6.0) - i
    p = 1.0 * (1.0 - sat)
    q = 1.0 * (1.0 - sat * f)
    t = 1.0 * (1.0 - sat * (1.0 - f))
    v = np.ones_like(hue)
    table = np.stack([np.stack(c, axis=1) for c in
                      ((v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q))])
    return table[i % 6, np.arange(ids.size)]


def segment_color(segment_id: int, seed: int = 0) -> tuple[float, float, float]:
    """NG display color for a segment id, as RGB floats in [0, 1]."""
    lo = segment_id & _M
    hi = (segment_id >> 32) & _M
    h = hash_combine(seed & _M, lo)
    h = hash_combine(h, hi)
    hue = (h & 0xFF) / 255.0
    sat = 0.5 + 0.5 * ((h >> 8) & 0xFF) / 255.0
    return colorsys.hsv_to_rgb(hue, sat, 1.0)
