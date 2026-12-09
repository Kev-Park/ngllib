"""Profile the viewer engine's per-frame work during a slice drag.

Drives a Viewer on the calling thread (no browser): loads the start view,
then composes the xy pane at positions a drag would visit and prints where
the time goes. Run on a GPU node (the engine makes a GL context):

    PYTHONPATH=src python scripts/profile_viewer.py --dataset public
"""

from __future__ import annotations

import argparse
import cProfile
import io
import pstats
import time

import numpy as np

from ngllib.proofread.app.viewer import Viewer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="public")
    ap.add_argument("--size", default="641x871")
    ap.add_argument("--frames", type=int, default=60)
    args = ap.parse_args()
    w, h = (int(v) for v in args.size.split("x"))

    v = Viewer(dataset=args.dataset)
    v._setup()
    v._handle({"t": "resize", "panes": {"xy": [w, h], "3d": [w, h]}, "scale": 1})
    t0 = time.monotonic()
    while time.monotonic() - t0 < 120:
        v._poll()
        v._compose_slice(v.panes["xy"])
        if not v.tiles.pending() and not v._roots_pending:
            break
        time.sleep(0.05)
    print(f"view loaded in {time.monotonic() - t0:.1f} s")

    pane = v.panes["xy"]
    p0 = v.pos_nm().copy()
    # Warm the tiles a small drag visits, then time it.
    for i in range(args.frames):
        v._translate_slice(pane, 2, 1)
        v._compose_slice(pane)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 60 and (v.tiles.pending() or v._roots_pending):
        v._poll()
        time.sleep(0.05)
    v.set_pos_nm(p0)

    times = {"compose": [], "overlay": [], "jpeg": [], "3d": []}
    prof = cProfile.Profile()
    from PIL import Image
    for i in range(args.frames):
        v._translate_slice(pane, 2, 1)
        a = time.perf_counter()
        prof.enable()
        img = v._compose_slice(pane)
        prof.disable()
        b = time.perf_counter()
        img = v._overlay_slice(pane, img)
        c = time.perf_counter()
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG", quality=v.jpeg_quality, subsampling=0)
        d = time.perf_counter()
        v._render_3d(v.panes["3d"])
        e = time.perf_counter()
        for k, t in zip(times, (b - a, c - b, d - c, e - d)):
            times[k].append(t * 1000)
    for k, ts in times.items():
        print(f"{k:8s} median {np.median(ts):6.1f} ms   p90 {np.percentile(ts, 90):6.1f} ms")
    s = io.StringIO()
    pstats.Stats(prof, stream=s).sort_stats("tottime").print_stats(18)
    print(s.getvalue())
    v._running = False


if __name__ == "__main__":
    main()
