"""Training-path regression: render fixed states with the DEFAULT simulator
(no live segmentation -- what RL trains on) and compare two checkouts bit for
bit.

Only blocking reset observations are compared, which are deterministic; step
observations depend on fetch timing.

    PYTHONPATH=<checkout>/src python scripts/frames_regression.py render --out a.npz
    python scripts/frames_regression.py compare a.npz b.npz
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

BASE = {"position": [174232.0, 68224.0, 3870.0], "crossSectionScale": 2.0,
        "projectionOrientation": [-0.3, 0.2, 0.0, 0.93], "projectionScale": 20000.0}
ROOT_A, ROOT_B = "720575940629945091", "720575940628615752"
STATES = [
    {**BASE, "segments": []},                                   # show-all tint
    {**BASE, "segments": [ROOT_A]},
    {**BASE, "segments": [ROOT_A, ROOT_B]},
    {**BASE, "segments": [ROOT_A, "!" + ROOT_B]},               # one hidden
    {**BASE, "crossSectionScale": 1.0, "segments": [ROOT_A]},
    {**BASE, "crossSectionScale": 4.0, "segments": [ROOT_B]},
    {**BASE, "projectionOrientation": [0.0, 0.0, 0.0, 1.0], "segments": [ROOT_A]},
    {**BASE, "position": [174432.0, 68024.0, 3880.0], "segments": [ROOT_A, ROOT_B]},
]


def render(out: str) -> None:
    import ngllib
    from ngllib.simulator import SimulatorRenderer

    r = SimulatorRenderer(left_pane=True, right_pane=True)
    frames = []
    for st in STATES:
        r.reset_to(st)
        frames.append(r.observe()[1])
    r.close()
    np.savez_compressed(out, frames=np.stack(frames), source=str(ngllib.__file__))
    print("rendered", len(frames), "states from", ngllib.__file__)


def compare(a: str, b: str) -> int:
    fa, fb = np.load(a), np.load(b)
    bad = 0
    for i, (x, y) in enumerate(zip(fa["frames"], fb["frames"])):
        diff = int((x != y).any(axis=-1).sum())
        print(f"state {i}: {'IDENTICAL' if not diff else f'{diff} pixels differ'}")
        bad += bool(diff)
    print(f"{fa['source']} vs {fb['source']}: {'PASS' if not bad else f'FAIL ({bad} states differ)'}")
    return 1 if bad else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("render")
    p.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args = ap.parse_args()
    sys.exit(render(args.out) if args.cmd == "render" else compare(args.a, args.b))
