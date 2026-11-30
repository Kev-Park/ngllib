"""Speed audit of simulator proofreading on live FlyWire data (GPU node).

Opens a SimulatorRenderer with live segmentation over flywire_public and
sandboxed edits, then times every stage a proofreader waits on: reset, steady
frames, supervoxel->segment mapping, picks, a merge and the frames after it
(re-tint + merged mesh), a cut back apart, undo and redo. Nothing is written to
any server. Prints one JSON summary; `--out` also writes it.

    PYTHONPATH=<ngllib>/src python scripts/audit_proofreading.py --out audit.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import numpy as np

from ngllib.dataset import DatasetSpec
from ngllib.proofread import ChunkedGraph, ChunkGeometry, LocalEdits
from ngllib.proofread.env import ProofreadingEnvironment
from ngllib.simulator import SimulatorRenderer

SEG = "graphene://middleauth+https://prodv1.flywire-daf.com/segmentation/1.0/flywire_public"
DATASET = DatasetSpec(
    em_url="precomputed://https://bossdb-open-data.s3.amazonaws.com/flywire/fafbv14",
    seg_url=SEG, voxel_nm=(4.0, 4.0, 40.0),
    mesh_url="precomputed://gs://flywire_v141_m783")      # v783 roots == flywire_public roots
START = {"position": [174232.0, 68224.0, 3870.0], "crossSectionScale": 2.0,
         "projectionOrientation": [-0.3, 0.2, 0.0, 0.93], "projectionScale": 20000.0,
         "segments": ["720575940629945091"]}


class Timed:
    """Wraps the edits' resolve so mapping cost is visible per call."""

    def __init__(self, edits):
        self.edits, self.calls = edits, []
        inner = edits.resolve

        def resolve(svids):
            t0 = time.monotonic()
            out = inner(svids)
            self.calls.append((len(np.atleast_1d(svids)), (time.monotonic() - t0) * 1e3))
            return out

        edits.resolve = resolve


def ms(t0):
    return round((time.monotonic() - t0) * 1e3, 1)


def stats(xs):
    xs = sorted(xs)
    return {"n": len(xs), "p50": round(statistics.median(xs), 1),
            "p95": round(xs[int(0.95 * (len(xs) - 1))], 1), "max": round(xs[-1], 1)} if xs else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--frames", type=int, default=30)
    args = ap.parse_args()
    out: dict = {}

    t0 = time.monotonic()
    from cloudvolume import CloudVolume

    geom = ChunkGeometry.from_cloudvolume(CloudVolume(SEG.replace("middleauth+", ""), use_https=True,
                                                      progress=False))
    edits = LocalEdits(ChunkedGraph.from_source(SEG), geom)
    timed = Timed(edits)
    renderer = SimulatorRenderer(dataset=DATASET, edits=edits, left_pane=True, right_pane=True)
    env = ProofreadingEnvironment(backend=renderer, orientation="euler")
    out["setup_ms"] = ms(t0)
    zero = {k: v.sample() * 0 for k, v in env.action_space.spaces.items()}

    def act(kind, x=0.0, y=0.0):
        t = time.monotonic()
        _, _, _, _, info = env.step({**zero, "action_type": kind,
                                     "mouse_xy": np.asarray([x, y], np.float32)})
        return ms(t), info

    t0 = time.monotonic()
    env.reset(options={"state": START})
    out["reset_ms"] = ms(t0)
    out["frame_ms"] = stats([act(3)[0] for _ in range(args.frames)])
    out["resolve_after_reset"] = [{"svs": n, "ms": round(t, 1)} for n, t in timed.calls[:6]]

    # Picks over a grid of the 2D pane; find two neighbouring segments.
    pick_ms, picks = [], []
    for y in range(150, 801, 130):
        for x in range(120, 781, 130):
            t = time.monotonic()
            p = renderer.pick(float(x), float(y))
            pick_ms.append(ms(t))
            if p is not None:
                picks.append(((x, y), p))
    out["pick_ms"] = stats(pick_ms)
    roots = {}
    for xy, p in picks:
        roots.setdefault(p.root, xy)
    if len(roots) < 2:
        out["error"] = f"fewer than two segments under the pick grid ({len(roots)})"
        print(json.dumps(out, indent=1))
        return
    (ra, a), (rb, b) = list(roots.items())[:2]
    out["merge_pair"] = {"a": [ra, a], "b": [rb, b]}

    timed.calls.clear()
    out["merge_mode_ms"] = act(4)[0]
    out["merge_first_pick_ms"] = act(0, *a)[0]
    dt, info = act(0, *b)
    ev = info["proofread_event"]
    out["merge"] = {"step_ms": dt, "edit_ms": round(ev["edit"]["seconds"] * 1e3, 1) if ev["edit"] else None,
                    "message": ev["message"], "segments": info["json_state"]["segments"]}
    out["frames_after_merge_ms"] = stats([act(3)[0] for _ in range(10)])
    new = info["json_state"]["segments"][0]
    t0 = time.monotonic()
    while not renderer._renderer.has_mesh(new) and time.monotonic() - t0 < 120:
        act(3)
    out["merged_mesh_on_screen_ms"] = ms(t0) if renderer._renderer.has_mesh(new) else None
    out["resolve_after_merge"] = [{"svs": n, "ms": round(t, 1)} for n, t in timed.calls[:6]]
    act(4)

    timed.calls.clear()
    act(5)
    act(0, *a)
    dt, info = act(0, *b)
    ev = info["proofread_event"]
    out["cut"] = {"step_ms": dt, "edit_ms": round(ev["edit"]["seconds"] * 1e3, 1) if ev["edit"] else None,
                  "message": ev["message"], "segments": info["json_state"]["segments"]}
    out["frames_after_cut_ms"] = stats([act(3)[0] for _ in range(10)])
    out["resolve_after_cut"] = [{"svs": n, "ms": round(t, 1)} for n, t in timed.calls[:6]]
    act(5)

    dt, info = act(10)
    out["undo"] = {"step_ms": dt, "segments": info["json_state"]["segments"]}
    dt, info = act(11)
    out["redo"] = {"step_ms": dt, "segments": info["json_state"]["segments"]}
    env.close()
    print(json.dumps(out, indent=1))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
