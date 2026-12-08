"""Speed audit of simulator proofreading on live FlyWire data (GPU node).

Opens a SimulatorRenderer with live segmentation over flywire_public and
sandboxed edits, then times every stage a proofreader waits on: reset, steady
frames, supervoxel->segment mapping, 2D and 3D picks, a merge and the frames
after it (re-tint + merged mesh), a cut back apart (with a 1 s pause between
its clicks, as a person takes, so the first click's prefetch can land) and the
pieces' meshes, undo and redo, find path, shatter, and a reset into the past
(time control). Nothing is written to any server. Prints one JSON summary;
`--out` also writes it.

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
PAST = 1.62e9            # 2021-05: FlyWire's public graph keeps its edit history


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

    def take(self, n=6):
        out = [{"svs": k, "ms": round(t, 1)} for k, t in self.calls[:n]]
        self.calls.clear()
        return out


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

    # Every HTTP request made on the step (main) thread, by call site: any is
    # a stall inside a step. Covers requests-based clients (ours, CloudVolume's).
    import threading
    import traceback

    import requests

    main_sites: dict[str, int] = {}
    send = requests.Session.send

    def traced_send(self, request, **kw):
        if threading.current_thread() is threading.main_thread():
            frames = [f for f in traceback.extract_stack()[:-1]
                      if "ngllib" in f.filename or "audit_proofreading" in f.filename]
            site = " <- ".join(f"{f.filename.rsplit('/', 1)[-1]}:{f.lineno}:{f.name}"
                               for f in reversed(frames[-4:]))
            main_sites[site] = main_sites.get(site, 0) + 1
        return send(self, request, **kw)

    requests.Session.send = traced_send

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

    def wait_meshes(ids, limit=180.0):
        t = time.monotonic()
        while (not all(renderer._renderer.has_mesh(i) for i in ids)
               and time.monotonic() - t < limit):
            act(3)
        return ms(t) if all(renderer._renderer.has_mesh(i) for i in ids) else None

    t0 = time.monotonic()
    env.reset(options={"state": START})
    out["reset_ms"] = ms(t0)
    out["frame_ms"] = stats([act(3)[0] for _ in range(args.frames)])
    out["resolve_after_reset"] = timed.take()

    # Graph requests made ON THE STEP THREAD while panning (each pan adopts
    # new tiles): these block the step; the target is zero.
    import threading

    main = threading.main_thread()
    on_main = []
    inner_roots = edits.graph.roots

    def roots(*a, **kw):
        if threading.current_thread() is main:
            on_main.append(1)
        return inner_roots(*a, **kw)

    edits.graph.roots = roots
    pan = []
    for k in range(20):
        t = time.monotonic()
        env.step({**zero, "action_type": 3, "mouse_xy": np.zeros(2, np.float32),
                  "delta_pos": np.asarray([150.0 if k < 10 else -150.0, 0, 0], np.float32)})
        pan.append(ms(t))
        time.sleep(0.05)
    out["pan_step_ms"] = stats(pan)
    out["pan_graph_requests_on_step_thread"] = len(on_main)

    # 2D picks over a grid; find two different segments, and two points of one.
    pick_ms, picks = [], []
    for y in range(150, 801, 130):
        for x in range(120, 781, 130):
            t = time.monotonic()
            p = renderer.pick(float(x), float(y))
            pick_ms.append(ms(t))
            if p is not None:
                picks.append(((x, y), p))
    out["pick2d_ms"] = stats(pick_ms)
    # 3D picks aimed at pixels the selected mesh actually covers.
    from ngllib.simulator.pane2d import PANE, SCALE_CAL_NM, TOOLBAR_3D

    st = renderer.state
    depth, _, _ = renderer._renderer.pick_depth(
        st["segments"], np.asarray(st["position"]) * np.asarray(DATASET.voxel_nm),
        st["projectionOrientation"], float(st["projectionScale"]) * SCALE_CAL_NM)
    ys, xs = np.nonzero(depth < 0.9999)
    sel = np.random.default_rng(0).choice(len(ys), min(25, len(ys)), replace=False) if len(ys) else []
    t3, hits3, right3 = [], 0, 0
    scale = renderer.layout.capture_scale
    for k in sel:
        x_css, y_css = (PANE + xs[k] + 0.5) / scale, (TOOLBAR_3D + ys[k] + 0.5) / scale
        t = time.monotonic()
        p = renderer.pick(float(x_css), float(y_css))
        t3.append(ms(t))
        hits3 += p is not None
        right3 += p is not None and str(p.root) == st["segments"][0]
    out["pick3d"] = {"ms": stats(t3), "tries": len(t3), "hits": hits3,
                     "on_selected_segment": right3, "mesh_pixels": int(len(ys))}
    by_root: dict[int, list] = {}
    for xy, p in picks:
        by_root.setdefault(p.root, []).append(xy)
    if len(by_root) < 2:
        out["error"] = f"fewer than two segments under the pick grid ({len(by_root)})"
        print(json.dumps(out, indent=1))
        return
    (ra, pa), (rb, pb) = list(by_root.items())[:2]
    a, b = pa[0], pb[0]
    out["merge_pair"] = {"a": [ra, a], "b": [rb, b]}

    act(4)
    act(0, *a)
    time.sleep(1.0)                                   # a person's pause between clicks
    dt, info = act(0, *b)
    ev = info["proofread_event"]
    out["merge"] ={"step_ms": dt, "edit_ms": round(ev["edit"]["seconds"] * 1e3, 1) if ev["edit"] else None,
                    "message": ev["message"]}
    merged = [str(x) for x in ev["edit"]["added"]] if ev["edit"] else []
    out["frames_after_merge_ms"] = stats([act(3)[0] for _ in range(10)])
    out["merged_mesh_ms"] = wait_meshes(renderer._mesh_ids(merged))   # drawn from its parts
    out["resolve_after_merge"] = timed.take()
    act(4)

    act(5)
    act(0, *a)
    time.sleep(1.0)                                   # a person's pause between clicks
    dt, info = act(0, *b)
    ev = info["proofread_event"]
    out["cut"] = {"step_ms": dt, "edit_ms": round(ev["edit"]["seconds"] * 1e3, 1) if ev["edit"] else None,
                  "message": ev["message"]}
    pieces = [str(x) for x in ev["edit"]["added"]] if ev["edit"] else []
    out["frames_after_cut_ms"] = stats([act(3)[0] for _ in range(10)])
    out["piece_meshes_ms"] = wait_meshes(pieces)
    out["piece_mesh_parts"] = {p: {k: len(v) for k, v in edits.mesh_parts(int(p)).items()} for p in pieces}
    out["resolve_after_cut"] = timed.take()
    act(5)

    dt, _ = act(10)
    out["undo_ms"] = dt
    dt, _ = act(11)
    out["redo_ms"] = dt
    dt, _ = act(10)
    act(5)                                            # cut again: every fetch now cached
    act(0, *a)
    dt, info = act(0, *b)
    ev = info["proofread_event"]
    out["cut_cached"] = {"step_ms": dt, "edit_ms": round(ev["edit"]["seconds"] * 1e3, 1) if ev["edit"] else None}
    act(5)

    same = next((pts for pts in by_root.values() if len(pts) >= 2), None)
    if same is not None:
        r = next(p.root for xy, p in picks if xy == same[0])
        if str(r) not in info["json_state"]["segments"]:
            act(2, *same[0])                          # double-click selects it, as a user would
        act(12, *same[0])
        act(12, *same[1])
        time.sleep(1.0)                               # a person's pause before pressing the button
        dt, info = act(13)
        out["find_path"] = {"step_ms": dt, "message": info["proofread_event"]["message"],
                            "root_l2_nodes": int(len(edits._l2_graph(r)[0]))}

    import cProfile
    import io
    import pstats

    prof = cProfile.Profile()
    prof.enable()
    dt, _ = act(15)
    prof.disable()
    out["shatter_on_frame_ms"] = dt
    buf = io.StringIO()
    pstats.Stats(prof, stream=buf).sort_stats("tottime").print_stats(8)
    out["shatter_profile"] = [ln.strip() for ln in buf.getvalue().splitlines()
                              if ln.strip() and ln.strip()[0].isdigit()][:8]
    out["shatter_frames_ms"] = stats([act(3)[0] for _ in range(10)])
    act(15)

    svs = np.unique(renderer._tiles["sv_ids"])
    svs = svs[svs != 0]
    present = edits.base_roots(svs)
    t0 = time.monotonic()
    env.reset(options={"state": START, "timestamp": PAST})
    out["reset_past_ms"] = ms(t0)
    out["past_frame_ms"] = stats([act(3)[0] for _ in range(10)])
    past = edits.base_roots(svs)
    out["time_control"] = {"supervoxels_in_view": int(svs.size),
                           "segment_changed_since_past": int((past != present).sum()),
                           "segments_present": int(np.unique(present).size),
                           "segments_past": int(np.unique(past).size)}
    env.close()
    out["main_thread_http_by_site"] = dict(sorted(main_sites.items(), key=lambda kv: -kv[1])[:15])
    print(json.dumps(out, indent=1))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
