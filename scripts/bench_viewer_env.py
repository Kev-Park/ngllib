"""Throughput of the proofreading viewer engine as an RL environment.

Steps HeadlessViewer (the engine a proofreader's browser talks to, without the
browser) with a random proofreading-like policy and reports steps per second,
how often the observation was complete, where the time goes and the memory of
the process tree. One action = one step = one observation of every pane.

    PYTHONPATH=src python scripts/bench_viewer_env.py --dataset public --scale 0.5
    ... --procs 16           # that many environments at once on this node
    ... --wait               # hold each observation until the view is complete
    ... --roam 0             # every episode at the start view (warm tiles)

Episodes start `--roam` voxels (xy) around the dataset's start view, so each
reset loads tiles and a mesh it has not seen, as a training episode would.
`--build-bank FILE` finds such starts and the segment at each (in its own
process, so nothing it loaded is cached for the run); `--bank FILE` uses them,
and `--ahead` loads each next episode while the current one runs.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np


def tree_rss_gb() -> float | None:
    try:
        import psutil
    except ImportError:
        return None
    me = psutil.Process()
    total = 0
    for p in [me, *me.children(recursive=True)]:
        try:
            total += p.memory_info().rss
        except psutil.Error:
            pass
    return round(total / 2 ** 30, 2)


def make_action(rng, w: int, h: int, has_3d: bool):
    """(kind, messages) for one agent action, in the client's message format."""
    r = rng.random()
    cx, cy = w / 2, h / 2
    if r < 0.30:                                   # pan the section
        dx, dy = (int(v) for v in rng.integers(8, 48, 2) * rng.choice((-1, 1), 2))
        return "pan", [{"t": "down", "pane": "xy", "x": cx, "y": cy, "button": 0},
                       {"t": "move", "pane": "xy", "x": cx + dx, "y": cy + dy, "buttons": 1},
                       {"t": "up", "pane": "xy", "x": cx + dx, "y": cy + dy, "button": 0}]
    if r < 0.52:                                   # scroll through sections
        return "z", [{"t": "wheel", "pane": "xy", "x": cx, "y": cy, "dy": 100 * int(rng.choice((-1, 1)))}]
    if r < 0.60:                                   # zoom the section
        return "zoom", [{"t": "wheel", "pane": "xy", "x": cx, "y": cy, "ctrl": True,
                         "dy": 100 * int(rng.choice((-1, 1)))}]
    if r < 0.72:                                   # look at another point
        x, y = float(rng.uniform(0, w)), float(rng.uniform(0, h))
        return "hover", [{"t": "move", "pane": "xy", "x": x, "y": y, "buttons": 0}]
    if r < 0.76:                                   # select / deselect the segment there
        x, y = float(rng.uniform(0.2 * w, 0.8 * w)), float(rng.uniform(0.2 * h, 0.8 * h))
        return "select", [{"t": "dblclick", "pane": "xy", "x": x, "y": y}]
    if not has_3d:
        return "z", [{"t": "wheel", "pane": "xy", "x": cx, "y": cy, "dy": 100}]
    if r < 0.94:                                   # rotate the 3D view
        dx, dy = (int(v) for v in rng.integers(8, 60, 2) * rng.choice((-1, 1), 2))
        return "rotate", [{"t": "down", "pane": "3d", "x": cx, "y": cy, "button": 0},
                          {"t": "move", "pane": "3d", "x": cx + dx, "y": cy + dy, "buttons": 1},
                          {"t": "up", "pane": "3d", "x": cx + dx, "y": cy + dy, "button": 0}]
    return "zoom3d", [{"t": "wheel", "pane": "3d", "x": cx, "y": cy, "dy": 100 * int(rng.choice((-1, 1)))}]


def panes_of(args):
    w, h = (int(v) for v in args.size.split("x"))
    names = ("xy", "3d") if args.layout == "xy-3d" else ("xy", "xz", "yz", "3d")
    return w, h, {n: (w, h) for n in names}


def build_bank(args) -> dict:
    """Episode starts: a position near the start view and the segment under
    the centre of the section there."""
    from ngllib.proofread.app.headless import HeadlessViewer

    w, h, panes = panes_of(args)
    hv = HeadlessViewer(args.dataset, panes=panes, scale=args.scale, layout=args.layout)
    hv.settle(180)
    v = hv.viewer
    base = copy.deepcopy(v.state)
    rng = np.random.default_rng(args.seed + 1000)
    bank = []
    for _ in range(4 * args.bank_size):
        if len(bank) >= args.bank_size:
            break
        st = copy.deepcopy(base)
        off = rng.integers(-args.roam, args.roam + 1, 2)
        st["position"] = [base["position"][0] + float(off[0]), base["position"][1] + float(off[1]),
                          base["position"][2] + float(rng.integers(-args.roam_z, args.roam_z + 1))]
        st["segments"] = []
        hv.send({"t": "cmd", "name": "set_state", "args": {"state": st}})
        hv.settle(60)
        hv.send({"t": "dblclick", "pane": "xy", "x": w / 2, "y": h / 2})
        segs = [s for s in v.state["segments"] if not str(s).startswith("!")]
        if segs:
            bank.append({"position": st["position"], "segments": [str(segs[0])]})
    hv.close()
    with open(args.build_bank, "w") as f:
        json.dump(bank, f)
    return {"bank": len(bank), "path": args.build_bank}


def settle_timed(hv, timeout: float, waits: dict) -> list[str]:
    """hv.settle that also adds, per kind of data, how long the view waited
    for it; the kinds still pending at the timeout."""
    t0 = time.perf_counter()
    last = {}
    while True:
        hv.render()
        pend = hv.pending()
        now = time.perf_counter() - t0
        for k, on in pend.items():
            if on:
                last[k] = now
        stuck = [k for k, on in pend.items() if on]
        if (not stuck and not hv.viewer._dirty) or now > timeout:
            break
        hv.idle()
    for k, t in last.items():
        waits[k] = waits.get(k, 0.0) + t
    return stuck if now > timeout else []


def click(pane: str, x: float, y: float):
    return [{"t": "down", "pane": pane, "x": x, "y": y, "button": 0},
            {"t": "up", "pane": pane, "x": x, "y": y, "button": 0}]


def edit_macro(rng, hv, w: int, h: int):
    """A two-point merge or split as a proofreader does it: the tool's key,
    two clicks in the section, the key again. One (kind, messages) per step.
    A split's points are two supervoxels of one segment in view (an agent
    would see them; here they are read from the engine), a merge's any two."""
    v = hv.viewer
    pane = v.panes["xy"]
    pts = [(float(rng.uniform(0.15 * w, 0.85 * w)), float(rng.uniform(0.15 * h, 0.85 * h))) for _ in range(40)]
    kind = "split" if rng.random() < 0.5 else "merge"
    a, b = pts[0], pts[1]
    if kind == "split":
        seen = {}
        for p in pts:
            sv = v._sv_at(pane, *p)
            root = int(v.edits.resolve([sv])[0]) if sv and v.edits.resolvable([sv]) else 0
            if root and root in seen and seen[root][1] != sv:
                a, b = seen[root][0], p
                break
            if root:
                seen.setdefault(root, (p, sv))
    mode = {"t": "cmd", "name": "merge_mode" if kind == "merge" else "cut_mode", "args": {}}
    return [("tool", [mode]), ("pick", click("xy", *a)), (kind, click("xy", *b)), ("tool", [mode])]


def run(args) -> dict:
    from ngllib.proofread.app.headless import HeadlessViewer

    w, h, panes = panes_of(args)
    bank = json.load(open(args.bank)) if args.bank else None
    t0 = time.monotonic()
    state = {"settings": {"segmentation": {"meshResolution": "coarse"}}} if args.coarse_meshes else None
    hv = HeadlessViewer(args.dataset, panes=panes, scale=args.scale, layout=args.layout,
                        fetch_workers=args.fetch_workers, state=state)
    setup_s = time.monotonic() - t0
    t0 = time.monotonic()
    first_ok = hv.settle(180)
    first_view_s = time.monotonic() - t0
    v = hv.viewer
    base = copy.deepcopy(v.state)
    rng = np.random.default_rng(args.seed)
    has_3d = v.gl is not None
    obs = hv.render()
    shapes = {n: list(a.shape) for n, a in obs.items()}

    order = rng.permutation(len(bank)) if bank else None

    def episode_state(ep):
        st = copy.deepcopy(base)
        if bank:
            st.update(copy.deepcopy(bank[int(order[ep % len(bank)])]))
        elif args.roam:
            off = rng.integers(-args.roam, args.roam + 1, 2)
            st["position"] = [base["position"][0] + float(off[0]), base["position"][1] + float(off[1]),
                              base["position"][2] + float(rng.integers(-args.roam_z, args.roam_z + 1))]
            st["segments"] = []
        return st

    reset_s, step_ms, kinds, complete, ahead_ready = [], [], {}, 0, 0
    step_waits, reset_waits, stuck, edits = {}, {}, {}, {}
    for k in hv.seconds:
        hv.seconds[k] = 0.0
    wall0 = time.monotonic()
    stepping = 0.0
    nxt = episode_state(0)
    for ep in range(args.episodes):
        st = nxt
        t0 = time.monotonic()
        ahead_ready += bool(args.ahead and ep and hv.ahead_ready)
        hv.reset(st)
        queue = []
        settle_timed(hv, args.reset_timeout, reset_waits)
        if not bank:
            hv.send({"t": "dblclick", "pane": "xy", "x": w / 2, "y": h / 2})     # the episode's segment
            settle_timed(hv, args.reset_timeout, reset_waits)
        reset_s.append(time.monotonic() - t0)
        nxt = episode_state(ep + 1)
        if args.ahead:
            hv.prefetch(nxt)
        for _ in range(args.steps):
            if not queue and rng.random() < args.edit_rate:
                queue = edit_macro(rng, hv, w, h)
            kind, msgs = queue.pop(0) if queue else make_action(rng, w, h, has_3d)
            t0 = time.perf_counter()
            hv.send(*msgs)
            if args.wait:
                left = settle_timed(hv, args.step_timeout, step_waits)
                if left:
                    key = kind + ":" + "+".join(left)
                    stuck[key] = stuck.get(key, 0) + 1
            obs = hv.render()
            dt = time.perf_counter() - t0
            stepping += dt
            step_ms.append(dt * 1000)
            kinds.setdefault(kind, []).append(dt * 1000)
            complete += not hv.loading()
            if kind in ("merge", "split") and args.wait:
                word = v.status[0].split(":")[0][:28]
                edits[word] = edits.get(word, 0) + 1
    wall = time.monotonic() - wall0
    n = len(step_ms)
    out = {
        "dataset": args.dataset, "layout": args.layout, "css": [w, h], "scale": args.scale, "obs": shapes,
        "wait": bool(args.wait), "roam": args.roam, "fetch_workers": v._fetch_workers,
        "bank": len(bank) if bank else 0, "ahead": bool(args.ahead), "coarse_meshes": bool(args.coarse_meshes),
        "cache": bool(os.environ.get("NGL_APP_CACHE_DIR")),
        "ahead_ready_fraction": round(ahead_ready / max(1, args.episodes - 1), 2) if args.ahead else None,
        "by_action_mean_ms": {k: round(float(np.mean(t)), 1) for k, t in sorted(kinds.items())},
        "step_wait_ms_per_step": {k: round(1000 * t / n, 2) for k, t in sorted(step_waits.items())},
        "reset_wait_s_per_reset": {k: round(t / args.episodes, 2) for k, t in sorted(reset_waits.items())},
        "stuck": stuck, "edit_rate": args.edit_rate, "edits": edits,
        "gl": None if v.gl is None else v.gl.ctx.info.get("GL_RENDERER"),
        "setup_s": round(setup_s, 1), "first_view_s": round(first_view_s, 1), "first_view_complete": first_ok,
        "episodes": args.episodes, "steps": n,
        "sps_stepping": round(n / stepping, 1), "sps_with_resets": round(n / wall, 1),
        "step_ms": {"median": round(float(np.median(step_ms)), 2), "p90": round(float(np.percentile(step_ms, 90)), 2),
                    "p99": round(float(np.percentile(step_ms, 99)), 2), "max": round(float(np.max(step_ms)), 1)},
        "by_action_ms": {k: round(float(np.median(t)), 2) for k, t in sorted(kinds.items())},
        "complete_fraction": round(complete / n, 3),
        "reset_s": {"median": round(float(np.median(reset_s)), 2), "max": round(float(np.max(reset_s)), 2)},
        "engine_ms_per_step": {k: round(1000 * t / n, 2) for k, t in hv.seconds.items()},
        "tile_failures": v.tiles.failures, "rss_gb": tree_rss_gb(),
    }
    hv.close()
    return out


def run_many(args) -> dict:
    """`--procs` environments at once, one process each, GPUs dealt round-robin."""
    gpus = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g]
    tmp = tempfile.mkdtemp(prefix="bench_viewer_")
    procs = []
    t0 = time.monotonic()
    for i in range(args.procs):
        env = dict(os.environ)
        if gpus:
            env["CUDA_VISIBLE_DEVICES"] = gpus[i % len(gpus)]
        cmd = [sys.executable, os.path.abspath(__file__), "--json", os.path.join(tmp, f"{i}.json"),
               "--seed", str(args.seed + i), "--procs", "1"]
        for k in ("dataset", "size", "scale", "layout", "episodes", "steps", "roam", "roam_z",
                  "fetch_workers", "reset_timeout", "step_timeout", "bank", "edit_rate"):
            val = getattr(args, k)
            if val is not None:
                cmd += ["--" + k.replace("_", "-"), str(val)]
        if args.wait:
            cmd.append("--wait")
        if args.ahead:
            cmd.append("--ahead")
        if args.coarse_meshes:
            cmd.append("--coarse-meshes")
        procs.append(subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE))
    results, failed = [], 0
    for i, p in enumerate(procs):
        err = p.communicate()[1]
        path = os.path.join(tmp, f"{i}.json")
        if p.returncode == 0 and os.path.exists(path):
            results.append(json.load(open(path)))
        else:
            failed += 1
            sys.stderr.write(f"env {i} failed ({p.returncode}): {err.decode(errors='replace')[-600:]}\n")
    wall = time.monotonic() - t0
    if not results:
        return {"procs": args.procs, "failed": failed}
    med = lambda key, sub=None: round(float(np.median([r[key] if sub is None else r[key][sub] for r in results])), 2)  # noqa: E731
    return {
        "procs": args.procs, "failed": failed, "gpus": len(gpus), "wall_s": round(wall, 1),
        "dataset": results[0]["dataset"], "obs": results[0]["obs"], "wait": results[0]["wait"],
        "roam": results[0]["roam"], "fetch_workers": results[0]["fetch_workers"],
        "bank": results[0]["bank"], "ahead": results[0]["ahead"], "coarse_meshes": results[0]["coarse_meshes"],
        "cache": results[0]["cache"],
        "ahead_ready_fraction": med("ahead_ready_fraction") if results[0]["ahead"] else None,
        "step_wait_ms_per_step": {k: round(float(np.mean([r["step_wait_ms_per_step"].get(k, 0) for r in results])), 2)
                                  for k in sorted({k for r in results for k in r["step_wait_ms_per_step"]})},
        "reset_wait_s_per_reset": {k: round(float(np.mean([r["reset_wait_s_per_reset"].get(k, 0) for r in results])), 2)
                                   for k in sorted({k for r in results for k in r["reset_wait_s_per_reset"]})},
        "stuck": {k: sum(r["stuck"].get(k, 0) for r in results) for k in sorted({k for r in results for k in r["stuck"]})},
        "edit_rate": results[0]["edit_rate"],
        "edits": {k: sum(r["edits"].get(k, 0) for r in results) for k in sorted({k for r in results for k in r["edits"]})},
        "by_action_mean_ms": {k: round(float(np.mean([r["by_action_mean_ms"][k] for r in results if k in r["by_action_mean_ms"]])), 1)
                              for k in sorted({k for r in results for k in r["by_action_mean_ms"]})},
        "node_sps_stepping": round(sum(r["sps_stepping"] for r in results), 1),
        "node_sps_with_resets": round(sum(r["sps_with_resets"] for r in results), 1),
        "env_sps_stepping_median": med("sps_stepping"),
        "step_ms_median": med("step_ms", "median"), "step_ms_p99": med("step_ms", "p99"),
        "complete_fraction": med("complete_fraction"), "reset_s_median": med("reset_s", "median"),
        "first_view_s_median": med("first_view_s"),
        "engine_ms_per_step": {k: med("engine_ms_per_step", k) for k in results[0]["engine_ms_per_step"]},
        "tile_failures": sum(r["tile_failures"] for r in results),
        "rss_gb_total": round(sum(r["rss_gb"] or 0 for r in results), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="public")
    ap.add_argument("--size", default="640x640", help="pane size in CSS px (the field of view)")
    ap.add_argument("--scale", type=float, default=0.5, help="rendered px per CSS px (the observation resolution)")
    ap.add_argument("--layout", default="xy-3d", choices=("xy-3d", "4panel"))
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--steps", type=int, default=200, help="steps per episode")
    ap.add_argument("--roam", type=int, default=2000, help="episode starts within this many voxels (xy) of the start view")
    ap.add_argument("--roam-z", type=int, default=40)
    ap.add_argument("--wait", action="store_true", help="hold every observation until the view is complete")
    ap.add_argument("--fetch-workers", type=int, default=None)
    ap.add_argument("--reset-timeout", type=float, default=60.0)
    ap.add_argument("--step-timeout", type=float, default=15.0)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default=None, help="write the result here")
    ap.add_argument("--build-bank", default=None, help="find episode starts (position + segment), write them here, exit")
    ap.add_argument("--bank-size", type=int, default=40)
    ap.add_argument("--bank", default=None, help="episode starts from --build-bank")
    ap.add_argument("--ahead", action="store_true", help="load the next episode while the current one runs")
    ap.add_argument("--coarse-meshes", action="store_true", help="the Rendering tab's Resolution (mesh): coarse")
    ap.add_argument("--edit-rate", type=float, default=0.0,
                    help="chance per step of starting a two-point merge or split (4 steps)")
    args = ap.parse_args()
    if args.build_bank:
        out = build_bank(args)
    else:
        out = run(args) if args.procs == 1 else run_many(args)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f)
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
