"""Live-speed benchmark of the two candidate bases for the v630/v783 flip renderer.

Same views, same GPU node, timing what a user (agent or proofreader) waits on:
cold and warm reset, steady frames, 2D and 3D picks, and how long until the
selected segment's mesh is drawn.

  static  production path: precomputed segmentation labels + meshes
          (m783; and m630, whose cold read is the extra cost a composite adds)
  live    proofreading live segmentation over graphene (supervoxel tiles
          mapped through CAVE lookups), plus the second mapping a flip needs:
          the same view's supervoxels resolved at the v630 time

Views: the proofreading audit's start view plus --sites bank sites (each a
flip-eligible unit's object). Nothing is written to any server. Prints a JSON
summary; `--out` also writes it.

    PYTHONPATH=<ngllib>/src python scripts/bench_flip_paths.py --bank <bank_dir> --out bench.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import numpy as np

from ngllib import Environment
from ngllib.dataset import DatasetSpec
from ngllib.simulator import SimulatorRenderer

EM = "precomputed://https://bossdb-open-data.s3.amazonaws.com/flywire/fafbv14"
GRAPHENE = "graphene://middleauth+https://prodv1.flywire-daf.com/segmentation/1.0/flywire_public"
M783, M630 = "precomputed://gs://flywire_v141_m783", "precomputed://gs://flywire_v141_m630"
VOX = (4.0, 4.0, 40.0)
T630 = 1680221488.0          # 2023-03-31T00:11:28Z, the v630 upper bound
AUDIT_VIEW = {"position": [174232.0, 68224.0, 3870.0], "segments": ["720575940629945091"]}
VIEW_DEFAULTS = {"crossSectionScale": 2.0, "projectionOrientation": [-0.3, 0.2, 0.0, 0.93],
                 "projectionScale": 20000.0}


def ms(t0):
    return round((time.monotonic() - t0) * 1e3, 1)


def stats(xs):
    xs = sorted(x for x in xs if x is not None)
    return {"n": len(xs), "p50": round(statistics.median(xs), 1),
            "p95": round(xs[int(0.95 * (len(xs) - 1))], 1), "max": round(xs[-1], 1)} if xs else {}


def bank_views(bank: str, n: int, seed: int) -> list[dict]:
    import pandas as pd
    units = pd.read_parquet(f"{bank}/units.parquet")
    sites = pd.read_parquet(f"{bank}/sites.parquet")
    ok = sites[(sites["status"] == "evident") & sites["flip_eligible"].astype(bool)].sample(n, random_state=seed)
    v783 = dict(zip(units["unit_id"], units["v783_roots"]))
    return [{"position": [r.cx / VOX[0], r.cy / VOX[1], r.cz / VOX[2]],
             "segments": [str(json.loads(v783[r.unit_id])[0])], "site_id": int(r.site_id)}
            for r in ok.itertuples()]


def measure(env, renderer, view: dict, *, live: bool, frames: int = 15) -> dict:
    from ngllib.simulator.pane2d import PANE, SCALE_CAL_NM, TOOLBAR_3D
    state = {**VIEW_DEFAULTS, "position": view["position"], "segments": view["segments"]}
    zero = {k: v.sample() * 0 for k, v in env.action_space.spaces.items()}

    def act(kind=3):
        t = time.monotonic()
        env.step({**zero, "action_type": kind})
        return ms(t)

    out: dict = {}
    t0 = time.monotonic()
    env.reset(options={"state": state})
    out["reset_ms"] = ms(t0)
    seg = view["segments"][0]
    t0 = time.monotonic()
    while not renderer._renderer.has_mesh(seg) and time.monotonic() - t0 < 120:
        act()
    out["mesh_ready_ms"] = ms(t0) if renderer._renderer.has_mesh(seg) else None
    out["frame_ms"] = stats([act() for _ in range(frames)])

    # 2D picks on a grid around the view centre (what selecting a segment costs)
    centre = np.asarray(state["position"]) * np.asarray(VOX)
    xs = float(state["crossSectionScale"])
    p2 = []
    for dx in (-1500, -500, 500, 1500):
        for dy in (-1500, -500, 500, 1500):
            t = time.monotonic()
            if live:
                renderer.pick(float(PANE / renderer.layout.capture_scale / 2 + dx / 200),
                              float(300 + dy / 200))
            else:
                renderer._pick_em_tiles().segment_at(centre + [dx, dy, 0], xs * renderer._canonical_nm)
            p2.append(ms(t))
    out["pick2d_ms"] = stats(p2)

    # 3D picks on pixels the selected mesh covers
    st = renderer.state
    try:
        depth, _, _ = renderer._renderer.pick_depth(
            st["segments"], np.asarray(st["position"]) * np.asarray(VOX), st["projectionOrientation"],
            float(st["projectionScale"]) * SCALE_CAL_NM)
        ys, xs_ = np.nonzero(depth < 0.9999)
        sel = np.random.default_rng(0).choice(len(ys), min(12, len(ys)), replace=False) if len(ys) else []
        scale = renderer.layout.capture_scale
        p3 = []
        for k in sel:
            x_css, y_css = (PANE + xs_[k] + 0.5) / scale, (TOOLBAR_3D + ys[k] + 0.5) / scale
            t = time.monotonic()
            renderer.pick(x_css, y_css) if live else renderer._segment_under_3d(x_css, y_css)
            p3.append(ms(t))
        out["pick3d_ms"] = stats(p3)
    except Exception as e:  # noqa: BLE001 — record, keep benchmarking
        out["pick3d_error"] = str(e)[:120]
    return out


def remap_segments(seg_url: str, views: list[dict]) -> list[dict]:
    """Segment ids are per snapshot: name each view's segment by the label the
    given volume has at the view position (v783 ids do not exist in m630)."""
    from cloudvolume import CloudVolume
    cv = CloudVolume(seg_url, use_https=True, progress=False, mip=0, fill_missing=True)
    out = []
    for v in views:
        p = (np.asarray(v["position"]) * np.asarray(VOX) / np.asarray(cv.resolution)).astype(int)
        cut = np.asarray(cv[p[0] - 8:p[0] + 9, p[1] - 8:p[1] + 9, p[2]:p[2] + 1]).reshape(-1)
        ids, n = np.unique(cut[cut != 0], return_counts=True)
        out.append({**v, "segments": [str(int(ids[np.argmax(n)]))] if len(ids) else v["segments"]})
    return out


def run_static(seg_url: str, views: list[dict]) -> dict:
    if seg_url != M783:
        views = remap_segments(seg_url, views)
    r = SimulatorRenderer(dataset=DatasetSpec(em_url=EM, seg_url=seg_url, voxel_nm=VOX),
                          left_pane=True, right_pane=True)
    env = Environment(backend=r, orientation="euler")
    res = {}
    for i, v in enumerate(views):
        res[f"view{i}_cold"] = measure(env, r, v, live=False)
        res[f"view{i}_warm"] = measure(env, r, v, live=False)
    env.close()
    return res


def run_live(views: list[dict]) -> dict:
    from cloudvolume import CloudVolume
    from ngllib.proofread import ChunkedGraph, ChunkGeometry, LocalEdits
    from ngllib.proofread.env import ProofreadingEnvironment
    geom = ChunkGeometry.from_cloudvolume(CloudVolume(GRAPHENE.replace("middleauth+", ""), use_https=True,
                                                      progress=False))
    edits = LocalEdits(ChunkedGraph.from_source(GRAPHENE), geom)
    past = LocalEdits(ChunkedGraph.from_source(GRAPHENE), geom, timestamp=T630)
    r = SimulatorRenderer(dataset=DatasetSpec(em_url=EM, seg_url=GRAPHENE, voxel_nm=VOX, mesh_url=M783),
                          edits=edits, left_pane=True, right_pane=True)
    env = ProofreadingEnvironment(backend=r, orientation="euler")
    res = {}
    for i, v in enumerate(views):
        for tag in ("cold", "warm"):
            m = measure(env, r, v, live=True)
            svs = np.unique(r._tiles.get("sv_ids", np.zeros(1, np.uint64)))
            svs = svs[svs != 0]
            t = time.monotonic()
            past.base_roots(svs)               # the flip's second mapping (v630 time)
            m["flip_second_mapping_ms"] = ms(t)
            m["view_supervoxels"] = int(svs.size)
            res[f"view{i}_{tag}"] = m
    env.close()
    return res


def summarize(res: dict) -> dict:
    out = {}
    for tag in ("cold", "warm"):
        rows = [v for k, v in res.items() if k.endswith(tag)]
        out[tag] = {
            "reset_ms": stats([r.get("reset_ms") for r in rows]),
            "mesh_ready_ms": stats([r.get("mesh_ready_ms") for r in rows]),
            "frame_p50_ms": stats([r.get("frame_ms", {}).get("p50") for r in rows]),
            "pick2d_p50_ms": stats([r.get("pick2d_ms", {}).get("p50") for r in rows]),
            "pick2d_max_ms": stats([r.get("pick2d_ms", {}).get("max") for r in rows]),
            "pick3d_p50_ms": stats([r.get("pick3d_ms", {}).get("p50") for r in rows]),
        }
        if any("flip_second_mapping_ms" in r for r in rows):
            out[tag]["flip_second_mapping_ms"] = stats([r.get("flip_second_mapping_ms") for r in rows])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--sites", type=int, default=4)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out")
    ap.add_argument("--paths", default="static_m783,static_m630,live")
    args = ap.parse_args()
    views = [AUDIT_VIEW] + bank_views(args.bank, args.sites, args.seed)
    out = {"views": views}
    runs = {"static_m783": lambda: run_static(M783, views), "static_m630": lambda: run_static(M630, views),
            "live": lambda: run_live(views)}
    for name, fn in ((k, runs[k]) for k in args.paths.split(",")):
        t0 = time.monotonic()
        try:
            out[name] = fn()
        except Exception as e:  # noqa: BLE001 — one path failing must not hide the others
            import traceback
            out[name] = {"error": traceback.format_exc()[-600:]}
        out[f"{name}_total_s"] = round(time.monotonic() - t0, 1)
        print(f"[bench] {name} done in {out[f'{name}_total_s']} s", flush=True)
    out["summary"] = {k: summarize(out[k]) for k in ("static_m783", "static_m630", "live")
                      if isinstance(out.get(k), dict) and "error" not in out[k]}
    print(json.dumps(out["summary"], indent=1))
    for k in ("static_m783", "static_m630", "live"):
        if isinstance(out.get(k), dict) and "error" in out[k]:
            print(f"[bench] {k} ERROR: {out[k]['error']}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
