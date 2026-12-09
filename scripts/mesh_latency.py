"""Mesh latency of the simulator, comparable to FlyWire's in the browser.

For each case, the time from an action to the segment's mesh being fully on
screen (full resolution resident), measured by stepping the renderer:
  select <root>       -- a segment becomes visible (mesh fetched from scratch)
  merge <sv,x,y,z> <sv,x,y,z>  -- a sandboxed merge of two visible segments
Same neurons as the FlyWire measurement (ngl.flywire.ai, 2026-12-09:
select ~3.7-3.8 s on public data; Sandbox merge ~7.2 s to a settled 3D pane).

    PYTHONPATH=<ngllib>/src python scripts/mesh_latency.py --dataset sandbox \
        --select <root> --merge sv,x,y,z sv,x,y,z
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from ngllib.dataset import DatasetSpec
from ngllib.proofread import ChunkedGraph, ChunkGeometry, LocalEdits
from ngllib.simulator import SimulatorRenderer

EM = "precomputed://https://bossdb-open-data.s3.amazonaws.com/flywire/fafbv14"
SOURCES = {
    "public": ("graphene://middleauth+https://prodv1.flywire-daf.com/segmentation/1.0/flywire_public",
               "precomputed://gs://flywire_v141_m783"),
    "sandbox": ("graphene://https://minnie.microns-daf.com/segmentation/table/fly_training_v2_x1", None),
}


def settled(r, rid) -> bool:
    """Full-resolution mesh resident for every mesh drawing this segment."""
    parts = r._mesh_ids([rid])
    return all(r._renderer.has_mesh(p) and p not in r._mesh_fine and p not in r._mesh_futs
               and p not in r._fine_futs for p in parts)


def visible(r, rid) -> bool:
    return all(r._renderer.has_mesh(p) for p in r._mesh_ids([rid]))


def wait(r, rid, limit=60.0):
    t0, first = time.monotonic(), None
    while time.monotonic() - t0 < limit:
        r.observe()
        if first is None and visible(r, rid):
            first = time.monotonic() - t0
        if settled(r, rid):
            return first, time.monotonic() - t0
        time.sleep(0.01)
    return first, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(SOURCES), required=True)
    ap.add_argument("--position", type=float, nargs=3, default=[158581.0, 72226.0, 2189.0])
    ap.add_argument("--select", nargs="*", default=[], help="root ids to time from scratch")
    ap.add_argument("--merge", nargs=2, metavar="SV,X,Y,Z", help="two merge points (nm)")
    ap.add_argument("--warmup", type=float, default=8.0, help="seconds to let start-up warm-up finish")
    ap.add_argument("--out")
    args = ap.parse_args()
    seg, mesh = SOURCES[args.dataset]
    from cloudvolume import CloudVolume

    geom = ChunkGeometry.from_cloudvolume(CloudVolume(seg.replace("middleauth+", ""), use_https=True,
                                                      progress=False))
    edits = LocalEdits(ChunkedGraph.from_source(seg), geom)
    r = SimulatorRenderer(dataset=DatasetSpec(em_url=EM, seg_url=seg, voxel_nm=(4.0, 4.0, 40.0),
                                              mesh_url=mesh),
                          edits=edits, left_pane=True, right_pane=True)
    st = {"position": list(args.position), "crossSectionScale": 2.0,
          "projectionOrientation": [0.0, 0.0, 0.0, 1.0], "projectionScale": 20000.0, "segments": []}
    r.reset_to(st)
    r.observe()
    # FlyWire was measured with its page already loaded: compare warm, after
    # the renderer's start-up warm-up of its mesh workers has finished.
    time.sleep(args.warmup)
    out = {"dataset": args.dataset, "select": {}, "merge": None}
    shown: list[str] = []
    for rid in args.select:
        shown.append(str(rid))
        r.set_state({**st, "segments": list(shown)})
        first, done = wait(r, str(rid))
        out["select"][rid] = {"first_visible_s": first, "settled_s": done}
        print("select", rid, out["select"][rid], flush=True)
    if args.merge:
        pts = []
        for p in args.merge:
            sv, *xyz = p.split(",")
            pts.append((int(sv), tuple(float(v) for v in xyz)))
        roots = [str(int(x)) for x in edits.resolve([p[0] for p in pts])]
        for rid in roots:
            if rid not in shown:
                shown.append(rid)
                r.set_state({**st, "segments": list(shown)})
                first, done = wait(r, rid)
                out["select"][rid] = {"first_visible_s": first, "settled_s": done}
                print("select", rid, out["select"][rid], flush=True)
        t0 = time.monotonic()
        res = edits.merge(*pts)
        new = str(res.added[0])
        shown = [s for s in shown if s not in roots] + [new]
        r.set_state({**st, "segments": list(shown)})
        first, done = wait(r, new)
        out["merge"] = {"roots": roots, "edit_s": res.seconds, "first_visible_s": first,
                        "settled_s": done, "total_s": time.monotonic() - t0}
        print("merge", out["merge"], flush=True)
    r.close()
    print(json.dumps(out, indent=1))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
