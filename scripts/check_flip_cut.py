"""Check that a PARTIAL flip's cut old segments are drawn consistently in 3D.

A flip table's cut segments (em.load_flip_parts) are meshed from their level-2
nodes inside the flipped region, so 3D should agree with the truncated 2D
drawing. For random cut segments: sample mesh vertices and read the NEW
snapshot's segment at each (+-1 voxel at 32 nm); the share inside the flipped
set should be high for the clipped mesh and lower for the whole historical
mesh. Also renders each one selected (2D proofreader view + 3D) to a montage.

    PYTHONPATH=<ngllib>/src python scripts/check_flip_cut.py --table <tables>/train.npz --out-dir <dir>
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from ngllib import Environment
from ngllib.dataset import DatasetSpec
from ngllib.simulator import SimulatorRenderer
from ngllib.simulator.em import MeshStore, Source, load_flip_parts, load_flip_table, worker_mesh_parts

EM = "precomputed://https://bossdb-open-data.s3.amazonaws.com/flywire/fafbv14"
M783, M630 = "precomputed://gs://flywire_v141_m783", "precomputed://gs://flywire_v141_m630"
GRAPHENE = "graphene://https://prod.flywire-daf.com/segmentation/1.0/flywire_public"
VOX = (4.0, 4.0, 40.0)


def inside_share(cv, verts_nm, flip, n=300, seed=0) -> float:
    if len(verts_nm) == 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    pick = verts_nm[rng.choice(len(verts_nm), min(n, len(verts_nm)), replace=False)]
    res = np.asarray(cv.resolution, float)
    hits = []
    for p in pick:
        v = (p / res).astype(int)
        cut = np.asarray(cv[v[0] - 1:v[0] + 2, v[1] - 1:v[1] + 2, v[2]:v[2] + 1]).reshape(-1)
        cut = cut[cut != 0]
        if len(cut):
            hits.append(bool(np.isin(cut, flip).any()))
    return float(np.mean(hits)) if hits else float("nan")


def main():
    from cloudvolume import CloudVolume
    from PIL import Image, ImageDraw, ImageFont

    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--render", type=int, default=4)
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    flip, _ = load_flip_table(args.table)
    parts = load_flip_parts(args.table)
    ds = DatasetSpec(em_url=EM, seg_url=M783, voxel_nm=VOX, flip_seg_url=M630, flip_table=args.table,
                     mesh_fallback_url=GRAPHENE)
    src = Source(ds)
    store = MeshStore(src)
    cv = CloudVolume(M783, use_https=True, progress=False, mip=1, fill_missing=True)
    ids = sorted(parts)
    rng = np.random.default_rng(args.seed)
    sample = [ids[i] for i in rng.choice(len(ids), min(args.n, len(ids)), replace=False)]
    print(f"[cut] cut segments in table {len(ids)}; checking {len(sample)}", flush=True)

    rows = []
    for rid in sample:
        rec = {"segment": rid, "l2_parts": len(parts[rid])}
        try:
            v, _, f = worker_mesh_parts(src, [], parts[rid], 0)
            rec["clipped_verts"] = int(len(v))
            rec["clipped_inside"] = round(inside_share(cv, np.asarray(v), flip), 3)
            vf, _ = store.get(rid)
            rec["full_verts"] = int(len(vf))
            rec["full_inside"] = round(inside_share(cv, np.asarray(vf), flip), 3)
            rec["centre_nm"] = np.asarray(v).mean(0).round().tolist()
        except Exception as e:  # noqa: BLE001 — record, keep checking
            rec["error"] = str(e)[:160]
        rows.append(rec)
        print(json.dumps(rec), flush=True)

    ok = [r for r in rows if "error" not in r]
    summary = {"checked": len(rows), "errors": len(rows) - len(ok),
               "clipped_inside_median": float(np.nanmedian([r["clipped_inside"] for r in ok])) if ok else None,
               "full_inside_median": float(np.nanmedian([r["full_inside"] for r in ok])) if ok else None,
               "clipped_vertex_share_median": float(np.median([r["clipped_verts"] / max(1, r["full_verts"])
                                                               for r in ok])) if ok else None}
    print("SUMMARY", json.dumps(summary), flush=True)

    # Render a few: proofreader 2D view + clipped 3D mesh, selected at the clipped part's centre.
    r = SimulatorRenderer(dataset=ds, left_pane=True, right_pane=True, not_selected_alpha=0.3)
    env = Environment(backend=r, orientation="euler")
    font = ImageFont.load_default(size=15)
    tiles = []
    for rec in [x for x in ok if x["clipped_verts"] > 0][:args.render]:
        c = np.asarray(rec["centre_nm"], float)
        env.reset(options={"state": {"position": (c / np.asarray(VOX)).tolist(), "crossSectionScale": 2.0,
                                     "projectionScale": 30000.0, "projectionOrientation": [0, 0, 0, 1],
                                     "segments": [rec["segment"]]}})
        _, img = r.observe()
        im = Image.fromarray(np.asarray(img)[..., :3])
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, im.width, 22], fill=(245, 245, 245))
        d.text((6, 3), f"cut segment {rec['segment']}: {rec['l2_parts']} L2 parts, clipped mesh "
                       f"{rec['clipped_verts']} / full {rec['full_verts']} verts, inside {rec['clipped_inside']} "
                       f"vs {rec['full_inside']}", fill=(30, 30, 30), font=font)
        tiles.append(im)
    env.close()
    if tiles:
        m = Image.new("RGB", (max(t.width for t in tiles), sum(t.height for t in tiles) + 6 * (len(tiles) - 1)),
                      (255, 255, 255))
        y = 0
        for t in tiles:
            m.paste(t, (0, y)); y += t.height + 6
        m.save(os.path.join(args.out_dir, "flip_cut_check.png"))
    json.dump({"summary": summary, "rows": rows}, open(os.path.join(args.out_dir, "flip_cut_check.json"), "w"),
              indent=1)


if __name__ == "__main__":
    main()
