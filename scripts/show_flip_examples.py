"""Characteristic before/after images of the error/fixed flip (GPU node).

Each row: the same view in the unit's ERROR phase and its FIXED phase, framed
as a proofreader would inspect the site: zoomed in, every segment visible in
2D (not_selected_alpha), and the segments under the site's edit points
selected so 3D shows all the pieces (both pieces of a missing merge; the
wrongly fused object of a split). Sites are drawn at random among those whose
change is visible (bank render check); --giant adds recovered giant-unit
targets. --control renders one view with and without any flip (artifact check).

    PYTHONPATH=<ngllib>/src python scripts/show_flip_examples.py --bank <bank> \
        --tables <bank>/flip_tables_recovered --out-dir <dir>
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from ngllib import Environment
from ngllib.dataset import DatasetSpec
from ngllib.simulator import SimulatorRenderer

EM = "precomputed://https://bossdb-open-data.s3.amazonaws.com/flywire/fafbv14"
M783, M630 = "precomputed://gs://flywire_v141_m783", "precomputed://gs://flywire_v141_m630"
GRAPHENE = "graphene://https://prod.flywire-daf.com/segmentation/1.0/flywire_public"
VOX = (4.0, 4.0, 40.0)


def renderer(table: str | None):
    ds = DatasetSpec(em_url=EM, seg_url=M783, voxel_nm=VOX, mesh_fallback_url=GRAPHENE,
                     flip_seg_url=M630 if table else None, flip_table=table)
    r = SimulatorRenderer(dataset=ds, left_pane=True, right_pane=True, not_selected_alpha=0.3)
    return Environment(backend=r, orientation="euler"), r


def frame(env, r, pos_nm, pts_nm, xs, ps, label, font):
    from PIL import Image, ImageDraw
    state = {"position": (np.asarray(pos_nm) / np.asarray(VOX)).tolist(), "crossSectionScale": xs,
             "projectionScale": ps, "projectionOrientation": [0.0, 0.0, 0.0, 1.0], "segments": []}
    env.reset(options={"state": state})
    em = r._pick_em_tiles()
    segs = []
    for p in pts_nm:
        s = em.segment_at(p, 0.0)
        if s is not None and str(s) not in segs:
            segs.append(str(s))
    if segs:
        env.reset(options={"state": {**state, "segments": segs}})
    _, img = r.observe()
    im = Image.fromarray(np.asarray(img)[..., :3])
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 22], fill=(245, 245, 245))
    d.text((6, 3), f"{label} | {len(segs)} segment(s) under the edit points selected", fill=(30, 30, 30), font=font)
    return im, segs


def main():
    import pandas as pd
    from PIL import Image, ImageDraw, ImageFont

    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--giant", type=int, default=2)
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--control-nm", type=float, nargs=3, default=None)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    font = ImageFont.load_default(size=15)

    sites = pd.read_parquet(f"{args.bank}/sites.parquet")
    vis = sites[(sites["status"] == "evident") & sites["flip_eligible"].astype(bool)
                & sites["visible"].fillna(False).astype(bool) & sites["render_ok"].fillna(False).astype(bool)]
    rng = np.random.default_rng(args.seed)
    pick = []
    for kind in ("merge", "split"):
        for split in ("train", "eval"):
            sub = vis[(vis["kind"] == kind) & (vis["split"] == split)]
            k = max(1, args.n // 4)
            pick += [r for r in sub.sample(min(k, len(sub)), random_state=int(rng.integers(1 << 30))).itertuples()]
    gpath = f"{args.bank}/giant_recovery/group_sites.parquet"
    if args.giant and os.path.exists(gpath):
        gs = pd.read_parquet(gpath)
        tg = gs[(gs["role"] == "target") & gs["selected"].astype(bool)]["site_id"].drop_duplicates()
        gsites = sites[sites["site_id"].isin(tg.sample(min(args.giant, len(tg)), random_state=args.seed))]
        pick += [r._replace(split="train") if hasattr(r, "_replace") else r for r in gsites.itertuples()]

    envs = {ph: renderer(os.path.join(args.tables, f"{ph}.npz")) for ph in ("train", "eval")}
    rows = []
    for s in pick:
        pts = np.array(json.loads(s.points_nm), float)
        ctr = pts.mean(0)
        error_ph = s.split
        fixed_ph = "eval" if error_ph == "train" else "train"
        giant = s.site_id in set(gsites["site_id"]) if args.giant and os.path.exists(gpath) else False
        tag = f"{s.kind} site {s.site_id} ({s.split}{', giant-unit group' if giant else ''})"
        a, sa = frame(*envs[error_ph], ctr, pts, 0.6, 9000.0, f"ERROR state - {tag}", font)
        b, sb = frame(*envs[fixed_ph], ctr, pts, 0.6, 9000.0, "FIXED state - same view", font)
        row = Image.new("RGB", (a.width + b.width + 8, a.height), (255, 255, 255))
        row.paste(a, (0, 0)); row.paste(b, (a.width + 8, 0))
        rows.append(row)
        print(json.dumps({"site": int(s.site_id), "kind": s.kind, "split": s.split, "giant": bool(giant),
                          "error_segments": sa, "fixed_segments": sb}), flush=True)
    H = sum(r.height for r in rows) + 8 * (len(rows) - 1)
    m = Image.new("RGB", (max(r.width for r in rows), H), (255, 255, 255))
    y = 0
    for r in rows:
        m.paste(r, (0, y)); y += r.height + 8
    m.save(os.path.join(args.out_dir, "flip_examples.png"))

    if args.control_nm is not None:
        c = np.asarray(args.control_nm, float)
        plain = renderer(None)
        a, _ = frame(*plain, c, [c], 2.0, 30000.0, "NO flip (plain m783)", font)
        b, _ = frame(*envs["train"], c, [c], 2.0, 30000.0, "TRAIN flip table", font)
        row = Image.new("RGB", (a.width + b.width + 8, a.height), (255, 255, 255))
        row.paste(a, (0, 0)); row.paste(b, (a.width + 8, 0))
        row.save(os.path.join(args.out_dir, "flip_control.png"))
        plain[0].close()
    for env, _ in envs.values():
        env.close()
    print("EXAMPLES_DONE", flush=True)


if __name__ == "__main__":
    main()
