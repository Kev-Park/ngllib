"""Render check of the error/fixed flip through the simulator itself (GPU node).

For random flip-eligible bank sites, render the site with the TRAIN-phase and
EVAL-phase flip tables (2D pane in show-all mode: every segment coloured, as a
proofreader sees it), then select the segment under the site point:
  - in the phase where the site's unit is flipped, the pick must be one of the
    table's `allow` (v630) segments and its mesh must load;
  - in the other phase it must not be.
Writes a montage (one row per site: train frame | eval frame) and a JSON
summary.

    PYTHONPATH=<ngllib>/src python scripts/check_flip_render.py --bank <bank> \
        --tables <bank>/flip_tables_units --out-dir <dir>
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from ngllib import Environment
from ngllib.dataset import DatasetSpec
from ngllib.simulator import SimulatorRenderer
from ngllib.simulator.em import load_flip_table

EM = "precomputed://https://bossdb-open-data.s3.amazonaws.com/flywire/fafbv14"
M783, M630 = "precomputed://gs://flywire_v141_m783", "precomputed://gs://flywire_v141_m630"
# meshes any root, incl. tiny historical fragments the static exports skip (CAVE token)
GRAPHENE = "graphene://https://prod.flywire-daf.com/segmentation/1.0/flywire_public"
VOX = (4.0, 4.0, 40.0)


def main():
    import pandas as pd
    from PIL import Image, ImageDraw, ImageFont

    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--per-split", type=int, default=4)
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    units = pd.read_parquet(f"{args.bank}/units.parquet")
    sites = pd.read_parquet(f"{args.bank}/sites.parquet")
    ok = sites[(sites["status"] == "evident") & sites["flip_eligible"].astype(bool)]
    pick = pd.concat([ok[ok["split"] == s].sample(args.per_split, random_state=args.seed)
                      for s in ("train", "eval")])
    v783 = {int(u): json.loads(v) for u, v in zip(units["unit_id"], units["v783_roots"])}

    envs, tables = {}, {}
    for phase in ("train", "eval"):
        path = os.path.join(args.tables, f"{phase}.npz")
        tables[phase] = load_flip_table(path)
        r = SimulatorRenderer(dataset=DatasetSpec(em_url=EM, seg_url=M783, voxel_nm=VOX,
                                                  flip_seg_url=M630, flip_table=path,
                                                  mesh_fallback_url=GRAPHENE),
                              left_pane=True, right_pane=True,
                              not_selected_alpha=0.3)     # surrounding segmentation stays visible
        envs[phase] = (Environment(backend=r, orientation="euler"), r)

    rows, frames = [], []
    font = ImageFont.load_default(size=15)
    for s in pick.itertuples():
        pts = np.array(json.loads(s.points_nm), float)
        p = pts[0]
        pos_vox = [p[0] / VOX[0], p[1] / VOX[1], p[2] / VOX[2]]
        rec = {"site_id": int(s.site_id), "split": s.split, "kind": s.kind}
        tiles = []
        for phase in ("train", "eval"):
            env, r = envs[phase]
            flipped = phase == s.split
            state = {"position": pos_vox, "crossSectionScale": 1.0, "projectionScale": 6000.0,
                     "projectionOrientation": [0.0, 0.0, 0.0, 1.0], "segments": []}
            t0 = time.monotonic()
            env.reset(options={"state": state})
            pick_id = r._pick_em_tiles().segment_at(p, 1.0 * r._canonical_nm)
            in_allow = pick_id is not None and np.isin(np.uint64(pick_id), tables[phase][1]).item()
            in_unit_v783 = pick_id is not None and int(pick_id) in set(v783[int(s.unit_id)])
            mesh_ms = None
            if pick_id is not None:
                env.reset(options={"state": {**state, "segments": [str(pick_id)]}})
                t1 = time.monotonic()
                while not r._renderer.has_mesh(str(pick_id)) and time.monotonic() - t1 < 60:
                    env.step({k: v.sample() * 0 for k, v in env.action_space.spaces.items()} | {"action_type": 3})
                mesh_ms = round((time.monotonic() - t1) * 1e3) if r._renderer.has_mesh(str(pick_id)) else None
            _, img = r.observe()
            rec[phase] = {"flipped": flipped, "pick": None if pick_id is None else str(pick_id),
                          "pick_is_v630": bool(in_allow), "pick_is_unit_v783": bool(in_unit_v783),
                          "mesh_ms": mesh_ms, "ok": (bool(in_allow) if flipped else (not in_allow and bool(in_unit_v783))),
                          "reset_ms": round((time.monotonic() - t0) * 1e3)}
            im = Image.fromarray(np.asarray(img)[..., :3])
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, im.width, 22], fill=(245, 245, 245))
            d.text((6, 3), f"{phase.upper()} phase - unit {'ERRORS' if flipped else 'fixed'} - picked "
                           f"{'v630' if in_allow else 'v783'} segment, mesh {mesh_ms} ms", fill=(30, 30, 30), font=font)
            tiles.append(im)
        rows.append(rec)
        w = sum(t.width for t in tiles) + 8
        row = Image.new("RGB", (w, tiles[0].height + 24), (255, 255, 255))
        ImageDraw.Draw(row).text((6, 3), f"site {s.site_id} ({s.split}, {s.kind})", fill=(30, 30, 30), font=font)
        x = 0
        for t in tiles:
            row.paste(t, (x, 24)); x += t.width + 8
        frames.append(row)
        print(json.dumps(rec), flush=True)

    H = sum(f.height for f in frames) + 6 * (len(frames) - 1)
    m = Image.new("RGB", (max(f.width for f in frames), H), (255, 255, 255))
    y = 0
    for f in frames:
        m.paste(f, (0, y)); y += f.height + 6
    m.save(os.path.join(args.out_dir, "flip_render_check.png"))
    ok_all = [rec[ph]["ok"] for rec in rows for ph in ("train", "eval")]
    summary = {"checks": len(ok_all), "passed": int(sum(ok_all)),
               "mesh_loaded": int(sum(rec[ph]["mesh_ms"] is not None for rec in rows for ph in ("train", "eval")))}
    json.dump({"summary": summary, "rows": rows}, open(os.path.join(args.out_dir, "flip_render_check.json"), "w"), indent=1)
    print("SUMMARY", json.dumps(summary), flush=True)
    for env, _ in envs.values():
        env.close()


if __name__ == "__main__":
    main()
