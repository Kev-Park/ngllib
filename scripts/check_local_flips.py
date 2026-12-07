"""Check a LOCAL-flip pilot through the simulator (GPU node).

Error state = the pilot table (atom rules + level-2 meshes); fixed state =
plain m783 (no flip). Per pilot site:
  targeted  some edit point reads the small atom's v783 label when fixed and
            its error-state label (drawn_as) when flipped;
  local     in a window around the site, every pixel whose label differs
            between the two states belongs to a pilot atom rule (nothing else
            changes); reported as the share of differing pixels explained;
  meshes    segments under the edit points have a mesh in both states.
Renders zoomed before/after rows for the first --render sites.

    PYTHONPATH=<ngllib>/src python scripts/check_local_flips.py --pilot <dir> --out-dir <dir>
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from ngllib import Environment
from ngllib.dataset import DatasetSpec
from ngllib.simulator import SimulatorRenderer
from ngllib.simulator.em import (MeshStore, Source, load_flip_pairs, load_flip_parts, worker_mesh_file,
                                 worker_mesh_parts)

EM = "precomputed://https://bossdb-open-data.s3.amazonaws.com/flywire/fafbv14"
M783, M630 = "precomputed://gs://flywire_v141_m783", "precomputed://gs://flywire_v141_m630"
GRAPHENE = "graphene://https://prod.flywire-daf.com/segmentation/1.0/flywire_public"
VOX = (4.0, 4.0, 40.0)


def make(table, mesh_dir=None, sv_url=None):
    ds = DatasetSpec(em_url=EM, seg_url=M783, voxel_nm=VOX, mesh_fallback_url=GRAPHENE,
                     flip_seg_url=M630 if table and not sv_url else None,
                     flip_sv_url=sv_url if table else None, flip_table=table,
                     flip_mesh_dir=mesh_dir if table else None)
    r = SimulatorRenderer(dataset=ds, left_pane=True, right_pane=True, not_selected_alpha=0.3)
    return Environment(backend=r, orientation="euler"), r


def mesh_inside(em, verts, seg, n=200, seed=0) -> float:
    """Share of a mesh's vertices whose drawn label (+-1 voxel at 32 nm) is the
    segment itself -- 3D/2D agreement. Surface vertices also sample the
    neighbour, so ~0.7 is the ceiling (fixed-state baseline)."""
    if verts is None or len(verts) == 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    pick = verts[rng.choice(len(verts), min(n, len(verts)), replace=False)]
    hits = []
    for p in pick:
        v = (p / np.array([32.0, 32.0, 40.0])).astype(int)
        lab, _ = em._labels(32.0, np.s_[v[0] - 1:v[0] + 2, v[1] - 1:v[1] + 2, v[2]:v[2] + 1])
        hits.append(bool((np.asarray(lab).reshape(-1) == int(seg)).any()))
    return float(np.mean(hits))


def main():
    import pandas as pd
    from PIL import Image, ImageDraw, ImageFont

    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", default=None, help="pilot dir (pilot.npz + pilot_sites.parquet)")
    ap.add_argument("--table", default=None, help="bank phase table (.npz), instead of --pilot")
    ap.add_argument("--sites", default=None, help="bank local_sites.parquet (with --table)")
    ap.add_argument("--phase", default=None, help="keep sites with in_<phase> (with --sites)")
    ap.add_argument("--mesh-dir", default=None, help="prebuilt flip meshes (flip_mesh_dir)")
    ap.add_argument("--max-sites", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--render", type=int, default=10)
    ap.add_argument("--half-um", type=float, default=3.0)
    ap.add_argument("--sv-url", default=None, help="supervoxel-keyed table: the supervoxel layer")
    ap.add_argument("--xs", type=float, default=0.6, help="crossSectionScale of the rendered tiles "
                    "(1.0 = the training default zoom)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    table = args.table or os.path.join(args.pilot, "pilot.npz")
    if args.sv_url:
        from ngllib.simulator.em import load_flip_svs
        _, new_, out_ = load_flip_svs(table)
        rule_pat = set(zip(np.asarray(new_).tolist(), np.asarray(out_).tolist()))
    else:
        pairs = load_flip_pairs(table)
        rule_pat = {(new, out) for (old, new), out in pairs.items()}   # (fixed label, error label)
    sites = pd.read_parquet(args.sites or os.path.join(args.pilot, "pilot_sites.parquet"))
    if args.phase:
        sites = sites[sites[f"in_{args.phase}"].astype(bool)]
    if args.max_sites:
        sites = sites.sample(min(args.max_sites, len(sites)), random_state=0)
    parts = load_flip_parts(table)
    err_env, err_r = make(table, args.mesh_dir, args.sv_url)
    fix_env, fix_r = make(None)
    font = ImageFont.load_default(size=15)

    rows, imgs = [], []
    for i, s in enumerate(sites.itertuples()):
        pts = np.array(json.loads(s.points_nm), float)
        ctr = pts.mean(0)
        em_e, em_f = err_r._pick_em_tiles(), fix_r._pick_em_tiles()
        pe = [em_e.segment_at(p, 0.0) for p in pts]
        pf = [em_f.segment_at(p, 0.0) for p in pts]
        targeted = any(f == s.atom_new and e == s.drawn_as for e, f in zip(pe, pf))
        # locality: label differences in a window at the site's median section
        half = args.half_um * 1000
        lo = ((ctr[:2] - half) / 16).astype(int); n = int(2 * half / 16); z = int(round(np.median(pts[:, 2]) / 40))
        sl = np.s_[lo[0]:lo[0] + n, lo[1]:lo[1] + n, z:z + 1]
        le, _ = em_e._labels(0.0, sl)
        lf, _ = em_f._labels(0.0, sl)
        le, lf = le.reshape(-1), lf.reshape(-1)
        diff = le != lf
        if diff.any():
            explained = float(np.mean([(a, b) in rule_pat
                                       for a, b in zip(lf[diff].tolist(), le[diff].tolist())]))
        else:
            explained = float("nan")
        rec = {"site_id": int(s.site_id), "kind": s.kind, "unit_ops": int(getattr(s, "unit_ops", -1)), "targeted": bool(targeted),
               "diff_px": int(diff.sum()), "diff_explained": explained}
        # 3D/2D agreement of the segment the error is drawn as (error state),
        # against the same test on the fixed state's segment at that point.
        try:
            d = int(s.drawn_as)
            mfile = os.path.join(args.mesh_dir, f"{d}.npz") if args.mesh_dir else None
            if mfile and os.path.exists(mfile):
                v_err, _, _ = worker_mesh_file(mfile)
            elif str(d) in parts:
                l2 = parts[str(d)]
                if len(l2) > 150:     # agreement is a vertex statistic: a node sample suffices
                    l2 = list(np.random.default_rng(0).choice(l2, 150, replace=False))
                v_err, _, _ = worker_mesh_parts(err_r.source, [], l2, 0)
            else:
                v_err, _ = MeshStore(err_r.source).get(str(d))
            rec["mesh_inside_error"] = round(mesh_inside(em_e, np.asarray(v_err), d), 3)
            v_fix, _ = MeshStore(fix_r.source).get(str(int(s.atom_new)))
            rec["mesh_inside_fixed"] = round(mesh_inside(em_f, np.asarray(v_fix), int(s.atom_new)), 3)
        except Exception as e:  # noqa: BLE001
            rec["mesh_err"] = str(e)[:100]
        if i < args.render:
            tiles = []
            for env, r, picks, label in ((err_env, err_r, pe, "ERROR (local flip)"), (fix_env, fix_r, pf, "FIXED (m783)")):
                segs = [str(x) for x in dict.fromkeys(p for p in picks if p)]
                state = {"position": (ctr / np.asarray(VOX)).tolist(), "crossSectionScale": args.xs,
                         "projectionScale": 2500.0, "projectionOrientation": [0, 0, 0, 1], "segments": segs}
                env.reset(options={"state": state})
                rec[f"mesh_{label.split()[0].lower()}"] = all(r._renderer.has_mesh(x) for x in segs)
                _, img = r.observe()
                im = Image.fromarray(np.asarray(img)[..., :3])
                d = ImageDraw.Draw(im)
                d.rectangle([0, 0, im.width, 22], fill=(245, 245, 245))
                d.text((6, 3), f"{label} - {s.kind} site {s.site_id}, " + (
                               f"edited {pd.Timestamp(int(s.t_ms), unit='ms').date()}, " if hasattr(s, "t_ms")
                               else f"unit edits {s.unit_ops}, ") +
                               f"{len(segs)} segment(s) under the edit points", fill=(30, 30, 30), font=font)
                tiles.append(im)
            row = Image.new("RGB", (tiles[0].width * 2 + 8, tiles[0].height), (255, 255, 255))
            row.paste(tiles[0], (0, 0)); row.paste(tiles[1], (tiles[0].width + 8, 0))
            imgs.append(row)
        rows.append(rec)
        print(json.dumps(rec), flush=True)

    df = pd.DataFrame(rows)
    summary = {"sites": len(df), "targeted": int(df["targeted"].sum()),
               "windows_with_change": int((df["diff_px"] > 0).sum()),
               "diff_explained_median": float(df["diff_explained"].median()),
               "diff_explained_min": float(df["diff_explained"].min()),
               "meshes_ok_rendered": int(sum(r.get("mesh_error", False) and r.get("mesh_fixed", False) for r in rows)),
               "mesh_inside_error_median": float(df["mesh_inside_error"].median()) if "mesh_inside_error" in df else None,
               "mesh_inside_fixed_median": float(df["mesh_inside_fixed"].median()) if "mesh_inside_fixed" in df else None,
               "mesh_inside_error_p10": float(df["mesh_inside_error"].quantile(.1)) if "mesh_inside_error" in df else None}
    print("SUMMARY", json.dumps(summary), flush=True)
    if imgs:
        m = Image.new("RGB", (imgs[0].width, sum(x.height for x in imgs) + 8 * (len(imgs) - 1)), (255, 255, 255))
        y = 0
        for x in imgs:
            m.paste(x, (0, y)); y += x.height + 8
        m.save(os.path.join(args.out_dir, "local_flips.png"))
    json.dump({"summary": summary, "rows": rows}, open(os.path.join(args.out_dir, "local_flips.json"), "w"), indent=1)
    err_env.close(); fix_env.close()


if __name__ == "__main__":
    main()
