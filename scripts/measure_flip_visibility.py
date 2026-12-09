"""Per-site 2D visibility of local flips at TRAINING observation resolution.

At crossSectionScale 1 the 2D pane spans CSS_PANE x 4 nm (~3.6 um) and the
policy sees it at 224 px: one observation pixel ~ 16 nm = the segmentation
base resolution, one DINO patch (14 px) ~ 225 nm. So pixel counts at 16 nm are
observation pixels at the default zoom.

Per site, over a pane-sized window centred on the site and the sections
spanning its edit points +/- --z-pad, comparing the flipped table vs m783:
  own_px_max   the site's OWN changed pixels (fixed label atom_new drawn as
               drawn_as) on its best section -- what an agent sees at most;
  own_px_med   median over the sections where it shows at all;
  own_sections how many sections show it;
  other_px_max changed pixels of OTHER sites in the same window (crowding);
  own_dist_nm  distance from the nearest edit point to the nearest own changed
               pixel (nm, 3D) -- the error must show near the declare target.
Error EXTENT vs the declare radius (--eps-nm, the search reward's eps):
  own_in_eps_frac   fraction of own pixels within eps of the nearest edit
                    point -- the chance a declare aimed at a random visible
                    error pixel is rewarded;
  own_far_p50/p90/max_nm  own pixels' distance to the nearest edit point;
  best_ctr_nm       distance from the nearest edit point to the centroid of
                    the own pixels on the best section (where it shows most).
Extent is clipped by the window (pane in-plane, z range +/- --z-pad).
--which fail measures the sites the gate REJECTED (pass their phase's FULL
table, e.g. <phase>.npz, so their flips are drawn): the gate's `targeted`
needs one edit-point voxel to flip, which misses clicks on membranes.
--gate-cols adds the gate's columns (targeted, explained, diff_px, passes) from
the same window -- over the whole pane and z range, so `explained` is at least
as strict as gate_local_flips.py's single section -- and the output can be
passed to finalize as both gate and visibility.
The gate's diff_px also counted the other sites' pixels; this does not.

    PYTHONPATH=<ngllib>/src python scripts/measure_flip_visibility.py --table <phase>_gated.npz \
        --sites local_sites.parquet --gate gate_<phase>.parquet --phase eval --out vis_<phase>.parquet
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from ngllib.dataset import DatasetSpec
from ngllib.simulator.em import EMTiles, Source
from ngllib.simulator.pane2d import pane_extents_nm

EM = "precomputed://https://bossdb-open-data.s3.amazonaws.com/flywire/fafbv14"
M783, M630 = "precomputed://gs://flywire_v141_m783", "precomputed://gs://flywire_v141_m630"
VOX = (4.0, 4.0, 40.0)
SEG_NM = 16.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--sites", required=True)
    ap.add_argument("--gate", help="gate parquet (not needed with --which all)")
    ap.add_argument("--phase", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--xs", type=float, default=1.0, help="crossSectionScale of the window")
    ap.add_argument("--z-pad", type=int, default=10, help="sections beyond the edit points' z range")
    ap.add_argument("--eps-nm", type=float, default=1000.0, help="declare radius for the extent columns")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--which", choices=["pass", "fail", "all"], default="pass", help="gate verdicts measured")
    ap.add_argument("--sv-url", help="supervoxel-keyed table (scripts/build_sv_bank.py): the supervoxel layer")
    ap.add_argument("--shard", help="k/n: every n-th site from k (merge the parquets afterwards)")
    ap.add_argument("--gate-cols", action="store_true",
                    help="also the CPU gate's columns from the same window (targeted, explained, diff_px), "
                         "so one pass replaces gate_local_flips.py (output usable as the gate parquet)")
    args = ap.parse_args()

    sites = pd.read_parquet(args.sites)
    sites = sites[sites[f"in_{args.phase}"].astype(bool)]
    if args.which != "all":
        if not args.gate:
            ap.error("--which pass|fail needs --gate")
        gate = pd.read_parquet(args.gate)
        passed = gate["passes"].astype(bool)
        chosen = passed if args.which == "pass" else ~passed
        sites = sites[sites["site_id"].isin(set(gate.loc[chosen, "site_id"]))]
    if args.limit:
        sites = sites.sample(n=min(args.limit, len(sites)), random_state=0)
    if args.shard:
        k, n = (int(x) for x in args.shard.split("/"))
        sites = sites.iloc[k::n]
    ext = pane_extents_nm(args.xs)
    nx, ny = int(ext[0] / SEG_NM), int(ext[1] / SEG_NM)
    flip_ds = (DatasetSpec(em_url=EM, seg_url=M783, voxel_nm=VOX, flip_sv_url=args.sv_url, flip_table=args.table)
               if args.sv_url else
               DatasetSpec(em_url=EM, seg_url=M783, voxel_nm=VOX, flip_seg_url=M630, flip_table=args.table))
    plain_ds = DatasetSpec(em_url=EM, seg_url=M783, voxel_nm=VOX)
    rule_pat = None
    if args.gate_cols:
        if args.sv_url:
            from ngllib.simulator.em import flip_sv_patterns
            rule_pat = flip_sv_patterns(args.table)
        else:
            from ngllib.simulator.em import load_flip_pairs
            rule_pat = {(new, out) for (old, new), out in load_flip_pairs(args.table).items()}
    local = threading.local()

    def tiles():
        if not hasattr(local, "t"):
            local.t = (EMTiles(Source(flip_ds)), EMTiles(Source(plain_ds)))
        return local.t

    def one(s) -> dict:
        rec = {"site_id": int(s.site_id)}
        try:
            em_e, em_f = tiles()
            pts = np.array(json.loads(s.points_nm), float).reshape(-1, 3)
            ctr = pts.mean(0)
            lo = (ctr[:2] / SEG_NM - [nx / 2, ny / 2]).astype(int)
            z0 = int(np.floor(pts[:, 2].min() / 40)) - args.z_pad
            z1 = int(np.ceil(pts[:, 2].max() / 40)) + args.z_pad + 1
            sl = np.s_[lo[0]:lo[0] + nx, lo[1]:lo[1] + ny, z0:z1]
            le = np.asarray(em_e._labels(0.0, sl)[0]).reshape(nx, ny, z1 - z0)
            lf = np.asarray(em_f._labels(0.0, sl)[0]).reshape(nx, ny, z1 - z0)
            diff = le != lf
            own = diff & (lf == s.atom_new) & (le == s.drawn_as)
            per = own.sum((0, 1))
            oper = (diff & ~own).sum((0, 1))
            shown = per[per > 0]
            dist = float("nan")
            if own.any():
                from scipy.spatial import cKDTree
                ix = np.argwhere(own)
                nm = np.column_stack([(lo[0] + ix[:, 0] + 0.5) * SEG_NM, (lo[1] + ix[:, 1] + 0.5) * SEG_NM,
                                      (z0 + ix[:, 2]) * 40.0])
                dist = float(cKDTree(nm).query(pts)[0].min())
                far = cKDTree(pts).query(nm)[0]
                best = ix[:, 2] == int(per.argmax())
                rec.update(own_in_eps_frac=float(np.mean(far <= args.eps_nm)),
                           own_far_p50_nm=float(np.median(far)), own_far_p90_nm=float(np.percentile(far, 90)),
                           own_far_max_nm=float(far.max()),
                           best_ctr_nm=float(cKDTree(pts).query(nm[best].mean(0))[0]))
            if rule_pat is not None:
                # gate: an edit-point voxel flips (fixed atom_new -> drawn_as), and
                # every changed pixel of the window is some rule's (fixed, drawn) pair
                v = np.floor(pts / [SEG_NM, SEG_NM, 40.0]).astype(int) - [lo[0], lo[1], z0]
                inside = np.all((v >= 0) & (v < [nx, ny, z1 - z0]), axis=1)
                # points outside the pane window (spread-out edits): the gate's own point query
                rec["targeted"] = bool(any(own[tuple(q)] for q in v[inside]) or any(
                    em_f.segment_at(p, 0.0) == s.atom_new and em_e.segment_at(p, 0.0) == s.drawn_as
                    for p in pts[~inside]))
                rec["diff_px"] = int(diff.sum())
                if diff.any():
                    pairs = np.unique(np.stack([lf[diff], le[diff]], 1), axis=0, return_counts=True)
                    ok = np.array([(int(a), int(b)) in rule_pat for a, b in pairs[0]])
                    rec["explained"] = float((pairs[1] * ok).sum() / pairs[1].sum())
                else:
                    rec["explained"] = float("nan")
            rec.update(own_px_max=int(per.max()), own_px_med=float(np.median(shown)) if len(shown) else 0.0,
                       own_sections=int(len(shown)), n_sections=int(len(per)), other_px_max=int(oper.max()), own_dist_nm=dist)
        except Exception as e:  # noqa: BLE001 — one unreadable window must not stop the rest
            rec["error"] = str(e)[:100]
        return rec

    print(f"[vis] {args.phase}: {len(sites)} sites ({args.which}); window {nx}x{ny} px @16nm (xs {args.xs}), "
          f"z pad {args.z_pad}", flush=True)
    # Checkpoints (preemptible partition): every 1000 sites to <out>.part_*.parquet;
    # a restart loads them and measures only the rest.
    import glob
    import os
    parts = sorted(glob.glob(f"{args.out}.part_*.parquet"))
    done = pd.concat([pd.read_parquet(f) for f in parts]) if parts else pd.DataFrame({"site_id": []})
    todo = sites[~sites["site_id"].isin(set(done["site_id"]))]
    print(f"[vis] resumed {len(done)} from {len(parts)} checkpoints; {len(todo)} to go", flush=True)
    rows, buf, n_part, t0 = [], [], len(parts), time.time()

    def flush(buf, n):
        tmp = f"{args.out}.part_{n:05d}.tmp"
        pd.DataFrame(buf).to_parquet(tmp, index=False)
        os.replace(tmp, f"{args.out}.part_{n:05d}.parquet")

    with ThreadPoolExecutor(args.workers) as ex:
        for i, r in enumerate(ex.map(one, list(todo.itertuples()))):
            rows.append(r); buf.append(r)
            if len(buf) >= 1000:
                flush(buf, n_part); n_part += 1; buf = []
            if (i + 1) % 2000 == 0:
                print(f"[vis] {i + 1}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    v = pd.concat([done, pd.DataFrame(rows)], ignore_index=True) if len(done) else pd.DataFrame(rows)
    if "error" not in v:
        v["error"] = None
    if rule_pat is not None:
        v["targeted"] = v["targeted"].fillna(False).astype(bool)
        v["passes"] = v["targeted"] & (v["explained"].fillna(1.0) >= 1.0) & v["error"].isna()
        print(f"GATE {args.phase}: sites {len(v)} | targeted {int(v['targeted'].sum())} | fully explained "
              f"{int((v['explained'] == 1.0).sum())} | errors {int(v['error'].notna().sum())} | "
              f"PASS {int(v['passes'].sum())}", flush=True)
    v.to_parquet(args.out, index=False)
    for f in glob.glob(f"{args.out}.part_*.parquet"):
        os.remove(f)
    good = v[v["error"].isna()]
    q = good["own_px_max"].quantile([.1, .25, .5, .75, .9]).round().astype(int).tolist()
    print(f"VIS {args.phase}: {len(good)}/{len(v)} measured; own_px_max p10/25/50/75/90 = {q}; "
          f">=49 {np.mean(good['own_px_max'] >= 49):.0%}  >=196 {np.mean(good['own_px_max'] >= 196):.0%}  "
          f"zero {np.mean(good['own_px_max'] == 0):.0%}", flush=True)
    if "own_in_eps_frac" in good:
        e = good.dropna(subset=["own_in_eps_frac"])
        print(f"EXTENT {args.phase} (eps {args.eps_nm:.0f} nm, n={len(e)}): own_in_eps_frac p10/25/50 = "
              f"{e['own_in_eps_frac'].quantile([.1, .25, .5]).round(2).tolist()}; all-in-eps "
              f"{np.mean(e['own_in_eps_frac'] >= 1):.0%}; best-section centroid within eps "
              f"{np.mean(e['best_ctr_nm'] <= args.eps_nm):.0%}; own_far_max p50/90 = "
              f"{e['own_far_max_nm'].quantile([.5, .9]).round().astype(int).tolist()} nm", flush=True)


if __name__ == "__main__":
    main()
