"""CPU gate for a local-flip bank phase: the label half of check_local_flips,
fast enough for every site (no rendering, no meshes).

Through the simulator's own label path (EMTiles with the phase table vs plain
m783), per site:
  targeted   some edit point reads the moved atom's fixed label (atom_new)
             and its error label (drawn_as) -- the declare target shows it;
  explained  share of the pixels that differ between the two states in a
             window around the site that the phase's own atom rules explain
             (1.0 = nothing else changed);
  diff_px    how many pixels differ (0: the seam is outside this section).
Writes <out> parquet; a site passes with targeted and explained == 1.0.

    PYTHONPATH=<ngllib>/src python scripts/gate_local_flips.py --table <phase>.npz \
        --sites <local_sites.parquet> --phase eval --out <gate.parquet>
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
from ngllib.simulator.em import EMTiles, Source, load_flip_pairs, load_flip_svs

EM = "precomputed://https://bossdb-open-data.s3.amazonaws.com/flywire/fafbv14"
M783, M630 = "precomputed://gs://flywire_v141_m783", "precomputed://gs://flywire_v141_m630"
VOX = (4.0, 4.0, 40.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--sites", required=True)
    ap.add_argument("--phase", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--half-um", type=float, default=3.0)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--sv-url", help="supervoxel-keyed table (scripts/build_sv_bank.py): the supervoxel layer")
    args = ap.parse_args()

    sites = pd.read_parquet(args.sites)
    sites = sites[sites[f"in_{args.phase}"].astype(bool)]
    if args.sv_url:
        _, new_, out_ = load_flip_svs(args.table)
        rule_pat = set(zip(np.asarray(new_).tolist(), np.asarray(out_).tolist()))
        flip_ds = DatasetSpec(em_url=EM, seg_url=M783, voxel_nm=VOX, flip_sv_url=args.sv_url, flip_table=args.table)
    else:
        pairs = load_flip_pairs(args.table)
        rule_pat = {(new, out) for (old, new), out in pairs.items()}
        flip_ds = DatasetSpec(em_url=EM, seg_url=M783, voxel_nm=VOX, flip_seg_url=M630, flip_table=args.table)
    plain_ds = DatasetSpec(em_url=EM, seg_url=M783, voxel_nm=VOX)
    local = threading.local()

    def tiles():
        if not hasattr(local, "t"):
            local.t = (EMTiles(Source(flip_ds)), EMTiles(Source(plain_ds)))
        return local.t

    def one(s) -> dict:
        rec = {"site_id": int(s.site_id), "targeted": False, "explained": float("nan"), "diff_px": 0}
        try:
            em_e, em_f = tiles()
            pts = np.array(json.loads(s.points_nm), float)
            rec["targeted"] = any(em_f.segment_at(p, 0.0) == s.atom_new and em_e.segment_at(p, 0.0) == s.drawn_as
                                  for p in pts)
            ctr = pts.mean(0); half = args.half_um * 1000
            lo = ((ctr[:2] - half) / 16).astype(int); n = int(2 * half / 16); z = int(round(np.median(pts[:, 2]) / 40))
            sl = np.s_[lo[0]:lo[0] + n, lo[1]:lo[1] + n, z:z + 1]
            le, _ = em_e._labels(0.0, sl)
            lf, _ = em_f._labels(0.0, sl)
            le, lf = np.asarray(le).reshape(-1), np.asarray(lf).reshape(-1)
            diff = le != lf
            rec["diff_px"] = int(diff.sum())
            if diff.any():
                rec["explained"] = float(np.mean([(a, b) in rule_pat
                                                  for a, b in zip(lf[diff].tolist(), le[diff].tolist())]))
        except Exception as e:  # noqa: BLE001 — unreadable window: the site fails the gate
            rec["error"] = str(e)[:100]
        return rec

    rows, t0 = [], time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        for i, r in enumerate(ex.map(one, list(sites.itertuples()))):
            rows.append(r)
            if (i + 1) % 2000 == 0:
                print(f"[gate] {i + 1}/{len(sites)} ({time.time() - t0:.0f}s)", flush=True)
    g = pd.DataFrame(rows)
    if "error" not in g:
        g["error"] = None
    g["passes"] = g["targeted"] & (g["explained"].fillna(1.0) >= 1.0) & g["error"].isna()
    g.to_parquet(args.out, index=False)
    print(f"GATE {args.phase}: sites {len(g)} | targeted {int(g['targeted'].sum())} | windows with change "
          f"{int((g['diff_px'] > 0).sum())} | fully explained {int((g['explained'] == 1.0).sum())} | "
          f"errors {int(g['error'].notna().sum())} | PASS {int(g['passes'].sum())}", flush=True)


if __name__ == "__main__":
    main()
