"""Can a frozen dataset's supervoxel-to-segment mapping be read from its
static segmentation export instead of asked of the graph server?

For views around the dataset's start, cuts the same box from the graphene
(supervoxel) volume and from the static (root id) volume at every resolution
level both have, takes each supervoxel's majority root in the static cutout,
and compares with the graph server's answer. Prints, per level, how many
supervoxels agree and how the two lookups compare in time.

    PYTHONPATH=src python scripts/check_static_roots.py --dataset public
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np


def majority_roots(sv: np.ndarray, root: np.ndarray):
    """(supervoxels, their most frequent root, the share of their voxels with it)."""
    pairs, counts = np.unique(np.stack([sv.ravel(), root.ravel()]), axis=1, return_counts=True)
    order = np.lexsort((-counts, pairs[0]))
    svs, first = np.unique(pairs[0][order], return_index=True)
    total = np.bincount(np.searchsorted(svs, pairs[0]), weights=counts)
    return svs, pairs[1][order][first], counts[order][first] / total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="public")
    ap.add_argument("--views", type=int, default=6)
    ap.add_argument("--size", type=int, default=512, help="cutout edge in voxels of the level")
    args = ap.parse_args()

    from cloudvolume import CloudVolume

    from ngllib.proofread.app.slices import read_scales
    from ngllib.proofread.app.viewer import DATASETS, make_edits

    spec = DATASETS[args.dataset]
    static_url = spec["mesh"]
    g_scales, s_scales = read_scales(spec["seg"], "segmentation"), read_scales(static_url, "segmentation")
    print("graphene levels:", [sc.resolution for sc in g_scales])
    print("static levels:  ", [sc.resolution for sc in s_scales])
    edits = make_edits(spec, "local")
    rng = np.random.default_rng(0)
    start = np.asarray(spec["start"]["position"]) * np.asarray(spec["voxel_nm"])       # nm
    out = []
    for gi, gs in enumerate(g_scales):
        si = next((i for i, sc in enumerate(s_scales) if sc.resolution == gs.resolution), None)
        if si is None:
            print(f"level {gi} {gs.resolution}: no static level at this resolution")
            continue
        gv = CloudVolume(spec["seg"], mip=gi, use_https=True, progress=False, fill_missing=True,
                         bounded=False, agglomerate=False)
        sv_vol = CloudVolume(static_url, mip=si, use_https=True, progress=False, fill_missing=True, bounded=False)
        agree = total = weak = 0
        t_static = t_graph = 0.0
        for _ in range(args.views):
            c = (start + rng.integers(-20000, 20001, 3) * np.asarray([4, 4, 1.0])) / np.asarray(gs.resolution)
            lo = (c - [args.size / 2, args.size / 2, 0]).astype(int)
            box = np.s_[lo[0]:lo[0] + args.size, lo[1]:lo[1] + args.size, lo[2]:lo[2] + 1]
            sv = np.asarray(gv[box])[..., 0]
            t0 = time.monotonic()
            root = np.asarray(sv_vol[box])[..., 0]
            t_static += time.monotonic() - t0
            svs, maj, share = majority_roots(sv.astype(np.uint64), root.astype(np.uint64))
            keep = svs != 0
            svs, maj, share = svs[keep], maj[keep], share[keep]
            t0 = time.monotonic()
            truth = edits.graph.roots(svs)
            t_graph += time.monotonic() - t0
            agree += int((maj == truth).sum())
            weak += int(((maj != truth) & (share >= 0.9)).sum())      # wrong AND confident: would be trusted
            total += svs.size
        row = {"level": gi, "resolution": gs.resolution, "supervoxels": total,
               "agree": round(agree / max(1, total), 5), "confidently_wrong": weak,
               "static_s_per_view": round(t_static / args.views, 3), "graph_s_per_view": round(t_graph / args.views, 3)}
        out.append(row)
        print("RESULT " + json.dumps(row))
    print("SUMMARY " + json.dumps({"levels": len(out), "min_agree": min((r["agree"] for r in out), default=None),
                                   "confidently_wrong": sum(r["confidently_wrong"] for r in out)}))


if __name__ == "__main__":
    main()
