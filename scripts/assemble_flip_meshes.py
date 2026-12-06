"""Assemble prebuilt meshes for segments a flip table redraws (offline).

A local-flip table (ngllib-agent scripts/build_local_bank.py) lists, per drawn
segment whose geometry changes, a static base mesh (`mesh_base`, 0 = none) and
level-2 nodes to ADD (an atom drawn as part of it) or SUBTRACT (an atom drawn
elsewhere). Assembling that at runtime means fetching thousands of fragments
per big neuron; here it is done once:

    mesh = static base (lod --lod)
           - faces lying on the subtracted nodes' fragments (subtract_near)
           + the added nodes' fragments

and written as <out>/<segment id>.npz (vertices, normals, faces) for
DatasetSpec.flip_mesh_dir. Resumable: existing files are skipped.

    PYTHONPATH=<ngllib>/src python scripts/assemble_flip_meshes.py --table <phase>.npz --out <dir>
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ngllib.dataset import DatasetSpec
from ngllib.simulator.em import FragmentStore, MeshStore, Source, _normals_and_faces, subtract_near

EM = "precomputed://https://bossdb-open-data.s3.amazonaws.com/flywire/fafbv14"
M783 = "precomputed://gs://flywire_v141_m783"
GRAPHENE = "graphene://https://prod.flywire-daf.com/segmentation/1.0/flywire_public"

_STORES: dict = {}


def _stores():
    if not _STORES:
        src = Source(DatasetSpec(em_url=EM, seg_url=M783, voxel_nm=(4.0, 4.0, 40.0), mesh_fallback_url=GRAPHENE))
        _STORES["mesh"] = MeshStore(src)
        _STORES["frag"] = FragmentStore(src)
    return _STORES["mesh"], _STORES["frag"]


def build(task) -> tuple[str, str]:
    label, base, add, sub, out, lod, radius = task
    path = os.path.join(out, f"{label}.npz")
    if os.path.exists(path):
        return label, "exists"
    try:
        meshes, frags = _stores()
        parts = []
        if base:
            v, f = meshes.get(str(base), lod)
            if len(sub):
                sv, _ = frags.get(sub)
                v, f = subtract_near(v, f, sv, radius)
            parts.append((v, f))
        if len(add):
            parts.append(frags.get(add))
        parts = [(v, f) for v, f in parts if len(f)]
        if not parts:
            return label, "empty"
        offs = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
        v = np.concatenate([p[0] for p in parts]).astype("f4")
        f = np.concatenate([p[1] + o for p, o in zip(parts, offs)]).astype("i4")
        n, f = _normals_and_faces(v, f)
        tmp = path + ".tmp.npz"
        np.savez(tmp, vertices=v, normals=n, faces=f)
        os.replace(tmp, path)
        return label, f"ok {len(v)}v"
    except Exception as e:  # noqa: BLE001 — one label failing must not stop the rest
        return label, f"error {str(e)[:80]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lod", type=int, default=1, help="static base level (0 = finest)")
    ap.add_argument("--sub-radius-nm", type=float, default=150.0)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    z = np.load(args.table)
    labels, bases = z["mesh_label"], z["mesh_base"]
    ao, al, so, sl = z["add_offsets"], z["add_l2"], z["sub_offsets"], z["sub_l2"]
    tasks = [(str(int(labels[i])), int(bases[i]), [int(x) for x in al[ao[i]:ao[i + 1]]],
              [int(x) for x in sl[so[i]:so[i + 1]]], args.out, args.lod, args.sub_radius_nm)
             for i in range(len(labels))]
    print(f"[assemble] {len(tasks)} segments -> {args.out}", flush=True)
    t0, counts = time.time(), {}
    with ProcessPoolExecutor(args.workers) as ex:
        for i, (label, status) in enumerate(ex.map(build, tasks, chunksize=4)):
            key = status.split()[0]
            counts[key] = counts.get(key, 0) + 1
            if key == "error" and counts[key] <= 5:
                print(f"[assemble] {label}: {status}", flush=True)
            if (i + 1) % 500 == 0:
                print(f"[assemble] {i + 1}/{len(tasks)} {counts} ({time.time() - t0:.0f}s)", flush=True)
    print(f"ASSEMBLE_DONE {counts} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
