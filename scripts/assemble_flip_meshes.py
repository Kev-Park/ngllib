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

Subtracting near the coarse base erases a SMALL base entirely when the atom
is most of it (a 1-4 um object, 150 nm radius): ~16% of a local bank's
labels. Those are rebuilt (--l2-datastack) from the base's own level-2 fragments
minus the subtracted ones (CAVE get_leaves; root ids are immutable). A base
whose every level-2 node is subtracted is redrawn entirely elsewhere: it gets
an EMPTY mesh file, so the renderer draws nothing rather than falling back to
its static (pre-flip) mesh.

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
    label, base, add, sub, out, lod, radius, *rest = task
    gone = bool(rest and rest[0])     # l2 pass: nothing of the base survives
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
            if gone:
                z3 = np.zeros((0, 3))
                np.savez(path + ".tmp.npz", vertices=z3.astype("f4"), normals=z3.astype("f4"), faces=z3.astype("i4"))
                os.replace(path + ".tmp.npz", path)
                return label, "gone"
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
    ap.add_argument("--shard", help="k/n: every n-th segment from k (same --out; files are per segment)")
    ap.add_argument("--l2-datastack", default="flywire_fafb_public",
                    help="CAVE datastack to rebuild bases the subtraction emptied from their level-2 fragments "
                         "('' = leave them empty)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    z = np.load(args.table)
    labels, bases = z["mesh_label"], z["mesh_base"]
    ao, al, so, sl = z["add_offsets"], z["add_l2"], z["sub_offsets"], z["sub_l2"]
    tasks = [(str(int(labels[i])), int(bases[i]), [int(x) for x in al[ao[i]:ao[i + 1]]],
              [int(x) for x in sl[so[i]:so[i + 1]]], args.out, args.lod, args.sub_radius_nm)
             for i in range(len(labels))]
    if args.shard:
        k, n = (int(x) for x in args.shard.split("/"))
        tasks = tasks[k::n]
    print(f"[assemble] {len(tasks)} segments -> {args.out}", flush=True)
    empty = run(tasks, args.workers, "ASSEMBLE_DONE")
    if args.l2_datastack:
        redo = [t for t in tasks if t[0] in empty and t[1] and len(t[3])]
        print(f"[assemble] {len(redo)} emptied bases -> level-2 fragments", flush=True)
        if redo:
            run(l2_tasks(redo, args.l2_datastack), args.workers, "ASSEMBLE_L2_DONE")


def run(tasks, workers, tag) -> set[str]:
    t0, counts, empty = time.time(), {}, set()
    with ProcessPoolExecutor(workers) as ex:
        for i, (label, status) in enumerate(ex.map(build, tasks, chunksize=4)):
            key = status.split()[0]
            counts[key] = counts.get(key, 0) + 1
            if key == "empty":
                empty.add(label)
            if key == "error" and counts[key] <= 5:
                print(f"[assemble] {label}: {status}", flush=True)
            if (i + 1) % 500 == 0:
                print(f"[assemble] {i + 1}/{len(tasks)} {counts} ({time.time() - t0:.0f}s)", flush=True)
    print(f"{tag} {counts} ({time.time() - t0:.0f}s)", flush=True)
    return empty


def l2_tasks(tasks, datastack, batch: int = 50) -> list:
    """(label, base, add, sub, ...) -> (label, 0, base's level-2 nodes - sub, [], ...)."""
    from caveclient import CAVEclient
    cg = CAVEclient(datastack).chunkedgraph
    out = []
    for i in range(0, len(tasks), batch):
        chunk = tasks[i:i + batch]
        for attempt in range(5):
            try:
                got = cg.get_leaves_many(np.array([t[1] for t in chunk], np.uint64), stop_layer=2)
                leaves = {int(k): v for k, v in got.items()}
                break
            except Exception:  # noqa: BLE001 — transient CAVE errors: back off and retry
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        for t in chunk:
            sub = set(t[3])
            got_l2 = leaves.get(t[1], [])
            rest = [int(x) for x in got_l2 if int(x) not in sub]
            # all of it subtracted (and known: leaves found) -> written as empty
            out.append((t[0], 0, rest + list(t[2]), [], *t[4:7], bool(len(got_l2)) and not rest and not t[2]))
    return out


if __name__ == "__main__":
    main()
