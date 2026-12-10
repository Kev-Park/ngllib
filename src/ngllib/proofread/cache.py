"""An optional on-disk cache of what proofreading downloads.

Off unless NGL_APP_CACHE_DIR names a directory. With it, section tiles,
segment meshes (and the level-2 fragments split pieces are drawn from) and
the chunked graph's immutable reads (`cached_graph`) are written once and
read back locally, by every process that shares the directory. Everything
stored is immutable at its key (supervoxels and root ids never change), so
entries are never invalidated; nothing bounds the size of the directory.

For agents this is what makes a revisited location cost no request: training
resets to a finite set of places many times over, from many processes. It
also spares the data servers that load.

Files are written whole and renamed into place, so a reader never sees a
partial one and concurrent writers of the same key are harmless. Imported by
the fetch workers: keep the top level light.
"""

from __future__ import annotations

import hashlib
import os
import uuid

import numpy as np


def root() -> str | None:
    return os.environ.get("NGL_APP_CACHE_DIR") or None


def path(kind: str, source: str, *parts) -> str | None:
    """Where an entry lives, or None when the cache is off."""
    base = root()
    if base is None:
        return None
    return os.path.join(base, kind, hashlib.sha1(source.encode()).hexdigest()[:12],
                        *(str(p) for p in parts)) + ".npz"


def load(p: str | None) -> dict | None:
    if p is None:
        return None
    try:
        with np.load(p, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    except (OSError, ValueError, EOFError):     # missing, or unreadable: fetch it again
        return None


def save(p: str | None, compressed: bool = False, **arrays) -> None:
    if p is None:
        return
    tmp = f"{p}.{uuid.uuid4().hex}.tmp"
    try:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(tmp, "wb") as f:
            (np.savez_compressed if compressed else np.savez)(f, **arrays)
        os.replace(tmp, p)
    except OSError:                              # a full or read-only disk must not break a fetch
        try:
            os.remove(tmp)
        except OSError:
            pass


def cached_mesh(source, mesh_id: str, lod: int):
    """`worker_mesh` through the cache (runs in a mesh worker)."""
    from ..simulator.em import worker_mesh

    p = path("meshes", source.dataset.mesh_url or source.dataset.seg_url, f"{int(mesh_id) % 1000:03d}", f"{mesh_id}_{lod}")
    got = load(p)
    if got is not None:
        return got["v"], got["vn"], got["f"], bool(got["full"])
    v, vn, f, full = worker_mesh(source, mesh_id, lod)
    save(p, v=v, vn=vn, f=f, full=np.asarray(full))
    return v, vn, f, full


def cached_mesh_parts(source, root_ids, l2_ids, lod: int, bundles=()):
    """`worker_mesh_parts` through the cache (runs in a mesh worker).

    A split piece is drawn from the fragments of its level-2 nodes, which no
    two splits share as a set. So fragments are kept per BASE ROOT: `bundles`
    lists (root, every level-2 node of it), and the first piece of a root
    fetches and stores them all -- its other piece, and every later split of
    that root by any process, then reads one file."""
    from ..simulator import em

    if root() is None or not bundles:
        return em.worker_mesh_parts(source, root_ids, l2_ids, lod)
    parts = [cached_mesh(source, str(r), lod)[:3] for r in root_ids]
    want = {int(i) for i in l2_ids}
    for base, all_l2 in bundles:
        b = _fragment_bundle(source, int(base), all_l2)
        pick = [k for k, i in enumerate(b["ids"].tolist()) if i in want]
        want.difference_update(int(i) for i in all_l2)     # the rest of a listed root has no fragment
        for k in pick:
            v0, v1, f0, f1 = b["voff"][k], b["voff"][k + 1], b["foff"][k], b["foff"][k + 1]
            parts.append((b["v"][v0:v1], b["vn"][v0:v1], b["f"][f0:f1]))
    if want:                                  # nodes of no listed root
        store = _fragment_store(source)
        v, f = store.get(sorted(want))
        if len(f):
            parts.append((v, *em._normals_and_faces(v, f)))
    if not parts:
        raise ValueError("segment has no mesh parts")
    offsets = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
    return (np.concatenate([p[0] for p in parts]),
            np.concatenate([p[1] for p in parts]),
            np.concatenate([p[2] + o for p, o in zip(parts, offsets)]).astype("i4"))


def _fragment_store(source):
    from ..simulator import em

    store = em._WORKER_FRAGMENTS.get(source)
    if store is None:
        store = em._WORKER_FRAGMENTS[source] = em.FragmentStore(source)
    return store


def _fragment_bundle(source, base: int, all_l2) -> dict:
    """Every level-2 fragment of a base root: ids, vertices, normals, faces
    (indexing their own fragment's vertices) and the per-fragment offsets."""
    from ..simulator import em

    p = path("fragments", source.dataset.seg_url, f"{base % 1000:03d}", base)
    got = load(p)
    if got is not None:
        return got
    each = _fragment_store(source).get_each(all_l2)
    ids = np.asarray(list(each), dtype=np.uint64)
    vs = [v for v, _ in each.values()]
    fs = [f for _, f in each.values()]
    out = {"ids": ids,
           "voff": np.cumsum([0] + [len(v) for v in vs]).astype(np.int64),
           "foff": np.cumsum([0] + [len(f) for f in fs]).astype(np.int64),
           "v": np.concatenate(vs) if vs else np.zeros((0, 3), "f4"),
           "vn": np.concatenate([em._normals_and_faces(v, f)[0] for v, f in each.values()]) if vs else np.zeros((0, 3), "f4"),
           "f": np.concatenate(fs) if fs else np.zeros((0, 3), "i4")}
    save(p, **out)
    return out
