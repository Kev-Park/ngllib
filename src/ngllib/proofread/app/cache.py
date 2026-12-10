"""An optional on-disk cache of what the viewer downloads.

Off unless NGL_APP_CACHE_DIR names a directory. With it, section tiles, the
supervoxel-to-segment mapping of a frozen graph and segment meshes are written
once and read back locally, by every viewer process that shares the
directory. Everything stored is immutable at its key (supervoxels and root
ids never change), so entries are never invalidated; nothing bounds the size
of the directory.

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
    from ...simulator.em import worker_mesh

    p = path("meshes", source.dataset.mesh_url or source.dataset.seg_url, f"{int(mesh_id) % 1000:03d}", f"{mesh_id}_{lod}")
    got = load(p)
    if got is not None:
        return got["v"], got["vn"], got["f"], bool(got["full"])
    v, vn, f, full = worker_mesh(source, mesh_id, lod)
    save(p, v=v, vn=vn, f=f, full=np.asarray(full))
    return v, vn, f, full
