"""HTTP client for a PyChunkedGraph server: the live segmentation graph.

Reads are always allowed. Writes (merge, split, undo, redo) are refused unless
the client was built with `allow_writes=True`, so nothing in a training run can
edit a shared dataset by accident. Request and response shapes are the ones
FlyWire's viewer sends (recorded against the Sandbox, 2026-11-30).
"""

from __future__ import annotations

import json
import time
import urllib.parse
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

# (supervoxel id, position in nm): what an edit click carries.
Point = tuple[int, tuple[float, float, float]]


class EditError(Exception):
    """An edit the graph refused, with a message suitable for a status line."""


@dataclass(frozen=True)
class EditResult:
    kind: str                      # "merge" | "split" | "undo" | "redo"
    removed: tuple[int, ...]       # roots that no longer exist
    added: tuple[int, ...]         # roots that replace them
    operation_id: int | None
    seconds: float


def api_url_from_source(source: str) -> str:
    """`graphene://[middleauth+]https://host/segmentation/{1.0|table}/<t>` ->
    `https://host/segmentation/api/v1/table/<t>`."""
    url = source.removeprefix("graphene://").replace("middleauth+", "")
    parsed = urllib.parse.urlparse(url)
    parts = parsed.path.strip("/").split("/")
    if len(parts) == 3 and parts[0] == "segmentation" and parts[1] in ("1.0", "table"):
        return f"{parsed.scheme}://{parsed.netloc}/segmentation/api/v1/table/{parts[2]}"
    raise ValueError(f"not a graphene segmentation source: {source!r}")


def bounds_param(bounds) -> str:
    """(3, 2) base-voxel box -> the server's `x0-x1_y0-y1_z0-z1`."""
    b = np.asarray(bounds, dtype=np.int64)
    return "_".join(f"{b[i, 0]}-{b[i, 1]}" for i in range(3))


def _ids(values) -> np.ndarray:
    return np.asarray([int(v) for v in values], dtype=np.uint64)


def _point(p: Point) -> list:
    sv, pos = p
    return [str(int(sv))] + [float(v) for v in pos]


class ChunkedGraph:
    ROOTS_BATCH = 100_000

    def __init__(self, api_url: str, token: str | None = None, *, allow_writes: bool = False,
                 timeout: float = 120.0, session: Any = None):
        if session is None:
            import requests

            session = requests.Session()
        if token:
            session.headers["Authorization"] = f"Bearer {token}"
        self.api_url = api_url.rstrip("/")
        self.allow_writes = allow_writes
        self.timeout = timeout
        self._http = session

    @classmethod
    def from_source(cls, source: str, token: str | None = None, **kw) -> "ChunkedGraph":
        if token is None:
            from ..auth import read_cave_token

            token = read_cave_token()
        return cls(api_url_from_source(source), token, **kw)

    # ------------------------------------------------------------------ reads

    def _get(self, path: str, **params) -> Any:
        r = self._http.get(f"{self.api_url}/{path}", params={"int64_as_str": 1, **params},
                           timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def roots(self, svids, *, timestamp: float | None = None,
              stop_layer: int | None = None) -> np.ndarray:
        """Root (or the `stop_layer` ancestor) of each supervoxel, at `timestamp`."""
        svids = np.asarray(svids, dtype=np.uint64)
        params: dict[str, Any] = {}
        if timestamp is not None:
            params["timestamp"] = float(timestamp)
        if stop_layer is not None:
            params["stop_layer"] = int(stop_layer)
        out = np.zeros(svids.size, dtype=np.uint64)
        for i in range(0, svids.size, self.ROOTS_BATCH):
            chunk = svids[i:i + self.ROOTS_BATCH]
            r = self._http.post(f"{self.api_url}/roots_binary", params=params,
                                data=chunk.tobytes(), timeout=self.timeout)
            r.raise_for_status()
            out[i:i + chunk.size] = np.frombuffer(r.content, dtype=np.uint64)
        return out

    def leaves(self, node_id: int, bounds=None) -> np.ndarray:
        params = {"bounds": bounds_param(bounds)} if bounds is not None else {}
        return _ids(self._get(f"node/{int(node_id)}/leaves", **params)["leaf_ids"])

    def l2_edges(self, root_id: int) -> np.ndarray:
        """(n, 2) level-2 adjacency of a root."""
        e = self._get(f"node/{int(root_id)}/lvl2_graph")["edge_graph"]
        return _ids(np.ravel(e)).reshape(-1, 2)

    def atomic_edges(self, root_id: int, bounds) -> np.ndarray:
        """(n, 2) supervoxel adjacency of a root inside a base-voxel box."""
        return self.subgraph(root_id, bounds)[0]

    def subgraph(self, root_id: int, bounds) -> tuple[np.ndarray, np.ndarray | None]:
        """((n, 2) supervoxel edges, their affinities or None) inside a box.

        Servers differ: flywire_public answers {"atomic_edges"} with no
        affinities; the FlyWire Sandbox (a newer PyChunkedGraph) answers
        {"nodes", "affinities", "areas"}, "nodes" being the edge list."""
        j = self._get(f"node/{int(root_id)}/subgraph", bounds=bounds_param(bounds))
        e = j["atomic_edges"] if "atomic_edges" in j else j["nodes"]
        edges = _ids(np.ravel(e)).reshape(-1, 2)
        aff = j.get("affinities")
        aff = np.asarray(aff, dtype=np.float64) if aff is not None and len(aff) == len(edges) else None
        return edges, aff

    def split_preview(self, sources: Sequence[Point], sinks: Sequence[Point]):
        """(supervoxel components [source, sink, ...], illegal) without editing.
        Non-mutating, but public tables still refuse it (401)."""
        body = {"sources": [_point(p) for p in sources], "sinks": [_point(p) for p in sinks]}
        j = self._post("graph/split_preview", body)
        return [_ids(c) for c in j["supervoxel_connected_components"]], bool(j["illegal_split"])

    # ------------------------------------------------------------------ writes

    def _post(self, path: str, body: Any) -> dict:
        r = self._http.post(f"{self.api_url}/{path}", params={"int64_as_str": 1},
                            data=json.dumps(body), headers={"Content-Type": "application/json"},
                            timeout=self.timeout)
        if r.status_code >= 400:
            try:
                msg = r.json().get("message", r.text)
            except Exception:  # noqa: BLE001 - non-JSON error body
                msg = r.text
            raise EditError(str(msg)[:300])
        return r.json()

    def _write(self, path: str, body: Any) -> tuple[dict, float]:
        if not self.allow_writes:
            raise EditError("writes are disabled for this graph (allow_writes=False)")
        t0 = time.monotonic()
        j = self._post(path, body)
        return j, time.monotonic() - t0

    def merge(self, a: Point, b: Point, removed: Sequence[int] = ()) -> EditResult:
        """`removed`: the two roots being merged, for the result (the server
        reports only the new one)."""
        j, dt = self._write("merge", [_point(a), _point(b)])
        return EditResult("merge", tuple(int(r) for r in removed),
                          tuple(int(r) for r in j["new_root_ids"]),
                          int(j["operation_id"]) if j.get("operation_id") else None, dt)

    def split(self, sources: Sequence[Point], sinks: Sequence[Point],
              removed: Sequence[int] = ()) -> EditResult:
        body = {"sources": [_point(p) for p in sources], "sinks": [_point(p) for p in sinks]}
        j, dt = self._write("split", body)
        return EditResult("split", tuple(int(r) for r in removed),
                          tuple(int(r) for r in j["new_root_ids"]),
                          int(j["operation_id"]) if j.get("operation_id") else None, dt)

    def undo(self, operation_id: int) -> EditResult:
        j, dt = self._write("undo", {"operation_id": int(operation_id)})
        return EditResult("undo", tuple(int(r) for r in j.get("removed_root_ids", ()) or ()),
                          tuple(int(r) for r in j.get("new_root_ids", ())),
                          int(j["operation_id"]) if j.get("operation_id") else None, dt)

    def redo(self, operation_id: int) -> EditResult:
        j, dt = self._write("redo", {"operation_id": int(operation_id)})
        return EditResult("redo", tuple(int(r) for r in j.get("removed_root_ids", ()) or ()),
                          tuple(int(r) for r in j.get("new_root_ids", ())),
                          int(j["operation_id"]) if j.get("operation_id") else None, dt)
