"""Live validation of proofreading behaviour (GPU node). Prints PASS/FAIL per check.

Public data (flywire_public, sandboxed LocalEdits, nothing written):
  multicut split of a real neuron -- partition, separation, exact undo/redo;
  find path along a real multi-node route; edits while viewing a past time;
  the recorder.
FlyWire Sandbox (`--sandbox`; WRITES to FlyWire's practice dataset, every edit
undone at the end): split_preview; local cut (server partition) against the
server's real split of the same points; agreement of the unweighted cut;
RemoteEdits merge / undo / redo.

    PYTHONPATH=<ngllib>/src python scripts/validate_proofreading.py [--sandbox] --out v.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import tempfile
import time

import numpy as np

from ngllib.dataset import DatasetSpec
from ngllib.proofread import ChunkedGraph, ChunkGeometry, EditError, LocalEdits, RemoteEdits
from ngllib.proofread.env import ProofreadingEnvironment
from ngllib.recording import RecordingWrapper
from ngllib.simulator import SimulatorRenderer

PUB = "graphene://middleauth+https://prodv1.flywire-daf.com/segmentation/1.0/flywire_public"
SANDBOX = "graphene://https://minnie.microns-daf.com/segmentation/table/fly_training_v2_x1"
EM = "precomputed://https://bossdb-open-data.s3.amazonaws.com/flywire/fafbv14"
START = {"position": [174232.0, 68224.0, 3870.0], "crossSectionScale": 2.0,
         "projectionOrientation": [-0.3, 0.2, 0.0, 0.93], "projectionScale": 20000.0,
         "segments": ["720575940629945091"]}
PAST = 1.62e9
RESULTS: list[dict] = []


def check(name: str, ok: bool, **detail) -> bool:
    RESULTS.append({"check": name, "ok": bool(ok), **detail})
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {json.dumps(detail, default=str)[:400]}", flush=True)
    return ok


def cv_for(src):
    from cloudvolume import CloudVolume

    return CloudVolume(src.replace("middleauth+", ""), use_https=True, progress=False)


def grid_picks(renderer, step=55):
    by_root: dict[int, list] = {}
    for y in range(80, 861, step):
        for x in range(60, 861, step):
            p = renderer.pick(float(x), float(y))
            if p is not None:
                by_root.setdefault(p.root, []).append(((x, y), p))
    return by_root


def farthest(pts):
    return max(itertools.combinations(pts, 2),
               key=lambda ab: np.hypot(ab[0][0][0] - ab[1][0][0], ab[0][0][1] - ab[1][0][1]))


def public(args):
    geom = ChunkGeometry.from_cloudvolume(cv_for(PUB))
    edits = LocalEdits(ChunkedGraph.from_source(PUB), geom)
    ds = DatasetSpec(em_url=EM, seg_url=PUB, voxel_nm=(4.0, 4.0, 40.0),
                     mesh_url="precomputed://gs://flywire_v141_m783")
    renderer = SimulatorRenderer(dataset=ds, edits=edits, left_pane=True, right_pane=True)
    rec_path = os.path.join(tempfile.mkdtemp(), "rec.jsonl")
    env = RecordingWrapper(ProofreadingEnvironment(backend=renderer, orientation="euler"), rec_path)
    zero = {k: v.sample() * 0 for k, v in env.action_space.spaces.items()}

    def act(kind, xy=(0.0, 0.0)):
        _, _, _, _, info = env.step({**zero, "action_type": kind, "mouse_xy": np.asarray(xy, np.float32)})
        return info

    env.reset(options={"state": START})
    picks = grid_picks(renderer, step=40)
    s0 = max(picks, key=lambda r: len(picks[r]))             # the largest neuron in view
    mine = picks[s0]
    if str(s0) not in renderer.state["segments"]:
        act(2, mine[0][0])                                   # select it, as a proofreader would
    check("public: a neuron with enough points in view", len(mine) >= 4
          and str(s0) in renderer.state["segments"], root=s0, n=len(mine))
    view = renderer.view_supervoxels()
    before = edits.resolve(view)

    # ---- multicut: 2 red + 2 blue at the neuron's extremes
    if len(mine) >= 4:
        a, b = farthest(mine)
        near = lambda q: min((m for m in mine if m is not q),                       # noqa: E731
                             key=lambda m: np.hypot(m[0][0] - q[0][0], m[0][1] - q[0][1]))
        red, blue = [a, near(a)], [b, near(b)]
        for q in red:
            act(6, q[0])
        act(7)
        for q in blue:
            act(6, q[0])
        t0 = time.monotonic()
        info = act(8)
        ev = info["proofread_event"]
        edit = ev["edit"]
        check("public: multicut performed", edit is not None and edit["kind"] == "split",
              message=ev["message"], seconds=round(time.monotonic() - t0, 2),
              pieces=None if edit is None else len(edit["added"]))
        if edit is not None:
            after = edits.resolve(view)
            rs = {int(edits.resolve([q[1].sv])[0]) for q in red}
            bs = {int(edits.resolve([q[1].sv])[0]) for q in blue}
            check("public: red points share a piece, blue another, apart",
                  len(rs) == 1 and len(bs) == 1 and rs != bs, red=sorted(rs), blue=sorted(bs))
            added = set(edit["added"])
            was = before == np.uint64(s0)
            check("public: the neuron's supervoxels all land in the new pieces",
                  bool(np.isin(after[was], np.fromiter(added, np.uint64)).all()), n=int(was.sum()))
            check("public: every other supervoxel unchanged", bool((after[~was] == before[~was]).all()),
                  n=int((~was).sum()))
            l2 = [set(edits.mesh_parts(p)["l2"]) for p in added]
            check("public: pieces' mesh fragments are disjoint",
                  all(x.isdisjoint(y) for x, y in itertools.combinations(l2, 2)),
                  sizes=[len(x) for x in l2])
            act(10)
            check("public: undo restores the exact mapping", bool((edits.resolve(view) == before).all()))
            act(11)
            check("public: redo restores the exact split", bool((edits.resolve(view) == after).all()))
            act(10)

    # ---- find path along a real route: zoom the 2D pane out to ~25 um so
    # the clicks span several graph chunks (~4 um each); at the default zoom
    # every point of the neuron fell in one level-2 node.
    env.step({**zero, "action_type": 3, "mouse_xy": np.zeros(2, np.float32),
              "delta_xs_scale": np.asarray([12.0], np.float32)})
    for _ in range(40):
        if renderer._tiles.get("ids") is not None and renderer._tile_key == renderer._tile_state_key():
            break
        act(3)
        time.sleep(0.1)
    wide = grid_picks(renderer, step=40).get(s0, [])
    if len(wide) >= 2:
        mine = wide
    if len(mine) >= 2:
        l2 = edits._l2_of([q[1].sv for q in mine])
        pairs = [(i, j) for i, j in itertools.combinations(range(len(mine)), 2) if l2[i] != l2[j]]
        i, j = max(pairs, key=lambda ij: np.hypot(mine[ij[0]][0][0] - mine[ij[1]][0][0],
                                                   mine[ij[0]][0][1] - mine[ij[1]][0][1])) if pairs else (0, 1)
        a, b = mine[i], mine[j]
        la, lb = int(l2[i]), int(l2[j])
        act(12, a[0])
        act(12, b[0])
        info = act(13)
        path = np.asarray(info["proofread"]["path"]["nm"] or [], dtype=float)
        mids = path[1:-1]
        size_nm = np.asarray(geom.chunk_size) * np.asarray(geom.resolution_nm)
        steps = np.abs(np.diff(mids, axis=0)) if len(mids) > 1 else np.zeros((0, 3))
        adjacent = bool((steps <= size_nm * 1.001).all())
        check("public: find path follows adjacent chunks between the clicks",
              len(path) >= 2 and adjacent and la != lb and len(path) > 2
              and np.allclose(path[0], a[1].position_nm) and np.allclose(path[-1], b[1].position_nm),
              points=len(path), same_l2=la == lb, message=info["proofread_event"]["message"])
        act(14)

    # ---- edits while viewing the past
    env.reset(options={"state": START, "timestamp": PAST})
    past = grid_picks(renderer, step=110)
    roots = list(past)
    if len(roots) >= 2:
        (xa, pa), (xb, pb) = past[roots[0]][0], past[roots[1]][0]
        act(4)
        act(0, xa)
        info = act(0, xb)
        edit = info["proofread_event"]["edit"]
        merged = edits.resolve([pa.sv, pb.sv])
        check("past: sandboxed merge applies at the past time",
              edit is not None and merged[0] == merged[1] == edit["added"][0],
              message=info["proofread_event"]["message"], timestamp=edits.timestamp)
        act(10)
        check("past: undo restores", edits.resolve([pa.sv, pb.sv]).tolist() == [pa.root, pb.root])
        act(4)
    else:
        check("past: two segments under the grid", False, n=len(roots))

    # ---- recorder
    env.close()
    recs = [json.loads(l) for l in open(rec_path)]
    edits_rec = [r for r in recs if r["kind"] == "step"
                 and (r["info"].get("proofread_event") or {}).get("edit")]
    check("recorder: every step and every edit recorded",
          len([r for r in recs if r["kind"] == "reset"]) == 2 and len(edits_rec) >= 4
          and all("json_state" in r["info"] for r in recs),
          records=len(recs), edit_records=len(edits_rec),
          kinds=sorted({r["info"]["proofread_event"]["edit"]["kind"] for r in edits_rec}))


def sandbox(args):
    from cloudvolume import CloudVolume

    writer = ChunkedGraph.from_source(SANDBOX, allow_writes=True)
    raw: list = []
    post = writer._post

    def logged(path, body):
        j = post(path, body)
        raw.append({"path": path, "response": j})
        return j

    writer._post = logged
    cv = CloudVolume(SANDBOX, agglomerate=False, use_https=True, progress=False, fill_missing=True)
    geom = ChunkGeometry.from_cloudvolume(cv)
    res = np.asarray(cv.resolution, dtype=float)
    c = (np.asarray([158581, 72226, 2189]) * np.asarray([4, 4, 40]) / res).astype(int)
    tile = np.asarray(cv[c[0] - 256:c[0] + 256, c[1] - 256:c[1] + 256, c[2]:c[2] + 1])[..., 0, 0]
    uniq, cnt = np.unique(tile, return_counts=True)
    keep = uniq != 0
    uniq, cnt = uniq[keep], cnt[keep]
    roots = writer.roots(uniq)
    by = {}
    for r, n in zip(roots, cnt):
        by[int(r)] = by.get(int(r), 0) + int(n)
    S = max(by, key=by.get)
    s_svs = uniq[roots == S]
    ys, xs = np.nonzero(np.isin(tile, s_svs))
    k0, k1 = 0, int(np.argmax((xs - xs[0]) ** 2 + (ys - ys[0]) ** 2))

    def point(k):
        sv = int(tile[ys[k], xs[k]])
        nm = (np.asarray([c[0] - 256 + xs[k], c[1] - 256 + ys[k], c[2]]) * res).tolist()
        return (sv, tuple(nm))

    src, snk = point(k0), point(k1)
    check("sandbox: a neuron with two distant points", src[0] != snk[0], root=S, svs=int(s_svs.size))

    t0 = time.monotonic()
    try:
        ccs, illegal = writer.split_preview([src], [snk])
        check("sandbox: split_preview (server mincut, no edit)", not illegal and len(ccs) >= 2,
              seconds=round(time.monotonic() - t0, 2), cc_sizes=[len(x) for x in ccs][:4])
    except EditError as e:
        check("sandbox: split_preview (server mincut, no edit)", False, error=str(e))

    def partition(labels):
        groups: dict[int, set] = {}
        for sv, lab in zip(s_svs, labels):
            groups.setdefault(int(lab), set()).add(int(sv))
        return {frozenset(g) for g in groups.values()}

    local = LocalEdits(ChunkedGraph.from_source(SANDBOX), geom, server_cut=True)
    local.resolve(s_svs)
    try:
        local.split([src], [snk])
        p_local = partition(local.resolve(s_svs))
    except EditError as e:
        p_local = None
        check("sandbox: local split (server partition)", False, error=str(e))
    plain = LocalEdits(ChunkedGraph.from_source(SANDBOX), geom, server_cut=False)
    try:
        plain.split([src], [snk])
        p_plain = partition(plain.resolve(s_svs))
    except EditError as e:
        p_plain = None

    remote = RemoteEdits(writer, geom)
    t0 = time.monotonic()
    rs = remote.split([src], [snk])
    p_server = partition(writer.roots(s_svs))
    check("sandbox: server split", len(rs.added) >= 2, seconds=round(time.monotonic() - t0, 2),
          new_roots=list(rs.added), pieces_in_view=len(p_server))

    def rand_index(p, q):
        if p is None:
            return None
        lp = {sv: i for i, g in enumerate(p) for sv in g}
        lq = {sv: i for i, g in enumerate(q) for sv in g}
        svs = sorted(lp)
        a = np.asarray([lp[s] for s in svs])
        b = np.asarray([lq[s] for s in svs])
        same_a = a[:, None] == a[None, :]
        same_b = b[:, None] == b[None, :]
        return float((same_a == same_b).mean())

    check("sandbox: local cut (server partition) == server split, in view", p_local == p_server,
          rand_index=rand_index(p_local, p_server))
    RESULTS.append({"check": "sandbox: unweighted local cut vs server (info)", "ok": True,
                    "rand_index": rand_index(p_plain, p_server)})
    print("INFO  unweighted local cut vs server rand index", rand_index(p_plain, p_server))

    remote.undo()
    after_undo = writer.roots(s_svs)
    check("sandbox: server undo rejoins the neuron", len(set(after_undo.tolist())) == 1,
          root=int(after_undo[0]), undo_response=raw[-1] if raw else None)

    # merge with a neighbouring segment, then undo / redo / undo
    S2 = int(after_undo[0])
    neighbour = None
    pad = np.pad(np.isin(tile, s_svs), 1)
    border = (pad[2:, 1:-1] | pad[:-2, 1:-1] | pad[1:-1, 2:] | pad[1:-1, :-2]) & ~np.isin(tile, s_svs)
    nb = np.unique(tile[border & (tile != 0)])
    for sv, r in zip(nb, writer.roots(nb)):
        if int(r) != S2:
            neighbour = (int(r), int(sv))
            break
    if neighbour is None:
        check("sandbox: a neighbouring segment to merge", False)
        return
    t_root, t_sv = neighbour
    yy, xx = np.argwhere(tile == t_sv)[0]
    t_pt = (t_sv, tuple((np.asarray([c[0] - 256 + xx, c[1] - 256 + yy, c[2]]) * res).tolist()))
    t0 = time.monotonic()
    rm = remote.merge(src, t_pt)
    both = writer.roots([src[0], t_sv])
    check("sandbox: server merge", both[0] == both[1] == rm.added[0], seconds=round(time.monotonic() - t0, 2))
    remote.undo()
    sep = writer.roots([src[0], t_sv])
    check("sandbox: server undo of the merge separates them", sep[0] != sep[1], roots=sep.tolist())
    remote.redo()
    again = writer.roots([src[0], t_sv])
    check("sandbox: server redo merges again", again[0] == again[1], redo_response=raw[-1] if raw else None)
    remote.undo()
    final = writer.roots([src[0], t_sv])
    check("sandbox: left as found (separate)", final[0] != final[1], roots=final.tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sandbox", action="store_true", help="also run the Sandbox write tests")
    ap.add_argument("--out")
    args = ap.parse_args()
    for section in ([public, sandbox] if args.sandbox else [public]):
        try:
            section(args)
        except Exception as e:  # noqa: BLE001 - a crashed section is a FAIL, the rest still runs
            import traceback

            check(f"{section.__name__}: section ran to completion", False, error=repr(e)[:300],
                  trace=traceback.format_exc()[-1200:])
    n_fail = sum(not r["ok"] for r in RESULTS)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(RESULTS, f, indent=1, default=str)


if __name__ == "__main__":
    main()
