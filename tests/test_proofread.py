"""Proofreading core: node-id geometry, sandboxed edits, FlyWire's tool state
machine, the chunkedgraph client's request shapes, and the env verbs.

The fake world: root R1 is a chain of six supervoxels across three chunks
(s1-s2 | s3-s4 | s5-s6, one level-2 node per chunk); root R2 is s7-s8 in the
middle chunk. Real ids and geometry are used where it matters (decode vectors
measured on flywire_public, 2026-11-30).
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from ngllib.proofread import (ChunkedGraph, ChunkGeometry, EditError, LocalEdits, Pick,
                              ProofreadingSession, api_url_from_source, apply_edit)
from ngllib.proofread.chunkedgraph import EditResult

GEOM = ChunkGeometry((4, 4, 4), (0, 0, 0), {1: 10, 2: 8, 10: 1})
R1 = GEOM.node_id(10, (0, 0, 0), 1)
R2 = GEOM.node_id(10, (0, 0, 0), 2)
L2 = {k: GEOM.node_id(2, (k, 0, 0), 1) for k in range(3)}
L2_R2 = GEOM.node_id(2, (1, 0, 0), 2)
S = {i: GEOM.node_id(1, ((i - 1) // 2, 0, 0), i) for i in range(1, 7)}
S[7] = GEOM.node_id(1, (1, 0, 0), 7)
S[8] = GEOM.node_id(1, (1, 0, 0), 8)
SV = {S[i]: (L2[(i - 1) // 2], R1) for i in range(1, 7)} | {S[7]: (L2_R2, R2), S[8]: (L2_R2, R2)}
EDGES = [(S[1], S[2]), (S[2], S[3]), (S[3], S[4]), (S[4], S[5]), (S[5], S[6]), (S[7], S[8])]


class FakeGraph:
    def __init__(self):
        self.calls: list[str] = []

    def _in(self, sv, bounds) -> bool:
        if bounds is None:
            return True
        start = GEOM.chunk([sv])[0] * np.asarray(GEOM.chunk_size)
        b = np.asarray(bounds)
        return bool(np.all(start >= b[:, 0]) and np.all(start < b[:, 1]))

    def roots(self, svids, timestamp=None, stop_layer=None):
        self.calls.append("roots" if stop_layer is None else f"roots{stop_layer}")
        k = 0 if stop_layer == 2 else 1
        return np.asarray([SV[int(s)][k] for s in svids], dtype=np.uint64)

    def leaves(self, node, bounds=None):
        node = int(node)
        return np.asarray([s for s, (l2, r) in SV.items()
                           if node in (l2, r) and self._in(s, bounds)], dtype=np.uint64)

    def l2_edges(self, root):
        self.calls.append("l2_edges")
        out = {tuple(sorted((SV[a][0], SV[b][0]))) for a, b in EDGES
               if SV[a][1] == root and SV[a][0] != SV[b][0]}
        return np.asarray(sorted(out), dtype=np.uint64).reshape(-1, 2)

    def atomic_edges(self, root, bounds):
        self.calls.append("atomic_edges")
        return np.asarray([e for e in EDGES if SV[e[0]][1] == root
                           and self._in(e[0], bounds) and self._in(e[1], bounds)],
                          dtype=np.uint64).reshape(-1, 2)


def P(i):
    return (S[i], (float(i), 0.0, 0.0))


def edits(**kw):
    return LocalEdits(FakeGraph(), GEOM, **kw)


# ---------------------------------------------------------------- geometry

def test_decode_matches_flywire_public():
    g = ChunkGeometry((256, 256, 512), (5100, 1440, 16), {1: 10, 2: 8, 6: 4, 10: 1})
    assert g.chunk([185840584903101541]).tolist() == [[148, 61, 7]]
    assert g.chunk([82617098022816085]).tolist() == [[150, 61, 7]]
    assert g.chunk([473722385804298097]).tolist() == [[9, 3, 0]]
    assert g.layer([720575940629945091]).tolist() == [10]
    assert g.bounds((148, 61, 7), (148, 61, 7)).tolist() == [[42_988, 43_244], [17_056, 17_312], [3_600, 4_112]]


def test_node_id_round_trip():
    i = GEOM.node_id(2, (3, 1, 2), 99)
    assert GEOM.layer([i]).tolist() == [2] and GEOM.chunk([i]).tolist() == [[3, 1, 2]]


# ---------------------------------------------------------------- sandboxed edits

def test_unedited_supervoxels_resolve_to_base_roots():
    e = edits()
    assert e.resolve([S[1], S[7], 0]).tolist() == [R1, R2, 0]


def test_merge_undo_redo():
    e = edits()
    r = e.merge(P(2), P(7))
    new = r.added[0]
    assert set(r.removed) == {R1, R2} and e.is_local(new)
    assert set(e.resolve(list(S.values())).tolist()) == {new}
    assert e.mesh_parts(new) == {"roots": sorted([R1, R2]), "l2": []}
    v = e.version
    e.undo()
    assert e.resolve([S[1], S[8]]).tolist() == [R1, R2] and e.version > v
    e.redo()
    assert set(e.resolve(list(S.values())).tolist()) == {new}


def test_merge_into_itself_is_refused():
    with pytest.raises(EditError, match="self-loop"):
        edits().merge(P(1), P(6))


def test_split_separates_sources_from_sinks():
    e = edits()
    r = e.split([P(1)], [P(6)])
    assert r.removed == (R1,) and len(r.added) == 2
    got = e.resolve([S[i] for i in range(1, 7)]).tolist()
    assert got[0] != got[5] and set(got) == set(r.added)
    assert e.resolve([S[7]]).tolist() == [R2]
    a, b = (e.mesh_parts(i) for i in r.added)
    assert not a["roots"] and not b["roots"]       # pieces are drawn from level-2 fragments
    assert set(a["l2"]).isdisjoint(b["l2"]) and set(a["l2"]) | set(b["l2"]) == set(L2.values())
    e.undo()
    assert e.resolve([S[1], S[6]]).tolist() == [R1, R1]


def test_split_preview_shows_the_pieces_without_editing():
    e = edits()
    v = e.version
    sides, illegal = e.split_preview([P(1)], [P(6)])
    got = sides([S[i] for i in range(1, 9)]).tolist()
    assert not illegal and got[0] == 1 and got[5] == 2
    assert set(got[:6]) == {1, 2} and got[6:] == [0, 0]     # R2 is not part of the cut
    assert e.version == v and e.resolve([S[1], S[6]]).tolist() == [R1, R1]


def test_split_cuts_a_loop_that_leaves_the_refined_box(monkeypatch):
    # s1-s4 closes s1-s2-s3-s4 into a loop; splitting s1 from s2 refines only
    # chunk 0, so the cut must also sever the way around through chunk 1.
    monkeypatch.setitem(globals(), "EDGES", EDGES + [(S[1], S[4])])
    e = edits()
    sides, illegal = e.split_preview([P(1)], [P(2)])
    assert not illegal and sides([S[1], S[2]]).tolist() == [1, 2]
    r = e.split([P(1)], [P(2)])
    a, b = e.resolve([S[1], S[2]]).tolist()
    assert a != b and {a, b} <= set(r.added)


def test_split_after_merge_restores_the_two_roots():
    e = edits()
    e.merge(P(2), P(7))
    r = e.split([P(2)], [P(7)])
    a, b = r.added
    one = e.resolve([S[i] for i in range(1, 7)]).tolist()
    two = e.resolve([S[7], S[8]]).tolist()
    assert len(set(one)) == 1 and len(set(two)) == 1 and one[0] != two[0]
    assert {one[0], two[0]} == {a, b}


def test_split_refusals():
    e = edits()
    with pytest.raises(EditError):
        e.split([P(1)], [P(1)])
    with pytest.raises(EditError, match="same segment"):
        e.split([P(1)], [P(7)])


def test_reset_drops_every_edit():
    e = edits()
    e.merge(P(2), P(7))
    e.reset()
    assert e.resolve([S[1], S[7]]).tolist() == [R1, R2]


def test_set_timestamp_drops_edits_and_bumps_version():
    e = edits()
    e.merge(P(2), P(7))
    v = e.version
    e.set_timestamp(1.6e9)
    assert e.timestamp == 1.6e9 and e.version > v
    assert e.resolve([S[1], S[7]]).tolist() == [R1, R2]


def test_a_fetch_straddling_a_time_switch_stays_out_of_the_new_caches():
    e = edits()
    fetch = e.graph.leaves

    def leaves(node, bounds=None):
        e.set_timestamp(1.6e9)               # the user switches time while this is in flight
        return fetch(node, bounds)

    e.graph.leaves = leaves
    e._detail(R1, (0, 0, 0))
    assert not e._chunk_detail and not e._l2_svs and S[1] not in e._base


def test_prefetch_point_makes_the_cut_reuse_its_fetches():
    e = edits(prefetch_workers=1)            # one worker: FIFO, so a no-op job waits for it
    e.prefetch_segment(R1)
    e.prefetch_point(S[1])
    e._bg.submit(lambda: None).result()
    before = e.graph.calls.count("atomic_edges")
    e.split([P(1)], [P(2)])                  # both points in chunk 0: already fetched
    assert e.graph.calls.count("atomic_edges") == before
    assert e.graph.calls.count("l2_edges") == 1


def test_prefetch_view_covers_the_second_click():
    e = edits(prefetch_workers=1)
    lo = np.asarray(GEOM.voxel_offset) * GEOM.resolution_nm
    hi = lo + np.asarray(GEOM.chunk_size) * 3 * np.asarray(GEOM.resolution_nm)
    e.prefetch_view(R1, lo, hi)
    for _ in range(3):                       # the view job queues one job per chunk
        e._bg.submit(lambda: None).result()
    before = e.graph.calls.count("atomic_edges")
    e.split([P(1)], [P(6)])                  # spans all three chunks: none fetched now
    assert e.graph.calls.count("atomic_edges") == before


def test_concurrent_requests_share_one_fetch():
    import threading

    e = edits()
    gate, calls = threading.Event(), []

    def slow(x):
        calls.append(x)
        gate.wait(2)
        return x * 2

    out = []
    threads = [threading.Thread(target=lambda: out.append(e._shared(("k",), slow, 21)))
               for _ in range(4)]
    for t in threads:
        t.start()
    gate.set()
    for t in threads:
        t.join()
    assert out == [42] * 4 and calls == [21]


ALL = list(S.values())


def _mapping(e):
    return tuple(int(x) for x in e.resolve(ALL))


@pytest.mark.parametrize("seed", range(8))
def test_random_edit_sequences_keep_every_invariant(seed):
    """Random merges, splits, undos and redos: every supervoxel always has an
    owner; a split separates its points; undo restores the exact mapping
    before the op and redo the exact mapping after it; a refused edit
    changes nothing."""
    rng = np.random.default_rng(seed)
    e = edits()
    done: list[tuple] = []           # (before, after) per applied op, for undo
    undone: list[tuple] = []
    for _ in range(120):
        before = _mapping(e)
        assert all(before)
        op = rng.choice(["merge", "split", "undo", "redo"], p=[0.35, 0.35, 0.15, 0.15])
        try:
            if op == "merge":
                i, j = rng.choice(8, 2, replace=False) + 1
                e.merge(P(i), P(j))
            elif op == "split":
                seg = rng.choice(sorted(set(before)))
                members = [k for k in range(1, 9) if before[k - 1] == seg]
                if len(members) < 2:
                    continue
                i, j = rng.choice(members, 2, replace=False)
                e.split([P(i)], [P(j)])
                after = _mapping(e)
                assert after[i - 1] != after[j - 1]
            elif op == "undo":
                e.undo()
                b, a = done.pop()
                assert before == a and _mapping(e) == b
                undone.append((b, a))
                continue
            else:
                e.redo()
                b, a = undone.pop()
                assert before == b and _mapping(e) == a
                done.append((b, a))
                continue
        except EditError:
            assert _mapping(e) == before          # refused: nothing changed
            continue
        done.append((before, _mapping(e)))
        undone.clear()


def test_resolve_is_safe_against_concurrent_edits():
    import threading

    e = edits()
    stop, errors = threading.Event(), []

    def reader():
        while not stop.is_set():
            try:
                got = e.resolve(ALL)
                assert all(got)
            except Exception as ex:  # noqa: BLE001 - collected for the assert
                errors.append(ex)

    threads = [threading.Thread(target=reader) for _ in range(4)]
    for t in threads:
        t.start()
    for _ in range(150):
        try:
            e.merge(P(2), P(7))
            e.split([P(1)], [P(6)])
            e.undo()
            e.undo()
        except EditError:
            pass
    stop.set()
    for t in threads:
        t.join()
    assert not errors, errors[:3]


def test_a_merge_relabels_from_cache_and_a_split_after_parent_prefetch():
    e = edits(prefetch_workers=1)
    view = list(S.values())
    e.resolve(view)                                   # the view, mapped once
    e.merge(P(2), P(7))
    assert e.resolvable(view)                         # whole roots: no level-2 lookups
    n2 = e.graph.calls.count("roots2")
    e.resolve(view)
    assert e.graph.calls.count("roots2") == n2
    e.undo()
    e2 = edits(prefetch_workers=1)
    e2.resolve(view)
    e2.split([P(1)], [P(6)])
    e2.prefetch_parents(view, [R1])
    e2._bg.submit(lambda: None).result()
    assert e2.resolvable(view)


def test_unmapped_tiles_draw_untinted_and_map_in_the_background():
    from concurrent.futures import Future

    from ngllib.simulator.renderer import SimulatorRenderer

    class Edits:
        version = 0

        def __init__(self):
            self.ready = False

        def resolvable(self, svids):
            return self.ready

        def resolve(self, svids):
            return np.asarray(svids, dtype=np.uint64) * 10

        def resolve_async(self, svids):
            self.ready = True
            f = Future()
            f.set_result(self.resolve(svids))
            return f

    r = object.__new__(SimulatorRenderer)
    r.edits = Edits()
    tiles = {}
    payload = ("pal", np.asarray([0, 3], dtype=np.uint64), np.asarray([[0, 1]], dtype=np.uint16))
    r._set_labels(tiles, payload)
    assert tiles["ids"] is None and tiles["ids_fut"].done()
    r._set_labels(tiles, payload)                     # what _render does once the future lands
    assert tiles["ids"].tolist() == [[0, 30]] and "ids_fut" not in tiles


def test_vectorized_segment_colors_match_neuroglancer_port():
    from ngllib.simulator.colors import segment_color, segment_colors

    ids = [0, 1, 5, 720575940629945091, 82617098022816085, 9223372036854775811, 2**64 - 1]
    ids += [int(x) for x in np.random.default_rng(1).integers(0, 2**63, 200, dtype=np.uint64)]
    got = segment_colors(np.asarray(ids, dtype=np.uint64))
    assert np.array_equal(got, np.asarray([segment_color(i) for i in ids]))


def test_merged_segment_is_drawn_from_its_parts_meshes():
    from ngllib.simulator.renderer import SimulatorRenderer

    e = edits()
    merged = e.merge(P(2), P(7)).added[0]
    r = object.__new__(SimulatorRenderer)
    r.edits = e
    assert r._mesh_ids([str(merged)]) == sorted([str(R1), str(R2)])
    piece = e.split([P(1)], [P(2)]).added[0]
    assert r._mesh_ids([str(piece)]) == [str(piece)]       # a split piece has its own mesh
    assert r._mesh_ids([str(R1)]) == [str(R1)]


def test_vectorized_tint_matches_per_segment_blend():
    from ngllib.simulator.colors import segment_color
    from ngllib.simulator.pane2d import tint_visible

    rng = np.random.default_rng(0)
    ids = rng.choice(np.asarray([0, 5, 720575940629945091, 9223372036854775811], dtype=np.uint64),
                     size=(40, 30))
    rgb = rng.uniform(0, 255, (40, 30, 3)).astype(np.float32)
    want = rgb.copy()
    for rid in (5, 9223372036854775811):
        m = ids == rid
        want[m] = 0.5 * (np.asarray(segment_color(rid)) * 255.0)[None, :] + 0.5 * want[m]
    got = rgb.copy()
    tint_visible(got, ids, ["5", "9223372036854775811"])
    assert np.array_equal(got, want)


def test_find_path_runs_through_the_segment():
    path = edits().find_path(P(1), P(6))
    assert path.shape == (3, 3)
    assert path[0].tolist() == [1.0, 0.0, 0.0] and path[-1].tolist() == [6.0, 0.0, 0.0]
    assert np.allclose(path[1], GEOM.chunk_center_nm([L2[1]])[0])
    with pytest.raises(EditError):
        edits().find_path(P(1), P(7))
    assert edits().find_path(P(1), P(2)).shape == (2, 3)    # same level-2 node: just the clicks
    e = edits()
    e.merge(P(2), P(7))                                      # edited segments take the general path
    assert e.find_path(P(1), P(8)).shape[0] >= 2


def test_find_path_nodes_give_the_level2_chain_for_precision_mode():
    ends, l2 = edits().find_path_nodes(P(1), P(6))
    assert ends.tolist() == [[1.0, 0.0, 0.0], [6.0, 0.0, 0.0]] and l2 == [L2[1]]
    assert edits().find_path_nodes(P(1), P(2))[1] == []
    e = edits()
    e.merge(P(2), P(7))
    _, l2 = e.find_path_nodes(P(1), P(6))
    assert l2 and all(x == L2[1] for x in l2)


# ---------------------------------------------------------------- tool state machine

def pick(i, e):
    return Pick(S[i], int(e.resolve([S[i]])[0]), (float(i), 0.0, 0.0))


def test_merge_mode_flow_replaces_the_selected_root():
    e = edits()
    s = ProofreadingSession(e)
    state = {"segments": [str(R1)]}
    assert s.toggle("merge") == "Merge mode activated."
    state, msg, res = s.pick(pick(2, e), state)
    assert res is None and msg.startswith("Selected") and "Pick a sink" in msg
    state, msg, res = s.pick(pick(7, e), state)
    assert res is not None and state["segments"] == [str(res.added[0])]
    assert s.mode == "merge" and s.source is None


def test_merge_failure_is_a_status_message_not_an_exception():
    e = edits()
    s = ProofreadingSession(e)
    s.toggle("merge")
    s.pick(pick(1, e), {"segments": [str(R1)]})
    _, msg, res = s.pick(pick(6, e), {"segments": [str(R1)]})
    assert res is None and "self-loop" in msg


def test_cut_mode_splits_into_both_pieces():
    e = edits()
    s = ProofreadingSession(e)
    s.toggle("cut")
    state = {"segments": [str(R1), str(R2)]}
    state, _, _ = s.pick(pick(1, e), state)
    state, msg, res = s.pick(pick(6, e), state)
    assert state["segments"] == [str(x) for x in res.added] + [str(R2)]


def test_multicut_validation_and_perform():
    e = edits()
    s = ProofreadingSession(e)
    state = {"segments": [str(R1)]}
    assert s.add_split_point(pick(7, e), state) == "The selected supervoxel is of an unselected segment"
    assert s.add_split_point(pick(1, e), state) == "set graph red split point"
    assert "already been selected" in s.add_split_point(pick(1, e), state)
    s.switch_group()
    assert s.add_split_point(pick(6, e), state) == "set graph blue split point"
    state, msg, res = s.perform(state)
    assert res is not None and len(state["segments"]) == 2
    assert s.summary()["multicut"]["red"] == []


def test_path_tool():
    e = edits()
    s = ProofreadingSession(e)
    state = {"segments": [str(R1)]}
    assert s.find_path().startswith("Select a source")
    assert s.add_path_point(pick(1, e), state) == "Path source set."
    assert s.add_path_point(pick(7, e), state) == "The selected supervoxel is of an unselected segment"
    assert s.add_path_point(pick(6, e), state) == "Path target set."
    assert s.find_path() == "Path found (3 points)."
    assert len(s.summary()["path"]["nm"]) == 3
    s.clear_path()
    assert s.summary()["path"] == {"points": [], "nm": None}


def test_remote_edits_refuse_while_viewing_the_past():
    from ngllib.proofread import RemoteEdits

    sess = _Session(_Resp(content=np.asarray([R1, R2], dtype=np.uint64).tobytes()))
    r = RemoteEdits(ChunkedGraph("https://x/api", allow_writes=True, session=sess))
    r.set_timestamp(1.6e9)
    assert not r.can_edit
    with pytest.raises(EditError, match="older state"):
        r.merge(P(1), P(7))


def test_apply_edit_keeps_hidden_segments_and_order():
    r = EditResult("merge", (1, 2), (9,), None, 0.0)
    assert apply_edit({"segments": ["5", "1", "!2", "7"]}, r)["segments"] == ["5", "9", "7"]


# ---------------------------------------------------------------- server client

def test_api_url_from_both_source_forms():
    assert (api_url_from_source("graphene://middleauth+https://prodv1.flywire-daf.com/segmentation/1.0/flywire_public")
            == "https://prodv1.flywire-daf.com/segmentation/api/v1/table/flywire_public")
    assert (api_url_from_source("graphene://https://minnie.microns-daf.com/segmentation/table/fly_training_v2_x1")
            == "https://minnie.microns-daf.com/segmentation/api/v1/table/fly_training_v2_x1")
    with pytest.raises(ValueError):
        api_url_from_source("precomputed://gs://flywire_v141_m783")


class _Resp:
    def __init__(self, status=200, body=None, content=b""):
        self.status_code, self._body, self.content = status, body, content
        self.text = json.dumps(body)

    def json(self):
        return self._body

    def raise_for_status(self):
        assert self.status_code < 400


class _Session:
    def __init__(self, resp):
        self.headers, self.posts, self.resp = {}, [], resp

    def post(self, url, **kw):
        self.posts.append((url, kw))
        return self.resp


def test_writes_are_refused_unless_enabled():
    g = ChunkedGraph("https://x/segmentation/api/v1/table/t", session=_Session(_Resp()))
    with pytest.raises(EditError, match="disabled"):
        g.merge(P(1), P(7))


def test_merge_sends_flywire_shaped_body():
    sess = _Session(_Resp(body={"new_root_ids": ["720575940651917818"], "operation_id": "103629"}))
    g = ChunkedGraph("https://x/api", "tok", allow_writes=True, session=sess)
    r = g.merge((5, (1.0, 2.0, 3.0)), (6, (4.0, 5.0, 6.0)), removed=(1, 2))
    url, kw = sess.posts[0]
    assert url.endswith("/merge") and json.loads(kw["data"]) == [["5", 1.0, 2.0, 3.0], ["6", 4.0, 5.0, 6.0]]
    assert r.added == (720575940651917818,) and r.operation_id == 103629 and r.removed == (1, 2)
    assert sess.headers["Authorization"] == "Bearer tok"


def test_server_errors_become_edit_errors():
    sess = _Session(_Resp(400, {"message": "[400]: Requested merge contains at least 1 self-loop."}))
    g = ChunkedGraph("https://x/api", allow_writes=True, session=sess)
    with pytest.raises(EditError, match="self-loop"):
        g.merge(P(1), P(2))


def test_subgraph_reads_both_server_formats():
    class Get:
        def __init__(self, body):
            self.headers, self.body = {}, body

        def get(self, url, **kw):
            return _Resp(body=self.body)

    old = ChunkedGraph("https://x/api", session=Get({"atomic_edges": [["1", "2"], ["2", "3"]]}))
    e, aff = old.subgraph(5, np.zeros((3, 2)))
    assert e.tolist() == [[1, 2], [2, 3]] and aff is None
    new = ChunkedGraph("https://x/api", session=Get(
        {"nodes": [["1", "2"], ["2", "3"]], "affinities": [0.9, 0.1], "areas": [5, 6]}))
    e, aff = new.subgraph(5, np.zeros((3, 2)))
    assert e.tolist() == [[1, 2], [2, 3]] and aff.tolist() == [0.9, 0.1]


def test_affinity_weighted_cut_breaks_the_weakest_link():
    from ngllib.proofread.local import _min_cut

    edges = [(1, 2), (2, 3), (3, 4)]
    assert _min_cut(edges, [1], [4]) == {(1, 2)}            # unweighted: first saturated edge
    w = {(1, 2): 0.9, (2, 3): 0.05, (3, 4): 0.8}
    assert _min_cut(edges, [1], [4], w) == {(2, 3)}
    # an infinite affinity is never cut, even when it is the weakest-looking
    # alternative path; NaN counts as 1
    w = {(1, 2): float("nan"), (2, 3): float("inf"), (3, 4): 0.8}
    assert _min_cut(edges, [1], [4], w) == {(3, 4)}
    # affinities far above 1 (the Sandbox's) must not overflow int32 capacities
    w = {(1, 2): 9e9, (2, 3): 3e8, (3, 4): 7e9}
    assert _min_cut(edges, [1], [4], w) == {(2, 3)}


def test_prefetch_skips_a_sandbox_id_retired_by_undo():
    e = edits(prefetch_workers=1)
    gone = e.merge(P(2), P(7)).added[0]
    e.undo()
    n = len(e.graph.calls)
    e.prefetch_segment(gone)
    e.prefetch_view(gone, np.zeros(3), np.full(3, 1e9))
    e._bg.submit(lambda: None).result()
    assert len(e.graph.calls) == n                          # never asked the server about it


def test_roots_binary_round_trip():
    sess = _Session(_Resp(content=np.asarray([7, 8], dtype=np.uint64).tobytes()))
    out = ChunkedGraph("https://x/api", session=sess).roots([1, 2], stop_layer=2)
    assert out.tolist() == [7, 8] and sess.posts[0][1]["params"]["stop_layer"] == 2


# ---------------------------------------------------------------- renderer + env glue

def test_resolve_id_payload_maps_each_distinct_supervoxel_once():
    from ngllib.simulator.renderer import resolve_id_payload

    seen = []

    def resolve(u):
        seen.append(len(u))
        return np.asarray(u) * 10

    pal = ("pal", np.asarray([0, 3, 5], dtype=np.uint64), np.asarray([[0, 1], [2, 1]], dtype=np.uint16))
    assert resolve_id_payload(pal, resolve).tolist() == [[0, 30], [50, 30]] and seen == [3]
    raw = ("raw", np.asarray([[3, 3], [5, 0]], dtype=np.uint64))
    assert resolve_id_payload(raw, resolve).tolist() == [[30, 30], [50, 0]]


def test_proofreading_env_routes_verbs(fake_renderer):
    from ngllib.proofread.env import ProofreadingEnvironment

    e = edits()

    class Live(fake_renderer):
        def __init__(self):
            super().__init__()
            self.edits = e

        def default_state(self):
            return {**super().default_state(), "segments": [str(R1)]}

        def pick(self, x, y):
            return pick(int(x), e)

    env = ProofreadingEnvironment(backend=Live())
    env.reset()
    base = {k: v.sample() * 0 for k, v in env.action_space.spaces.items()}

    def act(kind, x=0.0):
        return env.step({**base, "action_type": kind, "mouse_xy": np.asarray([x, 0.0], np.float32)})

    assert env.action_space["action_type"].n == 16
    _, _, _, _, info = act(4)
    assert info["proofread"]["mode"] == "merge"
    act(0, 2)
    _, _, _, _, info = act(0, 7)
    assert info["proofread_event"]["edit"]["kind"] == "merge"
    assert info["json_state"]["segments"] == [str(info["proofread_event"]["edit"]["added"][0])]
    _, _, _, _, info = act(10)
    assert info["json_state"]["segments"] == [str(R1), str(R2)]
    act(4)                                              # merge mode off: clicks reach the renderer
    act(0, 3)
    assert env.renderer.calls[-1][0] == "click"
    _, _, _, _, info = act(15)
    assert env.renderer.shatter and info["proofread_event"]["message"] == "Shatter on."
    act(12, 1)
    act(12, 6)
    _, _, _, _, info = act(13)
    assert info["proofread"]["path"]["nm"] is not None


def test_unknown_synthetic_id_has_no_mesh_parts():
    from ngllib.proofread.local import SYNTHETIC_BASE

    e = edits()
    assert e.mesh_parts(SYNTHETIC_BASE + 12345) == {"roots": [], "l2": []}
    assert e.mesh_parts(R1) == {"roots": [R1], "l2": []}


def test_roots_map_without_supervoxels_until_a_split():
    e = edits()
    assert not e.has_splits() and e.map_roots([R1, R2, 5]).tolist() == [R1, R2, 5]
    new = e.merge(P(2), P(7)).added[0]
    assert not e.has_splits()                               # whole roots: still a root-level map
    assert e.map_roots([R1, R2, 5, 0]).tolist() == [new, new, 5, 0]
    e.undo()
    assert e.map_roots([R1, R2]).tolist() == [R1, R2]
    e.split([P(1)], [P(6)])
    assert e.has_splits()                                   # pieces of one root: supervoxels decide now
    e.undo()
    assert not e.has_splits()


def test_reset_bounds_the_read_caches():
    e = edits()
    e.resolve(list(S.values()))
    n = e.cached_entries()
    assert n > 1
    e.reset(max_cached=10 ** 9)
    assert e.cached_entries() == n                          # under the bound: kept (the base graph is fixed)
    e.reset(max_cached=1)
    assert e.cached_entries() <= 1 and e.resolve([S[1]]).tolist() == [R1]     # dropped, and read again on demand
