"""Error/fixed flip: compose_flip and the EMTiles label paths (no network)."""

import os

import numpy as np
import pytest

from ngllib.dataset import DatasetSpec
from ngllib.simulator.em import EMTiles, Source, compose_flip, load_flip_table

NEW_A, NEW_B, NEW_C = 101, 102, 103          # v783 segments
OLD_A1, OLD_A2, OLD_N = 201, 202, 303        # v630: A was two pieces; N a neighbour


def test_compose_exact_flips_only_flipped_segments():
    new = np.array([[NEW_A, NEW_A, NEW_B], [NEW_A, NEW_C, NEW_B]], np.uint64)
    old = np.array([[OLD_A1, OLD_A2, NEW_B], [OLD_A2, NEW_C, NEW_B]], np.uint64)
    out = compose_flip(new, old, np.array([NEW_A], np.uint64), np.array([], np.uint64), exact=True)
    assert out.tolist() == [[OLD_A1, OLD_A2, NEW_B], [OLD_A2, NEW_C, NEW_B]]


def test_compose_unflipped_is_new_snapshot():
    new = np.array([NEW_A, NEW_B], np.uint64)
    old = np.array([OLD_A1, OLD_N], np.uint64)
    out = compose_flip(new, old, np.array([], np.uint64), np.array([], np.uint64), exact=True)
    assert out.tolist() == [NEW_A, NEW_B]


def test_compose_coarse_rejects_neighbour_label():
    # Independent downsampling put the neighbour's old label on a pixel of A.
    new = np.array([NEW_A, NEW_A, NEW_A], np.uint64)
    old = np.array([OLD_A1, OLD_N, OLD_A2], np.uint64)
    flip = np.array([NEW_A], np.uint64)
    allow = np.array([OLD_A1, OLD_A2], np.uint64)
    assert compose_flip(new, old, flip, allow, exact=False).tolist() == [OLD_A1, NEW_A, OLD_A2]
    # ...while the finest mip trusts the old snapshot outright.
    assert compose_flip(new, old, flip, allow, exact=True).tolist() == [OLD_A1, OLD_N, OLD_A2]


def test_load_flip_table_sorts_and_dedups(tmp_path):
    p = tmp_path / "t.npz"
    np.savez(p, flip=np.array([5, 3, 5], np.uint64), allow=np.array([9, 7], np.uint64))
    flip, allow = load_flip_table(str(p))
    assert flip.tolist() == [3, 5] and allow.tolist() == [7, 9]


class _Vol:
    """A CloudVolume stand-in: x,y,z,channel array, a mip and a resolution."""

    def __init__(self, arr, mip=0, res=(16, 16, 40)):
        self.arr = arr[..., None]
        self.mip = mip
        self.resolution = np.asarray(res, float)

    def __getitem__(self, sl):
        return self.arr[sl]


@pytest.fixture
def tiles(tmp_path):
    p = tmp_path / "flip.npz"
    np.savez(p, flip=np.array([NEW_A], np.uint64), allow=np.array([OLD_A1, OLD_A2], np.uint64))
    ds = DatasetSpec(em_url="precomputed://em", seg_url="precomputed://new", voxel_nm=(4.0, 4.0, 40.0),
                     flip_seg_url="precomputed://old", flip_table=str(p))
    t = EMTiles(Source(ds))
    new = np.full((8, 8, 2), NEW_B, np.uint64); new[2:6, 2:6, :] = NEW_A
    old = new.copy(); old[2:6, 2:4, :] = OLD_A1; old[2:6, 4:6, :] = OLD_A2
    vols = {"seg": _Vol(new), "flip": _Vol(old)}
    t._seg_vol = lambda target, which="seg": vols[which]
    return t


def test_segment_at_returns_old_piece_inside_flipped_segment(tiles):
    assert tiles.segment_at(np.array([3 * 16 + 1, 3 * 16 + 1, 0.0])) == OLD_A1
    assert tiles.segment_at(np.array([3 * 16 + 1, 5 * 16 + 1, 0.0])) == OLD_A2
    assert tiles.segment_at(np.array([0.0, 0.0, 0.0])) == NEW_B


def test_segment_patch_is_composed(tiles):
    # 3x3 patch at (3, 3) spans both old pieces (A1 at y 2-3, A2 at y 4-5)
    ids, _ = tiles.segment_patch(np.array([3 * 16 + 1, 3 * 16 + 1, 40.0]), half_vox=(1, 1, 0))
    assert set(ids.tolist()) == {OLD_A1, OLD_A2}      # composed: no NEW_A left


def test_no_flip_without_table(tmp_path):
    ds = DatasetSpec(em_url="precomputed://em", seg_url="precomputed://new", voxel_nm=(4.0, 4.0, 40.0))
    t = EMTiles(Source(ds))
    assert t._flip() is None


def test_mesh_absent_distinguishes_missing_from_transient():
    from ngllib.simulator.renderer import _mesh_absent

    class MeshMissingError(Exception):
        pass

    assert _mesh_absent(MeshMissingError("x"))
    assert _mesh_absent(RuntimeError("Manifest not found for segment 1."))
    assert not _mesh_absent(TimeoutError("read timed out"))


def test_flip_parts_csr_roundtrip(tmp_path):
    from ngllib.simulator.em import load_flip_parts

    p = tmp_path / "t.npz"
    np.savez(p, flip=np.array([1], np.uint64), allow=np.array([2], np.uint64),
             cut_roots=np.array([7, 9], np.uint64), cut_offsets=np.array([0, 2, 3], np.int64),
             cut_l2=np.array([70, 71, 90], np.uint64))
    assert load_flip_parts(str(p)) == {"7": [70, 71], "9": [90]}
    q = tmp_path / "plain.npz"
    np.savez(q, flip=np.array([1], np.uint64), allow=np.array([2], np.uint64))
    assert load_flip_parts(str(q)) == {}


# ---- local flips: (old, new) atom pairs ----------------------------------

X, W = 501, 502              # new segments: neuron X, split-off piece W
A_OLD, B_OLD = 601, 602      # old: A = X's old body (+ W, a wrong merge), B = X's missing piece


def test_compose_pairs_detaches_merge_piece_and_reattaches_split_piece():
    from ngllib.simulator.em import compose_pairs
    new = np.array([X, X, X, W, W], np.uint64)
    old = np.array([A_OLD, B_OLD, B_OLD, A_OLD, A_OLD], np.uint64)
    pairs = {(B_OLD, X): B_OLD,      # missing merge: B drawn as its own segment again
             (A_OLD, W): X}          # wrong merge: W drawn as part of X again
    assert compose_pairs(new, old, pairs).tolist() == [X, B_OLD, B_OLD, X, X]


def test_compose_pairs_leaves_unlisted_atoms_at_new():
    from ngllib.simulator.em import compose_pairs
    new = np.array([X, W, 7], np.uint64)
    old = np.array([A_OLD, A_OLD, 7], np.uint64)
    assert compose_pairs(new, old, {(B_OLD, X): B_OLD}).tolist() == [X, W, 7]


def test_pairs_only_table_drives_labels(tmp_path):
    p = tmp_path / "local.npz"
    np.savez(p, pair_old=np.array([B_OLD], np.uint64), pair_new=np.array([X], np.uint64),
             pair_out=np.array([B_OLD], np.uint64))
    ds = DatasetSpec(em_url="precomputed://em", seg_url="precomputed://new", voxel_nm=(4.0, 4.0, 40.0),
                     flip_seg_url="precomputed://old", flip_table=str(p))
    t = EMTiles(Source(ds))
    new = np.full((4, 4, 1), X, np.uint64)
    old = np.full((4, 4, 1), A_OLD, np.uint64); old[2:, :, :] = B_OLD
    vols = {"seg": _Vol(new), "flip": _Vol(old)}
    t._seg_vol = lambda target, which="seg": vols[which]
    assert t.segment_at(np.array([0.0, 0.0, 0.0])) == X              # A part keeps X
    assert t.segment_at(np.array([3 * 16 + 1, 0.0, 0.0])) == B_OLD   # B atom detached


def test_compose_pairs_matches_the_per_pixel_rule_on_random_labels():
    from ngllib.simulator.em import compose_pairs
    rng = np.random.default_rng(0)
    new = rng.integers(1, 9, size=(40, 30, 2)).astype(np.uint64)
    old = rng.integers(100, 108, size=new.shape).astype(np.uint64)
    pairs = {(int(o), int(n)): int(rng.integers(900, 910)) for o, n in
             zip(rng.integers(100, 108, 20), rng.integers(1, 9, 20))}
    want = np.array([pairs.get((int(o), int(n)), int(n)) for o, n in zip(old.ravel(), new.ravel())],
                    np.uint64).reshape(new.shape)
    assert np.array_equal(compose_pairs(new, old, pairs), want)


def test_tile_without_a_paired_label_skips_the_old_snapshot(tmp_path):
    p = tmp_path / "local.npz"
    np.savez(p, pair_old=np.array([B_OLD], np.uint64), pair_new=np.array([X], np.uint64),
             pair_out=np.array([B_OLD], np.uint64))
    ds = DatasetSpec(em_url="precomputed://em", seg_url="precomputed://new", voxel_nm=(4.0, 4.0, 40.0),
                     flip_seg_url="precomputed://old", flip_table=str(p))
    t = EMTiles(Source(ds))
    new = np.full((4, 4, 1), W, np.uint64); new[3, :, :] = X       # X only in the last row
    old = np.full((4, 4, 1), B_OLD, np.uint64)
    vols = {"seg": _Vol(new), "flip": _Vol(old)}
    asked = []
    t._seg_vol = lambda target, which="seg": (asked.append(which), vols[which])[1]
    lab, _ = t._labels(0.0, np.s_[0:3, 0:4, 0:1])                  # no X here
    assert asked == ["seg"] and (lab == W).all()
    lab, _ = t._labels(0.0, np.s_[0:4, 0:4, 0:1])
    assert "flip" in asked and (lab[3] == B_OLD).all() and (lab[:3] == W).all()


# ---- prebuilt flip meshes -------------------------------------------------

def test_subtract_near_drops_faces_on_the_atom_and_reindexes():
    from ngllib.simulator.em import subtract_near
    # two triangles: one near the origin (the atom), one far away
    v = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0],
                  [1000, 0, 0], [1010, 0, 0], [1000, 10, 0]], np.float32)
    f = np.array([[0, 1, 2], [3, 4, 5]], np.int32)
    v2, f2 = subtract_near(v, f, np.array([[3, 3, 0]], np.float32), radius_nm=50)
    assert f2.tolist() == [[0, 1, 2]] and np.allclose(v2[:, 0], [1000, 1010, 1000])


def test_worker_mesh_file_roundtrip(tmp_path):
    from ngllib.simulator.em import worker_mesh_file
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    f = np.array([[0, 1, 2]], np.int32)
    p = tmp_path / "7.npz"
    np.savez(p, vertices=v, faces=f)
    v2, n2, f2 = worker_mesh_file(str(p))
    assert np.allclose(v2, v) and f2.tolist() == [[0, 1, 2]] and n2.shape == v.shape


# ---- supervoxel-keyed flips (any edit time) --------------------------------

SV1, SV2, SV3, SV4 = 11, 12, 13, 14       # X = sv 11+12+13 at v783; 14 belongs to neuron 7


def _write_svs(table, ids, new, out):
    from ngllib.simulator.em import flip_sv_dir
    d = flip_sv_dir(str(table))
    import os
    os.makedirs(d, exist_ok=True)
    for k, v in (("ids", ids), ("new", new), ("out", out)):
        np.save(os.path.join(d, f"{k}.npy"), np.asarray(v, np.uint64))


def test_compose_svs_redraws_only_listed_supervoxels_in_their_recorded_segment():
    from ngllib.simulator.em import compose_svs
    new = np.array([X, X, X, 7], np.uint64)
    sv = np.array([SV1, SV2, SV3, SV4], np.uint64)
    rules = (np.array([SV2, SV3], np.uint64), np.array([X, X], np.uint64), np.array([B_OLD, B_OLD], np.uint64))
    assert compose_svs(new, sv, rules).tolist() == [X, B_OLD, B_OLD, 7]


def test_compose_svs_coarse_guard_keeps_neighbour_pixels():
    from ngllib.simulator.em import compose_svs
    # coarse mip: a pixel of neuron 7 carries sv 12 (independent downsampling)
    new = np.array([X, 7], np.uint64)
    sv = np.array([SV2, SV2], np.uint64)
    rules = (np.array([SV2], np.uint64), np.array([X], np.uint64), np.array([B_OLD], np.uint64))
    assert compose_svs(new, sv, rules).tolist() == [B_OLD, 7]


def test_sv_table_drives_labels_without_an_older_snapshot(tmp_path):
    from ngllib.simulator.em import load_flip_svs
    p = tmp_path / "svflip.npz"
    np.savez(p, flip=np.zeros(0, np.uint64), allow=np.zeros(0, np.uint64))
    _write_svs(p, [SV2], [X], [B_OLD])
    assert isinstance(load_flip_svs(str(p))[0], np.memmap)
    ds = DatasetSpec(em_url="precomputed://em", seg_url="precomputed://new", voxel_nm=(4.0, 4.0, 40.0),
                     flip_sv_url="precomputed://ws", flip_table=str(p))
    t = EMTiles(Source(ds))
    new = np.full((4, 4, 1), X, np.uint64)
    sv = np.full((4, 4, 1), SV1, np.uint64); sv[2:, :, :] = SV2

    def vols(target, which="seg"):
        assert which in ("seg", "sv"), "no older snapshot is read in supervoxel mode"
        return {"seg": _Vol(new), "sv": _Vol(sv)}[which]
    t._seg_vol = vols
    assert t.segment_at(np.array([0.0, 0.0, 0.0])) == X
    assert t.segment_at(np.array([3 * 16 + 1, 0.0, 0.0])) == B_OLD


def test_sv_rules_ignored_without_sv_url(tmp_path):
    p = tmp_path / "svflip.npz"
    np.savez(p, flip=np.zeros(0, np.uint64), allow=np.zeros(0, np.uint64))
    _write_svs(p, [SV2], [X], [B_OLD])
    ds = DatasetSpec(em_url="precomputed://em", seg_url="precomputed://new", voxel_nm=(4.0, 4.0, 40.0),
                     flip_seg_url="precomputed://old", flip_table=str(p))
    assert EMTiles(Source(ds))._flip()[3] is None


def test_flip_sv_patterns(tmp_path):
    from ngllib.simulator.em import flip_sv_dir, flip_sv_patterns
    p = tmp_path / "t.npz"
    d = flip_sv_dir(str(p))
    os.makedirs(d)
    for k, v in (("ids", [1, 2, 3]), ("new", [10, 10, 20]), ("out", [7, 7, 8])):
        np.save(os.path.join(d, f"{k}.npy"), np.array(v, np.uint64))
    assert flip_sv_patterns(str(p)) == {(10, 7), (20, 8)}
    np.save(os.path.join(d, "pat.npy"), np.array([[10, 7]], np.uint64))   # the builder's precomputed pairs win
    assert flip_sv_patterns(str(p)) == {(10, 7)}
