"""Error/fixed flip: compose_flip and the EMTiles label paths (no network)."""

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
