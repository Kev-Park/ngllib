"""The offline demo dataset: generated once per test session, read back the
way the viewer reads it, and proofread with LocalEdits."""

from __future__ import annotations

import numpy as np
import pytest

from ngllib.proofread import LocalEdits
from ngllib.proofread import demo


@pytest.fixture(scope="session")
def world(tmp_path_factory):
    path = tmp_path_factory.mktemp("demo")
    spec = demo.ensure(path)
    return spec, demo.DemoGraph.load(spec["graph_tables"])


def test_volumes_read_back_as_the_viewer_reads_them(world):
    from ngllib.proofread.app.slices import fetch_tile, read_scales

    spec, graph = world
    em, seg = read_scales(spec["em"], "image"), read_scales(spec["seg"], "segmentation")
    assert len(em) == 2 and len(seg) == 2
    assert tuple(em[0].resolution) == demo.RES and tuple(seg[0].hi) == demo.SHAPE
    img = fetch_tile(spec["em"], "image", 0, "xy", 12, 1, 1, (128, 128))
    assert img.dtype == np.uint8 and img.std() > 10
    pal, idx = fetch_tile(spec["seg"], "segmentation", 0, "xy", 12, 1, 1, (128, 128))
    assert pal.size > 1 and (graph.roots(pal) != 0).all()     # every voxel is a known supervoxel


def test_planted_errors_are_in_the_graph(world):
    _, g = world
    r = demo.root_id(1)
    leaves = g.leaves(r)
    assert len(leaves) > 10
    assert (g.roots(leaves) == r).all()
    assert len(g.l2_edges(r)) > 0                             # the merged neurites are connected
    split = [x for x in np.unique(g.root) if x != r and len(g.leaves(x)) and
             (g.roots(g.leaves(x)) == x).all()]
    assert len(split) > 20




def test_local_edits_split_and_merge(world):
    _, g = world
    e = LocalEdits(g, demo.GEOM, server_cut=False)
    r = demo.root_id(1)
    a, b = (int(x) for x in g.atomic_edges(r, None)[0])      # neighbours: the local cut reaches them
    pts = lambda s: (s, tuple(float(c) for c in demo.GEOM.chunk_center_nm([s])[0]))   # noqa: E731
    res = e.split([pts(a)], [pts(b)])
    assert len(res.added) == 2
    ra, rb = (int(x) for x in e.resolve([a, b]))
    assert ra != rb
    merged = e.merge(pts(a), pts(b))
    assert len(merged.added) == 1


def test_meshes_are_served_per_root(world):
    from ngllib.dataset import DatasetSpec
    from ngllib.simulator.em import Source, worker_mesh

    spec, _ = world
    src = Source(DatasetSpec(em_url=spec["em"], seg_url=spec["seg"], voxel_nm=demo.RES, mesh_url=None))
    v, vn, f, _full = worker_mesh(src, str(demo.root_id(1)), 0)
    assert len(v) > 100 and len(f) > 100 and len(vn) == len(v)
    lo, hi = v.min(axis=0), v.max(axis=0)
    ext = np.asarray(demo.SHAPE) * np.asarray(demo.RES)
    assert (lo >= -1).all() and (hi <= ext + 1).all()          # in nm, inside the volume


def test_file_names_are_portable(world):
    from pathlib import Path

    spec, _ = world
    names = [p.name for p in Path(spec["graph_tables"]).parent.rglob("*")]
    assert names and not [n for n in names if set(n) & set(':*?"<>|')]   # invalid on Windows
