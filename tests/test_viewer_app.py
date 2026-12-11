"""Unit tests of the proofreading viewer's pure parts (no GPU, no network)."""

from __future__ import annotations

import base64
import http.client
import json
import math
import os
import socket
import struct
import threading

import numpy as np
import pytest

from ngllib.proofread.app import slices
from ngllib.proofread.app.server import App, Server, WebSocket, make_handler
from ngllib.proofread.app.slices import AXES, Scale, tile_shape
from ngllib.proofread.app.viewer import Pane, Viewer, default_settings, quat_axis, quat_mat, snap_quat


# ---------------------------------------------------------------- tiles

class FakeVolume:
    """CloudVolume-like slicing over a known array: value = x*1e6 + y*1e3 + z."""

    def __getitem__(self, sl):
        xs, ys, zs = (np.arange(s.start, s.stop) for s in sl)
        a = xs[:, None, None] * 1_000_000 + ys[None, :, None] * 1_000 + zs[None, None, :]
        return a[..., None].astype(np.uint64)


@pytest.mark.parametrize("axis", ["xy", "xz", "yz"])
def test_fetch_tile_rows_are_v_cols_are_u(monkeypatch, axis):
    monkeypatch.setattr(slices, "_volume", lambda url, kind, mip: FakeVolume())
    u, v, w = AXES[axis]
    pal, idx = slices.fetch_tile("x", "segmentation", 0, axis, 7, 1, 2, (4, 3))
    ids = pal[idx]
    assert ids.shape == (3, 4)                     # rows = v, cols = u
    for r in range(3):
        for c in range(4):
            xyz = [0, 0, 0]
            xyz[u] = 1 * 4 + c
            xyz[v] = 2 * 3 + r
            xyz[w] = 7
            assert ids[r, c] == xyz[0] * 1_000_000 + xyz[1] * 1_000 + xyz[2]


def test_fetch_tile_image_is_uint8(monkeypatch):
    class Img:
        def __getitem__(self, sl):
            return np.full((4, 4, 1, 1), 300, dtype=np.uint16)
    monkeypatch.setattr(slices, "_volume", lambda url, kind, mip: Img())
    t = slices.fetch_tile("x", "image", 1, "xy", 0, 0, 0, (4, 4))
    assert t.dtype == np.uint8 and t.max() == 255


def test_tile_shape_keeps_nm_extent_square():
    assert tile_shape((8, 8, 40), 0, 1) == (256, 256)
    su, sv = tile_shape((8, 8, 40), 0, 2)
    assert su == 256 and abs(sv * 40 - 256 * 8) / (256 * 8) < 0.5


class FakeFuture:
    def __init__(self, value):
        self.value = value

    def done(self):
        return True

    def cancelled(self):
        return False

    def cancel(self):
        return False

    def result(self):
        return self.value


class FakePool:
    def __init__(self):
        self.calls = []

    def submit(self, fn, *args):
        self.calls.append(args)
        if fn is slices.fetch_tiles:
            return FakeFuture([np.zeros((2, 2), np.uint8) for _ in args[5]])
        return FakeFuture(np.zeros((2, 2), np.uint8))


def test_tile_cache_caps_inflight_and_evicts():
    pool = FakePool()
    cache = slices.TileCache(pool, {"image": ("u", "image")}, budget_bytes=4 * 3, max_inflight=2)
    keys = [("image", 0, "xy", i, 0, 0, (2, 2)) for i in range(5)]     # five sections: five fetches
    cache.want(keys)
    assert len(pool.calls) == 2
    assert len(cache.poll()) == 2
    cache.want(keys)
    cache.poll()
    assert cache._bytes <= 12 and sum(cache.has(k) for k in keys) == 3


# ---------------------------------------------------------------- viewer geometry

def bare_viewer():
    v = Viewer.__new__(Viewer)
    v._missing = {}
    v.voxel_nm = np.array([4.0, 4.0, 40.0])
    v.canonical_nm = 4.0
    v.state = {"position": [1000.5, 2000.5, 30.5], "crossSectionScale": 1.7,
               "settings": default_settings()}
    v._mip_offset = {"image": 1, "segmentation": 0}
    v.scales = {"image": [Scale((8.0, 8.0, 40.0), (0, 0, 0), (10 ** 6, 10 ** 6, 10 ** 4)),
                          Scale((16.0, 16.0, 40.0), (0, 0, 0), (10 ** 6, 10 ** 6, 10 ** 4))]}
    return v


@pytest.mark.parametrize("axis", ["xy", "xz", "yz"])
def test_plan_covers_every_pixel_once(axis):
    v = bare_viewer()
    pane = Pane(axis)
    pane.css = (333, 211)
    W, H = pane.px
    cover = np.zeros((H, W), int)
    plan, shp = v._plan("image", 0, pane, v.pos_nm(), W, H)
    for key, rr, cc, lv, lu in plan:
        cover[rr, cc] += 1
        assert key[1] == 1                       # level 0 of the image is mip 1
        assert lv.min() >= 0 and lv.max() < shp[1] and lu.min() >= 0 and lu.max() < shp[0]
    assert (cover == 1).all()


def test_level_choice_has_a_voxel_per_pixel():
    v = bare_viewer()
    pane = Pane("xy")
    v.state["crossSectionScale"] = 2.0          # 8 nm per px -> the 8 nm scale
    assert v._level("image", pane) == 0
    v.state["crossSectionScale"] = 5.0          # 20 nm per px -> 16 nm
    assert v._level("image", pane) == 1


def test_slice_world_round_trip():
    v = bare_viewer()
    pane = Pane("xz")
    pane.css = (400, 300)
    p = v.slice_world_nm(pane, 200, 150)
    assert np.allclose(p, v.pos_nm())
    q = v.slice_world_nm(pane, 210, 150)
    assert math.isclose(q[0] - p[0], 10 * 1.7 * 4.0)


def test_rotated_sections_map_screen_and_world_both_ways():
    v = bare_viewer()
    assert not v.oblique()
    v.state["crossSectionOrientation"] = [0.0, 0.0, 0.0, -1.0]       # also the identity
    assert not v.oblique()
    v.state["crossSectionOrientation"] = quat_axis((1 / math.sqrt(2), 1 / math.sqrt(2), 0.0), 0.4)
    assert v.oblique()
    for axis in ("xy", "xz", "yz"):
        pane = Pane(axis)
        pane.css = (320, 240)
        U, V, N = v.basis(pane)
        assert np.allclose(np.array([U, V, N]) @ np.array([U, V, N]).T, np.eye(3))
        for x, y in ((0, 0), (160, 120), (300, 17)):
            q = v.slice_screen(pane, v.slice_world_nm(pane, x, y))
            assert q is not None and np.allclose(q, (x, y))
        off = v.slice_world_nm(pane, 10, 10) + N * 30.0          # beyond half a section
        assert v.slice_screen(pane, off) is None


def test_rotated_section_samples_each_point_from_its_own_xy_tile():
    v = bare_viewer()
    v.state["crossSectionOrientation"] = quat_axis((1.0, 0.0, 0.0), 0.5)   # tilts through z
    pane = Pane("xy")
    pane.css = (200, 150)
    U, V, _ = v.basis(pane)
    xs, ys = np.meshgrid(np.arange(200) - 100.0, np.arange(150) - 75.0)
    world = (v.pos_nm() + (xs.reshape(-1, 1) * U + ys.reshape(-1, 1) * V) * 1.7 * 4.0)
    groups = v._oblique_groups("image", 0, world)
    seen = np.zeros(len(world), int)
    res = np.array([8.0, 8.0, 40.0])
    for key, pix, rows, cols in groups:
        layer, mip, axis, z, tu, tv, shp = key
        assert (layer, mip, axis) == ("image", 1, "xy")
        seen[pix] += 1
        vox = np.floor(world[pix] / res).astype(int)
        assert (vox[:, 2] == z).all()
        assert (vox[:, 0] == tu * shp[0] + cols).all() and (vox[:, 1] == tv * shp[1] + rows).all()
    assert (seen == 1).all()
    assert len({k[3] for k, *_ in groups}) > 3                   # it really crosses sections


def test_snap_quat_is_axis_aligned():
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = rng.normal(size=4)
        m = quat_mat(snap_quat(list(q / np.linalg.norm(q))))
        assert np.allclose(np.abs(m).sum(axis=0), 1, atol=1e-6)
        assert np.isclose(np.linalg.det(m), 1, atol=1e-6)


def test_orthographic_matches_perspective_at_the_target_plane():
    from ngllib.simulator.camera import projection_camera

    pos = np.array([1000.0, 2000.0, 3000.0])
    q = [0.1, -0.2, 0.05, 0.97]
    scale = 5000.0
    r = quat_mat(q)
    up = pos - r[:, 1] * scale / 2           # screen-up edge of the view through the target
    for ortho in (False, True):
        view, proj = projection_camera(pos, q, scale, 400, 300, orthographic=ortho)
        for p, want in ((pos, 0.0), (up, 1.0)):
            c = proj @ view @ np.append(p, 1.0)
            assert math.isclose(c[1] / c[3], want, abs_tol=1e-6)
    # orthographic: depth does not change the size
    view, proj = projection_camera(pos, q, scale, 400, 300, orthographic=True)
    behind = up + r[:, 2] * 1000.0
    c = proj @ view @ np.append(behind, 1.0)
    assert math.isclose(c[1] / c[3], 1.0, abs_tol=1e-6)


# ---------------------------------------------------------------- server

def _masked(opcode, payload, fin=True):
    mask = os.urandom(4)
    n = len(payload)
    head = bytes([(0x80 if fin else 0) | opcode])
    if n < 126:
        head += bytes([0x80 | n])
    elif n < 65536:
        head += bytes([0x80 | 126]) + struct.pack("!H", n)
    else:
        head += bytes([0x80 | 127]) + struct.pack("!Q", n)
    return head + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload))


def test_websocket_messages_both_ways():
    a, b = socket.socketpair()
    ws = WebSocket(a, a.makefile("rb"))
    big = os.urandom(70000)
    data = (_masked(0x1, b"hello") + _masked(0x2, big)
            + _masked(0x1, b"frag", fin=False) + _masked(0x0, b"ment") + _masked(0x8, b"\x03\xe8"))
    # From another thread: macOS socketpair buffers hold a few KB, so one
    # thread writing 70 KB before reading deadlocks there.
    threading.Thread(target=b.sendall, args=(data,), daemon=True).start()
    assert ws.recv() == "hello"
    assert ws.recv() == big
    assert ws.recv() == "fragment"
    assert ws.recv() is None and ws.closed
    assert b.recv(4, socket.MSG_WAITALL) == b"\x88\x02\x03\xe8"     # close echoed
    out = WebSocket(a, a.makefile("rb"))
    out.send_binary(b"x" * 300)
    f = b.recv(4 + 300, socket.MSG_WAITALL)
    assert f[0] == 0x82 and f[1] == 126 and struct.unpack("!H", f[2:4])[0] == 300


@pytest.fixture
def server():
    app = App({})
    srv = Server(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv, app
    srv.shutdown()


def _ws_handshake(port, host, origin):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.putrequest("GET", "/ws", skip_host=True)
    c.putheader("Host", host)
    c.putheader("Upgrade", "websocket")
    c.putheader("Connection", "Upgrade")
    c.putheader("Sec-WebSocket-Key", base64.b64encode(os.urandom(16)).decode())
    c.putheader("Sec-WebSocket-Version", "13")
    if origin:
        c.putheader("Origin", origin)
    c.endheaders()
    return c.getresponse().status


def test_server_serves_the_page_and_guards_the_socket(server):
    srv, app = server
    port = srv.server_address[1]
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request("GET", "/")
    r = c.getresponse()
    assert r.status == 200 and b"app.js" in r.read()
    c.request("GET", "/../server.py")
    assert c.getresponse().status == 404
    host = f"127.0.0.1:{port}"
    assert _ws_handshake(port, host, f"http://{host}") == 101
    assert _ws_handshake(port, host, "http://evil.example") == 403
    # DNS rebinding: a hostile name pointed at 127.0.0.1 is same-origin with itself
    assert _ws_handshake(port, f"evil.example:{port}", f"http://evil.example:{port}") == 403
    app.allowed_hosts = {"lab-pc"}
    assert _ws_handshake(port, f"lab-pc:{port}", f"http://lab-pc:{port}") == 101


def test_server_health_without_a_viewer(server):
    srv, _ = server
    c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=5)
    c.request("GET", "/api/health")
    assert json.loads(c.getresponse().read())["ok"] is False


def test_saved_states_get_settings_added_since():
    from ngllib.proofread.app.viewer import merge_settings

    old = {"image": {"opacity": 0.5}, "segmentation": {"selectedAlpha": 0.9}, "showSlices": False}
    got = merge_settings(old)
    assert got["image"] == {"visible": True, "opacity": 0.5}
    assert got["segmentation"]["selectedAlpha"] == 0.9 and got["showSlices"] is False
    assert got["segmentation"]["pathColor"] == default_settings()["segmentation"]["pathColor"]
    assert got["annotation"] == default_settings()["annotation"]


def test_integer_blend_matches_float_blend():
    from ngllib.proofread.app.viewer import _blend

    rng = np.random.default_rng(1)
    gray = rng.integers(0, 256, (37, 53), dtype=np.uint8)
    rgb = [np.zeros((1, 3), np.float32), rng.uniform(0, 1, (9, 3)).astype(np.float32)]
    alpha = [np.zeros(1, np.float32), rng.choice([0.0, 0.3, 0.5, 1.0], 9).astype(np.float32)]
    premul = [c * (255.0 * a)[:, None] for c, a in zip(rgb, alpha)]
    gidx = rng.integers(0, 10, gray.shape).astype(np.int32)
    a = np.concatenate(alpha)[gidx]
    want = np.concatenate(premul)[gidx] + (gray * (1 - a))[..., None]
    got = _blend(gray, gidx, premul, alpha)
    assert got.dtype == np.uint8 and got.shape == gray.shape + (3,)
    assert np.abs(got.astype(np.float64) - want).max() < 3.0
    assert np.array_equal(_blend(gray.ravel(), gidx.ravel(), premul, alpha), got.reshape(-1, 3))


def test_mesh_resolution_setting_picks_the_level():
    from types import SimpleNamespace

    v = bare_viewer()
    calls = []
    resident = set()
    v.gl = SimpleNamespace(has_mesh=lambda m: m in resident)
    v._mesh_pool = SimpleNamespace(submit=lambda fn, src, mid, lod: calls.append((mid, lod)) or object())
    v.edits = SimpleNamespace(is_local=lambda s: False)
    v.source = None
    v._mesh_futs, v._mesh_failed, v._mesh_coarse, v._mesh_level = {}, {}, set(), {}

    def submit(mid, force=False):
        v._mesh_futs.clear()
        calls.clear()
        v._submit_mesh(mid, force=force)
        return calls[0][1] if calls else None
    seg = v.state["settings"]["segmentation"]
    assert submit("5") == 2                      # first shown at the coarsest level
    resident.add("5")
    v._mesh_level["5"] = 2
    assert submit("5") == 0                      # then refined to full
    seg["meshResolution"] = "coarse"
    assert submit("5") == 1                      # coarse setting: refined to the coarse level only
    v._mesh_level["5"] = 1
    assert submit("5") is None                   # ... where it stays
    v._mesh_level["5"] = 0
    assert submit("5", force=True) == 1          # a resident full mesh is swapped down
    seg["meshResolution"] = "full"
    assert submit("5") is None                   # full and resident: nothing to do
    resident.discard("5")                        # evicted from the GPU: starts over
    assert submit("5") == 2


def test_slow_panes_are_held_back_only_while_input_drives_another():
    v = bare_viewer()
    v.state["layout"] = "4panel"
    v.panes = {n: Pane(n) for n in ("xy", "xz", "yz", "3d")}
    v._dirty = {"xy", "xz", "yz", "3d"}
    now = 100.0
    v._last_input, v._input_pane = now - 0.05, "xy"
    for p in v.panes.values():
        p.last_frame = now - 0.05
    v.perf = {"xy": 8, "xz": 8, "yz": 8, "3d": 8}          # fast machine: every pane every frame
    assert not any(v._defer(n, now) for n in v.panes)
    v.perf = {"xy": 20, "xz": 15, "yz": 15, "3d": 17}      # slow CPU: the driven pane keeps its rate
    assert not v._defer("xy", now) and v._defer("xz", now) and v._defer("3d", now)
    v.panes["xz"].last_frame = now - 0.3                   # held-back panes still update ~5/s
    assert not v._defer("xz", now)
    v._input_pane = None                                   # keys: no pane to favour
    assert not v._defer("yz", now)
    v._last_input = now - 1.0                              # input paused: everything catches up
    v._input_pane = "xy"
    assert not any(v._defer(n, now) for n in v.panes)


def test_a_pane_never_cancels_another_panes_queued_tiles():
    from concurrent.futures import Future

    class QueuedPool:                      # every fetch stays queued, so cancel() succeeds
        def submit(self, fn, *args):
            return Future()

    cache = slices.TileCache(QueuedPool(), {"image": ("u", "image")}, max_inflight=8)
    xy = [("image", 0, "xy", 0, i, 0, (2, 2)) for i in range(2)]
    xz = [("image", 0, "xz", 0, i, 0, (2, 2)) for i in range(2)]
    cache.want(xy, "xy")
    cache.want(xz, "xz")                   # another pane draws: xy's tiles stay in flight
    assert cache.pending() == 4
    cache.want(xy[:1], "xy")               # xy moved on: only its own stale tile goes
    assert cache.pending() == 3 and xy[1] not in cache._futs
    cache.want(xy[:1], "xz")               # shared by both panes: xz's others go, the shared one stays
    cache.want([], "xy")
    assert list(cache._futs) == [xy[0]]
    cache.want([], "xz")
    assert cache.pending() == 0


def test_an_owner_left_out_at_the_cap_is_listed_as_starved():
    from concurrent.futures import Future

    class QueuedPool:
        def submit(self, fn, *args):
            return Future()

    cache = slices.TileCache(QueuedPool(), {"image": ("u", "image")}, max_inflight=2)
    xy = [("image", 0, "xy", i, 0, 0, (2, 2)) for i in range(2)]       # two sections each: two fetches
    xz = [("image", 0, "xz", i, 0, 0, (2, 2)) for i in range(2)]
    cache.want(xy, "xy")
    cache.want(xz, "xz")
    assert cache.starved == {"xz"} and not cache.has_room()
    cache.want([], "xy")                     # xy's tiles go: there is room, and xz asks again
    assert cache.has_room()
    cache.want(xz, "xz", spare=1)            # a fetch that can wait leaves a slot free
    assert cache.pending() == 1 and cache.starved == {"xz"}
    cache.want(xz, "xz")
    assert cache.pending() == 2 and not cache.starved


def test_disk_cache_is_off_by_default_and_round_trips(tmp_path, monkeypatch):
    from ngllib.proofread import cache

    monkeypatch.delenv("NGL_APP_CACHE_DIR", raising=False)
    assert cache.path("tiles", "u", 0, "xy") is None and cache.load(None) is None
    cache.save(None, a=np.zeros(2))                       # a no-op
    monkeypatch.setenv("NGL_APP_CACHE_DIR", str(tmp_path))
    p = cache.path("tiles", "u", 0, "xy", 12, "3_4")
    assert cache.load(p) is None
    cache.save(p, compressed=True, pal=np.arange(3, dtype=np.uint64), idx=np.ones((2, 2), np.uint16))
    got = cache.load(p)
    assert got["pal"].tolist() == [0, 1, 2] and got["idx"].dtype == np.uint16
    assert not [f for f in tmp_path.rglob("*.tmp")]
    assert cache.path("tiles", "other", 0, "xy", 12, "3_4") != p      # keyed by source


def test_a_cached_tile_needs_no_volume(tmp_path, monkeypatch):
    from ngllib.proofread import cache

    monkeypatch.setenv("NGL_APP_CACHE_DIR", str(tmp_path))
    tile = np.arange(16, dtype=np.uint8).reshape(4, 4)
    cache.save(cache.path("tiles", "image:nowhere://x", 0, "xy", 7, "1_2_4x4"), a=tile)
    got = slices.fetch_tile("nowhere://x", "image", 0, "xy", 7, 1, 2, (4, 4))
    assert np.array_equal(got, tile)


def test_new_tiles_of_a_section_are_one_fetch():
    pool = FakePool()
    cache = slices.TileCache(pool, {"image": ("u", "image")}, max_inflight=1)
    view = [("image", 0, "xy", 7, tu, tv, (2, 2)) for tv in range(2) for tu in range(3)]
    cache.want(view, "xy")
    assert len(pool.calls) == 1 and pool.calls[0][5] == [(k[4], k[5]) for k in view]   # one task under a cap of one
    assert len(cache.waitables()) == 1 and cache.pending() == 6
    assert len(cache.poll()) == 6 and all(cache.has(k) for k in view)
    cache.want(view + [("image", 0, "xy", 7, 3, 0, (2, 2))], "xy")                     # a pan: only the new tile
    assert len(pool.calls) == 2 and len(pool.calls[1]) == 8                            # fetch_tile's arguments


def test_batched_tiles_equal_single_ones(monkeypatch):
    vol = np.random.default_rng(0).integers(0, 255, (16, 12, 3, 1)).astype(np.uint8)
    monkeypatch.setattr(slices, "_volume", lambda url, kind, mip: vol)
    monkeypatch.delenv("NGL_APP_CACHE_DIR", raising=False)
    for axis, shape, tiles in (("xy", (4, 4), [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)]),   # a new view
                               ("xy", (4, 4), [(0, 0), (1, 0), (2, 0), (3, 0), (3, 1), (3, 2)]),   # an L from a diagonal pan
                               ("xz", (4, 1), [(1, 0), (2, 1)])):
        got = slices.fetch_tiles("u", "image", 0, axis, 1, tiles, shape)
        for (tu, tv), tile in zip(tiles, got):
            assert np.array_equal(tile, slices.fetch_tile("u", "image", 0, axis, 1, tu, tv, shape))
    pal, idx = slices.fetch_tiles("u", "segmentation", 0, "xy", 1, [(0, 0), (1, 0)], (4, 4))[1]
    one = slices.fetch_tile("u", "segmentation", 0, "xy", 1, 1, 0, (4, 4))
    assert np.array_equal(pal[idx], one[0][one[1]])


def test_strict_mesh_budget_evicts_and_releases_storage():
    from collections import OrderedDict

    from ngllib.simulator.render3d import MeshRenderer

    class Buf:
        def __init__(self):
            self.size = 1024

        def orphan(self, n):
            self.size = n

        def write(self, data):
            assert len(data) <= self.size

    class Ctx:
        def buffer(self, reserve):
            return Buf()

        def vertex_array(self, *a, **k):
            return object()

    r = MeshRenderer.__new__(MeshRenderer)          # the slot pool alone: no GL
    r.ctx, r.prog = Ctx(), None
    r._budget, r._n_slots, r._strict = 3000 * 40, 8, True
    r._free, r._slots, r._vaos = [], [], OrderedDict()
    tri = np.asarray([[0, 1, 2]], dtype="i4")

    def mesh(n):                                    # n vertices -> 24 n bytes of vertex storage
        return np.zeros((n, 3), "f4"), tri

    for k in range(4):
        r.load_mesh(str(k), *mesh(1000), normals=np.zeros((1000, 3), "f4"))
    assert list(r._vaos) == ["0", "1", "2", "3"] and r._vao_bytes <= r._budget      # 4 x ~24 KB fit in 120 KB
    r.load_mesh("big", *mesh(3000), normals=np.zeros((3000, 3), "f4"))              # 72 KB: the oldest give way
    assert "big" in r._vaos and r._vao_bytes <= r._budget and "0" not in r._vaos
    freed = [sl for sl in r._slots if sl["vcap"] == 1024]
    assert freed and all(sl["vbo"].size == 1024 for sl in freed)                    # storage given back
    n_slots = len(r._slots)
    r.load_mesh("next", *mesh(500), normals=np.zeros((500, 3), "f4"))
    assert len(r._slots) == n_slots                                                 # an emptied slot is reused
    r.load_mesh("huge", *mesh(9000), normals=np.zeros((9000, 3), "f4"))             # alone over the budget: kept
    assert list(r._vaos) == ["huge"]
