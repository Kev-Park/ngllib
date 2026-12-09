"""Smoke test of the proofreading app on this machine, without a browser.

Starts the server and engine as `python -m ngllib.proofread.app` does, then
checks the page and static files, opens the WebSocket as the page does, and
waits for the engine to answer: a UI snapshot (frames too, if the dataset is
readable) or a clear startup error such as a missing CAVE token. Exit 1 on a
crash, a hang, or a broken page / socket.

    python scripts/app_smoke.py [--dataset public] [--timeout 120]
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import socket
import struct
import sys
import time
import urllib.request


def ws_connect(host: str, port: int) -> socket.socket:
    s = socket.create_connection((host, port), timeout=10)
    key = base64.b64encode(os.urandom(16)).decode()
    s.sendall((f"GET /ws HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\n"
               f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
               f"Sec-WebSocket-Version: 13\r\nOrigin: http://{host}:{port}\r\n\r\n").encode())
    head = b""
    while b"\r\n\r\n" not in head:
        chunk = s.recv(1)
        if not chunk:
            raise ConnectionError("socket closed during the handshake")
        head += chunk
    if b" 101 " not in head.split(b"\r\n")[0]:
        raise ConnectionError(head.decode(errors="replace"))
    return s


def ws_send(s: socket.socket, text: str) -> None:
    data = text.encode()
    mask = os.urandom(4)
    n = len(data)
    head = bytes([0x81]) + (bytes([0x80 | n]) if n < 126 else bytes([0x80 | 126]) + struct.pack("!H", n))
    s.sendall(head + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(data)))


def _read(s: socket.socket, n: int) -> bytes:
    out = b""
    while len(out) < n:
        chunk = s.recv(n - len(out))
        if not chunk:
            raise ConnectionError("socket closed")
        out += chunk
    return out


def ws_recv(s: socket.socket):
    b0, b1 = _read(s, 2)
    n = b1 & 0x7F
    if n == 126:
        n = struct.unpack("!H", _read(s, 2))[0]
    elif n == 127:
        n = struct.unpack("!Q", _read(s, 8))[0]
    data = _read(s, n)
    op = b0 & 0x0F
    return op, data


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="public")
    ap.add_argument("--timeout", type=float, default=120)
    args = ap.parse_args()
    from ngllib.proofread.app.server import serve

    t0 = time.monotonic()
    srv, app = serve("127.0.0.1", 0, dataset=args.dataset)
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    report: dict = {"platform": sys.platform}
    try:
        page = urllib.request.urlopen(base + "/", timeout=10).read().decode()
        report["page"] = "app.js" in page
        js = urllib.request.urlopen(base + "/app.js", timeout=10).read()
        css = urllib.request.urlopen(base + "/app.css", timeout=10).read()
        report["static"] = len(js) > 1000 and len(css) > 100
        s = ws_connect("127.0.0.1", port)
        s.settimeout(5)
        ws_send(s, json.dumps({"t": "resize", "panes": {"xy": [320, 240], "3d": [320, 240]}, "scale": 1}))
        ws_send(s, json.dumps({"t": "hello"}))
        ui = error = None
        frames = {}
        while time.monotonic() - t0 < args.timeout:
            try:
                op, data = ws_recv(s)
            except socket.timeout:
                continue
            if op == 1:
                m = json.loads(data)
                if m.get("error"):
                    error = m["error"]
                    break
                ui = m
                report["gl"] = m.get("gl")
                report["gl_error"] = m.get("gl_error")
            elif op == 2:
                name = data[1:1 + data[0]].decode()
                frames[name] = frames.get(name, 0) + 1
                ws_send(s, json.dumps({"t": "ack", "pane": name}))
                if frames.get("xy", 0) >= 2 and frames.get("3d", 0) >= 1:
                    break
        report.update(ui=ui is not None, frames=frames, error=error,
                      health=json.loads(urllib.request.urlopen(base + "/api/health", timeout=10).read()),
                      seconds=round(time.monotonic() - t0, 1))
    finally:
        if app.viewer is not None:
            app.viewer.stop()
        srv.shutdown()
    report["tile"] = spawned_tile(args.dataset)
    print(json.dumps(report, default=str, indent=1))
    answered = bool(report.get("frames")) or bool(report.get("error"))
    ok = report.get("page") and report.get("static") and answered and report["tile"].get("ok")
    return 0 if ok else 1


def spawned_tile(dataset: str) -> dict:
    """An EM tile at the dataset's start view, fetched on a spawned worker
    process exactly as the viewer's tile pool does (spawn pools are where
    Windows and macOS differ from Linux). The EM needs no token."""
    import math
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    import numpy as np

    from ngllib.proofread.app.slices import fetch_tile, read_scales, tile_shape
    from ngllib.proofread.app.viewer import DATASETS

    spec = DATASETS[dataset]
    mip = spec.get("em_min_mip", 0)
    t0 = time.monotonic()
    try:
        res = read_scales(spec["em"], "image")[mip].resolution
        pos = np.asarray(spec["start"]["position"]) * np.asarray(spec["voxel_nm"])
        shp = tile_shape(res, 0, 1)
        tu = int(math.floor(pos[0] / res[0])) // shp[0]
        tv = int(math.floor(pos[1] / res[1])) // shp[1]
        w = int(math.floor(pos[2] / res[2]))
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
            tile = pool.submit(fetch_tile, spec["em"], "image", mip, "xy", w, tu, tv, shp).result(timeout=120)
        return {"ok": tile.shape == (shp[1], shp[0]) and float(tile.std()) > 5,
                "shape": list(tile.shape), "std": round(float(tile.std()), 1),
                "seconds": round(time.monotonic() - t0, 1)}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


if __name__ == "__main__":
    sys.exit(main())
