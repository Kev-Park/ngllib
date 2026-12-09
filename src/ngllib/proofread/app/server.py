"""Local web server for the proofreading viewer: static front end + one WebSocket.

Standard library only (no web framework to install on a proofreader's
machine). Bound to loopback by default; the WebSocket accepts only pages
served from this same origin, so a website open in another tab cannot drive
the viewer.

Wire format on the socket:
  client -> server  text JSON: input events, commands, acks (see viewer.Viewer._handle)
  server -> client  text JSON {"t": "ui", ...} snapshots, and binary frames:
                    [1 byte name length][name][4 byte seq][4 float64: view centre nm
                    x, y, z and nm per pixel][JPEG], all big-endian
"""

from __future__ import annotations

import base64
import hashlib
import http.server
import json
import logging
import mimetypes
import os
import socket
import socketserver
import struct
import threading
from pathlib import Path
from typing import Any

from .viewer import DATASETS, Viewer

logger = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


class WebSocket:
    """Server side of RFC 6455, enough for one browser client: text and binary
    messages, fragmentation, ping/pong, close."""

    def __init__(self, sock: socket.socket, rfile):
        self.sock = sock
        self.rfile = rfile
        self._send_lock = threading.Lock()
        self.closed = False

    def _send(self, opcode: int, payload: bytes) -> None:
        n = len(payload)
        if n < 126:
            head = struct.pack("!BB", 0x80 | opcode, n)
        elif n < 65536:
            head = struct.pack("!BBH", 0x80 | opcode, 126, n)
        else:
            head = struct.pack("!BBQ", 0x80 | opcode, 127, n)
        with self._send_lock:
            if self.closed:
                return
            try:
                self.sock.sendall(head + payload)
            except OSError:
                self.closed = True

    def send_text(self, text: str) -> None:
        self._send(0x1, text.encode("utf-8"))

    def send_binary(self, data: bytes) -> None:
        self._send(0x2, data)

    def _read(self, n: int) -> bytes:
        buf = self.rfile.read(n)
        if buf is None or len(buf) < n:
            raise ConnectionError("socket closed")
        return buf

    def recv(self) -> str | bytes | None:
        """The next whole message, or None once the peer closed."""
        parts, kind = [], None
        while True:
            b1, b2 = self._read(2)
            fin, opcode = b1 & 0x80, b1 & 0x0F
            n = b2 & 0x7F
            if n == 126:
                n = struct.unpack("!H", self._read(2))[0]
            elif n == 127:
                n = struct.unpack("!Q", self._read(8))[0]
            mask = self._read(4) if b2 & 0x80 else None
            data = self._read(n) if n else b""
            if mask:
                data = bytes(c ^ mask[i % 4] for i, c in enumerate(data)) if n < 64 else _unmask(data, mask)
            if opcode == 0x8:                       # close
                self._send(0x8, data[:2])
                self.closed = True
                return None
            if opcode == 0x9:                       # ping
                self._send(0xA, data)
                continue
            if opcode == 0xA:                       # pong
                continue
            if opcode in (0x1, 0x2):
                kind = opcode
            parts.append(data)
            if fin:
                msg = b"".join(parts)
                return msg.decode("utf-8") if kind == 0x1 else msg

    def close(self) -> None:
        self._send(0x8, struct.pack("!H", 1000))
        self.closed = True


def _unmask(data: bytes, mask: bytes) -> bytes:
    import numpy as np

    arr = np.frombuffer(data, dtype=np.uint8)
    m = np.frombuffer(mask * (len(data) // 4 + 1), dtype=np.uint8)[:len(data)]
    return (arr ^ m).tobytes()


class App:
    """The running viewer plus its one connected client."""

    def __init__(self, viewer_kwargs: dict[str, Any]):
        self.viewer_kwargs = viewer_kwargs
        self.viewer: Viewer | None = None
        self.client: WebSocket | None = None
        self._lock = threading.Lock()
        self.allowed_hosts: set[str] = set()

    def start_viewer(self, **overrides) -> None:
        with self._lock:
            if self.viewer is not None:
                self.viewer.stop()
            self.viewer_kwargs.update(overrides)
            self.viewer = Viewer(**self.viewer_kwargs)
            self.viewer.sink = self._sink
            self.viewer.start()

    def _sink(self, kind: str, payload) -> None:
        ws = self.client
        if ws is None or ws.closed:
            return
        if kind == "frame":
            name, seq, jpeg, view = payload
            nb = name.encode()
            ws.send_binary(bytes([len(nb)]) + nb + struct.pack("!I4d", seq, *view) + jpeg)
        else:
            ws.send_text(json.dumps({"t": "ui", **payload}, default=str))

    def serve_client(self, ws: WebSocket) -> None:
        old, self.client = self.client, ws
        if old is not None and not old.closed:
            old.close()
        v = self.viewer
        if v is not None:
            v.post({"t": "hello"})
            if v.error:
                ws.send_text(json.dumps({"t": "ui", "error": v.error}))
        while True:
            try:
                msg = ws.recv()
            except (ConnectionError, OSError):
                break
            if msg is None:
                break
            if isinstance(msg, bytes):
                continue
            try:
                m = json.loads(msg)
            except ValueError:
                continue
            if m.get("t") == "switch_dataset":
                name = m.get("dataset")
                if name in DATASETS:
                    self.start_viewer(dataset=name, state=None)
                    self.viewer.post({"t": "hello"})
                continue
            if self.viewer is not None:
                self.viewer.post(m)
        if self.client is ws:
            self.client = None


def make_handler(app: App):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # noqa: D102 - quiet
            logger.debug("http: " + fmt, *args)

        def _origin_ok(self) -> bool:
            """Same-origin only, and only under a loopback (or explicitly
            allowed) host name -- the latter defeats DNS rebinding, where a
            hostile name resolves to 127.0.0.1 and would otherwise be
            'same-origin'."""
            host = self.headers.get("Host", "")
            name = host.rsplit(":", 1)[0] if not host.endswith("]") else host
            if name not in ("127.0.0.1", "localhost", "[::1]") and name not in app.allowed_hosts:
                return False
            origin = self.headers.get("Origin")
            return origin is None or origin == f"http://{host}"

        def do_GET(self):  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/ws":
                return self._websocket()
            if path == "/api/health":
                v = app.viewer
                body = json.dumps({"ok": v is not None and v.ready.is_set() and not v.error,
                                   "error": v.error if v else None}).encode()
                return self._reply(200, body, "application/json")
            if path in ("/", ""):
                path = "/index.html"
            f = (STATIC / path.lstrip("/")).resolve()
            if STATIC.resolve() not in f.parents or not f.is_file():
                return self._reply(404, b"not found", "text/plain")
            ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
            return self._reply(200, f.read_bytes(), ctype)

        def do_POST(self):  # noqa: N802
            if not self._origin_ok():
                return self._reply(403, b"forbidden", "text/plain")
            n = int(self.headers.get("Content-Length", "0") or 0)
            body = self.rfile.read(n) if n else b""
            if self.path == "/api/token":
                try:
                    token = json.loads(body).get("token", "").strip()
                except ValueError:
                    token = ""
                if not token:
                    return self._reply(400, b"no token", "text/plain")
                path = save_cave_token(token)
                app.start_viewer()
                return self._reply(200, json.dumps({"saved": str(path)}).encode(), "application/json")
            return self._reply(404, b"not found", "text/plain")

        def _reply(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _websocket(self) -> None:
            if (self.headers.get("Upgrade", "").lower() != "websocket"
                    or not self.headers.get("Sec-WebSocket-Key")):
                return self._reply(400, b"websocket upgrade expected", "text/plain")
            if not self._origin_ok():
                return self._reply(403, b"forbidden origin", "text/plain")
            accept = base64.b64encode(hashlib.sha1(
                (self.headers["Sec-WebSocket-Key"] + WS_GUID).encode()).digest()).decode()
            self.send_response(101, "Switching Protocols")
            self.send_header("Upgrade", "websocket")
            self.send_header("Connection", "Upgrade")
            self.send_header("Sec-WebSocket-Accept", accept)
            self.end_headers()
            self.wfile.flush()
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.close_connection = True
            app.serve_client(WebSocket(self.connection, self.rfile))

    return Handler


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"     # on Windows it lets two servers share a port


def save_cave_token(token: str) -> Path:
    """Write the token where CloudVolume and caveclient look for it."""
    path = Path(os.path.expanduser("~/.cloudvolume/secrets/cave-secret.json"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"token": token}))
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return path


def serve(host: str = "127.0.0.1", port: int = 8765, *, allowed_hosts=(),
          **viewer_kwargs) -> tuple[Server, App]:
    """Start the viewer and the server (in a background thread); returns both.
    `allowed_hosts` adds host names (beyond loopback) the page may be served
    under, e.g. a machine name when binding 0.0.0.0 on a trusted network."""
    app = App(viewer_kwargs)
    app.allowed_hosts = set(allowed_hosts)
    srv = Server((host, port), make_handler(app))
    app.start_viewer()
    threading.Thread(target=srv.serve_forever, name="viewer-http", daemon=True).start()
    return srv, app
