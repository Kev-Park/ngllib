"""Run the proofreading viewer:  python -m ngllib.proofread.app [--dataset sandbox] ...

Opens the viewer in the default browser. Edits are sandboxed (local) unless
`--edits remote`, which writes to the server and is only allowed on FlyWire's
Sandbox dataset. `--record DIR` keeps every input, state change and edit
(JSONL), plus the frames with `--record-frames`.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
import webbrowser


def main(argv=None) -> None:
    from .server import serve
    from .viewer import DATASETS

    ap = argparse.ArgumentParser(prog="python -m ngllib.proofread.app", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="public", choices=sorted(DATASETS))
    ap.add_argument("--edits", default="local", choices=("local", "remote"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765, help="0 picks a free port")
    ap.add_argument("--allow-host", action="append", default=[],
                    help="extra host name the page may be served under (with --host 0.0.0.0)")
    ap.add_argument("--state", help="JSON file with a starting viewer state")
    ap.add_argument("--record", help="directory for the session recording")
    ap.add_argument("--record-frames", action="store_true", help="also keep every frame (JPEG)")
    ap.add_argument("--fetch-workers", type=int, default=None)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(name)s %(levelname)s %(message)s")

    state = None
    if args.state:
        with open(args.state, encoding="utf-8") as f:
            state = json.load(f)
    record = frames = None
    if args.record:
        os.makedirs(args.record, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        record = os.path.join(args.record, f"session-{stamp}.jsonl")
        if args.record_frames:
            frames = os.path.join(args.record, f"frames-{stamp}")
    srv, app = serve(args.host, args.port, allowed_hosts=args.allow_host, dataset=args.dataset,
                     edits=args.edits, state=state, record=record, record_frames=frames,
                     fetch_workers=args.fetch_workers)
    port = srv.server_address[1]
    url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '::') else args.host}:{port}/"
    print(f"Proofreading viewer: {url}", flush=True)
    if record:
        print(f"Recording to {record}", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
        if app.viewer is not None:
            app.viewer.stop()


if __name__ == "__main__":
    main()
