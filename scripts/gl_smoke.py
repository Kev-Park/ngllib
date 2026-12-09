"""Offscreen OpenGL smoke test for the viewer's 3D pane on this machine.

Creates the MeshRenderer context the viewer would, draws a cube and checks it
covers pixels. Prints the GL renderer. Exit 1 if `--require` and GL fails;
without it, a missing GL is reported (the viewer then runs 2D-only).

    python scripts/gl_smoke.py [--require]
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require", action="store_true")
    args = ap.parse_args()
    from ngllib.simulator.render3d import MeshRenderer

    try:
        r = MeshRenderer(160, 120)
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"gl": None, "error": f"{type(e).__name__}: {e}"}))
        return 1 if args.require else 0
    s = 1000.0
    v = np.array([[x, y, z] for x in (-s, s) for y in (-s, s) for z in (-s, s)], np.float32)
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], np.uint32)
    r.load_mesh("1", v, f)
    img = r.render("1", np.zeros(3), (0.0, 0.0, 0.0, 1.0), 8000.0, (1.0, 0.5, 0.0), axis_lines=False)
    r.resize(200, 100)
    img2 = r.render("1", np.zeros(3), (0.0, 0.0, 0.0, 1.0), 8000.0, (1.0, 0.5, 0.0), axis_lines=False)
    covered = float((img.max(axis=2) > 8).mean())
    out = {"gl": r.ctx.info.get("GL_RENDERER"), "version": r.ctx.version_code,
           "covered": round(covered, 3), "resized": list(img2.shape)}
    print(json.dumps(out))
    ok = 0.002 < covered < 0.999 and img2.shape == (100, 200, 3)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
