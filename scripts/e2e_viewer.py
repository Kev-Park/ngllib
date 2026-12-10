"""End-to-end test of the proofreading viewer through a real browser.

Starts the viewer server in-process, drives the page with Playwright like a
proofreader (mouse, wheel, keys, buttons), and checks what changes: frames,
the viewer state, segment lists, tool status lines, edits. Prints PASS/FAIL
per check, writes results JSON and screenshots to --out.

    PYTHONPATH=<ngllib>/src python scripts/e2e_viewer.py --out DIR [--dataset public]
"""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback

import numpy as np

RESULTS: list[dict] = []


def check(name, ok, **detail):
    RESULTS.append({"check": name, "ok": bool(ok), **detail})
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {json.dumps(detail, default=str)[:300]}", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", default="public")
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=950)
    args = ap.parse_args()
    # Dataset-specific fixtures: a segment id to add by hand, and two points
    # (voxels) near the start view for the CSV import.
    if args.dataset == "demo":
        from ngllib.proofread import demo
        known = str(demo.root_id(5))
        csv_pts = ((300, 280, 12), (310, 270, 13))
        z_typed = 20
    else:
        known = "720575940621039145"
        csv_pts = ((174300, 68300, 3862), (174400, 68200, 3863))
        z_typed = 3900
    os.makedirs(args.out, exist_ok=True)

    from playwright.sync_api import sync_playwright

    from ngllib.proofread.app.server import serve

    last_ui = {}
    srv, app = serve("127.0.0.1", 0, dataset=args.dataset, edits="local",
                     record=os.path.join(args.out, "session.jsonl"))
    orig_sink = app._sink

    def sink(kind, payload):
        if kind == "ui":
            last_ui.clear()
            last_ui.update(payload)
        orig_sink(kind, payload)
    app._sink = sink                    # engines started later (dataset switch) report here too
    app.viewer.sink = sink
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    t_start = time.monotonic()
    page_errors = []

    def ui():
        return dict(last_ui)

    def wait(cond, timeout=30.0, step=0.05):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            try:
                v = cond()
            except Exception:  # noqa: BLE001
                v = None
            if v:
                return v
            time.sleep(step)
        return None

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": args.width, "height": args.height}, has_touch=True)
        page.on("pageerror", lambda e: page_errors.append(str(e)))
        page.on("console", lambda m: page_errors.append(m.text) if m.type == "error" else None)
        page.set_default_timeout(10000)
        page.goto(url)

        def shot(name):
            page.screenshot(path=os.path.join(args.out, f"{len(RESULTS):02d}_{name}.png"))

        def box(name):
            return page.locator(f'.pane[data-pane="{name}"] canvas').bounding_box()

        def seq(name):
            return page.evaluate(f"(window.__viewer.panes['{name}']||{{}}).seq||0")

        def stats(name):
            return page.evaluate(f"""(() => {{
                const c = window.__viewer.panes['{name}'].canvas;
                const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
                let s = 0, s2 = 0, nz = 0, n = d.length / 4;
                for (let i = 0; i < d.length; i += 4) {{ const g = (d[i] + d[i+1] + d[i+2]) / 3; s += g; s2 += g*g; if (g > 8) nz++; }}
                const m = s / n; return {{mean: m, std: Math.sqrt(s2 / n - m*m), nonblack: nz / n, w: c.width, h: c.height}};
            }})()""")

        def stable(get, quiet=0.4, timeout=5):
            """The value once it has stopped changing (input still in flight
            would otherwise be read half-applied)."""
            last, since, t0 = get(), time.monotonic(), time.monotonic()
            while time.monotonic() - t0 < timeout:
                time.sleep(0.05)
                v = get()
                if v != last:
                    last, since = v, time.monotonic()
                elif time.monotonic() - since > quiet:
                    break
            return last

        def sandbox_multicut():
            """Multicut on FlyWire's Sandbox, where the split preview is the
            server's own cut (public data refuses it with a 401)."""
            if page.locator("#sidepanel.hidden").count():
                page.locator("#controls-btn").click()
            page.locator("#sp-tabs span", has_text="Graph").click()
            time.sleep(0.5)
            rs = sample_roots()
            root = max(rs, key=lambda r: len(rs[r])) if rs else None
            pts = rs.get(root, [])
            far = None
            if len(pts) >= 2:
                far = max(((p, q) for i, p in enumerate(pts) for q in pts[i + 1:]),
                          key=lambda pq: (pq[0][0] - pq[1][0]) ** 2 + (pq[0][1] - pq[1][1]) ** 2)
            if not (far and far[0][2] != far[1][2]):
                check("Sandbox: a segment with two supervoxels in view", False, roots=len(rs))
                return
            if root not in [s["id"] for s in ui()["segments"] if s["visible"]]:
                page.mouse.dblclick(far[0][0], far[0][1])
                wait(lambda: root in [s["id"] for s in ui()["segments"] if s["visible"]], 10)
            page.locator('button[title^="Set split point"]').click()
            wait(lambda: ui().get("tool") == "multicut", 5)
            for i, (group, p) in enumerate((("red", far[0]), ("blue", far[1]))):
                if ui()["proofread"]["multicut"]["active"] != group:
                    page.keyboard.press("g")
                    wait(lambda: ui()["proofread"]["multicut"]["active"] == group, 5)
                page.keyboard.down("Control")
                page.mouse.click(p[0], p[1])
                page.keyboard.up("Control")
                wait(lambda: len(ui()["proofread"]["multicut"][group]) == 1, 15)
            check("Sandbox: red and blue split points set",
                  all(len(ui()["proofread"]["multicut"][g]) == 1 for g in ("red", "blue")), status=status())
            before = stats("xy")
            if page.locator('button[title="Split preview"]').is_enabled():
                page.locator('button[title="Split preview"]').click()
            ok = wait(lambda: status().startswith("Split preview:") or "failed" in status(), 120)
            settle("xy")
            edits = app.viewer.edits
            check("Sandbox: split preview (FlyWire's server cut) tints the two pieces",
                  bool(ok) and "illegal" not in status() and "failed" not in status(), status=status(),
                  server_cut=getattr(edits, "server_cut", None), before=before, after=stats("xy"))
            shot("sandbox_preview")
            t0 = time.monotonic()
            if page.locator('button[title="Perform Multi-Cut"]').is_enabled():
                page.locator('button[title="Perform Multi-Cut"]').click()
            ok = wait(lambda: status() == "Split done." or "failed" in status(), 120)
            check("Sandbox: Perform Multi-Cut splits the segment", status() == "Split done.", status=status(),
                  seconds=round(time.monotonic() - t0, 2), server_cut=getattr(edits, "server_cut", None))
            settle("xy")
            shot("sandbox_multicut_done")
            page.locator('button[title="Undo the last merge / split"]').click()
            ok = wait(lambda: status() == "Undone.", 30)
            check("Sandbox: undo restores the segment", bool(ok), status=status())

        def sample_roots(n=7):
            """{root: [(x, y, sv)]} from hovering a grid over the xy pane."""
            settle("xy")
            b = box("xy")
            out = {}
            for gy in np.linspace(0.2, 0.8, n):
                for gx in np.linspace(0.2, 0.8, n):
                    x, y = b["x"] + gx * b["width"], b["y"] + gy * b["height"]
                    prev = ui().get("cursor")
                    page.mouse.move(x, y)
                    # hover and cursor update together; a stale snapshot still
                    # shows the previous grid point
                    wait(lambda: ui().get("cursor") not in (None, prev), 1.0)
                    h = ui().get("hover")
                    if h and h.get("root"):
                        out.setdefault(h["root"], []).append((x, y, h["sv"]))
            return out

        def status():
            return (ui().get("status") or {}).get("text", "")

        def pos():
            return ui().get("position")

        def center(name):
            b = box(name)
            return b["x"] + b["width"] / 2, b["y"] + b["height"] / 2

        def settle(name, timeout=60):
            """Wait for the pane to stop changing (all visible tiles loaded)."""
            last = -1
            stable_since = time.monotonic()
            t0 = time.monotonic()
            while time.monotonic() - t0 < timeout:
                s = seq(name)
                loading = ui().get("loading", {})
                busy = loading.get("tiles", 0) if name != "3d" else loading.get("meshes", 0)
                if s != last:
                    last, stable_since = s, time.monotonic()
                elif time.monotonic() - stable_since > 0.8 and not busy:
                    return True
                time.sleep(0.05)
            return False

        # ---------------------------------------------------------- startup
        ok = wait(lambda: seq("xy") > 0 and seq("3d") > 0, 120)
        check("frames arrive in both panes", ok, seconds=round(time.monotonic() - t_start, 2),
              error=(ui().get("error")), gl=ui().get("gl"), status=status(),
              seq={n: seq(n) for n in ("xy", "3d")}, page_errors=page_errors[:5])
        if not ok:
            shot("startup_fail")
            raise SystemExit(1)
        settle("xy")
        st = stats("xy")
        check("xy pane shows EM", st["std"] > 15 and st["nonblack"] > 0.9, **st)
        wait(lambda: ui().get("loading", {}).get("meshes", 1) == 0, 90)
        settle("3d")
        st3 = stats("3d")
        if ui().get("gl") is None:          # no OpenGL 3.3: 2D proofreading, 3D explains why
            check("no GL: the 3d pane says why it is empty", bool(ui().get("gl_error")) and st3["nonblack"] > 0.001,
                  gl_error=ui().get("gl_error"), **st3)
        else:
            check("3d pane shows the selected neuron", st3["nonblack"] > 0.01, **st3)
        b = box("xy")
        check("pane canvas matches its CSS size", abs(stats("xy")["w"] - round(b["width"])) <= 1,
              canvas=stats("xy")["w"], css=b["width"])
        shot("startup")

        # ---------------------------------------------------------- navigation
        cx, cy = center("xy")
        p0 = pos()
        page.mouse.move(cx, cy)
        page.mouse.down()
        page.mouse.move(cx + 50, cy + 30, steps=5)
        page.mouse.up()
        wait(lambda: pos() != p0, 5)
        p1 = stable(pos)
        xs = ui()["crossSectionScale"]
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        check("drag translates the slice (content follows the mouse)",
              abs(dx + 50 * xs) < 2 * xs + 1 and abs(dy + 30 * xs) < 2 * xs + 1, dx=dx, dy=dy, xs=xs)

        z0 = pos()[2]
        t0 = time.monotonic()
        s0 = seq("xy")
        page.mouse.move(cx, cy)
        page.mouse.wheel(0, 100)
        wait(lambda: pos()[2] != z0, 5)
        wait(lambda: seq("xy") > s0, 5)
        lat = time.monotonic() - t0
        check("wheel steps z by one section", abs(pos()[2] - z0 - 1) < 1e-6, dz=pos()[2] - z0)
        check("wheel -> new frame latency < 250 ms", lat < 0.25, seconds=round(lat, 3))
        z0 = pos()[2]
        page.keyboard.down("Shift")
        page.mouse.wheel(0, -100)
        page.keyboard.up("Shift")
        wait(lambda: pos()[2] != z0, 5)
        check("Shift+wheel steps 10 sections", abs(pos()[2] - z0 + 10) < 1e-6, dz=pos()[2] - z0)

        xs0 = ui()["crossSectionScale"]
        page.keyboard.down("Control")
        page.mouse.wheel(0, -100)
        page.keyboard.up("Control")
        wait(lambda: ui()["crossSectionScale"] != xs0, 5)
        check("Ctrl+wheel zooms in", ui()["crossSectionScale"] < xs0, before=xs0, after=ui()["crossSectionScale"])

        z0 = pos()[2]
        page.keyboard.press("Period")
        wait(lambda: pos()[2] != z0, 5)
        check("'.' steps z +1", abs(pos()[2] - z0 - 1) < 1e-6)
        x0 = pos()[0]
        page.keyboard.press("ArrowRight")
        wait(lambda: pos()[0] != x0, 5)
        check("ArrowRight steps x +1", abs(pos()[0] - x0 - 1) < 1e-6)

        p0 = pos()
        page.mouse.click(cx + 100, cy, button="right")
        wait(lambda: pos() != p0, 5)
        xs = ui()["crossSectionScale"]
        check("right click moves to the mouse position", abs(pos()[0] - p0[0] - 100 * xs) < 2 * xs + 1,
              dx=pos()[0] - p0[0], expect=100 * xs)
        page.mouse.click(cx - 100, cy, button="right")

        # 3D
        c3 = center("3d")
        q0 = ui()["state"]["projectionOrientation"]
        page.mouse.move(*c3)
        page.mouse.down()
        page.mouse.move(c3[0] + 80, c3[1], steps=5)
        page.mouse.up()
        wait(lambda: ui()["state"]["projectionOrientation"] != q0, 5)
        check("3d drag rotates", ui()["state"]["projectionOrientation"] != q0)
        ps0 = ui()["projectionScale"]
        page.mouse.move(*c3)
        page.mouse.wheel(0, 100)
        wait(lambda: ui()["projectionScale"] != ps0, 5)
        check("3d wheel zooms", ui()["projectionScale"] > ps0)

        # ---------------------------------------------------------- undo / redo of the viewer state
        time.sleep(0.6)
        before = ui()["projectionScale"]
        page.keyboard.press("Control+z")
        wait(lambda: ui()["projectionScale"] != before, 5)
        check("Ctrl+Z undoes the last view change", ui()["projectionScale"] != before)
        page.keyboard.press("Control+Shift+z")
        wait(lambda: ui()["projectionScale"] == before, 5)
        check("Ctrl+Shift+Z redoes it", ui()["projectionScale"] == before)

        # ---------------------------------------------------------- hover and select
        roots = sample_roots()
        n_samples = sum(len(v) for v in roots.values())
        check("hover reads supervoxel -> segment", n_samples > 10, samples=n_samples, roots=len(roots))
        hov_txt = page.locator(".ltab .hov").inner_text()
        check("layer tab shows the hovered id", len(hov_txt) > 0, text=hov_txt)

        selected = set(s["id"] for s in ui()["segments"] if s["visible"])
        cand = [r for r in roots if r not in selected]
        target = max(cand, key=lambda r: len(roots[r])) if cand else None
        if target:
            x, y, _ = roots[target][0]
            page.mouse.dblclick(x, y)
            ok = wait(lambda: target in [s["id"] for s in ui()["segments"] if s["visible"]], 5)
            check("double click selects a segment", ok, segment=target)
            wait(lambda: ui().get("loading", {}).get("meshes", 1) == 0, 60)
            settle("3d")
            shot("selected")
            page.mouse.dblclick(x, y)
            ok = wait(lambda: target in [s["id"] for s in ui()["segments"] if not s["visible"]], 5)
            check("double click again hides it", ok)
            page.mouse.dblclick(x, y)
            wait(lambda: target in [s["id"] for s in ui()["segments"] if s["visible"]], 5)

        # ---------------------------------------------------------- keys / toggles
        page.mouse.move(cx, cy)
        sl = ui()["settings"]["showSlices"]
        page.keyboard.press("s")
        wait(lambda: ui()["settings"]["showSlices"] != sl, 5)
        check("'s' toggles slices", ui()["settings"]["showSlices"] != sl)
        page.keyboard.press("s")
        s0 = seq("3d")
        page.keyboard.press("o")
        ok = wait(lambda: ui()["settings"].get("orthographic") and seq("3d") > s0, 5)
        check("'o' toggles the orthographic 3D view", bool(ok))
        settle("3d")
        shot("orthographic")
        page.keyboard.press("o")
        # Shift+drag in a slice rotates the cross-sections; 'z' snaps them back.
        cx, cy = center("xy")
        page.mouse.move(cx, cy)
        page.keyboard.down("Shift")
        page.mouse.down()
        for i in range(1, 9):
            page.mouse.move(cx + 6 * i, cy + 3 * i)
        page.mouse.up()
        page.keyboard.up("Shift")
        ok = wait(lambda: ui().get("oblique"), 5)
        check("Shift+drag rotates the cross-section", bool(ok),
              q=ui()["state"].get("crossSectionOrientation"))
        settle("xy")
        st = stats("xy")
        check("rotated section shows EM", st["std"] > 15 and st["nonblack"] > 0.9, **st)
        shot("rotated")
        page.mouse.move(cx, cy)
        page.keyboard.press("z")
        ok = wait(lambda: not ui().get("oblique"), 5)
        check("'z' snaps the sections back to the axes", bool(ok))
        page.keyboard.press("Space")
        ok = wait(lambda: page.locator(".pane").count() == 4, 5)
        check("space cycles to the 4panel layout", ok, layout=ui().get("layout"))
        if ok:
            time.sleep(1.5)
            settle("xz", 30)
            stz = stats("xz")
            check("xz pane renders", stz["std"] > 10, **stz)
            shot("4panel")
        for _ in range(3):
            if ui().get("layout") == "xy-3d":
                break
            page.keyboard.press("Space")
            wait(lambda: False, 0.4)
        wait(lambda: ui().get("layout") == "xy-3d", 5)
        page.keyboard.press("h")
        check("'h' opens the keybinding help", page.locator("#dialog-backdrop:not(.hidden)").count() == 1)
        page.keyboard.press("Escape")
        page.locator("#dlg-close").click() if page.locator("#dialog-backdrop:not(.hidden)").count() else None

        # ---------------------------------------------------------- merge
        page.mouse.move(cx, cy)
        page.keyboard.press("m")
        ok = wait(lambda: status() == "Merge mode activated.", 5)
        check("'m' -> Merge mode activated.", ok, status=status())
        page.keyboard.press("m")
        wait(lambda: "deactivated" in status(), 5)
        check("'m' again cancels", "deactivated" in status(), status=status())

        ranked = sorted(roots, key=lambda r: -len(roots[r]))
        if len(ranked) >= 2:
            a_root, b_root = ranked[0], ranked[1]
            xa, ya, _ = roots[a_root][0]
            xb, yb, _ = roots[b_root][0]
            page.keyboard.press("m")
            page.mouse.click(xa, ya)
            ok = wait(lambda: "as source for merge" in status(), 10)
            check("merge: first click picks the source", ok, status=status())
            t0 = time.monotonic()
            page.mouse.click(xb, yb)
            ok = wait(lambda: status() in ("Merge done.",) or "failed" in status(), 60)
            check("merge: second click merges", status() == "Merge done.", status=status(),
                  seconds=round(time.monotonic() - t0, 2))
            segs = ui()["segments"]
            check("merged segment replaces the pieces", any(s["local"] for s in segs) and a_root not in [s["id"] for s in segs],
                  segments=[s["id"] for s in segs])
            wait(lambda: ui().get("loading", {}).get("meshes", 1) == 0, 60)
            settle("3d")
            settle("xy")
            shot("merged")
            page.locator("#more-btn").click()
            page.locator('#more-menu a[data-act="undo-edit"]').click()
            ok = wait(lambda: status() == "Undone.", 30)
            check("undo edit restores the pieces", ok and a_root in [s["id"] for s in ui()["segments"]], status=status())
            page.keyboard.press("Escape")
            # quick cut: two far points of one segment
            pa = roots[a_root]
            if len(pa) >= 2:
                far2 = max(((p, q) for i, p in enumerate(pa) for q in pa[i + 1:]),
                           key=lambda pq: (pq[0][0] - pq[1][0]) ** 2 + (pq[0][1] - pq[1][1]) ** 2)
                page.keyboard.press("c")
                wait(lambda: status() == "Split mode activated.", 5)
                page.mouse.click(far2[0][0], far2[0][1])
                wait(lambda: "as source for split" in status(), 10)
                t0 = time.monotonic()
                page.mouse.click(far2[1][0], far2[1][1])
                wait(lambda: status() == "Split done." or "failed" in status(), 120)
                check("cut: c, click, click splits a segment", status() == "Split done.", status=status(),
                      seconds=round(time.monotonic() - t0, 2))
                settle("xy")
                shot("cut")
                page.locator("#more-btn").click()
                page.locator('#more-menu a[data-act="undo-edit"]').click()
                wait(lambda: status() == "Undone.", 30)
        else:
            check("merge: found two segments to merge", False, roots=len(roots))

        # ---------------------------------------------------------- shatter, time control
        page.mouse.move(cx, cy)
        page.keyboard.press("Control+s")
        ok = wait(lambda: status() == "Shatter on.", 5)
        check("Ctrl+S shatters (supervoxel colours)", ok, status=status())
        settle("xy")
        shot("shatter")
        page.keyboard.press("Control+s")
        wait(lambda: status() == "Shatter off.", 5)
        page.locator("#controls-btn").click() if page.locator("#sidepanel.hidden").count() else None
        page.locator("#sp-tabs span", has_text="Graph").click()
        page.locator('input[type="datetime-local"]').fill("2023-01-01T00:00")
        page.locator('button[title="View the segmentation at this time"]').click()
        ok = wait(lambda: ui().get("timestamp") and "as of" in status(), 10)
        check("Time Control views the past segmentation", bool(ok), status=status(), ts=ui().get("timestamp"))
        settle("xy", 60)
        shot("timecontrol")
        page.locator('button[title="Back to the latest segmentation"]').click()
        wait(lambda: ui().get("timestamp") is None, 10)
        check("Time Control resets to latest", ui().get("timestamp") is None)

        # ---------------------------------------------------------- multicut
        # The layer controls take room from the panes: sample with them open.
        if page.locator("#sidepanel.hidden").count():
            page.locator("#controls-btn").click()
        page.locator("#sp-tabs span", has_text="Graph").click()
        time.sleep(0.5)
        roots2 = sample_roots()
        ranked2 = sorted(roots2, key=lambda r: -len(roots2[r]))
        root = ranked2[0] if ranked2 else None
        mpts = roots2.get(root, [])
        if root and root not in [s["id"] for s in ui()["segments"] if s["visible"]]:
            page.mouse.dblclick(mpts[0][0], mpts[0][1])     # multicut points must be on a selected segment
            wait(lambda: root in [s["id"] for s in ui()["segments"] if s["visible"]], 5)
        far = None
        if len(mpts) >= 2:
            far = max(((p, q) for i, p in enumerate(mpts) for q in mpts[i + 1:]),
                      key=lambda pq: (pq[0][0] - pq[1][0]) ** 2 + (pq[0][1] - pq[1][1]) ** 2)
        if far and far[0][2] != far[1][2]:
            page.locator('button[title^="Set split point"]').click()
            wait(lambda: ui().get("tool") == "multicut", 5)
            check("Set split point arms the multicut tool", ui().get("tool") == "multicut")
            page.keyboard.down("Control")
            page.mouse.click(far[0][0], far[0][1])
            page.keyboard.up("Control")
            ok = wait(lambda: len(ui()["proofread"]["multicut"]["red"]) == 1, 10)
            check("Ctrl+click sets a red point", ok, status=status())
            page.keyboard.press("g")
            wait(lambda: ui()["proofread"]["multicut"]["active"] == "blue", 5)
            page.keyboard.down("Control")
            page.mouse.click(far[1][0], far[1][1])
            page.keyboard.up("Control")
            ok = wait(lambda: len(ui()["proofread"]["multicut"]["blue"]) == 1, 10)
            check("g then Ctrl+click sets a blue point", ok, status=status())
            settle("xy")
            shot("multicut_points")
            before = stats("xy")
            if page.locator('button[title="Split preview"]').is_enabled():
                page.locator('button[title="Split preview"]').click()
            ok = wait(lambda: status().startswith("Split preview:") or "failed" in status(), 120)
            settle("xy")
            check("Split preview tints the two pieces", ok and "illegal" not in status(),
                  status=status(), before=before, after=stats("xy"))
            shot("multicut_preview")
            t0 = time.monotonic()
            if page.locator('button[title="Perform Multi-Cut"]').is_enabled():
                page.locator('button[title="Perform Multi-Cut"]').click()
            ok = wait(lambda: status() == "Split done." or "failed" in status(), 120)
            check("Perform Multi-Cut splits the segment", status() == "Split done.", status=status(),
                  seconds=round(time.monotonic() - t0, 2))
            wait(lambda: ui().get("loading", {}).get("meshes", 1) == 0, 90)
            settle("3d")
            settle("xy")
            shot("multicut_done")
            page.locator('button[title="Undo the last merge / split"]').click()
            wait(lambda: status() == "Undone.", 30)
            check("undo the split", status() == "Undone.", status=status())

            # find path between the same two points
            page.locator('button[title^="Select source and target"]').click()
            wait(lambda: ui().get("tool") == "path", 5)
            for p in far:
                page.keyboard.down("Control")
                page.mouse.click(p[0], p[1])
                page.keyboard.up("Control")
                time.sleep(0.3)
            ok = wait(lambda: len(ui()["proofread"]["path"]["points"]) == 2, 10)
            check("find path: Ctrl+click source and target", ok, status=status())
            if page.locator('button[title="Find path"]').is_enabled():
                page.locator('button[title="Find path"]').click()
            ok = wait(lambda: ui()["proofread"]["path"]["nm"] is not None or "failed" in status(), 60)
            check("find path draws a path", bool(ui()["proofread"]["path"]["nm"]), status=status())
            page.locator('label:has-text("Precision mode")').locator("..").locator("input").check()
            wait(lambda: ui()["settings"]["segmentation"]["pathPrecision"], 5)
            page.locator('button[title="Find path"]').click()
            ok = wait(lambda: "precision mode" in status() or "failed" in status(), 90)
            check("find path in precision mode", "precision mode" in status(), status=status())
            page.locator('label:has-text("Precision mode")').locator("..").locator("input").uncheck()
            settle("3d")
            shot("path")
            page.locator('button[title="Clear"]').click()
            page.keyboard.press("Escape")
        else:
            check("multicut: found two points on one segment", False, points=len(mpts))

        # ---------------------------------------------------------- chrome: layers, segment list, position, annotations
        try:
            img_tab = page.locator(".ltab", has_text="image")
            img_tab.click()
            ok = wait(lambda: not ui()["settings"]["image"]["visible"], 5)
            check("clicking a layer tab hides the layer", bool(ok))
            img_tab.click()
            wait(lambda: ui()["settings"]["image"]["visible"], 5)
            if not page.locator("#sidepanel.hidden").count():
                page.locator("#sp-close").click()
            page.locator(".ltab", has_text="segmentation").click(modifiers=["Control"])
            ok = page.locator("#sidepanel:not(.hidden)").count() == 1
            check("Ctrl+click on a layer tab opens its controls", ok)
            page.locator("#sp-tabs span", has_text="Rendering").click()
            seg_input = page.locator('input[placeholder="Enter segment IDs"]')
            seg_input.fill(known)
            seg_input.press("Enter")
            ok = wait(lambda: known in [s["id"] for s in ui()["segments"]], 5)
            check("segment IDs can be added from the list", bool(ok))
            row = page.locator(".seg", has_text=known)
            row.locator('input[type="checkbox"]').uncheck()
            ok = wait(lambda: any(s["id"] == known and not s["visible"] for s in ui()["segments"]), 5)
            check("segment checkbox hides it", bool(ok))
            row.locator("button.rm").click()
            ok = wait(lambda: known not in [s["id"] for s in ui()["segments"]], 5)
            check("segment x removes it", bool(ok))
            op = page.locator('.row:has-text("Opacity (on)") input[type="range"]')
            op.fill("0.8")
            ok = wait(lambda: abs(ui()["settings"]["segmentation"]["selectedAlpha"] - 0.8) < 1e-6, 5)
            check("opacity slider sets selectedAlpha", bool(ok))
            page.locator("#pos-2").fill(str(z_typed))
            page.locator("#pos-2").press("Enter")
            ok = wait(lambda: int(pos()[2]) == z_typed, 5)
            check("typing a position moves there", bool(ok), z=pos()[2])
            page.locator(".ltab", has_text="image").locator(".x").click()
            ok = wait(lambda: "image" in ui().get("deleted", []), 5)
            check("x deletes a layer (with Undo? toast)", bool(ok) and page.locator("#toast:not(.hidden) button").count() == 1)
            page.locator("#toast button").click()
            ok = wait(lambda: "image" not in ui().get("deleted", []), 5)
            check("Undo? restores the deleted layer", bool(ok))
            page.locator("#sp-tabs span", has_text="Annotations").click()
            page.locator('button[title^="Point tool"]').click()
            wait(lambda: ui().get("tool") == "annotation", 5)
            cx, cy = center("xy")
            page.keyboard.down("Control")
            page.mouse.click(cx + 20, cy + 20)
            page.keyboard.up("Control")
            ok = wait(lambda: len(ui().get("annotations", [])) == 1, 5)
            check("annotation tool: Ctrl+click adds a point", bool(ok))
            wait(lambda: page.locator("#sp-body .ann:not(.bounds)").count() == 1, 5)   # the bounds row is an .ann too
            with page.expect_download() as dl:
                page.locator('button[title="Download the annotations"]').click()
            text = open(dl.value.path(), encoding="utf-8").read()
            check("annotations export as CSV", text.startswith("x,y,z") and len(text.splitlines()) == 2, csv=text[:120],
                  client=page.evaluate("JSON.stringify(window.__viewer.ui().annotations)"),
                  rows=page.locator("#sp-body .ann").count())
            page.keyboard.press("Escape")
            x0 = ui()["annotations"][0]["point"][0]
            page.mouse.move(cx + 20, cy + 20)
            page.keyboard.down("Alt")
            page.mouse.down()
            for i in range(1, 5):
                page.mouse.move(cx + 20 + 10 * i, cy + 20)
            page.mouse.up()
            page.keyboard.up("Alt")
            expect = 40 * ui()["nm_per_css_px"] / ui()["voxel"][0]
            ok = wait(lambda: abs(ui()["annotations"][0]["point"][0] - x0 - expect) < 1.5, 5)
            check("Alt+drag moves an annotation", bool(ok), dx=ui()["annotations"][0]["point"][0] - x0, expect=expect)
            page.keyboard.down("Control")
            page.mouse.click(cx + 60, cy + 20, button="right")
            ok = wait(lambda: ui().get("selected_annotation") == 0, 5)
            check("Ctrl+right click selects an annotation", bool(ok))
            page.keyboard.down("Alt")
            page.mouse.click(cx + 60, cy + 20, button="right")
            page.keyboard.up("Alt")
            page.keyboard.up("Control")
            ok = wait(lambda: len(ui().get("annotations", [])) == 0, 5)
            check("Ctrl+Alt+right click deletes it", bool(ok))
            # CSV import with a segment column, selecting the segments
            page.locator('label:has-text("Select segments on import")').locator("..").locator("input").check()
            wait(lambda: ui()["settings"]["annotation"]["selectSegmentsOnImport"], 5)
            csv = os.path.join(args.out, "import.csv")
            with open(csv, "w", encoding="utf-8") as f:
                f.write("x,y,z,segments,tags\n%d,%d,%d,%s,soma\n" % (*csv_pts[0], known)
                        + "%d,%d,%d,,glia check\n" % csv_pts[1])
            page.locator('#sp-body input[type="file"]').set_input_files(csv)
            ok = wait(lambda: len(ui().get("annotations", [])) == 2
                      and known in [s["id"] for s in ui()["segments"] if s["visible"]], 10)
            check("CSV import adds the points and selects their segments", bool(ok),
                  anns=ui().get("annotations"))
            check("CSV import reads tags", [a.get("tags") for a in ui()["annotations"]] == [["soma"], ["glia", "check"]],
                  anns=ui().get("annotations"))
            page.locator('.row:has-text("Filter annotation list by tag") select').select_option("glia")
            ok = wait(lambda: page.locator("#sp-body .ann").count() == 1, 5)
            check("tag filter narrows the annotation list", bool(ok), n=page.locator("#sp-body .ann").count())
            page.locator('.row:has-text("Filter annotation list by tag") select').select_option("")
            page.locator('label:has-text("Bracket shortcuts show segmentation")').locator("..").locator("input").check()
            wait(lambda: ui()["settings"]["annotation"]["bracketShowsSegmentation"], 5)
            page.evaluate("document.activeElement && document.activeElement.blur()")
            page.mouse.move(cx, cy)
            shown = [s["id"] for s in ui()["segments"] if s["visible"]]
            page.keyboard.press("BracketRight")
            ok = wait(lambda: ui().get("selected_annotation") == 0
                      and [s["id"] for s in ui()["segments"] if s["visible"]] == [known]
                      and abs(ui()["position"][0] - csv_pts[0][0]) < 1, 5)
            check("']' jumps to the first annotation and shows only its segments", bool(ok),
                  sel=ui().get("selected_annotation"), pos=ui().get("position"),
                  segs=[s["id"] for s in ui()["segments"] if s["visible"]])
            page.keyboard.press("BracketRight")
            ok = wait(lambda: ui().get("selected_annotation") == 1 and abs(ui()["position"][0] - csv_pts[1][0]) < 1, 5)
            page.keyboard.press("BracketLeft")
            ok = ok and wait(lambda: ui().get("selected_annotation") == 0, 5)
            check("'[' / ']' step through the annotations", bool(ok), sel=ui().get("selected_annotation"))
            page.locator(".ann button.rm").first.click()
            wait(lambda: len(ui().get("annotations", [])) == 1, 5)
            page.locator(".ann button.rm").first.click()
            wait(lambda: len(ui().get("annotations", [])) == 0, 5)
            page.locator("#sp-tabs span", has_text="Transform").click()
            ok = wait(lambda: page.locator("#sp-body table.xform tr").count() == 4, 5)
            check("Transform tab shows the source coordinate transform", bool(ok),
                  text=page.locator("#sp-body").inner_text()[:200])
            # Rendering tab: ignore segment interactions, slice resolution
            page.locator("#sp-tabs span", has_text="Rendering").click()
            page.locator('#sp-body .seg', has_text=known).locator("button.rm").click()
            restore = [x for x in shown if x != known]
            if restore:                     # the bracket jump replaced the selection
                page.locator('input[placeholder="Enter segment IDs"]').fill(" ".join(restore))
                page.locator('input[placeholder="Enter segment IDs"]').press("Enter")
                wait(lambda: all(x in [s["id"] for s in ui()["segments"] if s["visible"]] for x in restore), 10)
            page.locator('label:has-text("Ignore segment interactions")').locator("..").locator("input").check()
            wait(lambda: ui()["settings"]["segmentation"]["ignoreSegmentInteractions"], 5)
            n_segs = len(ui()["segments"])
            page.mouse.dblclick(cx + 30, cy - 40)
            time.sleep(0.5)
            check("ignore segment interactions: double click selects nothing", len(ui()["segments"]) == n_segs)
            page.locator('label:has-text("Ignore segment interactions")').locator("..").locator("input").uncheck()
            page.locator('.row:has-text("Resolution (slice)") select').select_option("2")
            ok = wait(lambda: ui()["settings"]["segmentation"]["sliceResolution"] == 2, 5)
            settle("xy")
            st = stats("xy")
            check("slice resolution 1/2 still draws the EM", bool(ok) and st["std"] > 10, **st)
            page.locator('.row:has-text("Resolution (slice)") select').select_option("1")
            # Resolution (mesh): coarse swaps resident meshes down, full brings them back
            remote = [s["id"] for s in ui()["segments"] if s["visible"] and not s.get("local")]
            page.locator('.row:has-text("Resolution (mesh)") select').select_option("coarse")
            ok = wait(lambda: ui()["settings"]["segmentation"]["meshResolution"] == "coarse"
                      and ui()["loading"]["meshes"] == 0, 60)   # single-level meshes have no coarse level
            check("Resolution (mesh) coarse settles", bool(ok), remote=len(remote),
                  loading=ui().get("loading"))
            page.locator('.row:has-text("Resolution (mesh)") select').select_option("full")
            ok = wait(lambda: ui()["settings"]["segmentation"]["meshResolution"] == "full"
                      and ui()["loading"]["meshes"] == 0 and ui()["loading"]["coarse_meshes"] == 0, 90)
            check("Resolution (mesh) full upgrades them again", bool(ok), loading=ui().get("loading"))
            page.locator("details.omni summary").click()
            check("Omni Segment Info expands", page.locator("details.omni[open]").count() == 1)
            page.locator('label:has-text("Load layer skeletons")').locator("..").locator("input").uncheck()
            ok = wait(lambda: ui()["settings"]["segmentation"]["skeletons"] is False, 5)
            check("Load layer skeletons toggles the layer setting", bool(ok))
            page.locator('label:has-text("Load layer skeletons")').locator("..").locator("input").check()
            # keys and menu
            page.mouse.move(cx, cy)
            page.keyboard.press("Control+m")
            ok = wait(lambda: "only support 2-point-merge" in status(), 5)
            check("Ctrl+M explains graph layers merge two points", bool(ok), status=status())
            page.keyboard.press("Shift+B")
            ok = wait(lambda: ui()["settings"]["showDefaultAnnotations"] is True, 5)
            settle("xy")
            page.keyboard.press("Shift+B")
            ok = ok and wait(lambda: ui()["settings"]["showDefaultAnnotations"] is False, 5)
            check("Shift+B toggles the default annotations (volume bounds)", bool(ok))
            deleted = ui().get("deleted") or []
            page.keyboard.press("n")
            ok = wait(lambda: deleted or "re-added" in page.locator("#toast").inner_text(), 5)
            check("'n' opens add layer", bool(ok), toast=page.locator("#toast").inner_text()[:80])
            # ------------------------------------------------------ touch (Neuroglancer's touch bindings)
            touch_state = ui().get("state")       # put back afterwards: later checks assume this view
            cdp = page.context.new_cdp_session(page)

            def touch(kind, points):
                cdp.send("Input.dispatchTouchEvent", {
                    "type": kind, "touchPoints": [{"x": x, "y": y, "id": i} for i, (x, y) in enumerate(points)]})

            def gesture(starts, ends, steps=12, hold=0.0):
                touch("touchStart", starts)
                time.sleep(hold)
                for k in range(1, steps + 1):
                    f = k / steps
                    touch("touchMove", [(a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])) for a, b in zip(starts, ends)])
                    time.sleep(0.03)
                touch("touchEnd", [])
                time.sleep(0.3)
            b = box("xy")
            tx, ty = b["x"] + b["width"] / 2, b["y"] + b["height"] / 2
            s0 = ui()["crossSectionScale"]
            gesture([(tx - 20, ty), (tx + 20, ty)], [(tx - 120, ty), (tx + 120, ty)])
            ok = wait(lambda: ui()["crossSectionScale"] < s0 * 0.7, 5)
            check("touch: pinch out zooms the slice in", bool(ok), before=s0, after=ui()["crossSectionScale"])
            p0 = pos()
            gesture([(tx - 30, ty), (tx + 30, ty)], [(tx + 70, ty + 40), (tx + 130, ty + 40)])
            ok = wait(lambda: abs(pos()[0] - p0[0]) > 5 and abs(pos()[2] - p0[2]) < 0.5, 5)
            check("touch: two-finger drag translates", bool(ok), before=p0, after=pos())
            p0 = pos()
            gesture([(tx, ty)], [(tx, ty + 120)])
            ok = wait(lambda: abs(pos()[2] - p0[2]) >= 3, 5)
            check("touch: one-finger drag moves through z", bool(ok), before=p0, after=pos())
            p0 = pos()
            touch("touchStart", [(tx + 60, ty + 30)])
            time.sleep(0.8)
            touch("touchEnd", [])
            ok = wait(lambda: pos()[0] - p0[0] > 1 and pos()[1] - p0[1] > 0.5, 5)   # toward (+x, +y), any zoom
            check("touch: hold moves to the touched point", bool(ok), before=p0, after=pos())
            n0 = [s["id"] for s in ui()["segments"] if s["visible"]]
            for _ in range(2):
                touch("touchStart", [(tx, ty)])
                time.sleep(0.05)
                touch("touchEnd", [])
                time.sleep(0.1)
            ok = wait(lambda: [s["id"] for s in ui()["segments"] if s["visible"]] != n0, 5)
            check("touch: double tap selects / deselects", bool(ok) or ui().get("hover") is None,
                  before=len(n0), after=len([s for s in ui()["segments"] if s["visible"]]))
            if ok:                                     # undo the toggle
                time.sleep(0.5)
                for _ in range(2):
                    touch("touchStart", [(tx, ty)])
                    time.sleep(0.05)
                    touch("touchEnd", [])
                    time.sleep(0.1)
                wait(lambda: [s["id"] for s in ui()["segments"] if s["visible"]] == n0, 5)
            b3 = box("3d")
            q0 = list(ui()["state"]["projectionOrientation"]) if ui().get("state") else None
            gesture([(b3["x"] + b3["width"] / 2, b3["y"] + b3["height"] / 2)],
                    [(b3["x"] + b3["width"] / 2 + 120, b3["y"] + b3["height"] / 2)])
            ok = wait(lambda: q0 is not None and list(ui()["state"]["projectionOrientation"]) != q0, 5)
            check("touch: one-finger drag rotates the 3D view", bool(ok))
            if touch_state:
                app.viewer.post({"t": "cmd", "name": "set_state", "args": {"state": touch_state}})
                wait(lambda: abs(ui()["crossSectionScale"] - touch_state["crossSectionScale"]) < 1e-6, 10)
                settle("xy")
            page.keyboard.press("Backslash")
            check("'\\' shows statistics", page.locator("#stats:not(.hidden)").count() == 1
                  and "tiles loading" in page.locator("#stats").inner_text())
            page.keyboard.press("Backslash")
            before = stats("3d")["mean"]
            page.locator("#more-btn").click()
            page.locator('#more-menu a[data-act="background"]').click()
            if ui().get("gl"):
                ok = wait(lambda: stats("3d")["mean"] > before + 50, 10)
                check("Toggle background color lightens the 3D view", bool(ok), before=before, after=stats("3d")["mean"])
            else:                           # no 3D view to lighten: the setting still toggles
                ok = wait(lambda: ui()["settings"]["lightBackground"], 5)
                check("Toggle background color (no GL) sets the setting", bool(ok))
            page.locator("#more-btn").click()
            page.locator('#more-menu a[data-act="background"]').click()
        except Exception as e:  # noqa: BLE001 - record and continue
            check("chrome section ran", False, error=f"{type(e).__name__}: {e}"[:300])
            shot("chrome_error")

        # ---------------------------------------------------------- interactivity under a drag
        # The checks above leave the segmentation at 0.8 opacity with nothing
        # selected -- a nearly flat section, in which a shifted row cannot be
        # told from an unshifted one. Back to the default before comparing pixels.
        app.viewer.post({"t": "cmd", "name": "set", "args": {"layer": "segmentation", "key": "selectedAlpha", "value": 0.5}})
        wait(lambda: abs(ui()["settings"]["segmentation"]["selectedAlpha"] - 0.5) < 1e-6, 5)
        settle("xy")
        cx, cy = center("xy")
        s0 = seq("xy")
        page.mouse.move(cx, cy)
        page.mouse.down()
        t0 = time.monotonic()
        for i in range(60):
            page.mouse.move(cx + 3 * (i + 1), cy + 2 * (i + 1))
            time.sleep(1 / 60)
        page.mouse.up()
        dur = time.monotonic() - t0
        fps = (seq("xy") - s0) / dur
        # Frames follow input; on a slow host (the macOS CI VM) the browser
        # itself delivers fewer moves, so the bar is 15/s or most of the moves.
        moves = 60 / dur
        check("drag keeps the slice updating (>= 15 frames/s or the input rate)", fps >= min(15, 0.75 * moves),
              fps=round(fps, 1), moves_per_s=round(moves, 1), render_ms=ui().get("render_ms"))

        # The canvas follows a drag at once (drawn shifted until the engine's
        # frame lands): right after the move, the pixels match the old ones
        # shifted by the mouse delta better than unshifted.
        settle("xy")
        row = """(() => { const c = window.__viewer.panes['xy'].canvas;
            const d = c.getContext('2d').getImageData(0, Math.floor(c.height / 4), c.width, 1).data;   // not the crosshair's row
            const g = []; for (let i = 0; i < d.length; i += 4) g.push(d[i]); return g; })()"""
        page.mouse.move(cx, cy)             # the hover highlight this causes is in both rows
        settle("xy")
        before = np.asarray(page.evaluate(row), float)
        shot("drag_before")
        page.mouse.down()
        for i in range(1, 9):
            page.mouse.move(cx + 5 * i, cy)
        # The page draws on its next animation frame: read after two, or the
        # canvas can still be one mouse move behind on a slow machine.
        after = np.asarray(page.evaluate(
            "new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r(%s))))" % row), float)
        shot("drag_during")
        page.mouse.up()
        np.save(os.path.join(args.out, "drag_rows.npy"), np.stack([before, after]))
        k = 40

        def diff(j):                        # mean difference if the row moved right by j px
            n = len(before)
            return float(np.abs(after[100 + j:n - 100 + j] - before[100:n - 100]).mean())
        shifted, still = diff(k), diff(0)
        best = min(range(-90, 91), key=diff)
        check("canvas follows the drag immediately", shifted < still and abs(best - k) <= 2,
              shifted=round(shifted, 1), unshifted=round(still, 1), best_shift_px=best, at_best=round(diff(best), 1))

        # ---------------------------------------------------------- robustness
        page.set_viewport_size({"width": 1100, "height": 700})
        s0 = seq("xy")
        ok = wait(lambda: seq("xy") > s0 and abs(stats("xy")["w"] - round(box("xy")["width"])) <= 1, 10)
        check("resizing the window re-renders at the new size", ok, w=stats("xy")["w"], css=box("xy")["width"])
        page.reload()
        ok = wait(lambda: page.evaluate("(window.__viewer.panes['xy']||{}).seq||0") > 0, 30)
        check("page reload reconnects", ok)
        shot("final")
        # dataset switch: a fresh engine on FlyWire's Sandbox
        if args.dataset == "public":
            page.select_option("#dataset", "sandbox")
            ok = wait(lambda: page.evaluate("window.__viewer.ui() && window.__viewer.ui().dataset") == "sandbox"
                      and page.evaluate("(window.__viewer.panes['xy']||{}).seq||0") > 0, 90)
            check("dataset chooser switches to the Sandbox", bool(ok))
            time.sleep(5)
            shot("sandbox")
            if ok:
                sandbox_multicut()
        check("no page errors", not page_errors, errors=page_errors[:5])
        browser.close()
    rec = os.path.join(args.out, "session.jsonl")
    lines = sum(1 for _ in open(rec, encoding="utf-8")) if os.path.exists(rec) else 0
    check("session recorded", lines > 50, lines=lines)
    srv.shutdown()
    app.viewer.stop()
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(RESULTS, f, indent=1, default=str)
    n_ok = sum(r["ok"] for r in RESULTS)
    print(f"== {n_ok}/{len(RESULTS)} passed", flush=True)
    if n_ok < len(RESULTS):
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise SystemExit(2)
