"""Mouse-wheel slice scrolling: real Neuroglancer vs `state.wheel_scroll`, then
Chrome vs simulator through the environment's wheel action. GPU allocation
required (hardware Chrome; the simulator renders with EGL).

    semantics  raw Playwright wheel events in Chrome; every case's state is
               compared with the shared-math prediction (sign-only delta,
               voxel snap, 3D view axis, toolbar no-op, bounds)
    parity     wheel_up / wheel_down action dicts stepped through Environment on
               both backends: states must match at every step and the scrolled
               2D pane must keep the start state's image agreement
    viewers    what plain and Ctrl wheel notches do in each pane of three
               Neuroglancer deployments (bundled fork, ngl.flywire.ai, upstream
               demo); informational, no prediction
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from ngllib import state as S
from ngllib.simulator import pane2d

GEOMETRY = dict(window_size=(1800, 900), capture_scale=0.5, left_pane=True, right_pane=True)
POS_TOL = 1e-3          # Chrome reads back float32 positions
COORDS_JS = """() => {
  const b = viewer.navigationState.pose.position.coordinateSpace.value.bounds;
  const fin = v => Number.isFinite(v) ? v : null;
  return {lower: Array.from(b.lowerBounds, fin), upper: Array.from(b.upperBounds, fin),
          voxelCenterAtIntegerCoordinates: Array.from(b.voxelCenterAtIntegerCoordinates)};
}"""


def scores(a, b):
    """Left (2D) pane agreement on the UI-masked capture: colour-mask IoU and
    16x16 block SSIM, as in probe_label_resolution."""
    a, b = pane2d.mask_ui(a)[:, :450], pane2d.mask_ui(b)[:, :450]
    ca = np.ptp(a.astype(np.int16), axis=2) > 25
    cb = np.ptp(b.astype(np.int16), axis=2) > 25
    ga, gb = a.mean(2), b.mean(2)
    h, w = (ga.shape[0] // 16) * 16, (ga.shape[1] // 16) * 16
    ta = ga[:h, :w].reshape(h//16, 16, w//16, 16).transpose(0, 2, 1, 3).reshape(-1, 256)
    tb = gb[:h, :w].reshape(h//16, 16, w//16, 16).transpose(0, 2, 1, 3).reshape(-1, 256)
    ma, mb, va, vb = ta.mean(1), tb.mean(1), ta.var(1), tb.var(1)
    cov = ((ta-ma[:, None])*(tb-mb[:, None])).mean(1)
    c1, c2 = (0.01*255)**2, (0.03*255)**2
    ssim = ((2*ma*mb+c1)*(2*cov+c2)/((ma*ma+mb*mb+c1)*(va+vb+c2))).mean()
    return dict(iou=float((ca & cb).sum()/max(1, (ca | cb).sum())), ssim=float(ssim))


def same_state(a, b):
    """Positions within float32 readback; everything else exactly as NG keeps it."""
    pos = max(abs(x - y) for x, y in zip(a["position"], b["position"]))
    ok = (pos <= POS_TOL
          and math.isclose(a["crossSectionScale"], b["crossSectionScale"], rel_tol=1e-6)
          and math.isclose(a["projectionScale"], b["projectionScale"], rel_tol=1e-6)
          and np.allclose(a["projectionOrientation"], b["projectionOrientation"], atol=1e-6)
          and list(a["segments"]) == list(b["segments"]))
    return ok, pos


def assert_hardware(page):
    gpu = page.evaluate("""() => {const g = viewer.display.gl;
      return g.getParameter(g.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL)}""")
    assert "NVIDIA" in gpu and "SwiftShader" not in gpu, gpu
    return gpu


def chrome_settled(r, tries=6):
    """Observe until two consecutive UI-masked frames agree."""
    r.page.wait_for_timeout(1500)
    state, frame = r.observe()
    for _ in range(tries):
        r.page.wait_for_timeout(1500)
        state, later = r.observe()
        if np.array_equal(pane2d.mask_ui(frame), pane2d.mask_ui(later)):
            return state, later, True
        frame = later
    return state, frame, False


def semantics(args):
    from ngllib.chrome import ChromeRenderer

    r = ChromeRenderer(**GEOMETRY, screenshot_format="png")
    r.open()
    rows = []
    try:
        base = r.default_state()
        r.reset_to(base)
        gpu = assert_hardware(r.page)
        coords = r.page.evaluate(COORDS_JS)
        print("COORDS", json.dumps(coords), "GPU", gpu, flush=True)
        lower = [-math.inf if v is None else v for v in coords["lower"]]
        upper = [math.inf if v is None else v for v in coords["upper"]]
        vcai = coords["voxelCenterAtIntegerCoordinates"]
        assert len(set(vcai)) == 1, f"mixed voxel-centre conventions {vcai}"

        def wheel(x, y, dy, notches=1):
            box = r.page.locator(".neuroglancer-layer-group-viewer").bounding_box()
            r.page.mouse.move(box["x"] + x, box["y"] + y)
            for _ in range(notches):
                r.page.mouse.wheel(0, dy)
            r.page.wait_for_timeout(300)

        frac = [base["position"][0] + 0.3, base["position"][1] + 0.7, base["position"][2] + 0.2]
        oblique = S.normalized_quaternion([0.3, 0.2, 0.1, 0.93])
        cases = [
            # name, x, y, dy, notches, pane, start overrides
            ("2d_up", 450, 450, -100, 1, "2d", {}),
            ("2d_down", 450, 450, 100, 1, "2d", {}),
            ("2d_small_delta", 450, 450, -3, 1, "2d", {}),
            ("2d_huge_delta", 450, 450, -2000, 1, "2d", {}),
            ("2d_off_centre", 80, 820, 100, 1, "2d", {}),
            ("2d_five_notches", 450, 450, -100, 5, "2d", {}),
            ("toolbar_noop", 450, 10, -100, 1, None, {}),
            ("3d_up_start_orientation", 1350, 450, -100, 1, "3d", {}),
            ("3d_down_identity", 1350, 450, 100, 1, "3d",
             {"projectionOrientation": list(S.IDENTITY_QUAT)}),
            ("3d_up_oblique", 1350, 450, -100, 3, "3d", {"projectionOrientation": oblique}),
        ]
        if math.isfinite(upper[2]):
            cases.append(("2d_up_at_upper_bound", 450, 450, -100, 3, "2d",
                          {"position": [frac[0], frac[1], upper[2] - 1.3]}))
        if math.isfinite(lower[2]):
            cases.append(("2d_down_at_lower_bound", 450, 450, 100, 3, "2d",
                          {"position": [frac[0], frac[1], lower[2] + 1.2]}))
        for name, x, y, dy, notches, pane, over in cases:
            start = {**base, "position": frac, **over}
            r.reset_to(start)
            r.page.wait_for_timeout(500)
            before, _ = r.observe()
            wheel(x, y, dy, notches)
            after, frame = r.observe()
            predicted = before
            if pane is not None:
                for _ in range(notches):
                    predicted = S.wheel_scroll(predicted, pane, -1 if dy > 0 else 1,
                                               bounds=(lower, upper),
                                               voxel_center_at_integer=bool(vcai[0]))
            ok, err = same_state(after, predicted)
            row = dict(name=name, ok=ok, max_pos_err=err, before=before["position"],
                       after=after["position"], predicted=predicted["position"])
            rows.append(row)
            Image.fromarray(frame).save(args.out/f"semantics_{name}.png")
            print("SEMANTICS", json.dumps(row), flush=True)
    finally:
        r.close()
    (args.out/"semantics.json").write_text(json.dumps(dict(coords=coords, rows=rows), indent=2))
    bad = [row["name"] for row in rows if not row["ok"]]
    assert not bad, f"Neuroglancer disagrees with state.wheel_scroll: {bad}"
    print("WHEEL-SEMANTICS-PASS", flush=True)


def parity(args):
    from ngllib import Environment
    from ngllib.chrome import ChromeRenderer
    from ngllib.simulator import SimulatorRenderer

    from ngllib.dataset import load_config

    pane2d.draw_crosshair = lambda rgb: None        # compare data, not crosshairs
    # Both backends read the scroll step from the same config.json.
    config = args.out / "config.json"
    config.write_text(json.dumps({**load_config(), "wheel_notches": args.notches}))
    chrome = Environment(backend=ChromeRenderer(**GEOMETRY, screenshot_format="png",
                                                config_path=str(config)))
    sim = Environment(backend=SimulatorRenderer(**GEOMETRY, pane_mode="fresh",
                                                config_path=str(config)))
    assert chrome.renderer.wheel_notches == sim.renderer.wheel_notches == args.notches

    def act(x, y, up):
        return {"action_type": 4 if up else 5, "mouse_xy": np.asarray([x, y], np.float32),
                "modifiers": np.zeros(3, np.int8), "delta_pos": np.zeros(3, np.float32),
                "delta_xs_scale": np.zeros(1, np.float32), "delta_orient": np.zeros(4, np.float32),
                "delta_proj_scale": np.zeros(1, np.float32)}

    steps = [("start", None), ("2d_up", act(450, 450, True)), ("2d_up", act(450, 450, True)),
             ("2d_up", act(300, 600, True)), ("2d_down", act(450, 450, False)),
             ("3d_up", act(1350, 450, True)), ("2d_down", act(450, 450, False)),
             ("2d_up", act(450, 450, True))]
    rows, edge_rows = [], []
    try:
        chrome.reset()
        start = chrome.renderer.default_state()
        assert_hardware(chrome.renderer.page)
        chrome.renderer.page.evaluate("viewer.showAxisLines.value = false")
        from ngllib.simulator.em import coordinate_bounds
        ng = chrome.renderer.page.evaluate(COORDS_JS)
        ours = coordinate_bounds(sim.renderer.source)
        print("BOUNDS chrome", ng["lower"], ng["upper"], "simulator", ours, flush=True)
        assert [list(ours[0]), list(ours[1])] == [ng["lower"], ng["upper"]], "bounds differ"
        sim.reset(options={"state": start})
        prev = None
        for i, (name, action) in enumerate(steps):
            if action is not None:
                chrome.step(action)
                sim.step(action)
            c_state, c_frame, stable = chrome_settled(chrome.renderer)
            s_state, s_frame = sim.renderer.observe()
            ok, err = same_state(c_state, s_state)
            row = dict(step=i, name=name, notches=args.notches, state_ok=ok, max_pos_err=err, chrome_settled=stable,
                       z=(c_state["position"][2], s_state["position"][2]), **scores(c_frame, s_frame))
            if prev is not None and name.startswith("2d"):   # the slice really changed
                row["chrome_changed"] = scores(prev[0], c_frame)["ssim"] < 0.999
                row["sim_changed"] = scores(prev[1], s_frame)["ssim"] < 0.999
            prev = (c_frame, s_frame)
            Image.fromarray(np.concatenate([c_frame[:, :450], s_frame[:, :450]], axis=1)).save(
                args.out/f"parity_{i:02d}_{name}.png")
            rows.append(row)
            print("PARITY", json.dumps(row), flush=True)
        # What the parked pointer avoids: the same view with the pointer
        # hovering the 2D pane (NG highlights the segment under it).
        page = chrome.renderer.page
        box = page.locator(".neuroglancer-layer-group-viewer").bounding_box()
        page.mouse.move(box["x"] + 450, box["y"] + 450)
        _, hover_frame, _ = chrome_settled(chrome.renderer)
        page.mouse.move(0, 0)
        hover = scores(prev[0], hover_frame)
        Image.fromarray(np.concatenate([prev[0][:, :450], hover_frame[:, :450]], axis=1)).save(
            args.out/"hover_parked_vs_hovering.png")
        print("HOVER", json.dumps(hover), flush=True)
        # Both backends clamp at the volume's top: three actions from 1.3
        # slices below the upper bound must land on the same last slice.
        p0 = start["position"]
        edge = {**start, "position": [p0[0], p0[1], ng["upper"][2] - 1.3]}
        chrome.reset(options={"state": edge})
        sim.reset(options={"state": edge})
        for k in range(3):
            c_state = chrome.step(act(450, 450, True))[4]["json_state"]
            s_state = sim.step(act(450, 450, True))[4]["json_state"]
            ok, err = same_state(c_state, s_state)
            row = dict(step=f"edge{k}", name="2d_up_at_upper_bound", state_ok=ok,
                       max_pos_err=err, z=(c_state["position"][2], s_state["position"][2]))
            edge_rows.append(row)
            print("EDGE", json.dumps(row), flush=True)
    finally:
        chrome.close()
        sim.close()
    base_ssim = rows[0]["ssim"]
    summary = dict(start_ssim=base_ssim, start_iou=rows[0]["iou"],
                   min_scrolled_ssim=min(r["ssim"] for r in rows[1:]),
                   mean_scrolled_ssim=float(np.mean([r["ssim"] for r in rows[1:]])),
                   mean_scrolled_iou=float(np.mean([r["iou"] for r in rows[1:]])),
                   parked_vs_hovering=hover)
    (args.out/"parity.json").write_text(json.dumps(dict(summary=summary, rows=rows,
                                                        edge_rows=edge_rows), indent=2))
    print("SUMMARY", json.dumps(summary), flush=True)
    assert all(r["state_ok"] for r in rows + edge_rows), "backend states diverged"
    assert edge_rows and edge_rows[-1]["z"][0] == ng["upper"][2] - 0.5, "no clamp at the top"
    assert all(r["chrome_settled"] for r in rows), "Chrome did not settle"
    assert all(r.get("chrome_changed", True) and r.get("sim_changed", True) for r in rows), \
        "a wheel step did not change the 2D pane"
    assert summary["min_scrolled_ssim"] >= base_ssim - 0.03, "scrolled-pane agreement dropped"
    print("WHEEL-PARITY-PASS", flush=True)


DEPLOYMENTS = {"flywire": "https://ngl.flywire.ai/",
               "upstream": "https://neuroglancer-demo.appspot.com/"}
# Current NG serializes position / crossSectionScale / projectionScale at top
# level; FlyWire's older fork uses the legacy navigation.pose / zoomFactor /
# perspectiveZoom form. Only ratios and deltas are compared, so either works.
READ_JS = """() => { const s = viewer.state.toJSON();
  if (s.position !== undefined)
    return {schema: 'current', position: s.position, crossSectionScale: s.crossSectionScale,
            projectionScale: s.projectionScale};
  const nav = s.navigation || {};
  const num = (...v) => v.find(x => typeof x === 'number');
  return {schema: 'legacy', position: nav.pose.position.voxelCoordinates,
          crossSectionScale: num(nav.zoomFactor, s.zoomFactor, s.crossSectionScale),
          projectionScale: num(s.perspectiveZoom, nav.perspectiveZoom, s.projectionScale)}; }"""
STATE_KEYS_JS = """() => { const s = viewer.state.toJSON(); const o = {...s}; delete o.layers;
  return JSON.stringify(o).slice(0, 2000); }"""
PANELS_JS = """() => Array.from(document.querySelectorAll('.neuroglancer-rendered-data-panel'))
  .map(e => e.getBoundingClientRect()).filter(r => r.width > 50 && r.height > 50)
  .map(r => ({x: r.x, y: r.y, w: r.width, h: r.height})).sort((a, b) => a.x - b.x)"""
# Make sure the wheel lands on the panel: an onboarding overlay (FlyWire's
# tutorial) would otherwise swallow it. Returns what had to be disabled.
UNBLOCK_JS = """([x, y]) => { const removed = [];
  for (let i = 0; i < 8; ++i) {
    const e = document.elementFromPoint(x, y);
    if (!e || e.closest('.neuroglancer-rendered-data-panel')) break;
    removed.push(e.className && e.className.toString ? e.className.toString() : e.tagName);
    e.style.pointerEvents = 'none';
  }
  const e = document.elementFromPoint(x, y);
  return {removed, onPanel: !!(e && e.closest('.neuroglancer-rendered-data-panel'))}; }"""
VIEWER_CASES = (("wheel_up", -100, ()), ("wheel_down", 100, ()), ("wheel_up_3px", -3, ()),
                ("ctrl_wheel_up", -100, ("Control",)), ("ctrl_wheel_up_3px", -3, ("Control",)),
                ("ctrl_wheel_down", 100, ("Control",)))


def classify(before, after):
    dpos = [a - b for a, b in zip(after["position"], before["position"])]

    def ratio(k):
        return after[k] / before[k] if before.get(k) and after.get(k) else 1.0

    xs, ps = ratio("crossSectionScale"), ratio("projectionScale")
    effects = []
    if any(abs(d) > 1e-6 for d in dpos):
        effects.append("move " + ",".join(f"{d:+.3g}" for d in dpos))
    if abs(xs - 1) > 1e-6:
        effects.append(f"2D zoom x{xs:.4g}")
    if abs(ps - 1) > 1e-6:
        effects.append(f"3D zoom x{ps:.4g}")
    return dict(dpos=dpos, xs_ratio=xs, proj_ratio=ps, effect="; ".join(effects) or "none")


def viewers(args):
    """Plain vs Ctrl wheel, by pane, in three deployments. Only the public EM
    layer is kept (no auth); a 2-panel xy-3d layout puts the 2D pane left."""
    import copy
    from urllib.parse import quote

    from ngllib.chrome import ChromeRenderer

    r = ChromeRenderer(**GEOMETRY, screenshot_format="png")
    r.open()
    out = {}
    try:
        r.reset_to(r.default_state())
        base = copy.deepcopy(r._base_state)
        base["layers"] = [layer for layer in base.get("layers", []) if layer.get("type") == "image"]
        base["layout"] = "xy-3d"
        page = r.page
        for name, prefix in {"bundled": None, **DEPLOYMENTS}.items():
            rows = []
            try:
                if prefix is not None:
                    page.goto(prefix + "#!" + quote(json.dumps(base)), timeout=90_000)
                page.wait_for_function(
                    "() => window.viewer && document.querySelectorAll("
                    "'.neuroglancer-rendered-data-panel').length >= 2", timeout=90_000)
                page.wait_for_timeout(6000)
                page.keyboard.press("Escape")
                panels = page.evaluate(PANELS_JS)
                print("VIEWER", name, "panels", panels, "title", page.title(), flush=True)
                print("STATE", name, page.evaluate(STATE_KEYS_JS), flush=True)
                assert len(panels) == 2, f"{name}: expected the xy-3d two-panel layout"
                for pane, box in zip(("2d", "3d"), panels):
                    cx, cy = box["x"] + box["w"] / 2, box["y"] + box["h"] / 2
                    for case, dy, mods in VIEWER_CASES:
                        unblock = page.evaluate(UNBLOCK_JS, [cx, cy])
                        page.mouse.move(cx, cy)
                        before = page.evaluate(READ_JS)
                        for k in mods:
                            page.keyboard.down(k)
                        page.mouse.wheel(0, dy)
                        for k in mods:
                            page.keyboard.up(k)
                        page.wait_for_timeout(500)
                        after = page.evaluate(READ_JS)
                        page.mouse.move(0, 0)
                        row = dict(viewer=name, pane=pane, case=case, deltaY=dy,
                                   schema=before["schema"],
                                   scales_read=[before.get("crossSectionScale"),
                                                before.get("projectionScale")],
                                   on_panel=unblock["onPanel"], unblocked=unblock["removed"],
                                   **classify(before, after))
                        rows.append(row)
                        print("WHEEL", json.dumps(row), flush=True)
                page.screenshot(path=str(args.out/f"viewer_{name}.png"))
            except Exception as e:      # a deployment that will not load is a finding, not a crash
                rows.append(dict(viewer=name, error=f"{type(e).__name__}: {e}"[:400]))
                print("VIEWER-ERROR", name, rows[-1]["error"], flush=True)
            out[name] = rows
    finally:
        r.close()
    (args.out/"viewers.json").write_text(json.dumps(out, indent=2))
    print("VIEWERS-DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("semantics", "parity", "viewers"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--notches", type=int, default=1,
                    help="parity: config.json wheel_notches for both backends")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    globals()[args.mode](args)


if __name__ == "__main__":
    main()
