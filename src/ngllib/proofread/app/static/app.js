// Front end of the proofreading viewer. Rendering, picking and every state
// change happen in the Python engine; this page lays out FlyWire's controls,
// forwards raw input, and draws the frames it gets back.
"use strict";

const $ = (id) => document.getElementById(id);
const el = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v !== undefined && v !== null && v !== false) e.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids) if (k !== null && k !== undefined) e.append(k);
  return e;
};

let ws = null;
let ui = null;
let spTab = "Rendering";
let spOpen = false;
const panes = {};          // name -> {div, canvas, ctx, scalebar}
let paneOrder = [];
let maximized = null;
let hoverPane = null;
let pendingMove = null;
let statusTimer = null;
let toastTimer = null;

// ------------------------------------------------------------------ socket

function send(msg) {
  if (ws && ws.readyState === 1) ws.send(JSON.stringify(msg));
}
const cmd = (name, args = {}) => send({ t: "cmd", name, args });

function connect() {
  $("conn").classList.remove("hidden");
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => {
    $("conn").classList.add("hidden");
    send({ t: "hello" });
    sendResize();
  };
  ws.onclose = () => { $("conn").textContent = "Disconnected from the viewer, reconnecting..."; $("conn").classList.remove("hidden"); setTimeout(connect, 1000); };
  ws.onmessage = (ev) => {
    if (typeof ev.data === "string") {
      const m = JSON.parse(ev.data);
      if (m.t === "ui") onUI(m);
      return;
    }
    onFrame(ev.data);
  };
}

function onFrame(buf) {
  const bytes = new Uint8Array(buf);
  const n = bytes[0];
  const name = new TextDecoder().decode(bytes.subarray(1, 1 + n));
  const dv = new DataView(buf, 1 + n, 36);
  const seq = dv.getUint32(0);
  const view = [dv.getFloat64(4), dv.getFloat64(12), dv.getFloat64(20), dv.getFloat64(28)];
  const blob = new Blob([bytes.subarray(37 + n)], { type: "image/jpeg" });
  createImageBitmap(blob).then((bmp) => {
    const p = panes[name];
    if (p) {
      if (p.canvas.width !== bmp.width || p.canvas.height !== bmp.height) {
        p.canvas.width = bmp.width; p.canvas.height = bmp.height;
      }
      if (p.bmp) p.bmp.close();
      p.bmp = bmp; p.view = view;
      drawPane(p);
      p.seq = seq;
    } else {
      bmp.close();
    }
    send({ t: "ack", pane: name });
  }).catch(() => send({ t: "ack", pane: name }));
}

// ------------------------------------------------------------------ panes

// Screen right / down axes of each cross-section (as the engine's AXES).
const PANE_UV = { xy: [0, 1], xz: [0, 2], yz: [2, 1] };

// Drag prediction: a slice drag moves the view by exactly the mouse delta, so
// the last frame is drawn shifted to where the view will be; frames that lag
// the drag are shifted by what they lag. FlyWire pans on the GPU at display
// rate; this keeps panning as smooth when the engine renders slower.
function drawPane(p) {
  if (!p.bmp) return;
  const uv = PANE_UV[p.name];
  let ox = 0, oy = 0;
  if (uv && p.pred && p.view) {
    ox = (p.view[uv[0]] - p.pred[uv[0]]) / p.view[3];
    oy = (p.view[uv[1]] - p.pred[uv[1]]) / p.view[3];
    if (!p.drag && ((Math.abs(ox) < 0.5 && Math.abs(oy) < 0.5) || performance.now() > p.predUntil)) {
      p.pred = null; ox = 0; oy = 0;
    }
  }
  if (ox || oy) {
    p.ctx.fillStyle = "#000";
    p.ctx.fillRect(0, 0, p.canvas.width, p.canvas.height);
  }
  p.ctx.drawImage(p.bmp, Math.round(ox), Math.round(oy));
}

function predictDrag(p, x, y) {
  const d = p.drag, uv = PANE_UV[p.name];
  if (!d.moved && Math.hypot(x - d.x0, y - d.y0) < 4) return;   // the engine's click slop
  d.moved = true;
  p.pred = d.pos0.slice();
  p.pred[uv[0]] -= (x - d.x0) * d.s;
  p.pred[uv[1]] -= (y - d.y0) * d.s;
  drawPane(p);
}

function paneLabel(name) { return name === "3d" ? "3d" : name; }

function buildPanes(layout, names) {
  const host = $("panels");
  host.innerHTML = "";
  for (const k of Object.keys(panes)) delete panes[k];
  const shown = maximized && names.includes(maximized) ? [maximized] : names;
  host.className = shown.length === 1 ? "single" : (shown.length === 4 ? "l4panel" : "xy-3d");
  for (const name of shown) {
    const canvas = el("canvas", { tabindex: 0 });
    const div = el("div", { class: "pane", "data-pane": name });
    div.style.gridArea = shown.length === 1 ? "only" : (name === "3d" ? "p3d" : name);
    div.append(canvas);
    const btns = el("div", { class: "pbtns" },
      el("button", { title: "Maximize / restore this panel", onclick: () => { maximized = maximized ? null : name; buildPanes(ui.layout, ui.panes); } }, "◻"),
      el("button", { title: "Toggle 4panel layout", onclick: () => { maximized = null; cmd("layout", { layout: ui.layout === "4panel" ? "xy-3d" : "4panel" }); } }, "◱"));
    div.append(btns);
    let scalebar = null;
    if (name === "3d") {
      const cb = el("input", { type: "checkbox", onchange: () => cmd("toggle", { key: "showSlices" }) });
      div.append(el("label", { class: "slices" }, "Slices ", cb));
    } else {
      scalebar = el("div", { class: "scalebar" }, el("span"), el("div", { class: "bar" }));
      div.append(scalebar);
      if (shown.length > 2) div.append(el("span", { class: "label" }, name));
    }
    host.append(div);
    panes[name] = { name, div, canvas, ctx: canvas.getContext("2d"), scalebar, seq: 0 };
    attachInput(name, canvas);
  }
  paneOrder = shown;
  requestAnimationFrame(sendResize);
}

function sendResize() {
  const sizes = {};
  for (const [name, p] of Object.entries(panes)) {
    const r = p.canvas.getBoundingClientRect();
    if (r.width > 0 && r.height > 0) sizes[name] = [Math.round(r.width), Math.round(r.height)];
  }
  send({ t: "resize", panes: sizes, scale: 1 });
}
new ResizeObserver(() => sendResize()).observe($("panels"));

// ------------------------------------------------------------------ input

function mods(e) { return { ctrl: e.ctrlKey || e.metaKey, shift: e.shiftKey, alt: e.altKey }; }

// Moves are coalesced to one message per animation frame; every other event
// flushes the pending move first, so the engine sees input in order.
function flushMove() { if (pendingMove) { const m = pendingMove; pendingMove = null; send(m); } }

// Touch: Neuroglancer's touch bindings (FlyWire keeps them), sent as the
// mouse / wheel / key messages they stand for. One finger: hold = move to
// the point, double tap = select, drag = z (slices) or rotate (3D). Two
// fingers: drag = translate, pinch = zoom, twist = rotate in plane, three
// two-finger taps = snap.
let lastTouch = 0;
function attachTouch(name, canvas, pos) {
  const pts = new Map();               // pointerId -> {x, y}
  let g = null;                        // the gesture in progress
  let taps = [];                       // recent one-finger taps (t, x, y)
  let twoTaps = [];                    // recent two-finger taps (t)
  const is3d = name === "3d";
  const centroid = () => { const a = [...pts.values()]; return { x: (a[0].x + a[1].x) / 2, y: (a[0].y + a[1].y) / 2 }; };
  const spread = () => { const [a, b] = [...pts.values()]; return Math.hypot(b.x - a.x, b.y - a.y); };
  const angle = () => { const [a, b] = [...pts.values()]; return Math.atan2(b.y - a.y, b.x - a.x); };
  const none = { ctrl: false, shift: false, alt: false };
  const endDrag = () => { if (g && g.dragging) { send({ t: "up", pane: name, button: 0, buttons: 0, ...g.last, ...g.mods }); g.dragging = false; } };
  const startDrag = (q, m) => { g.dragging = true; g.mods = m; g.last = q; send({ t: "down", pane: name, button: 0, buttons: 1, ...q, ...m }); };
  canvas.addEventListener("pointerdown", (e) => {
    if (e.pointerType !== "touch") return;
    e.preventDefault(); e.stopImmediatePropagation();
    flushMove();
    canvas.setPointerCapture(e.pointerId);
    hoverPane = name;
    lastTouch = performance.now();
    pts.set(e.pointerId, pos(e));
    if (pts.size === 1) {
      const q = pos(e);
      send({ t: "move", pane: name, buttons: 0, ...q, ...none });
      g = { n: 1, start: q, moved: false, t0: performance.now(), acc: 0 };
      g.hold = setTimeout(() => {          // touchhold1: move to the point
        if (g && g.n === 1 && !g.moved) {
          g.held = true;
          send({ t: "down", pane: name, button: 2, buttons: 2, ...q, ...none });
          send({ t: "up", pane: name, button: 2, buttons: 0, ...q, ...none });
        }
      }, 500);
    } else if (pts.size === 2) {
      if (g) { clearTimeout(g.hold); endDrag(); }
      g = { n: 2, c0: centroid(), d0: spread(), a0: angle(), moved: false, t0: performance.now(), zoomAcc: 0, rotAcc: 0 };
    }
  }, { capture: true });
  canvas.addEventListener("pointermove", (e) => {
    if (e.pointerType !== "touch" || !pts.has(e.pointerId)) return;
    e.preventDefault(); e.stopImmediatePropagation();
    pts.set(e.pointerId, pos(e));
    if (!g) return;
    if (g.n === 1 && pts.size === 1) {
      const q = pos(e);
      if (!g.moved && Math.hypot(q.x - g.start.x, q.y - g.start.y) < 8) return;
      if (!g.moved) { g.moved = true; clearTimeout(g.hold); if (is3d) startDrag(g.start, none); }
      if (is3d) {                         // touchtranslate1 in 3D: rotate
        g.last = q;
        send({ t: "move", pane: name, buttons: 1, ...q, ...none });
      } else {                            // touchtranslate1 in a slice: z
        const dy = q.y - (g.lastY ?? g.start.y);
        g.lastY = q.y;
        g.acc += dy;
        while (Math.abs(g.acc) >= 12) {
          const s = Math.sign(g.acc);
          g.acc -= s * 12;
          send({ t: "wheel", pane: name, dy: s, ...q, ...none });
        }
      }
    } else if (g.n === 2 && pts.size === 2) {
      const c = centroid(), d = spread(), a = angle();
      if (!g.moved && Math.hypot(c.x - g.c0.x, c.y - g.c0.y) < 8 && Math.abs(d - g.d0) < 8 && Math.abs(a - g.a0) < 0.05) return;
      if (!g.moved) { g.moved = true; startDrag(g.c0, { ctrl: false, shift: is3d, alt: false }); }
      g.last = c;                         // touchtranslate2: translate
      send({ t: "move", pane: name, buttons: 1, ...c, ...g.mods });
      g.zoomAcc += Math.log(d / Math.max(1, g.dPrev ?? g.d0));   // touchpinch: zoom
      g.dPrev = d;
      while (Math.abs(g.zoomAcc) >= 0.1) {
        const s = Math.sign(g.zoomAcc);
        g.zoomAcc -= s * 0.1;
        send({ t: "wheel", pane: name, dy: -s, ...c, ctrl: !is3d, shift: false, alt: false });
      }
      let da = a - (g.aPrev ?? g.a0);     // touchrotate: rotate in plane, 5 degree steps (r / e)
      if (da > Math.PI) da -= 2 * Math.PI;
      if (da < -Math.PI) da += 2 * Math.PI;
      g.aPrev = a;
      g.rotAcc += da;
      const step = Math.PI / 36;
      while (Math.abs(g.rotAcc) >= step) {
        const s = Math.sign(g.rotAcc);
        g.rotAcc -= s * step;
        send({ t: "key", key: s > 0 ? "e" : "r", code: s > 0 ? "KeyE" : "KeyR", ...none });
      }
    }
  }, { capture: true });
  const lift = (e) => {
    if (e.pointerType !== "touch" || !pts.has(e.pointerId)) return;
    e.preventDefault(); e.stopImmediatePropagation();
    lastTouch = performance.now();
    const q = pos(e);
    pts.delete(e.pointerId);
    if (!g) return;
    const now = performance.now();
    if (g.n === 1) {
      clearTimeout(g.hold);
      endDrag();
      if (!g.moved && !g.held && now - g.t0 < 300) {        // a tap
        taps = taps.filter((t) => now - t.t < 350 && Math.hypot(t.x - q.x, t.y - q.y) < 25);
        if (taps.length) { taps = []; send({ t: "dblclick", pane: name, ...q, ...none }); }   // touchtap1x2: select
        else taps.push({ t: now, x: q.x, y: q.y });
      }
      g = null;
    } else if (g.n === 2) {
      endDrag();
      if (!g.moved && now - g.t0 < 300 && pts.size === 1) {
        twoTaps = twoTaps.filter((t) => now - t < 700);
        twoTaps.push(now);
        if (twoTaps.length >= 3) { twoTaps = []; send({ t: "key", key: "z", code: "KeyZ", ...none }); }   // touchtap2x3: snap
      }
      g = pts.size ? { n: 0 } : null;   // the remaining finger starts nothing
    } else if (!pts.size) {
      g = null;
    }
  };
  canvas.addEventListener("pointerup", lift, { capture: true });
  canvas.addEventListener("pointercancel", lift, { capture: true });
}

function attachInput(name, canvas) {
  const pos = (e) => { const r = canvas.getBoundingClientRect(); return { x: e.clientX - r.left, y: e.clientY - r.top }; };
  attachTouch(name, canvas, pos);
  canvas.addEventListener("pointerdown", (e) => {
    flushMove();
    canvas.setPointerCapture(e.pointerId);
    canvas.focus({ preventScroll: true });
    send({ t: "down", pane: name, button: e.button, buttons: e.buttons, ...pos(e), ...mods(e) });
    const p = panes[name];
    // Shift+drag does not pan a slice; Alt+drag may move an annotation instead.
    if (p && PANE_UV[name] && e.button === 0 && !e.shiftKey && !e.altKey && p.view && !(ui && ui.oblique)) {
      const q = pos(e);
      p.drag = { x0: q.x, y0: q.y, pos0: (p.pred || p.view).slice(0, 3), s: p.view[3], moved: false };
    }
    e.preventDefault();
  });
  canvas.addEventListener("pointerup", (e) => {
    flushMove();
    const p = panes[name];
    if (p && p.drag) {
      const q = pos(e);
      predictDrag(p, q.x, q.y);
      p.drag = null;
      p.predUntil = performance.now() + 1000;    // until a frame catches up
    }
    send({ t: "up", pane: name, button: e.button, buttons: e.buttons, ...pos(e), ...mods(e) });
  });
  canvas.addEventListener("pointermove", (e) => {
    hoverPane = name;
    const first = pendingMove === null;
    pendingMove = { t: "move", pane: name, buttons: e.buttons, ...pos(e), ...mods(e) };
    const p = panes[name];
    if (p && p.drag && (e.buttons & 1)) { const q = pos(e); predictDrag(p, q.x, q.y); }
    if (first) requestAnimationFrame(flushMove);
  });
  canvas.addEventListener("pointerleave", () => { flushMove(); send({ t: "leave", pane: name }); });
  canvas.addEventListener("dblclick", (e) => {
    e.preventDefault();
    if (performance.now() - lastTouch < 800) return;     // a touch double tap already selected
    flushMove(); send({ t: "dblclick", pane: name, ...pos(e), ...mods(e) });
  });
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    flushMove();
    send({ t: "wheel", pane: name, dy: e.deltaY, ...pos(e), ...mods(e) });
  }, { passive: false });
}

const typing = () => {
  const a = document.activeElement;
  return a && (a.tagName === "INPUT" && a.type !== "checkbox" && a.type !== "range" || a.tagName === "TEXTAREA" || a.tagName === "SELECT");
};

document.addEventListener("keydown", (e) => {
  if (typing() || !$("dialog-backdrop").classList.contains("hidden")) {
    if (e.key === "Escape") closeDialog();
    return;
  }
  const ctrl = e.ctrlKey || e.metaKey;
  const k = e.key.toLowerCase();
  if (!ctrl && k === "h") { showHelp(); e.preventDefault(); return; }
  if (!ctrl && !e.shiftKey && k === "n") { $("add-layer").click(); e.preventDefault(); return; }   // add layer
  if (ctrl && e.shiftKey && k === "j") { showJSON(); e.preventDefault(); return; }
  if (ctrl && !e.shiftKey && /^Digit[1-9]$/.test(e.code)) {          // Ctrl+1-9: that layer's controls
    const L = ui && ui.layers.filter((x) => !ui.deleted.includes(x.key))[+e.code.slice(5) - 1];
    if (L) { openSidePanel(L.key); e.preventDefault(); }
    return;
  }
  if (ctrl && e.shiftKey && k === "s") { $("share").click(); e.preventDefault(); return; }   // save state
  if (ctrl && e.shiftKey && k === "r") { showJSON(); e.preventDefault(); return; }          // raw state
  if (!ctrl && e.key === "\\") { toggleStats(); e.preventDefault(); return; }            // statistics
  if (ctrl && !["z", "s", "=", "+", "-", "_", "x", "m"].includes(k)) return;   // leave browser shortcuts alone
  if (["Space", "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(e.code) || ctrl) e.preventDefault();
  flushMove();
  send({ t: "key", key: e.key, code: e.code, ...mods(e) });
});

// ------------------------------------------------------------------ UI snapshot

function fmt(v) { return Math.floor(v).toString(); }

function onUI(m) {
  if (m.error) {
    $("conn").innerHTML = "";
    $("conn").append(el("div", {}, "The viewer could not start:"), el("pre", {}, m.error),
      el("div", { class: "hint" }, "If the dataset needs a CAVE token, set one with the account button."));
    $("conn").classList.remove("hidden");
    return;
  }
  const prev = ui;
  ui = m;
  if (m.gl_error && !(prev && prev.gl_error)) toast(m.gl_error);
  renderStats();
  if (!prev || prev.layout !== m.layout || JSON.stringify(prev.panes) !== JSON.stringify(m.panes)) buildPanes(m.layout, m.panes);
  // top bar
  $("voxel").textContent = m.voxel.map((v) => +v.toFixed(2)).join("×") + " nm³";
  for (let i = 0; i < 3; i++) {
    const inp = $("pos-" + i);
    if (document.activeElement !== inp) inp.value = fmt(m.position[i]);
  }
  $("cursor").textContent = m.cursor ? `${fmt(m.cursor[0])}, ${fmt(m.cursor[1])}, ${fmt(m.cursor[2])}` : "";
  $("undo-view").disabled = !m.can_undo;
  $("redo-view").disabled = !m.can_redo;
  const ds = $("dataset");
  if (!prev || prev.dataset !== m.dataset || ds.options.length === 0) {
    ds.innerHTML = "";
    for (const [k, title] of Object.entries(m.datasets)) ds.append(el("option", { value: k, selected: k === m.dataset }, "Dataset: " + title));
  }
  const em = $("edit-mode");
  em.textContent = m.edits === "remote" ? "edits: server" : "edits: sandboxed";
  em.classList.toggle("remote", m.edits === "remote");
  $("busy").textContent = m.busy ? m.busy + "…" : "";
  $("busy").classList.toggle("hidden", !m.busy);
  // layers: rebuilt only when their structure changes (a rebuild between
  // mousedown and mouseup would swallow the click); the hover id updates in place
  const tabKey = JSON.stringify([m.layers, m.deleted, m.settings.image.visible, m.settings.segmentation.visible, spOpen && spLayer()]);
  if (tabKey !== lastTabKey) { renderLayerTabs(m); lastTabKey = tabKey; }
  const hov = document.querySelector(".ltab .hov");
  if (hov) hov.textContent = m.hover ? (m.hover.selected && m.hover.root ? `${m.hover.sv}→${m.hover.root}` : m.hover.sv) : "";
  // panes: scale bars, slices checkbox, loading spinners
  for (const [name, p] of Object.entries(panes)) {
    if (p.scalebar) {
      p.scalebar.classList.toggle("hidden", !m.settings.showScaleBar);
      setScaleBar(p.scalebar, m.nm_per_css_px, p.canvas.getBoundingClientRect().width);
    }
    const cb = p.div.querySelector(".slices input");
    if (cb) cb.checked = m.settings.showSlices;
    p.div.classList.toggle("loading", name === "3d" ? m.loading.meshes > 0 : m.loading.tiles > 0);
  }
  // status line
  if (!prev || prev.status.time !== m.status.time) showStatus(m.status.text);
  if (spOpen && !sidePanelBusy()) {
    const key = JSON.stringify([m.settings, m.segments, m.proofread, m.tool, m.timestamp, m.annotations, m.selected_annotation, m.busy, m.edits, m.deleted]);
    if (key !== lastSpKey) { renderSidePanel(); lastSpKey = key; }
  }
}
let lastTabKey = null;
let lastSpKey = null;

function setScaleBar(sb, nmPerPx, width) {
  const target = nmPerPx * width / 6;
  const p = Math.pow(10, Math.floor(Math.log10(target)));
  let nice = p;
  for (const f of [1, 2, 5, 10]) if (f * p <= target) nice = f * p;
  const label = nice >= 1000 ? `${+(nice / 1000).toFixed(2)} µm` : `${+nice.toFixed(1)} nm`;
  sb.firstChild.textContent = label;
  sb.lastChild.style.width = `${Math.round(nice / nmPerPx)}px`;
}

function showStatus(text) {
  const sb = $("statusbar");
  clearTimeout(statusTimer);
  if (!text) { sb.classList.add("hidden"); return; }
  $("status-text").textContent = text;
  sb.classList.remove("hidden");
  statusTimer = setTimeout(() => sb.classList.add("hidden"), 8000);
}

function toast(text, action, onAction) {
  const t = $("toast");
  t.innerHTML = "";
  t.append(text);
  if (action) t.append(el("button", { onclick: () => { onAction(); t.classList.add("hidden"); } }, action));
  t.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.add("hidden"), 6000);
}

function renderLayerTabs(m) {
  const host = $("layer-tabs");
  host.innerHTML = "";
  m.layers.forEach((L, i) => {
    if (m.deleted.includes(L.key)) return;
    const on = m.settings[L.key].visible;
    const tab = el("div", { class: "ltab" + (on ? "" : " off") + (spOpen && spLayer() === L.key ? " selected" : ""), title: "Click: toggle visibility. Ctrl+click: layer options." },
      el("span", { class: "num" }, String(i + 1)), el("span", { class: "name" }, L.name));
    if (L.key === "segmentation") tab.append(el("span", { class: "hov" }));
    const x = el("span", { class: "x", title: "Delete layer" }, "×");
    x.addEventListener("click", (e) => {
      e.stopPropagation();
      cmd("delete_layer", { layer: L.key });
      toast(`${L.name} layer deleted.`, "Undo?", () => cmd("restore_layer", { layer: L.key }));
    });
    tab.append(x);
    tab.addEventListener("click", (e) => {
      if (e.ctrlKey || e.metaKey) { openSidePanel(L.key); return; }
      cmd("layer_visible", { layer: L.key });
    });
    // macOS turns Ctrl+click into a context-menu event and never fires click.
    tab.addEventListener("contextmenu", (e) => {
      if (e.ctrlKey) { e.preventDefault(); openSidePanel(L.key); }
    });
    host.append(tab);
  });
}

// ------------------------------------------------------------------ side panel

function spLayer() { return $("sp-layer").value || "segmentation"; }

function openSidePanel(layer) {
  spOpen = true;
  $("sidepanel").classList.remove("hidden");
  renderSidePanel(true);
  if (layer) { $("sp-layer").value = layer; renderSidePanel(true); }
  lastTabKey = null;
  requestAnimationFrame(sendResize);
}
function closeSidePanel() { spOpen = false; lastTabKey = null; $("sidepanel").classList.add("hidden"); requestAnimationFrame(sendResize); }

let spDrag = false;
document.addEventListener("pointerup", () => { spDrag = false; });
function sidePanelBusy() {
  const a = document.activeElement;
  // Defer rebuilds while a slider is dragged or text is being typed (an empty
  // focused box, e.g. right after adding an ID, does not block them).
  return spDrag || (a && $("sp-body").contains(a) && a.value !== ""
    && (a.tagName === "INPUT" && ["text", "datetime-local"].includes(a.type) || a.tagName === "TEXTAREA"));
}

function slider(label, layer, key, value) {
  const val = el("span", { class: "val" }, (+value).toFixed(2));
  const r = el("input", { type: "range", min: 0, max: 1, step: 0.01, value });
  r.addEventListener("pointerdown", () => { spDrag = true; });
  r.addEventListener("input", () => { val.textContent = (+r.value).toFixed(2); cmd("set", { layer, key, value: +r.value }); });
  return el("div", { class: "row" }, el("label", {}, label), r, val);
}
function choice(label, layer, key, value, options) {
  const s = el("select", { onchange: () => cmd("set", { layer, key, value: typeof value === "number" ? +s.value : s.value }) });
  for (const [v, t] of options) s.append(el("option", { value: v }, t));
  s.value = value;
  return el("div", { class: "row" }, el("label", {}, label), s);
}
function check(label, layer, key, value) {
  const c = el("input", { type: "checkbox", checked: value, onchange: () => cmd("set", { layer, key, value: c.checked }) });
  return el("div", { class: "row" }, c, el("label", {}, label));
}
function btn(text, title, onclick, cls = "", disabled = false) {
  return el("button", { title, onclick, class: cls, disabled }, text);
}
function copy(text, what) {
  navigator.clipboard?.writeText(text).then(() => toast(`Copied ${what}.`), () => toast("Copy failed (clipboard unavailable)."));
}

function renderSidePanel(force) {
  if (!ui) return;
  const focused = document.activeElement;
  const refocus = focused && $("sp-body").contains(focused) && focused.placeholder;
  try { buildSidePanel(); } finally {
    if (refocus) { const n = $("sp-body").querySelector(`[placeholder="${refocus}"]`); if (n) n.focus(); }
  }
}

function buildSidePanel() {
  const layerSel = $("sp-layer");
  const cur = layerSel.value;
  layerSel.innerHTML = "";
  ui.layers.forEach((L, i) => { if (!ui.deleted.includes(L.key)) layerSel.append(el("option", { value: L.key }, `${i + 1} - ${L.name}`)); });
  layerSel.value = cur || "segmentation";
  if (!layerSel.value) layerSel.value = "segmentation";
  const layer = spLayer();
  const tabs = layer === "segmentation" ? ["Rendering", "Graph", "Annotations", "Transform"] : ["Rendering", "Transform"];
  if (!tabs.includes(spTab)) spTab = tabs[0];
  const th = $("sp-tabs");
  th.innerHTML = "";
  for (const t of tabs) th.append(el("span", { class: t === spTab ? "sel" : "", onclick: () => { spTab = t; renderSidePanel(true); } }, t));
  const body = $("sp-body");
  const scroll = body.parentElement.scrollTop;
  body.innerHTML = "";
  const s = ui.settings;
  if (spTab === "Transform") {
    renderTransformTab(body, layer);
  } else if (layer === "image") {
    body.append(el("div", { class: "sec" }, "Rendering"), slider("Opacity", "image", "opacity", s.image.opacity));
  } else if (spTab === "Rendering") {
    const g = s.segmentation;
    // Sections as FlyWire's Rendering tab groups them.
    body.append(el("div", { class: "sec" }, "2D Visualization"),
      slider("Opacity (on)", "segmentation", "selectedAlpha", g.selectedAlpha),
      slider("Opacity (off)", "segmentation", "notSelectedAlpha", g.notSelectedAlpha),
      slider("Saturation", "segmentation", "saturation", g.saturation),
      choice("Resolution (slice)", "segmentation", "sliceResolution", g.sliceResolution || 1,
        [[1, "full"], [2, "1/2"], [4, "1/4"], [8, "1/8"]]),
      el("div", { class: "sec" }, "3D Visualization"),
      choice("Resolution (mesh)", "segmentation", "meshResolution", g.meshResolution || "full",
        [["full", "full"], ["coarse", "coarse"]]),
      slider("Opacity (3d)", "segmentation", "objectAlpha", g.objectAlpha),
      check("Load layer meshes", "segmentation", "meshes", g.meshes),
      // FlyWire's sources (graphene info, the m783 export) serve no skeletons,
      // so, as there, the box is kept in the state and loads nothing.
      check("Load layer skeletons", "segmentation", "skeletons", g.skeletons !== false),
      el("div", { class: "hint" }, "This layer's source has no skeletons."),
      el("div", { class: "sec" }, "Segment Selection"),
      check("Ignore segment interactions", "segmentation", "ignoreSegmentInteractions", !!g.ignoreSegmentInteractions),
      check("Hide segment ID 0", "segmentation", "hideSegmentZero", g.hideSegmentZero),
      check("Highlight on hover", "segmentation", "hoverHighlight", g.hoverHighlight));
    const add = el("input", { class: "text", placeholder: "Enter segment IDs", spellcheck: "false" });
    const doAdd = () => { const ids = add.value.split(/[^0-9]+/).filter(Boolean); if (ids.length) cmd("add_segments", { ids }); add.value = ""; };
    add.addEventListener("keydown", (e) => { if (e.key === "Enter") doAdd(); });
    const segs = ui.segments;
    const allVis = segs.length > 0 && segs.every((x) => x.visible);
    const allCb = el("input", { type: "checkbox", checked: allVis, title: "Show / hide all", onchange: () => cmd("all_visible", { value: allCb.checked }) });
    body.append(el("div", { class: "sec" }, `Segments (${segs.filter((x) => x.visible).length}/${segs.length})`),
      el("div", { class: "row" }, add, btn("+", "Add", doAdd)),
      el("div", { class: "row" }, allCb,
        btn("Copy all", "Copy all segment IDs", () => copy(ui.segments.map((x) => x.id).join(", "), "all segment IDs")),
        btn("Copy visible", "Copy visible segment IDs", () => copy(ui.segments.filter((x) => x.visible).map((x) => x.id).join(", "), "visible segment IDs")),
        btn("Clear", "Remove all segments (Ctrl+Shift+X)", () => cmd("clear_segments"))));
    const list = el("div", { class: "seglist" });
    for (const x of segs) {
      const cb = el("input", { type: "checkbox", checked: x.visible, onchange: () => cmd("segment_visible", { id: x.id, value: cb.checked }) });
      const col = el("input", { type: "color", value: x.color, title: "Segment colour", onchange: () => cmd("segment_color", { id: x.id, color: col.value }) });
      const id = el("span", { class: "id", title: "Click to copy" + (x.local ? " (sandboxed edit result)" : ""), onclick: () => copy(x.id, "segment ID") }, x.id + (x.local ? " *" : ""));
      id.style.background = x.color;
      list.append(el("div", { class: "seg" }, cb, col, id, el("button", { class: "rm", title: "Remove", onclick: () => cmd("remove_segment", { id: x.id }) }, "×")));
    }
    body.append(list);
    // FlyWire's "Omni Segment Info" group fills only when a state's layer names
    // an Omni export (its `segmentMetadata` JSON); FlyWire's datasets name none,
    // so there, as here, the group is empty.
    const omni = el("details", { class: "omni" },
      el("summary", { class: "sec", title: "Filled only by an Omni segment-metadata export; this layer has none." },
        "Omni Segment Info"));
    omni.open = omniOpen;
    omni.addEventListener("toggle", () => { omniOpen = omni.open; });
    body.append(omni);
  } else if (spTab === "Graph") {
    renderGraphTab(body);
  } else {
    renderAnnotationsTab(body);
  }
  body.parentElement.scrollTop = scroll;
}

// Transform: the source -> viewer coordinate map, as Neuroglancer's Transform
// tab lays it out (one row per output dimension: scale column, then offset).
// Read-only: editing it would only misalign the layers.
function renderTransformTab(body, layer) {
  const src = (ui.sources || {})[layer];
  if (!src) { body.append(el("div", { class: "hint" }, "No source loaded.")); return; }
  const dims = ["x", "y", "z"];
  const t = el("table", { class: "xform" });
  t.append(el("tr", {}, el("th", {}, ""), ...dims.map((d) => el("th", {}, `${d} (${+src.resolution[dims.indexOf(d)].toFixed(2)} nm)`)), el("th", {}, "offset")));
  dims.forEach((d, i) => t.append(el("tr", {}, el("th", {}, `${d}'`),
    ...dims.map((_, j) => el("td", {}, i === j ? String(+(src.resolution[j] / ui.voxel[i]).toFixed(4)) : "0")), el("td", {}, "0"))));
  body.append(el("div", { class: "sec" }, "Source dimensions"), t,
    el("div", { class: "hint" }, `Output dimensions: ${dims.map((d, i) => `${d}' ${+ui.voxel[i].toFixed(2)} nm`).join(", ")}. ` +
      `Bounds (source voxels): ${src.lo.join(", ")} – ${src.hi.join(", ")}.`));
}

function nm2vox(nm) { return nm.map((v, i) => Math.floor(v / ui.voxel[i])); }

let timeDraft = "";
let annTag = "";          // Annotations tab: list filter by tag
let omniOpen = false;     // Rendering tab: Omni Segment Info expanded

function renderGraphTab(body) {
  const pr = ui.proofread;
  const mc = pr.multicut;
  const armed = ui.tool === "multicut";
  const groupCol = mc.active === "red" ? "#ff6b6b" : "#7aa2ff";
  const toggle = btn("●↔●", "Toggle Multi-Cut Group (g)", () => cmd("switch_group"));
  toggle.style.color = groupCol;
  body.append(el("div", { class: "sec" }, "Multicut"),
    el("div", { class: "btnrow" },
      btn("◦", "Set split point (then Ctrl+click on the segment)", () => cmd("split_point_tool"), armed ? "armed" : ""),
      toggle,
      btn("✔", "Perform Multi-Cut", () => cmd("multicut"), "", !(mc.red.length && mc.blue.length) || !!ui.busy),
      btn("✖", "Abort", () => cmd("abort")),
      btn("🔮", "Split preview", () => cmd("split_preview"), "", !(mc.red.length && mc.blue.length))));
  const pts = el("div", { class: "pts" });
  for (const p of mc.red) pts.append(el("div", { class: "red" }, nm2vox(p.nm).join(", ")));
  for (const p of mc.blue) pts.append(el("div", { class: "blue" }, nm2vox(p.nm).join(", ")));
  body.append(pts);
  body.append(el("div", { class: "sec" }, "Multicut Opacity"),
    slider("Surrounding segments:", "segmentation", "multicutOpacity", ui.settings.segmentation.multicutOpacity));
  // Time control
  const dt = el("input", { type: "datetime-local", class: "text", step: 1 });
  if (ui.timestamp) {
    const d = new Date(ui.timestamp * 1000);
    dt.value = new Date(d.getTime() - d.getTimezoneOffset() * 60000).toISOString().slice(0, 19);
  } else if (timeDraft) {
    dt.value = timeDraft;                    // a date being entered survives panel rebuilds
  }
  dt.addEventListener("input", () => { timeDraft = dt.value; });
  body.append(el("div", { class: "sec" }, "Time Control"),
    el("div", { class: "row" }, dt,
      btn("✔", "View the segmentation at this time", () => { if (dt.value) cmd("timestamp", { value: new Date(dt.value).getTime() / 1000 }); }),
      btn("✖", "Back to the latest segmentation", () => cmd("timestamp", { value: null }))));
  // Find path
  const parmed = ui.tool === "path";
  const pp = pr.path.points;
  body.append(el("div", { class: "sec" }, "Find Path"),
    el("div", { class: "btnrow" },
      el("input", { type: "color", class: "swatch", value: ui.settings.segmentation.pathColor || "#ffff00", title: "Path colour",
        onchange: (e) => cmd("set", { layer: "segmentation", key: "pathColor", value: e.target.value }) }),
      btn("◦", "Select source and target (Ctrl+click two points)", () => cmd("path_tool"), parmed ? "armed" : ""),
      btn("✔", "Find path", () => cmd("find_path"), "", pp.length !== 2),
      btn("✖", "Clear", () => cmd("clear_path"))));
  const ppl = el("div", { class: "pts" });
  pp.forEach((p, i) => ppl.append(el("div", {}, (i ? "target " : "source ") + nm2vox(p.nm).join(", "))));
  body.append(ppl, check("Precision mode", "segmentation", "pathPrecision", !!ui.settings.segmentation.pathPrecision),
    el("div", { class: "hint" }, "Select a source and target to find a (very rough) path between the two."));
  // Sandboxed edit history (simulator only; FlyWire has no edit undo)
  body.append(el("div", { class: "sec" }, "Edits"),
    el("div", { class: "btnrow" },
      btn("Undo edit", "Undo the last merge / split", () => cmd("undo_edit"), "", !!ui.busy),
      btn("Redo edit", "Redo", () => cmd("redo_edit"), "", !!ui.busy)),
    el("div", { class: "hint" }, ui.edits === "remote" ? "Edits are written to the server." : "Edits are sandboxed: nothing is written to the server."));
}

function renderAnnotationsTab(body) {
  const anns = ui.annotations || [];
  const A = ui.settings.annotation || {};
  const armed = ui.tool === "annotation";
  const file = el("input", { type: "file", accept: ".csv,text/csv", class: "hidden" });
  file.addEventListener("change", async () => {
    const text = await file.files[0].text();
    // x,y,z[,segment ids separated by spaces[,tags separated by spaces]]; a header row is skipped
    const rows = text.split(/\r?\n/).map((l) => l.split(/[,;\t]/))
      .filter((r) => r.length >= 3 && r.slice(0, 3).every((v) => v.trim() !== "" && Number.isFinite(+v)));
    const points = rows.map((r) => [+r[0], +r[1], +r[2], ...(r[3] || "").trim().split(/\s+/).filter((x) => /^\d+$/.test(x))]);
    const tags = rows.map((r) => (r[4] || "").trim().split(/\s+/).filter(Boolean));
    cmd("import_annotations", { points, tags });
  });
  body.append(el("div", { class: "sec" }, "Visualization"),
    slider("Fill opacity", "annotation", "fillOpacity", A.fillOpacity ?? 0),
    check("Bracket shortcuts show segmentation", "annotation", "bracketShowsSegmentation", !!A.bracketShowsSegmentation),
    check("Annotation selection shows segmentation", "annotation", "selectionShowsSegmentation", !!A.selectionShowsSegmentation));
  const tags = [...new Set(anns.flatMap((a) => a.tags || []))].sort();
  if (annTag && !tags.includes(annTag)) annTag = "";
  const tagSel = el("select", { title: "Filter annotation list by tag", onchange: () => { annTag = tagSel.value; renderSidePanel(true); } },
    el("option", { value: "" }, "View all"), ...tags.map((t) => el("option", { value: t }, t)));
  tagSel.value = annTag;
  body.append(el("div", { class: "row" }, el("label", {}, "Filter annotation list by tag:"), tagSel));
  body.append(el("div", { class: "sec" }, "Annotations"),
    el("div", { class: "btnrow" },
      btn("• Point", "Point tool (then Ctrl+click)", () => cmd("annotation_tool"), armed ? "armed" : ""),
      btn("Export CSV", "Download the annotations", () => {
        const rows = ["x,y,z,segments,tags"].concat((ui.annotations || []).map((a) =>
          `${a.point.map((v) => Math.floor(v)).join(",")},${(a.segments || []).join(" ")},${(a.tags || []).join(" ")}`));
        download(new Blob([rows.join("\n")], { type: "text/csv" }), "annotations.csv");
      }),
      btn("Import CSV", "Load points from a CSV (x,y,z in voxels)", () => file.click())), file,
    check("Select segments on import", "annotation", "selectSegmentsOnImport", !!A.selectSegmentsOnImport),
    el("div", { class: "row" }, el("input", { type: "color", class: "swatch", value: A.color || "#ffff00", title: "Annotation colour",
      onchange: (e) => cmd("set", { layer: "annotation", key: "color", value: e.target.value }) })));
  const sel = anns[ui.selected_annotation];
  if (sel) {
    const idx = ui.selected_annotation;
    const ti = el("input", { class: "text", placeholder: "Tags (comma separated)", spellcheck: "false" });
    ti.value = (sel.tags || []).join(", ");
    const save = () => cmd("annotation_tags", { index: idx, tags: ti.value.split(",") });
    ti.addEventListener("keydown", (e) => { if (e.key === "Enter") { save(); ti.blur(); } });
    ti.addEventListener("change", save);
    body.append(el("div", { class: "row" }, el("label", {}, `Annotation ${idx + 1} tags`), ti));
  }
  const list = el("div");
  // Neuroglancer's default annotation: the volume's bounds (Shift+B draws it).
  const src = (ui.sources || {}).segmentation;
  if (src && !annTag) {
    const lo = src.lo.map((v, d) => Math.round(v * src.resolution[d] / ui.voxel[d]));
    const hi = src.hi.map((v, d) => Math.round(v * src.resolution[d] / ui.voxel[d]));
    const row = el("div", { class: "ann bounds", title: "Click to move to its centre; Shift+B shows it" },
      el("span", {}, "▢"), el("span", {}, `(${lo.join(", ")})–(${hi.join(", ")})`), el("span", { class: "dim" }, "Data Bounds"));
    row.addEventListener("click", () => cmd("set_position", { position: lo.map((v, d) => (v + hi[d]) / 2) }));
    list.append(row);
  }
  anns.forEach((a, i) => {
    if (annTag && !(a.tags || []).includes(annTag)) return;
    const row = el("div", { class: "ann" + (i === ui.selected_annotation ? " sel" : ""), title: "Click to select and move here" },
      el("span", {}, `${i + 1}.`), el("span", {}, a.point.map((v) => Math.floor(v)).join(", ")),
      el("span", { class: "dim" }, [...(a.segments || []), ...(a.tags || []).map((t) => "#" + t)].join(" ")),
      el("button", { class: "rm icon small", title: "Delete", onclick: (e) => { e.stopPropagation(); cmd("delete_annotation", { index: i }); } }, "×"));
    row.addEventListener("click", () => cmd("select_annotation", { index: i }));
    list.append(row);
  });
  body.append(list);
}

function download(blob, name) {
  const a = el("a", { href: URL.createObjectURL(blob), download: name });
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

// ------------------------------------------------------------------ dialogs

function openDialog(title, ...content) {
  $("dlg-title").textContent = title;
  const b = $("dlg-body");
  b.innerHTML = "";
  b.append(...content);
  $("dialog-backdrop").classList.remove("hidden");
}
function closeDialog() { $("dialog-backdrop").classList.add("hidden"); }
$("dlg-close").onclick = closeDialog;
$("dialog-backdrop").addEventListener("pointerdown", (e) => { if (e.target === $("dialog-backdrop")) closeDialog(); });

const KEYS = [
  ["Global", [["Ctrl+Z / Ctrl+Shift+Z", "Undo / redo (viewer state)"], ["l", "Recolor segments"], ["Ctrl+Shift+X", "Clear segments"],
    ["s", "Toggle slices in 3D"], ["b", "Toggle scale bar"], ["Shift+B", "Toggle default annotations (volume bounds)"], ["n", "Add layer"], ["a", "Toggle axis lines"], ["o", "Toggle orthographic 3D projection"],
    ["1 – 9", "Toggle layer visibility"], ["Ctrl+1 – 9", "Layer controls"],
    ["h", "Help"], ["Space / Shift+Space", "Cycle layout"], ["g", "Switch multicut group"], ["i / u", "Segmentation opacity − / +"],
    ["x", "Dismiss status message"], ["Ctrl+Shift+J / Ctrl+Shift+R", "Show JSON state"],
    ["Ctrl+Shift+S", "Save state (copy the JSON)"], ["\\", "Statistics"]]],
  ["All data panels", [["Arrow keys", "x / y ± 1"], [", / .", "z ∓ 1 (Shift ×10)"], ["z", "Snap to the nearest axis-aligned orientation"],
    ["Ctrl+= / Ctrl+−", "Zoom in / out"], ["r / e", "Rotate about the view normal"], ["Shift+arrows", "Rotate about the view x / y"],
    ["m", "Two-point merge mode"], ["Ctrl+M", "Merge selected (refused: graph layers merge two points)"], ["c", "Two-point cut mode"], ["Ctrl+S", "Shatter (show supervoxels)"],
    ["Wheel", "z ± 1 (Shift ×10, Ctrl+Shift ×100); zoom in 3D"], ["Ctrl+wheel", "Zoom"], ["Double click", "Select / deselect segment"],
    ["Ctrl+click", "Place a point for the armed tool (multicut, find path, annotation)"],
    ["Right click", "Move to mouse position"], ["Ctrl+right click", "Select annotation"], ["[ / ]", "Previous / next annotation"],
    ["Alt+drag", "Move annotation"], ["Ctrl+Alt+right click", "Delete annotation"],
    ["Ctrl+Shift+click", "Refresh mesh"], ["Esc", "Cancel tool"]]],
  ["Slice view", [["Drag", "Translate"], ["Shift+drag", "Rotate"]]],
  ["Perspective view", [["Drag", "Rotate"], ["Shift+drag", "Translate"]]],
  ["Touch", [["Hold", "Move to the touched point"], ["Double tap", "Select / deselect segment"], ["One-finger drag", "z (slices) / rotate (3D)"],
    ["Two-finger drag", "Translate"], ["Pinch", "Zoom"], ["Two-finger twist", "Rotate in plane"], ["Three two-finger taps", "Snap"]]],
];

// Statistics (\): loading and render timings, as Neuroglancer's statistics panel.
let statsOn = false;
function toggleStats() { statsOn = !statsOn; $("stats").classList.toggle("hidden", !statsOn); if (ui) renderStats(); }
function renderStats() {
  if (!statsOn || !ui) return;
  const L = ui.loading || {};
  const rows = [["GL", ui.gl || "none (2D only)"], ["tiles loading", L.tiles ?? 0], ["meshes loading", L.meshes ?? 0],
    ["tile failures", L.failures ?? 0], ...Object.entries(ui.render_ms || {}).map(([k, v]) => [`render ${k}`, `${v} ms`])];
  $("stats").replaceChildren(...rows.map(([k, v]) => el("div", {}, el("span", { class: "k" }, k), " ", String(v))));
}

function showHelp() {
  const parts = [];
  for (const [title, rows] of KEYS) {
    parts.push(el("h4", {}, title));
    const t = el("table");
    for (const [k, v] of rows) t.append(el("tr", {}, el("td", { class: "k" }, k), el("td", {}, v)));
    parts.push(t);
  }
  openDialog("Keybindings", ...parts);
}

function showJSON() {
  if (!ui) return;
  const ta = el("textarea", { spellcheck: "false" });
  ta.value = JSON.stringify(ui.state, null, 2);
  openDialog("Viewer state (JSON)", ta, el("div", { class: "dlg-actions" },
    el("button", { onclick: () => { try { cmd("set_state", { state: JSON.parse(ta.value) }); closeDialog(); } catch (e) { toast("Invalid JSON: " + e.message); } } }, "Apply"),
    el("button", { onclick: () => copy(ta.value, "state JSON") }, "Copy")));
}

function showUser() {
  const inp = el("input", { class: "text", placeholder: "Paste a CAVE token", spellcheck: "false" });
  openDialog("Account",
    el("div", { class: "hint" }, "FlyWire data needs a CAVE token. Get one (log in with your FlyWire account), then paste it here; it is saved to ~/.cloudvolume/secrets/cave-secret.json on this computer."),
    el("div", { class: "row" }, el("a", { href: "https://global.daf-apis.com/auth/api/v1/create_token", target: "_blank", rel: "noopener" }, "Get a token")),
    el("div", { class: "row" }, inp),
    el("div", { class: "dlg-actions" }, el("button", { onclick: async () => {
      const r = await fetch("/api/token", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ token: inp.value }) });
      toast(r.ok ? "Token saved; restarting the viewer." : "Could not save the token.");
      closeDialog();
    } }, "Save")));
}

function screenshot() {
  const list = paneOrder.map((n) => panes[n]).filter(Boolean);
  if (!list.length) return;
  const rects = list.map((p) => p.div.getBoundingClientRect());
  const x0 = Math.min(...rects.map((r) => r.left)), y0 = Math.min(...rects.map((r) => r.top));
  const x1 = Math.max(...rects.map((r) => r.right)), y1 = Math.max(...rects.map((r) => r.bottom));
  const c = el("canvas"); c.width = x1 - x0; c.height = y1 - y0;
  const ctx = c.getContext("2d");
  list.forEach((p, i) => ctx.drawImage(p.canvas, rects[i].left - x0, rects[i].top - y0, rects[i].width, rects[i].height));
  c.toBlob((b) => download(b, `screenshot-${new Date().toISOString().replace(/[:.]/g, "-")}.png`));
}

// ------------------------------------------------------------------ chrome wiring

for (let i = 0; i < 3; i++) {
  const inp = $("pos-" + i);
  inp.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      const p = ui.position.slice();
      const v = parseFloat(inp.value);
      if (Number.isFinite(v)) { p[i] = v + 0.5; cmd("set_position", { position: p }); }
      inp.blur();
    } else if (e.key === "Escape") inp.blur();
  });
}
$("copy-pos").onclick = () => ui && copy(ui.position.map(fmt).join(", "), "position");
$("undo-view").onclick = () => cmd("undo_view");
$("redo-view").onclick = () => cmd("redo_view");
$("share").onclick = () => ui && copy(JSON.stringify(ui.state), "viewer state (JSON)");
$("dataset").onchange = () => { send({ t: "switch_dataset", dataset: $("dataset").value }); ui = null; };
$("controls-btn").onclick = () => (spOpen ? closeSidePanel() : openSidePanel());
$("sp-close").onclick = closeSidePanel;
$("sp-layer").onchange = () => renderSidePanel(true);
$("user-btn").onclick = showUser;
$("menu-btn").onclick = () => $("sidebar").classList.toggle("hidden");
$("more-btn").onclick = (e) => { e.stopPropagation(); $("more-menu").classList.toggle("hidden"); };
$("add-layer").onclick = () => {
  if (!ui || !ui.deleted.length) { toast("Only deleted layers can be re-added in this viewer."); return; }
  for (const k of ui.deleted) cmd("restore_layer", { layer: k });
};
document.addEventListener("click", () => $("more-menu").classList.add("hidden"));
document.addEventListener("click", (e) => {
  const a = e.target.closest("[data-act]");
  if (!a) return;
  e.preventDefault();
  $("sidebar").classList.add("hidden");
  ({ help: showHelp, json: showJSON, screenshot, "refresh-meshes": () => cmd("refresh_meshes"),
    background: () => cmd("toggle", { key: "lightBackground" }), stats: toggleStats,
    "undo-edit": () => cmd("undo_edit"), "redo-edit": () => cmd("redo_edit") })[a.dataset.act]?.();
});

// Read-only handle for debugging and the end-to-end tests.
window.__viewer = { panes, ui: () => ui };

connect();
