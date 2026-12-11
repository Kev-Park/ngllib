"""moderngl/EGL renderer for the 3D-projection pane.

Promoted from the parity spike harness after 3D-pane block-SSIM 0.845 median
against browser captures. All lighting/overlay constants are NG-source-exact
(google/neuroglancer master, retrieved 2026-08-27):
- mesh/frontend.ts + perspective_view/panel.ts: Gouraud lighting
  factor = |dot(n, l)| * 0.8 + 0.2, light = -(R(q) @ z) (headlight).
- axes_lines.ts + panel.ts: axis lines through position, pure R/G/B
  alpha 0.5, 1px, half-length = zoom * min(w,h)/h / 4, ONE-SIDED toward
  +axis (browser-observed).
- panel.ts drawSliceViews: the section plane is the CROSS-SECTION
  VIEWPORT's rect (xs_scale x 900 CSS px x 4nm wide, x 867 tall), centered
  at position in the z-plane, EM-textured, opaque, lit by 0.2 + |l_z|*0.8.

VRAM discipline (native-renderer design constraint): meshes are indexed
buffers (~3x smaller than tri-soup) held under an LRU byte budget — GPU
memory is statically bounded, no growth-until-restart.
"""

from __future__ import annotations

import os
from collections import OrderedDict

import numpy as np

from .camera import projection_camera


class MeshRenderer:
    """Offscreen renderer for one (width, height) pane geometry.

    `width`/`height` are the pane's true captured pixels BELOW the toolbar
    (450 x 433 at capture scale 0.5) so the optical center and aspect match
    the browser; the 3D pane is composited pane2d.PANE_3D_SHIFT rows lower
    than the 2D pane's toolbar offset.
    """

    VAO_BUDGET_BYTES = 2 << 30

    @classmethod
    def vao_budget_bytes(cls, requested: int | None = None) -> int:
        """GPU-resident mesh budget for THIS process (NGL_NATIVE_VAO_LRU_MB).

        One MeshRenderer per process, so the card carries processes x this.
        The 2 GB default was sized for a lone renderer: at 24-32 runners per
        3090 it is a 48-64 GB claim on a 24 GB card, and under random actions
        (a new neuron every 300 steps, ~10 MB of VAO each) the caches filled
        at ~1.2 GB/process/hour until the card was full (2026-09-12).
        Production 32x1 survived only because a trained policy turns neurons
        over far more slowly. Size it as (VRAM_MB - baseline) / processes_per_GPU;
        ~200 MB still holds dozens of meshes for an env that shows one at a time.
        """
        if requested is not None:
            return int(requested)
        mb = os.environ.get("NGL_NATIVE_VAO_LRU_MB")
        return (int(mb) << 20) if mb else cls.VAO_BUDGET_BYTES

    @staticmethod
    def _egl_device_kw() -> dict:
        from .egl_device import device_kwargs

        return device_kwargs()

    @classmethod
    def _create_context(cls, moderngl):
        """A standalone GL 3.3 context, portable across the machines it runs on.

        Linux: headless EGL, on the GPU the job was assigned (resolved through
        the EGL/CUDA mapping, which also accepts CUDA UUID assignments). A
        machine with NO assignment (a proofreader's Linux desktop) may fall
        back to the platform default if EGL is unusable; an ASSIGNED GPU that
        cannot be mapped still fails loudly -- silently rendering on another
        GPU was a real bug once (co-pane, 2026-10-01). Windows and macOS have
        no EGL: they get the native WGL / CGL context.
        NGL_GL_BACKEND=egl|default forces a choice; none disables GL.
        """
        import sys

        forced = os.environ.get("NGL_GL_BACKEND")
        if forced == "none":            # tests the viewer's no-GL fallback
            raise RuntimeError("OpenGL disabled by NGL_GL_BACKEND=none")
        linux = sys.platform.startswith("linux")
        # require=330: macOS only hands out a core profile when asked for one.
        if forced == "default" or (forced is None and not linux):
            return moderngl.create_context(standalone=True, require=330)
        assigned = ("CUDA_VISIBLE_DEVICES" in os.environ
                    or "NGL_EGL_DEVICE" in os.environ)
        try:
            return moderngl.create_context(standalone=True, backend="egl",
                                           **cls._egl_device_kw())
        except Exception as first:
            if assigned:
                raise
            # Unassigned: EGL device 0 may be one that cannot initialise (a
            # headless Mesa machine lists its DRM devices before the llvmpipe
            # software device), so try the others before the window system.
            for index in range(1, 16):
                try:
                    return moderngl.create_context(standalone=True, backend="egl",
                                                   device_index=index)
                except Exception:  # noqa: BLE001 - next device, or past the last
                    continue
            if forced == "egl":
                raise first
            return moderngl.create_context(standalone=True, require=330)

    def resize(self, width: int, height: int) -> None:
        """Render target size in pixels (the interactive viewer's panes
        follow the window; the RL panes never change)."""
        width, height = max(1, int(width)), max(1, int(height))
        if self.fbo is not None and (width, height) == (self.width, self.height):
            return
        if self.fbo is not None:
            self.fbo.release()
            self._color.release()
            self._depth.release()
        self.width, self.height = width, height
        self._color = self.ctx.texture((width, height), 4)
        self._depth = self.ctx.depth_texture((width, height))
        self.fbo = self.ctx.framebuffer(
            color_attachments=[self._color], depth_attachment=self._depth)

    def __init__(self, width: int, height: int,
                 mesh_budget_bytes: int | None = None, mesh_slots: int | None = None,
                 strict_budget: bool = False):
        import moderngl

        self._moderngl = moderngl
        self.ctx = self._create_context(moderngl)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.fbo = None
        self.resize(width, height)
        self.prog = self.ctx.program(
            vertex_shader="""#version 330
                uniform mat4 mvp;
                uniform vec4 light;   // xyz dir (pre-scaled 0.8), w ambient
                in vec3 pos; in vec3 nrm;
                out float v_l;
                void main() {
                    gl_Position = mvp * vec4(pos, 1.0);
                    v_l = abs(dot(normalize(nrm), light.xyz)) + light.w;
                }""",
            fragment_shader="""#version 330
                uniform vec3 color;
                uniform float alpha;
                in float v_l;
                out vec4 frag;
                void main() { frag = vec4(color * v_l, alpha); }""",
        )
        self.prog["alpha"].value = 1.0
        self.line_prog = self.ctx.program(
            vertex_shader="""#version 330
                uniform mat4 mvp;
                in vec3 pos; in vec4 col;
                out vec4 v_c;
                void main() {
                    gl_Position = mvp * vec4(pos, 1.0);
                    v_c = col;
                }""",
            fragment_shader="""#version 330
                in vec4 v_c; out vec4 frag;
                void main() { frag = v_c; }""",
        )
        self.plane_prog = self.ctx.program(
            vertex_shader="""#version 330
                uniform mat4 mvp;
                in vec3 pos; in vec2 uv;
                out vec2 v_uv;
                void main() {
                    gl_Position = mvp * vec4(pos, 1.0);
                    v_uv = uv;
                }""",
            fragment_shader="""#version 330
                uniform sampler2D em;
                uniform float lfac;
                in vec2 v_uv; out vec4 frag;
                void main() {
                    // RGB: Neuroglancer draws the SAME segmentation layer on
                    // the perspective view's cross-section, so the plane is
                    // tinted, not grey. A greyscale plane is uploaded with
                    // its three channels equal, so this covers both.
                    frag = vec4(texture(em, v_uv).rgb * lfac, 1.0);
                }""",
        )
        # LRU mesh VAOs: root_id -> (vao, [vbo, ibo], bytes)
        self._vaos: OrderedDict[str, tuple] = OrderedDict()
        # Per-frame geometry lives in FIXED buffers written in place. The
        # plane quad, the axis lines and the EM texture used to be created and
        # released on every step; the driver does not hand released VRAM back
        # to the process (measured 2026-09-12: one env, torch allocator flat at
        # 114 MiB and the mesh LRU bounded at 200 MiB, yet the process grew
        # ~4.5 GB/h of GL memory -- alloc/free churn fragmenting the pool).
        # A buffer that is only ever rewritten cannot fragment anything.
        self._quad_vbo = self.ctx.buffer(reserve=4 * 5 * 4)
        self._quad_vao = self.ctx.vertex_array(
            self.plane_prog, [(self._quad_vbo, "3f 2f", "pos", "uv")])
        self._line_vbo = self.ctx.buffer(reserve=6 * 7 * 4)
        self._line_vao = self.ctx.vertex_array(
            self.line_prog, [(self._line_vbo, "3f 4f", "pos", "col")])
        self._ov_cap = 64 * 7 * 4
        self._ov_vbo = self.ctx.buffer(reserve=self._ov_cap)
        self._ov_vao = self.ctx.vertex_array(
            self.line_prog, [(self._ov_vbo, "3f 4f", "pos", "col")])
        # EM plane textures, one per tile SHAPE ever seen (fine tile, coarse
        # tile, pick_depth's 2x2 dummy -- a handful per run), each rewritten.
        self._plane_tex: dict[tuple[int, int], object] = {}
        self._budget = self.vao_budget_bytes(mesh_budget_bytes)
        # Mesh storage is a POOL OF SLOTS, not one allocation per mesh. A slot
        # is a VBO + IBO + VAO created on first use and grown (orphaned) only
        # when a mesh exceeds its capacity, so capacities are monotone and GL
        # allocation events stay O(slots + growths) instead of O(episodes).
        # The per-mesh alloc/release LRU this replaces leaked ~half of every
        # evicted mesh to driver-side fragmentation (2026-09-12, see the
        # per-frame note above); eviction here is a dict pop, no GL call.
        # The byte budget sets the slot COUNT. Capacity floats with the
        # largest mesh each slot has held (~95 MB average after 12 min of
        # random neurons, 2026-09-12), so the count is what bounds VRAM:
        # a trained policy shows one neuron at a time and needs 2-3 slots;
        # evicting a still-selected mesh only costs an async refetch.
        self._n_slots = (int(mesh_slots) if mesh_slots
                         else max(2, min(64, self._budget // self.SLOT_NOMINAL_BYTES)))
        # strict_budget (the interactive viewer and its Environment backend):
        # there the slot count must cover every segment on screen at once --
        # a proofreader, or an exploring agent, keeps dozens selected -- so it
        # cannot also be what bounds memory: 32 slots each ratcheted up to the
        # largest mesh they ever held is gigabytes per process, on the card
        # AND in host memory (the driver mirrors buffer storage; 32 envs grew
        # 98 -> 264 GB in an hour, 2026-12-11). With strict_budget the byte
        # budget is enforced: over it, the least recently drawn meshes are
        # evicted and their slots' storage given back (see _enforce_budget).
        self._strict = bool(strict_budget)
        self._free = []                       # emptied slots (strict_budget only)
        self._slots: list[dict] = []          # created lazily, index = slot id
        # root_id -> (slot id, index count); insertion order is LRU order.
        self._vaos: OrderedDict[str, tuple[int, int]] = OrderedDict()

    SLOT_NOMINAL_BYTES = 32 << 20   # budget / this = slot count
    _strict = False                 # set per instance by strict_budget
    _free = ()                      # emptied slots; a list once strict_budget frees one

    @property
    def _vao_bytes(self) -> int:
        """Bytes of GL storage the slots currently hold (capacity, not use)."""
        return sum(sl["vcap"] + sl["icap"] for sl in self._slots)

    def has_mesh(self, root_id: str) -> bool:
        return root_id in self._vaos

    def _acquire_slot(self) -> int:
        if self._free:
            *self._free, sid = self._free
            return sid
        if len(self._slots) < self._n_slots:
            vbo = self.ctx.buffer(reserve=1024)
            ibo = self.ctx.buffer(reserve=1024)
            vao = self.ctx.vertex_array(
                self.prog, [(vbo, "3f 3f", "pos", "nrm")], index_buffer=ibo)
            self._slots.append({"vbo": vbo, "ibo": ibo, "vao": vao,
                                "vcap": 1024, "icap": 1024})
            return len(self._slots) - 1
        # Every slot holds a mesh: evict the least recently drawn.
        _, (sid, _) = self._vaos.popitem(last=False)
        return sid

    def _fill_slot(self, sid: int, vdata: bytes, idata: bytes) -> None:
        sl = self._slots[sid]
        if len(vdata) > sl["vcap"]:
            sl["vbo"].orphan(len(vdata)); sl["vcap"] = len(vdata)
        if len(idata) > sl["icap"]:
            sl["ibo"].orphan(len(idata)); sl["icap"] = len(idata)
        sl["vbo"].write(vdata)
        sl["ibo"].write(idata)

    def load_mesh(self, root_id: str, vertices_nm, faces,
                  normals=None, replace: bool = False) -> None:
        """Indexed draw with smooth per-vertex normals (precomputed via
        `normals`, e.g. by em.worker_mesh, or derived here); LRU-evicts
        past budget.

        `replace=True` swaps an already-resident mesh, which is how the
        progressive path refines a coarse level once the fine one lands.
        """
        sid = None
        if root_id in self._vaos:
            if not replace:
                self._vaos.move_to_end(root_id)
                return
            sid, _ = self._vaos.pop(root_id)   # refine in place, same slot
        v = np.asarray(vertices_nm, dtype="f4")
        f = np.asarray(faces, dtype="i4")
        if normals is not None:
            vn = np.asarray(normals, dtype="f4")
        else:
            e1 = v[f[:, 1]] - v[f[:, 0]]
            e2 = v[f[:, 2]] - v[f[:, 0]]
            fn = np.cross(e1, e2)
            vn = np.zeros_like(v)
            for k in range(3):
                np.add.at(vn, f[:, k], fn)
            vn /= (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-9)
        if sid is None:
            sid = self._acquire_slot()
        self._fill_slot(sid, np.hstack([v, vn.astype("f4")]).tobytes(),
                        f.tobytes())
        self._vaos[root_id] = (sid, int(f.size))
        if self._strict:
            self._enforce_budget()

    def _enforce_budget(self) -> None:
        """Hold the slots' total storage under the byte budget: evict the
        least recently drawn meshes and shrink their slots back to nothing.
        The mesh just loaded stays even if it alone is over the budget (the
        caller is about to draw it). A shrink is a GL reallocation, the event
        the slot pool exists to avoid, but only this many happen: one per
        mesh that did not fit."""
        while self._vao_bytes > self._budget and len(self._vaos) > 1:
            _, (sid, _) = self._vaos.popitem(last=False)
            sl = self._slots[sid]
            sl["vbo"].orphan(1024)
            sl["ibo"].orphan(1024)
            sl["vcap"] = sl["icap"] = 1024
            self._free = [*self._free, sid]

    @staticmethod
    def _as_ids(root_id):
        """`select` toggles a SET of segments, so every draw path takes either
        a single id (legacy callers) or a sequence of them."""
        if isinstance(root_id, (str, int)):
            return [str(root_id)]
        return [str(r) for r in root_id]

    def _draw_meshes(self, ids, colors) -> None:
        """One draw per loaded segment, each in its own colour. Segments whose
        mesh has not arrived yet are simply skipped -- the pane shows what is
        loaded rather than raising mid-frame."""
        for i, rid in enumerate(ids):
            entry = self._vaos.get(rid)
            if entry is None:
                continue
            sid, n_idx = entry
            self.prog["color"].value = tuple(float(c) for c in colors[i])
            self._slots[sid]["vao"].render(mode=4, vertices=n_idx)
            self._vaos.move_to_end(rid)

    @staticmethod
    def _rot(q):
        x, y, z, w = q
        n = (x * x + y * y + z * z + w * w) ** 0.5 or 1.0
        x, y, z, w = x / n, y / n, z / n, w / n
        return np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])

    orthographic = False      # the interactive viewer's `o`; RL panes stay perspective
    background = (0.0, 0.0, 0.0)   # 3D clear colour (the viewer's background toggle)

    def _matrices(self, position_nm, quat, zoom_nm):
        view, proj = projection_camera(
            position_nm, quat, zoom_nm, self.width, self.height,
            orthographic=self.orthographic)
        return view, proj

    def _draw_plane(self, mvp_b, pos, em_tile, em_extent_nm, lfac, axes=(0, 1, 2)):
        """A textured section through `pos`: texture columns run along axis
        `axes[0]`, rows along `axes[1]`, the plane is normal to `axes[2]`.
        `axes` are axis indices, or three unit vectors (a rotated section)."""
        arr = np.ascontiguousarray(em_tile)
        if arr.ndim != 3:
            # Greyscale: replicate so one shader path serves both.
            arr = np.ascontiguousarray(np.repeat(arr[..., None], 3, axis=2))
        shape = (arr.shape[1], arr.shape[0])
        tex = self._plane_tex.get(shape)
        if tex is None:
            tex = self._plane_tex[shape] = self.ctx.texture(shape, 3)
        tex.write(arr.tobytes())
        tex.use(0)
        hx, hy = em_extent_nm[0] / 2.0, em_extent_nm[1] / 2.0
        u, v, _ = axes
        rows = []
        for su, sv, tu, tv in ((-1, -1, 0, 0), (1, -1, 1, 0), (-1, 1, 0, 1), (1, 1, 1, 1)):
            if np.ndim(u):                  # rotated: corners along the given directions
                p = list(np.asarray(pos, np.float64) + su * hx * np.asarray(u) + sv * hy * np.asarray(v))
            else:
                # pos stays float32, so the arithmetic matches the RL path bit for bit.
                p = list(pos)
                p[u] = p[u] + su * hx
                p[v] = p[v] + sv * hy
            rows += [*p, tu, tv]
        quad = np.array(rows, dtype="f4")
        self._quad_vbo.write(quad.tobytes())
        self.plane_prog["mvp"].write(mvp_b)
        self.plane_prog["lfac"].value = float(lfac)
        self._quad_vao.render(mode=5)  # TRIANGLE_STRIP

    def render(self, root_id, position_nm, quat, zoom_nm,
               color, em_tile=None, em_extent_nm=None,
               em_gain: float = 1.0, axis_lines: bool = True,
               markers=(), polylines=(), mesh_alpha: float = 1.0, planes=()) -> np.ndarray:
        """Full 3D pane: mesh(es) + section plane + axis lines. (H, W, 3) uint8.

        `root_id` is one id or a sequence of them; `color` is correspondingly
        one RGB triple or one per id. `markers` are (xyz_nm, rgba) points
        drawn as small 3D crosses (multicut points, annotations); `polylines`
        are (points_nm (n, 3), rgba) paths (find path). Both are drawn over
        the meshes, as Neuroglancer draws annotations. `mesh_alpha` < 1 (the
        3D opacity slider) blends the meshes over the opaque section plane,
        without depth writes -- per-mesh, not per-triangle, ordering. `planes`
        adds sections in other orientations, (tile, extent_nm, (u, v, w) axes or unit vectors),
        as the 4-panel layout shows all three.
        """
        view, proj = self._matrices(position_nm, quat, zoom_nm)
        mvp = (proj @ view).astype("f4")
        mvp_b = mvp.T.copy().tobytes()  # column-major
        pos = np.asarray(position_nm, dtype="f4")
        self.fbo.use()
        self.fbo.clear(*self.background, 1.0)

        ldir = -(self._rot(quat) @ np.array([0.0, 0.0, 1.0]))
        ldir /= np.linalg.norm(ldir) + 1e-9

        self.prog["mvp"].write(mvp_b)
        self.prog["light"].value = (*(ldir * 0.8), 0.2)
        ids = self._as_ids(root_id)
        # `color` is one RGB triple (single-id callers) or one per id. An empty
        # selection draws no mesh at all -- NG's state with everything hidden.
        single = isinstance(root_id, (str, int)) or (
            len(color) > 0 and not isinstance(color[0],
                                              (list, tuple, np.ndarray)))
        colors = [color] * len(ids) if single else list(color)
        lfac = (0.2 + abs(ldir[2]) * 0.8) * em_gain

        def sections():
            if em_tile is not None:
                self._draw_plane(mvp_b, pos, em_tile, em_extent_nm, lfac)
            for tile, ext, axes in planes:
                facing = abs(float(np.dot(ldir, axes[2]))) if np.ndim(axes[2]) else abs(ldir[axes[2]])
                self._draw_plane(mvp_b, pos, tile, ext, (0.2 + facing * 0.8) * em_gain, axes)
        if mesh_alpha >= 1.0:
            self._draw_meshes(ids, colors)
            sections()
        else:
            sections()
            mgl = self._moderngl
            self.ctx.enable(mgl.BLEND)
            self.ctx.blend_func = mgl.SRC_ALPHA, mgl.ONE_MINUS_SRC_ALPHA
            self.fbo.depth_mask = False
            self.prog["alpha"].value = float(max(0.0, mesh_alpha))
            self._draw_meshes(ids, colors)
            self.prog["alpha"].value = 1.0
            self.fbo.depth_mask = True
            self.ctx.disable(mgl.BLEND)

        self.ctx.enable(self._moderngl.BLEND)
        self.line_prog["mvp"].write(mvp_b)
        if axis_lines:
            # Axis lines, one-sided toward +axis.
            al = zoom_nm * (min(self.width, self.height) / self.height) / 4.0
            verts = []
            for i, col in enumerate([(1, 0, 0, 0.5), (0, 1, 0, 0.5),
                                     (0, 0, 1, 0.5)]):
                a = np.zeros(3); a[i] = al
                verts += [*pos, *col, *(pos + a), *col]
            self._line_vbo.write(np.array(verts, dtype="f4").tobytes())
            self._line_vao.render(mode=1)  # LINES
        overlay = self._overlay_vertices(markers, polylines, zoom_nm)
        if overlay.size:
            # Over the meshes, as annotations are: no depth test.
            # Same fixed-buffer rule as the axis lines: grown (orphaned) only
            # when a frame needs more room, never allocated per frame.
            self.ctx.disable(self._moderngl.DEPTH_TEST)
            data = overlay.tobytes()
            if len(data) > self._ov_cap:
                self._ov_cap = max(len(data), 2 * self._ov_cap)
                self._ov_vbo.orphan(self._ov_cap)
            self._ov_vbo.write(data)
            self._ov_vao.render(mode=1, vertices=overlay.size // 7)
            self.ctx.enable(self._moderngl.DEPTH_TEST)
        self.ctx.disable(self._moderngl.BLEND)

        px = np.frombuffer(self.fbo.read(components=4), dtype=np.uint8)
        return px.reshape(self.height, self.width, 4)[::-1, :, :3].copy()

    @staticmethod
    def _overlay_vertices(markers, polylines, zoom_nm) -> np.ndarray:
        """LINES vertices (x y z r g b a) for 3D crosses and path segments."""
        verts = []
        r = zoom_nm / 120.0                       # cross arm: a fixed fraction of the view
        for xyz, col in markers:
            p = np.asarray(xyz, dtype="f4")
            for axis in range(3):
                d = np.zeros(3, "f4"); d[axis] = r
                verts += [*(p - d), *col, *(p + d), *col]
        for pts, col in polylines:
            pts = np.asarray(pts, dtype="f4").reshape(-1, 3)
            for a, b in zip(pts[:-1], pts[1:]):
                verts += [*a, *col, *b, *col]
        return np.asarray(verts, dtype="f4")

    def pick_depth(self, root_id, position_nm, quat, zoom_nm,
                   plane_extent_nm=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Depth buffer of the PICKABLE content (mesh + section plane) at the
        given state, plus (view, proj) for unprojection.

        NG's move-to-mouse-position picks whatever pickable layer is under
        the cursor — the cross-section EM slice included — so the plane
        participates here even though clicks on it land on the z-plane.
        Returns depth as (H, W) float32, GL origin already flipped to
        image order (row 0 = top).
        """
        view, proj = self._matrices(position_nm, quat, zoom_nm)
        mvp_b = (proj @ view).astype("f4").T.copy().tobytes()
        pos = np.asarray(position_nm, dtype="f4")
        self.fbo.use()
        self.fbo.clear(0.0, 0.0, 0.0, 1.0)
        self.prog["mvp"].write(mvp_b)
        self.prog["light"].value = (0.0, 0.0, 0.8, 0.2)
        ids = self._as_ids(root_id)
        self._draw_meshes(ids, [(1.0, 1.0, 1.0)] * len(ids))
        if plane_extent_nm is not None:
            # Depth-only participation: a 1px dummy texture is enough.
            dummy = np.zeros((2, 2), dtype=np.uint8)
            self._draw_plane(mvp_b, pos, dummy, plane_extent_nm, 1.0)
        depth = np.frombuffer(self._depth.read(), dtype="f4").reshape(
            self.height, self.width)[::-1].copy()
        return depth, view, proj

    def close(self) -> None:
        self.ctx.release()
