"""The viewer engine as an Environment backend, on the offline demo dataset."""

from __future__ import annotations

import numpy as np
import pytest

from ngllib import Environment
from ngllib.errors import RendererError
from ngllib.proofread import demo
from ngllib.proofread.app.renderer import TOOLBAR_CSS, ViewerRenderer
from ngllib.renderer import Renderer


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setenv("NGLLIB_DEMO_DIR", str(tmp_path_factory.mktemp("demo")))
    backend = ViewerRenderer(dataset="demo", left_pane=True, right_pane=True)
    assert isinstance(backend, Renderer)
    e = Environment(backend=backend, orientation="euler", mask_ui=False)
    try:
        e.reset(seed=0)
    except RendererError as err:            # a machine without OpenGL 3.3
        mp.undo()
        pytest.skip(str(err))
    yield e
    e.close()
    mp.undo()


def action(env, **kw):
    a = {k: np.zeros(s.shape, s.dtype) if hasattr(s, "shape") and s.shape else 0
         for k, s in env.action_space.spaces.items()}
    a["modifiers"] = np.zeros(3, np.int8)
    a.update(kw)
    return a


def test_observation_has_the_shared_geometry_and_both_panes(env):
    obs, _ = env.reset(seed=0)
    img = obs["image"]
    assert img.shape == (450, 900, 3) and img.dtype == np.uint8
    band = round(TOOLBAR_CSS * 0.5)
    assert not img[:band].any()                                   # the toolbar band
    assert img[band:, :450].std() > 10                            # the cross-section
    assert img[band:, 450:].any()                                 # the selected segment in 3D
    assert env.unwrapped._renderer.timeouts == 0
    backend = env.unwrapped._renderer
    seg = backend.hv.viewer.state["segments"][0]
    zmax = backend.mesh_zmax(seg)                                 # the loaded mesh's top, in voxels
    assert zmax is not None and 0 < zmax <= demo.SHAPE[2] + 1
    assert backend.mesh_zmax("123456789") is None                 # nothing loaded for it


def test_edit_state_and_clicks_go_through_the_viewer(env):
    obs0, _ = env.reset(seed=0)
    obs1, *_ = env.step(action(env, action_type=3, delta_pos=np.asarray([0, 0, 2], np.float32)))
    assert obs1["position"][2] == pytest.approx(obs0["position"][2] + 2)
    assert np.abs(obs1["image"][:, :450].astype(int) - obs0["image"][:, :450].astype(int)).mean() > 1
    hv = env.unwrapped._renderer.hv
    before = list(hv.viewer.state["segments"])
    env.step(action(env, action_type=2, mouse_xy=np.asarray([300, 500], np.float32)))   # double click in the section
    assert list(hv.viewer.state["segments"]) != before            # toggled the segment there
    obs2, *_ = env.step(action(env, action_type=1, mouse_xy=np.asarray([200, 300], np.float32)))  # right click: move there
    assert not np.allclose(obs2["position"][:2], obs1["position"][:2])
    assert str(demo.root_id(1))                                   # ids are the demo's
