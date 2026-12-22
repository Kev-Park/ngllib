"""DatasetSpec and start-URL handling (gate 1)."""

from __future__ import annotations

import pytest

from ngllib import DatasetSpec
from ngllib.dataset import (
    default_start_url,
    merge_state,
    ngl_state_from_viewer,
    split_state_url,
    state_to_url,
)
from ngllib.errors import ProviderError
from ngllib.simulator.pane2d import CALIBRATED_DATASET


def test_packaged_config_declares_the_calibrated_dataset():
    """The simulator's constants were fitted on exactly what config.json
    points Chrome at; the two must agree or every parity number is moot."""
    assert DatasetSpec.from_config() == CALIBRATED_DATASET
    assert CALIBRATED_DATASET.voxel_nm == (4.0, 4.0, 40.0)


def test_split_and_rebuild_round_trip():
    url = default_start_url()
    prefix, st = split_state_url(url)
    assert prefix.startswith("https://")
    assert "position" in st and "layers" in st
    prefix2, st2 = split_state_url(state_to_url(prefix, st))
    assert (prefix2, st2) == (prefix, st)


def test_ngl_state_view_reads_segments_off_the_segmentation_layer():
    _, viewer = split_state_url(default_start_url())
    st = ngl_state_from_viewer(viewer)
    assert set(st) == {"position", "crossSectionScale", "projectionOrientation",
                       "projectionScale", "segments"}
    assert any(s.startswith("!") for s in st["segments"])   # the default carries hidden ones


def test_merge_state_overlays_first_class_fields_and_segments():
    _, base = split_state_url(default_start_url())
    merged = merge_state(base, {"position": [1, 2, 3], "segments": ["9"],
                                "extra": {"layout": "4panel", "position": [7, 7, 7]}})
    assert merged["position"] == [1.0, 2.0, 3.0]      # first-class beats extra
    assert merged["layout"] == "4panel"
    seg_layers = [l for l in merged["layers"] if l["type"] == "segmentation"]
    assert seg_layers[0]["segments"] == ["9"]
    assert base["position"] != [1.0, 2.0, 3.0]         # input untouched


def test_dataset_requires_dimensions_and_both_layers():
    with pytest.raises(ProviderError):
        DatasetSpec.from_state({"layers": []})
    with pytest.raises(ProviderError):
        DatasetSpec.from_state({"dimensions": {"x": [4e-9, "m"], "y": [4e-9, "m"],
                                               "z": [4e-8, "m"]}, "layers": []})


def test_dataset_is_hashable():
    {DatasetSpec.from_config(): 1}


def test_multiple_layers_require_explicit_selection():
    import copy
    from ngllib.dataset import select_viewer_layers

    _, state = split_state_url(default_start_url())
    other = copy.deepcopy(next(layer for layer in state["layers"] if layer["type"] == "segmentation"))
    other["name"] = "prediction"
    other["source"] = "precomputed://https://example.org/prediction"
    state["layers"].append(other)
    with pytest.raises(ProviderError, match="segmentation_layer"):
        DatasetSpec.from_state(state)
    chosen = select_viewer_layers(state, segmentation_layer="prediction")
    assert DatasetSpec.from_state(chosen).seg_url == other["source"]
    assert len([layer for layer in chosen["layers"] if layer["type"] == "segmentation"]) == 1
    assert len(state["layers"]) > len(chosen["layers"])


def _config_with(tmp_path, **over):
    import json

    from ngllib.dataset import load_config

    path = tmp_path / "config.json"
    path.write_text(json.dumps({**load_config(), **over}))
    return str(path)


def test_wheel_notches_defaults_to_one_and_is_validated(tmp_path):
    from ngllib.dataset import wheel_notches

    assert wheel_notches() == 1
    assert wheel_notches(_config_with(tmp_path, wheel_notches=8)) == 8
    for bad in (0, -2, 2.5, "4", True):
        with pytest.raises(ProviderError, match="wheel_notches"):
            wheel_notches(_config_with(tmp_path, wheel_notches=bad))


def test_both_renderers_read_wheel_notches_and_the_simulator_applies_each(tmp_path, monkeypatch):
    from ngllib import ChromeRenderer, SimulatorRenderer
    from ngllib.simulator import renderer as sim_mod

    cfg = _config_with(tmp_path, wheel_notches=4)
    assert ChromeRenderer(config_path=cfg).wheel_notches == 4
    sim = SimulatorRenderer(config_path=cfg, left_pane=True)
    assert sim.wheel_notches == 4
    monkeypatch.setattr(sim_mod, "coordinate_bounds", lambda source: ((0, 0, 0), (1e6, 1e6, 100)))
    sim._state = {"position": [10.0, 20.0, 30.2], "crossSectionScale": 2.0, "projectionScale": 1e4,
                  "projectionOrientation": [0.0, 0.0, 0.0, 1.0], "segments": []}
    sim.wheel(450.0, 450.0, 1)
    assert sim._state["position"] == [10.0, 20.0, 34.5]       # four one-slice notches
    sim._state["position"] = [10.0, 20.0, 97.5]
    sim.wheel(450.0, 450.0, 1)
    assert sim._state["position"][2] == 99.5                  # clamped per notch, as NG does
    sim.wheel(450.0, 10.0, -1)                                # toolbar: no-op
    assert sim._state["position"][2] == 99.5
