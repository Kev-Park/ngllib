# Task metadata is separate from observations

`segments` and `segment_zmax` are removed from observations and their Gym
space. A task can opt into `task_metadata_provider(renderer, state)`, returning
a metadata snapshot. Reward and termination callables can declare a keyword
`context` parameter to receive `TransitionContext.previous_metadata` and
`current_metadata`. Existing hook signatures remain valid.

Snapshots are also returned in `info["task_metadata"]` and through
`env.task_metadata` for diagnostics. No geometry is queried by the default
environment. Tasks choose which backend capabilities and units they require.

# Assigned GPU selection

CUDA assignments (numeric, reordered, or UUID) are resolved through
`EGL_NV_device_cuda` once at startup, rather than assuming CUDA/EGL indices
match. An unresolvable explicit assignment fails with an actionable error.
`NGL_EGL_DEVICE` remains an explicit EGL-index override; an unset CUDA
assignment retains the platform default. No device mapping runs per frame.

# Viewer layer selection

`DatasetSpec.from_state` accepts `image_layer` and `segmentation_layer` names.
Ambiguous image/segmentation layers now require selection. `select_viewer_layers`
produces the matching viewer state for Chrome. Multi-source and transformed
selected layers are rejected rather than silently interpreted incorrectly.

# Simulator mesh workers

Meshes now always use a dedicated fetch pool, with two workers by default.
`NGL_NATIVE_MESH_WORKERS` may select a positive worker count before the first
renderer is constructed; `0` (sharing the tile queue) is no longer supported.
Pools are shared by renderers in the same process, including threaded envs.
Speculative candidate prefetch remains off unless `NGL_NATIVE_MESH_PREFETCH`
is explicitly positive. Tile fetching retains its separate worker setting.

# Simulator 2D label sampling within 0.3

The simulator now samples segmentation at the browser's CSS resolution
(900 × 867 at the calibrated layout), composes the EM and label colours there,
then downsamples to the captured pane. Previously it selected a coarser mip
using the 450-pixel capture width and coloured labels after capture downsampling.
Root IDs remain integer nearest-neighbour samples; only rendered colours are
averaged.

This deliberately changes simulator image observations, especially when zoomed
out. Observation shapes, checkpoint shapes, and action/state contracts are
unchanged. Label tiles contain about four times as many samples; repeated
renders still reuse the composed pane cache.

# Migrating from 0.2 → 0.3 (the renderer seam)

0.3 splits `Environment` into the env contract and a pluggable `Renderer`.
No deprecation shim is provided; the edits are mechanical:

| 0.2 | 0.3 |
|---|---|
| `Environment(headless=..., renderer=..., window_size=..., capture_scale=..., image_size=..., left_pane=..., right_pane=..., screenshot_format=..., retry_on_reset=..., browser_restart_every=..., ..., config_path=...)` | `Environment(backend=ChromeRenderer(<those kwargs>), ...)` |
| `Environment(orientation=..., reset_state_provider=..., reward_factory=..., termination_factory=..., reset_ahead=..., reset_ahead_after_steps=..., verbose=...)` | unchanged -- these stay on `Environment` |
| `ngllib.native.environment.NativeEnvironment(...)` | `Environment(backend=ngllib.simulator.SimulatorRenderer(...))` |
| `NativeEnvironment(render_service=..., service_feature_dim=...)` | removed with the render service (the env exposes one observation contract, `image`) |
| `NGL_NATIVE_PANE_MODE` env var | `SimulatorRenderer(pane_mode=...)` |
| `draw_mouse=` | removed (it never did anything) |
| `info["json_state"]` = Chrome's full viewer JSON | the five-field `NglState` on both backends (`position`, `crossSectionScale`, `projectionOrientation`, `projectionScale`, `segments`) |
| `except BrowserError` | still works; it now subclasses `RendererError`, which is all the env itself raises through |

Two state semantics changed deliberately, on both backends, to match what
Neuroglancer does (`ngllib.state`): the orientation quaternion is normalized
after every edit, and a `projectionScale` edit that would go to zero or
below keeps the previous value instead of the simulator's old `max(1.0, ...)`
floor or Chrome's old failed navigation.

`Environment()` with no arguments still builds a Chrome env with every default
it had before.

# Migrating from 0.1 → 0.2

`ngllib` 0.2 is a **hard breaking release** — the public surface was rewritten
end-to-end to conform to the Gymnasium API and enable distributed RL via a new
transport / `RemoteEnv` / `serve` stack. No deprecation shim is provided.

This guide is a side-by-side cheat sheet of what changed and the smallest
edit needed for each piece.

## TL;DR

| Concept | 0.1 | 0.2 |
|---|---|---|
| Class | `ngllib.Environment` (custom shape) | `ngllib.Environment(gym.Env)` |
| Construction | mixed `__init__` + `start_session(**options)` | **all** kwargs in `__init__`; no `**options` |
| Lifecycle | `start_session()` / `end_session()` | standard Gym `reset()` (lazy launches browser) / `close()` |
| `reset()` return | `None` | `(obs, info)` |
| `step()` return | `(state, reward, done, json_state)` (4-tuple) | `(obs, reward, terminated, truncated, info)` (5-tuple) |
| Observation | `(pos_state_list, numpy_image)` tuple | `spaces.Dict({"position", "xs_scale", "orientation", "proj_scale", "image"})` |
| Action | 17-element flat list of floats | `spaces.Dict({"action_type", "mouse_xy", "modifiers", "delta_*"})` with `Discrete(4)` action_type |
| Reward | `reward_function(state, action, prev_state) -> (reward, done)` | `reward_factory(task_info) -> (obs, action, prev_obs, terminated) -> reward` |
| Termination | bundled in reward | separate `termination_factory(task_info) -> (obs, action, prev_obs) -> bool` |
| Start-state sampling | hardcoded URL | `reset_state_provider: StateProvider` constructor hook (state schema = `NglState` TypedDict) |
| Truncation | n/a (consumer-managed) | use Gymnasium `TimeLimit` wrapper or `gymnasium.make(..., max_episode_steps=...)` |
| IPC | `ngllib.utils.Communication.{SocketProtocol, NGLClient, NGLServer}` (removed) | `ngllib.distributed.transports.{SocketTransport, FilesystemTransport}` + `ngllib.RemoteEnv` + `ngllib.distributed.serve.serve` |
| Gym registration | none | `gymnasium.make("Neuroglancer-v0", ...)` auto-wraps `TimeLimit` |
| Errors | bare `Exception` / `ConnectionError` | typed hierarchy under `ngllib.errors` (re-raised across the wire) |

## Constructor + lifecycle

```python
# 0.1
env = Environment(headless=True, config_path="config.json", verbose=False,
                  reward_function=my_reward)
env.start_session(euler_angles=True, fast=True, left_pane=False, right_pane=True)
# ...
env.end_session()
```

```python
# 0.2
env = Environment(
    backend=ChromeRenderer(                  # renderer-level settings (0.3: the seam)
        headless=True,
        screenshot_format="jpeg",            # was: start_session(fast=True)
        left_pane=False, right_pane=True,    # was: start_session(left_pane=..., right_pane=...)
        # config_path defaults to the packaged config.json -- no need to pass one
    ),
    orientation="euler",                 # was: start_session(euler_angles=True)
    reward_factory=make_reward,          # see "Reward & termination" below
)
obs, info = env.reset(seed=0)            # lazy-launches the browser here
# ...
env.close()                              # was: env.end_session()
```

There is no `start_session()` / `end_session()` anymore. The browser launches
lazily on the first `reset()`; `close()` shuts it down.

## `step()` return shape

```python
# 0.1
state, reward, done, json_state = env.step(action_vec)
pos_state, image = state
```

```python
# 0.2
obs, reward, terminated, truncated, info = env.step(action_dict)
position    = obs["position"]      # np.float32 (3,)
image       = obs["image"]         # np.uint8 (H, W, 3)
xs_scale    = obs["xs_scale"]      # np.float32 (1,)
orientation = obs["orientation"]   # np.float32 (3,) or (4,) per the `orientation` kwarg
proj_scale  = obs["proj_scale"]    # np.float32 (1,)
# json_state moved into info:
json_state = info["json_state"]
```

`terminated` and `truncated` are the standard Gymnasium split:
- `terminated` — the env decided the episode is done (success / failure).
- `truncated` — the episode was cut short by something external (typically the
  `TimeLimit` wrapper hitting `max_episode_steps`).

The base `Environment.step()` always returns `truncated=False` — let `TimeLimit`
handle truncation (`gymnasium.make("Neuroglancer-v0", max_episode_steps=300)`
auto-wraps it).

## Action format

The 17-element flat list is replaced by a `Dict` with a single discrete
`action_type` head and parameter fields that are consumed depending on the
chosen type. Mutually-exclusive verbs (clicks vs. state edit) are encoded
directly in the action space — no `if/elif` priority.

```python
# 0.1: positional 17-vec
action = [
    0, 0, 0,      # left, right, double click booleans
    100, 100,     # x, y mouse position
    0, 0, 0,      # shift, ctrl, alt
    1,            # json_change flag
    10, 0, 0,    # delta position x, y, z
    0,            # delta crossSectionScale
    0.2, 0, 0,    # delta projection orientation (euler)
    2000,         # delta projection scale
]
```

```python
# 0.2: Dict
import numpy as np
action = {
    "action_type":      3,                                          # 0=left, 1=right, 2=double, 3=edit_state, 4=wheel_up, 5=wheel_down
    "mouse_xy":         np.array([100, 100], dtype=np.float32),     # consumed when action_type in {0,1,2,4,5}
    "modifiers":        np.array([0, 0, 0], dtype=np.int8),         # [shift, ctrl, alt]; clicks only
    "delta_pos":        np.array([10, 0, 0], dtype=np.float32),     # consumed when action_type == 3
    "delta_xs_scale":   np.array([0], dtype=np.float32),
    "delta_orient":     np.array([0.2, 0, 0], dtype=np.float32),    # length 3 (euler) or 4 (quaternion)
    "delta_proj_scale": np.array([2000], dtype=np.float32),
}
```

The `Discrete(6)` `action_type` makes the verbs mutually exclusive at the
space level — no more "what happens if both left_click=1 and json_change=1?"
ambiguity.

`action_type` 4 / 5 (`wheel_up` / `wheel_down`, added with `slice-scroll`) is
one plain mouse-wheel notch over the panel under `mouse_xy`, as Neuroglancer
binds it on every data panel (`z+1-via-wheel`): it steps the position one
slice along that panel's view axis — the xy section's z in the 2D pane, the
camera axis in the 3D pane — then snaps the moved coordinates to voxel centres
and clamps to the volume. Neuroglancer reads only the wheel's sign, so the
action has no magnitude, and `modifiers` are not read: the modifier chords
(Shift x10, Ctrl zoom, Alt depth range) are deliberately not actions. See
`state.wheel_scroll`. How far one action scrolls is set in `config.json`:
`"wheel_notches": N` (default 1) delivers N plain notches — N slices, each
clamped — per `wheel_up` / `wheel_down`, read by both renderers. Code that
builds its own action dicts needs no change unless it emits `action_type` 4
or 5. The relevant parameter fields per type are documented in
`Environment._apply_actions`.

If your existing code emits the 17-vec flat list, write a small `ActionWrapper`
that decodes the flat list into the Dict; see `ngllib-agent/envs/action_translator.py`
for a reference example.

## Reward & termination

Both move from per-step callables to **factories** that bind once at `reset`
via the per-episode `task_info` dict. This lets heavy per-episode setup happen
once (KD-tree, target coords, tolerances, …) and keeps `task_info` out of the
per-step signature.

```python
# 0.1: single per-step callable
def my_reward(state, action, prev_state):
    z, z_prev = state[0][0][2], prev_state[0][0][2]
    reward = 0.001 * (z - z_prev)
    done = abs(z - TARGET_Z) <= TOLERANCE
    return reward, done

env = Environment(reward_function=my_reward, ...)
```

```python
# 0.2: factories — reward and termination separated
def make_termination(task_info):
    target_z = task_info["target_z"]
    tol      = task_info["tolerance"]
    def terminated(obs, action, prev_obs):
        return abs(obs["position"][2] - target_z) <= tol
    return terminated

def make_reward(task_info):
    target_z = task_info["target_z"]
    def reward(obs, action, prev_obs, terminated):
        if terminated:
            return 1.0
        return 0.001 * (obs["position"][2] - prev_obs["position"][2])
    return reward

env = Environment(
    reset_state_provider=MyProvider(...),  # populates task_info per episode
    reward_factory=make_reward,
    termination_factory=make_termination,
    ...,
)
```

`task_info` is whatever your `reset_state_provider` returned from its `__call__`
on this episode. The library treats it as opaque — its shape is a contract
between your provider and your factories. The recommended pattern is to keep
`task_info` small (`{"segment_id": ..., "target_z": ...}`) and have the factories
close over a shared data table (e.g. DuckDB over a parquet) loaded once.

If you don't need any of this, omit both factories — the defaults give
`reward = 0.0` and `terminated = False` forever (you'll want a `TimeLimit`
wrapper to actually end episodes).

## Reset state + provider hook

```python
# 0.1: reset takes only a URL
env.reset(url="https://neuroglancer-demo.appspot.com/#!...")
```

```python
# 0.2: three forms
env.reset(seed=42)                                          # provider drives normally
env.reset(options={"state": ng_state_dict})                 # state override, provider auto-derives task_info
env.reset(options={"state": ng_state_dict, "task_info": …}) # full override, provider not consulted
```

A `StateProvider` implements two methods (it's a `typing.Protocol` — duck-typed,
no inheritance needed):

```python
class MyProvider:
    def __call__(self, rng, options):
        seg_id = self._sample(rng)
        start  = self._build_state(seg_id)
        return start, {"segment_id": seg_id, "target_z": self._target(seg_id)}

    def task_info_from_state(self, state):
        seg_id = state["segments"][0]
        return {"segment_id": seg_id, "target_z": self._target(seg_id)}
```

## IPC (distributed RL)

The 0.1 `ngllib.utils.Communication` module is **removed**. The 0.2 stack:

- `ngllib.distributed.transports.{SocketTransport, FilesystemTransport}` —
  dumb byte pipes (3 methods: `send` / `recv` / `close`). New mediums slot in
  as duck-typed `Transport` implementations.
- `ngllib.distributed.serve.serve(env, transport)` — server runner (also
  exposed as `python -m ngllib.distributed.serve socket|filesystem ...`).
- `ngllib.RemoteEnv(transport)` — client-side `gym.Env` that proxies all calls
  over the transport. Indistinguishable from a local `Environment` to the agent
  (same `observation_space` / `action_space`, same Gym API). Re-exported at the
  top level for convenience; also importable as
  `ngllib.distributed.remote.RemoteEnv`.

```python
# 0.1
from ngllib.utils.Communication import SocketProtocol, NGLClient, NGLServer
proto = SocketProtocol(host=..., port=..., is_server=False, timeout=30)
client = NGLClient(protocol=proto)
state, reward, done, info = client.send_actions(action_vec)
```

```python
# 0.2: server side
from ngllib import Environment
from ngllib.distributed.serve import serve
from ngllib.distributed.transports import SocketTransport
serve(Environment(backend=ChromeRenderer(headless=True), ...), SocketTransport.server(host="0.0.0.0", port=5555))

# 0.2: client side
from ngllib import RemoteEnv
from ngllib.distributed.transports import SocketTransport
env = RemoteEnv(SocketTransport.client(host="renderhost", port=5555))
obs, reward, terminated, truncated, info = env.step(action_dict)
```

Switching to filesystem is one constructor argument:
`FilesystemTransport.server(action_dir=..., obs_dir=...)`
and `FilesystemTransport.client(...)` on the other end.

## Errors

```python
# 0.1: bare exception types
try:
    env.step(...)
except ConnectionError:
    ...
```

```python
# 0.2: typed hierarchy under ngllib.errors
from ngllib import BrowserError, ProviderError, ConnectionLost, NgllibError
try:
    env.step(...)
except BrowserError:
    ...  # Chromium hung / crashed / launch failed
except NgllibError:
    ...  # base class catches anything our lib raises
```

When using `RemoteEnv`, the same exception class raised by the server is
re-raised on the client — `except BrowserError` works whether the env is
local or remote.

## Gym registration

```python
# 0.2: standard Gymnasium make()
import gymnasium as gym
env = gym.make("Neuroglancer-v0", headless=True)   # auto-wraps with TimeLimit(max_episode_steps=300)
```

All `Environment` constructor kwargs can be passed through `gym.make(...)`.
