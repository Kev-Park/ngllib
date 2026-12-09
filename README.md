# Neuroglancer Integrations for NGL_bench

---

This repository provides a Python library called `ngllib`, which contains a Gymnasium environment optimized for training and evaluating connectome proofreading agents in [Neuroglancer](https://github.com/seung-lab/neuroglancer), a web-based 3D connectomics viewer. The library abstracts many interactions with Neuroglancer (extracting state information, handling action inputs, etc.) behind an easy-to-use programmatic interface. 

---

## Features

Some of the capabilities `ngllib` provides (not exhaustive) includes:

- Headless GPU-accelerated Neuroglancer rendering using Chromium with automatic browser restarting and error handling for long training run stability
- Environment stepping with support for low-latency socket or filesystem-based multi-node communication (direct stepping also an option for custom training frameworks)
- Already-validated observation and action spaces for policy training and deployment
- Customizable reset behavior with support for reset curriculums
- Custom reward function handling
- Custom episode termination handling
- Error handling

Other notable work-in-progress features include:

- An alternative browser-less Neuroglancer renderer with **3.4x** the sampling rate of Chromium-based renderers
- Automatic login handling for private volume loading

---

## Getting Started

### Installation

With Python 3.12 and uv installed:

```bash
git clone https://github.com/Kev-Park/ngllib.git
cd ngllib
uv venv --python 3.12
uv pip install -e .
uv run --no-sync playwright install chromium
```

For training, clone `ngllib-agent` beside this directory and follow its
[installation instructions](https://github.com/Kev-Park/ngllib-agent#installation).
The Python import remains `ngllib`.

### Quickstart

The following script locally opens a Chromium-based view of Neuroglancer and spins around a neuron:

```python
import numpy as np
from ngllib import Environment

env = Environment(orientation="euler")      # headless Chromium, default Neuroglancer view
obs, info = env.reset()

action = {                                   # a viewer-state edit: rotate 0.1 rad about y each step
    "action_type": 3,
    "mouse_xy": np.zeros(2, np.float32),
    "modifiers": np.zeros(3, np.int8),
    "delta_pos": np.zeros(3, np.float32),
    "delta_xs_scale": np.zeros(1, np.float32),
    "delta_orient": np.array([0.0, 0.1, 0.0], np.float32),
    "delta_proj_scale": np.zeros(1, np.float32),
}
for _ in range(20):
    obs, reward, terminated, truncated, info = env.step(action)
    print(obs["orientation"], obs["image"].shape)

env.close()
```

### The bundled viewer

`ChromeRenderer` serves a Neuroglancer build from inside the package
(`ngllib/viewer/`) on a synthetic origin, rather than loading a hosted one. Two
reasons: a pinned build cannot change under a running experiment, and current
upstream builds cannot load FlyWire's graphene segmentation at all (its 2019
mesh layout has no `info` file, which upstream now treats as a load error).

Which build renders is `viewer=`, independent of `start_url`, which is only the
scene:

```python
ChromeRenderer()                                  # packaged build (default)
ChromeRenderer(viewer="hosted")                   # the start URL's own origin
ChromeRenderer(viewer="/path/to/dist/client")     # your own build
```

Resolution order: the argument, `NGL_VIEWER_DIST`, `config.json`'s `viewer`,
then the packaged build. Hosted is never a fallback -- if no build resolves,
`open()` raises rather than silently reaching for a remote viewer.

A link pasted from any Neuroglancer deployment works as `start_url`: a legacy
viewer state (`navigation.pose`, `zoomFactor`) is converted to the modern
fields, and `graphene://` sources are rewritten to `graphene://middleauth+`.

To rebuild the viewer from the fork, with `seung-lab/neuroglancer` cloned beside
this repo and Node >= 20.10 installed:

```
bash scripts/build_viewer.sh --fork-dir ../neuroglancer
```

It refuses a dirty fork checkout, so `ngllib/viewer/build.json` always names the
commit the shipped bytes came from; `ChromeRenderer.open()` logs it.

### Non-public volumes

A `graphene://middleauth+...` source needs a CAVE token. ngllib reads the one
CloudVolume already uses (`~/.cloudvolume/secrets/cave-secret.json`) and seeds it
into every browser context, so there is no interactive login: mint a token once
(`caveclient`'s `auth.setup_token()`), write it to that file, and both renderers
use it. `ChromeRenderer(storage_state=...)` takes an explicit Playwright
credential file instead, for sources authenticated some other way.

### Proofreading viewer

A standalone proofreading app on the simulator, with FlyWire's controls and
keybindings, for collecting proofreaders' interaction data:

```
pip install "ngllib @ git+https://github.com/Kev-Park/ngllib@proofreading"
python -m ngllib.proofread.app --dataset sandbox --record recordings/
```

It opens in your browser (any recent Chrome, Edge, Firefox or Safari) and runs
on Windows, macOS and Linux with an OpenGL 3.3 GPU driver (or Mesa on a Linux
machine without a GPU). FlyWire data needs a CAVE token: the account button in
the top bar links to the token page and saves the token for you. Edits are
sandboxed by default -- nothing is written to FlyWire; `--edits remote` writes
to the server and is only allowed on the Sandbox dataset. `--record DIR` keeps
every input, state change and edit as JSONL (`--record-frames` also keeps the
frames). Press `h` in the viewer for the keybindings.

Documentation is WIP; please reach out to [kp0374@princeton.edu](mailto:kp0374@princeton.edu) if you have any questions.

---

## License

Apache 2.0 - see [LICENSE](LICENSE).