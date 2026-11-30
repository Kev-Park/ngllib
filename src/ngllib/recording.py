"""Record every reset and step of an environment as JSON lines.

Frames are left out by default: every simulator frame is a function of the
recorded state, so it can be re-rendered at any observation setting later.
Pass `frames_dir` to also keep the observed images (PNG per step).
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import gymnasium as gym
import numpy as np


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items() if k != "image"}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


class RecordingWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, path: str, *, frames_dir: str | None = None):
        super().__init__(env)
        self._fh = open(path, "a", buffering=1)
        self.frames_dir = frames_dir
        if frames_dir:
            os.makedirs(frames_dir, exist_ok=True)
        self._episode = -1
        self._step = 0

    def _write(self, rec: dict) -> None:
        self._fh.write(json.dumps(_jsonable(rec)) + "\n")

    def _frame(self, obs) -> str | None:
        if not self.frames_dir or "image" not in obs:
            return None
        from PIL import Image

        name = os.path.join(self.frames_dir, f"ep{self._episode:05d}_{self._step:05d}.png")
        Image.fromarray(obs["image"]).save(name)
        return name

    def reset(self, **kwargs):
        t0 = time.time()
        obs, info = self.env.reset(**kwargs)
        self._episode += 1
        self._step = 0
        self._write({"kind": "reset", "t": t0, "ms": (time.time() - t0) * 1e3,
                     "episode": self._episode, "obs": obs, "info": info, "frame": self._frame(obs)})
        return obs, info

    def step(self, action):
        t0 = time.time()
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._step += 1
        self._write({"kind": "step", "t": t0, "ms": (time.time() - t0) * 1e3,
                     "episode": self._episode, "step": self._step, "action": action,
                     "reward": reward, "terminated": terminated, "truncated": truncated,
                     "obs": obs, "info": info, "frame": self._frame(obs)})
        return obs, reward, terminated, truncated, info

    def close(self):
        self._fh.close()
        return super().close()
