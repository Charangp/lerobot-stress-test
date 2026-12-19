"""Perturbations that mimic what goes wrong on a real robot.

Each perturbation is applied *between* the simulator and the policy, so the simulator and the
policy weights stay untouched:

  observation side (before the policy's own preprocessor)
    brightness  multiply the camera image (0.6 = darker room, 1.4 = brighter)
    contrast    scale around mid-grey (0.5 = washed-out image)
    noise       Gaussian pixel noise, std in [0, 1] image units (cheap or dirty camera)
    occlusion   grey square covering this fraction of the image side, fixed per episode (cable, hand)
    shift       camera moved by this many pixels in a random direction, fixed per episode (mount knocked)
    state_noise Gaussian noise on the robot's own position reading, in simulator units (encoder noise)

  action side (after the policy's postprocessor)
    latency     actions reach the robot this many control steps late (slow compute)
    action_noise Gaussian noise on the commanded position, in simulator units (imprecise motors)

Images are float tensors (B, C, H, W) in [0, 1], as LeRobot hands them to the preprocessor.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, fields
from typing import Any

import torch
import torch.nn.functional as F

IMAGE_PREFIX = "observation.image"
STATE_KEY = "observation.state"


@dataclass
class Perturbation:
    brightness: float = 1.0
    contrast: float = 1.0
    noise: float = 0.0
    occlusion: float = 0.0
    shift: float = 0.0
    state_noise: float = 0.0
    latency: int = 0
    action_noise: float = 0.0
    seed: int = 0

    @classmethod
    def parse(cls, items: list[str]) -> "Perturbation":
        """Parse ["brightness=0.6", "latency=2"] into a Perturbation."""
        types = {f.name: f.type for f in fields(cls)}
        kwargs: dict[str, Any] = {}
        for item in items:
            if "=" not in item:
                raise ValueError(f"Expected name=value, got {item!r}")
            name, value = item.split("=", 1)
            if name not in types:
                raise ValueError(f"Unknown perturbation {name!r}. Known: {', '.join(types)}")
            kwargs[name] = int(value) if types[name] in (int, "int") else float(value)
        return cls(**kwargs)

    def is_identity(self) -> bool:
        return self == Perturbation(seed=self.seed)

    def label(self) -> str:
        default = Perturbation()
        changed = [f"{k}={v:g}" for k, v in asdict(self).items() if k != "seed" and v != getattr(default, k)]
        return ", ".join(changed) or "baseline"


# ---------------------------------------------------------------- image operations


def adjust_brightness(img: torch.Tensor, factor: float) -> torch.Tensor:
    return (img * factor).clamp(0, 1)


def adjust_contrast(img: torch.Tensor, factor: float) -> torch.Tensor:
    return ((img - 0.5) * factor + 0.5).clamp(0, 1)


def add_noise(img: torch.Tensor, std: float, gen: torch.Generator) -> torch.Tensor:
    noise = torch.randn(img.shape, generator=gen, device="cpu").to(img.device) * std
    return (img + noise).clamp(0, 1)


def occlude(img: torch.Tensor, frac: float, corners: torch.Tensor) -> torch.Tensor:
    """Grey square of side frac*H at per-sample top-left corners (given as fractions in [0, 1])."""
    out = img.clone()
    _, _, h, w = img.shape
    side_h, side_w = max(1, round(frac * h)), max(1, round(frac * w))
    for b in range(img.shape[0]):
        y = int(corners[b, 0] * (h - side_h))
        x = int(corners[b, 1] * (w - side_w))
        out[b, :, y : y + side_h, x : x + side_w] = 0.5
    return out


def shift_image(img: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """Translate each sample by (dy, dx) pixels, repeating the border (camera moved, not cropped to black)."""
    out = torch.empty_like(img)
    _, _, h, w = img.shape
    for b in range(img.shape[0]):
        dy, dx = int(round(float(offsets[b, 0]))), int(round(float(offsets[b, 1])))
        pad = max(abs(dy), abs(dx))
        if pad == 0:
            out[b] = img[b]
            continue
        padded = F.pad(img[b : b + 1], (pad, pad, pad, pad), mode="replicate")[0]
        y0, x0 = pad - dy, pad - dx
        out[b] = padded[:, y0 : y0 + h, x0 : x0 + w]
    return out


# ---------------------------------------------------------------- pipeline wrappers


class _Proxy:
    """Forward everything we don't override to the wrapped LeRobot processor pipeline."""

    def __init__(self, inner: Any):
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class PerturbedPreprocessor(_Proxy):
    """Perturbs observations, then runs the policy's own preprocessor."""

    def __init__(self, inner: Any, p: Perturbation, snapshot_path: str | None = None):
        super().__init__(inner)
        self.p = p
        self.gen = torch.Generator().manual_seed(p.seed)
        self._episode: dict[str, torch.Tensor] | None = None
        self.snapshot_path = snapshot_path  # saves the first image the policy sees, as proof and for the README

    def reset(self) -> None:
        self._episode = None
        if hasattr(self._inner, "reset"):
            self._inner.reset()

    def _episode_params(self, batch: int) -> dict[str, torch.Tensor]:
        # Drawn once per episode batch, so a knocked camera or a cable stays put for the whole episode.
        if self._episode is None or self._episode["corners"].shape[0] != batch:
            angle = torch.rand(batch, generator=self.gen) * 2 * torch.pi
            self._episode = {
                "corners": torch.rand(batch, 2, generator=self.gen),
                "offsets": torch.stack([torch.sin(angle), torch.cos(angle)], dim=1) * self.p.shift,
            }
        return self._episode

    def perturb(self, obs: dict[str, Any]) -> dict[str, Any]:
        p = self.p
        obs = dict(obs)
        for key, img in list(obs.items()):
            if not (key.startswith(IMAGE_PREFIX) and isinstance(img, torch.Tensor) and img.ndim == 4):
                continue
            ep = self._episode_params(img.shape[0])
            if p.brightness != 1.0:
                img = adjust_brightness(img, p.brightness)
            if p.contrast != 1.0:
                img = adjust_contrast(img, p.contrast)
            if p.shift > 0:
                img = shift_image(img, ep["offsets"])
            if p.occlusion > 0:
                img = occlude(img, p.occlusion, ep["corners"])
            if p.noise > 0:
                img = add_noise(img, p.noise, self.gen)
            obs[key] = img
        if p.state_noise > 0 and isinstance(obs.get(STATE_KEY), torch.Tensor):
            s = obs[STATE_KEY]
            obs[STATE_KEY] = s + torch.randn(s.shape, generator=self.gen).to(s.device) * p.state_noise
        return obs

    def __call__(self, obs: dict[str, Any]) -> Any:
        obs = self.perturb(obs)
        if self.snapshot_path:
            save_snapshot(obs, self.snapshot_path)
            self.snapshot_path = None
        return self._inner(obs)


def save_snapshot(obs: dict[str, Any], path: str) -> None:
    from PIL import Image

    img = next((v for k, v in obs.items() if k.startswith(IMAGE_PREFIX) and isinstance(v, torch.Tensor)), None)
    if img is None:
        return
    arr = (img[0].detach().float().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype("uint8")
    Image.fromarray(arr).resize((arr.shape[1] * 3, arr.shape[0] * 3), Image.NEAREST).save(path)


class PerturbedPostprocessor(_Proxy):
    """Runs the policy's own postprocessor, then delays and/or adds noise to the action."""

    def __init__(self, inner: Any, p: Perturbation):
        super().__init__(inner)
        self.p = p
        self.gen = torch.Generator().manual_seed(p.seed + 1)
        self.queue: deque[torch.Tensor] = deque()

    def reset(self) -> None:
        self.queue.clear()
        if hasattr(self._inner, "reset"):
            self._inner.reset()

    def perturb(self, action: torch.Tensor) -> torch.Tensor:
        p = self.p
        if p.action_noise > 0:
            action = action + torch.randn(action.shape, generator=self.gen).to(action.device) * p.action_noise
        if p.latency > 0:
            self.queue.append(action)
            if len(self.queue) <= p.latency:
                # Until the first command arrives, the robot keeps doing the oldest one we know of.
                return self.queue[0]
            return self.queue.popleft()
        return action

    def __call__(self, action: Any) -> Any:
        return self.perturb(self._inner(action))
