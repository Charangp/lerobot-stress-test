import torch

from stresstest.perturb import (
    Perturbation, PerturbedPostprocessor, PerturbedPreprocessor, adjust_brightness, occlude, shift_image,
)
from stresstest.settings import GROUPS, SETTINGS


class Recorder:
    """Stands in for a LeRobot processor pipeline: records what it receives, returns it unchanged."""

    def __init__(self):
        self.seen, self.resets, self.steps = [], 0, ()

    def __call__(self, x):
        self.seen.append(x)
        return x

    def reset(self):
        self.resets += 1


def obs(batch=2, value=0.5):
    return {"observation.image": torch.full((batch, 3, 96, 96), value), "observation.state": torch.zeros(batch, 2)}


def test_parse_and_label():
    p = Perturbation.parse(["brightness=0.6", "latency=2"])
    assert p.brightness == 0.6 and p.latency == 2 and isinstance(p.latency, int)
    assert p.label() == "brightness=0.6, latency=2"
    assert Perturbation().label() == "baseline" and Perturbation().is_identity()


def test_every_setting_parses():
    for items in SETTINGS.values():
        Perturbation.parse(items)
    assert {n for names in GROUPS.values() for n in names} == set(SETTINGS)


def test_identity_leaves_observation_unchanged():
    inner = Recorder()
    o = obs()
    PerturbedPreprocessor(inner, Perturbation())(o)
    assert torch.equal(inner.seen[0]["observation.image"], o["observation.image"])


def test_brightness_and_clamp():
    img = torch.full((1, 3, 4, 4), 0.8)
    assert torch.allclose(adjust_brightness(img, 0.5), torch.full_like(img, 0.4))
    assert adjust_brightness(img, 2.0).max() == 1.0


def test_occlusion_covers_expected_area():
    img = torch.zeros(1, 3, 100, 100)
    out = occlude(img, 0.3, torch.tensor([[0.0, 0.0]]))
    assert (out[0, 0] == 0.5).sum() == 30 * 30


def test_shift_moves_content():
    img = torch.zeros(1, 1, 20, 20)
    img[0, 0, 10, 10] = 1.0
    out = shift_image(img, torch.tensor([[2.0, -3.0]]))
    assert out[0, 0, 12, 7] == 1.0 and out.sum() == 1.0


def test_episode_params_fixed_within_episode_and_redrawn_after_reset():
    pre = PerturbedPreprocessor(Recorder(), Perturbation(occlusion=0.3, shift=5))
    pre(obs(value=1.0)); pre(obs(value=1.0))
    a, b = pre._inner.seen
    assert torch.equal(a["observation.image"], b["observation.image"])
    pre.reset()
    pre(obs(value=1.0))
    assert not torch.equal(a["observation.image"], pre._inner.seen[-1]["observation.image"])
    assert pre._inner.resets == 1


def test_latency_delays_actions_by_k_steps():
    post = PerturbedPostprocessor(Recorder(), Perturbation(latency=2))
    out = [float(post(torch.tensor([[float(t)]]))) for t in range(6)]
    assert out == [0.0, 0.0, 0.0, 1.0, 2.0, 3.0]
    post.reset()
    assert float(post(torch.tensor([[9.0]]))) == 9.0


def test_action_noise_is_seeded():
    a = PerturbedPostprocessor(Recorder(), Perturbation(action_noise=5, seed=3))(torch.zeros(4, 2))
    b = PerturbedPostprocessor(Recorder(), Perturbation(action_noise=5, seed=3))(torch.zeros(4, 2))
    assert torch.equal(a, b) and a.abs().sum() > 0


def test_proxy_forwards_attributes():
    inner = Recorder()
    assert PerturbedPreprocessor(inner, Perturbation()).steps == ()
