# Experiment log

Short notes on what I tried and what happened, including what didn't work.

## 2026-12-17: setup

- Goal: a repeatable test series for imitation-learning policies, before trying anything on hardware.
- Chose PushT because it runs on a laptop and LeRobot has a pretrained Diffusion Policy for it.
- Instead of changing the simulator, the perturbations wrap LeRobot's pre- and postprocessor. That way
  `lerobot-eval` loads, runs and scores the policy exactly as usual.
- Checked the pipeline end to end with an untrained policy: perturbations are applied (saved policy views),
  success rates and 95% intervals come out, videos are written.
- Unit tests for every perturbation; latency is tested step by step (step t gets the action from step t-k).

## 2026-12-19: first full test series

- Setup failed at first: Diffusion Policy needs the `diffusers` package (`lerobot[diffusion]`); added it to
  pyproject.toml.
- Baseline, 10 episodes: 8/10. The policy loads and works.
- Timing: about 45 s per episode on my Mac, batch 10 or 20 makes no difference. The planned 16 settings x 50
  episodes would take about 10 hours, so I ran the hard strength of each disturbance, 20 episodes each (~2 hours).
- Results: baseline 16/20; camera shift 13/20 and camera noise 11/20 (within noise); darker 7/20, latency 6/20,
  motor noise 2/20, position noise 0/20, occlusion 0/20 (clearly worse).
- Two zeros looked suspicious, so I checked before trusting them: the saved policy views show the disturbance
  applied as intended, the videos show the T being pushed but left in the wrong place, and the average best
  reward (0.12 for occlusion, 0.51 for position noise; 1.0 = success) shows the policy is not simply frozen.
- Surprise: the camera shift barely mattered. The training used random 84 x 84 crops from 96 x 96 images, so shifts
  of this size were in the training data. Darker light was not.

## Next

- [ ] Retrain with brightness/occlusion augmentation and repeat the series
- [ ] Mild strengths, 50 episodes for the "within noise" settings

<!-- Template for each entry:
## YYYY-MM-DD: what I tried
- Setup:
- Result (with numbers):
- What surprised me / what didn't work:
- Next:
-->
