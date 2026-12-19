# lerobot-stress-test

**An imitation-learning policy works in the lab. What happens when the light changes, the camera gets knocked,
a cable hangs in front of the lens, or the robot's computer is a bit slow?**

This repo puts a [LeRobot](https://github.com/huggingface/lerobot) policy through a test series of the things
that go wrong on real robots, and measures how often it still succeeds. It runs fully in simulation (the
PushT task), so anyone can repeat it on a laptop.

![What the policy sees in each setting](results/policy_views.png)

## Question

Success rates from a clean simulator say little about a robot on a real site. Before a policy goes onto hardware,
I want to know *which* kind of disturbance hurts it, and by how much, so I know what to fix first: the camera
mount, the lighting, the sensors, or the compute.

## Method

- **Policy:** LeRobot's pretrained Diffusion Policy for PushT (`lerobot/diffusion_pusht`), loaded and scored
  by LeRobot's own `lerobot-eval`. I did not change the policy or the simulator.
- **Perturbations** sit between simulator and policy (`stresstest/perturb.py`), each at a mild and a hard strength:

  | Real-world problem | What is changed |
  |---|---|
  | Lighting | camera image darker (x0.6), brighter (x1.4), low contrast |
  | Cheap or dirty camera | Gaussian pixel noise |
  | Camera mount knocked | image shifted 3 or 8 px in a random direction, fixed for the episode |
  | Something in front of the lens | grey square over 15% or 30% of the image side, fixed for the episode |
  | Noisy position sensor | noise on the robot's own position reading |
  | Slow compute | actions reach the robot 1 or 3 control steps late |
  | Imprecise motors | noise on the commanded position |

- **Test series:** 8 settings (baseline plus the hard strength of each disturbance), 20 episodes each, with the
  **same 20 start positions** in every setting, so the only difference between settings is the perturbation.
  (The repo defines a mild strength too; I ran the hard ones first because Diffusion Policy takes about 45 s per
  episode on my Mac.)
- **Honest numbers:** every success rate comes with a 95% Wilson interval. With 20 episodes, only large effects
  are clear; the table says which differences are clear and which are not.
- **Proof it was applied:** every run saves the first image the policy actually saw (`policy_view.png`).

## Results

Pretrained `lerobot/diffusion_pusht`, run by `lerobot-eval` on a Mac (Apple GPU), 20 episodes per setting.
Success means the T covers more than 95% of the target. The simulator's reward is coverage ÷ 0.95, capped at 1.0, so
1.0 means success. "Best reward" is the highest reward an episode reached, averaged over the 20 episodes; it shows how
close the failures came (0.87 means about 83% of the target covered).

![Success rate per setting](results/robustness.png)

| What changed | Setting | Success | 95% interval | Best reward | Verdict |
|---|---|---|---|---|---|
| Nothing (baseline) | | **16/20 (80%)** | 58-92% | 0.97 | reference |
| Camera moved | image shifted 8 px | 13/20 (65%) | 43-82% | 0.95 | within noise |
| Camera noise | pixel noise 0.15 | 11/20 (55%) | 34-74% | 0.93 | within noise |
| Lighting | 40% darker | 7/20 (35%) | 18-57% | 0.82 | clearly worse |
| Slow compute | actions 3 steps (0.3 s) late | 6/20 (30%) | 15-52% | 0.87 | clearly worse |
| Imprecise motors | noise 20 units on each command | 2/20 (10%) | 3-30% | 0.87 | clearly worse |
| Noisy position sensor | noise 20 units on the robot's own position | **0/20** | 0-16% | 0.51 | clearly worse |
| Something in front of the lens | grey square over 30% of the image side | **0/20** | 0-16% | 0.12 | clearly worse |

"Clearly worse" means the 95% intervals do not overlap with the baseline's. The workspace is 512 x 512 units, so 20
units is about 4% of its width. Full table: `results/summary.md`. Videos of a success and a failure: `results/videos/`.

**What I learned**

- **The policy is robust to what it saw in training, and fragile to everything else.** A camera shifted by 8 pixels
  barely mattered (65%, within noise). The likely reason: during training the 96 x 96 images were randomly cropped to
  84 x 84, so the policy has already seen shifts of up to 12 pixels. Darker light was never in training, and success
  fell from 80% to 35%. Data augmentation decides robustness more than the model does.
- **Losing sight of the object is fatal.** With a square over 30% of the image, the policy never succeeded (0/20)
  and barely moved the T onto the target (best reward 0.12). In episodes where the square covered the T, it had no
  way to recover.
- **The policy trusts its own position reading completely.** Noise of about 4% of the workspace on that reading gave
  0/20: it pushed in roughly the right direction (best reward 0.51) but never precisely. On a real robot, clean state
  estimation matters as much as the camera.
- **Latency and motor noise make it imprecise rather than lost.** Both reached a best reward of 0.87 (about 83% covered), close to the goal, but
  only 30% and 10% got over the 95% line. Diffusion Policy plans 16 steps and executes 8 before looking again; a
  0.3 s delay means every correction arrives too late for the final, precise push.
- **Success rate alone hides how a policy fails.** The best-reward column separates "lost" (occlusion, 0.12) from
  "almost there" (latency, 0.87), and the fix is different for each.

**What I would do next**

1. Retrain with brightness and occlusion augmentation (`scripts/train_ablation.sh` is the starting point), then run
   the same series and see whether those two rows recover.
2. Run the mild strengths and 50 episodes for the settings that are "within noise".
3. Use the same test series on recordings from a real robot, where these disturbances happen on their own.

**Limits:** simulation only (a 2D pushing task with a 96 x 96 camera); disturbances are applied to the policy's
inputs and outputs, so a "moved camera" is a shifted image, not a new camera pose; 20 episodes per setting finds
large effects only; I evaluated a policy trained by the LeRobot team, I did not train it.

## Run it

Mac with Apple Silicon (M1-M4), or Linux with an NVIDIA GPU (`--device cuda`):

```bash
git clone https://github.com/Charangp/lerobot-stress-test && cd lerobot-stress-test
PYTHON=python3.12 bash scripts/setup_mac.sh   # venv, LeRobot + PushT simulator, tests (Python 3.12 recommended)
source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1

python scripts/run_sweep.py --only baseline --episodes 10   # quick check: is the setup right?
python scripts/run_sweep.py --episodes 20 --batch 20 \
    --only baseline dark_0.6 noise_0.15 camera_shift_8px occlusion_30pct state_noise_20 latency_3 action_noise_20   # what I ran
python scripts/summarize.py                                  # table, chart, policy views, videos -> results/
```

Finished settings are skipped, so the sweep can be stopped and continued. One setting by hand:

```bash
python -m stresstest.eval --perturb brightness=0.6 latency=2 -- \
    --policy.path=lerobot/diffusion_pusht --env.type=pusht --policy.device=mps \
    --eval.n_episodes=50 --eval.batch_size=10 --eval.use_async_envs=false --output_dir=runs/my_test
```

### Optional: train my own policy (runs for hours)

`scripts/train_ablation.sh` trains ACT on 50 and on all 206 PushT demonstrations and puts both through the
same series. The question: how many demonstrations does a new skill need, and do more demonstrations also
make the policy more robust?

## How it works

| File | What it does |
|---|---|
| `stresstest/perturb.py` | The perturbations, wrapped around LeRobot's own pre- and postprocessor |
| `stresstest/eval.py` | Runs `lerobot-eval` unchanged, with the wrappers in place |
| `stresstest/settings.py` | The test series (setting names and strengths) |
| `scripts/run_sweep.py` | Runs every setting with the same seeds |
| `scripts/summarize.py` | Table, chart with intervals, grid of policy views, example videos |
| `tests/` | Unit tests for every perturbation, including latency timing (`pytest`) |

## Limits

- Simulation only. PushT is a 2D pushing task with a 96x96 camera; a real robot's failures will differ.
  The point is the method: a repeatable test series with intervals, ready to run on real recordings.
- Perturbations are applied to the policy's inputs and outputs, not inside the physics, so a "knocked camera"
  is a shifted image, not a new camera pose.
- 20 episodes per setting finds large effects, not small ones.

What I tried and what happened, including what didn't work, is in [LOG.md](LOG.md).

## License

MIT
