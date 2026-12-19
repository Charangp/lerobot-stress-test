#!/usr/bin/env bash
# OPTIONAL, runs for hours: train your own ACT policy on PushT demos with fewer and more demonstrations,
# then put each through the same test series. Question: how many demos does a new skill need,
# and do more demos also make the policy more robust?
#
#   bash scripts/train_ablation.sh              # 50 demos and all 206 demos, 30k steps each
#   STEPS=5000 DEMOS="25 206" bash scripts/train_ablation.sh
set -euo pipefail
source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1
STEPS=${STEPS:-30000}
DEMOS=${DEMOS:-"50 206"}
DEVICE=${DEVICE:-mps}
for n in $DEMOS; do
  out="checkpoints/act_${n}demos"
  if [ ! -d "$out/checkpoints/last/pretrained_model" ]; then
    eps=$(python -c "print('[' + ','.join(map(str, range($n))) + ']')")
    lerobot-train --policy.type=act --policy.push_to_hub=false --policy.device="$DEVICE" \
      --dataset.repo_id=lerobot/pusht "--dataset.episodes=$eps" --env.type=pusht \
      --steps="$STEPS" --batch_size=16 --env_eval_freq=0 --save_freq="$STEPS" \
      --num_workers=2 --output_dir="$out"
  fi
  python scripts/run_sweep.py --policy "$out/checkpoints/last/pretrained_model" --device "$DEVICE" \
    --runs "runs_act_${n}demos" --only baseline dark_0.6 camera_shift_8px occlusion_30pct latency_3
  python scripts/summarize.py --runs "runs_act_${n}demos" --out "results/act_${n}demos"
done
