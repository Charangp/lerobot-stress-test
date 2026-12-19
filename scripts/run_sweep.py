"""Run the whole test series: every setting in stresstest/settings.py, same episodes and seeds each time.

    python scripts/run_sweep.py --policy lerobot/diffusion_pusht --device mps --episodes 50
    python scripts/run_sweep.py --only baseline latency_3          # just some settings

Finished settings are skipped, so you can stop and continue. Delete runs/<setting> to redo one.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stresstest.settings import SETTINGS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="lerobot/diffusion_pusht", help="Hub id or local checkpoint folder")
    ap.add_argument("--env", default="pusht")
    ap.add_argument("--device", default="mps", help="mps (Apple GPU), cuda or cpu")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--batch", type=int, default=10, help="Episodes run in parallel")
    ap.add_argument("--seed", type=int, default=1000, help="Same start positions for every setting")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--only", nargs="*", help="Run only these settings")
    args = ap.parse_args()

    names = args.only or list(SETTINGS)
    unknown = set(names) - set(SETTINGS)
    if unknown:
        raise SystemExit(f"Unknown settings {sorted(unknown)}. Known: {', '.join(SETTINGS)}")

    root = Path(__file__).resolve().parents[1]
    for i, name in enumerate(names, 1):
        out = Path(args.runs) / name
        if (out / "eval_info.json").exists():
            print(f"[{i}/{len(names)}] {name}: done already, skipping")
            continue
        cmd = [
            sys.executable, "-m", "stresstest.eval", "--perturb", *SETTINGS[name], "--",
            f"--policy.path={args.policy}", f"--policy.device={args.device}", f"--env.type={args.env}",
            f"--eval.n_episodes={args.episodes}", f"--eval.batch_size={args.batch}",
            "--eval.use_async_envs=false", f"--seed={args.seed}", f"--output_dir={out}",
        ]
        print(f"[{i}/{len(names)}] {name}: {' '.join(SETTINGS[name]) or 'no perturbation'}", flush=True)
        t0 = time.time()
        res = subprocess.run(cmd, cwd=root)
        if res.returncode != 0:
            raise SystemExit(f"{name} failed (exit {res.returncode}). Fix it, then rerun: finished settings are kept.")
        print(f"    finished in {time.time() - t0:.0f} s", flush=True)
    print("\nAll done. Next: python scripts/summarize.py")


if __name__ == "__main__":
    main()
