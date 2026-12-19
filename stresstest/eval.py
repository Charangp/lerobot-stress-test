"""Run LeRobot's own evaluation (lerobot-eval) with a perturbation between simulator and policy.

Everything that is not a --perturb argument is passed to lerobot-eval unchanged, so the policy is
loaded, run and scored exactly as LeRobot does it. Example:

    python -m stresstest.eval --perturb brightness=0.6 latency=2 -- \
        --policy.path=lerobot/diffusion_pusht --env.type=pusht \
        --eval.n_episodes=50 --eval.batch_size=10 --output_dir=runs/dark_slow

Writes LeRobot's eval_info.json (success rate with 95% Wilson interval, videos) plus perturbation.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from stresstest.perturb import Perturbation, PerturbedPostprocessor, PerturbedPreprocessor


def split_args(argv: list[str]) -> tuple[list[str], list[str]]:
    if "--" in argv:
        i = argv.index("--")
        return argv[:i], argv[i + 1 :]
    return argv, []


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    ours, theirs = split_args(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--perturb", nargs="*", default=[], metavar="NAME=VALUE")
    ap.add_argument("--perturb-seed", type=int, default=0)
    args = ap.parse_args(ours)

    p = Perturbation.parse(args.perturb + [f"seed={args.perturb_seed}"])
    out = next((a.split("=", 1)[1] for a in theirs if a.startswith("--output_dir=")), None)
    if out is None:
        raise SystemExit("Pass --output_dir=... after -- so results of different settings don't mix")
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "perturbation.json").write_text(json.dumps({"label": p.label(), **asdict(p)}, indent=2))

    import lerobot.scripts.lerobot_eval as le

    original = le.make_pre_post_processors

    def patched(*a, **kw):
        pre, post = original(*a, **kw)
        return PerturbedPreprocessor(pre, p, str(Path(out) / "policy_view.png")), PerturbedPostprocessor(post, p)

    le.make_pre_post_processors = patched
    print(f"[stresstest] setting: {p.label()}", flush=True)
    sys.argv = ["lerobot-eval", *theirs]
    le.main()


if __name__ == "__main__":
    main()
