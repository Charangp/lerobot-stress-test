"""Collect all runs into one table, one chart, a grid of what the policy saw, and example videos.

    python scripts/summarize.py            # reads runs/, writes results/

Outputs:
    results/summary.md        table: success rate, 95% interval, change vs. baseline, per setting
    results/summary.csv       the same as CSV
    results/robustness.png    success rate per setting with 95% intervals
    results/policy_views.png  the first camera image the policy saw in each setting
    results/videos/           one success and one failure from the baseline and from the hardest setting
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stresstest.settings import GROUPS, SETTINGS  # noqa: E402

INK, INK_2, SERIES, SURFACE = "#191919", "#666666", "#257de0", "#ffffff"


def load_runs(runs: Path) -> dict[str, dict]:
    out = {}
    for name in SETTINGS:
        f = runs / name / "eval_info.json"
        if not f.exists():
            continue
        info = json.loads(f.read_text())
        ov = info["overall"]
        task = info["per_task"][0]["metrics"] if info.get("per_task") else {}
        out[name] = {
            "setting": name,
            "perturbation": " ".join(SETTINGS[name]) or "none",
            "n": ov["n_episodes"],
            "success": ov["n_success"],
            "rate": ov["pc_success"],
            "lo": ov["pc_success_ci95"][0],
            "hi": ov["pc_success_ci95"][1],
            "avg_max_reward": ov.get("avg_max_reward"),
            "videos": list(zip(task.get("video_paths", []), task.get("successes", []))),
        }
    return out


def overlap_note(r: dict, base: dict) -> str:
    if r is base:
        return "reference"
    if r["hi"] < base["lo"]:
        return "clearly worse"
    if r["lo"] > base["hi"]:
        return "clearly better"
    return "within noise"


def write_tables(rows: dict[str, dict], out: Path) -> None:
    base = rows.get("baseline")
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["setting", "perturbation", "episodes", "successes", "success_pct", "ci95_low", "ci95_high", "vs_baseline_pts"])
        for r in rows.values():
            d = r["rate"] - base["rate"] if base else ""
            w.writerow([r["setting"], r["perturbation"], r["n"], r["success"], f"{r['rate']:.1f}",
                        f"{r['lo']:.1f}", f"{r['hi']:.1f}", f"{d:+.1f}" if base else ""])
    lines = ["| Group | Setting | Success | 95% interval | vs. baseline | Verdict |", "|---|---|---|---|---|---|"]
    for group, names in GROUPS.items():
        for name in names:
            if name not in rows:
                continue
            r = rows[name]
            d = f"{r['rate'] - base['rate']:+.0f} pts" if base and r is not base else "-"
            verdict = overlap_note(r, base) if base else ""
            lines.append(f"| {group} | `{r['perturbation']}` | {r['success']}/{r['n']} ({r['rate']:.0f}%) "
                         f"| {r['lo']:.0f}-{r['hi']:.0f}% | {d} | {verdict} |")
    lines.append("")
    lines.append("'Clearly worse/better' means the 95% intervals do not overlap; 'within noise' means "
                 "this many episodes cannot tell the setting apart from the baseline.")
    (out / "summary.md").write_text("\n".join(lines) + "\n")


def plot(rows: dict[str, dict], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = [(g, n) for g, names in GROUPS.items() for n in names if n in rows]
    labels, ys, y = [], [], 0.0
    prev = None
    for g, n in order:
        if prev is not None and g != prev:
            y += 0.6  # gap between groups
        ys.append(y)
        labels.append(f"{g}: {rows[n]['perturbation']}" if g != "Baseline" else "Baseline (no change)")
        y += 1
        prev = g

    fig, ax = plt.subplots(figsize=(8.5, 0.36 * len(order) + 1.4), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    base = rows.get("baseline")
    if base:
        ax.axvspan(base["lo"], base["hi"], color="#e9e9e9", zorder=0, lw=0)
        ax.axvline(base["rate"], color=INK_2, lw=1, ls=(0, (3, 3)), zorder=1)
    for (g, n), yy in zip(order, ys):
        r = rows[n]
        ax.plot([r["lo"], r["hi"]], [yy, yy], color=SERIES, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter([r["rate"]], [yy], s=42, color=SERIES, edgecolor=SURFACE, linewidth=1.5, zorder=3)
        ax.text(min(r["hi"] + 2, 101), yy, f"{r['rate']:.0f}%  ({r['success']}/{r['n']})",
                va="center", ha="left", fontsize=8, color=INK)
    ax.set_yticks(ys, labels, fontsize=8, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 118)
    ax.set_xticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)], fontsize=8, color=INK_2)
    ax.set_xlabel("Success rate (dot) with 95% interval (line)", fontsize=8, color=INK_2)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#eeeeee", lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    n_eps = base["n"] if base else next(iter(rows.values()))["n"]
    ax.set_title(f"How robust is the policy? {n_eps} episodes per setting; grey band = baseline interval",
                 fontsize=9.5, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(out / "robustness.png", facecolor=SURFACE)
    plt.close(fig)


def view_grid(rows: dict[str, dict], runs: Path, out: Path) -> None:
    from PIL import Image, ImageDraw

    names = [n for n in SETTINGS if (runs / n / "policy_view.png").exists()]
    if not names:
        return
    tile, cols, cap = 200, 4, 26
    grid = Image.new("RGB", (cols * tile, ((len(names) + cols - 1) // cols) * (tile + cap)), "white")
    draw = ImageDraw.Draw(grid)
    for i, n in enumerate(names):
        x, y = (i % cols) * tile, (i // cols) * (tile + cap)
        grid.paste(Image.open(runs / n / "policy_view.png").convert("RGB").resize((tile - 8, tile - 8)), (x + 4, y + 4))
        txt = n if n not in rows else f"{n}: {rows[n]['rate']:.0f}%"
        draw.text((x + 6, y + tile), txt, fill=INK)
    grid.save(out / "policy_views.png")


def copy_videos(rows: dict[str, dict], out: Path) -> None:
    vdir = out / "videos"
    vdir.mkdir(exist_ok=True)
    picks = []
    if "baseline" in rows:
        picks.append(("baseline", rows["baseline"]))
    worst = min((r for k, r in rows.items() if k != "baseline"), key=lambda r: r["rate"], default=None)
    if worst:
        picks.append((worst["setting"], worst))
    for name, r in picks:
        for want, tag in ((True, "success"), (False, "failure")):
            src = next((p for p, ok in r["videos"] if bool(ok) == want and Path(p).exists()), None)
            if src:
                shutil.copy2(src, vdir / f"{name}_{tag}.mp4")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    runs, out = Path(args.runs), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load_runs(runs)
    if not rows:
        raise SystemExit(f"No finished runs in {runs}/. Run scripts/run_sweep.py first.")
    write_tables(rows, out)
    plot(rows, out)
    view_grid(rows, runs, out)
    copy_videos(rows, out)
    print((out / "summary.md").read_text())
    print(f"Wrote {out}/summary.md, summary.csv, robustness.png, policy_views.png, videos/")


if __name__ == "__main__":
    main()
