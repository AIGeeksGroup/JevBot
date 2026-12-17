"""Reward curves of a GRPO run (kf_grpo.py or grpo_lora.py) -> CSV + PNG.

The raw reward (fraction of successful rollouts in an update) drifts with the task mix, because tasks are
sampled by p(1 - p). The task-balanced curve removes that drift: for a window of updates it takes each task's
success rate (tasks with at least MIN_EPISODES rollouts in the window; otherwise the task's last known rate)
and averages over tasks.

usage: python reward_curve.py RUN_DIR [--out DIR] [--window 5] [--base-eval eval_summary.json]
Writes reward_curve.csv, reward_per_task.csv, reward_curve.png, reward_per_task.png to DIR (default RUN_DIR/curves).
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from collections import defaultdict

MIN_EPISODES = 8
INK, MUTED, GRID = "#1f2328", "#8b949e", "#e6e8eb"
MAIN, RAW = "#2f6fde", "#a9b4c2"


def load(run):
    metrics = [json.loads(line) for line in open(os.path.join(run, "metrics.jsonl")) if line.strip()]
    eps = []
    for f in glob.glob(os.path.join(run, "episodes_rank*.jsonl")):
        eps.extend(json.loads(line) for line in open(f) if line.strip())
    return metrics, eps


def per_task_windows(eps, n_updates, window):
    stats = defaultdict(lambda: [0, 0])  # (window start, task) -> success, episodes
    for e in eps:
        w = (e["update"] - 1) // window
        stats[(w, e["task"])][0] += int(bool(e["success"]))
        stats[(w, e["task"])][1] += 1
    tasks = sorted({e["task"] for e in eps})
    n_win = (n_updates + window - 1) // window
    return tasks, n_win, stats


def balanced_curve(tasks, n_win, stats, base):
    last = dict(base)  # task -> last known rate (starts from the base policy's eval when given)
    out = []
    for w in range(n_win):
        for t in tasks:
            s, n = stats.get((w, t), (0, 0))
            if n >= MIN_EPISODES:
                last[t] = s / n
        known = [last[t] for t in tasks if t in last]
        out.append((sum(known) / len(known) if known else float("nan"), len(known)))
    return out


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", default="")
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--base-eval", default="", help="eval_summary.json of the start policy (fills unseen tasks)")
    args = ap.parse_args()
    out = args.out or os.path.join(args.run, "curves")
    os.makedirs(out, exist_ok=True)
    metrics, eps = load(args.run)
    if not metrics:
        raise SystemExit("no metrics yet")
    base = {}
    if args.base_eval:
        base = {t: v["rate"] for t, v in json.load(open(args.base_eval))["tasks"].items()}
    tasks, n_win, stats = per_task_windows(eps, metrics[-1]["update"], args.window)
    bal = balanced_curve(tasks, n_win, stats, base)

    with open(os.path.join(out, "reward_curve.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["update", "elapsed_h", "reward_mean", f"reward_task_balanced_w{args.window}", "groups",
                    "filtered", "filtered_frac", "kept", "rows", "grad_norm", "rollout_s", "update_s"])
        for m in metrics:
            b = bal[(m["update"] - 1) // args.window][0] if (m["update"] - 1) // args.window < len(bal) else ""
            w.writerow([m["update"], m.get("elapsed_h", ""), round(m["train_success"], 4),
                        round(b, 4) if b != "" else "", m["groups"], m["filtered"],
                        round(m["filtered"] / max(1, m["groups"]), 4), m["kept"], m["rows"],
                        round(m["grad_norm"], 4), m.get("rollout_s", ""), m.get("update_s", "")])
    with open(os.path.join(out, "reward_per_task.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["window", "updates", "task", "success", "episodes", "rate"])
        for wi in range(n_win):
            for t in tasks:
                s, n = stats.get((wi, t), (0, 0))
                w.writerow([wi, f"{wi * args.window + 1}-{(wi + 1) * args.window}", t, s, n,
                            round(s / n, 4) if n else ""])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = [m["update"] for m in metrics]
    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=160)
    ax.plot(x, [m["train_success"] for m in metrics], color=RAW, linewidth=1.2, label="raw reward (per update)")
    bx = [min(x[-1], (i + 1) * args.window) for i in range(n_win)]
    ax.plot(bx, [b for b, _ in bal], color=MAIN, linewidth=2.0, marker="o", markersize=4,
            label=f"task-balanced success ({args.window}-update windows)")
    if base:
        ax.axhline(sum(base.values()) / len(base), color=MUTED, linewidth=1.0, linestyle="--",
                   label="start policy, greedy eval")
    ax.set_xlabel("GRPO update", color=INK, fontsize=10)
    ax.set_ylabel("success rate", color=INK, fontsize=10)
    ax.set_ylim(0, 1)
    style(ax)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right")
    ax.set_title(os.path.basename(os.path.normpath(args.run)), color=INK, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "reward_curve.png"))
    plt.close(fig)

    cols = 6
    rows = (len(tasks) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(2.2 * cols, 1.7 * rows), dpi=140, sharex=True, sharey=True)
    for i, t in enumerate(tasks):
        ax = axes.flat[i]
        pts = [((wi + 1) * args.window, stats[(wi, t)][0] / stats[(wi, t)][1]) for wi in range(n_win)
               if stats.get((wi, t), (0, 0))[1] >= MIN_EPISODES]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=MAIN, linewidth=1.6, marker="o", markersize=3)
        if t in base:
            ax.axhline(base[t], color=MUTED, linewidth=0.9, linestyle="--")
        ax.set_title(t.replace("_", " ")[:26], color=INK, fontsize=7.5, loc="left")
        ax.set_ylim(-0.03, 1.03)
        style(ax)
    for j in range(len(tasks), rows * cols):
        axes.flat[j].axis("off")
    fig.supxlabel("GRPO update (window end)", color=INK, fontsize=9)
    fig.supylabel("rollout success", color=INK, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "reward_per_task.png"))
    plt.close(fig)
    print(f"[reward_curve] {len(metrics)} updates, {len(eps)} episodes -> {out}")


if __name__ == "__main__":
    main()
