"""Registry of RL runs for writing: one row per kf_grpo / grpo_lora run, with its config, reward curve summary and
the evaluations of its snapshots.

usage: python rl_registry.py JEVBOT_ROOT [--out results]
Scans JEVBOT_ROOT/runs/*-kfgrpo-* (and *-grpo-*), refreshes reward curves into results/<run>/ (reward_curve.py),
matches evaluations whose policy is a snapshot of the run (eval_summary.json "policy" or the run dir name), and
writes results/rl_summary.csv and results/rl_summary.md.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ["policy", "lr", "head_lr", "readout_lr", "sample_temperature", "topk", "ppo_epochs", "minibatches", "eps_low",
        "eps_high", "groups_per_rank", "group_size", "max_updates", "hours", "clip"]


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    return [json.loads(line) for line in open(path) if line.strip()]


def run_args(run):
    for snap in sorted(glob.glob(os.path.join(run, "u*")) + [os.path.join(run, "latest")]):
        st = os.path.join(snap, "train_state.json")
        if os.path.exists(st):
            d = json.load(open(st))
            return d.get("args", {}), d.get("kf_head", "flat")
    return {}, ""


def evals_of(root, run):
    name = os.path.basename(run)
    out = []
    for summ in glob.glob(os.path.join(root, "runs", "*eval*", "eval_summary.json")):
        s = json.load(open(summ))
        pol = s.get("policy", "")
        if name in pol:
            out.append((os.path.basename(os.path.normpath(pol)), round(100 * s["mean"], 1), os.path.basename(os.path.dirname(summ))))
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    out = args.out or os.path.join(args.root, "results")
    os.makedirs(out, exist_ok=True)
    rows = []
    for run in sorted(glob.glob(os.path.join(args.root, "runs", "*-kfgrpo-*"))):
        m = load_jsonl(os.path.join(run, "metrics.jsonl"))
        if not m:
            continue
        a, kind = run_args(run)
        rdir = os.path.join(out, os.path.basename(run))
        cmd = [sys.executable, os.path.join(HERE, "reward_curve.py"), run, "--out", rdir]
        if a.get("init_rates"):
            cmd += ["--base-eval", a["init_rates"]]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        bal = []
        curve = os.path.join(rdir, "reward_curve.csv")
        if os.path.exists(curve):
            col = [c for c in next(csv.reader(open(curve))) if c.startswith("reward_task_balanced")]
            bal = [float(r[col[0]]) for r in csv.DictReader(open(curve)) if col and r[col[0]]]
        ev = evals_of(args.root, run)
        row = {"run": os.path.basename(run), "head": kind, "updates": len(m),
               "rollouts": sum(r["groups"] for r in m) * a.get("group_size", 8),
               "elapsed_h": m[-1].get("elapsed_h", ""),
               "balanced_first": round(100 * bal[0], 1) if bal else "", "balanced_last": round(100 * bal[-1], 1) if bal else "",
               "balanced_max": round(100 * max(bal), 1) if bal else "",
               "evals": "; ".join(f"{snap}={mean}" for snap, mean, _ in ev)}
        row.update({k: a.get(k, "") for k in KEYS})
        row["policy"] = "/".join(os.path.normpath(str(row["policy"])).split(os.sep)[-2:]) if row["policy"] else ""
        rows.append(row)
        json.dump({"run": row, "evals": ev, "args": a}, open(os.path.join(rdir, "run_info.json"), "w"), indent=1)
    if not rows:
        print("no RL runs")
        return
    cols = list(rows[0].keys())
    with open(os.path.join(out, "rl_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out, "rl_summary.md"), "w") as f:
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for r in rows:
            f.write("| " + " | ".join(str(r[c]) for c in cols) + " |\n")
    print(f"[rl_registry] {len(rows)} runs -> {out}/rl_summary.csv")


if __name__ == "__main__":
    main()
