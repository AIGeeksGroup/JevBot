"""Evaluate a policy on RLBench (greedy, held-out seeds) or collect DAgger data with it.

Policy = Matilda-Decision-v1 + an optional fine-tuned policy dir (bc_train.py: LoRA adapter + readout).
All sims step in lock-step; one batched model call per round covers every live episode.

  --mode eval    : greedy argmax over the protocol options, eval seeds (collect.EVAL_SEED_BASE + i), success per task.
  --mode dagger  : the policy drives (sampling at --temperature, or the expert with probability --beta);
                   at every visited state the scripted expert's option is saved as the label
                   (rows.jsonl in the same format as collect.py --save).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from robot_use import protocol  # noqa: E402
from rlbench_rl.collect import EVAL_SEED_BASE, TASKS18, save_png  # noqa: E402
from rlbench_rl.gpu_pool import GpuPool  # noqa: E402
from rlbench_rl.simpool import Episode, start_pool  # noqa: E402

KEYS = list(protocol.CODEBOOK)


def row_of(req: dict) -> dict:
    return {"state": req["state"], "question": req["questions"]["action"], "images": req["images"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eval", "dagger"], default="eval")
    ap.add_argument("--ckpt", default=os.path.join(os.environ.get("JEVBOT_ROOT", "."), "models/matilda-decision-v1"))
    ap.add_argument("--policy", default="", help="bc_train.py output dir (adapter/ + readout.safetensors)")
    ap.add_argument("--gpus", type=int, default=4)
    ap.add_argument("--sims", type=int, default=12)
    ap.add_argument("--tasks", default=",".join(TASKS18))
    ap.add_argument("--episodes", type=int, default=25, help="per task")
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--max-rounds", type=int, default=150)
    ap.add_argument("--rounds-json", default="", help="expert_summary.json: per-task cap = cap_mult x expert rounds + 10")
    ap.add_argument("--cap-mult", type=float, default=1.5)
    ap.add_argument("--temperature", type=float, default=1.0, help="dagger sampling temperature")
    ap.add_argument("--beta", type=float, default=0.0, help="dagger: probability of executing the expert option")
    ap.add_argument("--run-dir", default="runs/eval")
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--env-sh", default=os.environ.get("SIM_ENV_SH", "sim_env.sh"))
    ap.add_argument("--hours", type=float, default=0.0)
    args = ap.parse_args()
    os.makedirs(args.run_dir, exist_ok=True)
    dagger = args.mode == "dagger"
    data_dir = args.data_dir or os.path.join(args.run_dir, "data")
    tasks = args.tasks.split(",")
    caps = defaultdict(lambda: args.max_rounds)
    if args.rounds_json:
        for t, v in json.load(open(args.rounds_json))["tasks"].items():
            caps[t] = min(args.max_rounds, int(args.cap_mult * v["mean_rounds"]) + 10)
    base = 0 if dagger else EVAL_SEED_BASE
    jobs = [(t, i, base + args.seed_offset + i) for i in range(args.episodes) for t in tasks]
    jobs.reverse()  # pop() from the end keeps the task-interleaved order
    rng = random.Random(1234)

    pool = GpuPool(args.ckpt, args.gpus, args.policy or None)
    sims = start_pool(args.sims, args.run_dir, args.env_sh)
    print(f"[eval] mode={args.mode} policy={args.policy or 'base'} {len(jobs)} episodes, {len(sims)} sims", flush=True)
    out = open(os.path.join(args.run_dir, f"{args.mode}_episodes.jsonl"), "a")
    stats = defaultdict(lambda: [0, 0])
    live: dict[int, dict] = {}
    t_start = time.time()

    def start(i):
        while jobs:
            task, var, seed = jobs.pop()
            sims[i].send("reset", task, var, seed, dagger)
            try:
                reply = sims[i].recv()
            except Exception as e:
                out.write(json.dumps({"task": task, "seed": seed, "success": False, "error": repr(e)[-300:]}) + "\n")
                stats[task][1] += 1
                continue
            live[i] = {"ep": Episode(task, var, seed, reply, caps[task]), "rows": [], "t0": time.time()}
            return

    for i in range(len(sims)):
        start(i)
    while live:
        if args.hours and time.time() - t_start > args.hours * 3600:
            break
        idx = sorted(live)
        reqs = [live[i]["ep"].request() for i in idx]
        logits = pool.logits([row_of(r) for r in reqs], len(KEYS))
        labels = {}
        if dagger:
            for i in idx:
                sims[i].send("expert")
            for i in idx:
                labels[i] = sims[i].recv()["choice"]
        choices = {}
        for j, i in enumerate(idx):
            if not dagger:
                choices[i] = KEYS[int(np.argmax(logits[j]))]
            elif rng.random() < args.beta:
                choices[i] = labels[i]
            else:
                z = logits[j] / args.temperature
                p = np.exp(z - z.max())
                p /= p.sum()
                choices[i] = KEYS[int(rng.choices(range(len(KEYS)), weights=p)[0])]
            if dagger and labels[i] != "hold":  # "hold" = expert out of targets, not "stop here": no label
                live[i]["rows"].append((reqs[j], labels[i], live[i]["ep"].round))
        for i in idx:
            sims[i].send("step", choices[i])
        for i in idx:
            st = live[i]
            st["ep"].apply(choices[i], sims[i].recv())
            ep = st["ep"]
            if ep.done:
                rec = {"task": ep.task, "variation": ep.variation, "seed": ep.seed, "success": ep.success,
                       "rounds": ep.round, "invalid": ep.invalid, "seconds": round(time.time() - st["t0"], 1)}
                out.write(json.dumps(rec) + "\n")
                out.flush()
                stats[ep.task][0] += int(ep.success)
                stats[ep.task][1] += 1
                if dagger:
                    d = os.path.join(data_dir, ep.task, f"d{ep.seed}")
                    os.makedirs(d, exist_ok=True)
                    lines = []
                    for req, label, t in st["rows"]:
                        paths = []
                        for name, url in zip(("front", "wrist"), req["images"]):
                            p = os.path.join(d, f"t{t:03d}_{name}.png")
                            save_png(url, p)
                            paths.append(p)
                        lines.append(json.dumps({"state": req["state"], "images": paths, "answer": label,
                                                 "task": ep.task, "seed": ep.seed, "variation": ep.variation, "t": t,
                                                 "dagger": True, "episode_success": ep.success}))
                    with open(os.path.join(d, "rows.jsonl"), "w") as f:
                        f.write("\n".join(lines) + "\n")
                del live[i]
                done = sum(v[1] for v in stats.values())
                if done % 20 == 0:
                    rates = {t: f"{v[0]}/{v[1]}" for t, v in stats.items()}
                    print(f"[eval] {done} episodes {time.time() - t_start:.0f}s {json.dumps(rates)}", flush=True)
                start(i)
    summary = {t: {"success": v[0], "episodes": v[1], "rate": round(v[0] / max(1, v[1]), 3)} for t, v in stats.items()}
    mean = sum(v["rate"] for v in summary.values()) / max(1, len(summary))
    print("[summary] " + json.dumps(summary), flush=True)
    print(f"[summary] {args.mode} mean success over {len(summary)} tasks: {mean:.3f}", flush=True)
    json.dump({"tasks": summary, "mean": mean, "policy": args.policy, "mode": args.mode},
              open(os.path.join(args.run_dir, f"{args.mode}_summary.json"), "w"), indent=1)
    for s in sims:  # results are on disk: don't wait on sims or GPU workers
        try:
            s.proc.kill()
        except Exception:
            pass
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
