"""Evaluate a JevBot-KF policy on RLBench: greedy next-keyframe prediction, executed by the motion planner.

Same held-out seeds and variations as evaluate.py (EVAL_SEED_BASE + offset + i, variation i), so the scenes match
the choice-protocol evaluation. An episode ends on success, on the task's terminate flag or after
kf_common.MAX_KEYFRAMES keyframes. Writes eval_episodes.jsonl and eval_summary.json (same layout as evaluate.py).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from rlbench_rl import kf_common as kf  # noqa: E402
from rlbench_rl.collect import EVAL_SEED_BASE, TASKS18  # noqa: E402
from rlbench_rl.simpool import start_pool  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(os.environ.get("JEVBOT_ROOT", "."), "models/matilda-decision-v1"))
    ap.add_argument("--policy", required=True)
    ap.add_argument("--gpus", type=int, default=4)
    ap.add_argument("--sims", type=int, default=48)
    ap.add_argument("--tasks", default=",".join(TASKS18))
    ap.add_argument("--episodes", type=int, default=25)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--max-keyframes", type=int, default=kf.MAX_KEYFRAMES)
    ap.add_argument("--with-demo", action="store_true",
                    help="diagnosis: also make a live demo from the same initial state and log its keyframes "
                         "(encoded) next to the predicted ones; the policy never sees them")
    ap.add_argument("--repeat-temp", type=float, default=0.0,
                    help="if > 0: when the greedy keyframe repeats the previous one exactly (a stuck loop), "
                         "sample the keyframe from softmax(logits / repeat_temp) instead")
    ap.add_argument("--run-dir", default="runs/kf_eval")
    ap.add_argument("--env-sh", default=os.environ.get("SIM_ENV_SH", "sim_env.sh"))
    args = ap.parse_args()
    os.makedirs(args.run_dir, exist_ok=True)
    import numpy as np
    from rlbench_rl.gpu_pool import GpuPool
    rng = np.random.default_rng(0)

    st = os.path.join(args.policy, "train_state.json")
    bins = json.load(open(st)).get("kf_bins", [100, 72]) if os.path.exists(st) else [100, 72]
    if list(bins) != [kf.NPOS, kf.NROT]:
        raise SystemExit(f"policy trained with kf bins {bins}, but JEVBOT_KF_BINS gives {[kf.NPOS, kf.NROT]}")
    tasks = args.tasks.split(",")
    jobs = [(t, i, EVAL_SEED_BASE + args.seed_offset + i) for i in range(args.episodes) for t in tasks]
    n_jobs = len(jobs)
    pool = GpuPool(args.ckpt, args.gpus, args.policy)
    sims = start_pool(args.sims, args.run_dir, args.env_sh)
    print(f"[kf_eval] {len(sims)} sims, {n_jobs} episodes, policy={args.policy}", flush=True)
    out = open(os.path.join(args.run_dir, "eval_episodes.jsonl"), "w")
    stats = defaultdict(lambda: [0, 0])
    live: dict[int, dict] = {}
    t_start, done_n = time.time(), 0

    def finish(ep, success, error=""):
        nonlocal done_n
        rec = {"task": ep["task"], "variation": ep["var"], "seed": ep["seed"], "success": bool(success),
               "rounds": ep["k"], "invalid": ep["invalid"], "resampled": ep["resampled"],
               "keyframes": ep["hist"], "invalid_steps": ep["inv_steps"], "demo_keyframes": ep.get("demo"),
               "instruction": ep.get("instr", ""), "seconds": round(time.time() - ep["t0"], 1)}
        if error:
            rec["error"] = error[-300:]
        out.write(json.dumps(rec) + "\n")
        out.flush()
        stats[ep["task"]][0] += int(success)
        stats[ep["task"]][1] += 1
        done_n += 1
        if done_n % 50 == 0 or done_n == n_jobs:
            print(f"[kf_eval] {done_n}/{n_jobs} episodes, {time.time() - t_start:.0f}s", flush=True)

    while jobs or live:
        idle = [i for i in range(len(sims)) if i not in live]
        starting = []
        for i in idle:
            if not jobs:
                break
            task, var, seed = jobs.pop(0)
            sims[i].send("reset_kf", task, var, seed, bool(args.with_demo))
            starting.append((i, task, var, seed))
        for i, task, var, seed in starting:
            ep = {"task": task, "var": var, "seed": seed, "k": 0, "hist": [], "invalid": 0, "resampled": 0, "inv_steps": [],
                  "t0": time.time()}
            try:
                reply = sims[i].recv()
            except Exception as e:
                finish(ep, False, f"reset: {e!r}")
                continue
            ep["instr"], ep["reply"] = reply["instruction"], reply
            if args.with_demo:
                ep["demo"] = [kf.encode(p, o, ig) for p, o, ig in reply["env"].get("keyframes", [])]
            live[i] = ep
        if not live:
            continue
        order = list(live)
        reqs = [kf.request(live[i]["instr"], live[i]["reply"], live[i]["k"], live[i]["hist"]) for i in order]
        if args.repeat_temp > 0:  # needs the flat head's logits
            logits = pool.kf_logits(reqs)
            classes = kf.argmax_classes(logits)
        else:
            classes = [[int(v) for v in row] for row in pool.kf_pred(reqs)]
        if args.repeat_temp > 0:
            for j, i in enumerate(order):
                if live[i]["hist"] and classes[j] == live[i]["hist"][-1]:
                    classes[j] = kf.sample_classes(logits[j], args.repeat_temp, rng)
                    live[i]["resampled"] += 1
        for i, cls in zip(order, classes):
            pose, open_, ignore = kf.decode(cls)
            sims[i].send("step_kf", [float(v) for v in pose], float(open_), bool(ignore))
        for i, cls in zip(order, classes):
            ep = live[i]
            try:
                reply = sims[i].recv()
            except Exception as e:
                del live[i]
                finish(ep, False, f"step: {e!r}")
                continue
            ep["reply"], ep["k"] = reply, ep["k"] + 1
            ep["hist"].append(cls)
            ep["invalid"] += int(reply["env"]["invalid"])
            if reply["env"]["invalid"]:
                ep["inv_steps"].append(ep["k"] - 1)
            env = reply["env"]
            if env["success"] or env["terminate"] or ep["k"] >= args.max_keyframes:
                del live[i]
                finish(ep, env["success"])
    summary = {t: {"success": v[0], "episodes": v[1], "rate": round(v[0] / max(1, v[1]), 3)} for t, v in stats.items()}
    mean = sum(v["rate"] for v in summary.values()) / max(1, len(summary))
    print("[summary] " + json.dumps(summary), flush=True)
    print(f"[summary] mean success over {len(summary)} tasks: {mean:.3f}", flush=True)
    json.dump({"tasks": summary, "mean": mean, "policy": args.policy}, open(os.path.join(args.run_dir,
              "eval_summary.json"), "w"), indent=1)
    for s in sims:
        try:
            s.proc.kill()
        except Exception:
            pass
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
