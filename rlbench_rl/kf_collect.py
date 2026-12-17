"""JevBot-KF data + ceiling: replay each live demo's keyframes through the RLBench planner.

For every (task, variation, seed) a sim makes a live demo, restores its initial state and returns the demo's
keyframes (PerAct's keypoints). We discretise each keyframe (kf_common.encode), execute the *discretised* pose
with the planner (what a perfect policy could do under this action space) and record the observation before
each keyframe. The replay success rate is the ceiling of the keyframe protocol; successful replays become
training rows {"state", "images": [<view>.png ...], "kf": [8 class indices], "task", "seed", "variation", "t"}.

CPU only. One thread per simulation process. Set JEVBOT_VIEWS for the cameras (default in kf jobs: 4 views).
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from rlbench_rl import kf_common as kf  # noqa: E402
from rlbench_rl.collect import EVAL_SEED_BASE, TASKS18, save_png  # noqa: E402
from rlbench_rl.simpool import start_pool  # noqa: E402

VIEWS = os.environ.get("JEVBOT_VIEWS", "front,wrist").split(",")


def run_episode(sim, task, variation, seed, save_dir, exact=False, pos_noise=0, noise_rng=None):
    t0 = time.time()
    reply = sim.call("reset_kf", task, variation, seed, True)
    keys = reply["env"]["keyframes"]
    instr = reply["instruction"]
    rows, hist, invalid, success = [], [], 0, False
    for k, (pose, open_, ignore) in enumerate(keys[:kf.MAX_KEYFRAMES]):
        cls = kf.encode(pose, open_, ignore)
        rows.append((kf.request(instr, reply, k, hist), cls, k, (pose, open_, ignore)))
        exec_cls = list(cls)
        if pos_noise:  # precision test: shift each position bin by a uniform integer in [-pos_noise, pos_noise]
            for a in range(3):
                exec_cls[a] = int(min(kf.NPOS - 1, max(0, exec_cls[a] + noise_rng.integers(-pos_noise, pos_noise + 1))))
        target, o, ig = (pose, open_, bool(ignore)) if exact else kf.decode(exec_cls)
        reply = sim.call("step_kf", list(map(float, target)), float(o), bool(ig))
        hist.append(cls)
        invalid += int(reply["env"]["invalid"])
        if reply["env"]["success"]:
            success = True
            break
    rec = {"task": task, "variation": reply.get("variation", variation), "seed": seed, "success": success,
           "keyframes": len(keys), "executed": len(rows), "invalid": invalid, "seconds": round(time.time() - t0, 1)}
    if save_dir is not None and success:
        d = os.path.join(save_dir, task, str(seed))
        os.makedirs(d, exist_ok=True)
        lines = []
        for req, cls, k, raw in rows:
            paths = []
            for name, url in zip(VIEWS, req["images"]):
                p = os.path.join(d, f"k{k:02d}_{name}.png")
                save_png(url, p)
                paths.append(p)
            # raw keyframe kept so a different binning (JEVBOT_KF_BINS) can re-encode without re-collecting
            lines.append(json.dumps({"state": req["state"], "images": paths, "kf": cls, "pose": list(raw[0]),
                                     "open": raw[1], "ignore": raw[2], "task": task, "seed": seed, "t": k}))
        with open(os.path.join(d, "rows.jsonl"), "w") as f:
            f.write("\n".join(lines) + "\n")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=",".join(TASKS18))
    ap.add_argument("--episodes", type=int, default=100, help="per task")
    ap.add_argument("--split", choices=["train", "eval"], default="train")
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--sims", type=int, default=48)
    ap.add_argument("--exact", action="store_true", help="execute the exact demo keyframes (no discretisation)")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--pos-noise-bins", type=int, default=0, help="precision test: random position-bin error")
    ap.add_argument("--run-dir", default="runs/kf_collect")
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--env-sh", default=os.environ.get("SIM_ENV_SH", "sim_env.sh"))
    args = ap.parse_args()
    os.makedirs(args.run_dir, exist_ok=True)
    save_dir = (args.data_dir or os.path.join(args.run_dir, "data")) if args.save else None
    tasks = args.tasks.split(",")
    base = EVAL_SEED_BASE if args.split == "eval" else 0
    jobs: queue.Queue = queue.Queue()
    for i in range(args.episodes):
        for task in tasks:
            jobs.put((task, i, base + args.seed_offset + i))
    total = jobs.qsize()
    sims = start_pool(args.sims, args.run_dir, args.env_sh)
    print(f"[kf_collect] {len(sims)} sims, {total} episodes, views={VIEWS}, exact={args.exact}, save={save_dir}",
          flush=True)
    out = open(os.path.join(args.run_dir, "kf_episodes.jsonl"), "a")
    lock = threading.Lock()
    stats = defaultdict(lambda: [0, 0, 0, 0])  # success, episodes, keyframes, invalid
    t_start = time.time()

    def loop(sim):
        while True:
            try:
                task, var, seed = jobs.get_nowait()
            except queue.Empty:
                return
            try:
                rec = run_episode(sim, task, var, seed, save_dir, args.exact, args.pos_noise_bins,
                                  np.random.default_rng(seed))
            except Exception as e:
                rec = {"task": task, "variation": var, "seed": seed, "success": False, "error": repr(e)[-400:]}
            with lock:
                out.write(json.dumps(rec) + "\n")
                out.flush()
                s = stats[task]
                s[0] += int(rec["success"])
                s[1] += 1
                s[2] += rec.get("keyframes", 0)
                s[3] += rec.get("invalid", 0)
                done = sum(v[1] for v in stats.values())
                if done % 50 == 0 or done == total:
                    print(f"[kf_collect] {done}/{total} episodes, {time.time() - t_start:.0f}s", flush=True)

    threads = [threading.Thread(target=loop, args=(s,), daemon=True) for s in sims]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    summary = {t: {"success": v[0], "episodes": v[1], "rate": round(v[0] / max(1, v[1]), 3),
                   "mean_keyframes": round(v[2] / max(1, v[1]), 1), "invalid": v[3]} for t, v in stats.items()}
    mean = sum(v["rate"] for v in summary.values()) / max(1, len(summary))
    print("[summary] " + json.dumps(summary), flush=True)
    print(f"[summary] mean keyframe-replay success over {len(summary)} tasks: {mean:.3f}", flush=True)
    json.dump({"tasks": summary, "mean": mean}, open(os.path.join(args.run_dir, "kf_summary.json"), "w"), indent=1)
    for s in sims:
        try:
            s.proc.kill()
        except Exception:
            pass
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
