"""Run the scripted expert on RLBench tasks: protocol ceiling + behaviour-cloning data.

For every (task, variation, seed) a sim generates a live demo, restores the same initial state and lets the
expert (oracle.py) drive the choice-only protocol to the end. We record per episode: success, rounds, invalid
moves; and, with --save, every decision of the successful episodes as a training row
    {"state": <protocol state>, "images": [front.png, wrist.png], "answer": <option key>, "task", "seed", "t"}
(the question is protocol.question(), the same for every row, so it is not stored).

CPU only. One thread per simulation process (the calls are blocking IPC).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import queue
import sys
import threading
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from robot_use import protocol  # noqa: E402
from rlbench_rl.simpool import Episode, start_pool  # noqa: E402

TASKS18 = ["close_jar", "reach_and_drag", "insert_onto_square_peg", "meat_off_grill", "open_drawer", "place_cups",
           "place_wine_at_rack_location", "push_buttons", "put_groceries_in_cupboard", "put_item_in_drawer",
           "put_money_in_safe", "light_bulb_in", "slide_block_to_color_target", "place_shape_in_shape_sorter",
           "stack_blocks", "stack_cups", "sweep_to_dustpan_of_size", "turn_tap"]
EVAL_SEED_BASE = 1_000_000  # evaluation seeds never overlap training seeds


def save_png(data_url: str, path: str):
    with open(path, "wb") as f:
        f.write(base64.b64decode(data_url.split(",", 1)[1]))


def run_episode(sim, task, variation, seed, max_rounds, save_dir):
    t0 = time.time()
    reply = sim.call("reset", task, variation, seed, True)
    ep = Episode(task, variation, seed, reply, max_rounds)
    rows, why = [], defaultdict(int)
    while not ep.done:
        req = ep.request()
        ex = sim.call("expert")
        choice = ex["choice"]
        why[ex["info"]["why"]] += 1
        if save_dir is not None:
            rows.append((req, choice, ep.round))
        if ex["info"]["why"] == "done" and ep.round > 0 and why["done"] > 3:
            break  # expert has no targets left and the task did not end: count as failure
        ep.apply(choice, sim.call("step", choice))
    rec = {"task": task, "variation": ep.variation, "seed": seed, "success": ep.success, "rounds": ep.round,
           "invalid": ep.invalid, "demo": reply["env"].get("demo"), "why": dict(why),
           "seconds": round(time.time() - t0, 1), "instruction": ep.instruction}
    if save_dir is not None and ep.success:
        d = os.path.join(save_dir, task, str(seed))
        os.makedirs(d, exist_ok=True)
        lines = []
        for req, choice, t in rows:
            paths = []
            for name, url in zip(("front", "wrist"), req["images"]):
                p = os.path.join(d, f"t{t:03d}_{name}.png")
                save_png(url, p)
                paths.append(p)
            lines.append(json.dumps({"state": req["state"], "images": paths, "answer": choice, "task": task,
                                     "seed": seed, "variation": ep.variation, "t": t}))
        with open(os.path.join(d, "rows.jsonl"), "w") as f:
            f.write("\n".join(lines) + "\n")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=",".join(TASKS18))
    ap.add_argument("--episodes", type=int, default=25, help="per task")
    ap.add_argument("--split", choices=["train", "eval"], default="train")
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--sims", type=int, default=12)
    ap.add_argument("--max-rounds", type=int, default=300)
    ap.add_argument("--save", action="store_true", help="write BC rows for successful episodes")
    ap.add_argument("--run-dir", default="runs/collect")
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--env-sh", default=os.environ.get("SIM_ENV_SH", "sim_env.sh"))
    args = ap.parse_args()
    os.makedirs(args.run_dir, exist_ok=True)
    save_dir = (args.data_dir or os.path.join(args.run_dir, "data")) if args.save else None
    tasks = args.tasks.split(",")
    base = EVAL_SEED_BASE if args.split == "eval" else 0
    jobs: queue.Queue = queue.Queue()
    for i in range(args.episodes):  # interleave tasks so partial results cover every task
        for task in tasks:
            jobs.put((task, i, base + args.seed_offset + i))
    total = jobs.qsize()
    sims = start_pool(args.sims, args.run_dir, args.env_sh)
    print(f"[collect] {len(sims)} sims, {total} episodes, split={args.split}, save={save_dir}", flush=True)
    out = open(os.path.join(args.run_dir, "expert_episodes.jsonl"), "a")
    lock = threading.Lock()
    stats = defaultdict(lambda: [0, 0, 0, 0.0])  # success, episodes, rounds, seconds
    t_start = time.time()

    def loop(sim):
        while True:
            try:
                task, var, seed = jobs.get_nowait()
            except queue.Empty:
                return
            try:
                rec = run_episode(sim, task, var, seed, args.max_rounds, save_dir)
            except Exception as e:  # a bad demo or a sim error: record and move on
                rec = {"task": task, "variation": var, "seed": seed, "success": False, "error": repr(e)[-400:]}
            with lock:
                out.write(json.dumps(rec) + "\n")
                out.flush()
                s = stats[task]
                s[0] += int(rec["success"])
                s[1] += 1
                s[2] += rec.get("rounds", 0)
                s[3] += rec.get("seconds", 0.0)
                done = sum(v[1] for v in stats.values())
                if done % 25 == 0 or done == total:
                    print(f"[collect] {done}/{total} episodes, {time.time() - t_start:.0f}s", flush=True)

    threads = [threading.Thread(target=loop, args=(s,), daemon=True) for s in sims]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    summary = {t: {"success": v[0], "episodes": v[1], "rate": round(v[0] / max(1, v[1]), 3),
                   "mean_rounds": round(v[2] / max(1, v[1]), 1), "mean_seconds": round(v[3] / max(1, v[1]), 1)}
               for t, v in stats.items()}
    mean = sum(v["rate"] for v in summary.values()) / max(1, len(summary))
    print("[summary] " + json.dumps(summary), flush=True)
    print(f"[summary] mean expert success over {len(summary)} tasks: {mean:.3f}", flush=True)
    json.dump({"tasks": summary, "mean": mean}, open(os.path.join(args.run_dir, "expert_summary.json"), "w"), indent=1)
    for s in sims:  # results are on disk: don't wait on sims (a hung one blocked the job for minutes)
        try:
            s.proc.kill()
        except Exception:
            pass
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
