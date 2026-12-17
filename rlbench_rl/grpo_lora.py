"""LoRA GRPO on RLBench, following PEAR's recipe (arXiv 2611.18562, MIT Han Lab), from a BC/DAgger policy.

PEAR recipe, as applied here (one decision per round, so a "token" of PEAR is one round here):
  - a group = 8 episodes from the same task, variation and seed (same initial state);
  - reward R = 1 if the simulator reports success by the end of the episode, else 0;
  - GRPO group-normalised advantage A_i = (R_i - mean R) / (std R + eps), given to every round of episode i;
  - DAPO group filter: all-success and all-failure groups are discarded and replaced (zero advantage);
  - REINFORCE policy loss, fully on-policy (rollouts use the current weights, one update per batch), so no
    importance ratio, no PPO clipping, no KL penalty, no entropy bonus; loss averaged over all rounds in the batch;
  - sampling temperature --sample-temperature (PEAR: 1.0; default 0.6 here, see the flag), used in the loss too.
Differences from PEAR: LoRA (+ readout) instead of full weights; task sampling weighted by p(1-p) of an
estimated success rate (PEAR's curriculum trains first on tasks that already give a signal).

One process per GPU; each owns --sims-per-rank simulators and its own model copy, collects its share of kept
groups, then all ranks all-reduce the LoRA/readout gradients and step together.
Output: run_dir/{latest,u0005,...}/ (adapter/, readout.safetensors, train_state.json) loadable by evaluate.py.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from rlbench_rl.bc_train import LORA_RE  # noqa: E402


def worker(rank: int, world: int, args, port: int):
    os.environ.setdefault("TRITON_CACHE_DIR", f"/tmp/triton_cache_grpo_{os.getpid()}_{rank}")
    import numpy as np
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from safetensors.torch import save_file
    from robot_use import protocol
    from rlbench_rl.collect import TASKS18
    from rlbench_rl.gpu_pool import _load, apply_policy
    from rlbench_rl.simpool import Episode, start_pool

    torch.cuda.set_device(rank)
    dev = f"cuda:{rank}"
    from datetime import timedelta
    # ranks wait for each other after rollouts; with the DAPO filter one rank can need much longer for its groups
    dist.init_process_group("nccl", rank=rank, world_size=world, init_method=f"tcp://127.0.0.1:{port}",
                            timeout=timedelta(hours=4))
    keys = list(protocol.CODEBOOK)
    n_opt = len(keys)
    tasks = args.tasks.split(",") if args.tasks else list(TASKS18)

    # ---- model: base + BC policy (merged) + fresh LoRA, as in bc_train ----
    model = None
    for r in range(world):
        if r == rank:
            t0 = time.time()
            _, model = _load(args.ckpt, rank)
            apply_policy(model, args.policy)
            print(f"[grpo] rank {rank} model loaded in {time.time() - t0:.0f}s", flush=True)
        dist.barrier()
    T = model.temperature
    from peft import LoraConfig, get_peft_model
    bb = model.backbone
    bb.config.use_cache = False
    bb.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.backbone = get_peft_model(bb, LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0,
                                                   target_modules=LORA_RE))
    model.readout.weight.requires_grad_(True)
    lora_params = [p for _, p in model.backbone.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": lora_params, "lr": args.lr},
                             {"params": [model.readout.weight], "lr": args.readout_lr}],
                            weight_decay=0.0, betas=(0.9, 0.99))
    trainable = lora_params + [model.readout.weight]

    # ---- sims, caps, task weights ----
    run_dir = args.run_dir
    sim_dir = os.path.join(run_dir, f"sims_rank{rank}")
    os.makedirs(sim_dir, exist_ok=True)
    sims = start_pool(args.sims_per_rank, sim_dir, args.env_sh)
    slots = [sims[i:i + args.group_size] for i in range(0, len(sims) - args.group_size + 1, args.group_size)]
    caps = defaultdict(lambda: args.max_rounds)
    if args.rounds_json:
        for t, v in json.load(open(args.rounds_json))["tasks"].items():
            caps[t] = min(args.max_rounds, int(1.5 * v["mean_rounds"]) + 10)
    p_est = {t: 0.0 for t in tasks}
    if args.init_rates:
        for t, v in json.load(open(args.init_rates))["tasks"].items():
            if t in p_est:
                p_est[t] = float(v["rate"])
    rng = random.Random(args.seed * 1000 + rank)

    def weight(t):
        p = p_est[t]
        return max(args.min_weight, p * (1 - p))

    def logits_of(reqs):
        rows = [{"state": q["state"], "question": q["questions"]["action"], "images": q["images"]} for q in reqs]
        out = []
        for i in range(0, len(rows), args.infer_batch):
            out.append(model(model.prepare(rows[i:i + args.infer_batch]))[:, :n_opt].float() / T)
        return torch.cat(out)

    ep_log = open(os.path.join(run_dir, f"episodes_rank{rank}.jsonl"), "a")
    metrics = open(os.path.join(run_dir, "metrics.jsonl"), "a") if rank == 0 else None

    def save(tag, update):
        if rank != 0:
            return
        out = os.path.join(run_dir, tag)
        os.makedirs(out, exist_ok=True)
        model.backbone.save_pretrained(os.path.join(out, "adapter"))
        save_file({"weight": model.readout.weight.detach().float().cpu().contiguous()},
                  os.path.join(out, "readout.safetensors"))
        # init_policy: gpu_pool.apply_policy merges the parent policy first, then this adapter
        json.dump({"update": update, "args": {**vars(args), "init_policy": args.policy}, "p_est": p_est},
                  open(os.path.join(out, "train_state.json"), "w"), indent=1)
        print(f"[grpo] saved {out}", flush=True)

    bar_dir = os.path.join(run_dir, "barrier")
    os.makedirs(bar_dir, exist_ok=True)

    def fbarrier(name):
        # file barrier: ranks wait here (cheap CPU poll) so NCCL collectives only start once all ranks are ready;
        # long waits inside NCCL trip the watchdog heartbeat (480 s) and SIGABRT the job
        open(os.path.join(bar_dir, f"{name}_r{rank}"), "w").close()
        while not all(os.path.exists(os.path.join(bar_dir, f"{name}_r{r}")) for r in range(world)):
            time.sleep(2)

    t_start = time.time()
    for update in range(1, args.max_updates + 1):
        # ================= rollouts (this rank's share of kept groups) =================
        model.backbone.eval()
        t0 = time.time()
        kept, n_groups, n_filtered = [], 0, 0
        cnt_dir = os.path.join(run_dir, "counts")
        os.makedirs(cnt_dir, exist_ok=True)

        def post_count():  # shared quota: ranks keep collecting until all ranks together hold enough kept groups
            with open(os.path.join(cnt_dir, f"u{update}_r{rank}.tmp"), "w") as f:
                f.write(str(len(kept)))
            os.replace(os.path.join(cnt_dir, f"u{update}_r{rank}.tmp"), os.path.join(cnt_dir, f"u{update}_r{rank}"))

        def global_kept():
            total = 0
            for r in range(world):
                try:
                    total += int(open(os.path.join(cnt_dir, f"u{update}_r{r}")).read() or 0)
                except (FileNotFoundError, ValueError):
                    pass
            return total

        post_count()
        task_stats = torch.zeros(len(tasks), 2, device=dev)  # successes, episodes (all groups, filtered too)
        live = {}  # slot index -> dict(task, eps=[Episode|None], rows=[[(req, idx)]])

        def launch(s):
            task = rng.choices(tasks, weights=[weight(t) for t in tasks])[0]
            var, seed = rng.randrange(10 ** 6), rng.randrange(2 * 10 ** 6, 10 ** 9)
            for sim in slots[s]:
                sim.send("reset", task, var, seed, False)
            eps = []
            for sim in slots[s]:
                try:
                    eps.append(Episode(task, var, seed, sim.recv(), caps[task]))
                except Exception as e:  # a failed reset drops the whole group
                    print(f"[grpo] rank {rank} reset failed {task}: {repr(e)[-200:]}", flush=True)
                    eps = None
            if eps is None:
                return False
            live[s] = {"task": task, "eps": eps, "rows": [[] for _ in eps]}
            return True

        for s in range(len(slots)):
            while not launch(s):
                pass
        while live:
            todo = [(s, j) for s, g in live.items() for j, ep in enumerate(g["eps"]) if not ep.done]
            reqs = [live[s]["eps"][j].request() for s, j in todo]
            with torch.no_grad():
                probs = torch.softmax(logits_of(reqs) / args.sample_temperature, -1).cpu().numpy()
            for (s, j), req, p in zip(todo, reqs, probs):
                idx = int(rng.choices(range(n_opt), weights=p.tolist())[0])
                live[s]["rows"][j].append((req, idx))
                slots[s][j].send("step", keys[idx])
            for s, j in todo:
                live[s]["eps"][j].apply(keys[live[s]["rows"][j][-1][1]], slots[s][j].recv())
            for s in [s for s, g in live.items() if all(ep.done for ep in g["eps"])]:
                g = live.pop(s)
                R = np.array([float(ep.success) for ep in g["eps"]])
                ti = tasks.index(g["task"])
                task_stats[ti, 0] += float(R.sum())
                task_stats[ti, 1] += len(R)
                n_groups += 1
                for ep in g["eps"]:
                    ep_log.write(json.dumps({"update": update, "task": ep.task, "variation": ep.variation,
                                             "seed": ep.seed, "success": ep.success, "rounds": ep.round,
                                             "invalid": ep.invalid}) + "\n")
                ep_log.flush()
                if R.std() < 1e-6:
                    n_filtered += 1  # DAPO filter: zero advantage, discard and replace
                else:
                    A = (R - R.mean()) / (R.std() + 1e-6)
                    kept.append([(req, idx, float(a)) for rows, a in zip(g["rows"], A) for req, idx in rows])
                    post_count()
                if global_kept() < args.groups_per_rank * world and not (args.hours and time.time() - t_start > args.hours * 3600):
                    while not launch(s):
                        pass
        t_roll = time.time() - t0

        # ================= update: REINFORCE, mean over all rounds of all ranks =================
        model.backbone.train()
        t1 = time.time()
        rows = [r for g in kept for r in g]
        if args.max_rows_per_rank and len(rows) > args.max_rows_per_rank:
            rows = rng.sample(rows, args.max_rows_per_rank)
        rng.shuffle(rows)
        n_all = torch.tensor([float(len(rows))], device=dev)
        fbarrier(f"u{update}_rolled")
        dist.all_reduce(n_all)
        loss_sum = 0.0
        for i in range(0, len(rows), args.train_batch):
            chunk = rows[i:i + args.train_batch]
            # same tempered distribution the rollouts sampled from: the update stays exactly on-policy
            logp = F.log_softmax(logits_of([r[0] for r in chunk]) / args.sample_temperature, -1)
            idx = torch.tensor([r[1] for r in chunk], device=dev)
            adv = torch.tensor([r[2] for r in chunk], device=dev)
            loss = -(adv * logp.gather(1, idx[:, None])[:, 0]).sum() / n_all.clamp(min=1.0)
            loss.backward()
            loss_sum += float(loss.detach())
        for p in trainable:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        grads = [p.grad for p in trainable]
        flat = torch._utils._flatten_dense_tensors(grads)
        fbarrier(f"u{update}_trained")
        dist.all_reduce(flat)  # sum: each rank's loss is already divided by the global row count
        for g, f in zip(grads, torch._utils._unflatten_dense_tensors(flat, grads)):
            g.copy_(f)
        gn = torch.nn.utils.clip_grad_norm_(trainable, args.clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        t_upd = time.time() - t1

        # ================= bookkeeping =================
        counts = torch.tensor([float(n_groups), float(n_filtered), float(len(kept)), loss_sum], device=dev)
        dist.all_reduce(counts)
        dist.all_reduce(task_stats)
        ts = task_stats.cpu().numpy()
        for ti, t in enumerate(tasks):
            if ts[ti, 1] > 0:
                p_est[t] = float((1 - args.ema) * p_est[t] + args.ema * ts[ti, 0] / ts[ti, 1])
        if rank == 0:
            rec = {"update": update, "groups": int(counts[0]), "filtered": int(counts[1]), "kept": int(counts[2]),
                   "rows": int(n_all), "loss": float(counts[3]), "grad_norm": float(gn),
                   "train_success": float(ts[:, 0].sum() / max(1.0, ts[:, 1].sum())),
                   "per_task": {t: f"{int(ts[i, 0])}/{int(ts[i, 1])}" for i, t in enumerate(tasks) if ts[i, 1] > 0},
                   "p_est": {t: round(v, 3) for t, v in p_est.items()},
                   "rollout_s": round(t_roll), "update_s": round(t_upd), "elapsed_h": round((time.time() - t_start) / 3600, 2)}
            print("[grpo] " + json.dumps(rec), flush=True)
            metrics.write(json.dumps(rec) + "\n")
            metrics.flush()
        save("latest", update)
        if update % args.save_every == 0:
            save(f"u{update:04d}", update)
        stop = torch.tensor([float(bool(args.hours and time.time() - t_start > args.hours * 3600))], device=dev)
        fbarrier(f"u{update}_saved")
        dist.all_reduce(stop)
        if stop.item() > 0:
            break
    for s in sims:
        try:
            s.proc.kill()
        except Exception:
            pass
    fbarrier("end")
    dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(os.environ.get("JEVBOT_ROOT", "."), "models/matilda-decision-v1"))
    ap.add_argument("--policy", required=True, help="BC/DAgger policy dir to start from")
    ap.add_argument("--tasks", default="", help="comma list; default all 18")
    ap.add_argument("--gpus", type=int, default=4)
    ap.add_argument("--sims-per-rank", type=int, default=16)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--groups-per-rank", type=int, default=4,
                    help="kept groups per update = this x gpus, a shared quota (fast ranks collect more)")
    ap.add_argument("--max-rounds", type=int, default=400)
    ap.add_argument("--rounds-json", default="", help="expert_summary.json: per-task cap = 1.5 x expert rounds + 10")
    ap.add_argument("--init-rates", default="", help="eval_summary.json of the start policy: initial p per task")
    ap.add_argument("--min-weight", type=float, default=0.03, help="task sampling weight floor (p(1-p) otherwise)")
    ap.add_argument("--ema", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=5e-6, help="LoRA")
    ap.add_argument("--readout-lr", type=float, default=5e-6)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--clip", type=float, default=1.0, help="gradient-norm clip")
    ap.add_argument("--sample-temperature", type=float, default=0.6,
                    help="PEAR uses 1.0 (~20 rounds/episode); ours are 40-200 rounds, where T=1 noise compounds")
    ap.add_argument("--infer-batch", type=int, default=16)
    ap.add_argument("--train-batch", type=int, default=8)
    ap.add_argument("--max-rows-per-rank", type=int, default=0, help="subsample rounds per update (0 = all)")
    ap.add_argument("--max-updates", type=int, default=100000)
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--hours", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-dir", default="runs/grpo_lora")
    ap.add_argument("--env-sh", default=os.environ.get("SIM_ENV_SH", "sim_env.sh"))
    args = ap.parse_args()
    os.makedirs(args.run_dir, exist_ok=True)
    import torch.multiprocessing as mp
    port = 29600 + random.randrange(300)
    mp.spawn(worker, args=(args.gpus, args, port), nprocs=args.gpus, join=True)


if __name__ == "__main__":
    main()
