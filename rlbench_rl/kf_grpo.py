"""PEAR-style GRPO for JevBot-KF (next-keyframe policy), from a kf_train.py policy.

Same recipe as grpo_lora.py (PEAR, arXiv 2611.18562), with one keyframe as one decision:
  - a group = 8 episodes from the same task, variation and seed (same initial state);
  - reward 1 if the simulator reports success, else 0; advantage A_i = (R_i - mean R) / (std R + eps);
  - DAPO filter: all-success / all-failure groups are discarded and replaced;
  - on-policy REINFORCE, no clipping, no KL, no entropy bonus; loss averaged over all keyframes in the batch.
The action is the 8-segment keyframe (kf_common); each segment is sampled from softmax(logits / T) and the
keyframe's log-probability is the sum over segments, with the same T in the loss.
Ranks share the kept-group quota through count files and meet at file barriers before every NCCL collective.
Output: run_dir/{latest,u0005,...}/ (adapter/, kf_head.safetensors, readout.safetensors, train_state.json,
init_rates.json).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from rlbench_rl.bc_train import LORA_RE  # noqa: E402


def worker(rank: int, world: int, args, port: int):
    os.environ.setdefault("TRITON_CACHE_DIR", f"/tmp/triton_cache_kfgrpo_{os.getpid()}_{rank}")
    from datetime import timedelta

    import numpy as np
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from safetensors.torch import save_file

    from rlbench_rl import kf_common as kf
    from rlbench_rl.collect import TASKS18
    from rlbench_rl.gpu_pool import _load, apply_policy
    from rlbench_rl.simpool import start_pool

    torch.cuda.set_device(rank)
    dev = f"cuda:{rank}"
    dist.init_process_group("nccl", rank=rank, world_size=world, init_method=f"tcp://127.0.0.1:{port}",
                            timeout=timedelta(hours=4))
    tasks = args.tasks.split(",") if args.tasks else list(TASKS18)
    run_dir = args.run_dir

    model = None
    for r in range(world):
        if r == rank:
            t0 = time.time()
            _, model = _load(args.ckpt, rank)
            apply_policy(model, args.policy)  # merged KF LoRA chain + its kf_head
            print(f"[kfgrpo] rank {rank} model loaded in {time.time() - t0:.0f}s", flush=True)
        dist.barrier()
    head = model.kf_head  # flat nn.Linear or kf_heads.JointPosHead
    from rlbench_rl.kf_heads import JointPosHead, policy_logp, policy_sample
    head_kind = "joint" if isinstance(head, JointPosHead) else "flat"
    gen = torch.Generator(device=dev)
    gen.manual_seed(args.seed * 1000 + rank)
    from peft import LoraConfig, get_peft_model
    bb = model.backbone
    bb.config.use_cache = False
    bb.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.backbone = get_peft_model(bb, LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0,
                                                   target_modules=LORA_RE))
    lora_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = list(head.parameters())
    opt = torch.optim.AdamW([{"params": lora_params, "lr": args.lr}, {"params": head_params, "lr": args.head_lr}],
                            weight_decay=0.0, betas=(0.9, 0.99))
    trainable = lora_params + head_params

    sim_dir = os.path.join(run_dir, f"sims_rank{rank}")
    os.makedirs(sim_dir, exist_ok=True)
    sims = start_pool(args.sims_per_rank, sim_dir, args.env_sh)
    slots = [sims[i:i + args.group_size] for i in range(0, len(sims) - args.group_size + 1, args.group_size)]
    p_est = {t: 0.0 for t in tasks}
    if args.init_rates:
        for t, v in json.load(open(args.init_rates))["tasks"].items():
            if t in p_est:
                p_est[t] = float(v["rate"])
    rng = random.Random(args.seed * 1000 + rank)

    def weight(t):
        p = p_est[t]
        return max(args.min_weight, p * (1 - p))

    def hidden_of(reqs, grad=False):
        out = []
        bs = args.train_batch if grad else args.infer_batch
        for i in range(0, len(reqs), bs):
            chunk = reqs[i:i + bs]
            batch = model.prepare([{"state": q["state"], "question": q["question"], "images": q["images"]}
                                   for q in chunk])
            out.append(model.backbone(**batch.inputs, use_cache=False).last_hidden_state[:, -1].float())
        return torch.cat(out)

    def save(tag, update):
        if rank != 0:
            return
        out = os.path.join(run_dir, tag)
        os.makedirs(out, exist_ok=True)
        model.backbone.save_pretrained(os.path.join(out, "adapter"))
        save_file({k: v.detach().float().cpu().contiguous() for k, v in head.state_dict().items()},
                  os.path.join(out, "kf_head.safetensors"))
        save_file({"weight": model.readout.weight.detach().float().cpu().contiguous()},
                  os.path.join(out, "readout.safetensors"))
        json.dump({"update": update, "args": {**vars(args), "init_policy": args.policy}, "p_est": p_est,
                   "kf_bins": [kf.NPOS, kf.NROT], "kf_head": head_kind}, open(os.path.join(out, "train_state.json"), "w"),
                  indent=1)
        # task success estimates of this snapshot, in the layout --init-rates reads (to continue RL from it)
        json.dump({"tasks": {t: {"rate": p} for t, p in p_est.items()}}, open(os.path.join(out, "init_rates.json"), "w"))
        print(f"[kfgrpo] saved {out}", flush=True)

    bar_dir = os.path.join(run_dir, "barrier")
    cnt_dir = os.path.join(run_dir, "counts")
    os.makedirs(bar_dir, exist_ok=True)
    os.makedirs(cnt_dir, exist_ok=True)

    def fbarrier(name):  # CPU-side wait so NCCL collectives start only when every rank is ready
        open(os.path.join(bar_dir, f"{name}_r{rank}"), "w").close()
        while not all(os.path.exists(os.path.join(bar_dir, f"{name}_r{r}")) for r in range(world)):
            time.sleep(2)

    ep_log = open(os.path.join(run_dir, f"episodes_rank{rank}.jsonl"), "a")
    metrics = open(os.path.join(run_dir, "metrics.jsonl"), "a") if rank == 0 else None
    t_start = time.time()
    for update in range(1, args.max_updates + 1):
        model.backbone.eval()
        t0 = time.time()
        kept, n_groups, n_filtered = [], 0, 0

        def post_count():
            tmp = os.path.join(cnt_dir, f"u{update}_r{rank}.tmp")
            with open(tmp, "w") as f:
                f.write(str(len(kept)))
            os.replace(tmp, os.path.join(cnt_dir, f"u{update}_r{rank}"))

        def global_kept():
            total = 0
            for r in range(world):
                try:
                    total += int(open(os.path.join(cnt_dir, f"u{update}_r{r}")).read() or 0)
                except (FileNotFoundError, ValueError):
                    pass
            return total

        def out_of_time():
            return bool(args.hours and time.time() - t_start > args.hours * 3600)

        post_count()
        task_stats = torch.zeros(len(tasks), 2, device=dev)
        live = {}

        def launch(s):
            task = rng.choices(tasks, weights=[weight(t) for t in tasks])[0]
            var, seed = rng.randrange(10 ** 6), rng.randrange(2 * 10 ** 6, 10 ** 9)
            for sim in slots[s]:
                sim.send("reset_kf", task, var, seed, False)
            eps, ok = [], True
            for sim in slots[s]:
                try:
                    r = sim.recv()
                    eps.append({"instr": r["instruction"], "reply": r, "k": 0, "hist": [], "rows": [], "done": False,
                                "success": False})
                except Exception as e:
                    print(f"[kfgrpo] rank {rank} reset failed {task}: {repr(e)[-200:]}", flush=True)
                    ok = False
            if not ok:
                return False
            live[s] = {"task": task, "var": var, "seed": seed, "eps": eps}
            return True

        for s in range(len(slots)):
            while not launch(s):
                pass
        while live:
            todo = [(s, j) for s, g in live.items() for j, ep in enumerate(g["eps"]) if not ep["done"]]
            reqs = [kf.request(live[s]["eps"][j]["instr"], live[s]["eps"][j]["reply"], live[s]["eps"][j]["k"],
                               live[s]["eps"][j]["hist"]) for s, j in todo]
            with torch.no_grad():
                cls_t, lp_t = policy_sample(head, hidden_of(reqs), args.sample_temperature, args.topk, gen)
            for (s, j), req, cls, lp in zip(todo, reqs, cls_t.tolist(), lp_t.tolist()):
                cls = [int(c) for c in cls]
                ep = live[s]["eps"][j]
                ep["rows"].append((req, cls, lp))
                pose, open_, ignore = kf.decode(cls)
                slots[s][j].send("step_kf", [float(v) for v in pose], float(open_), bool(ignore))
            for s, j in todo:
                ep = live[s]["eps"][j]
                try:
                    r = slots[s][j].recv()
                except Exception as e:
                    print(f"[kfgrpo] rank {rank} step failed: {repr(e)[-200:]}", flush=True)
                    ep["done"] = True
                    continue
                ep["reply"], ep["k"] = r, ep["k"] + 1
                ep["hist"].append(ep["rows"][-1][1])
                env = r["env"]
                if env["success"]:
                    ep["success"] = True
                if env["success"] or env["terminate"] or ep["k"] >= args.max_keyframes:
                    ep["done"] = True
            for s in [s for s, g in live.items() if all(ep["done"] for ep in g["eps"])]:
                g = live.pop(s)
                R = np.array([float(ep["success"]) for ep in g["eps"]])
                ti = tasks.index(g["task"])
                task_stats[ti, 0] += float(R.sum())
                task_stats[ti, 1] += len(R)
                n_groups += 1
                for ep in g["eps"]:
                    ep_log.write(json.dumps({"update": update, "task": g["task"], "variation": g["var"],
                                             "seed": g["seed"], "success": ep["success"], "keyframes": ep["k"]}) + "\n")
                ep_log.flush()
                if R.std() < 1e-6:
                    n_filtered += 1
                else:
                    A = (R - R.mean()) / (R.std() + 1e-6)
                    kept.append([(req, cls, float(a), lp) for ep, a in zip(g["eps"], A) for req, cls, lp in ep["rows"]])
                    post_count()
                if global_kept() < args.groups_per_rank * world and not out_of_time():
                    while not launch(s):
                        pass
        t_roll = time.time() - t0

        model.backbone.train()
        t1 = time.time()
        rows = [r for g in kept for r in g]
        n_all = torch.tensor([float(len(rows))], device=dev)
        fbarrier(f"u{update}_rolled")
        dist.all_reduce(n_all)
        # PEAR (default): one epoch, one minibatch -> ratio = 1, plain on-policy REINFORCE.
        # DAPO-style: --ppo-epochs / --minibatches reuse the batch with the clipped ratio
        # min(r A, clip(r, 1 - eps_low, 1 + eps_high) A), eps_high > eps_low ("clip-higher"), token(keyframe)-mean.
        loss_sum, gns, clipped, n_tok = 0.0, [], 0, 0
        n_mb = max(1, args.minibatches)
        for ep_i in range(max(1, args.ppo_epochs)):
            rng.shuffle(rows)
            for mb in range(n_mb):
                part = rows[mb::n_mb]
                for i in range(0, len(part), args.train_batch):
                    chunk = part[i:i + args.train_batch]
                    h = hidden_of([r[0] for r in chunk], grad=True)
                    cls = torch.tensor([r[1] for r in chunk], device=dev)
                    adv = torch.tensor([r[2] for r in chunk], device=dev)
                    old = torch.tensor([r[3] for r in chunk], device=dev)
                    ratio = torch.exp(policy_logp(head, h, cls, args.sample_temperature, args.topk) - old)
                    obj = torch.minimum(ratio * adv, ratio.clamp(1 - args.eps_low, 1 + args.eps_high) * adv)
                    loss = -obj.sum() / (n_all.clamp(min=1.0) / n_mb)
                    loss.backward()
                    loss_sum += float(loss.detach()) / (n_mb * max(1, args.ppo_epochs))
                    with torch.no_grad():
                        clipped += int(((ratio < 1 - args.eps_low) | (ratio > 1 + args.eps_high)).sum())
                        n_tok += len(chunk)
                for p in trainable:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                grads = [p.grad for p in trainable]
                flat = torch._utils._flatten_dense_tensors(grads)
                fbarrier(f"u{update}_e{ep_i}_m{mb}")
                dist.all_reduce(flat)
                for g, f in zip(grads, torch._utils._unflatten_dense_tensors(flat, grads)):
                    g.copy_(f)
                gns.append(float(torch.nn.utils.clip_grad_norm_(trainable, args.clip)))
                opt.step()
                opt.zero_grad(set_to_none=True)
        gn = sum(gns) / len(gns)
        clip_frac = clipped / max(1, n_tok)
        t_upd = time.time() - t1

        counts = torch.tensor([float(n_groups), float(n_filtered), float(len(kept)), loss_sum], device=dev)
        dist.all_reduce(counts)
        dist.all_reduce(task_stats)
        ts = task_stats.cpu().numpy()
        for ti, t in enumerate(tasks):
            if ts[ti, 1] > 0:
                p_est[t] = float((1 - args.ema) * p_est[t] + args.ema * ts[ti, 0] / ts[ti, 1])
        if rank == 0:
            rec = {"update": update, "groups": int(counts[0]), "filtered": int(counts[1]), "kept": int(counts[2]),
                   "rows": int(n_all), "loss": float(counts[3]), "grad_norm": float(gn), "clip_frac_rank0": clip_frac,
                   "train_success": float(ts[:, 0].sum() / max(1.0, ts[:, 1].sum())),
                   "per_task": {t: f"{int(ts[i, 0])}/{int(ts[i, 1])}" for i, t in enumerate(tasks) if ts[i, 1] > 0},
                   "rollout_s": round(t_roll), "update_s": round(t_upd),
                   "elapsed_h": round((time.time() - t_start) / 3600, 2)}
            print("[kfgrpo] " + json.dumps(rec), flush=True)
            metrics.write(json.dumps(rec) + "\n")
            metrics.flush()
            if args.curves_every and update % args.curves_every == 0:  # reward curves -> run_dir/curves (background)
                cmd = [sys.executable, os.path.join(HERE, "reward_curve.py"), run_dir]
                if args.init_rates:
                    cmd += ["--base-eval", args.init_rates]
                subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        save("latest", update)
        if update % args.save_every == 0:
            save(f"u{update:04d}", update)
        stop = torch.tensor([float(out_of_time())], device=dev)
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
    ap.add_argument("--policy", required=True, help="kf_train.py policy dir to start from")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--gpus", type=int, default=4)
    ap.add_argument("--sims-per-rank", type=int, default=16)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--groups-per-rank", type=int, default=4, help="kept groups per update = this x gpus (shared)")
    ap.add_argument("--max-keyframes", type=int, default=25)
    ap.add_argument("--init-rates", default="", help="eval_summary.json of the start policy")
    ap.add_argument("--min-weight", type=float, default=0.03)
    ap.add_argument("--ema", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--head-lr", type=float, default=5e-6)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--sample-temperature", type=float, default=0.5,
                    help="label smoothing leaves a flat tail over 200 bins; T<1 keeps samples near the mode")
    ap.add_argument("--topk", type=int, default=0, help="sample each segment among its top-k logits (0 = all)")
    ap.add_argument("--ppo-epochs", type=int, default=1, help="passes over each rollout batch (1 = PEAR)")
    ap.add_argument("--minibatches", type=int, default=1, help="optimizer steps per pass (1 = PEAR)")
    ap.add_argument("--eps-low", type=float, default=0.2, help="ratio clip below (DAPO)")
    ap.add_argument("--eps-high", type=float, default=0.28, help="ratio clip above, clip-higher (DAPO)")
    ap.add_argument("--infer-batch", type=int, default=16)
    ap.add_argument("--train-batch", type=int, default=4)
    ap.add_argument("--max-updates", type=int, default=100000)
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--curves-every", type=int, default=5, help="refresh run_dir/curves every N updates (0 = off)")
    ap.add_argument("--hours", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-dir", default="runs/kf_grpo")
    ap.add_argument("--env-sh", default=os.environ.get("SIM_ENV_SH", "sim_env.sh"))
    args = ap.parse_args()
    os.makedirs(args.run_dir, exist_ok=True)
    import torch.multiprocessing as mp
    port = 29600 + random.randrange(300)
    mp.spawn(worker, args=(args.gpus, args, port), nprocs=args.gpus, join=True)


if __name__ == "__main__":
    main()
