"""Behaviour cloning of the scripted expert: LoRA on the backbone + the decision readout.

Data: rows.jsonl files written by collect.py --save (and evaluate.py --dagger), one decision per line:
    {"state": ..., "images": [front.png, wrist.png], "answer": <option key>, "task", "seed", "t"}
Loss: cross-entropy over the protocol options on logits / checkpoint temperature (what inference samples).

One process per GPU (the fla Triton autotuner is not thread-safe), data parallel with an all-reduce of the
trainable gradients. Models load one GPU at a time (the 52 GB checkpoint would otherwise flood page cache).
Output (policy dir): adapter/ (peft LoRA), readout.safetensors, train_state.json; gpu_pool.apply_policy loads it.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

LORA_RE = (r"^(?!.*visual).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|"
           r"in_proj_qkvz|in_proj_ba|in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)$")


def load_rows(dirs: list[str]) -> list[dict]:
    rows = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "**", "rows.jsonl"), recursive=True)):
            with open(f) as fh:
                rows.extend(json.loads(line) for line in fh if line.strip())
    return rows


def split_rows(rows, val_frac, seed):
    eps = sorted({(r["task"], r["seed"]) for r in rows})
    random.Random(seed).shuffle(eps)
    val_eps = set(eps[:max(1, int(len(eps) * val_frac))])
    train = [r for r in rows if (r["task"], r["seed"]) not in val_eps]
    val = [r for r in rows if (r["task"], r["seed"]) in val_eps]
    return train, val


def worker(rank: int, world: int, args, port: int):
    os.environ.setdefault("TRITON_CACHE_DIR", f"/tmp/triton_cache_bc_{os.getpid()}_{rank}")
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from safetensors.torch import save_file
    from robot_use import protocol
    from rlbench_rl.gpu_pool import _load, apply_policy

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world, init_method=f"tcp://127.0.0.1:{port}")
    keys = list(protocol.CODEBOOK)
    n_opt = len(keys)
    question = protocol.question()

    model = None
    for r in range(world):  # one checkpoint load at a time
        if r == rank:
            t0 = time.time()
            _, model = _load(args.ckpt, rank)
            if args.init_policy:
                apply_policy(model, args.init_policy)  # e.g. continue from an earlier BC round (merged)
            print(f"[bc] rank {rank} model loaded in {time.time() - t0:.0f}s", flush=True)
        dist.barrier()
    T = model.temperature

    from peft import LoraConfig, get_peft_model
    bb = model.backbone
    bb.config.use_cache = False
    if not args.no_grad_ckpt:
        bb.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0, target_modules=LORA_RE)
    model.backbone = get_peft_model(bb, cfg)
    model.backbone.train()
    model.readout.weight.requires_grad_(True)
    lora_params = [p for n, p in model.backbone.named_parameters() if p.requires_grad]
    n_lora = sum(p.numel() for p in lora_params)
    if rank == 0:
        print(f"[bc] LoRA params {n_lora / 1e6:.1f}M in {sum(1 for _ in lora_params)} tensors; T={T}", flush=True)
    groups = [{"params": [model.readout.weight], "lr": args.readout_lr}]
    if n_lora:
        groups.insert(0, {"params": lora_params, "lr": args.lr})
    opt = torch.optim.AdamW(groups, weight_decay=0.0, betas=(0.9, 0.99))
    trainable = [p for g in groups for p in g["params"]]

    rows = load_rows(args.data.split(","))
    train, val = split_rows(rows, args.val_frac, 0)
    if args.max_rows and len(train) > args.max_rows:
        train = random.Random(1).sample(train, args.max_rows)
    if rank == 0:
        print(f"[bc] rows train {len(train)} val {len(val)}", flush=True)
    per_step = args.batch * world * args.accum
    steps_per_epoch = max(1, len(train) // per_step)
    total = int(steps_per_epoch * args.epochs)
    warm = max(1, int(0.03 * total))

    def lr_scale(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm)))) * 0.9 + 0.1

    def batch_rows(items):
        return [{"state": r["state"], "question": question, "images": r["images"]} for r in items]

    def evaluate():
        model.backbone.eval()
        mine = val[rank::world]
        correct = torch.zeros(2, device=f"cuda:{rank}")
        with torch.no_grad():
            for i in range(0, len(mine), args.batch):
                items = mine[i:i + args.batch]
                logits = model(model.prepare(batch_rows(items)))[:, :n_opt]
                pred = logits.argmax(-1).cpu().tolist()
                correct[0] += sum(int(keys[p] == r["answer"]) for p, r in zip(pred, items))
                correct[1] += len(items)
        dist.all_reduce(correct)
        model.backbone.train()
        return float(correct[0] / max(1, correct[1]))

    def save(tag):
        if rank != 0:
            return
        out = os.path.join(args.out, tag)
        os.makedirs(out, exist_ok=True)
        model.backbone.save_pretrained(os.path.join(out, "adapter"))
        save_file({"weight": model.readout.weight.detach().float().cpu().contiguous()},
                  os.path.join(out, "readout.safetensors"))
        json.dump({"step": step, "args": vars(args)}, open(os.path.join(out, "train_state.json"), "w"), indent=1)
        print(f"[bc] saved {out}", flush=True)

    metrics = open(os.path.join(args.out, "bc_metrics.jsonl"), "a") if rank == 0 else None
    step, t0 = 0, time.time()
    train_time, train_rows = 0.0, 0
    rng = random.Random(100)
    if rank == 0 and val:
        print(f"[bc] val acc before training {evaluate():.3f}", flush=True)
    else:
        if val:
            evaluate()
    for epoch in range(math.ceil(args.epochs)):
        order = list(range(len(train)))
        rng.shuffle(order)
        mine = order[rank::world]
        for s in range(steps_per_epoch):
            if step >= total:
                break
            for g, base in zip(opt.param_groups, [args.lr, args.readout_lr] if n_lora else [args.readout_lr]):
                g["lr"] = base * lr_scale(step)
            loss_sum, acc_sum, n = 0.0, 0.0, 0
            t_step = time.time()
            for a in range(args.accum):
                idx = mine[(s * args.accum + a) * args.batch:(s * args.accum + a + 1) * args.batch]
                if not idx:
                    continue
                items = [train[i] for i in idx]
                target = torch.tensor([keys.index(r["answer"]) for r in items], device=f"cuda:{rank}")
                logits = model(model.prepare(batch_rows(items)))[:, :n_opt] / T
                loss = F.cross_entropy(logits, target, label_smoothing=args.label_smoothing)
                (loss / args.accum).backward()
                loss_sum += float(loss) * len(items)
                acc_sum += float((logits.argmax(-1) == target).sum())
                n += len(items)
            for p in trainable:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
            grads = [p.grad for p in trainable]
            flat = torch._utils._flatten_dense_tensors(grads)  # one all-reduce instead of ~1000
            dist.all_reduce(flat)
            flat /= world
            for g, f in zip(grads, torch._utils._unflatten_dense_tensors(flat, grads)):
                g.copy_(f)
            gn = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            stat = torch.tensor([loss_sum, acc_sum, n], device=f"cuda:{rank}")
            dist.all_reduce(stat)
            step += 1
            train_time += time.time() - t_step
            train_rows += int(stat[2])
            if rank == 0 and (step % 10 == 0 or step == 1):
                rec = {"step": step, "epoch": epoch, "loss": float(stat[0] / stat[2]), "acc": float(stat[1] / stat[2]),
                       "grad_norm": float(gn), "lr": opt.param_groups[0]["lr"], "elapsed": round(time.time() - t0),
                       "rows_per_s": round(train_rows / max(1e-6, train_time), 2)}
                print("[bc] " + json.dumps(rec), flush=True)
                metrics.write(json.dumps(rec) + "\n")
                metrics.flush()
            if step % args.eval_every == 0 and val:
                acc = evaluate()
                if rank == 0:
                    print(f"[bc] step {step} val acc {acc:.3f}", flush=True)
                    metrics.write(json.dumps({"step": step, "val_acc": acc}) + "\n")
                save("latest")
            if args.hours and time.time() - t0 > args.hours * 3600:
                break
    if val:
        acc = evaluate()
        if rank == 0:
            print(f"[bc] final val acc {acc:.3f}", flush=True)
    save("final")
    dist.barrier()
    dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(os.environ.get("JEVBOT_ROOT", "."), "models/matilda-decision-v1"))
    ap.add_argument("--data", required=True, help="comma-separated dirs holding */*/rows.jsonl")
    ap.add_argument("--out", default="runs/bc")
    ap.add_argument("--init-policy", default="")
    ap.add_argument("--gpus", type=int, default=4)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch", type=int, default=8, help="per GPU per micro-step")
    ap.add_argument("--no-grad-ckpt", action="store_true", help="faster, needs more memory (use a smaller --batch)")
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4, help="LoRA")
    ap.add_argument("--readout-lr", type=float, default=3e-4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--hours", type=float, default=0.0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import torch.multiprocessing as mp
    port = 29500 + random.Random(os.getpid()).randrange(1000)
    mp.spawn(worker, args=(args.gpus, args, port), nprocs=args.gpus, join=True)


if __name__ == "__main__":
    main()
