"""JevBot-KF behaviour cloning: LoRA on the backbone + a keyframe head on its last hidden state.

Data: rows.jsonl from kf_collect.py --save: {"state", "images": [...], "kf": [8 class indices], "task", "seed", "t"}.
Loss: sum over the 8 segments (x, y, z, rx, ry, rz, open, ignore) of cross-entropy.
Output (policy dir): adapter/ (peft LoRA), kf_head.safetensors, readout.safetensors (unchanged, so
gpu_pool.apply_policy can chain policies), train_state.json.
Same process layout as bc_train.py: one process per GPU, flat all-reduce of the trainable gradients.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from rlbench_rl.bc_train import LORA_RE, load_rows, split_rows  # noqa: E402


def worker(rank: int, world: int, args, port: int):
    os.environ.setdefault("TRITON_CACHE_DIR", f"/tmp/triton_cache_kf_{os.getpid()}_{rank}")
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from safetensors.torch import save_file
    from rlbench_rl import kf_common as kf
    from rlbench_rl.gpu_pool import _load, apply_policy

    dev = f"cuda:{rank}"
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world, init_method=f"tcp://127.0.0.1:{port}")
    model = None
    for r in range(world):
        if r == rank:
            t0 = time.time()
            _, model = _load(args.ckpt, rank)
            if args.init_policy:
                apply_policy(model, args.init_policy)
            print(f"[kf] rank {rank} model loaded in {time.time() - t0:.0f}s", flush=True)
        dist.barrier()

    from peft import LoraConfig, get_peft_model
    bb = model.backbone
    bb.config.use_cache = False
    bb.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.backbone = get_peft_model(bb, LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0,
                                                   target_modules=LORA_RE))
    model.backbone.train()
    hidden = model.readout.weight.shape[1]
    from rlbench_rl.kf_heads import JointPosHead, init_rest_from_flat
    prev = getattr(model, "kf_head", None)
    joint = args.head == "joint"
    if joint:
        if isinstance(prev, JointPosHead):
            head = prev
        else:
            torch.manual_seed(0)
            head = JointPosHead(hidden, args.cells).to(dev, torch.float32)
            if prev is not None:  # keep the trained rotation / open / ignore rows of the flat head
                init_rest_from_flat(head, {"weight": prev.weight.detach().cpu(), "bias": prev.bias.detach().cpu()})
    else:
        head = prev
        if head is None or isinstance(head, JointPosHead):
            torch.manual_seed(0)
            head = torch.nn.Linear(hidden, kf.N_OUT).to(dev, torch.float32)
            torch.nn.init.normal_(head.weight, std=0.01)
            torch.nn.init.zeros_(head.bias)
    head.train()
    lora_params = [p for p in model.backbone.parameters() if p.requires_grad]
    groups = [{"params": lora_params, "lr": args.lr}, {"params": list(head.parameters()), "lr": args.head_lr}]
    opt = torch.optim.AdamW(groups, weight_decay=0.0, betas=(0.9, 0.99))
    trainable = [p for g in groups for p in g["params"]]

    rows = load_rows(args.data.split(","))
    for r in rows:  # re-encode under the current binning when the raw keyframe is stored
        if "pose" in r:
            r["kf"] = kf.encode(r["pose"], r["open"], r["ignore"])
    train, val = split_rows(rows, args.val_frac, 0)
    if rank == 0:
        print(f"[kf] rows train {len(train)} val {len(val)}; LoRA {sum(p.numel() for p in lora_params) / 1e6:.1f}M",
              flush=True)
    per_step = args.batch * world * args.accum
    steps_per_epoch = max(1, len(train) // per_step)
    total = int(steps_per_epoch * args.epochs)
    warm = max(1, int(0.03 * total))

    def lr_scale(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm)))) * 0.9 + 0.1

    def forward(items):
        batch = model.prepare([{"state": r["state"], "question": kf.QUESTION, "images": r["images"]} for r in items])
        return model.backbone(**batch.inputs, use_cache=False).last_hidden_state[:, -1].float()

    def losses(h, target):
        if joint:
            return head.loss(h, target, args.label_smoothing)
        segs = kf.split_logits(head(h))
        per = [F.cross_entropy(s, target[:, i], label_smoothing=args.label_smoothing if i < 6 else 0.0)
               for i, s in enumerate(segs)]
        pred = torch.stack([s.argmax(-1) for s in segs], 1)
        return sum(per), pred

    def stats_of(pred, target):
        """[rows, pos within 1 bin on all 3 axes, rot within 1 bin on all 3 axes (circular), open ok, all 8 exact]"""
        dpos = (pred[:, :3] - target[:, :3]).abs()
        drot = (pred[:, 3:6] - target[:, 3:6]).abs()
        drot = torch.minimum(drot, kf.NROT - drot)
        return torch.tensor([len(pred), float((dpos <= 1).all(1).sum()), float((drot <= 1).all(1).sum()),
                             float((pred[:, 6] == target[:, 6]).sum()), float((pred == target).all(1).sum())],
                            device=dev)

    def evaluate():
        model.backbone.eval()
        acc = torch.zeros(5, device=dev)
        with torch.no_grad():
            mine = val[rank::world]
            for i in range(0, len(mine), args.batch):
                items = mine[i:i + args.batch]
                target = torch.tensor([r["kf"] for r in items], device=dev)
                _, pred = losses(forward(items), target)
                acc += stats_of(pred, target)
        dist.all_reduce(acc)
        model.backbone.train()
        n = max(1.0, float(acc[0]))
        return {"pos1": float(acc[1]) / n, "rot1": float(acc[2]) / n, "open": float(acc[3]) / n, "exact": float(acc[4]) / n}

    def save(tag):
        if rank != 0:
            return
        out = os.path.join(args.out, tag)
        os.makedirs(out, exist_ok=True)
        model.backbone.save_pretrained(os.path.join(out, "adapter"))
        save_file({k: v.detach().float().cpu().contiguous() for k, v in head.state_dict().items()},
                  os.path.join(out, "kf_head.safetensors"))
        save_file({"weight": model.readout.weight.detach().float().cpu().contiguous()},
                  os.path.join(out, "readout.safetensors"))
        json.dump({"step": step, "args": vars(args), "kf_bins": [kf.NPOS, kf.NROT], "kf_head": args.head},
                  open(os.path.join(out, "train_state.json"), "w"), indent=1)
        print(f"[kf] saved {out}", flush=True)

    metrics = open(os.path.join(args.out, "kf_metrics.jsonl"), "a") if rank == 0 else None
    step, t0, train_time, train_rows = 0, time.time(), 0.0, 0
    rng = random.Random(100)
    for epoch in range(math.ceil(args.epochs)):
        order = list(range(len(train)))
        rng.shuffle(order)
        mine = order[rank::world]
        for s in range(steps_per_epoch):
            if step >= total:
                break
            for g, base in zip(opt.param_groups, [args.lr, args.head_lr]):
                g["lr"] = base * lr_scale(step)
            t_step = time.time()
            st = torch.zeros(5, device=dev)
            loss_sum = 0.0
            for a in range(args.accum):
                idx = mine[(s * args.accum + a) * args.batch:(s * args.accum + a + 1) * args.batch]
                if not idx:
                    continue
                items = [train[i] for i in idx]
                target = torch.tensor([r["kf"] for r in items], device=dev)
                loss, pred = losses(forward(items), target)
                (loss / args.accum).backward()
                loss_sum += float(loss.detach()) * len(items)
                st += stats_of(pred.detach(), target)
            for p in trainable:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
            grads = [p.grad for p in trainable]
            flat = torch._utils._flatten_dense_tensors(grads)
            dist.all_reduce(flat)
            flat /= world
            for g, f in zip(grads, torch._utils._unflatten_dense_tensors(flat, grads)):
                g.copy_(f)
            gn = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            st = torch.cat([st, torch.tensor([loss_sum], device=dev)])
            dist.all_reduce(st)
            step += 1
            train_time += time.time() - t_step
            train_rows += int(st[0])
            if rank == 0 and (step % 10 == 0 or step == 1):
                n = max(1.0, float(st[0]))
                rec = {"step": step, "epoch": epoch, "loss": float(st[5]) / n, "pos1": float(st[1]) / n,
                       "rot1": float(st[2]) / n, "open": float(st[3]) / n, "exact": float(st[4]) / n,
                       "grad_norm": float(gn), "lr": opt.param_groups[0]["lr"], "elapsed": round(time.time() - t0),
                       "rows_per_s": round(train_rows / max(1e-6, train_time), 2)}
                print("[kf] " + json.dumps(rec), flush=True)
                metrics.write(json.dumps(rec) + "\n")
                metrics.flush()
        if val:
            v = evaluate()
            if rank == 0:
                print(f"[kf] epoch {epoch} val {json.dumps(v)}", flush=True)
                metrics.write(json.dumps({"step": step, "epoch": epoch, "val": v}) + "\n")
        save("latest")
    save("final")
    dist.barrier()
    dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(os.environ.get("JEVBOT_ROOT", "."), "models/matilda-decision-v1"))
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="runs/kf")
    ap.add_argument("--init-policy", default="")
    ap.add_argument("--gpus", type=int, default=4)
    ap.add_argument("--epochs", type=float, default=4.0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--val-frac", type=float, default=0.03)
    ap.add_argument("--head", choices=["flat", "joint"], default="flat",
                    help="joint: coarse-to-fine joint position head (kf_heads.JointPosHead)")
    ap.add_argument("--cells", type=int, default=20, help="joint head: cells per axis (NPOS must be divisible)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import torch.multiprocessing as mp
    port = 29500 + random.Random(os.getpid()).randrange(1000)
    mp.spawn(worker, args=(args.gpus, args, port), nprocs=args.gpus, join=True)


if __name__ == "__main__":
    main()
