#!/usr/bin/env python3
"""状态空间可微世界模型（Model-Based RL 的 P1 可行性验证件）。

学 f(s_t, a_t) -> s_{t+1}，s 是 env_libero.world_state() 的 13 维低维动力学状态：
    [eef_pos(3), eef_rotvec(3), gripper_open(1), obj_pos(3), goal_pos(3)]

为什么只在状态空间、不进像素：
  - 像素级世界模型在接触密集场景里误差极大、训练成本高；
  - 世界模型只需要回答"这个动作会让 eef/物体怎么动"，感知仍由策略（VLM）负责。

模型结构：残差 MLP（预测 Δs，而不是 s'），集成 N 个成员给出不确定性。
  s' = s + f_i(s, a)

训练目标：对每个成员做 MSE(Δs_pred, Δs_true)，按 world_state 的 mask 加权
（缺失字段不参与损失，避免学假信号）。

P1 的判据（见 HANDOFF_TRAINING_v5_MBRL.md）：
  32 步想象 rollout 的累积误差：eef < 3cm、物体 < 5cm，且不发散。
本文件自带 --eval-rollout 直接算这个数。

用法：
  # 训练
  python rl/world_model.py train --data transitions.npz --out wm.pt --epochs 50
  # 评估单步 + 32/64 步 rollout 误差
  python rl/world_model.py eval  --data transitions.npz --ckpt wm.pt --horizons 1 32 64

⚠️ 未在真实 LIBERO 数据上训练过（本地无环境）。代码本身可独立测试。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

STATE_DIM = 13
ACTION_DIM = 7          # 6 轴（动作单位）+ 1 夹爪（-1/0/+1）
MASK_DIM = 13


class ResidualEnsemble(nn.Module):
    """N 个独立的残差 MLP：s' = s + f_i(s, a)。"""

    def __init__(self, state_dim=STATE_DIM, action_dim=ACTION_DIM,
                 hidden=256, layers=3, n_models=5):
        super().__init__()
        self.n_models = n_models
        self.state_dim = state_dim
        self.action_dim = action_dim
        nets = []
        for _ in range(n_models):
            seq = [nn.Linear(state_dim + action_dim, hidden), nn.SiLU()]
            for _ in range(layers - 1):
                seq += [nn.Linear(hidden, hidden), nn.SiLU()]
            seq += [nn.Linear(hidden, state_dim)]
            nets.append(nn.Sequential(*seq))
        self.nets = nn.ModuleList(nets)

    def forward(self, s, a):
        """s:[B,S] a:[B,A] -> delta:[B,N,S]"""
        x = torch.cat([s, a], dim=-1)
        return torch.stack([net(x) for net in self.nets], dim=1)

    def step(self, s, a, member: int | None = None, requires_grad: bool = False):
        """推进一步。s:[B,S] a:[B,A] -> [B,S]

        requires_grad=True 时**不**进 no_grad —— MBRL 的 BPTT 必须靠它把梯度
        从 reward 传回动作（进而传回策略头）。默认 False（推理/评估更省）。
        注意：模型参数本身可以冻结，冻结不影响计算图穿过它。
        """
        if requires_grad:
            d = self.forward(s, a)
            d = d.mean(dim=1) if member is None else d[:, member]
            return s + d
        with torch.no_grad():
            d = self.forward(s, a)
            if member is None:
                d = d.mean(dim=1)
            else:
                d = d[:, member]
            return s + d


def normalize_action(a_idx: np.ndarray, reps: np.ndarray, horizon: int) -> np.ndarray:
    """离散动作下标 -> 世界模型的连续动作。

    a_idx: [N, 7]，前 6 个是 bin 下标（0..n_bins-1），最后 1 个是 0/1/2（开/合/保持）。
    reps: [6, n_bins]，每个 bin 的代表值（OSC_POSE 动作单位）。
    返回 [N, 7]：前 6 列 = reps[d][bin]/horizon，最后一列 = -1/0/+1。
    """
    a_idx = np.asarray(a_idx, np.int64)
    out = np.zeros((a_idx.shape[0], ACTION_DIM), np.float32)
    for d in range(6):
        out[:, d] = reps[d][a_idx[:, d]] / float(horizon)
    out[:, 6] = np.asarray(a_idx[:, 6], np.float32) - 1.0     # 0->-1(开) 1->0(保持) 2->+1(合)
    return out


def load_npz(path):
    d = np.load(path, allow_pickle=True)
    return (d["states"].astype(np.float32), d["actions"].astype(np.int64),
            d["next_states"].astype(np.float32), d["rewards"].astype(np.float32),
            d["dones"].astype(bool), d["successes"].astype(bool))


def load_episode_ids(path):
    """episode_ids（可选）。多步 rollout 评估必须知道哪些转移是同一条轨迹上的连续步，
    否则会把不相邻的样本当成"滚了 k 步"，误差没有意义。"""
    d = np.load(path, allow_pickle=True)
    if "episode_ids" not in d:
        return None
    return d["episode_ids"].astype(np.int64)


def infer_mask(states: np.ndarray) -> np.ndarray:
    """按"整列恒为 0"推断有效维度（collect 时缺失的字段就是全 0）。"""
    m = (np.abs(states).sum(axis=0) > 0).astype(np.float32)
    return np.repeat(m[None, :], states.shape[0], axis=0)


def train(args):
    S, A_idx, S2, R, D, SUCC = load_npz(args.data)
    scheme = json.loads(Path(args.scheme).read_text(encoding="utf-8"))
    reps = np.asarray(scheme["reps"], np.float64)
    horizon = int(scheme["horizon"])
    A = normalize_action(A_idx, reps, horizon)

    n = len(S)
    perm = np.random.default_rng(args.seed).permutation(n)
    n_val = max(1, int(n * args.val_frac))
    val, tr = perm[:n_val], perm[n_val:]

    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = ResidualEnsemble(hidden=args.hidden, layers=args.layers,
                             n_models=args.n_models).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    mask = infer_mask(S)
    mask_t = torch.from_numpy(mask).to(dev)
    target = torch.from_numpy(S2 - S).to(dev)          # 学 Δs

    def batch(idx):
        return (torch.from_numpy(S[idx]).to(dev), torch.from_numpy(A[idx]).to(dev),
                target[idx], mask_t[idx])

    best_val = float("inf")
    for ep in range(args.epochs):
        model.train()
        order = np.random.default_rng(args.seed + ep).permutation(len(tr))
        tot = 0.0
        for i in range(0, len(order), args.batch_size):
            idx = tr[order[i:i + args.batch_size]]
            s, a, y, m = batch(idx)
            pred = model(s, a)                         # [B,N,S]
            loss = (((pred - y[:, None, :]) ** 2) * m[:, None, :]).sum() / m.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss) * len(idx)
        sched.step()

        model.eval()
        with torch.no_grad():
            s, a, y, m = batch(val)
            pred = model(s, a)
            vloss = float((((pred - y[:, None, :]) ** 2) * m[:, None, :]).sum() / m.sum().clamp_min(1))
        if vloss < best_val:
            best_val = vloss
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(),
                        "config": {"hidden": args.hidden, "layers": args.layers,
                                   "n_models": args.n_models, "state_dim": STATE_DIM,
                                   "action_dim": ACTION_DIM}}, args.out)
        print(f"[wm] epoch {ep + 1}/{args.epochs} train {tot / max(len(tr), 1):.6e} "
              f"val {vloss:.6e} best {best_val:.6e}", flush=True)
    print(f"[wm] saved -> {args.out}")


def load_model(path, device):
    ck = torch.load(path, map_location=device)
    c = ck["config"]
    m = ResidualEnsemble(hidden=c["hidden"], layers=c["layers"], n_models=c["n_models"]).to(device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


def rollout_error(model, S, A, S2, starts, horizon, device, member=None, episode_ids=None):
    """从 starts 出发，用记录的动作滚 horizon 步，返回位置误差。

    两个指标：
      - step：每步都从**真实**状态预测下一步（衡量模型本身的单步精度）
      - open_loop：一直用自己预测的状态往下滚（衡量误差累积，这才是 P1 的判据）

    要求：同一 episode 的转移在数据里是**连续排列**的（collect_transitions.py 就是这么存的）。
    给了 episode_ids 时，跨 episode 边界会截断，避免把不相邻样本当成多步轨迹。
    """
    starts = np.asarray(starts, np.int64)
    if episode_ids is None:
        episode_ids = np.zeros(len(S), np.int64)      # 没给就当作一条长轨迹

    # 每个起点允许滚多少步（到 episode 结束或数据末尾）
    alive = np.ones(len(starts), bool)
    allowed = np.zeros(len(starts), np.int64)
    for i, st in enumerate(starts):
        e = episode_ids[st]
        k = 0
        while st + k < len(S) - 1 and k < horizon and episode_ids[st + k] == e:
            k += 1
        allowed[i] = k

    s_pred = torch.from_numpy(S[starts]).to(device)
    active = np.arange(len(starts))           # 仍存活的起点（starts 的下标）
    step_err, open_err = [], []
    for k in range(horizon):
        keep = allowed[active] > k
        active = active[keep]
        if len(active) == 0:
            break
        s_pred = s_pred[torch.from_numpy(keep).to(device)]

        idx = starts[active] + k
        a = torch.from_numpy(A[idx]).to(device)
        s_true = torch.from_numpy(S[idx]).to(device)
        nxt_true = torch.from_numpy(S2[idx]).to(device)

        with torch.no_grad():
            step_pred = model.step(s_true, a, member)
            s_pred = model.step(s_pred, a, member)
        step_err.append((step_pred - nxt_true).abs().cpu().numpy())
        open_err.append((s_pred - nxt_true).abs().cpu().numpy())

    def agg(errs):
        if not errs:
            return {}
        e = np.concatenate(errs, axis=0)
        return {"eef_mm": float(np.sqrt((e[:, :3] ** 2).sum(axis=1)).mean() * 1000),
                "obj_mm": float(np.sqrt((e[:, 7:10] ** 2).sum(axis=1)).mean() * 1000),
                "n": int(e.shape[0])}
    return {"horizon": horizon, "step": agg(step_err), "open_loop": agg(open_err)}


def evaluate(args):
    S, A_idx, S2, R, D, SUCC = load_npz(args.data)
    scheme = json.loads(Path(args.scheme).read_text(encoding="utf-8"))
    reps = np.asarray(scheme["reps"], np.float64)
    horizon = int(scheme["horizon"])
    A = normalize_action(A_idx, reps, horizon)

    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = load_model(args.ckpt, dev)

    rng = np.random.default_rng(args.seed)
    eids = load_episode_ids(args.data)
    if eids is None:
        print("[wm-eval] ⚠️ 数据里没有 episode_ids：把整份数据当作一条连续轨迹，"
              "跨 episode 边界会被算成多步，误差可能虚高。重新用 collect_transitions.py 采集可消除。")
    # 起点要留足 horizon 的空间：选 not-done 的转移
    cand = np.where(~D)[0]
    cand = cand[cand < len(S) - max(args.horizons)]
    starts = rng.choice(cand, size=min(args.n_rollouts, len(cand)), replace=False)

    out = []
    for h in args.horizons:
        r = rollout_error(model, S, A, S2, starts, h, dev, episode_ids=eids)
        out.append(r)
        print(f"[wm-eval] H={h:>3}  step: eef {r['step'].get('eef_mm', float('nan')):.1f}mm "
              f"obj {r['step'].get('obj_mm', float('nan')):.1f}mm | "
              f"open-loop: eef {r['open_loop'].get('eef_mm', float('nan')):.1f}mm "
              f"obj {r['open_loop'].get('obj_mm', float('nan')):.1f}mm", flush=True)
    Path(args.report).write_text(json.dumps({"results": out}, indent=2), encoding="utf-8")
    print(f"[wm-eval] report -> {args.report}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--scheme", required=True)
    t.add_argument("--out", default="./wm.pt")
    t.add_argument("--epochs", type=int, default=50)
    t.add_argument("--batch-size", type=int, default=1024)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--hidden", type=int, default=256)
    t.add_argument("--layers", type=int, default=3)
    t.add_argument("--n-models", type=int, default=5)
    t.add_argument("--val-frac", type=float, default=0.1)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default=None)

    e = sub.add_parser("eval")
    e.add_argument("--data", required=True)
    e.add_argument("--scheme", required=True)
    e.add_argument("--ckpt", required=True)
    e.add_argument("--horizons", type=int, nargs="+", default=[1, 32, 64])
    e.add_argument("--n-rollouts", type=int, default=64)
    e.add_argument("--report", default="./wm_eval.json")
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--device", default=None)

    args = ap.parse_args()
    (train if args.cmd == "train" else evaluate)(args)


if __name__ == "__main__":
    main()
