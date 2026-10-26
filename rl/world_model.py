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

[!] 未在真实 LIBERO 数据上训练过（本地无环境）。代码本身可独立测试。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

STATE_DIM = 13
ACTION_DIM = 7          # 6 轴（动作单位）+ 1 夹爪（-1/0/+1）
MASK_DIM = 13

# 夹爪码 -> robosuite action[6]，与 env_libero.GRIP_TO_ACTION / rl_common.to_env_action
# 完全一致：0=open → -1.0，1=close → +1.0，2=hold → 0.0。
# （旧写法用"下标减 1"，把 close 编成 0、hold 编成 +1，注释与实际语义不符。）
GRIPPER_VALUES = (-1.0, 1.0, 0.0)


class ResidualEnsemble(nn.Module):
    """N 个独立的残差 MLP：s' = s + f_i(s, a)。

    dim_mask：每个状态维度的"可预测"权重（默认全 1）。数据里缺失/恒为 0 的字段
    必须置 0 —— 否则模型对这些维度的输出不受损失约束，开环 rollout 时这些乱值会
    被喂回下一步的输入，把**本来有效的**维度也带崩（实测 obj 误差因此从 cm 级
    涨到 0.5 m 级）。
    """

    def __init__(self, state_dim=STATE_DIM, action_dim=ACTION_DIM,
                 hidden=256, layers=3, n_models=5, dim_mask=None):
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
        dm = torch.ones(state_dim) if dim_mask is None else torch.as_tensor(dim_mask, dtype=torch.float32)
        self.register_buffer("dim_mask", dm)

    def forward(self, s, a):
        """s:[B,S] a:[B,A] -> delta:[B,N,S]"""
        x = torch.cat([s, a], dim=-1)
        d = torch.stack([net(x) for net in self.nets], dim=1)
        return d * self.dim_mask.to(d.dtype)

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

    a_idx: [N, 7]，前 6 个是 bin 下标（0..n_bins-1），最后 1 个是 0/1/2（open/close/hold）。
    reps: [6, n_bins]，每个 bin 的代表值（OSC_POSE 动作单位）。
    返回 [N, 7]：前 6 列 = reps[d][bin]/horizon，最后一列 = -1/0/+1（与 GRIPPER_VALUES 一致）。
    """
    a_idx = np.asarray(a_idx, np.int64)
    n_bins = reps.shape[1]
    if a_idx.ndim != 2 or a_idx.shape[1] != ACTION_DIM:
        raise ValueError(f"a_idx 形状应为 [N,{ACTION_DIM}]，得到 {a_idx.shape}")
    if a_idx[:, :6].min() < 0 or a_idx[:, :6].max() >= n_bins:
        raise ValueError(
            f"轴动作越界：[{a_idx[:, :6].min()}, {a_idx[:, :6].max()}] 不在 0..{n_bins - 1}；"
            f"这里要的是**选项下标**，不是有符号 bin")
    if a_idx[:, 6].min() < 0 or a_idx[:, 6].max() > 2:
        raise ValueError(f"夹爪动作必须是 0/1/2（open/close/hold），得到 "
                         f"[{a_idx[:, 6].min()}, {a_idx[:, 6].max()}]")
    out = np.zeros((a_idx.shape[0], ACTION_DIM), np.float32)
    for d in range(6):
        out[:, d] = reps[d][a_idx[:, d]] / float(horizon)
    out[:, 6] = np.asarray(GRIPPER_VALUES, np.float32)[a_idx[:, 6]]
    return out


def scheme_fingerprint(reps, horizon) -> str:
    """scheme 的动作空间指纹（reps 字节 + horizon + bin 数）。

    世界模型、采集数据、PolicyHead 必须用同一份 scheme：reps 变了意味着"同一下标
    对应不同的物理动作"，而所有形状校验都查不出来 —— 只会让 BPTT 静默失效。所以
    三处都记这个指纹并在加载时比对。
    """
    reps = np.ascontiguousarray(np.asarray(reps, np.float64))
    h = hashlib.sha256()
    h.update(reps.tobytes())
    h.update(f"|{int(horizon)}|{reps.shape[1]}".encode())
    return h.hexdigest()[:16]


def load_scheme(path):
    """读 scheme 并校验 reps 形状，返回 (reps, n_bins, horizon)（与 mbrl_jev 同签名）。"""
    scheme = json.loads(Path(path).read_text(encoding="utf-8"))
    reps = np.asarray(scheme["reps"], np.float64)
    n_bins = int(scheme["n_bins"])
    horizon = int(scheme["horizon"])
    if reps.shape != (6, n_bins):
        raise SystemExit(f"scheme.reps 形状 {reps.shape} 与 n_bins={n_bins} 不符（应为 (6, {n_bins})）")
    if horizon <= 0:
        raise SystemExit(f"scheme.horizon 必须为正，得到 {horizon}")
    return reps, n_bins, horizon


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


def load_masks(path):
    """采集时存的逐样本可用性掩码（可选）。

    有就用真实的 mask；没有才退回 infer_mask 的"整列恒为 0"启发式 —— 后者会把
    "某些 episode 缺失 obj/goal 的 0"当成真值，世界模型和奖励都会学到假信号。
    """
    d = np.load(path, allow_pickle=True)
    if "state_masks" not in d:
        return None
    m = d["state_masks"].astype(np.float32)
    if "next_state_masks" in d:
        m = m * d["next_state_masks"].astype(np.float32)
    return m


def load_state_masks(path):
    """**只**取 state_masks（不乘 next_state_masks）。

    与 load_masks 的区别：那里是世界模型训练用的"这一步能否学到"的联合掩码；
    这里回答的是"这个状态本身是否可读"，MBRL 判断奖励能不能算要用这个。
    """
    d = np.load(path, allow_pickle=True)
    if "state_masks" not in d:
        return None
    return d["state_masks"].astype(np.float32)


def load_task_ids(path):
    d = np.load(path, allow_pickle=True)
    if "task_ids" not in d:
        return None
    return d["task_ids"].astype(np.int64)


def load_scheme_fp(path):
    """采集时写进 npz 的 scheme 指纹（旧数据没有，返回 None）。"""
    d = np.load(path, allow_pickle=True)
    if "scheme_fp" not in d.files:
        return None
    return str(d["scheme_fp"])


def make_split(n, episode_ids, task_ids, val_frac, seed, split_by="episode", holdout_tasks=0):
    """切 train/val，返回 (tr_idx, val_idx, split_desc)。

    默认**按 episode 切**：随机按 transition 切会让同一条轨迹的相邻步同时落进
    train 和 val，val 误差被严重低估（几乎等于在 train 上评估）。
    """
    rng = np.random.default_rng(seed + 991)
    if holdout_tasks and task_ids is not None:
        ut = np.unique(task_ids)
        rng.shuffle(ut)
        k = min(int(holdout_tasks), max(0, len(ut) - 1))
        hold = set(int(t) for t in ut[:k])
        m = np.isin(task_ids, list(hold)) if hold else np.zeros(n, bool)
        val, tr = np.where(m)[0], np.where(~m)[0]
        desc = {"by": "task", "val_tasks": sorted(hold)}
    elif split_by == "episode" and episode_ids is not None:
        ue = np.unique(episode_ids)
        rng.shuffle(ue)
        n_val_ep = max(1, int(len(ue) * val_frac))
        hold = set(int(e) for e in ue[:n_val_ep])
        m = np.isin(episode_ids, list(hold))
        val, tr = np.where(m)[0], np.where(~m)[0]
        desc = {"by": "episode", "val_episodes": sorted(hold)}
    else:
        perm = rng.permutation(n)
        n_val = max(1, int(n * val_frac))
        val, tr = perm[:n_val], perm[n_val:]
        desc = {"by": "transition"}
    if len(tr) == 0 or len(val) == 0:
        raise SystemExit(f"切分后 train={len(tr)} val={len(val)}，无法训练；"
                         f"检查 --val-frac / --holdout-tasks / episode_ids")
    return tr, val, desc


def _dim_names(cols):
    """列下标 -> 字段名（eef_pos[0..2] 这种粒度）。"""
    out = []
    for i in cols:
        if i < 3:
            out.append(f"eef_pos[{i}]")
        elif i < 6:
            out.append(f"eef_rotvec[{i - 3}]")
        elif i == 6:
            out.append("gripper_open")
        elif i < 10:
            out.append(f"obj_pos[{i - 7}]")
        else:
            out.append(f"goal_pos[{i - 10}]")
    return out


def infer_mask(states: np.ndarray) -> np.ndarray:
    """按"整列恒为 0"推断有效维度（collect 时缺失的字段就是全 0）。

    [!] 这是启发式：真值优先用采集时存的 state_masks。用它会打印被屏蔽的维度。
    """
    m = (np.abs(states).sum(axis=0) > 0).astype(np.float32)
    dead = np.where(m == 0)[0]
    if len(dead):
        print(f"[wm] [!] 数据里没有 state_masks，按整列恒 0 推断，屏蔽维度 "
              f"{dead.tolist()}（{_dim_names(dead)}）。"
              f"重新用 collect_transitions.py 采集可消除这个猜测。", flush=True)
    return np.repeat(m[None, :], states.shape[0], axis=0)


def train(args):
    S, A_idx, S2, R, D, SUCC = load_npz(args.data)
    reps, _n_bins, horizon = load_scheme(args.scheme)
    A = normalize_action(A_idx, reps, horizon)
    fp = scheme_fingerprint(reps, horizon)
    npz_fp = load_scheme_fp(args.data)
    if npz_fp is not None and npz_fp != fp:
        raise SystemExit(
            f"数据是用另一份 scheme 采的（npz {npz_fp} vs 当前 {fp}）。"
            f"同一个动作下标对应的物理动作不同，训练出来的世界模型对 BPTT 无效 —— "
            f"换回采集时那份 scheme，或重采。")

    n = len(S)
    eids = load_episode_ids(args.data)
    tids = load_task_ids(args.data)
    if args.split_by == "episode" and eids is None:
        print("[wm] [!] 数据里没有 episode_ids，退回按 transition 随机切分 —— "
              "val 误差会被低估（相邻步泄漏）。重新采集可消除。", flush=True)
    tr, val, split = make_split(n, eids, tids, args.val_frac, args.seed,
                                args.split_by, args.holdout_tasks)
    print(f"[wm] split={split['by']} train={len(tr)} val={len(val)}", flush=True)

    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = ResidualEnsemble(hidden=args.hidden, layers=args.layers,
                             n_models=args.n_models).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    masks = load_masks(args.data)
    if masks is None:
        mask = infer_mask(S)
    else:
        mask = masks
        dead = np.where(mask.sum(axis=0) == 0)[0]
        if len(dead):
            print(f"[wm] 掩码里恒为 0 的维度：{dead.tolist()}（不参与损失）", flush=True)
    # 维度级门：多数样本都无效的字段直接不预测（否则开环时乱值会污染其它维度）
    dim_valid = (mask.mean(axis=0) >= 0.5).astype(np.float32)
    if not dim_valid.all():
        print(f"[wm] 不预测的维度（dim_mask=0）：{np.where(dim_valid == 0)[0].tolist()}", flush=True)
    model.dim_mask.copy_(torch.from_numpy(dim_valid))
    mask_t = torch.from_numpy(mask).to(dev)
    target = torch.from_numpy(S2 - S).to(dev)          # 学 Δs

    def batch(idx):
        return (torch.from_numpy(S[idx]).to(dev), torch.from_numpy(A[idx]).to(dev),
                target[idx], mask_t[idx])

    best_val = float("inf")
    wrote = False
    for ep in range(args.epochs):
        model.train()
        order = np.random.default_rng(args.seed + ep).permutation(len(tr))
        tot = 0.0
        for i in range(0, len(order), args.batch_size):
            idx = tr[order[i:i + args.batch_size]]
            s, a, y, m = batch(idx)
            pred = model(s, a)                         # [B,N,S]
            # 除以 n_models：报告的 loss 才是"每个成员的 MSE"，能直接对 P1 的
            # 「obj 误差 < 10mm」比较；否则集成数一改阈值就漂。
            loss = (((pred - y[:, None, :]) ** 2) * m[:, None, :]).sum() \
                / (m.sum().clamp_min(1) * model.n_models)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.detach()) * len(idx)
        sched.step()

        model.eval()
        with torch.no_grad():
            s, a, y, m = batch(val)
            pred = model(s, a)
            vloss = float((((pred - y[:, None, :]) ** 2) * m[:, None, :]).sum()
                          / (m.sum().clamp_min(1) * model.n_models))
        if vloss < best_val:
            best_val = vloss
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(),
                        "config": {"hidden": args.hidden, "layers": args.layers,
                                   "n_models": args.n_models, "state_dim": STATE_DIM,
                                   "action_dim": ACTION_DIM,
                                   "dim_mask": model.dim_mask.detach().cpu().tolist(),
                                   "scheme_fp": fp},
                        "split": split,
                        "val_idx": torch.from_numpy(np.asarray(val, np.int64)),
                        "best_val": best_val}, args.out)
            wrote = True
        print(f"[wm] epoch {ep + 1}/{args.epochs} train {tot / max(len(tr), 1):.6e} "
              f"val {vloss:.6e} best {best_val:.6e}", flush=True)
    if wrote:
        print(f"[wm] saved -> {args.out}  (best_val {best_val:.6e})")
    else:
        raise SystemExit(
            f"[wm] 一次都没有保存：{args.epochs} 个 epoch 里 val loss 从未改善"
            f"（或为 NaN）。{args.out} 里可能是上一轮的旧文件 —— 不要拿去评估。")


def load_model(path, device):
    ck = torch.load(path, map_location=device)
    c = ck["config"]
    m = ResidualEnsemble(hidden=c["hidden"], layers=c["layers"], n_models=c["n_models"],
                         dim_mask=c.get("dim_mask")).to(device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


def _pose_err(e, m=None):
    """一段绝对误差 [n,13] -> {eef_mm, obj_mm, eef_n, obj_n}。

    给了 m（逐样本 13 维可用性掩码）时，只在三个分量都有效的样本上统计。

    没有任何有效样本时该项返回 None，**不能返回 0.0**：obj 整组读不到时真值和
    预测都是 0，误差恒等于 0，P1 的「32 步物体 <5cm」会被空过 —— 看起来完美，
    实际那一维根本没在预测。
    """
    e = np.asarray(e, np.float64)
    out = {}
    for name, idx in (("eef", slice(0, 3)), ("obj", slice(7, 10))):
        if len(e) == 0:
            out[name + "_mm"], out[name + "_n"] = None, 0
            continue
        if m is None:
            sel = np.ones(len(e), bool)
        else:
            sel = (np.asarray(m)[:, idx] > 0.5).all(axis=1)
        if not sel.any():
            out[name + "_mm"], out[name + "_n"] = None, 0
            continue
        rms = np.sqrt((e[sel][:, idx] ** 2).sum(axis=1).mean())
        out[name + "_mm"], out[name + "_n"] = float(rms * 1000), int(sel.sum())
    return out


def _fmt(v, unit="mm"):
    """None -> 'n/a'（区分"没有有效样本"和"误差为零"）。"""
    return f"{v:.1f}{unit}" if isinstance(v, (int, float)) else "n/a"


def rollout_error(model, S, A, S2, starts, horizon, device, member=None, episode_ids=None,
                  masks=None):
    """从 starts 出发，用记录的动作滚 horizon 步，返回位置误差。

    两个指标：
      - step：每步都从**真实**状态预测下一步（衡量模型本身的单步精度）
      - open_loop：一直用自己预测的状态往下滚（衡量误差累积，这才是 P1 的判据）

    [!] `open_loop` / `step` 是**第 1..H 步的平均**，恒小于第 H 步误差。
    P1 判据「32 步累积误差」必须看 `open_loop_final`（= 第 H 步那一行），
    旧报告只给平均值，会系统性低估误差。`n_full` 是真正能滚满 H 步的起点数。

    要求：同一 episode 的转移在数据里是**连续排列**的（collect_transitions.py 就是这么存的）。
    给了 episode_ids 时，跨 episode 边界会截断，避免把不相邻样本当成多步轨迹。
    """
    starts = np.asarray(starts, np.int64)
    if episode_ids is None:
        episode_ids = np.zeros(len(S), np.int64)      # 没给就当作一条长轨迹

    # 每个起点允许滚多少步（到 episode 结束或数据末尾）
    allowed = np.zeros(len(starts), np.int64)
    for i, st in enumerate(starts):
        e = episode_ids[st]
        k = 0
        while st + k < len(S) - 1 and k < horizon and episode_ids[st + k] == e:
            k += 1
        allowed[i] = k

    s_pred = torch.from_numpy(S[starts]).to(device)
    active = np.arange(len(starts))           # 仍存活的起点（starts 的下标）
    step_parts, open_parts, curve = [], [], []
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
        mi = None if masks is None else masks[idx]

        with torch.no_grad():
            step_pred = model.step(s_true, a, member)
            s_pred = model.step(s_pred, a, member)
        se = (step_pred - nxt_true).abs().cpu().numpy()
        oe = (s_pred - nxt_true).abs().cpu().numpy()
        step_parts.append((se, mi))
        open_parts.append((oe, mi))
        curve.append({"k": k + 1, "n": int(len(active)), **_pose_err(oe, mi)})

    def agg(parts):
        if not parts:
            return {}
        e = np.concatenate([p[0] for p in parts], axis=0)
        m = None if parts[0][1] is None else np.concatenate([p[1] for p in parts], axis=0)
        return {**_pose_err(e, m), "n": int(e.shape[0])}

    final = curve[-1] if curve else {}
    return {"horizon": horizon,
            "step": agg(step_parts),
            "open_loop": agg(open_parts),                     # 1..H 平均（旧口径）
            "open_loop_final": final,                         # 第 H 步（P1 用这个）
            "open_loop_final_is_horizon": bool(final.get("k") == horizon),
            "open_loop_curve": curve,
            "n_full": int((allowed >= horizon).sum())}


def evaluate(args):
    S, A_idx, S2, R, D, SUCC = load_npz(args.data)
    reps, _n_bins, horizon = load_scheme(args.scheme)
    A = normalize_action(A_idx, reps, horizon)

    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ck = torch.load(args.ckpt, map_location=dev)
    fp = scheme_fingerprint(reps, horizon)
    ck_fp = ck.get("config", {}).get("scheme_fp")
    if ck_fp is not None and ck_fp != fp:
        raise SystemExit(f"checkpoint 是用另一份 scheme 训的（{ck_fp} vs {fp}），"
                         f"评估出来的误差没有意义")
    model = load_model(args.ckpt, dev)

    # 如果 checkpoint 把 eef 或 obj 整组关掉了，下面报出来的误差会恒为 0（真值与
    # 预测都是 0），P1 的「<3cm / <5cm」会被空过。这种 checkpoint 直接拒评。
    dm_cfg = ck.get("config", {}).get("dim_mask")
    if dm_cfg is not None:
        dm_arr = np.asarray(dm_cfg, np.float64)
        dead = [n for n, sl in (("eef_pos", slice(0, 3)), ("obj_pos", slice(7, 10)))
                if dm_arr[sl].min() <= 0]
        if dead:
            raise SystemExit(
                f"checkpoint 的 dim_mask 把这几个字段整组关掉了：{dead}。"
                f"它们的预测 Δ 恒为 0，误差指标会显示 0.0 —— 这个 checkpoint 的 "
                f"开环误差没有意义，不能用来判 P1。先查 state_masks 为什么整组无效。")

    masks = load_masks(args.data)
    if masks is None:
        print("[wm-eval] [!] 数据里没有 state_masks：误差按全体样本统计，"
              "某个字段整组读不到时会出现 'n/a'（而不是 0）。", flush=True)

    rng = np.random.default_rng(args.seed)
    eids = load_episode_ids(args.data)
    if eids is None:
        print("[wm-eval] [!] 数据里没有 episode_ids：把整份数据当作一条连续轨迹，"
              "跨 episode 边界会被算成多步，误差可能虚高。重新用 collect_transitions.py 采集可消除。")

    # 起点池：优先用训练时存下的 val 索引（按 episode/task 切，无泄漏）
    val_idx = ck.get("val_idx")
    if val_idx is not None and not args.all_transitions:
        pool = np.asarray(val_idx.detach().cpu() if torch.is_tensor(val_idx) else val_idx,
                          np.int64)
        print(f"[wm-eval] 使用 checkpoint 里的 val 切分（{len(pool)} 条，"
              f"by {ck.get('split', {}).get('by', '?')}）", flush=True)
    else:
        pool = np.arange(len(S))
        if val_idx is not None:
            print("[wm-eval] [!] --all-transitions：用了全部转移，可能包含训练集", flush=True)
        elif not args.all_transitions:
            print("[wm-eval] [!] checkpoint 里没有 val_idx（旧格式）：只能用全部转移，"
                  "误差可能偏乐观", flush=True)

    if len(S) <= max(args.horizons) + 1:
        raise SystemExit(f"数据只有 {len(S)} 条转移，不够滚 {max(args.horizons)} 步")
    cand = pool[~D[pool]]
    cand = cand[cand < len(S) - max(args.horizons)]
    if len(cand) == 0:
        raise SystemExit("没有可用的 rollout 起点（val 集太小或全是 done）")
    starts = rng.choice(cand, size=min(args.n_rollouts, len(cand)), replace=False)

    out = []
    for h in args.horizons:
        r = rollout_error(model, S, A, S2, starts, h, dev, episode_ids=eids, masks=masks)
        out.append(r)
        fin = r["open_loop_final"] or {}
        print(f"[wm-eval] H={h:>3}  step: eef {_fmt(r['step'].get('eef_mm'))} "
              f"obj {_fmt(r['step'].get('obj_mm'))} | "
              f"open-loop avg: eef {_fmt(r['open_loop'].get('eef_mm'))} "
              f"obj {_fmt(r['open_loop'].get('obj_mm'))} | "
              f"**final(k={fin.get('k', '?')})**: eef {_fmt(fin.get('eef_mm'))} "
              f"obj {_fmt(fin.get('obj_mm'))} | n_full {r['n_full']}", flush=True)
        if not r["open_loop_final_is_horizon"]:
            print(f"[wm-eval] [!] H={h}: 没有起点能滚满 {h} 步（final 停在第 "
                  f"{fin.get('k', '?')} 步，n_full={r['n_full']}）。这一行不能当 "
                  f"{h} 步误差读 —— 要么加 --n-rollouts/补数据，要么改用更小的 H。", flush=True)
        if fin.get("obj_mm") is None:
            print(f"[wm-eval] [!] H={h}: obj 这一列没有有效样本（n/a），"
                  f"不能据此判 P1 的物体误差。", flush=True)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(
        {"data": str(args.data), "ckpt": str(args.ckpt),
         "all_transitions": bool(args.all_transitions),
         "split": ck.get("split"), "n_pool": int(len(pool)),
         "n_starts": int(len(starts)), "masks": masks is not None,
         "results": out}, indent=2), encoding="utf-8")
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
    t.add_argument("--split-by", choices=("episode", "transition"), default="episode",
                   help="默认按 episode 切，避免同轨迹相邻步同时进 train/val")
    t.add_argument("--holdout-tasks", type=int, default=0,
                   help=">0 时把这么多任务整块留作 val（需要数据里有 task_ids）")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default=None)

    e = sub.add_parser("eval")
    e.add_argument("--data", required=True)
    e.add_argument("--scheme", required=True)
    e.add_argument("--ckpt", required=True)
    e.add_argument("--horizons", type=int, nargs="+", default=[1, 32, 64])
    e.add_argument("--n-rollouts", type=int, default=64)
    e.add_argument("--all-transitions", action="store_true",
                   help="不用 checkpoint 里的 val 切分，改用全部转移（报告会标偏乐观）")
    e.add_argument("--report", default="./wm_eval.json")
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--device", default=None)

    args = ap.parse_args()
    (train if args.cmd == "train" else evaluate)(args)


if __name__ == "__main__":
    main()
