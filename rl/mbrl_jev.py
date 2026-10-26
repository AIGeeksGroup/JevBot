#!/usr/bin/env python3
"""Model-Based RL：在世界模型里做 BPTT，训练一个决策策略头（替代 PPO）。

## 设计取向（重要，先读）

PPO/GRPO 是 model-free：梯度全靠真实 rollout 采样，样本效率低。MBRL 用可微世界模型
把"一次真实交互"复用很多次，这是 SuperMimic 那套方法的核心收益来源。

但在我们的设置里有一个绕不过去的问题：**想象 rollout 里没有图像**。
所以本文件训练的是 **PolicyHead（小 MLP）**，输入是低维动力学状态
（env_libero.world_state()），输出 7 道题的 logits（6 轴 × n_bins + 夹爪 × 3）。

  真实链路：VLM(图像) → readout → 动作
  想象链路：PolicyHead(世界状态) → 动作

两者靠 **蒸馏** 对齐（`--distill` 与 `bc_pretrain()`）：在真实状态上让 PolicyHead 匹配
BC 的动作分布。MBRL 训好 PolicyHead 之后，再把它的行为蒸馏回 VLM readout。
这条"MBRL 在低维空间探索 → 蒸馏回 VLM"的路径，是 v5 文档 3.2(b)(c) 的落地方式。

## 优化目标（2026-10-26 修正后）

对每个想象步：
    a_soft = Σ_k p_k · bin_k          （Gumbel-softmax 松弛，bin_k 来自 scheme.reps/horizon）
    s_{t+1} = s_t + f_φ(s_t, a_soft)  （世界模型，参数冻结）
    s_{t+1}[10:13] = s_0[10:13]       （goal 钉回初值，堵住"移动预测目标"的作弊路径）
    r_t = -‖obj − goal‖ + bonus·σ((ε − ‖obj−goal‖)/T)·1[上一步 ≥ ε]·1[还没成功过]   （成功项可微）
    J   = Σ γ^t r_t + γ^K·V(s_K)      （K 步想象 + critic bootstrap，bootstrap 取 detach）
    L   = −J/scale(J) + λ_v·MSE(V, J)/Var(J) + λ_bc·CE(π_head, a_bc)

前提：obj_pos(7:10) 与 goal_pos(10:13) 必须可读。env_libero.world_state() 在拿不到
obj_of_interest[0]/[1] 时会填 0 并置 mask=0，此时距离奖励没有定义 —— 所以想象起点
会先按 state_masks 过滤，一个都不剩就直接报错（见 valid_reward_rows）。

梯度只反传到 PolicyHead（世界模型冻结），所以显存是可控的。

[!] 2026-10-26 修掉的旧 bug：旧实现先算 `ret_norm = (ret − ret.mean()) / ret.std()`，
再优化 `−ret_norm.mean()`。中心化后的批次均值**恒等于 0**，策略项的梯度被彻底抵消
—— 那版 `train` 实际上只优化了 critic 和 BC 正则，想象回报对策略没有任何作用。
现在的目标直接最大化想象回报本身，只对**尺度**（detach 后的 std / var）归一化，
不做中心化。回归测试见 `rl/test_mbrl_smoke.py`。

用法：
    # 1) 先用转移数据做 BC 预训练（给 PolicyHead 一个合理起点）
    python rl/mbrl_jev.py bc --data transitions.npz --scheme train.jsonl.scheme.json --out head_bc.pt
    # 2) MBRL 微调
    python rl/mbrl_jev.py train --data transitions.npz --scheme train.jsonl.scheme.json \
        --world-model wm.pt --init head_bc.pt --out head_mbrl.pt --steps 20000 --horizon 32
    # 3) 在真实环境评估 PolicyHead 与 BC 的差距
    python rl/mbrl_jev.py eval --head head_mbrl.pt --scheme ... --bddl-dir ... --episodes 20

[!] 未在真实 LIBERO 上验证。第一次跑请用小 --steps 冒烟，确认 loss 不 NaN。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from world_model import (ACTION_DIM, GRIPPER_VALUES, STATE_DIM, ResidualEnsemble,  # noqa: E402
                         load_model, load_scheme_fp, load_state_masks,
                         scheme_fingerprint)


class PolicyHead(nn.Module):
    """世界状态 -> 7 道题的 logits。"""

    def __init__(self, n_bins=33, hidden=256, layers=3, state_dim=STATE_DIM):
        super().__init__()
        seq = [nn.Linear(state_dim, hidden), nn.SiLU()]
        for _ in range(layers - 1):
            seq += [nn.Linear(hidden, hidden), nn.SiLU()]
        self.trunk = nn.Sequential(*seq)
        self.axis = nn.Linear(hidden, 6 * n_bins)
        self.grip = nn.Linear(hidden, 3)
        self.n_bins = n_bins

    def forward(self, s):
        h = self.trunk(s)
        return self.axis(h).view(*s.shape[:-1], 6, self.n_bins), self.grip(h)


def soft_action(axis_logits, grip_logits, reps, horizon, tau=1.0, hard=False):
    """Gumbel-softmax 松弛：返回 [.., 7] 的连续动作（前 6 轴为动作单位/horizon，末位 -1/0/+1）。

    夹爪码与 env_libero / rl_common 保持同一约定：
        0=open → −1.0，1=close → +1.0，2=hold → 0.0
    （旧写法用"下标减 1"，把 close 编成 0、hold 编成 +1 —— 注释和实际语义对不上。）
    """
    p_axis = F.gumbel_softmax(axis_logits, tau=tau, hard=hard, dim=-1)     # [..,6,K]
    p_grip = F.gumbel_softmax(grip_logits, tau=tau, hard=hard, dim=-1)     # [..,3]
    reps_t = torch.as_tensor(reps, dtype=axis_logits.dtype, device=axis_logits.device) / horizon
    axes = (p_axis * reps_t).sum(-1)                                       # [..,6]
    grip = p_grip[..., 0] * GRIPPER_VALUES[0] + p_grip[..., 1] * GRIPPER_VALUES[1] \
        + p_grip[..., 2] * GRIPPER_VALUES[2]
    return torch.cat([axes, grip.unsqueeze(-1)], dim=-1)


def shaped_reward(s_next, eps_m=0.05, prev_dist=None, bonus=1.0, temp=0.01, won=None):
    """稠密塑形奖励 + 可微的成功入口项。

    r = -dist + bonus · σ((eps − dist)/temp) · 1[prev_dist ≥ eps 且之前没进过]

    为什么成功项要写成 sigmoid 而不是 0/1 门：
      - 主项 −dist 提供几乎全部梯度，成功项只是给"接近成功"额外加权；
      - 旧实现是 `(dist < eps)` 的硬门，转 float 后梯度恒为 0 —— 在"整批取均值"
        的目标里它对策略没有任何作用，只是把日志里的 return 抬高；
      - sigmoid 门在 eps 附近可微，策略能真的被拉进成功区。

    won：同一条想象轨迹的"已经成功过"标记（bool [B]，由调用方维护）。只靠
    `prev_dist ≥ eps` 不够 —— 在 eps 附近上下抖动能反复"进入"，每次都白拿一个
    远大于 -dist 的 bonus（实测单次数值 0.73 量级），这才是真正会被刷的地方。

    这只是代理，真正的成功谓词在仿真里，MBRL 训完必须在真实环境评估。
    """
    dist = torch.linalg.norm(s_next[..., 7:10] - s_next[..., 10:13], dim=-1)
    if prev_dist is None:
        return -dist, dist
    gate = (prev_dist.detach() >= eps_m)
    if won is not None:
        gate = gate & ~won
    gate = gate.to(dist.dtype)
    soft = torch.sigmoid((eps_m - dist) / max(float(temp), 1e-6))
    return -dist + bonus * soft * gate, dist


def load_scheme(path):
    """读 scheme 工件并校验 reps 形状；返回 (reps[6,K], n_bins, horizon)。

    动作空间错位（选项下标 vs 有符号 bin）已经坑过一次，所以这里宁可炸掉也不要
    带着形状不符的 reps 往下跑 —— argmax 出来的越界下标会静默取到错误的代表值。
    """
    scheme = json.loads(Path(path).read_text(encoding="utf-8"))
    reps = np.asarray(scheme["reps"], np.float64)
    n_bins = int(scheme["n_bins"])
    horizon = int(scheme["horizon"])
    if reps.shape != (6, n_bins):
        raise SystemExit(f"scheme.reps 形状 {reps.shape} 与 n_bins={n_bins} 不符（应为 (6, {n_bins})）")
    if horizon <= 0:
        raise SystemExit(f"scheme.horizon 必须为正，得到 {horizon}")
    return reps, n_bins, horizon


def check_actions(A, n_bins, where=""):
    """校验动作矩阵是**选项下标**（0..c-1），不是有符号 bin。

    有符号 bin 会出现负数或 ≥c 的值，这里直接报错 —— 这类错位已经发生过一次，
    静默跑下去只会得到看不到的错误代表值。
    """
    A = np.asarray(A)
    if A.ndim != 2 or A.shape[1] != ACTION_DIM:
        raise SystemExit(f"[{where}] actions 形状应为 [N,{ACTION_DIM}]，得到 {A.shape}")
    if A[:, :6].min() < 0 or A[:, :6].max() >= n_bins:
        raise SystemExit(
            f"[{where}] 轴动作越界：[{A[:, :6].min()}, {A[:, :6].max()}] 不在 0..{n_bins - 1}，"
            f"多半是把有符号 bin 当成了选项下标（要用 collect_transitions.py 存的格式）")
    if A[:, 6].min() < 0 or A[:, 6].max() > 2:
        raise SystemExit(f"[{where}] 夹爪动作必须是 0/1/2（open/close/hold），得到 "
                         f"[{A[:, 6].min()}, {A[:, 6].max()}]")


def check_data_scheme(path, fp, where=""):
    """数据里的动作下标必须与当前 scheme 同源。

    形状校验查不出这件事：reps 变了，同一下标就是另一个物理动作，而 BC 项仍然
    能跑出不断下降的 CE —— 只是学的是错的动作。world_model.train 已经校验了
    npz 指纹，这里补上（bc 和 train 都会读 npz 的 actions）。
    """
    npz_fp = load_scheme_fp(path)
    if npz_fp is not None and npz_fp != fp:
        raise SystemExit(
            f"[{where}] 数据是用另一份 scheme 采的（npz {npz_fp} vs 当前 {fp}）。"
            f"动作下标的含义不同，BC/BPTT 都会学到错的动作 —— 换回采集时那份 scheme，或重采。")


def valid_reward_rows(masks, cand, where="train"):
    """筛掉 obj_pos / goal_pos 读不到的起点。

    奖励是 distance(s[7:10], s[10:13])。env_libero.world_state() 在拿不到
    obj_of_interest[0]/[1] 时会填 0 并置 mask=0：
      - 只有 1 个关注物体 -> goal 全 0 -> 奖励变成"把物体推向世界坐标原点"；
      - 一个都没有       -> obj 和 goal 都全 0 -> 距离恒 0、奖励恒 0、BPTT 无信号，
                            而 P1 会把它误判成"世界模型没学到接触"。
    所以这里直接不拿这些样本做想象起点，一个都不剩就报错（而不是静默训出垃圾）。
    """
    if masks is None:
        print(f"[{where}] [!] 数据里没有 state_masks：无法确认 obj/goal 是否可读。"
              f"如果 world_state() 曾经返回过 0，奖励就是错的。用 collect_transitions.py 重采可消除。",
              flush=True)
        return cand
    ok = (masks[:, 7:13] > 0.5).all(axis=1)
    keep = cand[ok[cand]]
    dropped = len(cand) - len(keep)
    if dropped:
        print(f"[{where}] [!] {dropped}/{len(cand)} 个起点缺 obj/goal（mask=0），已剔除。"
              f"这些样本的距离奖励没有定义。", flush=True)
    if len(keep) == 0:
        raise SystemExit(
            f"[{where}] 所有起点都缺 obj_pos 或 goal_pos（第 7..12 维 mask=0）—— "
            f"距离奖励没有定义，BPTT 无从训练。先查 env_libero.world_state() 的 "
            f"obj_of_interest 是否拿得到两个物体（只有 1 个时 goal 维会是 0）。")
    return keep


def bc_pretrain(args):
    d = np.load(args.data, allow_pickle=True)
    S = torch.from_numpy(d["states"].astype(np.float32))
    A = torch.from_numpy(d["actions"].astype(np.int64))
    reps, n_bins, _horizon = load_scheme(args.scheme)
    check_actions(A.numpy(), n_bins, "bc")
    fp = scheme_fingerprint(reps, _horizon)
    check_data_scheme(args.data, fp, "bc")
    if S.ndim != 2 or S.shape[1] != STATE_DIM:
        raise SystemExit(f"states 形状应为 [N,{STATE_DIM}]，得到 {tuple(S.shape)}")

    torch.manual_seed(args.seed)
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    head = PolicyHead(n_bins=n_bins, hidden=args.hidden, layers=args.layers).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)

    n = len(S)
    idx = torch.randperm(n)
    for ep in range(args.epochs):
        tot, cnt = 0.0, 0
        for i in range(0, n, args.batch_size):
            b = idx[i:i + args.batch_size]
            s, a = S[b].to(dev), A[b].to(dev)
            axis_logits, grip_logits = head(s)
            loss = sum(F.cross_entropy(axis_logits[:, k], a[:, k]) for k in range(6)) / 6
            loss = loss + F.cross_entropy(grip_logits, a[:, 6])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            tot += float(loss) * len(b); cnt += len(b)
        print(f"[bc] epoch {ep + 1}/{args.epochs} ce {tot / max(cnt, 1):.4f}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    # 必须带 scheme_fp：evaluate() 只在这个字段存在时才会拒绝错配的 scheme。
    # 不写的话，用 A 训的 head 在 B 下评测会静默按 B 的含义解码下标。
    torch.save({"state_dict": head.state_dict(),
                "config": {"n_bins": n_bins, "hidden": args.hidden, "layers": args.layers},
                "meta": {"method": "bc_pretrain", "scheme_fp": fp}},
               args.out)
    print(f"[bc] saved -> {args.out}")


def train(args):
    d = np.load(args.data, allow_pickle=True)
    S_all = d["states"].astype(np.float32)
    A_bc = d["actions"].astype(np.int64)
    D_all = d["dones"].astype(bool) if "dones" in d else np.zeros(len(S_all), bool)

    reps, n_bins, horizon = load_scheme(args.scheme)
    check_actions(A_bc, n_bins, "train")
    if S_all.ndim != 2 or S_all.shape[1] != STATE_DIM:
        raise SystemExit(f"states 形状应为 [N,{STATE_DIM}]，得到 {S_all.shape}")
    fp = scheme_fingerprint(reps, horizon)
    check_data_scheme(args.data, fp, "train")

    # 想象起点只取**非终止**状态：done 之后的"下一步"在世界模型里没有意义，
    # 从那里起滚 32 步会给策略一个假的回报基准。
    cand = np.where(~D_all)[0]
    if len(cand) == 0:
        raise SystemExit("数据里没有非终止转移（dones 全为 True），无法构造想象起点")
    # 再筛掉 obj/goal 读不到的起点 —— 那些样本的距离奖励没有定义（见 valid_reward_rows）
    cand = valid_reward_rows(load_state_masks(args.data), cand, "train")

    if args.log_every < 1:
        raise SystemExit("--log-every 必须 >= 1")
    if args.batch_size < 2:
        raise SystemExit("--batch-size 必须 >= 2（1 时批次 std/var 恒为 0，回报归一化会 NaN）")
    if args.horizon < 1:
        raise SystemExit("--horizon（想象长度）必须 >= 1")
    if args.tau <= 0:
        raise SystemExit("--tau 必须 > 0（gumbel_softmax 会除零）")
    for name in ("lr", "gamma", "tau", "min_ret_std", "max_grad_norm", "success_temp"):
        if not np.isfinite(getattr(args, name)):
            raise SystemExit(f"--{name.replace('_', '-')} 不是有限数（得到 {getattr(args, name)}）")
    if args.min_ret_std <= 0:
        raise SystemExit("--min-ret-std 必须 > 0（为 0 时整批 return 相同会得到 inf，参数变 NaN）")
    if not (0.0 <= args.gamma <= 1.0):
        raise SystemExit(f"--gamma 必须在 [0,1]，得到 {args.gamma}")
    if args.max_grad_norm <= 0:
        raise SystemExit("--max-grad-norm 必须 > 0（负数会让梯度整体反号，而日志看不出异常）")
    if args.lr <= 0:
        raise SystemExit("--lr 必须 > 0")
    if args.success_temp <= 0:
        raise SystemExit("--success-temp 必须 > 0（越小越接近硬门）")
    if args.vf_coef < 0 or args.bc_coef < 0:
        raise SystemExit("--vf-coef / --bc-coef 不能为负")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    wm_ck = torch.load(args.world_model, map_location="cpu")
    wm_fp = wm_ck.get("config", {}).get("scheme_fp")
    if wm_fp is not None and wm_fp != fp:
        raise SystemExit(
            f"世界模型是用另一份 scheme 训的（{wm_fp} vs {fp}）。动作语义不同，"
            f"BPTT 的梯度没有意义 —— 用训练世界模型时的同一份 --scheme。")
    wm = load_model(args.world_model, dev).to(dev)
    for p in wm.parameters():
        p.requires_grad_(False)
    wm.eval()

    head = PolicyHead(n_bins=n_bins, hidden=args.hidden, layers=args.layers).to(dev)
    if args.init:
        ck = torch.load(args.init, map_location=dev)
        head.load_state_dict(ck["state_dict"])
        print(f"[mbrl] 从 {args.init} 初始化 PolicyHead")

    critic = nn.Sequential(nn.Linear(STATE_DIM, args.hidden), nn.SiLU(),
                           nn.Linear(args.hidden, args.hidden), nn.SiLU(),
                           nn.Linear(args.hidden, 1)).to(dev)
    opt = torch.optim.AdamW(list(head.parameters()) + list(critic.parameters()),
                            lr=args.lr, weight_decay=1e-4)

    S_t = torch.from_numpy(S_all).to(dev)
    A_t = torch.from_numpy(A_bc).to(dev)
    rng = np.random.default_rng(args.seed)
    hist = []

    for step in range(1, args.steps + 1):
        b = torch.from_numpy(rng.choice(cand, size=args.batch_size,
                                        replace=len(cand) < args.batch_size)).to(dev)
        s0 = S_t[b]
        s = s0

        # ---- 想象 rollout（世界模型冻结，梯度只到 head）----
        gamma = args.gamma
        ret = torch.zeros(s.shape[0], device=dev)
        disc = 1.0
        prev_dist = torch.linalg.norm(s[..., 7:10] - s[..., 10:13], dim=-1)
        # goal 在一条 episode 里是常量。世界模型也预测 goal 维，如果原样往下滚，
        # 策略可以靠"把预测的 goal 挪到物体旁边"来降低距离 —— 典型的 model-based
        # reward hacking，而且 dD/da 诊断看不出来。每步都把 goal 钉回初值。
        goal0 = s0[..., 10:13]
        won = torch.zeros(s.shape[0], dtype=torch.bool, device=dev)
        a0 = None
        for k in range(args.horizon):
            axis_logits, grip_logits = head(s)
            a_soft = soft_action(axis_logits, grip_logits, reps, horizon,
                                 tau=args.tau, hard=(args.action_mode == "hard_ste"))
            if k == 0:
                a0 = a_soft
            s = wm.step(s, a_soft, requires_grad=True)   # 必须保留计算图，否则 BPTT 传不回去
            s = torch.cat([s[..., :10], goal0], dim=-1)  # 只保留前 10 维的计算图
            r, dist = shaped_reward(s, args.success_eps, prev_dist,
                                    args.success_bonus, args.success_temp, won=won)
            # 成功只认一次：进入过就不再给（否则在 eps 附近来回抖动能反复刷 bonus）
            won = won | (dist.detach() < args.success_eps)
            prev_dist = dist
            ret = ret + disc * r
            disc = disc * gamma
        if args.bootstrap:
            # bootstrap 必须 detach：否则策略可以靠"抬高 critic"虚增回报，
            # 而不是靠真的靠近物体。
            ret = ret + disc * critic(s).squeeze(-1).detach()

        # ---- 策略目标：直接最大化想象回报（pathwise / BPTT）----
        # [!] 这里**不能**写成 (ret - ret.mean()) 再取均值：中心化后的批次均值恒为 0，
        # 策略项梯度被抵消，训练就只剩 critic 和 BC 在动（旧版本的 bug）。
        # 世界模型可微，最大化 return 本身就是正确的 pathwise 目标；只需对**尺度**
        # 归一化，避免 return ~O(10) 时 policy 项压过 BC 项。
        ret_std = ret.detach().std().clamp_min(args.min_ret_std)
        policy_loss = -(ret / ret_std).mean()

        # ---- critic：回归**原始**回报，MSE 按回报方差归一化（量级 1e3 的梯度问题）----
        v = critic(s0).squeeze(-1)
        v_target = ret.detach()
        v_var = v_target.var().clamp_min(args.min_ret_std ** 2)
        v_loss = F.mse_loss(v, v_target) / v_var

        # ---- BC 正则：防止策略头漂离数据分布 ----
        axis_logits0, grip_logits0 = head(s0)
        bc = sum(F.cross_entropy(axis_logits0[:, k], A_t[b][:, k]) for k in range(6)) / 6
        bc = bc + F.cross_entropy(grip_logits0, A_t[b][:, 6])

        loss = policy_loss + args.vf_coef * v_loss + args.bc_coef * bc

        # ---- P1 核心诊断：∂dist/∂a + 策略项自己的梯度范数 ----
        # BPTT 能工作的前提是世界模型的奖励真正依赖动作。∂dist/∂a ≈ 0 说明世界模型
        # 没学到"动作如何影响物体"（接触建模不足），调 lr / horizon 都没意义。
        # policy_grad 则直接回答"策略项到底有没有在训练"——旧 bug 下它恒为 0。
        sens, grip_sens, pg_grad = None, None, None
        if step == 1 or step % args.log_every == 0:
            with torch.enable_grad():
                # 探针必须与训练**同一个量**：goal 钉回初值、滚几步、只看 6 个运动轴。
                # 旧探针让世界模型自由预测 goal 再算距离，测到的是"动作能否推动预测
                # 出来的 goal"—— 而训练图里那一路已经被 cat 切断了，于是 dD/da 会在
                # 物体根本推不动的情况下照样过阈值。
                a_probe = a0.detach().clone().requires_grad_(True)
                s_probe = s0.detach()
                goal_p = s_probe[..., 10:13]
                d_probe = torch.zeros(s_probe.shape[0], device=dev)
                for _ in range(min(4, args.horizon)):
                    s_probe = wm.step(s_probe, a_probe, requires_grad=True)
                    s_probe = torch.cat([s_probe[..., :10], goal_p], dim=-1)
                    d_probe = d_probe + torch.linalg.norm(
                        s_probe[..., 7:10] - s_probe[..., 10:13], dim=-1)
                g_probe = torch.autograd.grad(d_probe.sum(), a_probe)[0].detach()
                sens = float(g_probe[..., :6].abs().mean())      # 只统计 6 个运动轴
                grip_sens = float(g_probe[..., 6].abs().mean())  # 夹爪单独看
                gs = torch.autograd.grad(policy_loss,
                                         [p for p in head.parameters() if p.requires_grad],
                                         retain_graph=True, allow_unused=True)
                _sq = torch.zeros((), device=dev)
                for g in gs:
                    if g is not None:
                        _sq = _sq + (g.detach() ** 2).sum()
                pg_grad = float(torch.sqrt(_sq))
            if sens < args.sens_threshold:
                print(f"[mbrl] [!] dD/da ≈ {sens:.2e} < {args.sens_threshold:.0e}："
                      f"世界模型里动作几乎不影响物体，BPTT 没有信号（P1 判据不达标）。", flush=True)
            if pg_grad < 1e-12:
                print("[mbrl] [!] 策略项梯度为 0：目标函数写错了"
                      "（历史上就是回报中心化导致的）。", flush=True)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = nn.utils.clip_grad_norm_(list(head.parameters()) + list(critic.parameters()),
                                      args.max_grad_norm)
        opt.step()

        if step % args.log_every == 0:
            rec = {"step": step, "ret": float(ret.mean().detach()), "ret_std": float(ret_std),
                   "policy_loss": float(policy_loss.detach()), "policy_grad": pg_grad,
                   "dD_da": sens, "dD_da_grip": grip_sens,
                   "v_loss": float(v_loss.detach()), "bc": float(bc.detach()),
                   "grad_norm": float(gn), "dist": float(dist.mean().detach())}
            hist.append(rec)
            print(f"[mbrl] step {step}/{args.steps} ret {rec['ret']:.4f} "
                  f"ret_std {rec['ret_std']:.4f} pg_grad {pg_grad:.2e} "
                  f"dD/da {sens:.2e} v {rec['v_loss']:.4f} bc {rec['bc']:.4f} "
                  f"gn {rec['grad_norm']:.2f} dist {rec['dist']:.4f}", flush=True)
        if args.save_every and step % args.save_every == 0:
            _save(head, critic, n_bins, args, fp, suffix=f"_{step}")

    _save(head, critic, n_bins, args, fp, suffix="_final")
    _write_report(args, hist)
    sens = [h["dD_da"] for h in hist if h.get("dD_da") is not None]
    if sens and float(np.median(sens)) < args.sens_threshold:
        print(f"[mbrl] P1 判据不达标：dD/da 中位数 {float(np.median(sens)):.2e} < "
              f"{args.sens_threshold:.0e} —— 这次出来的 head 不要拿去评测，"
              f"先修世界模型（见 HANDOFF_MBRL_DEBUG_20261026.md）。", flush=True)
    print(f"[mbrl] done -> {args.out}")


def _write_report(args, hist):
    """把 P1 判据落成文件，避免只看 stdout 拍脑袋。"""
    p = (Path(args.report) if args.report
         else Path(args.out).with_name(Path(args.out).stem + "_report.json"))
    sens = [h["dD_da"] for h in hist if h.get("dD_da") is not None]
    pgrad = [h["policy_grad"] for h in hist if h.get("policy_grad") is not None]
    med = float(np.median(sens)) if sens else None
    rep = {
        "config": {"steps": args.steps, "horizon": args.horizon, "gamma": args.gamma,
                   "tau": args.tau, "lr": args.lr, "batch_size": args.batch_size,
                   "success_eps": args.success_eps, "success_bonus": args.success_bonus,
                   "success_temp": args.success_temp, "vf_coef": args.vf_coef,
                   "bc_coef": args.bc_coef, "bootstrap": bool(args.bootstrap),
                   "data": str(args.data), "world_model": str(args.world_model)},
        "dD_da": {"threshold": args.sens_threshold, "first": sens[0] if sens else None,
                  "last": sens[-1] if sens else None, "median": med,
                  "max": max(sens) if sens else None,
                  "pass": bool(med is not None and med >= args.sens_threshold),
                  "probe": "4 步、goal 钉初值、只统计 6 个运动轴（与训练同一个量）"},
        "dD_da_grip": [h.get("dD_da_grip") for h in hist
                       if h.get("dD_da_grip") is not None],
        "policy_grad": {"first": pgrad[0] if pgrad else None,
                        "last": pgrad[-1] if pgrad else None,
                        "nonzero": bool(pgrad and min(pgrad) > 1e-12)},
        "history": hist,
    }
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[mbrl] report -> {p}  (dD/da median {med}, pass={rep['dD_da']['pass']})")


def _save(head, critic, n_bins, args, scheme_fp=None, suffix=""):
    p = Path(args.out)
    out = p.with_name(p.stem + suffix + p.suffix)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": head.state_dict(),
                "critic": critic.state_dict(),
                "config": {"n_bins": n_bins, "hidden": args.hidden, "layers": args.layers},
                "meta": {"method": "mbrl_bptt", "horizon": args.horizon,
                         "action_mode": args.action_mode,
                         "scheme_fp": scheme_fp,
                         "world_model": str(args.world_model)}}, out)


def evaluate(args):
    """在真实环境里跑 PolicyHead（贪心），报告成功率。用于确认 MBRL 没把策略训坏。

    口径必须与 eval_vla.py 一致，否则数字没法跟 44/80、1859/8000 比：
      - 每集先 set_init_state（LIBERO-Pro）；没给 --init-dir 就只是 seed-only 冒烟；
      - seed = seed + task_index*1000 + ep（与 eval_vla 同一条线）；
      - 逐集把 task / seed / init_idx / success / steps / truncated 落盘。
    旧实现构造了 init_dir 却从不调用 load_inits/set_init_state —— `--init-dir` 是空的。
    """
    from env_libero import LiberoRLEnv
    from eval_vla import resolve_task_inits        # 复用已验证的 init 解析
    from rl_common import to_env_action

    reps, n_bins, horizon = load_scheme(args.scheme)
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    ck = torch.load(args.head, map_location=dev)
    fp = scheme_fingerprint(reps, horizon)
    head_fp = (ck.get("meta") or {}).get("scheme_fp")
    if head_fp is None:
        print("[eval] [!] 这个 head 没有 scheme_fp（旧格式或旧版 bc 产物）：无法确认"
              "它的下标用的是同一份 scheme。配对比较前请重训一次。", flush=True)
    elif head_fp != fp:
        raise SystemExit(f"PolicyHead 是在另一份 scheme 上训的（{head_fp} vs {fp}），"
                         f"它的 argmax 下标在当前 scheme 下不是同一个动作")
    head = PolicyHead(n_bins=n_bins, hidden=ck["config"]["hidden"],
                      layers=ck["config"]["layers"]).to(dev)
    head.load_state_dict(ck["state_dict"])
    head.eval()

    env = LiberoRLEnv(bddl_files_dir=args.bddl_dir, scheme_artifact=args.scheme,
                      max_steps=args.max_steps, init_dir=args.init_dir)
    bddl_dir = Path(args.bddl_dir or env.bddl_files_dir)
    if args.tasks:
        tasks = list(args.tasks)
    else:
        tasks = sorted(f.stem for f in bddl_dir.glob("*.bddl"))
    if not tasks:
        raise SystemExit(f"bddl 目录为空：{bddl_dir}")

    if args.init_dir is None:
        print("[eval] [!] 没给 --init-dir：所有 episode 都是 seed-only 重置，"
              "这不是 LIBERO-Pro 口径，分数只能当冒烟。", flush=True)

    per_task = args.episodes_per_task or args.episodes
    details, succ, total = [], 0, 0
    all_tasks_have_inits = True
    for ti, task in enumerate(tasks):
        init_file, inits = resolve_task_inits(env, task)
        if inits:
            print(f"[eval] {task}: init {init_file}（{len(inits)} 条，逐集 ep % n）", flush=True)
        else:
            all_tasks_have_inits = False
        for ep in range(per_task):
            seed = args.seed + ti * 1000 + ep
            init_idx = None
            if inits:
                init_idx = ep % len(inits)
                # apply_now=False：此刻 self._env 可能还是上一个任务的仿真器，
                # 立刻应用会把这个任务的 init 灌进旧 sim（见 env.set_init_state 注释）
                env.set_init_state(inits[init_idx], apply_now=False)
            else:
                # env._init_state 不随任务切换自动清空：不清的话会把上一个任务的
                # 初始状态带到这个任务上（静默串味）。
                env.set_init_state(None)
            env.reset(task, seed=seed)
            done, truncated, info, steps = False, False, {}, 0
            for t in range(args.max_steps):
                steps = t + 1
                ws, _m = env.world_state()
                with torch.no_grad():
                    al, gl = head(torch.from_numpy(ws).float().to(dev).unsqueeze(0))
                    a = np.array([al[0, k].argmax().item() for k in range(6)]
                                 + [gl[0].argmax().item()], dtype=np.int64)
                # env.step 要的是**有符号 bin**（to_env_action 做下标 -> bin 的转换）
                _obs, _r, done, info = env.step(
                    to_env_action(a, [n_bins] * 6 + [3]))
                if done:
                    break
            else:
                truncated = True
            # done = terminated or truncated；用 info 里的分项，别自己推
            truncated = bool(info.get("truncated", truncated))
            ok = bool(info.get("success")) if done else False
            succ += int(ok)
            total += 1
            details.append({"task": task, "seed": seed, "init_idx": init_idx,
                            "success": ok, "steps": steps, "truncated": truncated,
                            "init_file": init_file})
            print(f"[eval] {task[:40]} ep {ep + 1}/{per_task} seed={seed} "
                  f"init={init_idx} success={ok} steps={steps}", flush=True)

    rate = succ / max(total, 1)
    print(f"[eval] success {succ}/{total} = {rate:.3f}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(
            {"head": str(args.head), "scheme": str(args.scheme),
             "bddl_dir": str(bddl_dir), "init_dir": str(args.init_dir),
             "seed": args.seed, "episodes_per_task": per_task, "max_steps": args.max_steps,
             "liberopro_protocol": bool(args.init_dir is not None and all_tasks_have_inits),
             "successes": succ, "episodes": total, "success_rate": rate,
             "details": details}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[eval] report -> {args.out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--scheme", required=True)
        p.add_argument("--hidden", type=int, default=256)
        p.add_argument("--layers", type=int, default=3)
        p.add_argument("--lr", type=float, default=3e-4)
        p.add_argument("--batch-size", type=int, default=256)
        p.add_argument("--device", default=None)
        p.add_argument("--seed", type=int, default=0)

    b = sub.add_parser("bc"); common(b)
    b.add_argument("--data", required=True)
    b.add_argument("--out", default="./head_bc.pt")
    b.add_argument("--epochs", type=int, default=20)

    t = sub.add_parser("train"); common(t)
    t.add_argument("--data", required=True)
    t.add_argument("--world-model", required=True)
    t.add_argument("--init", default=None)
    t.add_argument("--out", default="./head_mbrl.pt")
    t.add_argument("--steps", type=int, default=20000)
    t.add_argument("--horizon", type=int, default=32)
    t.add_argument("--gamma", type=float, default=0.99)
    t.add_argument("--tau", type=float, default=1.0)
    t.add_argument("--action-mode", choices=("hard_ste", "soft"), default="hard_ste",
                   help="hard_ste：前向是 one-hot bin（与世界模型训练分布一致），梯度走 STE；"
                        "soft：Gumbel 软组合（OOD，只作消融）")
    t.add_argument("--success-eps", type=float, default=0.05)
    t.add_argument("--success-bonus", type=float, default=1.0)
    t.add_argument("--success-temp", type=float, default=0.01,
                   help="成功项的 sigmoid 温度（米）；越小越接近硬门，梯度越尖")
    t.add_argument("--bootstrap", action="store_true",
                   help="用 critic 给 horizon 末端 bootstrap（默认关；开时 critic 输出 detach）")
    t.add_argument("--vf-coef", type=float, default=0.5)
    t.add_argument("--bc-coef", type=float, default=0.1)
    t.add_argument("--max-grad-norm", type=float, default=1.0)
    t.add_argument("--min-ret-std", type=float, default=1e-2,
                   help="回报尺度归一化的下界，防止整批 return 几乎相同时把梯度放大")
    t.add_argument("--sens-threshold", type=float, default=1e-3,
                   help="P1 判据：∂dist/∂a 中位数低于此值视为世界模型没学到动作影响")
    t.add_argument("--report", default=None,
                   help="训练指标 JSON 落盘路径（默认 <out 去后缀>_report.json）")
    t.add_argument("--log-every", type=int, default=50)
    t.add_argument("--save-every", type=int, default=2000)

    e = sub.add_parser("eval")
    e.add_argument("--head", required=True)
    e.add_argument("--scheme", required=True)
    e.add_argument("--bddl-dir", default=None)
    e.add_argument("--init-dir", default=None,
                   help="给了才是 LIBERO-Pro 口径（每集 set_init_state）")
    e.add_argument("--tasks", nargs="*", default=None, help="只跑这些任务（默认目录内全部）")
    e.add_argument("--episodes-per-task", type=int, default=None,
                   help="每个任务跑几集（默认用 --episodes）")
    e.add_argument("--episodes", type=int, default=20,
                   help="每个任务跑几集（--episodes-per-task 未给时用它）")
    e.add_argument("--max-steps", type=int, default=300)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--out", default=None, help="逐集结果 JSON（含 task/seed/init_idx/success）")
    e.add_argument("--device", default=None)

    args = ap.parse_args()
    {"bc": bc_pretrain, "train": train, "eval": evaluate}[args.cmd](args)


if __name__ == "__main__":
    main()
