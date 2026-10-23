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

## 优化目标

对每个想象步：
    a_soft = Σ_k p_k · bin_k        （Gumbel-softmax 松弛，bin_k 来自 scheme.reps/horizon）
    s_{t+1} = s_t + f_φ(s_t, a_soft)  （世界模型，参数冻结）
    r_t = -‖obj − goal‖ + success_bonus·1[‖obj − goal‖ < ε]
    J = Σ γ^t r_t + γ^K V(s_K)       （K 步想象 + critic bootstrap）
    L = −J + λ_v·MSE(V, J) + λ_bc·CE(π_head, a_bc)

梯度只反传到 PolicyHead（世界模型冻结），所以显存是可控的。

用法：
    # 1) 先用转移数据做 BC 预训练（给 PolicyHead 一个合理起点）
    python rl/mbrl_jev.py bc --data transitions.npz --scheme train.jsonl.scheme.json --out head_bc.pt
    # 2) MBRL 微调
    python rl/mbrl_jev.py train --data transitions.npz --scheme train.jsonl.scheme.json \
        --world-model wm.pt --init head_bc.pt --out head_mbrl.pt --steps 20000 --horizon 32
    # 3) 在真实环境评估 PolicyHead 与 BC 的差距
    python rl/mbrl_jev.py eval --head head_mbrl.pt --scheme ... --bddl-dir ... --episodes 20

⚠️ 未在真实 LIBERO 上验证。第一次跑请用小 --steps 冒烟，确认 loss 不 NaN。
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
from world_model import ACTION_DIM, STATE_DIM, ResidualEnsemble, load_model  # noqa: E402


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
    """Gumbel-softmax 松弛：返回 [.., 7] 的连续动作（前 6 轴为动作单位/horizon，末位 -1/0/+1）。"""
    p_axis = F.gumbel_softmax(axis_logits, tau=tau, hard=hard, dim=-1)     # [..,6,K]
    p_grip = F.gumbel_softmax(grip_logits, tau=tau, hard=hard, dim=-1)     # [..,3]
    reps_t = torch.as_tensor(reps, dtype=axis_logits.dtype, device=axis_logits.device) / horizon
    axes = (p_axis * reps_t).sum(-1)                                       # [..,6]
    grip = p_grip[..., 0] * -1.0 + p_grip[..., 2] * 1.0                    # 开/保持/合
    return torch.cat([axes, grip.unsqueeze(-1)], dim=-1)


def shaped_reward(s_next, eps_m=0.05, prev_dist=None, bonus=1.0):
    """稠密塑形奖励 + 成功代理。

    r = -dist + bonus·1[dist<eps 且上一步 >=eps]   ← 只在**进入**成功区时给一次

    为什么不是每步都给：如果每步都给，成功区里的步数一多，回报会被一个常数主导，
    策略梯度变成纯噪声（实测：每步给 5.0 时 return 从 20 涨到 48，但 dist 几乎没动，
    grad_norm 从 49 爆到 539）。只给"进入"这一步，成功信号才有区分度。

    这只是代理（真正的成功谓词在仿真里），所以 MBRL 训完之后必须在真实环境评估。
    """
    dist = torch.linalg.norm(s_next[..., 7:10] - s_next[..., 10:13], dim=-1)
    if prev_dist is None:
        return -dist, dist
    entered = (dist < eps_m) & (prev_dist >= eps_m)
    return -dist + bonus * entered.float(), dist


def bc_pretrain(args):
    d = np.load(args.data, allow_pickle=True)
    S = torch.from_numpy(d["states"].astype(np.float32))
    A = torch.from_numpy(d["actions"].astype(np.int64))
    scheme = json.loads(Path(args.scheme).read_text(encoding="utf-8"))
    n_bins = int(scheme["n_bins"])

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
    torch.save({"state_dict": head.state_dict(),
                "config": {"n_bins": n_bins, "hidden": args.hidden, "layers": args.layers}},
               args.out)
    print(f"[bc] saved -> {args.out}")


def train(args):
    d = np.load(args.data, allow_pickle=True)
    S_all = d["states"].astype(np.float32)
    A_bc = d["actions"].astype(np.int64)
    scheme = json.loads(Path(args.scheme).read_text(encoding="utf-8"))
    reps = np.asarray(scheme["reps"], np.float64)
    horizon = int(scheme["horizon"])
    n_bins = int(scheme["n_bins"])

    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    wm = load_model(args.world_model, dev).to(dev)
    for p in wm.parameters():
        p.requires_grad_(False)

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
    n = len(S_t)
    rng = np.random.default_rng(args.seed)

    for step in range(1, args.steps + 1):
        b = torch.from_numpy(rng.choice(n, size=args.batch_size, replace=False)).to(dev)
        s = S_t[b]
        s0 = s

        # ---- 想象 rollout（世界模型冻结，梯度只到 head）----
        gamma = args.gamma
        ret = torch.zeros(s.shape[0], device=dev)
        disc = 1.0
        prev_dist = torch.linalg.norm(s[..., 7:10] - s[..., 10:13], dim=-1)
        for k in range(args.horizon):
            axis_logits, grip_logits = head(s)
            a_soft = soft_action(axis_logits, grip_logits, reps, horizon, tau=args.tau)
            s = wm.step(s, a_soft, requires_grad=True)   # 必须保留计算图，否则 BPTT 传不回去
            r, dist = shaped_reward(s, args.success_eps, prev_dist, args.success_bonus)
            prev_dist = dist
            ret = ret + disc * r
            disc = disc * gamma
        if args.bootstrap:
            ret = ret + disc * critic(s).squeeze(-1)

        # ---- 回报归一化（与 PPO 同一类修正）----
        # 不归一化时：return 量级 ~45，value MSE ~900，梯度范数爆到 500+。
        # 归一化后 policy 项吃的是单位尺度的优势，value 头也在同尺度上回归，
        # 两者单位一致（这是之前 PPO 踩过的坑）。
        ret_std = float(ret.std().detach())
        ret_norm = (ret - ret.mean()) / (ret.std() + 1e-8)

        # ---- P1 核心诊断：回报对动作的敏感度 ∂dist/∂a ----
        # BPTT 能work的前提是世界模型的奖励真正依赖动作。如果 ∂dist/∂a ≈ 0，
        # 说明世界模型没学到"动作如何影响物体"（接触建模不足），策略梯度恒为 0，
        # 调 lr / horizon 都没有意义。这是 v5 文档 P1 判据的直接量化。
        sens = None
        if step == 1 or step % args.log_every == 0:
            with torch.enable_grad():
                a_probe = a_soft.detach().clone().requires_grad_(True)
                s_probe = wm.step(s.detach(), a_probe, requires_grad=True)
                d_probe = torch.linalg.norm(s_probe[..., 7:10] - s_probe[..., 10:13], dim=-1)
                g = torch.autograd.grad(d_probe.sum(), a_probe, retain_graph=False)[0]
                sens = float(g.abs().mean())
            if sens < 1e-4:
                print(f"[mbrl] ⚠️ ∂dist/∂a ≈ {sens:.2e}：世界模型里动作不影响物体，"
                      f"策略梯度没有信号（P1 判据不达标）。", flush=True)

        # ---- critic 回归（detach 目标，避免互相追逐）----
        v = critic(s0).squeeze(-1)
        v_loss = F.mse_loss(v, ret_norm.detach())

        # ---- BC 正则：防止策略头漂离数据分布 ----
        axis_logits0, grip_logits0 = head(s0)
        bc = sum(F.cross_entropy(axis_logits0[:, k], A_t[b][:, k]) for k in range(6)) / 6
        bc = bc + F.cross_entropy(grip_logits0, A_t[b][:, 6])

        loss = -ret_norm.mean() + args.vf_coef * v_loss + args.bc_coef * bc

        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = nn.utils.clip_grad_norm_(list(head.parameters()) + list(critic.parameters()),
                                      args.max_grad_norm)
        opt.step()

        if step % args.log_every == 0:
            print(f"[mbrl] step {step}/{args.steps} ret {ret.mean().item():.4f} "
                  f"dD/da {sens:.2e} "
                  f"v {v_loss.item():.4f} bc {bc.item():.4f} gn {float(gn):.2f} "
                  f"dist {dist.mean().item():.4f}", flush=True)
        if args.save_every and step % args.save_every == 0:
            _save(head, critic, n_bins, args, suffix=f"_{step}")

    _save(head, critic, n_bins, args, suffix="_final")
    print(f"[mbrl] done -> {args.out}")


def _save(head, critic, n_bins, args, suffix=""):
    p = Path(args.out)
    out = p.with_name(p.stem + suffix + p.suffix)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": head.state_dict(),
                "critic": critic.state_dict(),
                "config": {"n_bins": n_bins, "hidden": args.hidden, "layers": args.layers},
                "meta": {"method": "mbrl_bptt", "horizon": args.horizon,
                         "world_model": str(args.world_model)}}, out)


def evaluate(args):
    """在真实环境里跑 PolicyHead（贪心），报告成功率。用于确认 MBRL 没把策略训坏。"""
    from env_libero import LiberoRLEnv
    from rl_common import to_env_action

    scheme = json.loads(Path(args.scheme).read_text(encoding="utf-8"))
    n_bins = int(scheme["n_bins"])
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    ck = torch.load(args.head, map_location=dev)
    head = PolicyHead(n_bins=n_bins, hidden=ck["config"]["hidden"],
                      layers=ck["config"]["layers"]).to(dev)
    head.load_state_dict(ck["state_dict"])
    head.eval()

    env = LiberoRLEnv(bddl_files_dir=args.bddl_dir, scheme_artifact=args.scheme,
                      max_steps=args.max_steps, init_dir=args.init_dir)
    bddl_dir = Path(args.bddl_dir or env.bddl_files_dir)
    tasks = sorted(f.stem for f in bddl_dir.glob("*.bddl"))

    succ = 0
    for ep in range(args.episodes):
        task = tasks[ep % len(tasks)]
        env.reset(task, seed=args.seed + ep)
        done = False
        for _ in range(args.max_steps):
            ws, _m = env.world_state()
            with torch.no_grad():
                al, gl = head(torch.from_numpy(ws).float().to(dev).unsqueeze(0))
                a = np.array([al[0, k].argmax().item() for k in range(6)]
                             + [gl[0].argmax().item()], dtype=np.int64)
            # env.step 要的是有符号 bin（to_env_action 做下标 -> bin 的转换）
            _obs, _r, done, info = env.step(to_env_action(a.reshape(1, -1), [n_bins] * 6 + [3])[0])
            if done:
                break
        succ += int(bool(info.get("success")) if done else False)
        print(f"[eval] ep {ep + 1}/{args.episodes} task={task[:40]} success={info.get('success')}",
              flush=True)
    print(f"[eval] success {succ}/{args.episodes} = {succ / max(args.episodes, 1):.3f}")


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
    t.add_argument("--success-eps", type=float, default=0.05)
    t.add_argument("--success-bonus", type=float, default=1.0)
    t.add_argument("--bootstrap", action="store_true",
                   help="用 critic 给 horizon 末端 bootstrap（默认关：回报与 value 单位更干净）")
    t.add_argument("--vf-coef", type=float, default=0.5)
    t.add_argument("--bc-coef", type=float, default=0.1)
    t.add_argument("--max-grad-norm", type=float, default=1.0)
    t.add_argument("--log-every", type=int, default=50)
    t.add_argument("--save-every", type=int, default=2000)

    e = sub.add_parser("eval")
    e.add_argument("--head", required=True)
    e.add_argument("--scheme", required=True)
    e.add_argument("--bddl-dir", default=None)
    e.add_argument("--init-dir", default=None)
    e.add_argument("--episodes", type=int, default=20)
    e.add_argument("--max-steps", type=int, default=300)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--device", default=None)

    args = ap.parse_args()
    {"bc": bc_pretrain, "train": train, "eval": evaluate}[args.cmd](args)


if __name__ == "__main__":
    main()
