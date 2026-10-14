"""Jev 决策模型的 PPO 微调 —— Stage 2 路线 A（操作手册 v2-1）。

- 粒度：readout-only —— 冻结 backbone，只训 255 路 readout + 一个小 value head。
- 动作空间：离散 7 题联合动作（6 轴 bins + 夹爪 3 选项）；每题独立按温度
  softmax 采样，策略对数概率 = 7 题对数概率之和。
- 算法：标准 PPO —— clipped objective 作用在 7 题联合对数概率上，
  value loss = MSE(归一化单位的 GAE returns)，entropy bonus；Adam lr 1e-4（readout 尺度）。
  归一化方案：单步奖励先在 buffer 内标准化到 O(1)，value head 拟合归一化单位的
  GAE 回报 R；优势 A = R − V(s) 与 R/V 同单位，再做一次 buffer 级优势归一化
  （单位约定见 compute_gae 的注释）。
- 环境：本目录 env_libero.py 的 LiberoRLEnv
  （reset(task) -> obs；step(7 维 int) -> (obs, reward, done, info)）。

⚠️ 状态：py_compile 通过；【未在真实 LIBERO 环境上验证过】。首次跑大概率要
配合调 rollout / 奖励 / 超参。

用法（与操作手册 v2-1 一致）：
    python ppo_jev.py --ckpt ../ckpt_hf --out ./ckpt_rl_ppo --num-envs 8 \
        --steps 50000 --lr 1e-4 --data ../data/libero
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rl_common import (N_QUESTIONS, counts7_of, forward_hidden_logits,
                       joint_entropy, joint_logprob, load_rl_model, make_env,
                       merge_checkpoint, resolve_tasks_and_scheme, rows_for_obs,
                       sample_actions, save_rl_artifact, step_value,
                       to_env_action)


def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="BC 阶段转出的 HF checkpoint 目录")
    ap.add_argument("--out", default="./ckpt_rl_ppo")
    ap.add_argument("--env", default="",
                    help="逗号分隔的 bddl 任务名；省略且给了 --data 时从演示数据推导")
    ap.add_argument("--data", default=None,
                    help="LIBERO 演示目录（--scheme/--env 缺省时用来拟合格子 / 推任务）")
    ap.add_argument("--suites", nargs="*", default=["libero_spatial"])
    ap.add_argument("--scheme", default=None, help="格子方案工件 JSON（env_libero 的格式）")
    ap.add_argument("--scheme-out", default=None,
                    help="从 --data 拟合时工件写到哪里（默认 <out>/scheme.json）")
    ap.add_argument("--horizon", type=int, default=8)
    ap.add_argument("--n-bins", type=int, default=33)
    ap.add_argument("--steps", type=int, default=50000, help="总决策步预算")
    ap.add_argument("--rollout-steps", type=int, default=32,
                    help="每迭代每个 env 采多少决策步（buffer = num_envs × rollout_steps）")
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--temp", type=float, default=1.0,
                    help="rollout 采样温度（除在 logits 上）")
    ap.add_argument("--epochs", type=int, default=4, help="每个 buffer 更新几轮")
    ap.add_argument("--mb-size", type=int, default=256, help="更新 minibatch（决策步数）")
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--dense-reward", dest="dense_reward", action="store_true", default=True)
    ap.add_argument("--sparse-reward", dest="dense_reward", action="store_false",
                    help="关掉稠密距离项，只留成功奖励")
    ap.add_argument("--dense-scale", type=float, default=1.0)
    ap.add_argument("--max-env-steps", type=int, default=300, help="env 单集最大决策步数")
    ap.add_argument("--rotate-tasks", action=argparse.BooleanOptionalAction, default=None,
                    help="任务数多于 env 数时默认每迭代轮换任务（保证 40 任务都被采到）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--save-every", type=int, default=50,
                    help="每多少迭代存一次 <out>/iter_<k>（0 = 只存最终）")
    ap.add_argument("--merge-checkpoint", default=None,
                    help="可选：拷一份 base ckpt 并覆盖 readout，得到可直接加载的决策 checkpoint 目录")
    ap.add_argument("--log", default=None, help="训练日志 jsonl（默认 <out>/train_log.jsonl）")
    args = ap.parse_args()
    if args.temp <= 0:
        ap.error("--temp 必须 > 0")
    if args.num_envs < 1 or args.rollout_steps < 1:
        ap.error("--num-envs 和 --rollout-steps 必须 ≥ 1")
    return args


# ----------------------------------------------------------------------------
# Rollout：N 个并行 env 各采 T 步（同一批 obs 一次 forward，7 题独立采样）
# ----------------------------------------------------------------------------

def rollout(model, value_head, envs, questions, counts7, args, tasks, rotate, it):
    n = len(envs)
    base_seed = args.seed + it * n * 1024
    ep_count = [0] * n
    ep_succ = [0] * n
    obses = []
    for i, env in enumerate(envs):
        if rotate:
            task = tasks[(it * n + i) % len(tasks)]
            obses.append(env.reset(task, seed=base_seed + i))
        else:
            obses.append(env.reset(seed=base_seed + i))

    steps = []
    sum_r = 0.0
    n_succ = 0
    n_done = 0
    # 启动自检：obs 必须带双视角图像（与 BC 训练一致）。缺图像会让 RL 静默退化成
    #   state-only，hidden 分布错配，策略学不出来 —— 所以这里大声报出来。
    _n_img = len(obses[0].get("images") or [])
    print(f"[ppo] obs 图像数 = {_n_img}（BC 训练为双视角 2；0 表示缺图像，训练必然学坏）",
          flush=True)
    if _n_img == 0:
        raise RuntimeError(
            "obs 没有图像（BC 训练是双视角）。RL 会在错配的输入分布上训练，必须先在 "
            "env_libero._obs() 里把相机键名改对，或确认 env 已开渲染。")
    for t in range(args.rollout_steps):
        rows = [row for i in range(n) for row in rows_for_obs(obses[i], questions[i])]
        batch = model.prepare(rows)
        c7 = counts7_of(batch, n)
        if counts7 is not None and c7 != counts7:
            raise ValueError(f"rollout 选项数与首迭代不一致：{c7} vs {counts7}")
        counts7 = c7
        with torch.no_grad():
            hidden, logits = forward_hidden_logits(model, batch)
            values = step_value(value_head, hidden, n).cpu()
            acts, lp = sample_actions(logits, counts7, n, args.temp)
        acts = acts.cpu()
        lp = lp.cpu()

        step_obses, rew_l, don_l = [], [], []
        for i, env in enumerate(envs):
            prev_obs = obses[i]
            obs2, r, done, info = env.step(to_env_action(acts[i].numpy(), counts7))
            if info.get("success"):
                ep_succ[i] += 1
            sum_r += float(r)
            n_succ += int(bool(info.get("success")))
            if done:
                n_done += 1
                ep_count[i] += 1
                obses[i] = env.reset(seed=base_seed + i + 100_000 * ep_count[i])
            else:
                obses[i] = obs2
            # 存【完整 obs】（state + images），不是只有 state：update() 必须用与
            # rollout 完全相同的 rows 重建 minibatch，否则更新阶段的前向缺图像，
            # 和 rollout 的前向（带图像）落在两个输入分布上，梯度是错的。
            # _obs() 每次调用返回全新 dict（图像也是新的 PIL 对象），prev_obs 在这
            # 之后不会被改（obses[i] 只是被重绑定），引用安全。
            step_obses.append(prev_obs)
            rew_l.append(float(r))
            don_l.append(bool(done))
        steps.append({"obses": step_obses, "acts": acts, "lp": lp, "val": values,
                      "rew": rew_l, "done": don_l})

    # bootstrap：每个 env 最后一步之后那个 obs 的价值（最后一步已 done 的置 0）
    rows = [row for i in range(n) for row in rows_for_obs(obses[i], questions[i])]
    batch = model.prepare(rows)
    with torch.no_grad():
        hidden, _logits = forward_hidden_logits(model, batch)
        v_end = step_value(value_head, hidden, n).cpu()
    for i in range(n):
        if steps[-1]["done"][i]:
            v_end[i] = 0.0

    stats = {"mean_reward": sum_r / (n * args.rollout_steps),
             "success_rate": n_succ / (n * args.rollout_steps),
             "episodes_done": n_done,
             "episode_successes": sum(ep_succ)}
    return steps, counts7, v_end, stats


def compute_gae(steps, v_end, args):
    """算 λ-returns 与优势（value head 预测"归一化单位"的回报，全链路同单位）。

    单位约定（value loss target 与优势共用同一把归一化尺子）：
      r_norm —— buffer 级标准化的单步奖励：raw 稠密/稀疏奖励 → (r − mean(r)) /
               (std(r) + eps)，量级 O(1)、近似零均值。
      V(s)  —— value head 输出，训练目标就是拟合下面的 R，与 R 同单位。
      R     —— 以 r_norm 为奖励、V 为 bootstrap 的 GAE(λ) 回报（TD-λ return，
               done 处截断），与 V 同单位（O(1)）。
      A     —— 优势 = R − V，与 R/V 同单位；最后再做一次 buffer 级归一化供
               policy loss 使用（PPO 只用相对序，标准做法）。

    为什么先标准化奖励、而不是旧版那样先算 raw 回报再标准化：
      旧版把 raw 奖励（稠密在 ~300 步累积到 8~30）和 value head 输出（被训成
      拟合归一化回报、O(1)）直接塞进 GAE 的 TD residual 相加，两个量纲混在一起，
      return 无意义；且"先归一回报、再让 V 拟合、又拿 raw V 算 A"三步单位各不
      相同。现在先把奖励归一到 O(1)，GAE 全程同一单位，value target 与优势自然
      对齐，也顺带解决了新初始化 value head 直接啃 raw 大回报导致的 value loss
      爆炸（4.9 → 38.9 那个病）。
    """
    n = len(steps[0]["done"])
    t_len = len(steps)
    # [n, T] n-major：vals 是每决策步 1 个 value head 预测（Bug A 修复后），
    # rews 是每步 raw 奖励（list -> tensor 后按 env 铺开）。
    vals = torch.stack([s["val"] for s in steps], dim=1)                        # [n, T]
    rews = torch.stack([torch.tensor(s["rew"]) for s in steps], dim=1).float()  # [n, T]
    # 1. 单步奖励标准化（与 V 同一量纲）
    r_norm = (rews - rews.mean()) / (rews.std() + 1e-8)
    # 2. GAE(λ)：r_norm 与 V 都在归一化单位里，TD residual 单位一致
    ret = torch.zeros_like(vals)                                               # [n, T]
    for i in range(n):
        gae = 0.0
        for t in range(t_len - 1, -1, -1):
            mask = 0.0 if steps[t]["done"][i] else 1.0
            next_val = v_end[i].item() if t == t_len - 1 else vals[i, t + 1].item()
            delta = r_norm[i, t] + args.gamma * next_val * mask - vals[i, t].item()
            gae = delta + args.gamma * args.lam * mask * gae
            ret[i, t] = gae + vals[i, t].item()
    # 3. 优势 R − V（同单位），再做一次 buffer 级归一化给 policy loss
    adv = ret - vals
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    return adv.reshape(-1), ret.reshape(-1)


# ----------------------------------------------------------------------------
# 更新：PPO clip + value MSE + entropy bonus，几个 epoch 打散 minibatch
# ----------------------------------------------------------------------------

def update(model, value_head, opt, steps, questions, counts7, adv, ret, args):
    n = len(steps[0]["done"])
    t_len = len(steps)
    n_samp = n * t_len
    old_lp = torch.stack([s["lp"] for s in steps], dim=1).reshape(-1)              # [N*T] n-major
    acts = torch.stack([s["acts"] for s in steps], dim=1).reshape(-1, N_QUESTIONS)  # [N*T, 7]

    stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "grad_norm": 0.0}
    n_mb = 0
    for _epoch in range(args.epochs):
        perm = torch.randperm(n_samp)
        for start in range(0, n_samp, args.mb_size):
            mb = perm[start:start + args.mb_size]
            rows = []
            for k in mb:
                n_i, t_i = divmod(int(k), t_len)
                # 与 rollout 一字不差：rows_for_obs(完整 obs, 题面)，含图像
                rows.extend(rows_for_obs(steps[t_i]["obses"][n_i], questions[n_i]))
            batch = model.prepare(rows)
            c7 = counts7_of(batch, len(mb))
            if c7 != counts7:
                raise ValueError(f"minibatch 选项数与 rollout 不一致：{c7} vs {counts7}")
            hidden, logits = forward_hidden_logits(model, batch)
            values = step_value(value_head, hidden, len(mb))

            new_lp = joint_logprob(logits, counts7, acts[mb].to(logits.device))
            old = old_lp[mb].to(logits.device)
            ratio = torch.exp(new_lp - old)
            a = adv[mb].to(logits.device)
            clipped = torch.clamp(ratio, 1.0 - args.clip, 1.0 + args.clip)
            policy_loss = -torch.min(ratio * a, clipped * a).mean()
            # value head 拟合归一化单位的 GAE 回报 R（compute_gae 已把单步奖励标准化，
            # R 与 values 同单位、量级 O(1)），避免稠密奖励在 ~300 步累积到 8~30
            # 把新初始化的 value head 打爆。
            value_loss = F.mse_loss(values, ret[mb].to(logits.device))
            ent = joint_entropy(logits, counts7).mean()

            loss = policy_loss + args.vf_coef * value_loss - args.ent_coef * ent
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(
                list(model.readout.parameters()) + list(value_head.parameters()),
                args.max_grad_norm)
            opt.step()

            stats["policy_loss"] += float(policy_loss)
            stats["value_loss"] += float(value_loss)
            stats["entropy"] += float(ent)
            stats["grad_norm"] += float(gn)
            n_mb += 1
    return {k: v / max(n_mb, 1) for k, v in stats.items()}


def main():
    args = parse_args()
    tasks, scheme, n_bins, horizon = resolve_tasks_and_scheme(args)
    rotate = (len(tasks) > args.num_envs) if args.rotate_tasks is None else args.rotate_tasks
    if rotate:
        print(f"[setup] 任务数 {len(tasks)} > env 数 {args.num_envs}：每迭代轮换任务", flush=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model, value_head = load_rl_model(args.ckpt, args.device)
    n_readout = sum(p.numel() for p in model.readout.parameters())
    print(f"[setup] 设备 {model.device_name}；readout 可训参数 {n_readout:,}；backbone 已冻结",
          flush=True)

    envs = [make_env(tasks[i % len(tasks)], scheme, args, args.seed + i)
            for i in range(args.num_envs)]
    questions = [env.questions for env in envs]
    counts7 = None

    opt = torch.optim.Adam(
        [{"params": model.readout.parameters()},
         {"params": value_head.parameters()}],
        lr=args.lr)

    samples_per_iter = args.num_envs * args.rollout_steps
    n_iters = max(1, math.ceil(args.steps / samples_per_iter))
    log_path = Path(args.log or (Path(args.out) / "train_log.jsonl"))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[setup] 每迭代 {samples_per_iter} 决策步，共 {n_iters} 迭代，"
          f"日志 {log_path}", flush=True)

    config = {
        "method": "ppo",
        "base_checkpoint": str(Path(args.ckpt).resolve()),
        "tasks": tasks,
        "scheme_artifact": scheme,
        "n_bins": n_bins,
        "horizon": horizon,
        "action_space": "7 题联合动作：6 轴（各 n_bins 选项）+ 夹爪（3 选项），每题独立采样",
        "readout_only": True,
        "hyperparams": {
            "steps": args.steps, "rollout_steps": args.rollout_steps,
            "num_envs": args.num_envs, "lr": args.lr, "clip": args.clip,
            "gamma": args.gamma, "lam": args.lam, "ent_coef": args.ent_coef,
            "vf_coef": args.vf_coef, "temp": args.temp, "epochs": args.epochs,
            "mb_size": args.mb_size, "max_grad_norm": args.max_grad_norm,
            "seed": args.seed},
        "env": {"dense_reward": args.dense_reward, "dense_scale": args.dense_scale,
                "max_env_steps": args.max_env_steps,
                "libero_path": os.environ.get("LIBERO_PATH", "/root/autodl-tmp/LIBERO")},
        "rebuild": f"backbone 不变：DecisionModel(checkpoint='{args.ckpt}') 后 "
                   f"readout.load_state_dict(load_file('<out>/readout.safetensors'))；"
                   f"或直接加载 --merge-checkpoint 产出的目录。",
    }

    total_steps = 0
    try:
        model.eval()
        for it in range(n_iters):
            steps, counts7, v_end, roll_stats = rollout(
                model, value_head, envs, questions, counts7, args, tasks, rotate, it)
            adv, ret = compute_gae(steps, v_end, args)

            model.train()
            upd = update(model, value_head, opt, steps, questions, counts7, adv, ret, args)
            model.eval()

            total_steps += samples_per_iter
            line = {"iter": it + 1, "total_steps": total_steps, **roll_stats, **upd}
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
            print(f"[iter {it + 1}/{n_iters}] steps={total_steps} "
                  f"reward={roll_stats['mean_reward']:.4f} succ={roll_stats['success_rate']:.3f} "
                  f"pg={upd['policy_loss']:.4f} vf={upd['value_loss']:.4f} "
                  f"ent={upd['entropy']:.4f} |gn|={upd['grad_norm']:.3f}", flush=True)

            if args.save_every and (it + 1) % args.save_every == 0:
                save_rl_artifact(Path(args.out) / f"iter_{it + 1:06d}",
                                 model, value_head, config)
    finally:
        save_rl_artifact(args.out, model, value_head, config)
        if args.merge_checkpoint:
            merge_checkpoint(args.ckpt, args.merge_checkpoint, model, value_head)
        for env in envs:
            env.close()
        print(f"[done] 产物在 {args.out}（readout.safetensors + value_head.safetensors "
              f"+ rl_config.json）", flush=True)


if __name__ == "__main__":
    main()
