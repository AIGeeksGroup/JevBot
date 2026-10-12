"""Jev 决策模型的 GRPO 微调 —— Stage 2 路线 B（操作手册 v2-2）。

- 粒度：readout-only —— 冻结 backbone，只训 255 路 readout（无 value head）。
- 动作空间：离散 7 题联合动作（6 轴 bins + 夹爪 3 选项），每题独立按温度采样。
- 算法：GRPO —— 每个决策步对同一 obs 采样 G 个动作（--group-size），各自在
  环境里执行，组内相对优势 (r − mean(r)) / (std(r) + eps)，policy gradient
  更新在 7 题联合对数概率上，加对参考 readout（本迭代更新前的策略，第一迭代
  就是 BC 检查点的 readout）的 KL 惩罚。
- 环境：本目录 env_libero.py 的 LiberoRLEnv
  （reset(task) -> obs；step(7 维 int) -> (obs, reward, done, info)）。

  环境没有 clone()，所以"同一 obs 分支 G 次"用【同种子 reset + 回放已走动作】
  实现（要求环境确定性；每集每步校验，不一致会打警告）。代价是每集 O(G·T²)
  次 env.step —— 给 env 加上状态 fork（clone）后应删掉回放，回到 O(G·T)。

⚠️ 状态：py_compile 通过；【未在真实 LIBERO 环境上验证过】。首次跑大概率要
配合调 rollout / 奖励 / 超参。GRPO 在文本 LLM 后训练里成熟，在 VLA 上验证少于
PPO —— 本脚本是方法对比。

用法（与操作手册 v2-2 一致）：
    python grpo_jev.py --ckpt ../ckpt_hf --out ./ckpt_rl_grpo --group-size 8 \
        --steps 50000 --lr 1e-4 --data ../data/libero
"""

from __future__ import annotations

import argparse
import json
import math
import os
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rl_common import (TaskEnvCache, counts7_of, forward_hidden_logits,
                       joint_entropy, joint_kl, joint_logprob, load_rl_model,
                       make_env, merge_checkpoint, resolve_tasks_and_scheme,
                       rows_for_obs, sample_actions, save_rl_artifact,
                       to_env_action)


def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="BC 阶段转出的 HF checkpoint 目录")
    ap.add_argument("--out", default="./ckpt_rl_grpo")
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
    ap.add_argument("--group-size", type=int, default=8,
                    help="GRPO 组大小 G：每个决策步对同一 obs 采样/执行的动作数（4~8）")
    ap.add_argument("--ep-len", type=int, default=40, help="每集最多多少决策步")
    ap.add_argument("--tasks-per-iter", type=int, default=4,
                    help="每迭代轮换几个任务（每个任务跑一集）")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--kl-coef", type=float, default=0.02, help="对参考 readout 的 KL 惩罚系数")
    ap.add_argument("--ent-coef", type=float, default=0.0)
    ap.add_argument("--temp", type=float, default=1.0,
                    help="rollout 采样温度（除在 logits 上）")
    ap.add_argument("--epochs", type=int, default=1, help="每个 buffer 更新几轮")
    ap.add_argument("--mb-size", type=int, default=64, help="更新 minibatch（决策步数）")
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--dense-reward", dest="dense_reward", action="store_true", default=True)
    ap.add_argument("--sparse-reward", dest="dense_reward", action="store_false",
                    help="关掉稠密距离项，只留成功奖励（注意：纯稀疏时组内优势会大量退化）")
    ap.add_argument("--dense-scale", type=float, default=1.0)
    ap.add_argument("--max-env-steps", type=int, default=300, help="env 单集最大决策步数")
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
    if args.group_size < 2:
        ap.error("--group-size 必须 ≥ 2（组内优势需要至少两个样本）")
    return args


# ----------------------------------------------------------------------------
# Rollout：每任务一集；每个决策步对同一 obs 采样 G 个动作并各自执行
# ----------------------------------------------------------------------------

def rollout_iter(model, tasks, task_questions, counts7, args, it,
                 trunk_cache, branch_cache):
    k = min(args.tasks_per_iter, len(tasks))
    offset = (it * k) % len(tasks)
    samples = []
    sum_r = 0.0
    n_succ = 0
    n_samp = 0
    n_ep = 0
    n_ep_succ = 0
    _img_checked = False       # 图像自检只做一次（见下方 obs_t 检查）

    for j in range(k):
        task = tasks[(offset + j) % len(tasks)]
        ep_seed = args.seed + it * 1024 + j
        trunk = trunk_cache.get(task)
        branch = branch_cache.get(task)
        questions = task_questions.get(task)
        if questions is None:
            questions = trunk.questions
            task_questions[task] = questions

        obs_t = trunk.reset(task, seed=ep_seed)
        # 启动自检（只做一次）：obs 必须带双视角图像（与 BC 训练一致）。缺图像会让
        #   RL 静默退化成 state-only，hidden 分布错配，策略学不出来。
        if not _img_checked:
            _n_img = len(obs_t.get("images") or [])
            print(f"[grpo] obs 图像数 = {_n_img}"
                  f"（BC 训练为双视角 2；0 表示缺图像，训练必然学坏）", flush=True)
            if _n_img == 0:
                raise RuntimeError(
                    "obs 没有图像（BC 训练是双视角）。RL 会在错配的输入分布上训练，"
                    "必须先在 env_libero._obs() 里把相机键名改对，或确认 env 已开渲染。")
            _img_checked = True
        trunk_acts = []        # 本集已执行的主干动作（回放前缀）
        warned = False
        last_success = False
        for t in range(args.ep_len):
            rows = rows_for_obs(obs_t, questions)
            batch = model.prepare(rows)
            c7 = counts7_of(batch, 1)
            if counts7 is not None and c7 != counts7:
                raise ValueError(f"rollout 选项数与首迭代不一致：{c7} vs {counts7}")
            counts7 = c7
            with torch.no_grad():
                _hidden, logits = forward_hidden_logits(model, batch)
                acts, lp = sample_actions(logits, counts7, 1, args.temp,
                                          groups=args.group_size)
            acts = acts.cpu()
            lp = lp.cpu()

            rs = np.zeros(args.group_size)
            dones = np.zeros(args.group_size, bool)
            succ_flags = np.zeros(args.group_size, bool)
            for g in range(args.group_size):
                # 分支：同种子 reset + 回放主干动作 → 复现同一 obs_t（要求确定性）
                obs_b = branch.reset(task, seed=ep_seed)
                for a in trunk_acts:
                    branch.step(a)
                if obs_b["state"] != obs_t["state"] and not warned:
                    warnings.warn(
                        f"[grpo] 回放假设不成立（任务 {task} 第 {t} 步）：分支 env 回放后"
                        f"状态与主干不一致 —— 环境不确定或种子失效，组内优势不可信。"
                        f"给 env 加 clone() 接口后应删掉回放。", stacklevel=2)
                    warned = True
                _obs2, r, done, info = branch.step(to_env_action(acts[g].numpy(), counts7))
                rs[g] = float(r)
                dones[g] = bool(done)
                if info.get("success"):
                    succ_flags[g] = True
                    last_success = True

            r_t = torch.as_tensor(rs, dtype=torch.float32)
            adv = (r_t - r_t.mean()) / (r_t.std() + 1e-8)   # 组内相对优势
            for g in range(args.group_size):
                # 存【完整 obs】（state + images），不是只有 state：update() 必须用
                # 与 rollout 完全相同的 rows 重建 minibatch，否则更新阶段的前向缺图像，
                # 和 rollout 的前向（带图像）落在两个输入分布上，梯度是错的。
                # _obs() 每次调用返回全新 dict（图像也是新的 PIL 对象），obs_t 在这
                # 之后只是被重绑定到新 obs，旧对象不会被改，引用安全；G 个样本共享
                # 同一个 obs 引用，内存 O(T) 而非 O(T·G)。
                samples.append({"obs": obs_t, "task": task,
                                "act": acts[g], "lp": lp[g], "adv": adv[g]})
            sum_r += float(rs.sum())
            n_succ += int(succ_flags.sum())
            n_samp += args.group_size

            pick = int(torch.argmax(r_t))   # 组内奖励最高的动作当主干继续走
            trunk_action = to_env_action(acts[pick].numpy(), counts7)
            if dones[pick]:
                break
            obs_t, _r, done, _info = trunk.step(trunk_action)
            trunk_acts.append(trunk_action)
            if done:
                break

        n_ep += 1
        n_ep_succ += int(last_success)

    stats = {"mean_reward": sum_r / max(n_samp, 1),
             "success_rate": n_succ / max(n_samp, 1),
             "episodes": n_ep,
             "episode_successes": n_ep_succ}
    return samples, counts7, stats


# ----------------------------------------------------------------------------
# 更新：policy gradient × 组内优势 + 对参考 readout 的 KL 惩罚
# ----------------------------------------------------------------------------

def update(model, ref_weight, opt, samples, task_questions, counts7, args):
    n_samp = len(samples)
    stats = {"pg_loss": 0.0, "kl": 0.0, "entropy": 0.0, "grad_norm": 0.0}
    n_mb = 0
    for _epoch in range(args.epochs):
        perm = torch.randperm(n_samp)
        for start in range(0, n_samp, args.mb_size):
            mb = perm[start:start + args.mb_size]
            rows = []
            for k in mb:
                s = samples[int(k)]
                # 与 rollout 一字不差：rows_for_obs(完整 obs, 题面)，含图像
                rows.extend(rows_for_obs(s["obs"], task_questions[s["task"]]))
            batch = model.prepare(rows)
            c7 = counts7_of(batch, len(mb))
            if c7 != counts7:
                raise ValueError(f"minibatch 选项数与 rollout 不一致：{c7} vs {counts7}")
            hidden, logits = forward_hidden_logits(model, batch)

            acts = torch.stack([samples[int(k)]["act"] for k in mb]).to(logits.device)
            adv = torch.stack([samples[int(k)]["adv"] for k in mb]).to(logits.device)
            old_lp = torch.stack([samples[int(k)]["lp"] for k in mb]).to(logits.device)
            ref_logits = F.linear(hidden, ref_weight)   # 参考 readout（本迭代更新前）

            new_lp = joint_logprob(logits, counts7, acts)
            ratio = torch.exp(new_lp - old_lp)
            pg = -(ratio * adv).mean()
            kl = joint_kl(logits, counts7, ref_logits).mean()
            ent = joint_entropy(logits, counts7).mean()

            loss = pg + args.kl_coef * kl - args.ent_coef * ent
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(
                list(model.readout.parameters()), args.max_grad_norm)
            opt.step()

            stats["pg_loss"] += float(pg)
            stats["kl"] += float(kl)
            stats["entropy"] += float(ent)
            stats["grad_norm"] += float(gn)
            n_mb += 1
    return {k: v / max(n_mb, 1) for k, v in stats.items()}


def main():
    args = parse_args()
    tasks, scheme, n_bins, horizon = resolve_tasks_and_scheme(args)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model, _ = load_rl_model(args.ckpt, args.device, with_value_head=False)
    n_readout = sum(p.numel() for p in model.readout.parameters())
    print(f"[setup] 设备 {model.device_name}；readout 可训参数 {n_readout:,}；"
          f"backbone 已冻结；无 value head", flush=True)

    max_tasks = args.tasks_per_iter + 2
    trunk_cache = TaskEnvCache(lambda task: make_env(task, scheme, args, args.seed),
                               max_tasks)
    branch_cache = TaskEnvCache(lambda task: make_env(task, scheme, args, args.seed),
                                max_tasks)
    task_questions: dict[str, list[dict]] = {}
    counts7 = None

    opt = torch.optim.Adam(model.readout.parameters(), lr=args.lr)

    samples_per_iter = (min(args.tasks_per_iter, len(tasks)) * args.ep_len
                        * args.group_size)
    n_iters = max(1, math.ceil(args.steps / samples_per_iter))
    log_path = Path(args.log or (Path(args.out) / "train_log.jsonl"))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[setup] 每迭代 ~{samples_per_iter} 决策步（{min(args.tasks_per_iter, len(tasks))} 任务 "
          f"× {args.ep_len} 步 × G={args.group_size}），共 {n_iters} 迭代，日志 {log_path}",
          flush=True)

    config = {
        "method": "grpo",
        "base_checkpoint": str(Path(args.ckpt).resolve()),
        "tasks": tasks,
        "scheme_artifact": scheme,
        "n_bins": n_bins,
        "horizon": horizon,
        "action_space": "7 题联合动作：6 轴（各 n_bins 选项）+ 夹爪（3 选项），每题独立采样",
        "readout_only": True,
        "hyperparams": {
            "steps": args.steps, "group_size": args.group_size,
            "ep_len": args.ep_len, "tasks_per_iter": args.tasks_per_iter,
            "lr": args.lr, "kl_coef": args.kl_coef, "ent_coef": args.ent_coef,
            "temp": args.temp, "epochs": args.epochs, "mb_size": args.mb_size,
            "max_grad_norm": args.max_grad_norm, "seed": args.seed},
        "env": {"dense_reward": args.dense_reward, "dense_scale": args.dense_scale,
                "max_env_steps": args.max_env_steps,
                "libero_path": os.environ.get("LIBERO_PATH", "/root/autodl-tmp/LIBERO")},
        "group_branch": "同种子 reset + 回放主干动作（env 无 clone，要求环境确定性）",
        "rebuild": f"backbone 不变：DecisionModel(checkpoint='{args.ckpt}') 后 "
                   f"readout.load_state_dict(load_file('<out>/readout.safetensors'))；"
                   f"或直接加载 --merge-checkpoint 产出的目录。",
    }

    total_steps = 0
    try:
        model.eval()
        for it in range(n_iters):
            ref_weight = model.readout.weight.detach().clone()   # 参考 = 本迭代更新前的 readout
            samples, counts7, roll_stats = rollout_iter(
                model, tasks, task_questions, counts7, args, it,
                trunk_cache, branch_cache)

            model.train()
            upd = update(model, ref_weight, opt, samples, task_questions, counts7, args)
            model.eval()

            total_steps += len(samples)
            line = {"iter": it + 1, "total_steps": total_steps, **roll_stats, **upd}
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
            print(f"[iter {it + 1}/{n_iters}] steps={total_steps} "
                  f"reward={roll_stats['mean_reward']:.4f} succ={roll_stats['success_rate']:.3f} "
                  f"pg={upd['pg_loss']:.4f} kl={upd['kl']:.4f} "
                  f"ent={upd['entropy']:.4f} |gn|={upd['grad_norm']:.3f}", flush=True)

            if args.save_every and (it + 1) % args.save_every == 0:
                save_rl_artifact(Path(args.out) / f"iter_{it + 1:06d}",
                                 model, None, config)
    finally:
        save_rl_artifact(args.out, model, None, config)
        if args.merge_checkpoint:
            merge_checkpoint(args.ckpt, args.merge_checkpoint, model, None)
        trunk_cache.close_all()
        branch_cache.close_all()
        print(f"[done] 产物在 {args.out}（readout.safetensors + rl_config.json）", flush=True)


if __name__ == "__main__":
    main()
