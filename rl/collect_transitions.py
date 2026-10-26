#!/usr/bin/env python3
"""采集「世界模型」用的转移数据。

从 LIBERO 里跑策略，记录 (state, action7, next_state, reward, done, success)，
存成 npz。用于训练 rl/world_model.py，以及评估想象 rollout 的误差。

action7 是 7 个离散选择（6 轴 bin 下标 0..n_bins-1 + 夹爪 0/1/2），
与世界模型训练时的"软动作"一一对应（软动作 = 同一套 bin 代表值的加权平均）。

用法（在训练机上）：
    python rl/collect_transitions.py \
        --ckpt ../ckpt_hf \
        --scheme ../train.jsonl.scheme.json \
        --bddl-dir <LIBERO bddl 目录> \
        --episodes 200 --out ./transitions.npz

策略：默认用 BC 模型的贪心选择；--random 时随机选（覆盖更多状态）。
[!] 未在真环境上验证（本地无 LIBERO），首次跑请先 --episodes 2 冒烟。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_libero import LiberoRLEnv  # noqa: E402
from rl_common import (counts7_of, forward_hidden_logits, load_rl_model,  # noqa: E402
                       rows_for_obs, to_env_action)
from world_model import load_scheme, scheme_fingerprint  # noqa: E402


def choose_actions(model, batch, counts7, rng, random_policy):
    """返回**选项下标**（0..c-1），不是有符号 bin。

    数据集里存的必须是与 scheme.reps 同构的下标（world_model.normalize_action 直接用它
    索引 reps）。要喂给 env.step 时再经 to_env_action() 转成有符号 bin —— 这两者不能混。
    """
    import torch
    if random_policy:
        return np.asarray([int(rng.integers(0, c)) for c in counts7], np.int64)
    with torch.no_grad():
        _h, logits = forward_hidden_logits(model, batch)
    return torch.stack([lg[:c].argmax() for lg, c in zip(logits, counts7)]).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="BC / RL 的 HF checkpoint 目录")
    ap.add_argument("--scheme", required=True, help="scheme 工件 JSON")
    ap.add_argument("--bddl-dir", default=None)
    ap.add_argument("--init-dir", default=None, help="LIBERO-Pro init 目录（可选）")
    ap.add_argument("--episodes", type=int, default=50,
                    help="总集数（按任务循环；--episodes-per-task 未给时用它）")
    ap.add_argument("--episodes-per-task", type=int, default=None,
                    help="每个任务采几集（给了就按 任务×集数 采，覆盖更均匀）")
    ap.add_argument("--max-steps", type=int, default=300, help="单集最大决策步")
    ap.add_argument("--device", default=None)
    ap.add_argument("--random", action="store_true", help="随机策略（覆盖更多状态）")
    ap.add_argument("--out", default="./transitions.npz")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    _reps, _n_bins, _horizon = load_scheme(args.scheme)
    scheme_fp = scheme_fingerprint(_reps, _horizon)
    env = LiberoRLEnv(bddl_files_dir=args.bddl_dir, scheme_artifact=args.scheme,
                      max_steps=args.max_steps, init_dir=args.init_dir,
                      dense_reward=False)

    model, _ = load_rl_model(args.ckpt, device=args.device, with_value_head=False)
    model.eval()

    bddl_dir = Path(args.bddl_dir or env.bddl_files_dir)
    tasks = sorted(f.stem for f in bddl_dir.glob("*.bddl"))
    if not tasks:
        raise SystemExit(f"bddl 目录为空：{bddl_dir}")
    if args.init_dir is None:
        print("[collect] [!] 没给 --init-dir：所有 episode 都是 seed-only 重置，"
              "采集分布与 LIBERO-Pro 评测分布不一致。", flush=True)

    # (episode, 任务) 列表：按任务循环 / 每任务固定集数
    if args.episodes_per_task:
        plan = [(ti, tx, j) for ti, tx in enumerate(tasks)
                for j in range(args.episodes_per_task)]
    else:
        plan = [(ep % len(tasks), tasks[ep % len(tasks)], ep // len(tasks))
                for ep in range(args.episodes)]
    S, A, S2, R, D, SUCC, TID, EID = [], [], [], [], [], [], [], []
    SM, SM2 = [], []
    ep_records = []
    counts7_ref = None

    for ep, (ti, task, k_in_task) in enumerate(plan):
        # 每集都用显式 set_init_state：env 的 _init_state 不随任务切换清空，
        # 不显式设置会把上一个任务的初始状态带过来（静默串味）。
        inits = []
        if args.init_dir:
            try:
                inits = env.load_inits(task)
            except (FileNotFoundError, ValueError) as exc:
                print(f"[collect] [!] {task}: 没有可用的 init 文件（{exc}）—— 该任务退化为 "
                      f"seed-only，采集分布与 LIBERO-Pro 评测不一致", flush=True)
        if inits:
            # apply_now=False：此刻 self._env 可能还是上一个任务的仿真器，
            # 立刻应用会把这个任务的 init 灌进旧 sim（见 env.set_init_state 注释）
            env.set_init_state(inits[k_in_task % len(inits)], apply_now=False)
        else:
            env.set_init_state(None)
        obs = env.reset(task, seed=args.seed + ep)
        questions = env.questions
        s, sm = env.world_state()
        done, n_steps, success, truncated = False, 0, False, False
        for t in range(args.max_steps):
            batch = model.prepare(rows_for_obs(obs, questions))
            c7 = counts7_of(batch, 1)
            if counts7_ref is None:
                counts7_ref = c7
            elif c7 != counts7_ref:
                raise SystemExit(f"选项数与首步不一致：{c7} vs {counts7_ref}")
            a = choose_actions(model, batch, c7, rng, args.random)
            # 存下标；喂给 env 时转成有符号 bin（env.step 要的是这个）
            obs, r, done, info = env.step(to_env_action(a, c7))
            s2, sm2 = env.world_state()
            S.append(s); A.append(a); S2.append(s2)
            SM.append(sm); SM2.append(sm2)
            R.append(float(r)); D.append(bool(done)); SUCC.append(bool(info.get("success")))
            TID.append(ti); EID.append(ep)
            s, sm = s2, sm2
            n_steps = t + 1
            if done:
                success = bool(info.get("success"))
                # env.step 的 done = terminated or truncated；两者在 info 里分开给，
                # 不要用"没成功 + 步数到顶"自己推 —— 成功与截断可能同时为真。
                truncated = bool(info.get("truncated", False))
                break
        ep_records.append({"episode": ep, "task": task, "task_id": ti,
                           "steps": n_steps, "done": bool(done), "success": success,
                           "truncated": truncated})
        if (ep + 1) % 10 == 0:
            print(f"[collect] {ep + 1}/{len(plan)} eps, {len(S)} transitions", flush=True)

    n_ep = len(ep_records)
    n_succ = sum(1 for e in ep_records if e["success"])
    n_trunc = sum(1 for e in ep_records if e["truncated"])
    ep_success = np.asarray([e["success"] for e in ep_records], bool)
    ep_trunc = np.asarray([e["truncated"] for e in ep_records], bool)
    ep_steps = np.asarray([e["steps"] for e in ep_records], np.int64)
    ep_task = np.asarray([e["task_id"] for e in ep_records], np.int64)
    # 逐集标签广播回每条转移：后面按 episode 分组做配对比较时要用
    succ_of_tr = ep_success[np.asarray(EID, np.int64)] if n_ep else np.zeros(0, bool)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)   # np.savez 不建目录
    np.savez_compressed(args.out,
                        states=np.asarray(S, np.float32), actions=np.asarray(A, np.int64),
                        next_states=np.asarray(S2, np.float32), rewards=np.asarray(R, np.float32),
                        dones=np.asarray(D, bool), successes=np.asarray(SUCC, bool),
                        state_masks=np.asarray(SM, np.float32),
                        next_state_masks=np.asarray(SM2, np.float32),
                        task_ids=np.asarray(TID, np.int64), episode_ids=np.asarray(EID, np.int64),
                        episode_success=ep_success, episode_truncated=ep_trunc,
                        episode_steps=ep_steps, episode_task=ep_task,
                        episode_success_of_transition=succ_of_tr,
                        tasks=np.asarray(tasks), schema_version=np.int64(2),
                        scheme_fp=np.str_(scheme_fp))
    meta = {"episodes": n_ep, "transitions": len(S),
            "success_rate": float(n_succ / max(n_ep, 1)),
            "success_episodes": int(n_succ),
            "truncated_episodes": int(n_trunc),
            "episodes_per_task": (args.episodes_per_task
                                  or len(plan) / max(len(tasks), 1)),
            "max_steps": int(args.max_steps),
            "mean_steps": float(ep_steps.mean()) if n_ep else 0.0,
            "schema_version": 2,
            "scheme": str(args.scheme), "scheme_fp": scheme_fp,
            "ckpt": str(args.ckpt), "random": bool(args.random),
            "episode_records": ep_records}
    Path(args.out).with_suffix(".meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[collect] done -> {args.out}  ({len(S)} transitions, "
          f"{n_succ}/{n_ep} success, {n_trunc} truncated)")


if __name__ == "__main__":
    main()
