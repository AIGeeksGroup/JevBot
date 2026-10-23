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
⚠️ 未在真环境上验证（本地无 LIBERO），首次跑请先 --episodes 2 冒烟。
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


def greedy_or_random(model, batch, counts7, questions, rng, random_policy):
    import torch
    with torch.no_grad():
        _h, logits = forward_hidden_logits(model, batch)
    if random_policy:
        acts = []
        start = 0
        for c in counts7:
            acts.append(int(rng.integers(0, c)))
            start += c
        return np.asarray(acts, np.int64)
    return to_env_action(
        torch.stack([lg[:c].argmax() for lg, c in zip(logits, counts7)]).cpu().numpy(),
        counts7,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="BC / RL 的 HF checkpoint 目录")
    ap.add_argument("--scheme", required=True, help="scheme 工件 JSON")
    ap.add_argument("--bddl-dir", default=None)
    ap.add_argument("--init-dir", default=None, help="LIBERO-Pro init 目录（可选）")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=300, help="单集最大决策步")
    ap.add_argument("--device", default=None)
    ap.add_argument("--random", action="store_true", help="随机策略（覆盖更多状态）")
    ap.add_argument("--out", default="./transitions.npz")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    env = LiberoRLEnv(bddl_files_dir=args.bddl_dir, scheme_artifact=args.scheme,
                      max_steps=args.max_steps, init_dir=args.init_dir,
                      dense_reward=False)

    model, _ = load_rl_model(args.ckpt, device=args.device, with_value_head=False)
    model.eval()

    bddl_dir = Path(args.bddl_dir or env.bddl_files_dir)
    tasks = sorted(f.stem for f in bddl_dir.glob("*.bddl"))
    if not tasks:
        raise SystemExit(f"bddl 目录为空：{bddl_dir}")

    S, A, S2, R, D, SUCC, TID, EID = [], [], [], [], [], [], [], []
    for ep in range(args.episodes):
        task = tasks[ep % len(tasks)]
        if args.init_dir:
            inits = env.load_inits(task)
            env.set_init_state(inits[ep % len(inits)])
        obs = env.reset(task, seed=args.seed + ep)
        questions = env.questions
        s, _m = env.world_state()
        for t in range(args.max_steps):
            batch = model.prepare(rows_for_obs(obs, questions))
            c7 = counts7_of(batch, 1)
            a = greedy_or_random(model, batch, c7, questions, rng, args.random)
            obs, r, done, info = env.step(to_env_action(a.reshape(1, -1), c7)[0]
                                          if a.ndim == 2 else a)
            s2, _m2 = env.world_state()
            S.append(s); A.append(a); S2.append(s2)
            R.append(float(r)); D.append(bool(done)); SUCC.append(bool(info.get("success")))
            TID.append(tasks.index(task)); EID.append(ep)
            s = s2
            if done:
                break
        if (ep + 1) % 10 == 0:
            print(f"[collect] {ep + 1}/{args.episodes} eps, {len(S)} transitions", flush=True)

    np.savez_compressed(args.out,
                        states=np.asarray(S, np.float32), actions=np.asarray(A, np.int64),
                        next_states=np.asarray(S2, np.float32), rewards=np.asarray(R, np.float32),
                        dones=np.asarray(D, bool), successes=np.asarray(SUCC, bool),
                        task_ids=np.asarray(TID, np.int64), episode_ids=np.asarray(EID, np.int64),
                        tasks=np.asarray(tasks))
    meta = {"episodes": args.episodes, "transitions": len(S),
            "success_rate": float(np.mean(SUCC)) if SUCC else 0.0,
            "scheme": str(args.scheme), "ckpt": str(args.ckpt), "random": bool(args.random)}
    Path(args.out).with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[collect] done -> {args.out}  ({len(S)} transitions, success {meta['success_rate']:.3f})")


if __name__ == "__main__":
    main()
