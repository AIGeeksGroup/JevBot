#!/usr/bin/env python3
"""把多个 collect_transitions.py 的分片合并成一份 npz。

为什么需要它：`collect_transitions.py` 每个分片的 episode_ids 都从 0 开始。
直接 concatenate 会让不同分片的 episode 重号，而出问题的地方是**逐集字段与 id 的
一一对应**：`episode_success` / `episode_steps` 这些逐集数组按分片累加后长度是
分片集数之和，而 episode_ids 的最大值仍只有单个分片的集数 —— 下游按 id 取标签
会越界或取错。另外 `rollout_error` 用"相邻转移 id 是否相同"判断 episode 边界，
重号 + 任意重排会让它把两个不同 episode 接成一条轨迹。

本脚本做三件事：
  1. episode_ids 按分片累加偏移（各分片最大值 +1）；
  2. task_ids 与 tasks 字符串同样去重编号（不同 suite 的任务名不会撞）；
  3. 校验所有分片的 scheme 指纹一致、各键形状一致 —— 不一致直接报错，不猜。

用法：
    python rl/merge_shards.py runs/p1/data/*.npz --out runs/p1/data/merged.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# 逐转移（长度 = 转移数）
PER_TRANSITION = ["states", "actions", "next_states", "rewards", "dones", "successes",
                  "state_masks", "next_state_masks", "task_ids", "episode_ids",
                  "episode_success_of_transition"]
# 逐集（长度 = 集数）
PER_EPISODE = ["episode_success", "episode_truncated", "episode_steps", "episode_task"]


def _remap_tasks(v, lut, shard):
    """把分片内的 task_id 映射到合并后的全局编号（查不到就报错，不猜）。"""
    v = np.asarray(v, np.int64)
    if v.size == 0:
        return v
    if v.min() < 0 or v.max() >= len(lut):
        raise SystemExit(f"{shard}: task_ids 越界 [{v.min()}, {v.max()}]，"
                         f"超出 tasks 列表长度 {len(lut)}")
    return lut[v]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shards", nargs="+", help="collect_transitions.py 产出的 npz 分片")
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-missing-episode-labels", action="store_true",
                    help="容忍旧分片缺少逐集字段（会补零，并打警告）")
    args = ap.parse_args()

    if len(args.shards) == 1:
        print("[merge] 只给了一个分片，仍然会重写一遍（episode/task 偏移为 0）")

    tr_chunks = {k: [] for k in PER_TRANSITION}
    ep_chunks = {k: [] for k in PER_EPISODE}
    tasks_out: list[str] = []
    name_to_gid: dict[str, int] = {}
    fps: set[str] = set()
    ep_off = 0
    missing_ep_labels: list[str] = []

    for shard in args.shards:
        d = np.load(shard, allow_pickle=True)
        if "scheme_fp" in d.files:
            fps.add(str(d["scheme_fp"]))

        n = len(d["states"])
        eid = d["episode_ids"].astype(np.int64)
        n_ep = int(eid.max()) + 1 if n else 0
        tid = d["task_ids"].astype(np.int64)
        n_task = int(tid.max()) + 1 if n else 0

        names = ([str(t) for t in d["tasks"]] if "tasks" in d.files
                 else [f"task{i}" for i in range(n_task)])
        if n_task > len(names):
            raise SystemExit(f"{shard}: task_ids 最大值 {n_task - 1} 超出 tasks 列表长度 {len(names)}")
        # 分片内的 task_id 是"该目录内第几个 bddl"，跨 suite 会撞；按**任务名**重新编号。
        # 必须按名字去重：同一个任务出现在两个 seed 分片里时，如果各给一个全局 id，
        # world_model --holdout-tasks 会把同一个物理任务的一半留在 train、一半留作 val，
        # 留出集就白做了。
        lut = np.empty(len(names), np.int64)
        for i, nm in enumerate(names):
            lut[i] = name_to_gid.setdefault(nm, len(name_to_gid))
        tasks_out = list(name_to_gid)

        for k in PER_TRANSITION:
            v = d[k]
            if k == "episode_ids":
                v = v.astype(np.int64) + ep_off
            elif k == "task_ids":
                v = _remap_tasks(v, lut, shard)
            tr_chunks[k].append(v)

        has_ep = all(k in d.files for k in PER_EPISODE)
        if has_ep:
            for k in PER_EPISODE:
                v = d[k]
                if k == "episode_task":
                    v = _remap_tasks(v, lut, shard)
                ep_chunks[k].append(v)
        else:
            missing_ep_labels.append(str(shard))
            n_labeled = len(d["episode_success"]) if "episode_success" in d.files else n_ep
            ep_chunks["episode_success"].append(np.zeros(n_labeled, bool))
            ep_chunks["episode_truncated"].append(np.zeros(n_labeled, bool))
            ep_chunks["episode_steps"].append(np.zeros(n_labeled, np.int64))
            ep_chunks["episode_task"].append(np.zeros(n_labeled, np.int64))

        ep_off += n_ep
        print(f"[merge] {Path(shard).name}: {n} transitions, {n_ep} eps, "
              f"{len(names)} tasks (累计 {len(name_to_gid)} 个唯一任务) "
              f"-> episode_ids 从 {ep_off - n_ep} 起")

    if missing_ep_labels and not args.allow_missing_episode_labels:
        raise SystemExit(
            f"这些分片没有逐集字段：{missing_ep_labels}。加 --allow-missing-episode-labels "
            f"会用全 0 补齐（逐集成功率统计会失真，但按 episode 切分仍然正确）。")
    if missing_ep_labels:
        print(f"[merge] [!] {len(missing_ep_labels)} 个分片缺逐集字段，已补 0：{missing_ep_labels}")

    if len(fps) > 1:
        raise SystemExit(f"分片的 scheme 指纹不一致：{sorted(fps)}。这些动作下标含义不同，"
                         f"不能合并 —— 同一批数据必须用同一份 --scheme 采。")
    if not fps:
        print("[merge] [!] 分片里都没有 scheme_fp（旧格式）：无法校验动作语义是否一致", flush=True)

    out = {k: np.concatenate(v, axis=0) for k, v in tr_chunks.items()}
    out.update({k: np.concatenate(v, axis=0) for k, v in ep_chunks.items()})
    if len(out["episode_success"]) != ep_off:
        raise SystemExit(f"逐集字段总数 {len(out['episode_success'])} 与 episode 偏移 {ep_off} 不符")
    out["tasks"] = np.asarray(tasks_out)
    out["schema_version"] = np.int64(2)
    if fps:
        out["scheme_fp"] = np.str_(sorted(fps)[0])

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **out)

    meta = {"shards": [str(s) for s in args.shards],
            "episodes": int(ep_off), "transitions": int(len(out["states"])),
            "tasks": tasks_out, "scheme_fp": sorted(fps)[0] if fps else None,
            "schema_version": 2,
            "success_rate": float(out["episode_success"].mean()) if ep_off else 0.0}
    Path(args.out).with_suffix(".meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[merge] done -> {args.out}  ({len(out['states'])} transitions, "
          f"{ep_off} eps, {len(tasks_out)} tasks)")


if __name__ == "__main__":
    main()
