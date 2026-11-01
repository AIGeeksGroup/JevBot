#!/usr/bin/env python3
"""状态空间可微世界模型（Model-Based RL 的 P1 可行性验证件）。

学 f(s_t, a_t) -> s_{t+1}，s 是 env_libero.world_state() 的 13 维低维动力学状态：
    [eef_pos(3), eef_rotvec(3), gripper_open(1), obj_pos(3), goal_pos(3)]

为什么只在状态空间、不进像素：
  - 像素级世界模型在接触密集场景里误差极大、训练成本高；
  - 本实验的世界模型与小策略头均读取特权低维状态；迁回视觉 VLM 需要另做蒸馏。

模型结构：残差 MLP（预测 Δs，而不是 s'），集成 N 个成员给出不确定性。
  s' = s + f_i(s, a)

训练目标：对每个成员做 MSE(Δs_pred, Δs_true)，按 world_state 的 mask 加权
（缺失字段不参与损失，避免学假信号）。

P1 的判据（见 HANDOFF_TRAINING_v5_MBRL.md）：
  独立 episode 的 32 步开环终点误差：eef < 3cm、物体 < 5cm，且不发散。
  eval 同时报覆盖、接触/物体运动子集和动作对照；合成数据不能证明 P1。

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
from case_identity import episode_case_uids, row_case_uids
from action_context import CONTEXT_CONTRACT

STATE_DIM = 13
ACTION_DIM = 7          # 6 轴（动作单位）+ 1 夹爪（-1/0/+1）
MASK_DIM = 13
STATE_CONTRACT = "libero_single_relation_body_anchor_v1"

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
                 hidden=256, layers=3, n_models=5, dim_mask=None, history_mode="none"):
        super().__init__()
        self.n_models = n_models
        self.state_dim = state_dim
        self.action_dim = action_dim
        if history_mode not in ("none", "prev_action"):
            raise ValueError("history_mode must be none or prev_action")
        self.history_mode = history_mode
        nets = []
        for _ in range(n_models):
            seq = [nn.Linear(state_dim + action_dim * (2 if history_mode == "prev_action" else 1), hidden), nn.SiLU()]
            for _ in range(layers - 1):
                seq += [nn.Linear(hidden, hidden), nn.SiLU()]
            seq += [nn.Linear(hidden, state_dim)]
            nets.append(nn.Sequential(*seq))
        self.nets = nn.ModuleList(nets)
        dm = torch.ones(state_dim) if dim_mask is None else torch.as_tensor(dim_mask, dtype=torch.float32)
        self.register_buffer("dim_mask", dm)

    def inputs(self, s, a, previous_action=None):
        if self.history_mode == "prev_action":
            if previous_action is None or previous_action.shape != a.shape:
                raise ValueError("history world model requires previous_action with the same shape as action")
            return torch.cat([s, previous_action, a], dim=-1)
        return torch.cat([s, a], dim=-1)

    def forward(self, s, a, *, previous_action=None):
        """s:[B,S] a:[B,A] -> delta:[B,N,S]"""
        x = self.inputs(s, a, previous_action)
        d = torch.stack([net(x) for net in self.nets], dim=1)
        return d * self.dim_mask.to(d.dtype)

    def step(self, s, a, member: int | None = None, requires_grad: bool = False, *, previous_action=None):
        """推进一步。s:[B,S] a:[B,A] -> [B,S]

        requires_grad=True 时**不**进 no_grad —— MBRL 的 BPTT 必须靠它把梯度
        从 reward 传回动作（进而传回策略头）。默认 False（推理/评估更省）。
        注意：模型参数本身可以冻结，冻结不影响计算图穿过它。
        """
        if requires_grad:
            d = self.forward(s, a, previous_action=previous_action)
            d = d.mean(dim=1) if member is None else d[:, member]
            return s + d
        with torch.no_grad():
            d = self.forward(s, a, previous_action=previous_action)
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
    a_idx = np.asarray(a_idx)
    if a_idx.dtype.kind not in "iu":
        raise ValueError("动作必须是整数选项下标，不能把浮点动作静默取整")
    a_idx = a_idx.astype(np.int64)
    if horizon <= 0 or not np.isfinite(reps).all():
        raise ValueError("horizon 必须为正，reps 必须有限")
    n_bins = reps.shape[1]
    if a_idx.ndim != 2 or a_idx.shape[1] != ACTION_DIM:
        raise ValueError(f"a_idx 形状应为 [N,{ACTION_DIM}]，得到 {a_idx.shape}")
    if not len(a_idx):
        raise ValueError("动作数据为空")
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
    if n_bins < 3 or n_bins % 2 != 1 or reps.shape != (6, n_bins) or not np.isfinite(reps).all():
        raise SystemExit(f"scheme.reps 形状 {reps.shape} 与 n_bins={n_bins} 不符（应为 (6, {n_bins})）")
    if horizon <= 0:
        raise SystemExit(f"scheme.horizon 必须为正，得到 {horizon}")
    return reps, n_bins, horizon


def load_npz(path):
    d = read_arrays(path, ("states", "actions", "next_states", "rewards", "dones", "successes"))
    n = len(d["states"])
    for key in ("states", "next_states"):
        if d[key].shape != (n, STATE_DIM):
            raise ValueError(f"{key} 必须为 [N,{STATE_DIM}]")
    for key in ("rewards", "dones", "successes"):
        if d[key].shape != (n,):
            raise ValueError(f"{key} 必须为 [N]")
    if n == 0:
        raise ValueError("数据没有转移")
    if d["actions"].shape != (n, ACTION_DIM) or d["actions"].dtype.kind not in "iu":
        raise ValueError("actions 必须为 [N,7] 整数选项下标")
    return (d["states"].astype(np.float32), d["actions"].astype(np.int64),
            d["next_states"].astype(np.float32), d["rewards"].astype(np.float32),
            d["dones"].astype(bool), d["successes"].astype(bool))


def read_arrays(path, keys=None):
    """Transition archives contain numeric/unicode arrays, never pickled objects."""
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in (data.files if keys is None else keys) if key in data.files}


def load_data_contract(path):
    d = read_arrays(path, ("schema_version", "state_contract", "goal_specs_json", "tasks", "scheme_fp", "data_source"))
    return {"schema_version": int(d.get("schema_version", 0)),
            "state_contract": str(d["state_contract"]) if "state_contract" in d else None,
            "goal_specs": json.loads(str(d.get("goal_specs_json", "{}"))),
            "tasks": [str(t) for t in d.get("tasks", [])],
            "scheme_fp": str(d["scheme_fp"]) if "scheme_fp" in d else None,
            "data_source": str(d["data_source"]) if "data_source" in d else None}


def data_fingerprint(path):
    """Content identity, independent of ZIP timestamps/compression/key order."""
    digest = hashlib.sha256()
    for key, value in sorted(read_arrays(path).items()):
        if key == "goal_specs_json":
            value = np.asarray(json.dumps(json.loads(str(value)), sort_keys=True, separators=(",", ":")))
        value = np.ascontiguousarray(value)
        digest.update(json.dumps([key, str(value.dtype), list(value.shape)]).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def validate_data_contract(path, allow_legacy=False):
    contract = load_data_contract(path)
    if contract["schema_version"] != 3 or contract["state_contract"] != STATE_CONTRACT:
        if not allow_legacy:
            raise SystemExit("需要 schema3 的独立初态、mask 和目标语义数据；旧/合成数据只能显式 --allow-legacy-data 作技术诊断")
        return contract
    d = read_arrays(path)
    required = ("state_masks", "next_state_masks", "episode_ids", "episode_uids", "task_ids")
    if any(k not in d for k in required):
        raise SystemExit(f"schema3 缺少字段：{[k for k in required if k not in d]}")
    if len(contract["tasks"]) != 1 or set(contract["goal_specs"]) != set(contract["tasks"]):
        raise SystemExit("本轮只支持一个任务及其唯一 goal_spec；不同目标不能混训")
    spec = contract["goal_specs"][contract["tasks"][0]]
    if (not isinstance(spec, dict) or str(spec.get("predicate", "")).lower() not in ("on", "in")
            or not spec.get("object") or not spec.get("target") or spec.get("object") == spec.get("target")
            or spec.get("target_kind") not in ("object", "site")):
        raise SystemExit("goal_spec 必须标明唯一 On/In 的 object、target 及 object/site 目标类型")
    offset = np.asarray(spec.get("goal_offset", []), dtype=float)
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise SystemExit("goal_spec.goal_offset 必须为有限米制三维向量")
    if not np.all(d["task_ids"] == 0):
        raise SystemExit("单任务 task_ids 必须全部为 0")
    if contract["scheme_fp"] is None:
        raise SystemExit("schema3 缺少 scheme_fp")
    eids = d["episode_ids"]
    if not len(eids) or eids.dtype.kind not in "iu" or eids.shape != (len(d["states"]),) or np.any(eids < 0):
        raise SystemExit("episode_ids 必须为逐转移的非负整数")
    uids = np.asarray(d["episode_uids"]).astype(str)
    if uids.ndim != 1 or len(uids) != int(eids.max()) + 1 or len(set(uids)) != len(uids):
        raise SystemExit("episode_uids 必须覆盖逐集索引，每条 rollout 的 UID 必须唯一")
    if not np.array_equal(np.unique(eids), np.arange(len(uids))) or any(not u for u in uids):
        raise SystemExit("episode_ids 必须稠密编号，episode_uids 不能为空")
    runs = eids[np.r_[True, eids[1:] != eids[:-1]]]
    if len(runs) != len(uids):
        raise SystemExit("同一 episode 的转移必须连续排列，不能交错或断开")
    cases = episode_case_uids(d)
    if cases.shape != uids.shape:
        raise SystemExit("case_uids 必须与逐集 episode_uids 对齐")
    if "collection_phase" in d:
        phase = d["collection_phase"]
        if phase.shape != eids.shape or phase.dtype.kind not in "iu" or not np.isin(phase, [0, 1, 2]).all():
            raise SystemExit("collection_phase 必须为逐转移整数：0policy/1perturb/2recovery")
        if (phase > 0).any() and "recovery_spec_json" not in d:
            raise SystemExit("扰动/恢复数据必须保留 recovery_spec_json")
    if "recovery_spec_json" in d:
        if not isinstance(json.loads(str(d["recovery_spec_json"])), dict):
            raise SystemExit("recovery_spec_json 必须是 JSON 对象")
    for eid in np.unique(eids):
        rows = np.flatnonzero(eids == eid)
        if len(rows) > 1 and np.asarray(d["dones"])[rows[:-1]].any():
            raise SystemExit("done 后仍有同一 episode 的转移")
        anchor = np.asarray(d["states"])[rows[0], 10:13]
        for key in ("states", "next_states"):
            masks = d["state_masks" if key == "states" else "next_state_masks"]
            valid = (masks[rows, 10:13] > .5).all(axis=1)
            if valid.any() and not np.allclose(d[key][rows[valid], 10:13], anchor, atol=1e-6):
                raise SystemExit("state_contract 要求 goal 在 episode 中固定，数据却发生漂移")
    return contract


def episode_uids_for_rows(path, rows):
    """Exposure is by physical case, even when many rollouts share that case."""
    d = read_arrays(path, ("episode_uids", "case_uids", "episode_ids"))
    if "episode_uids" not in d or "episode_ids" not in d:
        return []
    return sorted(set(map(str, row_case_uids(d)[rows])))


def calibration_episode_uids(path):
    d = read_arrays(path, ("calibration_episode_uids",))
    values = np.asarray(d.get("calibration_episode_uids", []))
    if values.ndim != 1 or any(not str(v) for v in values):
        raise SystemExit("calibration_episode_uids 必须为一维非空 UID 字符串数组")
    return sorted(set(map(str, values)))


def clean_states(path, states, next_states, allow_legacy=False):
    d = read_arrays(path, ("state_masks", "next_state_masks"))
    if "state_masks" not in d or "next_state_masks" not in d:
        if not allow_legacy:
            raise SystemExit("缺少逐转移 state_masks/next_state_masks")
        sm = infer_mask(states)
        nm = infer_mask(next_states)
    else:
        sm, nm = d["state_masks"], d["next_state_masks"]
    for key, mask, values in (("state_masks", sm, states), ("next_state_masks", nm, next_states)):
        if mask.shape != values.shape or not np.isfinite(mask).all() or not np.isin(mask, [0, 1]).all():
            raise SystemExit(f"{key} 必须是与状态同形的 0/1 掩码")
        if not np.isfinite(values[mask > 0.5]).all():
            raise SystemExit(f"{key} 标为有效的状态含 NaN/Inf")
    # Missing entries must not contaminate other, observed coordinates through the MLP.
    return (np.where(sm > .5, states, 0).astype(np.float32),
            np.where(nm > .5, next_states, 0).astype(np.float32), sm * nm)


def load_episode_ids(path):
    """episode_ids（可选）。多步 rollout 评估必须知道哪些转移是同一条轨迹上的连续步，
    否则会把不相邻的样本当成"滚了 k 步"，误差没有意义。"""
    d = read_arrays(path, ("episode_ids",))
    if "episode_ids" not in d:
        return None
    return d["episode_ids"].astype(np.int64)


def sample_rows(pool, episode_ids, size, rng, mode="transition", replace=False):
    """Sample legal rows without changing the pool itself.

    ``transition`` preserves the historical row/window-uniform behavior. In
    ``episode`` mode an eligible episode is selected uniformly first and a row
    from that episode is selected uniformly second. Sampling with replacement
    is intentional there: it keeps the optimizer-update budget fixed while
    preventing long timeout episodes from dominating an epoch.
    """
    pool = np.asarray(pool, np.int64)
    if size < 0 or (size and not len(pool)):
        raise ValueError("sample size must be non-negative and the pool non-empty")
    if mode not in ("transition", "episode", "case"):
        raise ValueError(f"unknown sampling mode: {mode}")
    if size == 0:
        return np.empty(0, np.int64)
    if mode == "transition":
        if not replace and size > len(pool):
            raise ValueError("cannot sample more transitions than the pool without replacement")
        return np.asarray(rng.choice(pool, size=size, replace=replace), np.int64)
    eids = np.asarray(episode_ids)
    if eids.ndim != 1 or pool.max() >= len(eids):
        raise ValueError("episode_ids do not cover the sampling pool")
    eligible = np.unique(eids[pool])
    rows_by_episode = {eid: pool[eids[pool] == eid] for eid in eligible}
    chosen_episodes = rng.choice(eligible, size=size, replace=True)
    return np.asarray([rng.choice(rows_by_episode[eid]) for eid in chosen_episodes], np.int64)


def load_masks(path):
    """采集时存的逐样本可用性掩码（可选）。

    有就用真实的 mask；没有才退回 infer_mask 的"整列恒为 0"启发式 —— 后者会把
    "某些 episode 缺失 obj/goal 的 0"当成真值，世界模型和奖励都会学到假信号。
    """
    d = read_arrays(path, ("state_masks", "next_state_masks"))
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
    d = read_arrays(path, ("state_masks",))
    if "state_masks" not in d:
        return None
    return d["state_masks"].astype(np.float32)


def load_task_ids(path):
    d = read_arrays(path, ("task_ids",))
    if "task_ids" not in d:
        return None
    return d["task_ids"].astype(np.int64)


def load_scheme_fp(path):
    """采集时写进 npz 的 scheme 指纹（旧数据没有，返回 None）。"""
    d = read_arrays(path, ("scheme_fp",))
    if "scheme_fp" not in d:
        return None
    return str(d["scheme_fp"])


def make_split(n, episode_ids, task_ids, val_frac, seed, split_by="episode", holdout_tasks=0, *, case_ids=None):
    """切 train/val，返回 (tr_idx, val_idx, split_desc)。

    默认**按 episode 切**：随机按 transition 切会让同一条轨迹的相邻步同时落进
    train 和 val，val 误差被严重低估（几乎等于在 train 上评估）。
    """
    if not 0 < val_frac < 1 or n < 2 or holdout_tasks < 0:
        raise SystemExit("切分要求 0 < val_frac < 1、至少两条转移及非负 holdout_tasks")
    for name, ids in (("episode_ids", episode_ids), ("task_ids", task_ids)):
        if ids is not None and (np.asarray(ids).shape != (n,) or np.asarray(ids).dtype.kind not in "iu"):
            raise SystemExit(f"{name} 必须是 [N] 整数")
    if split_by == "episode" and episode_ids is None:
        raise SystemExit("episode 切分缺少 episode_ids；禁止静默退回随机 transition 切分")
    if holdout_tasks and (task_ids is None or len(np.unique(task_ids)) <= holdout_tasks):
        raise SystemExit("holdout_tasks 需要明确 task_ids，且必须留下至少一个训练任务")
    rng = np.random.default_rng(seed + 991)
    if case_ids is not None:
        case_ids = np.asarray(case_ids).astype(str)
        if case_ids.shape != (n,) or any(not v for v in case_ids):
            raise SystemExit("case_ids 必须为逐转移的非空 case UID")
        if split_by == "transition":
            raise SystemExit("重复初态数据禁止 transition 拆分；必须按 case 分组")
        # Group all repeated/recovery rollouts of the same physical initial state.
        if not holdout_tasks:
            cases = np.unique(case_ids)
            if len(cases) < 2:
                raise SystemExit("至少需要两个独立 case 才能拆 train/val")
            rng.shuffle(cases)
            count = min(len(cases) - 1, max(1, int(len(cases) * val_frac)))
            hold = cases[:count]
            mask = np.isin(case_ids, hold)
            return np.flatnonzero(~mask), np.flatnonzero(mask), {"by": "case", "val_cases": sorted(hold.tolist())}
    if holdout_tasks:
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
        if len(ue) < 2:
            raise SystemExit("至少需要两个独立 episode 才能拆 train/val")
        n_val_ep = min(len(ue) - 1, max(1, int(len(ue) * val_frac)))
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


def split_from_case_plan(path, case_ids, contract):
    """Honor a frozen original-case partition after recovery data are appended."""
    payload = Path(path).read_bytes()
    plan = json.loads(payload)
    if plan.get("schema") != "jevbot-recovery-case-plan-v1":
        raise SystemExit("case-plan schema 不受支持")
    task = contract["tasks"][0] if len(contract["tasks"]) == 1 else None
    if (plan.get("task") != task or plan.get("state_contract") != contract["state_contract"]
            or plan.get("scheme_fp") != contract["scheme_fp"]
            or plan.get("goal_spec") != contract["goal_specs"].get(task)):
        raise SystemExit("case-plan 的 task/state_contract/scheme/goal 与数据不同")
    groups = {}
    boundary = plan.get("sealed_init_start", 40)
    if not isinstance(boundary, int) or boundary < 1:
        raise SystemExit("case-plan sealed_init_start 必须为正整数")
    for name in ("train", "validation"):
        entries = plan.get(name)
        if not isinstance(entries, list) or not entries:
            raise SystemExit(f"case-plan 缺 {name} case 清单")
        values = []
        for entry in entries:
            if (not isinstance(entry, dict) or not isinstance(entry.get("case_uid"), str)
                    or not entry["case_uid"] or not isinstance(entry.get("init_idx"), int)
                    or not 0 <= entry["init_idx"] < boundary or not isinstance(entry.get("seed"), int)):
                raise SystemExit(f"case-plan {name} 的 case/init/seed 无效或使用封存初态")
            values.append(entry["case_uid"])
        if len(set(values)) != len(values):
            raise SystemExit(f"case-plan {name} 有重复 case UID")
        groups[name] = set(values)
    if groups["train"] & groups["validation"]:
        raise SystemExit("case-plan train/validation 的 physical case 重叠")
    cases = np.asarray(case_ids).astype(str)
    unknown = set(cases) - groups["train"] - groups["validation"]
    if unknown:
        raise SystemExit(f"数据包含 case-plan 外的未知 case：{sorted(unknown)}")
    tr = np.flatnonzero(np.isin(cases, list(groups["train"])))
    val = np.flatnonzero(np.isin(cases, list(groups["validation"])))
    if not len(tr) or not len(val):
        raise SystemExit("case-plan 划分后 train/validation 必须都有数据")
    return tr, val, {"by": "case", "case_plan_sha256": hashlib.sha256(payload).hexdigest(),
                     "train_cases": sorted(groups["train"]), "val_cases": sorted(groups["validation"]),
                     "missing_plan_cases": sorted((groups["train"] | groups["validation"]) - set(cases))}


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
    args.rollout_horizon = getattr(args, "rollout_horizon", 1)
    args.rollout_coef = getattr(args, "rollout_coef", 1.0)
    args.position_weight = getattr(args, "position_weight", 1.0)
    args.sampling_mode = getattr(args, "sampling_mode", "transition")
    args.history_mode = getattr(args, "history_mode", "none")
    for name in ("epochs", "batch_size", "hidden", "layers", "n_models"):
        if getattr(args, name) < 1:
            raise SystemExit(f"{name} 必须为正")
    if args.lr <= 0 or not np.isfinite(args.lr):
        raise SystemExit("lr 必须为有限正数")
    if args.rollout_horizon < 1 or args.rollout_coef < 0 or not np.isfinite(args.rollout_coef):
        raise SystemExit("rollout-horizon 必须 >=1，rollout-coef 必须为有限非负数")
    if args.position_weight <= 0 or not np.isfinite(args.position_weight):
        raise SystemExit("position-weight 必须为有限正数")
    if args.sampling_mode not in ("transition", "episode", "case"):
        raise SystemExit("sampling-mode 必须是 transition/episode/case")
    contract = validate_data_contract(args.data, getattr(args, "allow_legacy_data", False))
    S, A_idx, S2, R, D, SUCC = load_npz(args.data)
    S, S2, mask = clean_states(args.data, S, S2, getattr(args, "allow_legacy_data", False))
    identity = data_fingerprint(args.data)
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
    arrays = read_arrays(args.data, ("episode_uids", "case_uids", "episode_ids"))
    case_ids = row_case_uids(arrays) if "episode_uids" in arrays else np.asarray(eids).astype(str)
    if getattr(args, "case_plan", None):
        if args.holdout_tasks or args.split_by == "transition":
            raise SystemExit("--case-plan 不能与其他拆分方式混用")
        tr, val, split = split_from_case_plan(args.case_plan, case_ids, contract)
    else:
        tr, val, split = make_split(n, eids, tids, args.val_frac, args.seed,
                                    args.split_by, args.holdout_tasks,
                                    case_ids=case_ids if "case_uids" in arrays else None)
    if set(case_ids[tr]) & set(case_ids[val]):
        raise SystemExit("train/val 共享 physical case；必须按 case 分组")
    from action_context import previous_action_features
    previous = previous_action_features(A_idx, eids, reps, horizon)
    sampling_ids = case_ids if args.sampling_mode == "case" else eids
    calibration_uids = calibration_episode_uids(args.data)
    if set(calibration_uids) & set(episode_uids_for_rows(args.data, val)):
        raise SystemExit("用于校准 goal_offset 的 episode UID 不能进入验证集；请独立保留校准初态")
    exposed_uids = sorted(set(episode_uids_for_rows(args.data, tr)) | set(calibration_uids))
    print(f"[wm] split={split['by']} train={len(tr)} val={len(val)}", flush=True)
    print(f"[wm] sampling={args.sampling_mode}", flush=True)

    torch.manual_seed(args.seed)
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = ResidualEnsemble(hidden=args.hidden, layers=args.layers,
                             n_models=args.n_models, history_mode=args.history_mode).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    # Validation statistics must never decide model dimensions/preprocessing.
    dim_valid = (mask[tr].sum(axis=0) > 0).astype(np.float32)
    if contract["state_contract"] == STATE_CONTRACT:
        dim_valid[10:13] = 0.0  # episode-fixed anchor is an input, not a learned moving target
    if not mask[tr].sum() or not mask[val].sum():
        raise SystemExit("train/val 没有任何有效状态坐标")
    if not dim_valid.all():
        print(f"[wm] 不预测的维度（dim_mask=0）：{np.where(dim_valid == 0)[0].tolist()}", flush=True)
    model.dim_mask.copy_(torch.from_numpy(dim_valid))
    target = S2 - S
    loss_weight_np = np.ones(STATE_DIM, np.float32)
    loss_weight_np[np.r_[0:3, 7:10]] = args.position_weight
    loss_weight = torch.from_numpy(loss_weight_np).to(dev)

    tr_lengths = trajectory_lengths(S, S2, eids, D, mask, pool=tr)
    val_lengths = trajectory_lengths(S, S2, eids, D, mask, pool=val)
    tr_windows = np.asarray(tr)[tr_lengths[np.asarray(tr)] >= args.rollout_horizon]
    val_windows = np.asarray(val)[val_lengths[np.asarray(val)] >= args.rollout_horizon]
    if args.rollout_horizon > 1 and (not len(tr_windows) or not len(val_windows)):
        raise SystemExit(
            f"rollout-horizon={args.rollout_horizon} 没有完整的 train/val 窗口："
            f"train={len(tr_windows)} val={len(val_windows)}")
    if args.rollout_horizon > 1:
        print(f"[wm] open-loop train H={args.rollout_horizon}: "
              f"train_windows={len(tr_windows)} val_windows={len(val_windows)} "
              f"coef={args.rollout_coef}", flush=True)

    def batch(idx):
        return (torch.from_numpy(S[idx]).to(dev), torch.from_numpy(A[idx]).to(dev),
                torch.from_numpy(target[idx]).to(dev), torch.from_numpy(mask[idx]).to(dev))

    def open_loop_loss(starts):
        """Teacher-free recorded-action rollout loss for every ensemble member."""
        starts = np.asarray(starts, np.int64)
        state = torch.from_numpy(S[starts]).to(dev)[:, None, :].expand(
            -1, model.n_models, -1).clone()
        prev = torch.from_numpy(previous[starts]).to(dev)
        numerator = torch.zeros((), device=dev)
        denominator = torch.zeros((), device=dev)
        for k in range(args.rollout_horizon):
            idx = starts + k
            action = torch.from_numpy(A[idx]).to(dev)
            predicted = []
            for member, net in enumerate(model.nets):
                x = model.inputs(state[:, member, :], action, prev)
                predicted.append(state[:, member, :] + net(x) * model.dim_mask)
            state = torch.stack(predicted, dim=1)
            prev = action  # next context is the action just applied, not future recorded input
            truth = torch.from_numpy(S2[idx]).to(dev)[:, None, :]
            valid = torch.from_numpy(mask[idx]).to(dev)[:, None, :] * loss_weight
            numerator = numerator + (((state - truth) ** 2) * valid).sum()
            denominator = denominator + valid.sum() * model.n_models
        return numerator / denominator.clamp_min(1)

    best_val = float("inf")
    wrote = False
    for ep in range(args.epochs):
        model.train()
        epoch_rng = np.random.default_rng(args.seed + ep)
        if args.sampling_mode == "transition":
            order_rows = tr[epoch_rng.permutation(len(tr))]
        else:
            order_rows = sample_rows(tr, sampling_ids, len(tr), epoch_rng, mode=args.sampling_mode)
        tot = 0.0
        for i in range(0, len(order_rows), args.batch_size):
            idx = order_rows[i:i + args.batch_size]
            s, a, y, m = batch(idx)
            pred = model(s, a, previous_action=torch.from_numpy(previous[idx]).to(dev))
            # 除以 n_models：报告的 loss 才是"每个成员的 MSE"，能直接对 P1 的
            # 「obj 误差 < 10mm」比较；否则集成数一改阈值就漂。
            weighted_mask = m[:, None, :] * loss_weight
            one_loss = (((pred - y[:, None, :]) ** 2) * weighted_mask).sum() \
                / (weighted_mask.sum().clamp_min(1) * model.n_models)
            if args.rollout_horizon > 1 and args.rollout_coef > 0:
                starts = sample_rows(
                    tr_windows, sampling_ids, min(args.batch_size, len(tr_windows)),
                    np.random.default_rng(args.seed * 100000 + ep * 1000 + i),
                    mode=args.sampling_mode, replace=False)
                rollout_loss = open_loop_loss(starts)
            else:
                rollout_loss = torch.zeros((), device=dev)
            loss = one_loss + args.rollout_coef * rollout_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.detach()) * len(idx)
        sched.step()

        model.eval()
        numerator = denominator = 0.0
        with torch.no_grad():
            for i in range(0, len(val), args.batch_size):
                s, a, y, m = batch(val[i:i + args.batch_size])
                pred = model(s, a, previous_action=torch.from_numpy(previous[val[i:i + args.batch_size]]).to(dev))
                weighted_mask = m[:, None, :] * loss_weight
                numerator += float((((pred - y[:, None, :]) ** 2) * weighted_mask).sum())
                denominator += float(weighted_mask.sum()) * model.n_models
        vloss = numerator / max(denominator, 1)
        if args.rollout_horizon > 1 and args.rollout_coef > 0:
            with torch.no_grad():
                val_open_loop = float(open_loop_loss(val_windows))
        else:
            val_open_loop = 0.0
        selection_loss = vloss + args.rollout_coef * val_open_loop
        if selection_loss < best_val:
            best_val = selection_loss
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(),
                        "config": {"hidden": args.hidden, "layers": args.layers,
                                   "n_models": args.n_models, "state_dim": STATE_DIM,
                                   "action_dim": ACTION_DIM,
                                   "dim_mask": model.dim_mask.detach().cpu().tolist(),
                                   "scheme_fp": fp,
                                   "rollout_horizon": args.rollout_horizon,
                                   "rollout_coef": args.rollout_coef,
                                   "position_weight": args.position_weight,
                                   "sampling_mode": args.sampling_mode,
                                    "history_mode": args.history_mode,
                                    "action_context_contract": CONTEXT_CONTRACT,
                                   "one_step_train_pool": int(len(tr)),
                                   "rollout_train_pool": int(len(tr_windows)),
                                   "updates_per_epoch": int(np.ceil(len(tr) / args.batch_size))},
                        "split": split,
                         "case_plan_sha256": split.get("case_plan_sha256"),
                        "data_identity": identity,
                        "data_contract": contract,
                        "train_idx": torch.from_numpy(np.asarray(tr, np.int64)),
                        "val_idx": torch.from_numpy(np.asarray(val, np.int64)),
                        "train_episode_uids": exposed_uids,
                         "train_case_uids": exposed_uids,
                         "val_case_uids": sorted(set(map(str, case_ids[val]))),
                        "best_val": best_val,
                        "best_one_step_val": vloss,
                        "best_open_loop_val": val_open_loop}, args.out)
            wrote = True
        print(f"[wm] epoch {ep + 1}/{args.epochs} train {tot / max(len(tr), 1):.6e} "
              f"val1 {vloss:.6e} valH {val_open_loop:.6e} select {selection_loss:.6e} "
              f"best {best_val:.6e}", flush=True)
    if wrote:
        print(f"[wm] saved -> {args.out}  (best_val {best_val:.6e})")
    else:
        raise SystemExit(
            f"[wm] 一次都没有保存：{args.epochs} 个 epoch 里 val loss 从未改善"
            f"（或为 NaN）。{args.out} 里可能是上一轮的旧文件 —— 不要拿去评估。")


def load_model(path, device):
    ck = torch.load(path, map_location=device, weights_only=True)
    c = ck["config"]
    if c.get("action_context_contract", CONTEXT_CONTRACT) != CONTEXT_CONTRACT:
        raise SystemExit("checkpoint 上一物理动作编码契约不受支持")
    m = ResidualEnsemble(hidden=c["hidden"], layers=c["layers"], n_models=c["n_models"],
                         dim_mask=c.get("dim_mask"), history_mode=c.get("history_mode", "none")).to(device)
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
        out[name + "_mm"] = float(rms * 1000) if np.isfinite(rms) else None
        out[name + "_n"] = int(sel.sum())
    return out


def _fmt(v, unit="mm"):
    """None -> 'n/a'（区分"没有有效样本"和"误差为零"）。"""
    return f"{v:.1f}{unit}" if isinstance(v, (int, float)) else "n/a"


def history_arguments(model, previous_action):
    """Keep analytic/legacy non-history model interfaces compatible."""
    return {"previous_action": previous_action} if getattr(model, "history_mode", "none") == "prev_action" else {}


def trajectory_lengths(S, S2, episode_ids, dones=None, masks=None, pool=None):
    """Number of consecutive transitions, including the final terminal transition.

    Stop at done, a changed episode, a missing pool row, or a broken state chain.
    Never infer a trajectory from file adjacency alone.
    """
    n = len(S)
    if episode_ids is None or np.asarray(episode_ids).shape != (n,):
        raise SystemExit("多步评估必须有逐转移 episode_ids")
    allowed = np.ones(n, np.int64)
    included = np.ones(n, bool)
    if pool is not None:
        included[:] = False
        included[np.asarray(pool, np.int64)] = True
    done = np.zeros(n, bool) if dones is None else np.asarray(dones, bool)
    for i in range(n - 2, -1, -1):
        valid = np.ones(STATE_DIM, bool) if masks is None else (masks[i] * masks[i + 1] > .5)
        continuous = np.allclose(S2[i, valid], S[i + 1, valid], rtol=1e-5, atol=1e-6)
        if included[i] and included[i + 1] and not done[i] and episode_ids[i] == episode_ids[i + 1] and continuous:
            allowed[i] = allowed[i + 1] + 1
    allowed[~included] = 0
    return allowed


def rollout_error(model, S, A, S2, starts, horizon, device, member=None, episode_ids=None,
                  masks=None, dones=None, lengths=None, contact_flags=None, contact_valid=None,
                  episode_success=None, previous_actions=None, case_ids=None, collection_phase=None):
    """Recorded-action open loop. The H endpoint is absent unless H was reached.

    Errors may rise or fall along a trajectory; the 1..H average does not bound the
    H endpoint. Coverage and contact endpoints are reported separately.
    """
    if horizon < 1:
        raise ValueError("horizon 必须为正")
    starts = np.asarray(starts, np.int64)
    if len(starts) and (starts.min() < 0 or starts.max() >= len(S)):
        raise ValueError("rollout 起点越界")
    lengths = trajectory_lengths(S, S2, episode_ids, dones, masks) if lengths is None else lengths
    allowed = np.minimum(lengths[starts], horizon)
    sm = np.ones_like(S) if masks is None else masks
    s_pred = torch.from_numpy(S[starts]).to(device)
    if getattr(model, "history_mode", "none") == "prev_action" and previous_actions is None:
        raise ValueError("history rollout requires recorded starting previous_actions")
    prev = None if previous_actions is None else torch.from_numpy(previous_actions[starts]).to(device)
    active = np.arange(len(starts))
    path_mask = sm[starts].copy()
    touched = np.zeros(len(starts), bool)
    observed_contact = np.ones(len(starts), bool)
    moving = np.zeros(len(starts), bool)
    recovery = np.zeros(len(starts), bool)
    perturb = np.zeros(len(starts), bool)
    step_parts, open_parts, curve = [], [], []
    final_error = np.empty((0, STATE_DIM))
    final_masks = np.empty((0, STATE_DIM))
    for k in range(horizon):
        keep = allowed[active] > k
        active = active[keep]
        if not len(active):
            break
        s_pred = s_pred[torch.from_numpy(keep).to(device)]
        if prev is not None:
            prev = prev[torch.from_numpy(keep).to(device)]
        idx = starts[active] + k
        path_mask[active] *= sm[idx]
        if collection_phase is not None:
            recovery[active] |= np.asarray(collection_phase)[idx] == 2
            perturb[active] |= np.asarray(collection_phase)[idx] == 1
        moving[active] |= np.linalg.norm(S2[idx, 7:10] - S[idx, 7:10], axis=1) > .001
        if contact_flags is not None:
            touched[active] |= np.asarray(contact_flags)[idx]
        if contact_valid is None:
            observed_contact[active] = False
        else:
            observed_contact[active] &= np.asarray(contact_valid)[idx]
        a = torch.from_numpy(A[idx]).to(device)
        with torch.no_grad():
            true_previous = None if previous_actions is None else torch.from_numpy(previous_actions[idx]).to(device)
            step_pred = model.step(torch.from_numpy(S[idx]).to(device), a, member,
                                   **history_arguments(model, true_previous))
            s_pred = model.step(s_pred, a, member, **history_arguments(model, prev))
        if prev is not None:
            prev = a
        se = (step_pred.cpu().numpy() - S2[idx])
        oe = (s_pred.cpu().numpy() - S2[idx])
        step_parts.append((se, sm[idx]))
        open_parts.append((oe, path_mask[active].copy()))
        curve.append({"k": k + 1, "n": int(len(active)), **_pose_err(oe, path_mask[active])})
        if k + 1 == horizon:
            final_error, final_masks = oe, path_mask[active]

    def agg(parts):
        if not parts:
            return {**_pose_err(np.empty((0, STATE_DIM))), "n": 0}
        return {**_pose_err(np.concatenate([p[0] for p in parts]),
                            np.concatenate([p[1] for p in parts])), "n": sum(len(p[0]) for p in parts)}

    reached = len(final_error) > 0
    final = {"k": horizon, "n": len(final_error), **_pose_err(final_error, final_masks)}
    contact_sel = (touched[active] & observed_contact[active]) if reached else np.zeros(0, bool)
    no_contact_sel = ((~touched[active]) & observed_contact[active]) if reached else np.zeros(0, bool)
    unknown_contact_sel = (~observed_contact[active]) if reached else np.zeros(0, bool)
    moving_sel = moving[active] if reached else np.zeros(0, bool)
    diagnostics = endpoint_diagnostics(
        final_error, final_masks, starts[active] if reached else np.empty(0, np.int64),
        np.asarray(episode_ids), contact_sel, moving_sel, episode_success,
        no_contact=no_contact_sel, contact_unknown=unknown_contact_sel,
        case_ids=case_ids,
        recovery=recovery[active] if reached else np.zeros(0, bool),
        perturb=perturb[active] if reached else np.zeros(0, bool))
    return {"horizon": horizon, "step": agg(step_parts), "open_loop": agg(open_parts),
            "open_loop_final": final, "open_loop_final_is_horizon": reached,
            "open_loop_curve": curve, "n_full": int((allowed >= horizon).sum()),
            "n_episodes": int(len(np.unique(np.asarray(episode_ids)[starts[allowed >= horizon]]))),
            "n_cases": int(len(np.unique(np.asarray(case_ids if case_ids is not None else episode_ids)[starts[allowed >= horizon]]))),
            "contact_final": {"n": int(contact_sel.sum()),
                              "n_episodes": int(len(np.unique(np.asarray(episode_ids)[starts[active][contact_sel]]))) if reached else 0,
                              **_pose_err(final_error[contact_sel], final_masks[contact_sel])},
            "moving_object_final": {"n": int(moving_sel.sum()),
                                    "n_episodes": int(len(np.unique(np.asarray(episode_ids)[starts[active][moving_sel]]))) if reached else 0,
                                    **_pose_err(final_error[moving_sel], final_masks[moving_sel])},
            "endpoint_diagnostics": diagnostics,
            "finite": all(np.isfinite(p[0]).all() for p in open_parts)}


def endpoint_diagnostics(errors, masks, starts, episode_ids, contact, moving, episode_success=None,
                         no_contact=None, contact_unknown=None, case_ids=None, recovery=None, perturb=None):
    """RMS = sqrt(mean_cases(mean_windows_in_case(||xyz error||^2))).

    Keep pooled-window and episode summaries for diagnosis, never as gate aliases.
    Repeated rollouts of one physical initial state remain one independent case.
    """
    errors = np.asarray(errors)
    masks = np.asarray(masks)
    starts = np.asarray(starts, np.int64)
    eids = np.asarray(episode_ids)[starts] if len(starts) else np.empty(0, np.int64)
    cids = np.asarray(case_ids if case_ids is not None else episode_ids).astype(str)[starts]
    contact = np.asarray(contact, bool)
    no_contact = (~contact if no_contact is None else np.asarray(no_contact, bool))
    contact_unknown = (np.zeros(len(starts), bool) if contact_unknown is None
                       else np.asarray(contact_unknown, bool))
    moving = np.asarray(moving, bool)
    success = (np.zeros(len(starts), bool) if episode_success is None
               else np.asarray(episode_success, bool)[starts])

    def group(sel):
        sel = np.asarray(sel, bool)
        per_episode = {}
        for eid in np.unique(eids[sel]):
            take = sel & (eids == eid)
            per_episode[str(int(eid))] = {"windows": int(take.sum()),
                                          **_pose_err(errors[take], masks[take])}
        eq = {"episodes": len(per_episode)}
        for key in ("eef_mm", "obj_mm"):
            values = [row[key] for row in per_episode.values() if row[key] is not None]
            # Equal episode weight while retaining the metric's RMS semantics:
            # average each episode's mean-squared 3D error, then take one root.
            # An arithmetic mean of per-episode RMS values would understate a
            # single long failure and would not reproduce the handoff's 70/72mm.
            eq[key] = float(np.sqrt(np.mean(np.square(values)))) if values else None
        per_case = {}
        for case in np.unique(cids[sel]):
            take = sel & (cids == case)
            per_case[str(case)] = {"windows": int(take.sum()),
                                   "episodes": len(np.unique(eids[take])),
                                   **_pose_err(errors[take], masks[take])}
        ce = {"cases": len(per_case)}
        for name in ("eef", "obj"):
            values = [row[name + "_mm"] for row in per_case.values() if row[name + "_mm"] is not None]
            ce[name + "_cases"] = len(values)
            ce[name + "_mm"] = float(np.sqrt(np.mean(np.square(values)))) if values else None
        return {"windows": int(sel.sum()), "window_weighted": _pose_err(errors[sel], masks[sel]),
                "episode_equal": eq, "per_episode": per_episode,
                "case_equal": ce, "per_case": per_case}

    all_rows = np.ones(len(starts), bool)
    return {"all": group(all_rows),
            "success": group(success), "failure": group(~success),
            "contact": group(contact), "non_contact": group(no_contact),
            "contact_unknown": group(contact_unknown),
            "moving": group(moving), "stationary": group(~moving),
            "recovery": group(np.zeros(len(starts), bool) if recovery is None else recovery),
            "perturb": group(np.zeros(len(starts), bool) if perturb is None else perturb)}


def action_diagnostics(model, S, A, S2, pool, masks, device, seed, contacts=None, readable=None,
                       previous_actions=None, case_ids=None):
    """Check held-out moving-object transitions against persistence and shuffled actions.

    A nonzero derivative alone is not evidence of correct contact dynamics. These
    paired diagnostics also require that the recorded action predicts better.
    """
    valid = (masks[:, np.r_[0:3, 7:13]] > .5).all(axis=1)
    moving = np.linalg.norm(S2[:, 7:10] - S[:, 7:10], axis=1) > .001
    selected = valid & moving
    has_contact = contacts is not None and readable is not None
    if has_contact:
        selected &= contacts & readable
    indices = np.asarray(pool)[selected[pool]]
    n_eligible = len(indices)
    if n_eligible < 2:
        return {"eligible_moving_rows": n_eligible, "n": 0, "n_cases": 0, "contact_subset": has_contact,
                "recorded_obj_mm": None, "shuffled_obj_mm": None,
                "persistence_obj_mm": None, "action_effect_obj_mm": None, "dD_da": None}
    rng = np.random.default_rng(seed + 77)
    indices = rng.choice(indices, min(512, len(indices)), replace=False)
    s = torch.from_numpy(S[indices]).to(device)
    a = torch.from_numpy(A[indices]).to(device)
    prev = None if previous_actions is None else torch.from_numpy(previous_actions[indices]).to(device)
    perm = torch.from_numpy(rng.permutation(len(indices))).to(device)
    with torch.no_grad():
        predicted = model.step(s, a, **history_arguments(model, prev)).cpu().numpy()
        shuffled = model.step(s, a[perm], **history_arguments(model, prev)).cpu().numpy()
    def obj_error(error):
        return _pose_err(error, masks[indices])["obj_mm"]
    groups = np.asarray(case_ids if case_ids is not None else np.zeros(len(S), int)).astype(str)[indices]
    def case_error(error):
        values = [_pose_err(error[groups == c], masks[indices][groups == c])["obj_mm"] for c in np.unique(groups)]
        return float(np.sqrt(np.mean(np.square(values)))) if values and all(v is not None for v in values) else None
    probe_a = a.detach().clone().requires_grad_(True)
    probe = s.detach()
    goal = probe[:, 10:13]
    for _ in range(4):
        probe = model.step(probe, probe_a, requires_grad=True, **history_arguments(model, prev))
        prev = probe_a
        probe = torch.cat([probe[:, :10], goal], dim=-1)
    distance = torch.linalg.vector_norm(probe[:, 7:10] - goal, dim=-1).sum()
    gradient = torch.autograd.grad(distance, probe_a, allow_unused=True)[0] if distance.requires_grad else None
    sensitivity = float(gradient[:, :6].abs().mean().detach()) if gradient is not None else 0.0
    return {"eligible_moving_rows": n_eligible, "n": len(indices),
            "n_cases": len(np.unique(groups)) if case_ids is not None else 0, "contact_subset": has_contact,
            "recorded_obj_mm": obj_error(predicted - S2[indices]),
            "shuffled_obj_mm": obj_error(shuffled - S2[indices]),
            "persistence_obj_mm": obj_error(S[indices] - S2[indices]),
            "action_effect_obj_mm": obj_error(predicted - shuffled),
            "dD_da": sensitivity if np.isfinite(sensitivity) else None,
            "case_equal": {"recorded_obj_mm": case_error(predicted - S2[indices]),
                           "shuffled_obj_mm": case_error(shuffled - S2[indices]),
                           "persistence_obj_mm": case_error(S[indices] - S2[indices]),
                           "action_effect_obj_mm": case_error(predicted - shuffled)},
            "action_std": A[indices].std(axis=0).tolist()}


def p1_assessment(results, sensitivity, contract, checkpoint, args, external=False):
    """A single declared case-equal RMS gate; H32 remains separately reported."""
    missing, failed = [], []
    gate = int(getattr(args, "gate_horizon", 8))
    if gate < 1:
        raise SystemExit("gate-horizon must be positive")
    if contract["schema_version"] != 3 or contract["data_source"] != "libero":
        missing.append("Real LIBERO schema3 data are required; synthetic/legacy tests cannot establish P1")
    if args.all_transitions or (not external and checkpoint.get("split", {}).get("by") not in ("episode", "case")):
        missing.append("Validation must hold out physical cases, not training transitions")
    row = next((r for r in results if r["horizon"] == gate), None)
    if row is None or row["n_full"] < 16 or row.get("n_cases", 0) < 2:
        missing.append(f"H{gate} requires at least 16 complete windows from 2 independent physical cases; repeated rollouts do not add cases")
    if row is not None:
        diagnostics = row.get("endpoint_diagnostics", {})
        required = ["all", "contact", "moving"]
        if getattr(args, "_recovery_present", False):
            required.append("recovery")
        groups = required + [name for name in ("success", "failure") if diagnostics.get(name, {}).get("windows", 0)]
        for name in groups:
            report = diagnostics.get(name, {})
            ce = report.get("case_equal", {})
            if not report.get("windows") or (name in required and ce.get("cases", 0) < 2):
                missing.append(f"H{gate} {name} needs valid coverage from at least 2 independent cases")
                continue
            if any(ce.get(axis + "_cases", 0) != ce.get("cases", 0) for axis in ("eef", "obj")):
                missing.append(f"H{gate} {name} contains missing or nonfinite case metrics")
            if any(report.get("window_weighted", {}).get(axis + "_n", 0) != report["windows"] for axis in ("eef", "obj")):
                missing.append(f"H{gate} {name} cannot pass by discarding masked windows")
            if ce.get("eef_mm") is None or ce.get("obj_mm") is None:
                missing.append(f"H{gate} {name} lacks EEF/Object position metrics")
            elif ce["eef_mm"] >= 30 or ce["obj_mm"] >= 50:
                failed.append(f"H{gate} {name} case-equal RMS exceeds EEF<30mm/Object<50mm")
        if not row["finite"]:
            failed.append("Open-loop predictions contain NaN/Inf")
    if not sensitivity["contact_subset"] or sensitivity["n"] < 2 or sensitivity.get("n_cases", 0) < 2:
        missing.append("Action controls need readable contact and object motion from at least 2 independent cases")
    else:
        metrics = sensitivity.get("case_equal", {})
        actual = metrics.get("recorded_obj_mm")
        if actual is None or any(metrics.get(k) is None for k in ("shuffled_obj_mm", "persistence_obj_mm", "action_effect_obj_mm")):
            failed.append("Action controls lack finite case-equal metrics")
        elif not (actual < metrics["persistence_obj_mm"] and actual < metrics["shuffled_obj_mm"]
                  and metrics["action_effect_obj_mm"] > .001):
            failed.append("Recorded actions do not outperform persistence/shuffled controls or show no action effect")
    return {"status": "fail" if failed else ("not_ready" if missing else "pass"),
            "gate_horizon": gate, "metric": "sqrt(mean_cases(mean_windows_in_case(squared_3D_error)))",
            "missing_evidence": missing, "failed_checks": failed,
            "scope": "Privileged-state world-model feasibility only; not visual VLA or official task success.",
            "h32_role": "diagnostic" if gate != 32 else "gate",
            "sensitivity_note": "Local dD/da alone cannot prove correct physical dynamics."}


def evaluate(args):
    if not args.horizons or min(args.horizons) < 1 or args.n_rollouts < 1:
        raise SystemExit("horizons 和 n_rollouts 必须为正")
    legacy = getattr(args, "allow_legacy_data", False)
    contract = validate_data_contract(args.data, legacy)
    S, A_idx, S2, R, D, SUCC = load_npz(args.data)
    S, S2, masks = clean_states(args.data, S, S2, legacy)
    arrays = read_arrays(args.data)
    phases = np.asarray(arrays.get("collection_phase", np.zeros(len(S), np.uint8)))
    args._recovery_present = bool((phases > 0).any())
    if "episode_success_of_transition" in arrays:
        episode_success = np.asarray(arrays["episode_success_of_transition"], bool)
    elif "episode_success" in arrays and "episode_ids" in arrays:
        episode_success = np.asarray(arrays["episode_success"], bool)[np.asarray(arrays["episode_ids"], np.int64)]
    else:
        episode_success = np.zeros(len(S), bool)
    reps, _n_bins, horizon = load_scheme(args.scheme)
    A = normalize_action(A_idx, reps, horizon)

    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    eids = load_episode_ids(args.data)
    if eids is None:
        raise SystemExit("评估缺少 episode_ids，不能构造真实上一动作")
    from action_context import previous_action_features
    previous = previous_action_features(A_idx, eids, reps, horizon)
    cases = row_case_uids(arrays) if "episode_uids" in arrays else np.asarray(eids).astype(str)
    ck = torch.load(args.ckpt, map_location=dev, weights_only=True)
    identity = data_fingerprint(args.data)
    external = bool(getattr(args, "external_holdout", False))
    saved_identity = ck.get("data_identity")
    if saved_identity is None and not legacy:
        raise SystemExit("旧 checkpoint 没有 data_identity，不能确认独立验证集；仅 --allow-legacy-data 可作诊断")
    if ck.get("data_contract") is not None and ck["data_contract"] != contract:
        raise SystemExit("checkpoint 与评估数据的状态/目标/动作语义契约不同")
    if external:
        if identity == saved_identity:
            raise SystemExit("external-holdout 不能使用世界模型自己的训练数据文件")
        external_uids = episode_uids_for_rows(args.data, np.arange(len(S)))
        trained_uids = ck.get("train_case_uids", ck.get("train_episode_uids", [])) + ck.get("val_case_uids", [])
        if not external_uids or not trained_uids or set(external_uids) & set(trained_uids):
            raise SystemExit("external-holdout 需要可核对、与训练初态不重叠的 episode_uids")
    elif saved_identity is not None and saved_identity != identity:
        raise SystemExit("data_identity 不符：不能把 checkpoint.val_idx 用到另一份/重排后的数据；独立新数据请用 --external-holdout")
    fp = scheme_fingerprint(reps, horizon)
    ck_fp = ck.get("config", {}).get("scheme_fp")
    if ck_fp is not None and ck_fp != fp:
        raise SystemExit(f"checkpoint 是用另一份 scheme 训的（{ck_fp} vs {fp}），"
                         f"评估出来的误差没有意义")
    if contract["scheme_fp"] is not None and contract["scheme_fp"] != fp:
        raise SystemExit("评估 npz 的 scheme_fp 与 --scheme 不同")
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

    rng = np.random.default_rng(args.seed)
    eids = load_episode_ids(args.data)
    if eids is None:
        raise SystemExit("评估缺少 episode_ids，不能把文件邻接当成轨迹")

    # 起点池：优先用训练时存下的 val 索引（按 episode/task 切，无泄漏）
    val_idx = ck.get("val_idx")
    if val_idx is not None and not args.all_transitions and not external:
        pool = np.asarray(val_idx.detach().cpu() if torch.is_tensor(val_idx) else val_idx,
                          np.int64)
        print(f"[wm-eval] 使用 checkpoint 里的 val 切分（{len(pool)} 条，"
              f"by {ck.get('split', {}).get('by', '?')}）", flush=True)
    else:
        pool = np.arange(len(S))
        if val_idx is not None:
            print("[wm-eval] [!] --all-transitions：用了全部转移，可能包含训练集", flush=True)
        elif not args.all_transitions and not external:
            if not legacy:
                raise SystemExit("checkpoint 缺 val_idx；不能把训练数据当验证数据")
            print("[wm-eval] legacy 全数据诊断，不能判 P1", flush=True)
    if not len(pool) or pool.min() < 0 or pool.max() >= len(S) or len(np.unique(pool)) != len(pool):
        raise SystemExit("checkpoint 的验证索引为空/重复/越界")
    if not external and not args.all_transitions and "train_idx" in ck:
        train_rows = np.asarray(ck["train_idx"].detach().cpu() if torch.is_tensor(ck["train_idx"]) else ck["train_idx"], np.int64)
        if set(cases[train_rows]) & set(cases[pool]):
            raise SystemExit("checkpoint train/val 共享 physical case，不能用于 gate")
    lengths = trajectory_lengths(S, S2, eids, D, masks, pool)
    contacts = None
    readable = None
    if all(k in arrays for k in ("contact_flags", "next_contact_flags", "contact_valid", "next_contact_valid")):
        for key in ("contact_flags", "next_contact_flags", "contact_valid", "next_contact_valid"):
            if arrays[key].shape != (len(S),) or not np.isin(arrays[key], [0, 1]).all():
                raise SystemExit(f"{key} 必须是 [N] 布尔值")
        contacts = arrays["contact_flags"] | arrays["next_contact_flags"]
        readable = arrays["contact_valid"] & arrays["next_contact_valid"]

    out = []
    for h in args.horizons:
        # Sample full-H windows separately: a long requested H must not erase valid H=1 data.
        eligible = pool[lengths[pool] >= h]
        starts = (eligible if getattr(args, "all_windows", False) else
                  rng.choice(eligible, size=min(args.n_rollouts, len(eligible)), replace=False))
        r = rollout_error(model, S, A, S2, starts, h, dev, episode_ids=eids, masks=masks,
                          dones=D, lengths=lengths, contact_flags=contacts, contact_valid=readable,
                          episode_success=episode_success, previous_actions=previous,
                          case_ids=cases, collection_phase=phases)
        r.update({"eligible_starts": len(eligible), "pool_transitions": len(pool),
                  "sampled_starts": len(starts), "eligible_fraction": len(eligible) / len(pool)})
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
    sensitivity = action_diagnostics(model, S, A, S2, pool, masks, dev, args.seed, contacts, readable,
                                     previous_actions=previous, case_ids=cases)
    p1 = p1_assessment(out, sensitivity, contract, ck, args, external)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(
        {"data": str(args.data), "ckpt": str(args.ckpt),
         "model_sha256": hashlib.sha256(Path(args.ckpt).read_bytes()).hexdigest(),
         "history_mode": getattr(model, "history_mode", "none"),
         "case_plan_sha256": ck.get("case_plan_sha256"),
         "all_transitions": bool(args.all_transitions),
         "all_windows": bool(getattr(args, "all_windows", False)),
          "external_holdout": external, "data_identity": identity, "data_contract": contract,
         "split": ck.get("split"), "n_pool": int(len(pool)),
          "masks": True, "action_diagnostics": sensitivity, "p1": p1,
          "results": out}, indent=2, allow_nan=False), encoding="utf-8")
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
    t.add_argument("--case-plan", help="Frozen recovery case plan; preserves original train/validation membership")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default=None)
    t.add_argument("--history-mode", choices=("none", "prev_action"), default="none")
    t.add_argument("--rollout-horizon", type=int, default=1,
                   help="训练时 teacher-free 开环损失长度；1 保持原单步训练")
    t.add_argument("--rollout-coef", type=float, default=1.0,
                   help="开环损失权重（rollout-horizon>1 时生效）")
    t.add_argument("--position-weight", type=float, default=1.0,
                   help="eef/object 三维位置相对旋转与夹爪的训练权重")
    t.add_argument("--sampling-mode", choices=("transition", "episode", "case"), default="transition",
                   help="训练抽样：逐转移/窗口等权，或先逐 episode 等权再抽其中一步")
    t.add_argument("--allow-legacy-data", action="store_true", help="仅允许旧/合成数据作技术诊断，不构成 P1 通过证据")

    e = sub.add_parser("eval")
    e.add_argument("--data", required=True)
    e.add_argument("--scheme", required=True)
    e.add_argument("--ckpt", required=True)
    e.add_argument("--horizons", type=int, nargs="+", default=[1, 8, 32])
    e.add_argument("--n-rollouts", type=int, default=64)
    e.add_argument("--all-windows", action="store_true",
                   help="评估验证池里全部合法窗口；用于 H8 sampling diagnostic")
    e.add_argument("--all-transitions", action="store_true",
                   help="不用 checkpoint 里的 val 切分，改用全部转移（报告会标偏乐观）")
    e.add_argument("--report", default="./wm_eval.json")
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--device", default=None)
    e.add_argument("--gate-horizon", type=int, default=8, help="Case-equal RMS gate horizon; H32 diagnostic when this is 8")
    e.add_argument("--allow-legacy-data", action="store_true")
    e.add_argument("--external-holdout", action="store_true", help="独立新采集数据；必须与训练初态 UID 不重叠且语义一致")

    args = ap.parse_args()
    (train if args.cmd == "train" else evaluate)(args)


if __name__ == "__main__":
    main()
