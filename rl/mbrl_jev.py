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

本文件只实现单任务、特权状态 PolicyHead 的 BC/BPTT 与评测；BC 用采集动作作监督。
这里没有 VLM 蒸馏实现，也不直接更新 VLM。未来要把行为迁回图像策略，需要另做蒸馏
以及真实环境验证，不能把本文件的 PolicyHead 成绩当成 VLM 成绩。

## 优化目标（2026-10-26 修正后）

对每个想象步：
    a_soft = Σ_k p_k · bin_k          （Gumbel-softmax 松弛，bin_k 来自 scheme.reps/horizon）
    s_{t+1} = s_t + f_φ(s_t, a_soft)  （世界模型，参数冻结）
    s_{t+1}[10:13] = s_0[10:13]       （goal 钉回初值，堵住"移动预测目标"的作弊路径）
    r_t = -‖obj − goal‖ + bonus·(γ Φ(s_{t+1}) − Φ(s_t))   （Φ 是距离的 sigmoid potential）
    J   = Σ γ^t r_t                  （有限 K 步想象；本版本拒绝 bootstrap）
    L   = −J/scale(J) + λ_v·MSE(V, J)/Var(J) + λ_bc·CE(π_head, a_bc)

前提：完整13维状态必须可读，物体和目标由单一 BDDL On/In 关系绑定。
距离只作代理奖励，不等价于官方成功谓词。正式起点按 state_masks 过滤，拒绝缺失输入。

梯度只反传到 PolicyHead（世界模型冻结），所以显存是可控的。

[!] 2026-10-26 修掉的旧 bug：旧实现先算 `ret_norm = (ret − ret.mean()) / ret.std()`，
再优化 `−ret_norm.mean()`。中心化后的批次均值**恒等于 0**，策略项的梯度被彻底抵消
—— 那版 `train` 实际上只优化了 critic 和 BC 正则，想象回报对策略没有任何作用。
现在的目标直接最大化想象回报本身，只对**尺度**（detach 后的 std / var）归一化，
不做中心化。回归测试见 `rl/test_mbrl_smoke.py`。

用法：
    # 1) P1 世界模型已有后，用相同训练划分做 BC（不给 head 看保留轨迹）
    python rl/mbrl_jev.py bc --data transitions.npz --world-model wm.pt \
        --scheme train.jsonl.scheme.json --out head_bc.pt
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
                         load_episode_ids, load_model, load_scheme_fp, load_state_masks,
                         read_arrays, sample_rows, scheme_fingerprint)
from world_state_contract import STATE_CONTRACT, episode_uid  # noqa: E402
from action_context import (CONTEXT_CONTRACT, action_features,  # noqa: E402
                            previous_action_features)
from case_identity import row_case_uids  # noqa: E402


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
        self.state_dim = state_dim

    def forward(self, s):
        h = self.trunk(s)
        return self.axis(h).view(*s.shape[:-1], 6, self.n_bins), self.grip(h)


def head_configuration(ck):
    """旧13维checkpoint可只读加载；20维必须明确标记上一真实动作的语义。"""
    config = ck.get("config", {})
    if not all(isinstance(config.get(k), int) and config[k] > 0
               for k in ("n_bins", "hidden", "layers")):
        raise SystemExit("PolicyHead checkpoint 缺合法的 n_bins/hidden/layers")
    first_weight = ck.get("state_dict", {}).get("trunk.0.weight")
    if not torch.is_tensor(first_weight) or first_weight.ndim != 2:
        raise SystemExit("PolicyHead checkpoint 缺合法的第一层权重")
    state_dim = config.get("state_dim", int(first_weight.shape[1]))
    meta = dict(ck.get("meta") or {})
    history_mode = meta.get("history_mode", "none")
    expected_dim = STATE_DIM + (ACTION_DIM if history_mode == "prev_action" else 0)
    if history_mode not in ("none", "prev_action") or not isinstance(state_dim, int) \
            or state_dim != expected_dim or first_weight.shape[1] != state_dim:
        raise SystemExit("PolicyHead history_mode/state_dim/第一层权重不一致；20维必须标记 prev_action")
    if meta.get("action_context_contract", CONTEXT_CONTRACT) != CONTEXT_CONTRACT:
        raise SystemExit("PolicyHead 的上一动作编码契约不受支持")
    resolved = {k: config[k] for k in ("n_bins", "hidden", "layers")}
    resolved["state_dim"] = state_dim
    meta["history_mode"] = history_mode
    if history_mode == "prev_action":
        meta["action_context_contract"] = CONTEXT_CONTRACT
    return resolved, meta


def load_policy_head(path, device="cpu"):
    """采集/评测的只读加载器；不以可加载代替P1或任务/动作语义检查。"""
    ck = torch.load(path, map_location=device, weights_only=True)
    config, meta = head_configuration(ck)
    head = PolicyHead(**config).to(device)
    head.load_state_dict(ck["state_dict"])
    head.eval()
    return head, meta


def policy_inputs(state, previous_action, history_mode):
    """同一actor输入契约供BC、想象与仿真使用；torch.cat保留上一动作的STE梯度。"""
    if history_mode == "none":
        return state
    if history_mode != "prev_action" or previous_action is None \
            or previous_action.shape != (*state.shape[:-1], ACTION_DIM):
        raise ValueError("prev_action policy requires a matching seven-dimensional previous action")
    if torch.is_tensor(state):
        return torch.cat([state, previous_action], dim=-1)
    return np.concatenate([state, previous_action], axis=-1)


def check_history_compatibility(head_mode, model_mode, allow_legacy=False):
    if head_mode not in ("none", "prev_action") or model_mode not in ("none", "prev_action"):
        raise SystemExit("head/世界模型 history_mode 必须为 none 或 prev_action")
    if head_mode != model_mode:
        if not allow_legacy:
            raise SystemExit("PolicyHead 与世界模型 history_mode 不一致；历史head必须配历史WM，不能用旧13维动力学正式训练")
        print("[mbrl] [!] legacy诊断允许head/WM历史不匹配，不构成真实P1/策略可行性证据。", flush=True)
    return head_mode == model_mode


def bc_supervision_mask(data, n_rows):
    """Forced recovery perturbations are dynamics evidence, never BC teacher labels.

    The full actions array must still construct history: the next recovery row saw
    that perturbation in the simulator. Filter supervision only, never the shift.
    """
    phase = np.asarray(data.get("collection_phase", np.zeros(n_rows, np.int64)))
    if phase.shape != (n_rows,) or phase.dtype.kind not in "iu" or not np.isin(phase, [0, 1, 2]).all():
        raise SystemExit("collection_phase 必须为逐转移0policy/1forced/2recovery整数标签")
    return phase != 1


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


def goal_distance(s_next, goal_deltas=None):
    """Distance to a point goal or the nearest calibrated official-success prototype."""
    obj = s_next[..., 7:10]
    goal = s_next[..., 10:13]
    if goal_deltas is None:
        return torch.linalg.norm(obj - goal, dim=-1)
    deltas = torch.as_tensor(goal_deltas, dtype=s_next.dtype, device=s_next.device)
    if deltas.ndim != 2 or deltas.shape[1] != 3 or not len(deltas) or not torch.isfinite(deltas).all():
        raise ValueError("goal_deltas must be a nonempty finite [K,3] tensor")
    candidates = goal.unsqueeze(-2) + deltas
    return torch.linalg.norm(obj.unsqueeze(-2) - candidates, dim=-1).min(dim=-1).values


def shaped_reward(s_next, eps_m=0.05, prev_dist=None, bonus=1.0, temp=0.01,
                  won=None, gamma=1.0, goal_deltas=None):
    """负距离 + 有界的 potential 差分；它不是官方成功谓词。

    旧的 sigmoid 入口项在 eps 外每步都能领到近 0.5 分，策略可在阈值外悬停刷分。
    用 gamma*Phi(next)-Phi(prev) 后，未进入区间时折扣和会望远镜消去，悬停/来回
    移动无法反复领取正奖励。prev_dist 必须保留计算图，才能正确消去路径梯度。
    won 仅用于兼容旧调用方：已进入过的轨迹停止额外塑形；主距离项始终保留。
    """
    dist = goal_distance(s_next, goal_deltas)
    if prev_dist is None:
        return -dist, dist
    temperature = max(float(temp), 1e-6)
    phi = torch.sigmoid((eps_m - dist) / temperature)
    prev_phi = torch.sigmoid((eps_m - prev_dist) / temperature)
    shaping = float(gamma) * phi - prev_phi
    if won is not None:
        shaping = shaping * (~won).to(dist.dtype)
    return -dist + bonus * shaping, dist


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
    if n_bins < 1 or n_bins % 2 != 1 or not np.isfinite(reps).all():
        raise SystemExit("scheme.n_bins 必须为正奇数，reps 必须全部有限")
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
    if len(A) == 0 or not np.isfinite(A).all() or not np.equal(A, np.floor(A)).all():
        raise SystemExit(f"[{where}] actions 必须是非空、有限的整数选项下标")
    if A[:, :6].min() < 0 or A[:, :6].max() >= n_bins:
        raise SystemExit(
            f"[{where}] 轴动作越界：[{A[:, :6].min()}, {A[:, :6].max()}] 不在 0..{n_bins - 1}，"
            f"多半是把有符号 bin 当成了选项下标（要用 collect_transitions.py 存的格式）")
    if A[:, 6].min() < 0 or A[:, 6].max() > 2:
        raise SystemExit(f"[{where}] 夹爪动作必须是 0/1/2（open/close/hold），得到 "
                         f"[{A[:, 6].min()}, {A[:, 6].max()}]")


def check_data_scheme(path, fp, where="", allow_legacy=False):
    """数据里的动作下标必须与当前 scheme 同源。

    形状校验查不出这件事：reps 变了，同一下标就是另一个物理动作，而 BC 项仍然
    能跑出不断下降的 CE —— 只是学的是错的动作。world_model.train 已经校验了
    npz 指纹，这里补上（bc 和 train 都会读 npz 的 actions）。
    """
    npz_fp = load_scheme_fp(path)
    if npz_fp is None and not allow_legacy:
        raise SystemExit(f"[{where}] 数据缺 scheme_fp；请重采，或仅在旧数据实验中显式加 --allow-legacy-data")
    if npz_fp is not None and npz_fp != fp:
        raise SystemExit(
            f"[{where}] 数据是用另一份 scheme 采的（npz {npz_fp} vs 当前 {fp}）。"
            f"动作下标的含义不同，BC/BPTT 都会学到错的动作 —— 换回采集时那份 scheme，或重采。")


def valid_reward_rows(masks, cand, where="train", allow_legacy=False):
    """筛掉 obj_pos / goal_pos 读不到的起点。

    奖励是 distance(s[7:10], s[10:13])。env_libero.world_state() 在拿不到
    obj_of_interest[0]/[1] 时会填 0 并置 mask=0：
      - 只有 1 个关注物体 -> goal 全 0 -> 奖励变成"把物体推向世界坐标原点"；
      - 一个都没有       -> obj 和 goal 都全 0 -> 距离恒 0、奖励恒 0、BPTT 无信号，
                            而 P1 会把它误判成"世界模型没学到接触"。
    所以这里直接不拿这些样本做想象起点，一个都不剩就报错（而不是静默训出垃圾）。
    """
    if masks is None:
        if not allow_legacy:
            raise SystemExit(f"[{where}] 数据缺 state_masks，无法确认距离奖励；请重采")
        print(f"[{where}] [!] 数据里没有 state_masks：无法确认 obj/goal 是否可读。"
              f"如果 world_state() 曾经返回过 0，奖励就是错的。用 collect_transitions.py 重采可消除。",
              flush=True)
        return cand
    if masks.ndim != 2 or masks.shape[1] != STATE_DIM or not np.isfinite(masks).all():
        raise SystemExit(f"[{where}] state_masks 必须是有限的 [N,{STATE_DIM}] 矩阵")
    # PolicyHead 不输入 mask，正式模式必须保证全部输入可读，不能把缺失输入当真零。
    required = slice(7, 13) if allow_legacy else slice(0, STATE_DIM)
    ok = (masks[:, required] > 0.5).all(axis=1)
    keep = cand[ok[cand]]
    dropped = len(cand) - len(keep)
    if dropped:
        print(f"[{where}] [!] {dropped}/{len(cand)} 个起点缺状态输入或 obj/goal（mask=0），已剔除。",
              flush=True)
    if len(keep) == 0:
        raise SystemExit(
            f"[{where}] 所有起点都缺 obj_pos 或 goal_pos（第 7..12 维 mask=0）—— "
            f"距离奖励没有定义，BPTT 无从训练。先查 env_libero.world_state() 的 "
            f"BDDL 单一 On/In 的物体/目标绑定及机器人观测是否完整。")
    return keep


def training_contract(data, allow_legacy=False):
    """正式训练只接受有明确目标语义的单任务数据；旧数据必须显式降格为实验。"""
    contract = str(np.asarray(data.get("state_contract", "")).item())
    if contract != STATE_CONTRACT:
        if allow_legacy:
            print("[mbrl] [!] legacy 实验：数据目标语义未验证，结果不能作为 LIBERO 可行性结论。",
                  flush=True)
            return {"state_contract": contract or "legacy_unverified", "legacy": True}
        raise SystemExit(f"数据 state_contract 必须为 {STATE_CONTRACT!r}；"
                         "请按单任务新 schema 重采，旧数据实验需 --allow-legacy-data")
    if int(np.asarray(data.get("schema_version", 0)).item()) != 3:
        raise SystemExit("正式训练只支持 schema_version=3 的单任务数据")
    tasks = np.asarray(data.get("tasks", []))
    tids = np.asarray(data.get("task_ids", []))
    if tasks.ndim != 1 or len(tasks) != 1 or tids.shape != (len(data["states"]),) \
            or not np.equal(tids, 0).all():
        raise SystemExit("本版本只支持单任务 PolicyHead：tasks 必须只有一个任务，task_ids 全为 0")
    task = str(tasks[0])
    try:
        specs = json.loads(str(np.asarray(data["goal_specs_json"]).item()))
        spec = specs[task]
    except (KeyError, ValueError, TypeError) as exc:
        raise SystemExit("数据缺少合法的 goal_specs_json / 对应任务目标说明") from exc
    if str(spec.get("predicate")).lower() not in ("on", "in") or not spec.get("object") \
            or not spec.get("target"):
        raise SystemExit("本版本目标契约只支持明确 source/target 的唯一 On 或 In 关系")
    offset = np.asarray(spec.get("goal_offset", [0, 0, 0]), dtype=float)
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise SystemExit("goal_offset 必须是有限的 3 维米制偏移")
    try:
        goal_prototype_deltas(spec)
    except ValueError as exc:
        raise SystemExit(f"goal_representation 无效：{exc}") from exc
    return {"state_contract": contract, "task": task, "goal_spec": spec, "legacy": False}


def goal_prototype_deltas(spec):
    """Return prototype offsets relative to the state goal anchor, or None for a point goal."""
    representation = spec.get("goal_representation")
    if representation is None:
        return None
    if not isinstance(representation, dict) or representation.get("kind") != "success_offset_prototypes_v1":
        raise ValueError("unsupported prototype kind")
    offsets = np.asarray(representation.get("offsets_m", []), dtype=np.float32)
    count = representation.get("count")
    if offsets.ndim != 2 or offsets.shape[1:] != (3,) or len(offsets) < 5 \
            or count != len(offsets) or not np.isfinite(offsets).all():
        raise ValueError("prototype offsets must be finite [K,3], K>=5, with matching count")
    center = np.asarray(spec.get("goal_offset", []), dtype=np.float32)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("prototype center goal_offset must be finite [3]")
    return offsets - center[None, :]


def model_step_and_uncertainty(wm, s, a, members=None, previous_action=None):
    """同一次 ensemble 前向完成可微推进及位置分歧惩罚（单位米）。

    逐轨迹固定 member 可保留各模型的多步动力学；均值只作为可选消融。
    模型间一致不等于准确，分歧惩罚不能代替独立轨迹与真实环境验证。
    """
    kwargs = ({"previous_action": previous_action}
              if getattr(wm, "history_mode", "none") == "prev_action" else {})
    if not getattr(wm, "n_models", 0):
        return wm.step(s, a, requires_grad=True, **kwargs), torch.zeros(s.shape[0], device=s.device)
    deltas = wm(s, a, **kwargs)
    if members is None:
        delta = deltas.mean(dim=1)
    else:
        delta = deltas[torch.arange(len(s), device=s.device), members]
    position_deltas = torch.cat([deltas[..., :3], deltas[..., 7:10]], dim=-1)
    # epsilon inside sqrt keeps the zero-disagreement gradient finite.
    disagreement = (position_deltas.var(dim=1, unbiased=False).sum(-1) + 1e-12).sqrt() - 1e-6
    return s + delta, disagreement


def model_training_rows(checkpoint, data_path, n_rows):
    """验证模型确实对应当前数据，再复用它的训练划分，禁止训练head时混入保留轨迹。"""
    from world_model import data_fingerprint, load_data_contract
    if checkpoint.get("data_identity") != data_fingerprint(data_path):
        raise SystemExit("世界模型与 --data 内容指纹不同；不能借用其他数据的 train/val 切分")
    if checkpoint.get("data_contract") != load_data_contract(data_path):
        raise SystemExit("世界模型与数据的任务/状态目标契约不同")
    train_idx = np.asarray(checkpoint.get("train_idx", []))
    val_idx = np.asarray(checkpoint.get("val_idx", []))
    for name, idx in (("train_idx", train_idx), ("val_idx", val_idx)):
        if idx.ndim != 1 or not len(idx) or not np.issubdtype(idx.dtype, np.integer) \
                or idx.min() < 0 or idx.max() >= n_rows or len(np.unique(idx)) != len(idx):
            raise SystemExit(f"世界模型缺合法 {name}，无法隔离验证轨迹")
    if np.intersect1d(train_idx, val_idx).size:
        raise SystemExit("世界模型 train_idx/val_idx 重叠，拒绝污染保留轨迹")
    with np.load(data_path, allow_pickle=False) as data:
        cases = row_case_uids(data)
    if np.intersect1d(cases[train_idx], cases[val_idx]).size:
        raise SystemExit("世界模型 train/val 存在相同 physical case，不同rollout不能伪装独立验证")
    return train_idx


def record_case_exposure(meta, data_path, train_rows, val_rows):
    """保存模型训练和选择使用过的初态，以便实机评测排除重复用例。"""
    from world_model import episode_uids_for_rows, calibration_episode_uids
    for key, rows in (("train_episode_uids", train_rows), ("val_episode_uids", val_rows)):
        meta[key] = sorted(set(meta.get(key, [])) | set(episode_uids_for_rows(data_path, rows)))
    meta["train_episode_uids"] = sorted(set(meta["train_episode_uids"]) | set(calibration_episode_uids(data_path)))
    # Keep old keys for existing head consumers, but their values are physical cases.
    meta["train_case_uids"] = sorted(set(meta.get("train_case_uids", [])) | set(meta["train_episode_uids"]))
    meta["val_case_uids"] = sorted(set(meta.get("val_case_uids", [])) | set(meta["val_episode_uids"]))
    meta["case_uid_tracking"] = bool(meta["train_episode_uids"] and meta["val_episode_uids"])


def bc_offline_metrics(head, inputs, actions, rows, episode_ids, reps, horizon, device, batch_size):
    """Discrete action errors with both row and episode weighting."""
    rows = np.asarray(rows, np.int64)
    if not len(rows):
        return {"rows": 0, "episodes": 0, "available": False}
    predicted = []
    head.eval()
    with torch.no_grad():
        for i in range(0, len(rows), batch_size):
            axis, grip = head(inputs[rows[i:i + batch_size]].to(device))
            predicted.append(torch.cat([axis.argmax(-1), grip.argmax(-1)[:, None]], dim=1).cpu().numpy())
    pred = np.concatenate(predicted)
    truth = actions[rows].cpu().numpy()
    row_axis_accuracy = (pred[:, :6] == truth[:, :6]).mean(axis=1)
    row_axis_bin_mae = np.abs(pred[:, :6] - truth[:, :6]).mean(axis=1)
    pred_values = np.stack([reps[k, pred[:, k]] for k in range(6)], axis=1) / float(horizon)
    true_values = np.stack([reps[k, truth[:, k]] for k in range(6)], axis=1) / float(horizon)
    row_axis_action_mae = np.abs(pred_values - true_values).mean(axis=1)
    row_grip_accuracy = (pred[:, 6] == truth[:, 6]).astype(float)
    row_joint_accuracy = (pred == truth).all(axis=1).astype(float)
    confusion = np.zeros((3, 3), np.int64)
    np.add.at(confusion, (truth[:, 6], pred[:, 6]), 1)
    metrics = {"axis_choice_accuracy": row_axis_accuracy,
               "axis_bin_mae": row_axis_bin_mae,
               "axis_action_mae": row_axis_action_mae,
               "gripper_accuracy": row_grip_accuracy,
               "joint_action_accuracy": row_joint_accuracy}
    eids = np.asarray(episode_ids)[rows]
    per_episode = {}
    for eid in np.unique(eids):
        take = eids == eid
        per_episode[str(int(eid))] = {"rows": int(take.sum()),
                                      **{key: float(values[take].mean()) for key, values in metrics.items()}}
    return {"available": True, "rows": int(len(rows)), "episodes": len(per_episode),
            "transition_weighted": {key: float(values.mean()) for key, values in metrics.items()},
            "episode_equal": {key: float(np.mean([row[key] for row in per_episode.values()]))
                              for key in metrics},
            "gripper_confusion_true_rows_pred_columns": confusion.tolist(),
            "per_episode": per_episode}


def bc_pretrain(args):
    d = read_arrays(args.data)
    S_all = torch.from_numpy(d["states"].astype(np.float32))
    reps, n_bins, _horizon = load_scheme(args.scheme)
    check_actions(d["actions"], n_bins, "bc")
    A_all = torch.from_numpy(d["actions"].astype(np.int64))
    allow_legacy = getattr(args, "allow_legacy_data", False)
    contract = training_contract(d, allow_legacy)
    fp = scheme_fingerprint(reps, _horizon)
    check_data_scheme(args.data, fp, "bc", allow_legacy)
    if S_all.ndim != 2 or S_all.shape[1] != STATE_DIM or len(S_all) != len(A_all) or not torch.isfinite(S_all).all():
        raise SystemExit(f"states 形状应为 [N,{STATE_DIM}]，得到 {tuple(S_all.shape)}")
    masks = load_state_masks(args.data)
    if masks is not None and masks.shape != tuple(S_all.shape):
        raise SystemExit("state_masks 与 states 形状不一致")
    valid_rows = valid_reward_rows(masks, np.arange(len(S_all)), "bc", allow_legacy)
    supervision = bc_supervision_mask(d, len(S_all))
    excluded_forced = int((~supervision).sum())
    valid_rows = valid_rows[supervision[valid_rows]]
    if not len(valid_rows):
        raise SystemExit("BC没有合法监督行（全部为强制扰动或缺失状态），不能把注入动作当教师标签")
    keep = valid_rows
    val_keep = np.empty(0, np.int64)
    eids = load_episode_ids(args.data)
    if eids is None:
        if not allow_legacy:
            raise SystemExit("正式 BC 需要 episode_ids 才能做逐 episode 采样和验证")
        eids = np.arange(len(S_all), dtype=np.int64)
    history_mode = getattr(args, "history_mode", "none")
    if history_mode == "none":
        X_all = S_all
    elif history_mode == "prev_action":
        previous = previous_action_features(d["actions"], eids, reps, _horizon)
        X_all = policy_inputs(S_all, torch.from_numpy(previous), history_mode)
    else:
        raise SystemExit("history-mode 必须是 none 或 prev_action")
    args.sampling_mode = getattr(args, "sampling_mode", "transition")
    if args.sampling_mode not in ("transition", "episode", "case"):
        raise SystemExit("sampling-mode 必须是 transition、episode 或 case")
    if not allow_legacy:
        if not getattr(args, "world_model", None):
            raise SystemExit("正式 BC 需要 --world-model wm.pt，复用 P1 的 train_idx 并保留独立验证轨迹")
        wm_ck = torch.load(args.world_model, map_location="cpu", weights_only=True)
        if wm_ck.get("config", {}).get("scheme_fp") != fp:
            raise SystemExit("BC 使用的世界模型 scheme_fp 与当前 scheme 不一致")
        train_rows = model_training_rows(wm_ck, args.data, len(S_all))
        val_rows = np.asarray(wm_ck["val_idx"], np.int64)
        record_case_exposure(contract, args.data, train_rows, val_rows)
        keep = np.intersect1d(valid_rows, train_rows)
        val_keep = np.intersect1d(valid_rows, val_rows)
        if not len(keep):
            raise SystemExit("世界模型训练划分里没有有效 BC 样本")
    X, A = X_all[keep], A_all[keep]
    sampling_groups = row_case_uids(d)[keep] if args.sampling_mode == "case" else eids[keep]
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or not np.isfinite(args.lr):
        raise SystemExit("BC epochs/batch-size/lr 必须为正数，lr 必须有限")

    torch.manual_seed(args.seed)
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    head = PolicyHead(n_bins=n_bins, hidden=args.hidden, layers=args.layers,
                      state_dim=X_all.shape[1]).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)

    n = len(X)
    for ep in range(args.epochs):
        if args.sampling_mode == "transition":
            idx = torch.randperm(n)
        else:
            idx = torch.from_numpy(sample_rows(np.arange(n), sampling_groups, n,
                                                np.random.default_rng(args.seed + ep),
                                                mode=args.sampling_mode))
        tot, cnt = 0.0, 0
        for i in range(0, n, args.batch_size):
            b = idx[i:i + args.batch_size]
            s, a = X[b].to(dev), A[b].to(dev)
            axis_logits, grip_logits = head(s)
            loss = sum(F.cross_entropy(axis_logits[:, k], a[:, k]) for k in range(6)) / 6
            loss = loss + F.cross_entropy(grip_logits, a[:, 6])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            tot += float(loss.detach()) * len(b); cnt += len(b)
        print(f"[bc] epoch {ep + 1}/{args.epochs} ce {tot / max(cnt, 1):.4f}", flush=True)

    report_path = Path(getattr(args, "report", None) or Path(args.out).with_suffix(".offline.json"))
    report = {"sampling_mode": args.sampling_mode, "history_mode": history_mode,
              "action_context_contract": CONTEXT_CONTRACT,
              "world_model_role": "split provenance only; BC does not require world-model P1 to pass",
              "forced_perturbation_labels_excluded": excluded_forced,
              "data": str(args.data), "world_model": str(getattr(args, "world_model", None)),
              "train": bc_offline_metrics(head, X_all, A_all, keep, eids, reps, _horizon,
                                           dev, args.batch_size),
              "val": bc_offline_metrics(head, X_all, A_all, val_keep, eids, reps, _horizon,
                                         dev, args.batch_size)}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    # 必须带 scheme_fp：evaluate() 只在这个字段存在时才会拒绝错配的 scheme。
    # 不写的话，用 A 训的 head 在 B 下评测会静默按 B 的含义解码下标。
    torch.save({"state_dict": head.state_dict(),
                "config": {"n_bins": n_bins, "hidden": args.hidden, "layers": args.layers,
                           "state_dim": int(X_all.shape[1])},
                "meta": {"method": "bc_pretrain", "scheme_fp": fp,
                         "sampling_mode": args.sampling_mode, "history_mode": history_mode,
                         "action_context_contract": CONTEXT_CONTRACT,
                         "offline_report": str(report_path),
                         **contract}},
               args.out)
    print(f"[bc] saved -> {args.out}; offline report -> {report_path}")


def train(args):
    d = read_arrays(args.data)
    S_all = d["states"].astype(np.float32)
    A_bc = d["actions"].astype(np.int64)
    D_all = d["dones"].astype(bool) if "dones" in d else np.zeros(len(S_all), bool)

    reps, n_bins, horizon = load_scheme(args.scheme)
    check_actions(d["actions"], n_bins, "train")
    if S_all.ndim != 2 or S_all.shape[1] != STATE_DIM or not np.isfinite(S_all).all():
        raise SystemExit(f"states 形状应为 [N,{STATE_DIM}]，得到 {S_all.shape}")
    if len(A_bc) != len(S_all) or D_all.shape != (len(S_all),):
        raise SystemExit("states/actions/dones 长度或形状不一致")
    allow_legacy = getattr(args, "allow_legacy_data", False)
    contract = training_contract(d, allow_legacy)
    args._training_contract = contract
    fp = scheme_fingerprint(reps, horizon)
    check_data_scheme(args.data, fp, "train", allow_legacy)

    # 保守排除终止转移的起点，避免把已完成/临近截断的状态当成完整想象窗口。
    # 注意 npz.states 是动作前状态，dones 标记的是对应动作后的终止，而非该状态已终止。
    cand = np.where(~D_all)[0]
    if len(cand) == 0:
        raise SystemExit("数据里没有非终止转移（dones 全为 True），无法构造想象起点")
    # 再筛掉 obj/goal 读不到的起点 —— 那些样本的距离奖励没有定义（见 valid_reward_rows）
    masks = load_state_masks(args.data)
    if masks is not None and masks.shape != S_all.shape:
        raise SystemExit("state_masks 与 states 形状不一致")
    cand = valid_reward_rows(masks, cand, "train", allow_legacy)

    if args.log_every < 1:
        raise SystemExit("--log-every 必须 >= 1")
    if args.batch_size < 2:
        raise SystemExit("--batch-size 必须 >= 2（1 时批次 std/var 恒为 0，回报归一化会 NaN）")
    if args.horizon < 1:
        raise SystemExit("--horizon（想象长度）必须 >= 1")
    if args.steps < 1 or args.save_every < 0:
        raise SystemExit("--steps 必须 >= 1，--save-every 必须 >= 0")
    if args.bootstrap:
        raise SystemExit("本版本只支持有限 horizon BPTT；--bootstrap 尚未实现可靠的 target value "
                         "与状态价值梯度，不能通过 detach 整个 V(s_K) 冒充长程优化")
    if args.tau <= 0:
        raise SystemExit("--tau 必须 > 0（gumbel_softmax 会除零）")
    for name in ("lr", "gamma", "tau", "min_ret_std", "max_grad_norm", "success_temp",
                 "success_eps", "success_bonus", "vf_coef", "bc_coef", "sens_threshold"):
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
    if args.success_eps <= 0 or args.success_bonus < 0 or args.sens_threshold < 0:
        raise SystemExit("success-eps 必须为正，success-bonus/sens-threshold 不能为负")
    uncertainty_coef = getattr(args, "uncertainty_coef", 1.0)
    model_mode = getattr(args, "model_mode", "sample")
    if not np.isfinite(uncertainty_coef) or uncertainty_coef < 0:
        raise SystemExit("--uncertainty-coef 必须为有限非负数")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    goal_deltas_np = None if allow_legacy else goal_prototype_deltas(contract["goal_spec"])
    goal_deltas = (None if goal_deltas_np is None else
                   torch.from_numpy(goal_deltas_np).to(device=dev, dtype=torch.float32))
    wm_ck = torch.load(args.world_model, map_location="cpu", weights_only=True)
    wm_history_mode = wm_ck.get("config", {}).get("history_mode", "none")
    if wm_history_mode not in ("none", "prev_action"):
        raise SystemExit("世界模型checkpoint的history_mode不受支持")
    if wm_ck.get("config", {}).get("action_context_contract", CONTEXT_CONTRACT) != CONTEXT_CONTRACT:
        raise SystemExit("世界模型的上一动作编码契约不受支持")
    wm_fp = wm_ck.get("config", {}).get("scheme_fp")
    if wm_fp is None and not allow_legacy:
        raise SystemExit("世界模型缺 scheme_fp；正式 BPTT 需要重训带完整契约的模型")
    if wm_fp is not None and wm_fp != fp:
        raise SystemExit(
            f"世界模型是用另一份 scheme 训的（{wm_fp} vs {fp}）。动作语义不同，"
            f"BPTT 的梯度没有意义 —— 用训练世界模型时的同一份 --scheme。")
    if not allow_legacy:
        train_idx = model_training_rows(wm_ck, args.data, len(S_all))
        record_case_exposure(contract, args.data, train_idx, np.asarray(wm_ck["val_idx"]))
        cand = np.intersect1d(cand, train_idx)
        if not len(cand):
            raise SystemExit("世界模型训练划分里没有可用于想象的有效起点")
    wm = load_model(args.world_model, dev).to(dev)
    if getattr(wm, "history_mode", "none") != wm_history_mode:
        raise SystemExit("世界模型实例与checkpoint的history_mode不一致")
    for p in wm.parameters():
        p.requires_grad_(False)
    wm.eval()

    requested_history = getattr(args, "history_mode", None)
    if args.init:
        ck = torch.load(args.init, map_location=dev, weights_only=True)
        head_config, init_meta = head_configuration(ck)
        if init_meta.get("scheme_fp") != fp and not (allow_legacy and init_meta.get("scheme_fp") is None):
            raise SystemExit("--init PolicyHead 的 scheme_fp 与当前 scheme 不一致")
        for key in ("state_contract", "task", "goal_spec"):
            if not allow_legacy and init_meta.get(key) != contract.get(key):
                raise SystemExit(f"--init PolicyHead 的 {key} 与当前任务数据不一致")
        for key in ("train_episode_uids", "val_episode_uids", "train_case_uids", "val_case_uids"):
            contract[key] = sorted(set(contract.get(key, [])) | set(init_meta.get(key, [])))
        contract["case_uid_tracking"] = bool(contract["train_episode_uids"] and contract["val_episode_uids"])
        for key in ("hidden", "layers"):
            if getattr(args, key, None) is not None and getattr(args, key) != head_config[key]:
                raise SystemExit(f"--init 的 {key} 与显式 --{key} 参数不一致")
        if n_bins != head_config["n_bins"]:
            raise SystemExit("--init n_bins与scheme不一致")
        history_mode = init_meta["history_mode"]
        if requested_history is not None and requested_history != history_mode:
            raise SystemExit("显式 --history-mode 与 --init PolicyHead 不一致")
        head = PolicyHead(**head_config).to(dev)
        head.load_state_dict(ck["state_dict"])
        print(f"[mbrl] 从 {args.init} 初始化 PolicyHead")
    else:
        history_mode = requested_history or wm_history_mode
        head_config = {"n_bins": n_bins, "hidden": getattr(args, "hidden", None) or 256,
                       "layers": getattr(args, "layers", None) or 3,
                       "state_dim": STATE_DIM + (ACTION_DIM if history_mode == "prev_action" else 0)}
        head = PolicyHead(**head_config).to(dev)
    args.hidden, args.layers = head_config["hidden"], head_config["layers"]
    args.history_mode = history_mode
    args._wm_history_mode = wm_history_mode
    args._history_compatible = check_history_compatibility(history_mode, wm_history_mode, allow_legacy)
    supervision = bc_supervision_mask(d, len(S_all))
    if args.bc_coef > 0 and not supervision[cand].any():
        raise SystemExit("训练划分没有合法BC监督行；请保留policy/recovery标签，或显式 --bc-coef 0")
    args._forced_perturbation_labels_excluded = int((~supervision).sum())
    eids = load_episode_ids(args.data)
    args.sampling_mode = getattr(args, "sampling_mode", "transition")
    if args.sampling_mode not in ("transition", "episode", "case"):
        raise SystemExit("sampling-mode 必须是 transition、episode 或 case")
    if args.sampling_mode == "episode" and eids is None:
        raise SystemExit("episode采样需要逐转移episode_ids")
    sampling_groups = (row_case_uids(d) if args.sampling_mode == "case"
                       else (eids if eids is not None else np.arange(len(S_all))))
    history_required = history_mode == "prev_action" or wm_history_mode == "prev_action"
    if history_required:
        if eids is None:
            raise SystemExit("历史策略/WM需要逐转移episode_ids，不能为中段起点伪造零history")
        P_all = previous_action_features(d["actions"], eids, reps, horizon)
    else:
        P_all = np.zeros((len(S_all), ACTION_DIM), np.float32)

    critic = nn.Sequential(nn.Linear(head.state_dim, args.hidden), nn.SiLU(),
                           nn.Linear(args.hidden, args.hidden), nn.SiLU(),
                           nn.Linear(args.hidden, 1)).to(dev)
    opt = torch.optim.AdamW(list(head.parameters()) + list(critic.parameters()),
                            lr=args.lr, weight_decay=1e-4)

    S_t = torch.from_numpy(S_all).to(dev)
    A_t = torch.from_numpy(A_bc).to(dev)
    P_t = torch.from_numpy(P_all).to(dev)
    supervision_t = torch.from_numpy(supervision).to(dev)
    rng = np.random.default_rng(args.seed)
    bc_rng = np.random.default_rng(args.seed + 1)
    bc_candidates = cand[supervision[cand]]
    hist = []

    for step in range(1, args.steps + 1):
        b = torch.from_numpy(sample_rows(cand, sampling_groups, args.batch_size, rng,
                                        mode=args.sampling_mode,
                                        replace=len(cand) < args.batch_size)).to(dev)
        s0 = S_t[b]
        s = s0
        previous0 = P_t[b]
        previous = previous0
        inputs0 = policy_inputs(s0, previous0, history_mode)

        # ---- 想象 rollout（世界模型冻结，梯度只到 head）----
        gamma = args.gamma
        ret = torch.zeros(s.shape[0], device=dev)
        disc = 1.0
        prev_dist = goal_distance(s, goal_deltas)
        # goal 在一条 episode 里是常量。世界模型也预测 goal 维，如果原样往下滚，
        # 策略可以靠"把预测的 goal 挪到物体旁边"来降低距离 —— 典型的 model-based
        # reward hacking，而且 dD/da 诊断看不出来。每步都把 goal 钉回初值。
        goal0 = s0[..., 10:13]
        # 起点已在代理成功区时也不能重新领取 bonus。
        won = prev_dist.detach() < args.success_eps
        members = (torch.randint(wm.n_models, (len(s),), device=dev)
                   if getattr(wm, "n_models", 0) and model_mode == "sample" else None)
        uncertainty_sum = torch.zeros_like(ret)
        a0 = None
        for k in range(args.horizon):
            axis_logits, grip_logits = head(policy_inputs(s, previous, history_mode))
            a_soft = soft_action(axis_logits, grip_logits, reps, horizon,
                                 tau=args.tau, hard=(args.action_mode == "hard_ste"))
            if k == 0:
                a0 = a_soft
            s, uncertainty = model_step_and_uncertainty(wm, s, a_soft, members,
                                                        previous_action=previous)
            s = torch.cat([s[..., :10], goal0], dim=-1)  # 只保留前 10 维的计算图
            # 前向是本步实际bin动作，反向保留STE；不能detach或塞入下一条教师动作。
            previous = a_soft
            r, dist = shaped_reward(s, args.success_eps, prev_dist,
                                    args.success_bonus, args.success_temp, won=won, gamma=gamma,
                                    goal_deltas=goal_deltas)
            r = r - uncertainty_coef * uncertainty
            uncertainty_sum = uncertainty_sum + disc * uncertainty
            # 成功只认一次：进入过就不再给（否则在 eps 附近来回抖动能反复刷 bonus）
            won = won | (dist.detach() < args.success_eps)
            prev_dist = dist
            ret = ret + disc * r
            disc = disc * gamma

        # ---- 策略目标：直接最大化想象回报（pathwise / BPTT）----
        # [!] 这里**不能**写成 (ret - ret.mean()) 再取均值：中心化后的批次均值恒为 0，
        # 策略项梯度被抵消，训练就只剩 critic 和 BC 在动（旧版本的 bug）。
        # 世界模型可微，最大化 return 本身就是正确的 pathwise 目标；只需对**尺度**
        # 归一化，避免 return ~O(10) 时 policy 项压过 BC 项。
        ret_std = ret.detach().std(unbiased=False).clamp_min(args.min_ret_std)
        policy_loss = -(ret / ret_std).mean()

        # ---- critic：回归**原始**回报，MSE 按回报方差归一化（量级 1e3 的梯度问题）----
        v = critic(inputs0).squeeze(-1)
        v_target = ret.detach()
        v_var = v_target.var(unbiased=False).clamp_min(args.min_ret_std ** 2)
        v_loss = F.mse_loss(v, v_target) / v_var

        # ---- BC 正则：防止策略头漂离数据分布 ----
        if args.bc_coef > 0:
            # 独立的非forced标签池也按同一case/episode口径采样。不能因过滤扰动行而
            # 悄悄改变监督权重；actor的起点仍覆盖扰动状态，便于学习恢复。
            bc_index = torch.from_numpy(sample_rows(
                bc_candidates, sampling_groups, args.batch_size, bc_rng,
                mode=args.sampling_mode, replace=len(bc_candidates) < args.batch_size)).to(dev)
            bc_inputs = policy_inputs(S_t[bc_index], P_t[bc_index], history_mode)
            target_actions = A_t[bc_index]
            bc_rows = len(bc_index)
        else:
            labeled = supervision_t[b]
            bc_rows = int(labeled.sum())
            bc_inputs = inputs0[labeled]
            target_actions = A_t[b][labeled]
        if bc_rows:
            axis_logits0, grip_logits0 = head(bc_inputs)
            bc = sum(F.cross_entropy(axis_logits0[:, k], target_actions[:, k]) for k in range(6)) / 6
            bc = bc + F.cross_entropy(grip_logits0, target_actions[:, 6])
        else:
            bc = torch.zeros((), device=dev)  # logged explicitly; forced actions supply no teacher targets

        loss = policy_loss + args.vf_coef * v_loss + args.bc_coef * bc

        # ---- P1 核心诊断：∂dist/∂a + 策略项自己的梯度范数 ----
        # 这里仅检查模型内的局部信号。尚未接触时真实导数也可以为0，错误模型也可以
        # 有大导数，所以它不能替代接触数据、动作对照及真实环境评测。
        # policy_grad 则直接回答"策略项到底有没有在训练"——旧 bug 下它恒为 0。
        sens, grip_sens, pg_grad = None, None, None
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            with torch.enable_grad():
                # 探针必须与训练**同一个量**：goal 钉回初值、滚几步、只看 6 个运动轴。
                # 旧探针让世界模型自由预测 goal 再算距离，测到的是"动作能否推动预测
                # 出来的 goal"—— 而训练图里那一路已经被 cat 切断了，于是 dD/da 会在
                # 物体根本推不动的情况下照样过阈值。
                a_probe = a0.detach().clone().requires_grad_(True)
                s_probe = s0.detach()
                previous_probe = previous0.detach()
                goal_p = s_probe[..., 10:13]
                d_probe = torch.zeros(s_probe.shape[0], device=dev)
                for _ in range(min(4, args.horizon)):
                    kwargs = ({"previous_action": previous_probe}
                              if wm_history_mode == "prev_action" else {})
                    s_probe = wm.step(s_probe, a_probe, requires_grad=True, **kwargs)
                    s_probe = torch.cat([s_probe[..., :10], goal_p], dim=-1)
                    previous_probe = a_probe
                    d_probe = d_probe + goal_distance(s_probe, goal_deltas)
                g_probe = (torch.autograd.grad(d_probe.sum(), a_probe, allow_unused=True)[0]
                           if d_probe.requires_grad else None)
                g_probe = torch.zeros_like(a_probe) if g_probe is None else g_probe.detach()
                sens = float(g_probe[..., :6].abs().mean())      # 只统计 6 个运动轴
                grip_sens = float(g_probe[..., 6].abs().mean())  # 夹爪单独看
                gs = (torch.autograd.grad(policy_loss,
                                         [p for p in head.parameters() if p.requires_grad],
                                         retain_graph=True, allow_unused=True)
                      if policy_loss.requires_grad else [])
                _sq = torch.zeros((), device=dev)
                for g in gs:
                    if g is not None:
                        _sq = _sq + (g.detach() ** 2).sum()
                pg_grad = float(torch.sqrt(_sq))
            if sens < args.sens_threshold:
                print(f"[mbrl] [!] dD/da ≈ {sens:.2e} < {args.sens_threshold:.0e}："
                      f"本批模型导数较小；需检查接触覆盖/真实有限差分，不能单独据此判 P1。", flush=True)
            if pg_grad < 1e-12:
                print("[mbrl] [!] 策略项梯度为 0：请检查计算图、策略饱和、奖励及动作对物体的作用。"
                      "历史回报中心化bug也会出现此现象。", flush=True)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        # 两个网络必须分别裁剪。critic 大误差曾把 actor 的实际梯度一起压至近零。
        gn = nn.utils.clip_grad_norm_(head.parameters(), args.max_grad_norm)
        critic_gn = nn.utils.clip_grad_norm_(critic.parameters(), args.max_grad_norm)
        if not torch.isfinite(loss) or not torch.isfinite(gn) or not torch.isfinite(critic_gn):
            raise SystemExit(f"step={step} 出现非有限 loss/梯度，已停止，未写本步 checkpoint")
        opt.step()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            rec = {"step": step, "ret": float(ret.mean().detach()), "ret_std": float(ret_std),
                   "policy_loss": float(policy_loss.detach()), "policy_grad": pg_grad,
                   "dD_da": sens, "dD_da_grip": grip_sens,
                   "v_loss": float(v_loss.detach()), "bc": float(bc.detach()),
                   "bc_rows": bc_rows,
                   "grad_norm": float(gn), "critic_grad_norm": float(critic_gn),
                   "uncertainty": float(uncertainty_sum.mean().detach()),
                   "dist": float(dist.mean().detach())}
            hist.append(rec)
            print(f"[mbrl] step {step}/{args.steps} ret {rec['ret']:.4f} "
                  f"ret_std {rec['ret_std']:.4f} pg_grad {pg_grad:.2e} "
                  f"dD/da {sens:.2e} v {rec['v_loss']:.4f} bc {rec['bc']:.4f} "
                  f"gn {rec['grad_norm']:.2f} dist {rec['dist']:.4f}", flush=True)
        if args.save_every and step % args.save_every == 0:
            _save(head, critic, n_bins, args, fp, suffix=f"_{step}")

    _save(head, critic, n_bins, args, fp, suffix="_final")
    _write_report(args, hist)
    print("[mbrl] 模型导数/策略梯度仅是实现诊断；P1 仍需独立真实轨迹、接触验证与模型误差，"
          "策略是否改善必须配对评测。", flush=True)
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
                    "action_mode": args.action_mode,
                    "model_mode": getattr(args, "model_mode", "sample"),
                    "uncertainty_coef": getattr(args, "uncertainty_coef", 1.0),
                    "history_mode": getattr(args, "history_mode", "none"),
                    "world_model_history_mode": getattr(args, "_wm_history_mode", "none"),
                    "history_compatible": getattr(args, "_history_compatible", True),
                    "action_context_contract": CONTEXT_CONTRACT,
                    "sampling_mode": getattr(args, "sampling_mode", "transition"),
                    "bc_sampling": "independent non-forced pool; same sampling_mode as actor",
                    "diagnostic_only": bool(getattr(args, "allow_legacy_data", False)),
                    "forced_perturbation_labels_excluded": getattr(args, "_forced_perturbation_labels_excluded", 0),
                   "data": str(args.data), "world_model": str(args.world_model)},
        "dD_da": {"threshold": args.sens_threshold, "first": sens[0] if sens else None,
                  "last": sens[-1] if sens else None, "median": med,
                  "max": max(sens) if sens else None,
                   "above_threshold": bool(med is not None and med >= args.sens_threshold),
                   "diagnostic_only": True,
                   "probe": "最多4步恒定动作、ensemble均值、goal/prototype钉初值、上一动作递推、仅统计6个运动轴"},
        "dD_da_grip": [h.get("dD_da_grip") for h in hist
                       if h.get("dD_da_grip") is not None],
        "policy_grad": {"first": pgrad[0] if pgrad else None,
                        "last": pgrad[-1] if pgrad else None,
                        "nonzero": bool(pgrad and min(pgrad) > 1e-12)},
        "state_contract": getattr(args, "_training_contract", {}),
        "p1": {"status": "not_evaluated", "pass": False,
               "reason": "模型导数不能证明真实动力学准确；请查看独立真实数据的 world_model eval 报告"},
        "history": hist,
    }
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[mbrl] report -> {p}  (dD/da median {med}; diagnostic only)")


def _save(head, critic, n_bins, args, scheme_fp=None, suffix=""):
    p = Path(args.out)
    out = p.with_name(p.stem + suffix + p.suffix)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": head.state_dict(),
                "critic": critic.state_dict(),
                "config": {"n_bins": n_bins, "hidden": args.hidden, "layers": args.layers,
                           "state_dim": head.state_dim},
                "meta": {"method": "mbrl_bptt", "horizon": args.horizon,
                         "action_mode": args.action_mode,
                         "history_mode": getattr(args, "history_mode", "none"),
                         "action_context_contract": CONTEXT_CONTRACT,
                         "world_model_history_mode": getattr(args, "_wm_history_mode", "none"),
                         "history_compatible": getattr(args, "_history_compatible", True),
                         "sampling_mode": getattr(args, "sampling_mode", "transition"),
                         "diagnostic_only": bool(getattr(args, "allow_legacy_data", False)),
                         "scheme_fp": scheme_fp,
                          **getattr(args, "_training_contract", {}),
                         "world_model": str(args.world_model)}}, out)


def evaluate(args):
    """在真实环境里跑 PolicyHead（贪心），报告成功率。用于确认 MBRL 没把策略训坏。

    用同任务、同初态比较 head_bc 与 head_bptt；不能把特权状态成绩称作视觉 VLM 提升：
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

    fp = scheme_fingerprint(reps, horizon)
    head, meta = load_policy_head(args.head, dev)
    head_fp = meta.get("scheme_fp")
    allow_legacy = getattr(args, "allow_legacy_data", False)
    if head_fp is None:
        if not allow_legacy:
            raise SystemExit("head 缺 scheme_fp；旧 head 实验需显式 --allow-legacy-data")
        print("[eval] [!] 这个 head 没有 scheme_fp（旧格式或旧版 bc 产物）：无法确认"
              "它的下标用的是同一份 scheme。配对比较前请重训一次。", flush=True)
    elif head_fp != fp:
        raise SystemExit(f"PolicyHead 是在另一份 scheme 上训的（{head_fp} vs {fp}），"
                         f"它的 argmax 下标在当前 scheme 下不是同一个动作")
    if head.n_bins != n_bins:
        raise SystemExit("PolicyHead n_bins 与 scheme 不一致")
    history_mode = meta.get("history_mode", "none")
    expected_state_dim = STATE_DIM + (ACTION_DIM if history_mode == "prev_action" else 0)
    if history_mode not in ("none", "prev_action") or head.state_dim != expected_state_dim:
        raise SystemExit("PolicyHead history_mode/state_dim 契约不一致")
    if not allow_legacy and (meta.get("state_contract") != STATE_CONTRACT or not meta.get("task")):
        raise SystemExit("head 缺受支持的单任务目标契约；不能报告为正式评测")

    env = LiberoRLEnv(bddl_files_dir=args.bddl_dir, scheme_artifact=args.scheme,
                      max_steps=args.max_steps, init_dir=args.init_dir,
                      world_state_goal_offset=getattr(args, "goal_offset", [0.0, 0.0, 0.0]))
    bddl_dir = Path(args.bddl_dir or env.bddl_files_dir)
    if args.tasks:
        tasks = list(args.tasks)
    elif meta.get("task"):
        tasks = [meta["task"]]
    else:
        tasks = sorted(f.stem for f in bddl_dir.glob("*.bddl"))
    if not tasks:
        raise SystemExit(f"bddl 目录为空：{bddl_dir}")
    if not allow_legacy and tasks != [meta["task"]]:
        raise SystemExit(f"此 head 只针对任务 {meta['task']!r}，不能评测其他任务或混合任务")

    if args.init_dir is None:
        print("[eval] [!] 没给 --init-dir：所有 episode 都是 seed-only 重置，"
              "这不是 LIBERO-Pro 口径，分数只能当冒烟。", flush=True)

    per_task = args.episodes_per_task if args.episodes_per_task is not None else args.episodes
    init_offset = getattr(args, "init_offset", 0)
    if per_task < 1 or args.max_steps < 1 or init_offset < 0:
        raise SystemExit("episodes-per-task/episodes 与 max-steps 必须为正整数，init-offset 必须非负")
    video_every = getattr(args, "save_video_every", 0)
    fps = getattr(args, "fps", 30)
    if video_every < 0 or fps < 1:
        raise SystemExit("save-video-every 不能为负，fps 必须为正整数")
    video_ok = video_every > 0
    agentview_frame = write_video = None
    if video_ok:
        try:
            import imageio.v2  # noqa: F401
            from eval_vla import agentview_frame, write_video
        except ImportError as exc:
            print(f"[eval] [!] 没有 imageio（{exc}）：关闭录像，继续评测。", flush=True)
            video_ok = False
    video_root = ((Path(args.out).parent if args.out else Path(".")) /
                  "videos" / Path(args.head).stem)

    details, succ, total = [], 0, 0
    exposed_uids = set().union(*(set(meta.get(key, [])) for key in
                                ("train_episode_uids", "val_episode_uids", "train_case_uids", "val_case_uids")))
    evaluated_uids = set()
    all_tasks_have_inits = True
    for ti, task in enumerate(tasks):
        init_file, inits = resolve_task_inits(env, task)
        if args.init_dir is not None and (not inits or init_offset + per_task > len(inits)):
            raise SystemExit("--init-dir 必须含足够的独立初态；请调整 --init-offset/episodes，不会循环复用或退化为seed-only")
        if inits:
            print(f"[eval] {task}: init {init_file}（{len(inits)} 条，从 {init_offset} 起取独立初态）", flush=True)
        else:
            all_tasks_have_inits = False
        for ep in range(per_task):
            seed = args.seed + ti * 1000 + init_offset + ep
            init_idx = None
            if inits:
                init_idx = init_offset + ep
                # apply_now=False：此刻 self._env 可能还是上一个任务的仿真器，
                # 立刻应用会把这个任务的 init 灌进旧 sim（见 env.set_init_state 注释）
                env.set_init_state(inits[init_idx], apply_now=False)
            else:
                # env._init_state 不随任务切换自动清空：不清的话会把上一个任务的
                # 初始状态带到这个任务上（静默串味）。
                env.set_init_state(None)
            obs = env.reset(task, seed=seed)
            uid = None
            if not allow_legacy:
                actual_spec = env.world_state_goal_spec()
                expected_spec = meta.get("goal_spec", {})
                # goal_representation is calibrated shaping metadata; the simulator
                # can verify only the physical BDDL binding and median state anchor.
                for key in ("predicate", "object", "target", "target_kind", "goal_offset"):
                    if actual_spec.get(key) != expected_spec.get(key):
                        raise SystemExit(f"评测环境的目标 {key} 与 head 不一致；请核对任务及 --goal-offset")
                bddl = Path(task) if Path(task).is_file() else bddl_dir / (Path(task).stem + ".bddl")
                uid = episode_uid(bddl.read_bytes(), inits[init_idx] if inits else None, seed, actual_spec)
                if uid in exposed_uids:
                    raise SystemExit("评测初态已用于head/世界模型训练或验证选择；请改 --init-offset 使用独立用例")
                if uid in evaluated_uids:
                    raise SystemExit("评测包含重复初态；不能通过循环或重复init虚增样本数")
                evaluated_uids.add(uid)
            record = video_ok and ep % video_every == 0
            frames = []
            if record:
                frame = agentview_frame(obs)
                if frame is not None:
                    frames.append(frame)
            done, truncated, info, steps = False, False, {}, 0
            previous_action = np.zeros(ACTION_DIM, np.float32)
            for t in range(args.max_steps):
                steps = t + 1
                ws, _m = env.world_state()
                if np.asarray(ws).shape != (STATE_DIM,) or not np.isfinite(ws).all():
                    raise SystemExit("评测 world_state 不是有限的13维状态")
                if not allow_legacy and not (np.asarray(_m) > 0.5).all():
                    raise SystemExit("评测 world_state 存在缺失维度，不能给 PolicyHead 喂零坐标")
                policy_input = policy_inputs(ws, previous_action, history_mode)
                with torch.no_grad():
                    al, gl = head(torch.from_numpy(policy_input).float().to(dev).unsqueeze(0))
                    a = np.array([al[0, k].argmax().item() for k in range(6)]
                                 + [gl[0].argmax().item()], dtype=np.int64)
                # env.step 要的是**有符号 bin**（to_env_action 做下标 -> bin 的转换）
                obs, _r, done, info = env.step(
                    to_env_action(a, [n_bins] * 6 + [3]))
                previous_action = action_features(a, reps, horizon)
                if record:
                    frame = agentview_frame(obs)
                    if frame is not None:
                        frames.append(frame)
                if done:
                    break
            else:
                truncated = True
            # done = terminated or truncated；用 info 里的分项，别自己推
            truncated = bool(info.get("truncated", truncated))
            ok = bool(info.get("success")) if done else False
            video_rel = None
            if record and frames:
                name = (f"{Path(task).stem}_init{init_idx}_seed{seed}_"
                        f"success{int(ok)}.mp4")
                video_path = video_root / name
                try:
                    write_video(video_path, frames, fps)
                    video_rel = str(video_path)
                except Exception as exc:
                    print(f"[eval] [!] 录像失败（{name}）：{exc}", flush=True)
            succ += int(ok)
            total += 1
            details.append({"task": task, "seed": seed, "init_idx": init_idx,
                            "success": ok, "steps": steps, "truncated": truncated,
                            "episode_uid": uid,
                            "init_file": init_file,
                            "video": video_rel})
            print(f"[eval] {task[:40]} ep {ep + 1}/{per_task} seed={seed} "
                  f"init={init_idx} success={ok} steps={steps}", flush=True)

    rate = succ / max(total, 1)
    print(f"[eval] success {succ}/{total} = {rate:.3f}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(
            {"head": str(args.head), "scheme": str(args.scheme),
             "bddl_dir": str(bddl_dir), "init_dir": str(args.init_dir),
              "seed": args.seed, "init_offset": init_offset,
              "episodes_per_task": per_task, "max_steps": args.max_steps,
             "liberopro_protocol": bool(args.init_dir is not None and all_tasks_have_inits),
             "successes": succ, "episodes": total, "success_rate": rate,
              "policy_input": ("privileged_world_state_13d" if history_mode == "none" else
                               "privileged_world_state_13d+previous_action_7d"),
              "head_meta": meta,
              "evaluation_scope": "single_task_privileged_state_subset",
              "case_disjoint_verified": bool(exposed_uids and not allow_legacy),
             "details": details}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[eval] report -> {args.out}")
    env.close()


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
        p.add_argument("--allow-legacy-data", action="store_true",
                       help="仅用于旧数据/解析动力学实验，放宽缺失元信息检查；不能据此声称真实P1通过")

    b = sub.add_parser("bc"); common(b)
    b.add_argument("--data", required=True)
    b.add_argument("--world-model", default=None,
                   help="正式BC必须使用P1世界模型的train_idx，避免混入验证轨迹")
    b.add_argument("--out", default="./head_bc.pt")
    b.add_argument("--epochs", type=int, default=20)
    b.add_argument("--sampling-mode", choices=("transition", "episode", "case"), default="transition")
    b.add_argument("--history-mode", choices=("none", "prev_action"), default="none",
                   help="prev_action adds the previous physical 7-D decision as policy context")
    b.add_argument("--report", default=None,
                   help="离线逐 transition/episode 动作误差（默认 <out>.offline.json）")

    t = sub.add_parser("train"); common(t)
    t.set_defaults(hidden=None, layers=None)
    t.add_argument("--data", required=True)
    t.add_argument("--world-model", required=True)
    t.add_argument("--init", default=None)
    t.add_argument("--history-mode", choices=("none", "prev_action"), default=None,
                   help="默认继承init head（未指定init则继承WM）；显式值必须与init一致")
    t.add_argument("--sampling-mode", choices=("transition", "episode", "case"), default="transition",
                   help="actor起点与独立BC正则标签池均用此口径；case按physical case均衡，不按rollout数/时长加权")
    t.add_argument("--out", default="./head_mbrl.pt")
    t.add_argument("--steps", type=int, default=20000)
    t.add_argument("--horizon", type=int, default=32)
    t.add_argument("--gamma", type=float, default=0.99)
    t.add_argument("--tau", type=float, default=1.0)
    t.add_argument("--action-mode", choices=("hard_ste", "soft"), default="hard_ste",
                   help="hard_ste：前向是 one-hot bin（与世界模型训练分布一致），梯度走 STE；"
                        "soft：Gumbel 软组合（OOD，只作消融）")
    t.add_argument("--model-mode", choices=("sample", "mean"), default="sample",
                   help="sample：每条想象轨迹固定一个ensemble成员；mean：均值模型消融")
    t.add_argument("--uncertainty-coef", type=float, default=1.0,
                   help="ensemble位置分歧惩罚权重；分歧小不保证模型准确")
    t.add_argument("--success-eps", type=float, default=0.05)
    t.add_argument("--success-bonus", type=float, default=1.0)
    t.add_argument("--success-temp", type=float, default=0.01,
                   help="成功项的 sigmoid 温度（米）；越小越接近硬门，梯度越尖")
    t.add_argument("--bootstrap", action="store_true",
                    help="保留旧CLI以给出明确错误：本版本不支持可靠bootstrap")
    t.add_argument("--vf-coef", type=float, default=0.5)
    t.add_argument("--bc-coef", type=float, default=0.1)
    t.add_argument("--max-grad-norm", type=float, default=1.0)
    t.add_argument("--min-ret-std", type=float, default=1e-2,
                   help="回报尺度归一化的下界，防止整批 return 几乎相同时把梯度放大")
    t.add_argument("--sens-threshold", type=float, default=1e-3,
                    help="模型导数诊断参考线，不能单独作为P1 go/no-go")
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
    e.add_argument("--goal-offset", type=float, nargs=3, default=[0.0, 0.0, 0.0],
                   help="与采集时相同的固定目标锚点偏移，单位米")
    e.add_argument("--init-offset", type=int, default=0,
                   help="从该初态索引开始评测；不循环复用，且排除head/世界模型见过的UID")
    e.add_argument("--allow-legacy-data", action="store_true",
                   help="仅为旧head做实验冒烟，放宽目标元信息核验")
    e.add_argument("--episodes-per-task", type=int, default=None,
                   help="每个任务跑几集（默认用 --episodes）")
    e.add_argument("--episodes", type=int, default=20,
                   help="每个任务跑几集（--episodes-per-task 未给时用它）")
    e.add_argument("--max-steps", type=int, default=300)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--out", default=None, help="逐集结果 JSON（含 task/seed/init_idx/success）")
    e.add_argument("--save-video-every", type=int, default=0,
                   help="每多少集保存一段 agentview mp4（0=关闭）")
    e.add_argument("--fps", type=int, default=30, help="录像帧率")
    e.add_argument("--device", default=None)

    args = ap.parse_args()
    {"bc": bc_pretrain, "train": train, "eval": evaluate}[args.cmd](args)


if __name__ == "__main__":
    main()
