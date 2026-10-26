#!/usr/bin/env python3
"""MBRL 管线回归测试（不需要 LIBERO、不需要 pytest）。

    python rl/test_mbrl_smoke.py            # 全部跑一遍
    python rl/test_mbrl_smoke.py -k grad    # 只跑名字里含 grad 的

覆盖的是**已修过的 bug**，不是"跑通就行"的冒烟：

1. 策略目标梯度被抵消（旧实现中心化后取均值，梯度恒为 0）——最要命的一条。
2. 世界模型 BPTT：requires_grad=True 必须把梯度传回动作，False 必须不建图。
3. 夹爪编码：0/1/2 → -1/+1/0（与 env_libero.GRIP_TO_ACTION 一致）。
4. 动作越界守卫：有符号 bin 混进"选项下标"必须报错，不能静默取错代表值。
5. shaped_reward 的成功项必须可微（旧的 0/1 硬门梯度为 0）。
6. 世界模型训练/评估：按 episode 切分、open_loop_final 落盘、线性数据能学。
7. 端到端：真实 train() 循环能把策略往"靠近目标"的方向推。
8. 奖励前提：obj/goal 读不到（mask=0）时必须拒绝训练，不能拿 0 当坐标。
9. 数据指纹：npz 的 scheme 与当前 scheme 不同源时必须拒绝。
10. 分片合并：episode_ids 必须重编号，否则按 episode 切分会泄漏。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

import merge_shards  # noqa: E402
import mbrl_jev  # noqa: E402
import world_model  # noqa: E402
from mbrl_jev import (PolicyHead, check_actions, goal_distance, load_scheme,
                      shaped_reward, soft_action)  # noqa: E402
from world_model import GRIPPER_VALUES, ResidualEnsemble, normalize_action  # noqa: E402

N_BINS = 33
HALF = (N_BINS - 1) // 2          # 16
STATE_DIM = 13
GOAL_XYZ = 0.5


def make_scheme(path: Path, horizon: int = 1) -> Path:
    """最小 scheme：reps[d][i] = i - 16（与真实 scheme 的单调性一致）。"""
    reps = np.stack([np.arange(N_BINS, dtype=np.float64) - HALF] * 6)
    path.write_text(json.dumps({"n_bins": N_BINS, "horizon": horizon,
                                "reps": reps.tolist()}), encoding="utf-8")
    return path


def toy_reps():
    return np.stack([np.arange(N_BINS, dtype=np.float64) - HALF] * 6)


def make_transitions(path: Path, n=600, n_ep=30, seed=0):
    """随机状态 + 合法动作下标；dones 里放几条 True，用来验证"起点过滤"。"""
    rng = np.random.default_rng(seed)
    S = np.zeros((n, STATE_DIM), np.float32)
    S[:, 7:10] = rng.uniform(0.3, 0.7, (n, 3))
    S[:, 10:13] = GOAL_XYZ
    A = rng.integers(0, N_BINS, (n, 7))
    A[:, 6] = rng.integers(0, 3, n)
    D = np.zeros(n, bool)
    D[np.linspace(20, n - 20, 5).astype(int)] = True
    EID = np.repeat(np.arange(n_ep), int(np.ceil(n / n_ep)))[:n]
    ep_succ = np.zeros(n_ep, bool)
    np.savez_compressed(path, states=S, actions=A.astype(np.int64),
                        next_states=S.copy(), rewards=np.zeros(n, np.float32),
                        dones=D, successes=np.zeros(n, bool),
                        state_masks=np.ones((n, STATE_DIM), np.float32),
                        next_state_masks=np.ones((n, STATE_DIM), np.float32),
                        task_ids=(EID % 4).astype(np.int64),
                        episode_ids=EID.astype(np.int64),
                        # 逐集字段：与 collect_transitions.py 的 schema_version=2 一致，
                        # merge / 配对统计都要用
                        episode_success=ep_succ,
                        episode_truncated=np.zeros(n_ep, bool),
                        episode_steps=np.bincount(EID, minlength=n_ep).astype(np.int64),
                        episode_task=(np.arange(n_ep) % 4).astype(np.int64),
                        episode_success_of_transition=ep_succ[EID])
    return path


class LinearWM(nn.Module):
    """解析世界模型：只有 obj 被动作推动，obj += k·a[:3]，eef/goal 不动。

    用它代替 ResidualEnsemble，是为了让"梯度方向对不对"有闭式解可比。
    """

    def __init__(self, k=0.01):
        super().__init__()
        self.k = nn.Parameter(torch.tensor(float(k)), requires_grad=False)

    def step(self, s, a, member=None, requires_grad=False):
        d = torch.zeros_like(s)
        d[..., 7:10] = self.k * a[..., :3]
        return s + d


def make_args(**kw):
    base = dict(hidden=64, layers=2, lr=3e-3, batch_size=128, device="cpu", seed=0,
                tau=1.0, action_mode="hard_ste", gamma=0.99, success_eps=0.05,
                success_bonus=0.0, success_temp=0.01, bootstrap=False, vf_coef=0.0,
                bc_coef=0.0, max_grad_norm=1.0, min_ret_std=1e-2, sens_threshold=1e-3,
                report=None, log_every=100, save_every=0, init=None,
                data=None, scheme=None, world_model=None, out=None,
                # Leave enough optimization margin for both CUDA and ROCm CPU
                # builds.  The real pilot runs 1000 steps; this remains a short
                # analytic regression while preserving the same >80% criterion.
                steps=600, horizon=4, allow_legacy_data=True)
    base.update(kw)
    return argparse.Namespace(**base)


# ----------------------------------------------------------------------------
# 1. 策略目标：中心化后取均值 -> 梯度恒为 0（旧 bug 的回归测试）
# ----------------------------------------------------------------------------

def test_policy_gradient_is_not_cancelled(td: Path):
    torch.manual_seed(0)
    reps, n_bins, horizon = load_scheme(make_scheme(td / "scheme.json"))
    wm = LinearWM(k=0.01)

    s0 = torch.zeros(64, STATE_DIM)
    s0[:, 7:10] = 0.45
    s0[:, 10:13] = GOAL_XYZ
    head = PolicyHead(n_bins=n_bins, hidden=64, layers=2)

    ret = torch.zeros(s0.shape[0])
    disc, s = 1.0, s0
    prev = torch.linalg.norm(s[..., 7:10] - s[..., 10:13], dim=-1)
    for _ in range(4):
        al, gl = head(s)
        a = soft_action(al, gl, reps, horizon, tau=1.0, hard=False)
        s = wm.step(s, a, requires_grad=True)
        r, prev = shaped_reward(s, 0.05, prev, 0.0, 0.01)
        ret = ret + disc * r
        disc *= 0.99

    def grad_norm(loss):
        gs = torch.autograd.grad(loss, list(head.parameters()), retain_graph=True,
                                 allow_unused=True)
        return float(torch.sqrt(sum((g ** 2).sum() for g in gs if g is not None)))

    n_old = grad_norm(-((ret - ret.mean()) / (ret.std() + 1e-8)).mean())
    n_new = grad_norm(-(ret / ret.detach().std().clamp_min(1e-2)).mean())

    assert n_new > 1e-6, f"新目标的策略梯度仍为 0（{n_new:.2e}）—— 目标又被改坏了"
    assert n_old < 1e-3 * n_new, (
        f"旧目标（中心化后取均值）梯度 {n_old:.2e} 与新的 {n_new:.2e} 量级相当，"
        f"说明这条回归测试没能复现旧 bug，需要重写")
    print(f"    old-grad {n_old:.2e}  new-grad {n_new:.2e}")


# ----------------------------------------------------------------------------
# 2. BPTT：requires_grad 开关必须真的控制计算图
# ----------------------------------------------------------------------------

def test_world_model_bptt_passes_gradient(td: Path):
    torch.manual_seed(0)
    wm = ResidualEnsemble(hidden=32, layers=2, n_models=2)
    for p in wm.parameters():
        p.requires_grad_(False)
    wm.eval()
    s = torch.zeros(8, STATE_DIM)
    a = torch.zeros(8, 7, requires_grad=True)

    y = wm.step(s, a, requires_grad=True)
    g = torch.autograd.grad(y.sum(), a, allow_unused=True)[0]
    assert g is not None, "requires_grad=True 时梯度没传到动作 —— BPTT 是断的"
    assert g.abs().sum() > 0, "梯度存在但全为 0（参数冻结不该影响计算图）"

    y2 = wm.step(s, a.detach(), requires_grad=False)
    assert not y2.requires_grad, "requires_grad=False 时仍建了计算图（推理白吃显存）"
    print(f"    |d s'/d a| mean {float(g.abs().mean()):.3e}")


# ----------------------------------------------------------------------------
# 3. 夹爪编码：0/1/2 -> -1/+1/0，与 env_libero.GRIP_TO_ACTION 一致
# ----------------------------------------------------------------------------

def test_gripper_encoding_matches_env(td: Path):
    reps = toy_reps()
    a_idx = np.array([[HALF] * 6 + [g] for g in (0, 1, 2)], np.int64)
    out = normalize_action(a_idx, reps, horizon=1)
    assert np.allclose(out[:, 6], [-1.0, 1.0, 0.0]), f"normalize_action 夹爪映射错：{out[:, 6]}"
    assert np.allclose(out[:, :6], 0.0), "零格应映射成 0 动作"

    r, n_bins, horizon = load_scheme(make_scheme(td / "scheme.json"))
    logits = torch.full((3, 6, n_bins), -50.0)
    logits[:, :, HALF] = 50.0                      # 明确选零格
    gl = torch.full((3, 3), -50.0)
    for g in (0, 1, 2):
        gl[g, g] = 50.0
    a = soft_action(logits, gl, r, horizon, tau=1.0, hard=True)
    assert torch.allclose(a[:, :6], torch.zeros(3, 6), atol=1e-4), "零格动作应为 0"
    assert torch.allclose(a[:, 6], torch.tensor(GRIPPER_VALUES)), \
        f"soft_action 夹爪映射错：{a[:, 6].tolist()}"
    print(f"    grip {[round(float(x), 2) for x in a[:, 6]]}")


# ----------------------------------------------------------------------------
# 4. 越界守卫：有符号 bin 当成选项下标时必须炸
# ----------------------------------------------------------------------------

def test_action_space_guards(td: Path):
    reps = toy_reps()
    bad = np.array([[0, 0, 0, 0, 0, 0, 0], [-3, 0, 0, 0, 0, 0, 1]], np.int64)
    for name, call in (("normalize_action", lambda: normalize_action(bad, reps, 1)),
                       ("check_actions", lambda: check_actions(bad, N_BINS))):
        try:
            call()
        except (ValueError, SystemExit):
            pass
        else:
            raise AssertionError(f"{name} 没有拒绝有符号 bin（负下标会静默取错代表值）")

    try:
        check_actions(np.array([[0, 0, 0, 0, 0, 0, 7]], np.int64), N_BINS)
    except SystemExit:
        pass
    else:
        raise AssertionError("check_actions 没有拒绝非法夹爪码 7")

    bad_scheme = td / "bad_scheme.json"
    bad_scheme.write_text(json.dumps({"n_bins": N_BINS, "horizon": 1,
                                      "reps": np.zeros((6, 10)).tolist()}))
    try:
        load_scheme(bad_scheme)
    except SystemExit:
        pass
    else:
        raise AssertionError("load_scheme 没有拒绝形状不符的 reps")
    print("    guards ok")


# ----------------------------------------------------------------------------
# 5. 成功项必须可微
# ----------------------------------------------------------------------------

def test_success_term_is_differentiable(td: Path):
    s = torch.zeros(1, STATE_DIM)
    s[:, 7] = 0.53             # 只在 x 上偏 3cm（三维一起偏会超过 eps）
    s[:, 8:10] = GOAL_XYZ
    s[:, 10:13] = GOAL_XYZ
    s.requires_grad_(True)
    prev_out = torch.tensor([0.09])      # 上一步 9cm（> eps）→ 本步是"进入"
    won = torch.zeros(1, dtype=torch.bool)
    r, _ = shaped_reward(s, 0.05, prev_out, 1.0, 0.01, won=won)
    g = torch.autograd.grad(r.sum(), s)[0]
    assert g[0, 7:10].abs().sum() > 1e-4, "成功项对状态没有梯度（又退回硬 0/1 门了）"

    r2, _ = shaped_reward(s, 0.05, torch.tensor([0.03]), 1.0, 0.01, won=won)
    assert float(r2.detach()) < float(r.detach()) - 0.5, "已经处在成功区里仍在给奖励"

    # 回归：离开成功区再进来不能再给一次（不然在 eps 附近抖就能刷 bonus）
    r3, _ = shaped_reward(s, 0.05, prev_out, 1.0, 0.01, won=torch.ones(1, dtype=torch.bool))
    assert float(r3.detach()) < float(r.detach()) - 0.5, "重复进入仍给了成功奖励"

    # A broad official success region must use the nearest calibrated prototype,
    # while the state still carries one median anchor in its last three fields.
    proto_state = torch.zeros(1, STATE_DIM)
    proto_state[:, 7:10] = torch.tensor([[0.53, 0.5, 0.5]])
    proto_state[:, 10:13] = GOAL_XYZ
    deltas = torch.tensor([[0.04, 0.0, 0.0], [-0.04, 0.0, 0.0]])
    assert torch.allclose(goal_distance(proto_state), torch.tensor([0.03]), atol=1e-6)
    assert torch.allclose(goal_distance(proto_state, deltas), torch.tensor([0.01]), atol=1e-6)
    print(f"    grad {float(g[0, 7:10].abs().sum()):.3e}")


# ----------------------------------------------------------------------------
# 6b. 动作解码契约：to_env_action 吃 1-D 行（这条曾经把采集/评测第一步炸掉）
# ----------------------------------------------------------------------------

def test_to_env_action_call_sites(td: Path):
    from rl_common import to_env_action
    a = np.array([16, 15, 17, 16, 16, 16, 1], np.int64)
    out = to_env_action(a, [33] * 6 + [3])
    assert out.shape == (7,), f"to_env_action 应返回 7 维行，得到 {out.shape}"
    assert out.tolist() == [0, -1, 1, 0, 0, 0, 1], out.tolist()

    # 历史 bug：to_env_action(a.reshape(1,-1), c7)[0] —— 形状错 + 取了标量
    for name in ("collect_transitions.py", "mbrl_jev.py"):
        src = (Path(__file__).parent / name).read_text(encoding="utf-8")
        bad = re.findall(r"to_env_action\([^)]*reshape[^)]*\)", src)
        assert not bad, f"{name} 里出现了错误的 to_env_action 调用：{bad}"
        bad0 = re.findall(r"to_env_action\([^)]*\)\[0\]", src)
        assert not bad0, f"{name} 里 to_env_action 被 [0] 取成了标量：{bad0}"
    print("    to_env_action ok")


# ----------------------------------------------------------------------------
# 6c. 奖励前提：obj/goal 读不到时必须拒绝训练（不能拿 0 当坐标）
# ----------------------------------------------------------------------------

def test_reward_requires_obj_and_goal(td: Path):
    scheme = make_scheme(td / "scheme.json", horizon=1)
    data = make_transitions(td / "tr.npz", n=200, n_ep=10)

    d = dict(np.load(data, allow_pickle=True))
    sm = d["state_masks"].copy()
    sm[:, 10:13] = 0.0                       # goal_pos 全不可用（只剩 1 个关注物体时就是这样）
    d["state_masks"] = sm
    nog = td / "tr_nogoal.npz"
    np.savez_compressed(nog, **d)

    args = make_args(data=str(nog), scheme=str(scheme), out=str(td / "h.pt"),
                     world_model=str(td / "does_not_exist.pt"))
    try:
        mbrl_jev.train(args)
    except SystemExit as exc:
        msg = str(exc)
        assert "obj" in msg or "goal" in msg, f"报错信息没说清原因：{msg}"
    else:
        raise AssertionError(
            "goal 维 mask=0 时仍然开训了 —— 距离奖励会变成到世界原点的距离，"
            "P1 会把它误判成世界模型没学到接触")
    print("    masked goal -> 拒绝训练")


# ----------------------------------------------------------------------------
# 6d. 数据指纹：npz 的 scheme 与当前 scheme 不同源时必须拒绝
# ----------------------------------------------------------------------------

def test_data_scheme_fingerprint(td: Path):
    scheme = make_scheme(td / "scheme.json", horizon=1)
    data = make_transitions(td / "tr.npz", n=200, n_ep=10)
    d = dict(np.load(data, allow_pickle=True))
    d["scheme_fp"] = np.str_("0000000000000000")     # 假装是另一份 scheme 采的
    bad = td / "tr_badscheme.npz"
    np.savez_compressed(bad, **d)

    args = make_args(data=str(bad), scheme=str(scheme), out=str(td / "h.pt"),
                     world_model=str(td / "does_not_exist.pt"))
    try:
        mbrl_jev.train(args)
    except SystemExit as exc:
        assert "scheme" in str(exc), f"报错信息没说清原因：{exc}"
    else:
        raise AssertionError("npz 的 scheme_fp 与当前 scheme 不符时仍然开训了")
    print("    npz scheme mismatch -> 拒绝训练")


# ----------------------------------------------------------------------------
# 6e. 分片合并：episode_ids 必须重新编号，否则按 episode 切分会串味
# ----------------------------------------------------------------------------

def test_merge_shards_renumbers_episodes(td: Path):
    shards = []
    for i in range(2):
        p = td / f"shard{i}.npz"
        make_transitions(p, n=200, n_ep=10, seed=i)
        d = dict(np.load(p, allow_pickle=True))
        d["scheme_fp"] = np.str_(world_model.scheme_fingerprint(toy_reps(), 1))
        np.savez_compressed(p, **d)
        shards.append(str(p))

    out = td / "merged.npz"
    argv = sys.argv
    sys.argv = ["merge_shards"] + shards + ["--out", str(out), "--allow-legacy-data"]
    try:
        merge_shards.main()
    finally:
        sys.argv = argv

    d = np.load(out, allow_pickle=True)
    eid = d["episode_ids"]
    assert len(np.unique(eid)) == 20, \
        f"合并后只有 {len(np.unique(eid))} 个 episode（应为 20）—— 分片重号了，切分会串味"
    assert d["episode_success"].shape == (20,), d["episode_success"].shape

    tr, val, desc = world_model.make_split(len(eid), eid, None, 0.3, 0)
    assert desc["by"] == "episode"
    assert not (set(eid[tr]) & set(eid[val])), "train/val 出现了同一个 episode（泄漏）"
    print(f"    merged eps {len(np.unique(eid))}  split tr {len(tr)} val {len(val)}")


# ----------------------------------------------------------------------------
# 6. 世界模型：按 episode 切分 + open_loop_final 落盘 + 线性数据能学
# ----------------------------------------------------------------------------

def test_world_model_train_eval(td: Path):
    make_scheme(td / "scheme.json", horizon=1)
    rng = np.random.default_rng(3)
    n_ep, T = 25, 20
    S, S2, A, EID = [], [], [], []
    for e in range(n_ep):
        obj = rng.uniform(0.4, 0.6, 3)
        for _ in range(T):
            step_bins = rng.integers(-2, 3, 3)          # 每步 ≤2cm：真实轨迹的样子
            s = np.zeros(STATE_DIM, np.float32)
            s[0:3] = (0.5, 0.1, 0.9)     # eef 必须可读，否则 dim_mask 会关掉它，
                                         # 而 evaluate() 会拒绝评估这种 checkpoint。
                                         # 三个分量都不能恒为 0（infer_mask 把"整列 0"
                                         # 当成缺失字段）
            s[7:10], s[10:13] = obj, GOAL_XYZ
            s2 = s.copy()
            s2[7:10] = obj + 0.01 * step_bins           # 线性动力学
            a = np.array(list(step_bins + HALF) + [HALF] * 3 + [1], np.int64)
            S.append(s); S2.append(s2); A.append(a); EID.append(e)
            obj = s2[7:10]
    S, S2, A = np.stack(S), np.stack(S2), np.stack(A)
    EID = np.asarray(EID, np.int64)
    np.savez_compressed(td / "tr.npz", states=S, actions=A,
                        next_states=S2, rewards=np.zeros(len(S), np.float32),
                        dones=np.zeros(len(S), bool), successes=np.zeros(len(S), bool),
                        task_ids=(EID % 4).astype(np.int64), episode_ids=EID)

    world_model.train(argparse.Namespace(
        data=str(td / "tr.npz"), scheme=str(td / "scheme.json"), out=str(td / "wm.pt"),
        epochs=200, batch_size=128, lr=1e-2, hidden=64, layers=2, n_models=2,
        val_frac=0.2, split_by="episode", holdout_tasks=0, seed=0, device="cpu",
        allow_legacy_data=True))

    ck = torch.load(str(td / "wm.pt"), map_location="cpu")
    assert ck["split"]["by"] == "episode", f"切分方式不是 episode：{ck['split']}"
    assert "val_idx" in ck, "checkpoint 没存 val 切分，评估会用到训练集"

    world_model.evaluate(argparse.Namespace(
        data=str(td / "tr.npz"), scheme=str(td / "scheme.json"), ckpt=str(td / "wm.pt"),
        horizons=[1, 8], n_rollouts=64, all_transitions=False,
        report=str(td / "wm_eval.json"), seed=0, device="cpu", allow_legacy_data=True))
    rep = json.loads((td / "wm_eval.json").read_text(encoding="utf-8"))["results"]
    assert rep[0]["open_loop_final"].get("k", 0) >= 1, \
        "open_loop_final 缺失 —— P1 判据会退回各步平均，低估误差"
    assert rep[0]["n_full"] >= 1, "没有能滚满 H 步的起点"
    final_obj = rep[-1]["open_loop_final"]["obj_mm"]
    assert final_obj < 50, f"线性数据上 H=8 末步 obj 误差 {final_obj:.1f}mm，没学到动作影响"
    print(f"    split={ck['split']['by']}  H8 final obj {final_obj:.2f}mm")


# ----------------------------------------------------------------------------
# 7. 端到端：真实 train() 循环把策略推向"靠近目标"
# ----------------------------------------------------------------------------

def test_train_loop_moves_policy_toward_goal(td: Path):
    scheme = make_scheme(td / "scheme.json", horizon=1)
    data = make_transitions(td / "tr.npz", n=600, n_ep=30)
    reps = np.stack([np.arange(N_BINS, dtype=np.float64) - HALF] * 6)
    wm_path = td / "wm_stub.pt"
    # train() 会读 world_model 里的 scheme 指纹做一致性检查，桩文件也要带对
    torch.save({"config": {"scheme_fp": world_model.scheme_fingerprint(reps, 1)},
                "state_dict": {}}, str(wm_path))
    args = make_args(data=str(data), scheme=str(scheme),
                     world_model=str(wm_path), out=str(td / "head.pt"),
                     steps=600, horizon=4, log_every=100)

    orig = mbrl_jev.load_model
    mbrl_jev.load_model = lambda path, dev: LinearWM(k=0.01).to(dev)
    try:
        mbrl_jev.train(args)
    finally:
        mbrl_jev.load_model = orig

    head = PolicyHead(n_bins=N_BINS, hidden=args.hidden, layers=args.layers)
    head.load_state_dict(torch.load(str(td / "head_final.pt"), map_location="cpu")["state_dict"])
    head.eval()

    rng = np.random.default_rng(7)
    s = torch.zeros(256, STATE_DIM)
    s[:, 7:10] = torch.tensor(rng.uniform(0.35, 0.65, (256, 3)), dtype=torch.float32)
    s[:, 10:13] = GOAL_XYZ
    with torch.no_grad():
        al, _gl = head(s)
        delta = (al[:, 0, :].argmax(-1) - HALF).float()      # x 轴选中的动作值
    toward = (delta * torch.sign(s[:, 7] - GOAL_XYZ) < 0).float()
    agree = float(toward.mean())
    assert agree > 0.8, f"只有 {agree:.0%} 的样本朝目标方向 —— BPTT 没在起作用"
    print(f"    x 轴朝目标比例 {agree:.1%}")


# ----------------------------------------------------------------------------

TESTS = [
    ("policy_gradient", test_policy_gradient_is_not_cancelled),
    ("bptt", test_world_model_bptt_passes_gradient),
    ("gripper", test_gripper_encoding_matches_env),
    ("guards", test_action_space_guards),
    ("reward", test_success_term_is_differentiable),
    ("env_action", test_to_env_action_call_sites),
    ("reward_mask", test_reward_requires_obj_and_goal),
    ("data_scheme", test_data_scheme_fingerprint),
    ("merge", test_merge_shards_renumbers_episodes),
    ("world_model", test_world_model_train_eval),
    ("train_loop", test_train_loop_moves_policy_toward_goal),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", default=None, help="只跑名字包含该子串的测试")
    ap.add_argument("-v", action="store_true", help="保留临时目录（失败时排查用）")
    args = ap.parse_args()

    failed = []
    for name, fn in TESTS:
        if args.k and args.k not in name:
            continue
        print(f"[test] {name}", flush=True)
        td = tempfile.mkdtemp(prefix=f"mbrl_{name}_")
        try:
            fn(Path(td))
            print(f"[test] {name} PASS", flush=True)
        except Exception:
            traceback.print_exc()
            failed.append(name)
            print(f"[test] {name} FAIL  (dir {td})", flush=True)

    if failed:
        print(f"\nFAILED: {', '.join(failed)}")
        return 1
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
