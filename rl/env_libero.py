"""LIBERO RL 环境接口（Stage 2 PPO / GRPO 用）。

把 Jev 决策模型一个决策步的"7 道选择题联合答案"（6 轴格 + 夹爪）解码成
LIBERO OSC_POSE 动作送进仿真器，返回 BC 同款 state、稀疏成功奖励（可选稠密项），
供 PPO / GRPO 采样动作、拿奖励。

⚠️ 状态：py_compile 通过；env_libero **整体**仍未在训练机上端到端跑过（首次上机
先跑一次 `python env_libero.py` 冒烟（reset + 全停 5 步），确认 obs 键名与仿真器
版本一致）。例外（均于 2026-10-11 在 3090 实测）：init 状态加载这条路径已按下面的
调用序列通过（OffScreenRenderEnv → reset → set_init_state(init_np 的 pickle 行) →
空走 10 步，obs/check_success 正常，sim state 维度 92 与 pickle 行一致）；相机 obs
键名也已通过（_get_observations() 给 agentview_image + robot0_eye_in_hand_image，
见 _obs() 注释）。

结构与约定一律沿用已验证的实现，不另起炉灶（对应关系见每处注释）：
  - 格码 -> 动作值解码：data_prep/schemes.py 的 PerAxisScheme.decode
    （per_step = reps[axis][bin_idx] / horizon，重复 horizon 步；夹爪原样通过）
  - 题面生成：data_prep/make_questions.py 的 make_axis_question / make_grip_question
    （直接 import，一字不改）
  - 环境启动 / 落定 / 判成功：autodl/libero_bridge.py 的约定
    （OffScreenRenderEnv + SETTLE_STEPS + env.check_success()）
  - 初始状态（LIBERO-Pro 口径）：镜像 LIBERO 官方评测脚本
    libero/lifelong/evaluate.py —— env.reset() 后 env.set_init_state(init_states[i])
    （ControlEnv.set_init_state = sim.set_state_from_flattened + sim.forward +
    重算 obs），再空走几步；init 文件与 bddl 的后缀匹配沿用 autodl/eval_pro.py
    在 LIBERO-Pro 上验证过的约定（见 resolve_init_file / load_inits）
  - state 字段：data_prep/make_questions.py 的 build_state（键与精度一致）
  - eef 旋转：LIBERO 官方 scripts/create_dataset.py 的
    ee_ori = T.quat2axisangle(obs["robot0_eef_quat"])

动作空间（7 维 int，与"7 道题"一一对应）：
    [bx, by, bz, brx, bry, brz, grip]
    bx..brz ∈ [-16, +16]，0 = 停格（33 格的索引 i = b + 16；n_bins 由工件决定）
    grip ∈ {0=open, 1=close, 2=hold} -> robosuite action[6] = {-1.0, +1.0, 0.0}
模型侧换算：模型输出的字母码（A..Z, AA..）按 criteria 顺序 -> 选项下标 0..32，
再减 16 就是这里的带符号格（与 jev_train.py target_index 相反的方向）。

奖励（默认稀疏，与 BC 评测口径一致）：
    reward = 1.0 if env.check_success() else 0.0
稠密（dense_reward=True 时叠加）：
    reward += dense_scale * (-dist_m)    # 夹爪到关注物体几何中心的最小距离（米）
    只取负距离，保持简单；要势能整形（potential shaping）再加，先别上。

单位约定（schemes.py 的 OSC_POSE 域）：
    位置 1.0 = output_max 0.05 m = 50 mm；旋转 1.0 = 0.5 rad；夹爪 ±1（+1 = 闭合）。
"""

from __future__ import annotations

import json
import os
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np

# --- data_prep 已验证实现（import 即用，不复制） ---
_DP = Path(__file__).resolve().parents[1] / "data_prep"
if str(_DP) not in sys.path:
    sys.path.insert(0, str(_DP))
from schemes import DEG_PER_UNIT, GRIP_DIM, MM_PER_UNIT, POS_DIM, PerAxisScheme  # noqa: E402
from make_questions import (  # noqa: E402
    AXIS_NAMES,
    canon_task_name,
    list_episodes,
    make_axis_question,
    make_grip_question,
    read_episode,
)

# ----------------------------------------------------------------------------
# 常量（与 autodl/libero_bridge.py 的启动约定一致）
# ----------------------------------------------------------------------------
LIBERO_PATH = os.environ.get("LIBERO_PATH", "/root/autodl-tmp/LIBERO")
# bridge 实测的 bddl 目录路径是 <LIBERO>/libero/libero/bddl_files/（双层 libero）
BDDL_FILES_DIR = os.path.join(LIBERO_PATH, "libero", "libero", "bddl_files", "libero_spatial")

GRIP_CODES = ("open", "close", "hold")
# robosuite action[6]：-1 张开 / +1 闭合（bridge selftest 里实测定标过）
GRIP_TO_ACTION = {0: -1.0, 1: 1.0, 2: 0.0}
SETTLE_STEPS = 30  # env.reset() 后物体悬在半空，先落定（bridge 的 rollout 约定）
# set_init_state 后的空走步数：官方 libero/lifelong/evaluate.py 用 5 步零动作
# （"simulate the physics without any actions"）；本项目在 LIBERO-Pro 上验证过的
# autodl/eval_pro.py 用 10 步、夹爪保持张开 —— 照搬后者。init 态本身是采集时已落定
# 的状态，空走只是对齐观测/物理量，不需要 SETTLE_STEPS 那么长。
INIT_SETTLE_STEPS = 10


# ----------------------------------------------------------------------------
# 格子工件：reps 的来源与持久化
# ----------------------------------------------------------------------------

def save_scheme_artifact(scheme, path, t_norm_denom=None):
    """把拟合好的格子方案写成 RL 侧要读的 JSON 工件。

    与 make_questions.py 拟合用的是同一个 scheme 对象，直接导出它的 _reps，
    两边天然一致。在 make_questions.py 的 main() 里加一行
    `save_scheme_artifact(scheme, "<out>.scheme.json")` 即可产出。

    t_norm_denom：BC 生成器里 t_norm 的分母（每条 demo 的 T-1）。BC 是"逐 episode
    按该 demo 实际长度归一"的，RL/评测事先不知道 episode 真实长度，所以这里存一个
    具有代表性的值（训练集 demo 的中位数 T-1），让评测侧的 t_norm 落在与 BC 同一个
    量程内。不存的话评测会退回用预算（max_steps × horizon），量程差约 10 倍。
    """
    path = Path(path)
    data = {
        "format_version": 1,
        "name": scheme.name,
        "horizon": int(scheme.horizon),
        "n_bins": int(scheme.n_bins),
        "reps": [np.asarray(r, float).tolist() for r in scheme._reps],
        "units": {"pos": f"action unit = {MM_PER_UNIT} mm",
                  "rot": f"action unit = {DEG_PER_UNIT} deg"},
        "note": "decode: per_step_action = reps[axis][bin_idx] / horizon, "
                "repeated horizon steps (PerAxisScheme.decode)",
    }
    if t_norm_denom is not None:
        data["t_norm_denom"] = float(t_norm_denom)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return str(path)


def read_scheme_meta(path):
    """读 scheme 工件的原始 dict（给需要 t_norm_denom 等额外字段的调用方）。"""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_scheme_artifact(path):
    """读 scheme 工件，返回 (reps [6, n_bins], horizon)。"""
    d = read_scheme_meta(path)
    if d.get("format_version") != 1:
        raise ValueError(f"不支持的 scheme 工件版本：{d.get('format_version')}")
    reps = np.asarray(d["reps"], np.float64)
    horizon = int(d["horizon"])
    if reps.shape != (POS_DIM, int(d["n_bins"])):
        raise ValueError(f"reps 形状 {reps.shape} 与 n_bins={d['n_bins']} 不符")
    return reps, horizon


def fit_reps_from_demos(data_dir, suites=None, horizon=8, n_bins=33, max_fit_eps=400):
    """用与 make_questions.py 完全相同的代码路径拟合格子，返回 (reps, scheme)。

    不另起炉灶：list_episodes / read_episode / PerAxisScheme 全是 data_prep 的
    已验证实现，拟合用的样本切法（80% 折、前 400 段、H 分块）照搬 main()。
    同一份演示数据 -> 同一套 reps，与 BC 检查点的题面一致。
    """
    eps = list_episodes(Path(data_dir), suites)
    if not eps:
        raise ValueError(f"没找到演示数据：{data_dir}")
    n_neg = n_pos = (n_bins - 1) // 2
    scheme = PerAxisScheme("quantile", n_neg, n_pos, horizon=horizon, use_stop=True)
    fit_eps = [e for i, e in enumerate(eps) if i % 5 != 0]      # 80% 拟合（照搬 main()）
    fit_chunks = []
    fit_Ts = []
    for (_suite, _task, _idx, path, key) in fit_eps[:max_fit_eps]:
        d = read_episode(path, key, "none")
        T = len(d["actions"])
        n = T // scheme.horizon
        if n:
            fit_chunks.append(d["actions"][: n * scheme.horizon].reshape(n, scheme.horizon, 7))
            fit_Ts.append(T)
    if not fit_chunks:
        raise ValueError("没有足够的 chunk 来拟合格子")
    scheme.fit(np.concatenate(fit_chunks, 0))
    # 附带 t_norm 分母（训练 demo 中位数 T-1），供 save_scheme_artifact 写出；
    # 调用方（rl_common）按需读取，不影响原有返回。
    if fit_Ts:
        scheme.t_norm_denom = float(np.median(fit_Ts) - 1)
    return np.asarray(scheme._reps, np.float64), scheme


def _fallback_reps(n_bins=33, horizon=1):
    """没有工件时的确定性兜底：均匀格（PerAxisScheme 自己的空数据路径）。

    注意：这只是让环境能跑起来的冒烟兜底。真实 RL 必须用 load_scheme_artifact /
    fit_reps_from_demos 拿与 BC 检查点一致的 quantile 格，否则模型学过的题面
    （各格代表的毫米数）对不上。
    """
    n_side = (n_bins - 1) // 2
    scheme = PerAxisScheme("uniform", n_side, n_side, horizon=horizon, use_stop=True)
    reps = np.zeros((POS_DIM, n_bins), np.float64)
    for d in range(POS_DIM):
        # 走 scheme 自身的空数据分支（_side_reps: x_side.size == 0 -> linspace）
        neg = scheme._side_reps(np.zeros(0), n_side, -1.0, 0.0)
        pos = scheme._side_reps(np.zeros(0), n_side, 0.0, 1.0)
        reps[d] = np.concatenate([neg, [0.0], pos])
    return reps


# ----------------------------------------------------------------------------
# 逐字照搬 F:/JevBot/autodl/libero_bridge.py 的 object_center_offset()
# （已验证实现；用途不变：稠密奖励里"夹爪到物体"的距离要对物体**几何中心**算，
#  不是 body 原点 —— {obj}_pos 是 body 原点，直接当中心会把夹爪往桌面压）
# ----------------------------------------------------------------------------
def object_center_offset(env, name):
    cache = env.__dict__.setdefault('_obj_center_off', {})
    if name in cache:
        return cache[name]
    import itertools
    import mujoco
    m = env.env.sim.model
    d = env.env.sim.data
    b = m.body_name2id(f'{name}_main')
    origin = np.asarray(d.body_xpos[b], float)
    adr, num = int(m.body_geomadr[b]), int(m.body_geomnum[b])
    corners = np.array(list(itertools.product((-1., 1.), repeat=3)))     # (8,3)
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    for g in range(adr, adr + num):
        t = int(m.geom_type[g])
        R = d.geom_xmat[g].reshape(3, 3)
        c = np.asarray(d.geom_xpos[g], float)
        if t == int(mujoco.mjtGeom.mjGEOM_BOX):
            pts = c + (R @ (corners * m.geom_size[g]).T).T
        elif t == int(mujoco.mjtGeom.mjGEOM_MESH):
            mesh = int(m.geom_dataid[g])
            va, vn = int(m.mesh_vertadr[mesh]), int(m.mesh_vertnum[mesh])
            pts = np.asarray(m.mesh_vert[va:va + vn], float) @ R.T + c
        else:
            pts = c + corners * float(m.geom_rbound[g])
        lo = np.minimum(lo, pts.min(axis=0))
        hi = np.maximum(hi, pts.max(axis=0))
    off = (lo + hi) / 2.0 - origin
    cache[name] = off
    return off


# ----------------------------------------------------------------------------
# 纯函数：联合动作 <-> OSC_POSE 动作（PerAxisScheme.decode 的解码，一字不差）
# ----------------------------------------------------------------------------

def decode_joint_action(reps, horizon, joint_action):
    """7 维联合动作 -> LIBERO OSC_POSE 动作（7 维 float）。

    解码逻辑镜像 PerAxisScheme.decode：
        recon = reps[axis][bin_idx]；per_step = recon / horizon
    reps 是动作单位（位置 1.0 = 50mm，旋转 1.0 = 0.5rad —— schemes.py 单位约定），
    所以 per_step 直接就是 env.step 吃的 OSC_POSE 值，不需要再乘任何系数。
    """
    a = np.asarray(joint_action)
    if a.shape != (7,) or a.dtype.kind not in "iu":
        raise ValueError(f"动作必须是 7 维整数，得到 shape={a.shape} dtype={a.dtype}")
    n_bins = int(reps.shape[1])
    half = (n_bins - 1) // 2
    bins = a[:6].astype(int)
    if np.any(np.abs(bins) > half):
        raise ValueError(f"轴格超出 ±{half}：{bins.tolist()}")
    grip = int(a[6])
    if grip not in GRIP_TO_ACTION:
        raise ValueError(f"夹爪动作必须是 0/1/2（open/close/hold），得到 {grip}")
    idx = bins + half
    per_step = np.array([reps[d][idx[d]] for d in range(POS_DIM)], float) / horizon
    out = np.zeros(7, float)
    out[:POS_DIM] = per_step
    out[GRIP_DIM] = GRIP_TO_ACTION[grip]
    return out


def option_keys_to_action(option_keys, half=16):
    """模型 7 道题的答案键 -> 联合动作（调试 / 与训练器对表用）。

    option_keys：长度 7；前 6 个是轴题的选项键（"b000".."b032"，顺序
    x y z rx ry rz，与 make_questions 的 bin_key 格式一致），第 7 个是夹爪题
    （"open"/"close"/"hold"）。返回 int np.ndarray([bx, ..., grip])。
    训练器里通常不需要这个函数：模型输出字母码 -> criteria 位置 0..32 ->
    减 half 就是带符号格。
    """
    keys = list(option_keys)
    if len(keys) != 7:
        raise ValueError(f"需要 7 个答案键，得到 {len(keys)}")
    out = np.zeros(7, int)
    for d, k in enumerate(keys[:6]):
        if not (isinstance(k, str) and k.startswith("b")):
            raise ValueError(f"轴题答案键必须是 'bXXX'，得到 {k!r}")
        out[d] = int(k[1:]) - half
    out[6] = GRIP_CODES.index(keys[6])
    return out


# ----------------------------------------------------------------------------
# 环境本体
# ----------------------------------------------------------------------------

class LiberoRLEnv:
    """LIBERO 上的 gym 式接口：reset(task) -> obs，step(action) -> (obs, r, done, info)。

    obs 是 BC 同款 dict：{"state": {...}}（键与 build_state 一致），
    外加 "images": [agentview, wrist]（与 BC 训练双视角同款，见 _obs()）。
    注意：训练侧必须整份 obs 进 rows_for_obs（rollout 和 update 都用同一个
    obs 重建 rows），只取 obs["state"] 会让更新阶段的前向缺图像。

    初始状态（LIBERO-Pro 口径）：构造时给 init_dir=...（转好的 init pickle 目录，
    或目录列表），用 load_inits(task) 取该任务的状态列表、set_init_state(state)
    设定后 reset(task) 就从该状态起 episode —— 这是 LIBERO 官方评测
    （libero/lifelong/evaluate.py：reset 后 env.set_init_state(init_states[i])）
    的同一条路径。不给 init_dir 就完全是 seed-only（不是 LIBERO-Pro 口径）。

    训练 rollout 用 Panda（OffScreenRenderEnv 默认 robots=["Panda"]，示范数据
    也是 Panda 采的）；RM75 是评测台，与本环境无关。
    """

    def __init__(self, task=None, bddl_files_dir=None, *, scheme_artifact=None,
                 horizon=None, n_bins=33, max_steps=300, dense_reward=False,
                 dense_scale=1.0, settle_steps=SETTLE_STEPS,
                 init_dir=None, init_settle_steps=INIT_SETTLE_STEPS,
                 camera_heights=128, camera_widths=128, seed=None,
                 world_state_goal_offset=(0., 0., 0.), **env_kwargs):
        self.bddl_files_dir = Path(bddl_files_dir or BDDL_FILES_DIR)
        self.task = task
        self.max_steps = int(max_steps)
        self.dense_reward = bool(dense_reward)
        self.dense_scale = float(dense_scale)
        self.settle_steps = int(settle_steps)
        self.init_dir = init_dir                        # 原样保留（报告/日志用）
        self._init_dirs = self._normalize_init_dirs(init_dir)
        self.init_settle_steps = int(init_settle_steps)
        self._init_state = None                         # 见 set_init_state()
        self._warned_no_image = False                   # 缺相机只警告一次（见 _obs()）
        self.camera_heights = int(camera_heights)
        self.camera_widths = int(camera_widths)
        self.seed_value = seed
        self.world_state_goal_offset = np.asarray(world_state_goal_offset, dtype=float)
        if (self.world_state_goal_offset.shape != (3,)
                or not np.isfinite(self.world_state_goal_offset).all()):
            raise ValueError("world_state_goal_offset must be a finite 3-vector")
        self._world_goal_binding = None
        self.env_kwargs = dict(env_kwargs)
        # robosuite 在 timestep >= horizon 后 done=True，再 step 直接
        # raise ValueError("executing action in terminated episode")。LIBERO
        # ControlEnv 的默认 horizon=1000 机器人步，而本环境一步决策 = 决策 horizon
        # 个机器人步（不是同一个 horizon，别混；max_steps=300×8 会超 1000）——
        # 抬高 robosuite 侧上限。eval_pro.py 在 LIBERO-Pro 真实评测里也是这么干的
        # （env.env.horizon = 100000）。
        self.env_kwargs.setdefault("horizon", 100000)

        if scheme_artifact is not None:
            self.reps, self.horizon = load_scheme_artifact(scheme_artifact)
            # t_norm 分母：用 BC 侧存下的代表性 demo 长度（t_norm = step/(T-1)）。
            # 没有该字段（旧工件）才退回预算口径，并说明量程会差约 10 倍。
            _denom = read_scheme_meta(scheme_artifact).get("t_norm_denom")
            if _denom:
                self._t_norm_denom = float(_denom)
            else:
                self._t_norm_denom = None
                warnings.warn(
                    "scheme 工件里没有 t_norm_denom（旧版工件）：t_norm 会退回用 "
                    "评测预算做分母，与 BC 的量程可能差约 10 倍。重跑 make_questions.py "
                    "可生成带该字段的新工件。", stacklevel=2)
        else:
            self.horizon = int(horizon or 1)
            self.reps = _fallback_reps(n_bins, self.horizon)
            self._t_norm_denom = None
            warnings.warn(
                "没有 scheme 工件：用均匀兜底格。与 BC 检查点的题面（quantile 格）"
                "不一致，只能冒烟测试；正式 RL 请传 scheme_artifact（或先跑 "
                "fit_reps_from_demos + save_scheme_artifact）。", stacklevel=2)
        self.n_bins = int(self.reps.shape[1])
        self._half = (self.n_bins - 1) // 2

        self._env = None            # libero.libero.envs.OffScreenRenderEnv
        self._questions = self._build_questions()
        self._task_text = None
        self._obj_of_interest: list[str] = []
        self._step = 0
        self._last_cmd = None
        if task is not None:
            self.reset(task)

    # ---- 题面（与 BC 训练一字不差：同一份 make_questions 生成代码） ----

    @property
    def questions(self):
        """7 道题的完整题面（6 轴 + 夹爪），可直接喂 model.prepare / predict。

        注意每道题还需要补 state 才能成为完整的 DecisionInput 行：
            {"state": obs["state"], "question": q}
        （对齐 make_questions.py 的输出行格式。）
        """
        return list(self._questions)

    def _build_questions(self):
        scheme = PerAxisScheme("quantile", self._half, self._half,
                               horizon=self.horizon, use_stop=True)
        scheme._reps = self.reps
        qs = [make_axis_question(scheme, d) for d in range(POS_DIM)]
        qs.append(make_grip_question(self.horizon))
        return qs

    # ---- 初始状态（LIBERO-Pro 口径；镜像 LIBERO 官方评测脚本） ----

    @staticmethod
    def _normalize_init_dirs(init_dir):
        """init_dir：None / 单个路径 / 路径列表 -> list[Path]。"""
        if init_dir is None:
            return []
        if isinstance(init_dir, (str, os.PathLike)):
            return [Path(init_dir)]
        return [Path(d) for d in init_dir]

    def resolve_init_file(self, task=None):
        """在该任务的 init 目录里找到对应的 init pickle，返回 Path。

        匹配约定（沿用 autodl/eval_pro.py 在 LIBERO-Pro 上验证过的规则）：
        LIBERO-Pro 的 init 文件名 = f"{场景前缀}_{bddl 词干}.pkl"
        （如 KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it.pkl；
        也有整个目录都是裸词干的，如 libero_spatial_swap/），和 bddl 名不是
        一一对应 —— 按「文件名去 .pkl 后以 bddl 词干结尾」匹配；同名（词干完全
        相等）的优先。匹配不唯一时报错，不猜。

        目录约定：init_dir 直接包含 *.pkl；若里面没有，再看
        init_dir/<bddl 所在目录名>/（init_np/ 这种按 suite 分目录的父目录会
        自动下钻到与 --bddl-dir 同名的子目录）。
        """
        if not self._init_dirs:
            raise FileNotFoundError(
                "没有配置 init_dir：构造 LiberoRLEnv 时传 init_dir=..."
                "（eval_vla 用 --init-dir）")
        bddl = self._resolve_bddl(task if task is not None else self.task)
        stem = bddl.stem
        searched = []
        for root in self._init_dirs:
            for d in (root, root / bddl.parent.name):
                if d in searched or not d.is_dir():
                    continue
                searched.append(d)
                cands = sorted(f for f in d.glob("*.pkl") if f.stem.endswith(stem))
                if not cands:
                    continue
                exact = [f for f in cands if f.stem == stem]
                if exact:
                    return exact[0]
                if len(cands) == 1:
                    return cands[0]
                raise ValueError(
                    f"init 匹配不唯一（{d}）：{stem} -> "
                    f"{[f.name for f in cands]}")
        raise FileNotFoundError(
            f"没找到 {stem} 的 init 文件；查过：{[str(d) for d in searched]}")

    def load_inits(self, task=None):
        """读 init pickle，返回初始状态列表（list[np.ndarray]，每条一维）。

        文件由 autodl/convert_inits.py 从 LIBERO-Pro 的 .pruned_init（torch 存档）
        一次性转成普通 pickle：list[50] × np.ndarray(state_dim≈92)（仿真 venv
        里没有 torch，只读这个）。每条就是一条扁平 MuJoCo sim state，直接喂
        set_init_state / robosuite 的 set_state_from_flattened。
        """
        path = self.resolve_init_file(task)
        with open(path, "rb") as fh:
            raw = pickle.load(fh)
        if not isinstance(raw, (list, tuple)) or len(raw) == 0:
            raise ValueError(f"init 文件结构不对（应为状态列表）：{path}")
        return [np.asarray(s, float).ravel() for s in raw]

    def set_init_state(self, state, apply_now=True):
        """设定 episode 初始状态；state=None 清除（回到 seed-only）。

        state：一条 init 状态（np 数组，如 load_inits()[i]）。缓存给下一次
        reset() —— reset 里 env.reset() 之后应用（镜像 LIBERO 官方评测脚本
        libero/lifelong/evaluate.py 的顺序：reset -> set_init_state -> 空走几步）。

        apply_now：env 已存在时是否立刻也应用一次（镜像 LIBERO ControlEnv.set_init_state
        的即时语义），此时返回 obs，否则返回 None。
        换任务时**必须**传 False：调用方通常是"先 set_init_state(新任务) 再
        reset(新任务)"，此时 self._env 还是上一个任务的仿真器，立刻应用会把新任务
        （sim state 维度可能不同）的 init 灌进旧仿真器 —— 轻则白算，重则 MuJoCo 报错。

        注意：_init_state 不随任务切换自动清空，换任务/换 init 要显式再 set。
        """
        self._init_state = None if state is None else np.asarray(state, float).ravel()
        if apply_now and self._init_state is not None and self._env is not None:
            return self._env.set_init_state(self._init_state)
        return None

    # ---- 环境启动（镜像 bridge 的约定） ----

    def _resolve_bddl(self, task):
        t = Path(str(task))
        if not t.suffix:
            t = t.with_suffix(".bddl")
        if not t.is_file():
            t = self.bddl_files_dir / t.name
        if not t.is_file():
            raise FileNotFoundError(
                f"找不到 bddl 文件 {task!r}（也查了 {self.bddl_files_dir}）")
        return t

    def _launch(self, task):
        os.environ.setdefault("MUJOCO_GL", "egl")          # bridge __main__ 同款
        if LIBERO_PATH not in sys.path:
            sys.path.insert(0, LIBERO_PATH)
        from libero.libero.envs import OffScreenRenderEnv
        bddl = self._resolve_bddl(task)
        self._env = OffScreenRenderEnv(
            bddl_file_name=str(bddl),
            camera_heights=self.camera_heights,
            camera_widths=self.camera_widths,
            **self.env_kwargs,
        )
        # 官方指令文本：wrapper 已从 bddl 的 :language 解析好
        # （get_problem_info 里 " ".join —— 已验证）；兜底用文件名文本
        # （与 autodl/libero_bridge.py resolve_task 的官方优先约定一致）。
        lang = getattr(self._env, "language_instruction", None)
        if isinstance(lang, (list, tuple)):
            lang = " ".join(str(w) for w in lang)
        self._task_text = (str(lang).strip() if lang else None) \
            or canon_task_name(bddl.stem)

    # ---- gym 式接口 ----

    def reset(self, task=None, *, seed=None):
        """重建 / 重置环境，返回 BC 同款 obs。

        task：bddl 文件名（带不带 .bddl 都行）或完整路径；省略则沿用当前任务。
        若之前 set_init_state(...) 过，则 env.reset() 之后应用该初始状态
        （镜像 LIBERO 官方评测脚本的顺序），并从它开始空走落定；否则 seed-only。
        """
        if seed is not None:
            self.seed_value = seed
        if task is not None and str(task) != self.task:
            self.task = str(task)
            self._close_env()
        if self._env is None:
            if self.task is None:
                raise ValueError("需要 task（bddl 文件名或路径）")
            self._launch(self.task)
        if self.seed_value is not None:
            self._env.seed(self.seed_value)
        self._env.reset()
        if self._init_state is not None:
            # LIBERO 官方评测（libero/lifelong/evaluate.py）同一条线：
            # reset 后 set_init_state（sim.set_state_from_flattened + forward +
            # 重算 obs）。init 态本身已落定，空走步数用 INIT_SETTLE_STEPS。
            self._env.set_init_state(self._init_state)
            settle = self.init_settle_steps
        else:
            settle = self.settle_steps      # 落定：bridge 约定（物体悬在半空先落定）
        for _ in range(settle):
            a = np.zeros(7)
            a[6] = -1.0                     # 夹爪保持张开（bridge / eval_pro 同款）
            self._env.step(a)
        self._step = 0
        self._last_cmd = None
        self._obj_of_interest = list(self._env.obj_of_interest)
        self._world_goal_binding = None
        return self._obs()

    def step(self, joint_action):
        """执行一个决策：7 维联合动作 -> OSC_POSE，重复 horizon 步。

        joint_action：[bx, by, bz, brx, bry, brz, grip]（int）
          bx..brz ∈ [-16, +16]，0 = 停格；grip ∈ {0=open, 1=close, 2=hold}
        返回 (obs, reward, done, info)；done = 成功（terminated）或决策数到
        max_steps（truncated），两者在 info 里分开给。
        """
        a = decode_joint_action(self.reps, self.horizon, joint_action)
        for _ in range(self.horizon):
            self._env.step(a)
        self._step += 1
        self._last_cmd = a

        success = bool(self._env.check_success())
        terminated = success
        truncated = self._step >= self.max_steps
        info = {
            "success": success,
            "terminated": terminated,
            "truncated": truncated,
            "step": int(self._step),
            "task": self._task_text,
            "obj_of_interest": list(self._obj_of_interest),
        }
        reward = 1.0 if success else 0.0        # 稀疏：与 BC 评测口径一致
        if self.dense_reward:
            dist = self._dense_dist()
            info["dense_dist"] = dist
            reward += self.dense_scale * (-dist)
        return self._obs(), float(reward), bool(terminated or truncated), info

    def close(self):
        self._close_env()

    def _close_env(self):
        if self._env is not None:
            try:
                self._env.close()
            except Exception:
                pass
            self._env = None

    # ---- 内部：obs / 奖励 ----

    def _raw_obs(self):
        # bridge 同款取法：env.env 是底层 robosuite 环境
        return self._env.env._get_observations()

    def _obs(self):
        """BC 同款 state（对照 make_questions.build_state 的键与精度）。"""
        obs = self._raw_obs()
        # 官方 create_dataset.py：ee_ori = T.quat2axisangle(robot0_eef_quat)
        from robosuite.utils.transform_utils import quat2axisangle
        eef = np.asarray(obs["robot0_eef_pos"], float)
        rotvec = np.asarray(quat2axisangle(np.asarray(obs["robot0_eef_quat"], float)), float)
        q = np.asarray(obs["robot0_gripper_qpos"], float)
        # step / t_norm 用【控制步】口径，与 BC 生成器 build_state 一致：
        #   make_questions.py：t0 = ci * H（H = scheme.horizon），
        #       step = int(t0)（控制步下标），t_norm = round(t0 / max(T - 1, 1), 3)，
        #       T = len(ep["actions"]) = 该 episode 的总控制步数。
        #   env 一步决策 = horizon 个控制步，self._step 是决策步下标，故
        #       控制步下标 = self._step * self.horizon。
        #   分母：BC 是逐 episode 按该 demo 实际长度 T 归一的；评测事先不知道 episode
        #   真实长度，所以用 scheme 工件里存的代表性 T-1（训练集 demo 中位数，由
        #   make_questions.py 写入 t_norm_denom），让评测的 t_norm 与 BC 落在同一量程。
        #   只有旧工件没有该字段时，才退回"控制步预算"作分母（此时量程可能差约 10 倍，
        #   加载时会 warn）。
        control_step = self._step * self.horizon
        if self._t_norm_denom:
            total_control_steps = self._t_norm_denom + 1     # 还原成 T，下面减 1
        else:
            total_control_steps = self.max_steps * self.horizon
        state = {
            "task": self._task_text,
            "step": int(control_step),
            "t_norm": round(control_step / max(total_control_steps - 1, 1), 3),
            "eef_pos_m": [round(float(v), 4) for v in eef],
            "eef_rotvec": [round(float(v), 4) for v in rotvec],
            # build_state 用 gripper_states[ei][0]（qpos[0]），这里对齐它，
            # 不用 bridge 的 q0-q1（那是 Jev 几何那条链的约定）
            "gripper_open_m": round(float(q[0]), 4),
        }
        if self._last_cmd is not None:
            state["last_cmd"] = [round(float(v), 3) for v in self._last_cmd]
        out = {"state": state}
        # 图像：BC 训练看双视角（agentview + eye_in_hand），RL 必须一致 ——
        #   否则 backbone 的 hidden 分布错配，readout 在错配分布上学坏。
        #   numpy array 要转 PIL Image（DecisionModel.open_image 认 PIL/路径/base64）。
        # 键名 2026-10-11 在 3090 实测（libero_spatial_swap + libero_object_swap 两任务）：
        #   env.env._get_observations() 的相机键就是 "agentview_image" +
        #   "robot0_eye_in_hand_image"（128×128×3 uint8；注册名 agentview /
        #   robot0_eye_in_hand）—— 没有裸 "eye_in_hand_image"（那是演示数据 h5 里的
        #   eye_in_hand_rgb，别混）。顺序与 BC 训练行一致：agentview 前、腕相机后
        #   （make_questions.py 的 ["agentview", "eye_in_hand"]）。缺哪个跳哪个。
        from PIL import Image as _PILImage
        _CAMS = ("agentview_image", "robot0_eye_in_hand_image")
        imgs = [_PILImage.fromarray(np.asarray(obs[cam]))
                for cam in _CAMS if cam in obs]
        if imgs:
            out["images"] = imgs
        elif not self._warned_no_image:
            # 静默降级是致命的：BC 训练带图像，这里缺图像 → hidden 分布错配，
            # 策略学不出东西，而且不会报错。缺一个也警告（双视角必须都在）。
            miss = [c for c in _CAMS if c not in obs]
            warnings.warn(
                f"[env] obs 里缺相机 {miss} —— 该 obs 没有图像，RL 会退化成 state-only，"
                f"与 BC 训练（双视角）输入分布不一致，训练必然学坏。"
                f"先确认 robosuite 的观测键名（env.env._get_observations()），"
                f"并把键名补进 _obs() 的 _CAMS。", stacklevel=2)
            self._warned_no_image = True
        return out

    # ---- 世界模型用：低维动力学状态（不含图像）----
    # 这是特权状态 PolicyHead 和世界模型的输入，不是视觉 VLM 的输入。
    # 单任务 BPTT 结果必须单独报告，不能称为图像策略或 sim-to-real 成绩。
    WORLD_STATE_NAMES = ("eef_pos", "eef_rotvec", "gripper_open", "obj_pos", "goal_pos")

    def world_state_goal_spec(self):
        from world_state_contract import bind_goal
        if self._world_goal_binding is None:
            self._world_goal_binding = bind_goal(self._env, self.world_state_goal_offset)
        return dict(self._world_goal_binding[0])

    def world_state_contact(self):
        """Return source/gripper contact and whether that query is available."""
        from world_state_contract import native_env
        spec = self.world_state_goal_spec()
        env = native_env(self._env)
        try:
            return bool(env.check_contact(env.robots[0].gripper,
                                          env.get_object(spec["object"]))), True
        except (AttributeError, KeyError, TypeError):
            return False, False

    def world_state(self):
        """返回 13 维动力学状态 + 可用性掩码。

        [eef_pos(3), eef_rotvec(3), gripper_open(1), obj_pos(3), goal_pos(3)]
        单一 BDDL On/In 绑定 source body 与 target site/body，不按 obj_of_interest 排序。
        goal 是 reset 后固定的目标 anchor + 显式 offset，只作距离代理，不等于官方成功。
        不支持的任务明确报错；缺失的机器人字段标 mask=0。
        """
        obs = self._raw_obs()
        v = np.zeros(13, np.float64)
        m = np.zeros(13, np.float64)

        def put(i, arr, n):
            if arr is None:
                return
            a = np.asarray(arr, float).ravel()[:n]
            if a.size == n and np.all(np.isfinite(a)):
                v[i:i + n] = a
                m[i:i + n] = 1.0

        put(0, obs.get("robot0_eef_pos"), 3)
        if "robot0_eef_quat" in obs:
            from robosuite.utils.transform_utils import quat2axisangle
            put(3, quat2axisangle(np.asarray(obs["robot0_eef_quat"], float)), 3)
        if "robot0_gripper_qpos" in obs:
            put(6, [np.abs(np.asarray(obs["robot0_gripper_qpos"], float)).sum()], 1)

        from world_state_contract import native_env, position
        spec = self.world_state_goal_spec()
        env = native_env(self._env)
        _, anchor, goal = self._world_goal_binding
        # A 13-D state cannot model moving/actuated targets. Fail explicitly if
        # that assumption is violated instead of optimizing a stale goal silently.
        if np.linalg.norm(position(env.object_states_dict[spec["target"]]) - anchor) > 0.02:
            raise ValueError("BPTT pilot target moved >2cm; use a fixed target task or a richer state")
        put(7, position(env.object_states_dict[spec["object"]]), 3)
        put(10, goal, 3)
        return v, m

    def success(self):
        """官方成功谓词（世界模型的奖励来源之一）。"""
        try:
            return bool(self._env.check_success())
        except Exception:
            return False

    def _dense_dist(self):
        """夹爪到关注物体几何中心的最小欧氏距离（米）。稠密奖励用。"""
        obs = self._raw_obs()
        tcp = np.asarray(obs["robot0_eef_pos"], float)
        best = None
        for name in self._obj_of_interest:
            try:
                c = np.asarray(obs[f"{name}_pos"], float) + object_center_offset(self._env, name)
            except Exception:
                continue
            d = float(np.linalg.norm(tcp - c))
            best = d if best is None else min(best, d)
        return 0.0 if best is None else best


if __name__ == "__main__":
    # 冒烟：环境起来、全停（hold）几步、打印 obs/奖励。只在有 LIBERO 的训练机上跑。
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default=None, help="bddl 文件名；省略取目录下第一个")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--scheme", default=None, help="scheme 工件 JSON（可选）")
    ap.add_argument("--bddl-dir", default=None, help="bddl 目录（默认 env_libero.BDDL_FILES_DIR）")
    ap.add_argument("--init-dir", default=None,
                    help="转好的 init pickle 目录（按后缀匹配 bddl；给了就从该 init 起）")
    ap.add_argument("--init-index", type=int, default=0, help="用 init 列表里的第几条")
    args = ap.parse_args()

    env = LiberoRLEnv(task=args.task, bddl_files_dir=args.bddl_dir,
                      scheme_artifact=args.scheme, init_dir=args.init_dir)
    task = args.task
    if task is None:
        files = sorted(f for f in os.listdir(env.bddl_files_dir) if f.endswith(".bddl"))
        if not files:
            raise SystemExit(f"bddl 目录是空的：{env.bddl_files_dir}")
        task = files[0]
    if args.init_dir:
        inits = env.load_inits(task)
        path = env.resolve_init_file(task)
        idx = args.init_index % len(inits)
        env.set_init_state(inits[idx])
        print(json.dumps({"init_file": path.name, "init_index": idx,
                          "n_inits": len(inits)}), flush=True)
    env.reset(task)
    for _ in range(args.steps):
        action = np.zeros(7, int)   # 全停 + hold
        action[6] = 2
        obs, reward, done, info = env.step(action)
        print(json.dumps({"reward": reward, "done": done, "info": info,
                          "state": obs["state"]}, ensure_ascii=False), flush=True)
    env.close()
