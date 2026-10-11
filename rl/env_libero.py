"""LIBERO RL 环境接口（Stage 2 PPO / GRPO 用）。

把 Jev 决策模型一个决策步的"7 道选择题联合答案"（6 轴格 + 夹爪）解码成
LIBERO OSC_POSE 动作送进仿真器，返回 BC 同款 state、稀疏成功奖励（可选稠密项），
供 PPO / GRPO 采样动作、拿奖励。

⚠️ 状态：py_compile 通过；【未在真实 LIBERO 环境上跑过】。首次在训练机上跑
之前，先跑一次 `python env_libero.py` 冒烟（reset + 全停 5 步），确认 obs 键名
与仿真器版本一致。

结构与约定一律沿用已验证的实现，不另起炉灶（对应关系见每处注释）：
  - 格码 -> 动作值解码：data_prep/schemes.py 的 PerAxisScheme.decode
    （per_step = reps[axis][bin_idx] / horizon，重复 horizon 步；夹爪原样通过）
  - 题面生成：data_prep/make_questions.py 的 make_axis_question / make_grip_question
    （直接 import，一字不改）
  - 环境启动 / 落定 / 判成功：autodl/libero_bridge.py 的约定
    （OffScreenRenderEnv + SETTLE_STEPS + env.check_success()）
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


# ----------------------------------------------------------------------------
# 格子工件：reps 的来源与持久化
# ----------------------------------------------------------------------------

def save_scheme_artifact(scheme, path):
    """把拟合好的格子方案写成 RL 侧要读的 JSON 工件。

    与 make_questions.py 拟合用的是同一个 scheme 对象，直接导出它的 _reps，
    两边天然一致。在 make_questions.py 的 main() 里加一行
    `save_scheme_artifact(scheme, "<out>.scheme.json")` 即可产出。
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
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return str(path)


def load_scheme_artifact(path):
    """读 scheme 工件，返回 (reps [6, n_bins], horizon)。"""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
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
    for (_suite, _task, _idx, path, key) in fit_eps[:max_fit_eps]:
        d = read_episode(path, key, "none")
        T = len(d["actions"])
        n = T // scheme.horizon
        if n:
            fit_chunks.append(d["actions"][: n * scheme.horizon].reshape(n, scheme.horizon, 7))
    if not fit_chunks:
        raise ValueError("没有足够的 chunk 来拟合格子")
    scheme.fit(np.concatenate(fit_chunks, 0))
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

    obs 一律是 BC 同款 dict：{"state": {...}}（键与 build_state 一致）。
    图像先不做（state-only RL），见 _obs() 里的 TODO。

    训练 rollout 用 Panda（OffScreenRenderEnv 默认 robots=["Panda"]，示范数据
    也是 Panda 采的）；RM75 是评测台，与本环境无关。
    """

    def __init__(self, task=None, bddl_files_dir=None, *, scheme_artifact=None,
                 horizon=None, n_bins=33, max_steps=300, dense_reward=False,
                 dense_scale=1.0, settle_steps=SETTLE_STEPS, camera_heights=128,
                 camera_widths=128, seed=None, **env_kwargs):
        self.bddl_files_dir = Path(bddl_files_dir or BDDL_FILES_DIR)
        self.task = task
        self.max_steps = int(max_steps)
        self.dense_reward = bool(dense_reward)
        self.dense_scale = float(dense_scale)
        self.settle_steps = int(settle_steps)
        self.camera_heights = int(camera_heights)
        self.camera_widths = int(camera_widths)
        self.seed_value = seed
        self.env_kwargs = dict(env_kwargs)

        if scheme_artifact is not None:
            self.reps, self.horizon = load_scheme_artifact(scheme_artifact)
        else:
            self.horizon = int(horizon or 1)
            self.reps = _fallback_reps(n_bins, self.horizon)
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
        # 落定：bridge 的 rollout 约定（物体悬在半空先跑 SETTLE_STEPS；夹爪保持张开）
        for _ in range(self.settle_steps):
            a = np.zeros(7)
            a[6] = -1.0
            self._env.step(a)
        self._step = 0
        self._last_cmd = None
        self._obj_of_interest = list(self._env.obj_of_interest)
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
        state = {
            "task": self._task_text,
            "step": int(self._step),
            "t_norm": round(self._step / max(self.max_steps - 1, 1), 3),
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
        from PIL import Image as _PILImage
        imgs = [_PILImage.fromarray(np.asarray(obs[cam]))
                for cam in ("agentview_image", "eye_in_hand_image") if cam in obs]
        if imgs:
            out["images"] = imgs
        return out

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
    args = ap.parse_args()

    env = LiberoRLEnv(task=args.task, scheme_artifact=args.scheme)
    if args.task is None:
        files = sorted(f for f in os.listdir(env.bddl_files_dir) if f.endswith(".bddl"))
        if not files:
            raise SystemExit(f"bddl 目录是空的：{env.bddl_files_dir}")
        env.reset(files[0])
    else:
        env.reset(args.task)
    for _ in range(args.steps):
        action = np.zeros(7, int)   # 全停 + hold
        action[6] = 2
        obs, reward, done, info = env.step(action)
        print(json.dumps({"reward": reward, "done": done, "info": info,
                          "state": obs["state"]}, ensure_ascii=False), flush=True)
    env.close()
