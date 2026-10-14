"""ppo_jev.py / grpo_jev.py 共用的 RL 原语（readout-only，离散 7 题联合动作）。

粒度：readout-only —— 冻结 backbone，只训 255 路 readout（+ PPO 的 value head）。
动作空间：一个决策步 = 7 道选择题（6 轴 bins + 夹爪 3 选项）的联合答案；每题
独立 softmax 采样，联合对数概率 = 7 题对数概率之和。

前向镜像 train/maincode_jev_serve/model.py 的 forward（不另起炉灶）：
    hidden = backbone(...).last_hidden_state[:, -1] → readout → 255 logits
    → 按每题选项数把无效位掩码成 -1e9
环境接口是 rl/env_libero.py 的 LiberoRLEnv：reset(task) -> obs、
step(7 维 int) -> (obs, reward, done, info)。本文件只被两个训练脚本 import，
不单独运行。

⚠️ 状态：py_compile 通过；【未在真实 LIBERO 环境上验证过】。
"""

from __future__ import annotations

import json
import shutil
import sys
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

_TRAIN_DIR = Path(__file__).resolve().parents[1]  # train/（maincode_jev_serve 的父目录）
if str(_TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAIN_DIR))
# 注意：env_libero import 时会自己把 data_prep 加进 sys.path。

N_QUESTIONS = 7    # 6 轴 + 1 夹爪
N_AXES = 6
MAX_OPTIONS = 255  # 与 maincode_jev_serve/model.py 一致


# ----------------------------------------------------------------------------
# 模型装配（readout-only）
# ----------------------------------------------------------------------------

def load_rl_model(ckpt: str, device: str | None = None, with_value_head: bool = True):
    """加载 BC checkpoint 的 DecisionModel，冻结 backbone，返回 (model, value_head)。

    value_head：nn.Linear(hidden_size, 1)，与 readout 同一 dtype / 设备，消费
    同一个 last hidden state（镜像 model.py forward 里 readout 的用法）。
    with_value_head=False（GRPO）时返回 (model, None)。
    """
    from maincode_jev_serve.model import DecisionModel

    model = DecisionModel(checkpoint=ckpt, train=True, device=device)
    model.backbone.requires_grad_(False)                     # readout-only
    if not with_value_head:
        return model, None
    hidden = int(model.backbone.config.text_config.hidden_size)
    value_head = torch.nn.Linear(hidden, 1, dtype=model.readout.weight.dtype)
    value_head.to(model.device_name)
    return model, value_head


def forward_hidden_logits(model, batch):
    """镜像 maincode_jev_serve/model.py 的 forward，并把 last hidden 一起返回。

    返回 (hidden [B, H], logits [B, 255])；logits 已按每题选项数掩码（-1e9）。
    """
    hidden = model.backbone(**batch.inputs, use_cache=False).last_hidden_state[:, -1]
    logits = model.readout(hidden).float()
    mask = torch.arange(MAX_OPTIONS, device=logits.device)[None] >= torch.tensor(
        batch.counts, device=logits.device)[:, None]
    return hidden, logits.masked_fill(mask, -1e9)


def step_value(value_head, hidden, n_steps: int) -> torch.Tensor:
    """每个决策步输出恰好 1 个 value：把该步 7 行 hidden 平均成 1 个向量再喂 value head。

    hidden: [7·n_steps, H]（row-major —— rows_for_obs 对每个决策步生成连续 7 行，
    所以 view 成 [n_steps, 7, H] 后第 0 维就是决策步）。
    返回 [n_steps]（float，与输入同 device）。

    为什么取 7 行平均而不是只取某一行：模型对每个决策步生成 7 个 hidden（每题一行），
    但 GAE return 是每决策步 1 个；平均同时用上 7 行的信息，并保证 value 张量形状
    恒等于 [N, T] 的 return（PPO Bug A 的修复点 —— 旧代码直接 value_head(hidden)
    得到 7 个 value/步，与 1 个 return/步形状对不上）。
    """
    h = hidden.view(n_steps, N_QUESTIONS, -1).mean(dim=1)
    return value_head(h).squeeze(1).float()


def counts7_of(batch, n_envs: int) -> tuple[int, ...]:
    """校验 batch 是 n_envs × 7 题的 env-major 布局，返回 7 题选项数。

    要求所有 env 的 7 题选项数完全一致，且第 7 题（夹爪）是 3 选项。
    """
    counts = tuple(batch.counts)
    per = counts[:N_QUESTIONS]
    if len(counts) != n_envs * N_QUESTIONS or counts != per * n_envs:
        raise ValueError(
            f"batch 布局不符：期望 {n_envs} env × {N_QUESTIONS} 题且各 env 选项数一致，"
            f"得到 {len(counts)} 行，counts={per}")
    if per[N_AXES] != 3:
        raise ValueError(f"第 7 题（夹爪）必须是 3 选项，得到 {per[N_AXES]}")
    return per


# ----------------------------------------------------------------------------
# 7 题联合动作的采样 / 概率 / 熵 / KL
# ----------------------------------------------------------------------------

def _per_question(logits, counts7):
    """logits [7B, 255]（env/sample-major）→ 每题有效位的 [B, c_q] 切片列表。"""
    b = logits.shape[0] // N_QUESTIONS
    view = logits.view(b, N_QUESTIONS, MAX_OPTIONS)
    return [view[:, q, :counts7[q]] for q in range(N_QUESTIONS)]


def sample_actions(logits, counts7, n_envs: int, temp: float, groups: int = 1):
    """按温度采样 7 题联合动作。

    logits: [7·n_envs, 255]（env-major）。groups>1 时对同一批 obs 每题独立采样
    groups 份（GRPO 组内采样，有放回）。
    返回 (actions [n_envs·groups, 7] int64 选项下标,
          logprob [n_envs·groups] 7 题联合对数概率)。
    """
    b = n_envs * groups
    actions = torch.empty(b, N_QUESTIONS, dtype=torch.int64, device=logits.device)
    logprob = torch.zeros(b, device=logits.device)
    for q, lq in enumerate(_per_question(logits, counts7)):
        logp = torch.log_softmax(lq / temp, dim=-1)              # [n_envs, c_q]
        if groups > 1:
            logp = logp.repeat_interleave(groups, 0)             # [b, c_q]
        a = torch.multinomial(logp.exp(), 1, replacement=True).squeeze(1)
        actions[:, q] = a
        logprob = logprob + logp.gather(1, a[:, None]).squeeze(1)
    return actions, logprob


def joint_logprob(logits, counts7, actions) -> torch.Tensor:
    """给定 7 题 logits [7B, 255] 和动作 [B, 7]（选项下标），返回联合对数概率 [B]。"""
    out = torch.zeros(actions.shape[0], device=logits.device)
    for q, lq in enumerate(_per_question(logits, counts7)):
        out = out + torch.log_softmax(lq, dim=-1).gather(1, actions[:, q:q + 1]).squeeze(1)
    return out


def joint_entropy(logits, counts7) -> torch.Tensor:
    """7 题熵之和 H(π(·|s)) = Σ_q H_q，[B]。"""
    out = torch.zeros(logits.shape[0] // N_QUESTIONS, device=logits.device)
    for lq in _per_question(logits, counts7):
        p = torch.softmax(lq, dim=-1)
        out = out - (p * torch.log_softmax(lq, dim=-1)).sum(-1)
    return out


def joint_kl(logits, counts7, ref_logits) -> torch.Tensor:
    """KL(π_ref ‖ π) = Σ_q Σ_o p_ref(o) (log p_ref(o) − log p(o))，[B]（≥ 0）。

    ref_logits 与 logits 同形状 [7B, 255]（GRPO 参考 readout 的输出，无需掩码，
    本函数按每题选项数切片）。
    """
    out = torch.zeros(logits.shape[0] // N_QUESTIONS, device=logits.device)
    for lq, rq in zip(_per_question(logits, counts7), _per_question(ref_logits, counts7)):
        p_ref = torch.softmax(rq, dim=-1)
        out = out + (p_ref * (torch.log_softmax(rq, dim=-1) - torch.log_softmax(lq, dim=-1))).sum(-1)
    return out


# ----------------------------------------------------------------------------
# 动作 / 行 与环境的换算
# ----------------------------------------------------------------------------

def to_env_action(row, counts7) -> np.ndarray:
    """模型答案（7 个选项下标）→ env 的 7 维 int 联合动作。

    前 6 题：选项下标减 (c_q−1)//2 得到带符号格（0 = 停格，与 env_libero 约定一致）；
    第 7 题：下标直接是夹爪码 {0=open, 1=close, 2=hold}。
    """
    a = np.zeros(N_QUESTIONS, np.int64)
    for q in range(N_AXES):
        a[q] = int(row[q]) - (counts7[q] - 1) // 2
    a[N_AXES] = int(row[N_AXES])
    return a


def rows_for_obs(obs, questions) -> list[dict]:
    """env obs -> 7 行 DecisionInput（对齐 make_questions.py 的输出行格式）。"""
    rows = [{"state": obs["state"], "question": q} for q in questions]
    if obs.get("images"):
        for r in rows:
            r["images"] = obs["images"]
    return rows


# ----------------------------------------------------------------------------
# 任务 / 格子方案 / 环境
# ----------------------------------------------------------------------------

def resolve_tasks_and_scheme(args):
    """解析 (tasks, scheme, n_bins, horizon)。

    --scheme：直接用工件；否则若给了 --data，用 env_libero.fit_reps_from_demos
    （与 BC 同一代码路径）拟合并存成 <out>/scheme.json；两者都没有 → 均匀兜底
    （只能冒烟，会打警告）。--env 优先；否则从 --data 的演示里推导任务列表。
    """
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    from env_libero import fit_reps_from_demos, load_scheme_artifact, save_scheme_artifact
    from make_questions import list_episodes

    scheme, n_bins, horizon = args.scheme, args.n_bins, args.horizon
    if scheme is None and args.data:
        reps, scheme_obj = fit_reps_from_demos(
            Path(args.data), suites=args.suites or None,
            horizon=args.horizon, n_bins=args.n_bins)
        scheme = str(args.scheme_out or (out_dir / "scheme.json"))
        save_scheme_artifact(scheme_obj, scheme,
                             t_norm_denom=getattr(scheme_obj, "t_norm_denom", None))
        n_bins, horizon = int(reps.shape[1]), int(scheme_obj.horizon)
        print(f"[scheme] 从演示拟合并保存：{scheme}（{n_bins} 格/轴，H={horizon}）", flush=True)
    if scheme is not None:
        reps, horizon = load_scheme_artifact(scheme)
        n_bins = int(reps.shape[1])
    else:
        warnings.warn(
            "没有 scheme 工件：env 会用均匀兜底格，与 BC 检查点的 quantile 题面"
            "不一致 —— 只能冒烟测试，正式 RL 请给 --scheme 或 --data。")

    tasks = [t.strip() for t in args.env.split(",") if t.strip()] if args.env else None
    if not tasks and args.data:
        eps = list_episodes(Path(args.data), args.suites or None)
        tasks = sorted({task for (_suite, task, _idx, _path, _key) in eps})
    if not tasks:
        # 兜底：--env / --data 都没给 → 用 LIBERO bddl 目录下全部任务
        # （操作手册的命令行就是这么写的；此时若也没 --scheme，会是均匀兜底格，
        #  只有冒烟意义，正式 RL 请给 --scheme 或 --data）
        from env_libero import BDDL_FILES_DIR
        bddl_dir = Path(BDDL_FILES_DIR)
        if bddl_dir.is_dir():
            tasks = sorted(f.stem for f in bddl_dir.glob("*.bddl"))
            print(f"[setup] 未给 --env/--data：默认使用 {bddl_dir} 下全部 {len(tasks)} 个任务",
                  flush=True)
    if not tasks:
        raise SystemExit("需要 --env（逗号分隔的 bddl 任务名）或 --data（从演示数据推导任务）")
    return tasks, scheme, n_bins, horizon


def make_env(task: str, scheme, args, seed: int):
    """按 trainer 的 CLI 参数建一个 LiberoRLEnv（懒 import，构造即 reset）。"""
    from env_libero import LiberoRLEnv

    return LiberoRLEnv(
        task=task, scheme_artifact=scheme, max_steps=args.max_env_steps,
        dense_reward=args.dense_reward, dense_scale=args.dense_scale, seed=seed)


class TaskEnvCache:
    """LRU 环境缓存：GRPO 按任务懒建 trunk/branch 环境，超上限就关掉最久没用的。

    LIBERO 环境启动慢、常驻占内存，所以设上限（默认 = 每迭代任务数 + 2），
    超出时 close() 最久未用的任务环境（再访问时按需重建）。
    """

    def __init__(self, factory, max_tasks: int):
        self.factory = factory
        self.max_tasks = max(1, int(max_tasks))
        self._envs: OrderedDict[str, object] = OrderedDict()

    def get(self, task: str):
        if task in self._envs:
            self._envs.move_to_end(task)
            return self._envs[task]
        env = self.factory(task)
        self._envs[task] = env
        while len(self._envs) > self.max_tasks:
            old_task, old_env = self._envs.popitem(last=False)
            old_env.close()
        return env

    def close_all(self):
        for env in self._envs.values():
            env.close()
        self._envs.clear()


# ----------------------------------------------------------------------------
# 保存
# ----------------------------------------------------------------------------

def save_rl_artifact(out, model, value_head, config: dict) -> Path:
    """写 RL 产物：readout.safetensors（+ value_head.safetensors）+ rl_config.json。

    backbone 不存 —— 与 base checkpoint 完全一致，重建时复用（见 rl_config.json
    的 rebuild 字段）。readout 的 key 与 model.py 的保存一致：{"weight"}。
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    save_file({"weight": model.readout.weight.detach().cpu().contiguous()},
              str(out / "readout.safetensors"))
    if value_head is not None:
        state = {k: v.detach().cpu().contiguous() for k, v in value_head.state_dict().items()}
        save_file(state, str(out / "value_head.safetensors"))
    cfg = {"format_version": 1, "has_value_head": value_head is not None,
           "note": "readout-only RL 产物；backbone 未动，复用 base checkpoint 的 backbone",
           **config}
    (out / "rl_config.json").write_text(
        json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def merge_checkpoint(base_ckpt: str, dest: str, model, value_head) -> Path:
    """把 base checkpoint 整目录拷到 dest 并覆盖 readout.safetensors（可选）。

    之后 DecisionModel(checkpoint=dest) 直接就是 RL 微调后的模型
    （decision_config.json 保持原样，温度等元数据不动）。会真实拷贝整个
    checkpoint（几十 GB），慎用；目标目录已存在且非空则拒绝。
    """
    dest = Path(dest)
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"merge 目标已存在且非空：{dest}")
    print(f"[save] 合并 checkpoint（整目录拷贝 {base_ckpt}，可能较慢）...", flush=True)
    shutil.copytree(Path(base_ckpt), dest)
    save_file({"weight": model.readout.weight.detach().cpu().contiguous()},
              str(dest / "readout.safetensors"))
    if value_head is not None:
        state = {k: v.detach().cpu().contiguous() for k, v in value_head.state_dict().items()}
        save_file(state, str(dest / "value_head.safetensors"))
    return dest
