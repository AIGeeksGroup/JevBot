"""VLA 风格评测：训练好的 Jev 策略在 LIBERO(-Pro) 上的 held-out 成功率。

评测协议（对齐 LIBERO-Pro / OpenVLA 一系的学术口径）：
    obs = 图像（agentview + eye_in_hand 双视角，与 BC 训练同款）+ state 文本
    -> 模型输出 7 道选择题的联合答案（6 轴 bins + 夹爪 3 选项）
    -> env.step(7 维联合动作)（解码 = PerAxisScheme.decode，见 env_libero）
    -> 每步由 LIBERO 官方 check_success() 判成功（info["success"]）。
每题在有效选项上取 argmax —— 贪心解码，不采样、不用温度（评测口径；训练
rollout 的按温度采样是另一条路径，见 rl_common.sample_actions）。
每任务默认 50 集；任务来自 held-out 的 bddl/init 文件（LIBERO-Pro 测试集，
训练从未见过），逐集确定性种子 ep_seed = base_seed + task_idx*1000 + ep_idx。

初始状态（LIBERO-Pro 的核心口径）：--init-dir 指向转好的 init pickle 目录
（如 /root/autodl-tmp/init_np/<suite>，由 autodl/convert_inits.py 从官方
.pruned_init 转换而来；也可以给 init_np/ 这种按 suite 分目录的父目录，会自动
下钻到与 --bddl-dir 同名的子目录）。目录里的文件按「文件名以 bddl 词干结尾」
后缀匹配到任务（LIBERO-Pro 的 init 名带场景前缀，如 KITCHEN_SCENE3_xxx.pkl，
和 bddl 名不是一一对应；规则与 env_libero.resolve_init_file / autodl/eval_pro.py
一致）。
第 ep 集用 init[ep % len(inits)]，经 env.set_init_state(...) 在 reset 后应用
—— 即 LIBERO 官方评测（libero/lifelong/evaluate.py）里
env.set_init_state(init_states[i]) 的同一条线。给了 init 就不再是纯种子变化，
但这才是 LIBERO-Pro 的 benchmark 口径。
没给 --init-dir、或某任务没有对应 init 文件时，退化 seed-only 重置并打警告
（那【不是】LIBERO-Pro 口径，结果不能当 Pro 分数用）。
每集用的 init 文件名/下标记录在 eval_results.json 的 episodes_detail 里。

录像：每 --save-video-every 集（默认 25）录一段 mp4，帧取模型看到的
agentview（env obs["images"][0]），写 <out>/videos/。

⚠️ 状态：py_compile 通过。init 加载这条路径（set_init_state 的调用序列 +
init_np 的 pickle + 官方 bddl）已于 2026-10-11 在 3090 上按同一调用序列实测
通过；eval_vla 整体仍未在训练机上端到端跑过 —— 首次上机先跑
`python env_libero.py` 冒烟确认 env 接口，再小规模（--episodes 2 --tasks <一个任务>）
试跑对表。mp4 需要 imageio + imageio-ffmpeg（本地 requirements.txt 没列；
缺了会自动跳过录像并打警告，不影响成功率统计）。
──
用法：
    python eval_vla.py --rl-ckpt ./ckpt_rl_ppo --scheme ../data_prep/train.jsonl.scheme.json \
        --base-ckpt ../ckpt_hf --episodes 50 --tasks <task1> <task2> ... \
        --bddl-dir /root/autodl-tmp/.../bddl_files/<suite> \
        --init-dir /root/autodl-tmp/init_np/<suite> \
        --out ./eval_results --save-video-every 25

--rl-ckpt 可以是 ppo_jev.py 的 --out（readout.safetensors + rl_config.json，配合
--base-ckpt 重建 backbone），也可以是 --merge-checkpoint 产出的完整 checkpoint
目录（自带 decision_config.json，直接加载）。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from env_libero import BDDL_FILES_DIR, LiberoRLEnv
# _per_question：与训练采样（rl_common.sample_actions）共用同一套"每题有效位切片"，
# 保证贪心解码和采样看到的是同一批 logits 位。
from rl_common import (_per_question, counts7_of, load_rl_model, rows_for_obs,
                       to_env_action)


def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rl-ckpt", required=True,
                    help="RL 产物目录（readout.safetensors + rl_config.json）或已合并的完整 checkpoint")
    ap.add_argument("--base-ckpt", default=None,
                    help="BC 阶段的 HF checkpoint 目录（RL 产物模式必需；缺省读 rl_config.json 里记录的 base_checkpoint）")
    ap.add_argument("--scheme", default=None,
                    help="格子方案工件 JSON（env 解码用；缺省 = 均匀兜底格，只冒烟）")
    ap.add_argument("--episodes", type=int, default=50, help="每任务集数（LIBERO-Pro 口径 = 50）")
    ap.add_argument("--tasks", nargs="+", default=None,
                    help="bddl 任务名（省略 = bddl 目录下全部任务，同 ppo_jev.py 的约定）")
    ap.add_argument("--bddl-dir", default=None,
                    help="bddl 目录（默认 env_libero.BDDL_FILES_DIR；指到 LIBERO-Pro 测试集目录）")
    ap.add_argument("--init-dir", default=None,
                    help="转好的 init pickle 目录（LIBERO-Pro 初始状态，如 "
                         "/root/autodl-tmp/init_np/<suite>；按后缀匹配 bddl，每集 ep 用 "
                         "init[ep % n]）。不给 = 全部 seed-only，不是 LIBERO-Pro 口径")
    ap.add_argument("--out", default="./eval_results", help="结果 JSON 与视频的输出目录")
    ap.add_argument("--save-video-every", type=int, default=25,
                    help="每多少集录一段 mp4（集号 0, N, 2N...；0 = 不录）")
    ap.add_argument("--max-steps", type=int, default=300,
                    help="每集最大决策步数（env_libero 口径：一个决策 = horizon 个机器人步）")
    ap.add_argument("--camera-size", type=int, default=128,
                    help="相机边长，必须与 BC 训练一致（默认 128）")
    ap.add_argument("--fps", type=int, default=30, help="录像帧率（与 LIBERO demo 脚本一致）")
    ap.add_argument("--seed", type=int, default=0,
                    help="base seed：ep_seed = seed + task_idx*1000 + ep_idx")
    ap.add_argument("--init-offset", type=int, default=0,
                    help="从每个任务的第几个 init 开始；开发集对照可用 30，默认 0")
    ap.add_argument("--device", default=None, help="cuda / cpu（缺省自动）")
    args = ap.parse_args()
    if args.episodes < 1:
        ap.error("--episodes 必须 ≥ 1")
    if args.max_steps < 1:
        ap.error("--max-steps 必须 ≥ 1")
    if args.save_video_every < 0:
        ap.error("--save-video-every 必须 ≥ 0")
    if args.init_offset < 0:
        ap.error("--init-offset 必须 ≥ 0")
    return args


# ----------------------------------------------------------------------------
# 模型与动作
# ----------------------------------------------------------------------------

def load_eval_model(rl_ckpt: str, base_ckpt: str | None, device: str | None):
    """加载评测模型，返回 (model, 模式名, 实际 base 目录)。

    两种 --rl-ckpt：
      1. 已合并的完整 checkpoint（有 decision_config.json）—— 直接 DecisionModel 加载；
      2. RL 产物目录（readout.safetensors + rl_config.json）—— 先用 base checkpoint
         重建 backbone + BC readout，再覆盖 readout 权重（与 rl_config.json 的
         rebuild 字段描述一致）。
    """
    rl = Path(rl_ckpt)
    if (rl / "decision_config.json").is_file():
        # Complete deployments may use an older audited assembly with LoRA and
        # a checkpoint-local decision_deployment.py.  The collection path has
        # already exercised that loader; reuse it instead of assuming the newest
        # DecisionModel format and silently dropping or rejecting the adapter.
        from policy_loading import load_collection_policy
        model, provenance = load_collection_policy(str(rl), device)
        return model, "complete_checkpoint:" + provenance["loader"], str(rl)
    if not (rl / "readout.safetensors").is_file():
        raise SystemExit(
            f"{rl} 既没有 decision_config.json（合并产物）也没有 readout.safetensors"
            f"（RL 产物）：--rl-ckpt 应指向 ppo_jev.py 的 --out / iter_XXXXXX，"
            f"或 --merge-checkpoint 的产物目录")
    base = base_ckpt
    if base is None and (rl / "rl_config.json").is_file():
        cfg = json.loads((rl / "rl_config.json").read_text(encoding="utf-8"))
        base = cfg.get("base_checkpoint")
    if not base or not (Path(base) / "decision_config.json").is_file():
        raise SystemExit(
            f"需要 base checkpoint（含 decision_config.json）：用 --base-ckpt 指定"
            f"（rl_config.json 里记录的 base_checkpoint = {base!r}，本机找不到）")
    model, _ = load_rl_model(str(base), device, with_value_head=False)
    model.readout.load_state_dict(load_file(str(rl / "readout.safetensors")))
    return model, "rl_readout", str(base)


def greedy_actions(logits, counts7) -> torch.Tensor:
    """7 题联合动作的贪心解码：每题在有效选项上取 argmax。

    logits [B·7, 255]（已按 counts 掩码）→ [B, 7] int64 选项下标。切片沿用
    rl_common._per_question（与训练采样同一套），每题把 softmax 采样换成 argmax。
    """
    per_q = _per_question(logits, counts7)                        # 7 × [B, c_q]
    return torch.stack([lq.argmax(dim=-1) for lq in per_q], dim=1)


# ----------------------------------------------------------------------------
# 录像（imageio.v2，与 LIBERO demo 脚本 / openvla_oft_libero_utils 同款写法）
# ----------------------------------------------------------------------------

def agentview_frame(obs):
    """env obs 里的 agentview 帧（obs["images"] 的第一个相机 = 模型看的那路）。

    没图（env 版本不同）时返回 None，调用方跳过录像。
    """
    imgs = obs.get("images")
    if not imgs:
        return None
    return np.asarray(imgs[0].convert("RGB"), np.uint8)


def write_video(path: Path, frames, fps: int):
    """写 mp4。默认走 imageio.get_writer(mp4, fps)（LIBERO demo 脚本同款，训练机上
    = imageio-ffmpeg 插件）；若默认插件编不了 h264（例如环境里只有 pyav 且缺编码器），
    用 v2 的 format="FFMPEG" 重试一次，再失败就抛给调用方（主流程只警告、不中断评测）。
    """
    import imageio.v2 as imageio

    path.parent.mkdir(parents=True, exist_ok=True)

    def _write(**kwargs):
        writer = imageio.get_writer(str(path), fps=fps, **kwargs)
        try:
            for frame in frames:
                writer.append_data(frame)
        finally:
            try:
                writer.close()
            except Exception:
                pass

    try:
        _write()
    except Exception:
        _write(format="FFMPEG")   # v2 里 format= 才是选插件的写法；缺 imageio-ffmpeg 时抛 ImportError


def resolve_tasks(args) -> list[str]:
    if args.tasks:
        return [t.strip() for t in args.tasks if t.strip()]
    bddl_dir = Path(args.bddl_dir or BDDL_FILES_DIR)
    tasks = sorted(f.stem for f in bddl_dir.glob("*.bddl"))       # 与 ppo_jev.py 同款约定
    if not tasks:
        raise SystemExit(f"没有 --tasks，且 {bddl_dir} 下没有 *.bddl")
    print(f"[setup] 未给 --tasks：使用 {bddl_dir} 下全部 {len(tasks)} 个任务", flush=True)
    return tasks


def resolve_task_inits(env, task):
    """该任务的 init：(init 文件名, inits 状态列表)；没有就 (None, []) 并警告。

    退化的情况（没配置 --init-dir / 没匹配到 init 文件 / 匹配不唯一）都会打
    「不是 LIBERO-Pro 口径」的警告 —— Pro 分数必须每集从 init 起，seed-only 只能冒烟。
    """
    if env.init_dir is None:
        return None, []
    try:
        init_file = env.resolve_init_file(task).name
        inits = env.load_inits(task)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[warn] {task}: 没有可用的 init 文件（{exc}）—— 该任务退化为 seed-only，"
              f"这不是 LIBERO-Pro 口径", flush=True)
        return None, []
    return init_file, inits


# ----------------------------------------------------------------------------
# 主流程：任务 × 集数，逐决策步贪心 rollout
# ----------------------------------------------------------------------------

def main():
    args = parse_args()
    tasks = resolve_tasks(args)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.scheme is None:
        print("[warn] 没给 --scheme：env 会用均匀兜底格，与 BC 检查点的 quantile 题面"
              "不一致 —— 只能冒烟，正式评测必须给与检查点训练时同一份 scheme 工件。",
              flush=True)

    if args.init_dir is None:
        print("[warn] 没给 --init-dir：所有 episode 都是 seed-only 重置 —— 这不是 "
              "LIBERO-Pro 口径（Pro = 每集从该任务自己的 perturbed init 起，"
              "见 env.set_init_state / LIBERO 官方 libero/lifelong/evaluate.py），"
              "结果只能当冒烟/对照，不能当 Pro 分数。", flush=True)
    else:
        print(f"[setup] init 目录：{args.init_dir}（按后缀匹配 bddl；第 ep 集用 init[ep % n]）",
              flush=True)

    video_ok = args.save_video_every > 0
    if video_ok:
        try:
            import imageio.v2  # noqa: F401
        except ImportError as exc:
            print(f"[warn] 没有 imageio（{exc}）：关闭录像，只统计成功率。"
                  f"pip install imageio imageio-ffmpeg 后重跑。", flush=True)
            video_ok = False

    model, mode, base_used = load_eval_model(args.rl_ckpt, args.base_ckpt, args.device)
    model.eval()
    print(f"[setup] 模型：{mode} ← {args.rl_ckpt}（base {base_used}）；设备 {model.device_name}",
          flush=True)
    print(f"[setup] {len(tasks)} 任务 × {args.episodes} 集；max_steps={args.max_steps}（决策步）；"
          f"录像 every {args.save_video_every if video_ok else 'off'}", flush=True)

    t0 = time.time()
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    per_task = []
    tot_eps = tot_succ = 0
    tot_steps = 0.0
    warned_no_images = False

    for ti, task in enumerate(tasks):
        # 每任务一个常驻 env（reset 换种子；不换 task 就不重建仿真器）
        env = LiberoRLEnv(
            bddl_files_dir=args.bddl_dir, scheme_artifact=args.scheme,
            max_steps=args.max_steps,
            dense_reward=False,           # 评测只看 check_success，用稀疏奖励
            camera_heights=args.camera_size, camera_widths=args.camera_size,
            init_dir=args.init_dir)       # LIBERO-Pro 初始状态（None = seed-only）
        questions = env.questions
        counts7_ref = None
        task_text = None
        details = []
        n_succ = 0
        sum_steps = 0.0
        try:
            # 该任务的 init（每集 ep % n；没有就警告并退化为 seed-only）
            init_file, inits = resolve_task_inits(env, task)
            if inits:
                if args.init_offset + args.episodes > len(inits):
                    raise SystemExit(f"{task}: init 只有 {len(inits)} 条，无法从 "
                                     f"{args.init_offset} 起取 {args.episodes} 条独立初态")
                print(f"[setup] {task}: init {init_file}（{len(inits)} 条初始状态，从 "
                      f"{args.init_offset} 起）", flush=True)
            for ep in range(args.episodes):
                seed = args.seed + ti * 1000 + args.init_offset + ep
                # LIBERO-Pro 口径：先 set_init_state，reset 后由 env 内部应用
                #（镜像官方评测 reset -> set_init_state -> 空走几步的顺序）
                init_idx = None
                if inits:
                    init_idx = args.init_offset + ep
                    env.set_init_state(inits[init_idx])
                record = video_ok and ep % args.save_video_every == 0
                obs = env.reset(task, seed=seed)
                if task_text is None:
                    task_text = obs["state"].get("task")
                if not warned_no_images and not obs.get("images"):
                    print("[warn] env obs 里没有 images：模型只拿到 state（与 BC 训练分布"
                          "不一致），且不会录像 —— 先在训练机跑 `python env_libero.py` 冒烟"
                          "确认相机键名与仿真器版本。", flush=True)
                    warned_no_images = True
                frames = []
                if record:
                    f0 = agentview_frame(obs)
                    if f0 is not None:
                        frames.append(f0)

                reward_sum = 0.0
                steps = 0
                success = False
                with torch.no_grad():
                    for t in range(args.max_steps):
                        rows = rows_for_obs(obs, questions)
                        batch = model.prepare(rows)               # 7 题一前向
                        counts7 = counts7_of(batch, 1)
                        if counts7_ref is None:
                            counts7_ref = counts7
                        elif counts7 != counts7_ref:
                            raise ValueError(
                                f"选项数与首步不一致：{counts7} vs {counts7_ref}")
                        # Evaluation needs logits only.  model(batch) is the
                        # common contract for both current DecisionModel and
                        # checkpoint-local audited deployment loaders.
                        logits = model(batch)
                        acts = greedy_actions(logits, counts7)    # [1, 7] 选项下标
                        obs, reward, done, info = env.step(
                            to_env_action(acts[0].cpu().numpy(), counts7))
                        steps = t + 1
                        reward_sum += float(reward)
                        if record:
                            f = agentview_frame(obs)
                            if f is not None:
                                frames.append(f)
                        if done:                                  # 成功（terminated）或步数到顶（truncated）
                            success = bool(info.get("success"))
                            break

                video_rel = None
                if record and frames:
                    name = f"{Path(str(task)).stem}_ep{ep:02d}_seed{seed}_success{int(success)}.mp4"
                    video_path = out_dir / "videos" / name
                    try:
                        write_video(video_path, frames, args.fps)
                        video_rel = str(video_path.relative_to(out_dir)).replace("\\", "/")
                    except Exception as exc:                      # 录像失败不毁评测
                        print(f"[warn] 录像失败（{video_path.name}）：{exc}", flush=True)

                n_succ += int(success)
                sum_steps += steps
                details.append({"ep": ep, "seed": seed, "success": success,
                                "steps": steps, "reward_sum": round(reward_sum, 4),
                                "init_idx": init_idx,
                                "init_file": init_file if init_idx is not None else None,
                                "video": video_rel})
                print(f"[{ti + 1}/{len(tasks)}] {task} ep {ep + 1}/{args.episodes} "
                      f"seed={seed} init={init_idx if init_idx is not None else '-'} "
                      f"success={int(success)} steps={steps} "
                      f"reward={reward_sum:.3f}", flush=True)
        finally:
            env.close()

        rate = n_succ / args.episodes
        per_task.append({
            "task": task, "task_text": task_text,
            "episodes": args.episodes, "successes": n_succ,
            "success_rate": rate, "mean_steps": sum_steps / args.episodes,
            "init_file": init_file, "init_count": len(inits),
            "episodes_detail": details,
        })
        tot_eps += args.episodes
        tot_succ += n_succ
        tot_steps += sum_steps
        print(f"[task {ti + 1}/{len(tasks)}] {task}: {n_succ}/{args.episodes} = {rate:.3f}；"
              f"mean_steps={sum_steps / args.episodes:.1f}", flush=True)

    elapsed = time.time() - t0
    used_inits = any(t["init_count"] > 0 for t in per_task)
    result = {
        "protocol": "VLA 风格：图像(agentview+wrist)+state 文本 -> 7 题联合动作"
                    "（6 轴 × n_bins + 夹爪 3 选项）-> env.step -> LIBERO check_success()",
        "decoding": "greedy（每题有效选项上 argmax；不采样、不除温度）",
        "held_out": "LIBERO-Pro bddl/init 文件 = 测试集（零样本，训练从未见过）",
        "unverified": "eval_vla 整体未在训练机端到端验证过（首次上机先小规模对表）；"
                      "init 加载路径（set_init_state 调用序列）2026-10-11 已在 3090 实测通过",
        "rl_ckpt": str(Path(args.rl_ckpt).resolve()),
        "model_mode": mode, "base_checkpoint": base_used,
        "scheme_artifact": args.scheme,
        "episodes_per_task": args.episodes,
        "seed_formula": "base_seed + task_idx*1000 + init_offset + ep_idx",
        "base_seed": args.seed, "init_offset": args.init_offset,
        "max_steps": args.max_steps, "camera_size": args.camera_size,
        "bddl_dir": str(args.bddl_dir or BDDL_FILES_DIR),
        "init_dir": str(args.init_dir) if args.init_dir else None,
        "init_protocol": ("LIBERO-Pro：每集从该任务的 init[init_offset + ep] 起"
                          "（逐集见 episodes_detail 的 init_idx/init_file）"
                          if used_inits else
                          "seed-only（不是 LIBERO-Pro 口径；每集只换种子）"),
        "started_at": started, "elapsed_sec": round(elapsed, 1),
        "overall": {
            "tasks": len(per_task), "episodes": tot_eps, "successes": tot_succ,
            "success_rate": (tot_succ / tot_eps) if tot_eps else 0.0,
            "mean_steps": (tot_steps / tot_eps) if tot_eps else 0.0,
        },
        "tasks": per_task,
    }
    json_path = out_dir / "eval_results.json"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                         encoding="utf-8")

    print(f"\n[done] overall: {tot_succ}/{tot_eps} = "
          f"{result['overall']['success_rate']:.3f}；mean_steps="
          f"{result['overall']['mean_steps']:.1f}；用时 {elapsed / 60:.1f} min", flush=True)
    for t in per_task:
        print(f"  {t['task']}: {t['successes']}/{t['episodes']} = {t['success_rate']:.3f} "
              f"(mean_steps {t['mean_steps']:.1f})", flush=True)
    print(f"[done] 结果 {json_path}；视频 {out_dir / 'videos'}", flush=True)


if __name__ == "__main__":
    main()
