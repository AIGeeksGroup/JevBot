"""
把 LIBERO 示范数据转成"≤255 选项的选择题"（JSONL）。

这是整条链路的入口：训练（jev_train.py）和探针（M1）都吃它的输出。

────────────────────────────────────────────────────────────────────────
⚠️ 最重要的一条规则：state 里【不许有几何泄漏】
────────────────────────────────────────────────────────────────────────

社区里所有 Jev 机器人项目（比如 YuanKJing/Jev-as-Policy）的捷径都是：
把几何关系用代码算好，压成布尔值喂给模型
    "夹爪是否和杯子水平对齐": false
    "方块是否被两根手指夹住": true

那样 Jev 其实只是在一堆算好的事实里查表，**它没在做视觉判断**。

本项目的卖点恰恰是"训练它自己从图像判断"。所以：

    state 允许：任务文本、本体感受（末端位姿、夹爪开度）、上一步命令、步数/进度
    state 禁止：任何【针对目标】的相对向量、任何对齐/接触的布尔值

生成器里有个 `--audit-leak` 开关，会把生成出来的 state 逐字段扫一遍，
看有没有可疑的布尔值/相对量。

────────────────────────────────────────────────────────────────────────
输出格式（一行 = 一道题），和 jev_train.py / runtime 完全对齐：

    {"state": {...},
     "question": {"type":"choice","instructions":"...","criteria":{"k1":"描述","k2":"..."}},
     "answer": "k2",
     "images": ["/abs/path/to.png"],          # 可选
     "soft": {"k3": 0.15},                    # 可选，格边界软标签
     "meta": {"suite":..., "task":..., "ep":..., "step":..., "axis":"dx"}}

用法：
    python make_questions.py --data ./data/libero --out ./q.jsonl --suites libero_spatial
    python make_questions.py --data ./data/libero --out ./q.jsonl --images agentview --split train
    python make_questions.py --data ./data/libero --out ./q.jsonl --audit-leak
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from contextlib import ExitStack

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from schemes import DEG_PER_UNIT, GRIP_DIM, MM_PER_UNIT, POS_DIM, PerAxisScheme  # noqa: E402

AXIS_NAMES = ["x", "y", "z", "rx", "ry", "rz"]
AXIS_KIND = ["平移", "平移", "平移", "旋转", "旋转", "旋转"]

# 各轴的物理换算（动作值 -> 物理单位）
def axis_unit(d):
    return "毫米" if d < 3 else "度"


def canon_task_name(stem: str) -> str:
    """pick_up_the_black_bowl_...  ->  pick up the black bowl ..."""
    return stem.replace("_demo", "").replace("_", " ").strip()


# ==========================================================================
# 读数据
# ==========================================================================

def list_episodes(data_dir: Path, suites):
    """返回 [(suite, task, ep_idx, h5path, key), ...]"""
    out = []
    for suite_dir in sorted(data_dir.iterdir()):
        if not suite_dir.is_dir() or suite_dir.name.startswith("."):
            continue
        if suites and suite_dir.name not in suites:
            continue
        for f in sorted(suite_dir.glob("*_demo.hdf5")):
            import h5py
            with h5py.File(f, "r") as h:
                keys = sorted(h["data"].keys(), key=lambda k: int(k.split("_")[-1]))
            for k in keys:
                out.append((suite_dir.name, f.stem, int(k.split("_")[-1]), f, k))
    return out


def read_episode(path: Path, key: str, want_images: bool):
    """返回 dict：actions[T,7], ee_pos[T,3], ee_ori[T,3], grip[T,2], 可选 rgb"""
    import h5py
    with h5py.File(path, "r") as h:
        g = h["data"][key]
        d = {
            "actions": np.asarray(g["actions"][:], np.float32),
            "ee_pos": np.asarray(g["obs"]["ee_pos"][:], np.float32),
            "ee_ori": np.asarray(g["obs"]["ee_ori"][:], np.float32),
            "grip": np.asarray(g["obs"]["gripper_states"][:], np.float32),
        }
        if want_images in ("agentview", "both"):
            d["agentview"] = np.asarray(g["obs"]["agentview_rgb"][:], np.uint8)
        if want_images in ("wrist", "both"):
            d["eye_in_hand"] = np.asarray(g["obs"]["eye_in_hand_rgb"][:], np.uint8)
    return d


# ==========================================================================
# 构造 state（严格不含几何泄漏）
# ==========================================================================

def build_state(task: str, step: int, n_steps: int, ep: dict, last_action) -> dict:
    """只放本体感受 + 任务 + 进度。

    明确不放的东西（放进去 = 项目卖点归零）：
      - 任何物体位置 / 目标位置
      - 任何"是否对齐""是否接触""是否夹住"的布尔值
      - 任何目标相对向量（goal - eef 之类）
    """
    ei = min(step, len(ep["ee_pos"]) - 1)
    s = {
        "task": task,
        "step": int(step),
        "t_norm": round(step / max(n_steps - 1, 1), 3),
        "eef_pos_m": [round(float(v), 4) for v in ep["ee_pos"][ei]],
        "eef_rotvec": [round(float(v), 4) for v in ep["ee_ori"][ei]],
        "gripper_open_m": round(float(ep["grip"][ei][0]), 4),
    }
    if last_action is not None:
        s["last_cmd"] = [round(float(v), 3) for v in last_action]
    return s


# ==========================================================================
# 出题
# ==========================================================================

def bin_key(i: int, n: int) -> str:
    return f"b{i:03d}"


def describe_bin(d: int, lo, hi) -> str:
    """把格子边界写成人类可读的描述。"""
    unit = axis_unit(d)
    if lo == hi:
        return "0（保持不动）"
    return f"{lo:+.2f} ~ {hi:+.2f}（{unit}）"


def make_axis_question(scheme: PerAxisScheme, d: int) -> dict:
    reps = scheme._reps[d]                      # [n_bins] 每格代表值
    n = len(reps)
    edges = []
    for i in range(n):
        lo = reps[i - 1] if i > 0 else reps[0] - (reps[1] - reps[0] if n > 1 else 1)
        hi = reps[i + 1] if i < n - 1 else reps[-1] + (reps[-1] - reps[-2] if n > 1 else 1)
        edges.append(((lo + reps[i]) / 2, (reps[i] + hi) / 2))

    scale = MM_PER_UNIT if d < 3 else DEG_PER_UNIT
    H = scheme.horizon
    kind = AXIS_KIND[d]
    unit = axis_unit(d)
    instr = (
        f"未来 {H} 步末端沿基座系 {AXIS_NAMES[d]} 轴的累积{kind}（{unit}）。"
        f"选最接近的格；不动选 stop。"
    )
    crit = {}
    for i in range(n):
        lo, hi = edges[i]
        txt = describe_bin(d, round(lo * scale, 1), round(hi * scale, 1))
        if abs(reps[i]) < 1e-9:
            # "停"格要显示它【实际的区间】，只是额外标注这是停。
            # （早期版本直接写成 "0（保持不动）"，结果描述里看着有个洞：
            #   b015 到 -4.00 就没了，b017 从 +1.10 才开始。）
            txt = f"{lo*scale:+.2f} ~ {hi*scale:+.2f}（0 = 保持不动）"
        crit[bin_key(i, n)] = txt
    return {"type": "choice", "instructions": instr, "criteria": crit}


GRIP_CRIT = {"open": "张开", "close": "闭合", "hold": "保持"}


def make_grip_question(H: int) -> dict:
    return {"type": "choice",
            "instructions": f"未来 {H} 步夹爪该做什么？",
            "criteria": dict(GRIP_CRIT)}


def nearest_bin(reps: np.ndarray, x: float):
    """返回 (下标, 到主格中心的距离, 到最近邻格中心的距离)。"""
    dist = np.abs(reps - x)
    i = int(dist.argmin())
    if len(reps) == 1:
        return i, float(dist[i]), float("inf")
    cand = [j for j in (i - 1, i + 1) if 0 <= j < len(reps)]
    dn = float(min(dist[j] for j in cand))
    return i, float(dist[i]), dn


def soft_weight(d1: float, d2: float, w_max: float, t_lo: float = 0.25) -> float:
    """贴边界的样本给软标签。

    t = d1 / (d1 + d2) ∈ [0, 0.5]；0 = 正中，0.5 = 正好在两格中点。
    t <= t_lo -> 纯硬标签；t -> 0.5 -> 权重 -> w_max。
    """
    if not np.isfinite(d2) or (d1 + d2) <= 0:
        return 0.0
    t = d1 / (d1 + d2)
    w = w_max * min(max((t - t_lo) / (0.5 - t_lo), 0.0), 1.0)
    return float(w)


# ==========================================================================
# 图像增广（LIBERO 风格的轻量增广，纯 numpy，无 torch/torchvision）
# ==========================================================================

def _aug_seed(*parts: int | str, bits: int = 32) -> int:
    """稳定种子：md5(parts) -> 32bit。

    不依赖内置 hash()（其字符串哈希跨进程随机化），所以重跑/换机器结果一致。
    """
    import hashlib
    s = "|".join(str(p) for p in parts).encode("utf-8")
    return int(hashlib.md5(s).hexdigest(), 16) & ((1 << bits) - 1)


def _translate(img: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """把 HxWx3 图像平移 (dy, dx) 像素，空出来的边界用边缘像素补齐（mode=edge）。"""
    H, W = img.shape[:2]
    top = max(0, dy)
    bottom = max(0, -dy)
    left = max(0, dx)
    right = max(0, -dx)
    padded = np.pad(img, ((top, bottom), (left, right), (0, 0)), mode="edge")
    y0 = top - dy
    x0 = left - dx
    return padded[y0:y0 + H, x0:x0 + W]


def augment_image(arr: np.ndarray, rng) -> np.ndarray:
    """颜色抖动（亮度/对比度/饱和度，小因子）+ 少量随机平移。返回新的 uint8 数组。

    arr 只读不改；所有随机数取自传入的 rng，保证按种子可复现。
    """
    img = arr.astype(np.float32)

    brightness = float(rng.uniform(0.85, 1.15))
    contrast = float(rng.uniform(0.85, 1.15))
    saturation = float(rng.uniform(0.85, 1.15))

    # 亮度 -> 对比度 -> 饱和度（跟 torchvision 的顺序一致，只是因子更小）
    img = img * brightness
    mean = img.mean(axis=(0, 1), keepdims=True)
    img = (img - mean) * contrast + mean
    gray = img.mean(axis=2, keepdims=True)
    img = gray + (img - gray) * saturation
    img = np.clip(img, 0.0, 255.0)

    dy = int(rng.randint(-4, 5))   # -4 .. +4 像素
    dx = int(rng.randint(-4, 5))
    img = _translate(img, dy, dx)

    return img.astype(np.uint8)


def augment_copies(img_dir, suite, task_stem, ep_idx, t0, axis_key, frame_arrays, n_copies):
    """为一条题 (ep, t0, axis_key) 生成 n_copies 份增广图像。

    每份 = 每个相机一帧；文件名带 `_{axis_key}_aug{copy:02d}` 后缀，绝不覆盖干净图。
    种子 = (ep_idx, t0, axis_key, cam, copy) —— 与题、相机、份数一一对应，重跑结果一致。
    返回 [(copy, [abs_path, ...]), ...]，路径顺序和干净 `imgs` 一致（agentview 在前）。
    """
    import imageio.v2 as imageio
    out = []
    for copy in range(1, n_copies + 1):
        paths = []
        for cam, arr in frame_arrays.items():
            rng = np.random.RandomState(_aug_seed(ep_idx, t0, axis_key, cam, copy))
            aug = augment_image(arr, rng)
            p = img_dir / f"{suite}_{task_stem}_e{ep_idx:02d}_t{t0:04d}_{cam}_{axis_key}_aug{copy:02d}.png"
            if not p.exists():
                imageio.imwrite(p, aug)
            paths.append(str(p.resolve()))
        out.append((copy, paths))
    return out


def emit_rows(fo, row, aug):
    """写干净行 + （可选）增广行。返回写出的行数。

    aug 为 None（不增广）时行为与老版本完全一致：只写一行干净行。
    """
    fo.write(json.dumps(row, ensure_ascii=False) + "\n")
    n = 1
    if aug:
        for copy, paths in aug:
            r = dict(row)
            r["images"] = paths
            r["meta"] = {**row.get("meta", {}), "aug": copy}
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


# ==========================================================================
# 主流程
# ==========================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./data/libero")
    ap.add_argument("--out", default="./questions.jsonl")
    ap.add_argument("--out-val", default=None,
                    help="验证集输出文件；仅 --split all 时生效（train 行 -> --out，val 行 -> --out-val）")
    ap.add_argument("--suites", nargs="*", default=None)
    ap.add_argument("--horizon", type=int, default=8, help="一次决策管几步")
    ap.add_argument("--n-bins", type=int, default=33, help="每轴格数（16 负 + 停 + 16 正）")
    ap.add_argument("--images", choices=["none", "agentview", "wrist", "both"], default="none")
    ap.add_argument("--image-dir", default="./images", help="图片导出目录")
    ap.add_argument("--max-per-task", type=int, default=0, help="每个任务最多取几个 episode（0=全部）")
    ap.add_argument("--soft-max", type=float, default=0.0, help="软标签最大权重（0=不出软标签）")
    ap.add_argument("--split", choices=["all", "train", "val"], default="all")
    ap.add_argument("--val-frac", type=float, default=0.2, help="val 占每个任务的比例")
    ap.add_argument("--audit-leak", action="store_true", help="扫描 state 里有没有几何泄漏")
    ap.add_argument("--limit", type=int, default=0, help="最多输出多少行（0=不限）")
    ap.add_argument("--augment", action="store_true",
                    help="对训练集图像做 LIBERO 风格轻量增广（颜色抖动+少量平移），val 保持干净")
    ap.add_argument("--augment-copies", type=int, default=1,
                    help="每个原始帧额外导出几份增广（仅训练集，需 --augment）")
    args = ap.parse_args()

    data_dir = Path(args.data)
    if not data_dir.is_dir():
        print(f"!! 数据目录不存在：{data_dir}")
        return

    eps = list_episodes(data_dir, args.suites)
    if not eps:
        print(f"!! 没找到 *_demo.hdf5。先跑 download_data.py")
        return
    print(f"找到 {len(eps)} 个 episode")

    if args.max_per_task:
        by_task = {}
        kept = []
        for e in eps:
            k = (e[0], e[1])
            by_task.setdefault(k, 0)
            if by_task[k] < args.max_per_task:
                by_task[k] += 1
                kept.append(e)
        eps = kept
        print(f"限流后 {len(eps)} 个 episode")

    # ---- 用训练折拟合格子边界（绝不能用全部数据拟合，那是泄漏）----
    n_neg = n_pos = (args.n_bins - 1) // 2
    scheme = PerAxisScheme("quantile", n_neg, n_pos, horizon=args.horizon, use_stop=True)
    print(f"格子方案：{scheme.name}（{scheme.n_bins} 格/轴，H={scheme.horizon}）")

    fit_eps = [e for e in eps if e[2] % 5 != 0]                 # 训练折 = 非 val（ep_idx % 5 != 0），与 --split all 的切分一致
    fit_chunks = []
    fit_Ts = []                                                  # 各训练 demo 的总控制步数 T，用于算 t_norm 分母
    for (suite, task, idx, path, key) in fit_eps[:400]:          # 采样，够用
        d = read_episode(path, key, "none")
        T = len(d["actions"])
        n = T // scheme.horizon
        if n:
            fit_chunks.append(d["actions"][: n * scheme.horizon].reshape(n, scheme.horizon, 7))
            fit_Ts.append(T)
    if not fit_chunks:
        print("!! 没有足够的 chunk 来拟合格子")
        return
    scheme.fit(np.concatenate(fit_chunks, 0))
    print(f"已在 {len(fit_chunks)} 段上拟合格子边界")

    # 保存 scheme 工件（bins 代表值 + horizon + t_norm 分母），RL 侧 env_libero 加载用，两边格子定义一致。
    # t_norm 分母 = 训练 demo 的中位数 (T-1)：BC 的 t_norm = t0/(T-1) 是逐 episode 归一的，
    # 评测事先不知道 episode 长度，用它让两边 t_norm 落在同一量程（否则差约 10 倍）。
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rl"))
    from env_libero import save_scheme_artifact
    t_denom = float(np.median(fit_Ts) - 1) if fit_Ts else None
    save_scheme_artifact(scheme, str(Path(args.out).with_suffix(".scheme.json")),
                         t_norm_denom=t_denom)
    if t_denom is not None:
        print(f"t_norm 分母（训练 demo 中位数 T-1）= {t_denom:.0f}")
    print(f"scheme 工件已保存：{Path(args.out).with_suffix('.scheme.json')}")

    # ---- 出题 ----
    img_dir = Path(args.image_dir)
    if args.images != "none":
        img_dir.mkdir(parents=True, exist_ok=True)
    if args.augment and args.images == "none":
        print("!! --augment 需要 --images（agentview/wrist/both），当前 --images none，增广不生效")

    n_rows = 0
    n_skipped = 0
    n_train_rows = 0
    n_val_rows = 0
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_val_path = Path(args.out_val) if args.out_val else None
    write_separate = args.split == "all" and out_val_path is not None
    if write_separate:
        out_val_path.parent.mkdir(parents=True, exist_ok=True)
    elif args.split == "all":
        print("!! 未提供 --out-val：train/val 将都写进 --out，不会生成单独的验证集文件")
    leak_flags = []

    with ExitStack() as stack:
        fo = stack.enter_context(open(out_path, "w", encoding="utf-8"))
        fo_val = stack.enter_context(open(out_val_path, "w", encoding="utf-8")) if write_separate else None
        for ei, (suite, task_stem, ep_idx, path, key) in enumerate(eps):
            # 按 episode 切 train/val
            is_val = (ep_idx % 5 == 0) if args.split == "all" else (args.split == "val")
            if args.split != "all":
                # 每个任务内部按比例切
                n_val = max(1, int(round(50 * args.val_frac)))
                is_val = ep_idx < n_val
                if args.split == "train" and is_val:
                    continue
                if args.split == "val" and not is_val:
                    continue

            out_fo = fo_val if (write_separate and is_val) else fo

            ep = read_episode(path, key, args.images)
            actions = ep["actions"]
            T = len(actions)
            H = scheme.horizon
            n_chunks = T // H
            if n_chunks == 0:
                continue
            task_text = canon_task_name(task_stem)

            for ci in range(n_chunks):
                t0 = ci * H
                chunk = actions[t0:t0 + H]                       # [H,7]
                last = actions[t0 - 1] if t0 > 0 else None

                # 未来 H 步的累积位移
                target = chunk[:, :POS_DIM].sum(axis=0)          # [6]

                imgs = []
                frame_arrays = {}          # cam -> 原始帧（增广用；val 只用干净图，不增广）
                if args.images != "none":
                    for cam in (["agentview"] if args.images == "agentview" else
                                ["eye_in_hand"] if args.images == "wrist" else
                                ["agentview", "eye_in_hand"]):
                        arr = ep[cam][min(t0, len(ep[cam]) - 1)]
                        frame_arrays[cam] = arr
                        p = img_dir / f"{suite}_{task_stem}_e{ep_idx:02d}_t{t0:04d}_{cam}.png"
                        if not p.exists():
                            import imageio.v2 as imageio
                            imageio.imwrite(p, arr)
                        imgs.append(str(p.resolve()))

                def aug_for(axis_key):
                    """该题（axis_key）的增广份列表；不开增广 / 无图 / val 时返回 None。"""
                    if not (args.augment and frame_arrays and not is_val):
                        return None
                    return augment_copies(img_dir, suite, task_stem, ep_idx, t0,
                                          axis_key, frame_arrays, args.augment_copies)

                # 6 道轴题
                for d in range(POS_DIM):
                    reps = scheme._reps[d]
                    i, d1, d2 = nearest_bin(reps, float(target[d]))
                    q = make_axis_question(scheme, d)
                    row = {
                        "state": build_state(task_text, t0, T, ep, last),
                        "question": q,
                        "answer": bin_key(i, len(reps)),
                        "meta": {"suite": suite, "task": task_stem, "ep": ep_idx,
                                 "step": int(t0), "axis": AXIS_NAMES[d], "split": "val" if is_val else "train"},
                    }
                    if imgs:
                        row["images"] = imgs
                    if args.soft_max > 0:
                        w = soft_weight(d1, d2, args.soft_max)
                        if w > 0:
                            # 邻居是往界更大还是更小的一侧
                            j = i + 1 if (i + 1 < len(reps) and np.abs(reps[i + 1] - target[d]) <
                                          (np.abs(reps[i - 1] - target[d]) if i > 0 else np.inf)) else i - 1
                            if 0 <= j < len(reps):
                                row["soft"] = {bin_key(j, len(reps)): round(w, 4)}
                    written = emit_rows(out_fo, row, aug_for(AXIS_NAMES[d]))
                    n_rows += written
                    if is_val:
                        n_val_rows += written
                    else:
                        n_train_rows += written

                # 1 道夹爪题
                g = chunk[:, GRIP_DIM]
                # 整块恒定：取多数
                gm = float(np.sign(g.mean())) or 1.0
                gkey = "close" if gm > 0 else "open"
                row = {
                    "state": build_state(task_text, t0, T, ep, last),
                    "question": make_grip_question(H),
                    "answer": gkey,
                    "meta": {"suite": suite, "task": task_stem, "ep": ep_idx,
                             "step": int(t0), "axis": "grip", "split": "val" if is_val else "train"},
                }
                if imgs:
                    row["images"] = imgs
                written = emit_rows(out_fo, row, aug_for("grip"))
                n_rows += written
                if is_val:
                    n_val_rows += written
                else:
                    n_train_rows += written

                if args.audit_leak:
                    leak_flags.extend(audit_state(build_state(task_text, t0, T, ep, last)))

                if args.limit and n_rows >= args.limit:
                    break
            if args.limit and n_rows >= args.limit:
                break

    if write_separate:
        print(f"\n写出 {n_rows} 行：训练 {n_train_rows} 行 -> {out_path}；验证 {n_val_rows} 行 -> {out_val_path}")
    else:
        print(f"\n写出 {n_rows} 行 -> {out_path}")
    print(f"（每题一行：每个决策 {POS_DIM + 1} 题）")
    if args.augment and args.images != "none":
        print(f"（已开启 --augment：训练集每题额外 {args.augment_copies} 份增广，val 保持干净）")
    if args.audit_leak:
        uniq = sorted(set(leak_flags))
        print("\n=== 几何泄漏扫描 ===")
        if not uniq:
            print("  干净：state 里没有布尔值，也没有目标相对量")
        else:
            print("  !! 可疑字段：")
            for u in uniq:
                print("   ", u)


def audit_state(state: dict) -> list[str]:
    """扫 state 有没有几何泄漏的痕迹。"""
    flags = []
    for k, v in state.items():
        if isinstance(v, bool):
            flags.append(f"{k} 是布尔值（疑似对齐/接触判断）")
        if any(s in k.lower() for s in ("goal", "target", "delta", "rel", "error", "align", "contact", "held")):
            flags.append(f"{k} 字段名可疑")
    return flags


if __name__ == "__main__":
    main()
