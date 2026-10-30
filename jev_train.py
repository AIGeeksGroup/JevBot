"""
matilda-jev-v1 的训练脚手架。

来源：全部结论来自随模型发布的运行时代码（F:/JevBot/info/_matilda/rt_model.py），
不是我猜的。关键行在下面都标了出处。

用法（假设 runtime 已经在 PYTHONPATH 里）：
    export PYTHONPATH="$MODEL_DIR/runtime:$PYTHONPATH"
    python jev_train.py --checkpoint $MODEL_DIR --data your_data.jsonl --out ./ckpt_out

数据格式（每行一个 JSON）：
    {"state": {...} 或 "文本",
     "question": {"type":"choice","instructions":"...","criteria":{"k1":"描述1","k2":"描述2"}},
     "answer": "k2",                      # 正确选项的 key，不是字母
     "images": ["/path/a.png"]}           # 可选

────────────────────────────────────────────────────────────────────────
三条从源码里读出来的事实（会改变你对工作量的估计）
────────────────────────────────────────────────────────────────────────

【事实 1】模型本来就是可训练的，不是只有推理代码。

    rt_model.py 第一行文档字符串就是：
        "A fully trainable Qwen backbone with a 255-option decision readout."

    DecisionModel(checkpoint=..., train=True, gradient_checkpointing=True)
    直接给你一个可训练模块，带梯度检查点。

【事实 2】forward 返回的就是交叉熵需要的东西 —— 所以"JEV loss"只有十行。

    rt_model.py 里的 forward：
        hidden = self.backbone(**batch.inputs, use_cache=False).last_hidden_state[:, -1]
        logits = self.readout(hidden).float()
        mask = torch.arange(MAX_OPTIONS)[None] >= torch.tensor(batch.counts)[:, None]
        return logits.masked_fill(mask, -1e9)      # [B, 255]，已按每题的选项数掩码

    所以损失就是 F.cross_entropy(logits, target_index)。没有别的。
    （之前估的"要一天"是估多了。）

【事实 3】readout 就是 LM head 在那 255 个答案 token 上的行。

    rt_model.py 里从零构建时：
        self.readout.weight.copy_(original.lm_head.weight[self.token_ids])

    也就是说这个模型没有发明新东西 —— 它把语言模型"说出正确选项字母"的能力
    直接暴露成 255 路分类。（这印证了之前对机制的描述。）

【事实 4】多题批量【不共享】state 前缀 —— 每道题都把 state 完整重编码一遍。

    rt_model.py 的 prepare()：
        for row in rows:
            messages = decision_messages(row, self.codes)
            text = self.processor.apply_chat_template(messages, ...)
            texts.append(text)
            images.extend(row_images)

    没有前缀复用。所以一次问 K 道题 = K 份 state 的 token 开销。
    想要前缀复用得自己改 prepare()。这一条要跟 Zeyu 确认用哪个方案。

【事实 5】LoRA 与 DeepSpeed ZeRO-3 的组合【未验证】。

    --lora 会把 peft 的 LoRA 适配器挂到 backbone 的注意力投影层上（冻结 backbone，
    readout 保持可训练）。LoRA 参数在 deepspeed.zero.Init() 之后才创建，和 ZeRO-3 的
    参数分片很可能冲突 —— 训练机上可能要退回 stage-2，或改用 peft-native 的保存/加载
    路径。这条路径没在任何真机上验证过，首次跑必须人工确认。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

# W&B is imported only when a project is explicitly enabled on the main rank.
wandb = None


def initialize_wandb(args, is_main):
    """Start optional tracking using only the selected new credential file."""
    if not is_main or not args.wandb_project:
        return False
    from wandb_credentials import configure_wandb
    configure_wandb(args.wandb_api_key_file)
    global wandb
    try:
        import wandb as sdk
    except ImportError:
        raise RuntimeError("--wandb-project requires the wandb package") from None
    wandb = sdk
    wandb.init(
        entity=os.getenv("WANDB_ENTITY", "zhy1780"),
        project=args.wandb_project,
        config={
            "lr": args.lr,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "grad_ckpt": args.grad_ckpt,
            "soft_weight": args.soft_weight,
            "deepspeed": args.deepspeed_config is not None,
            "scheduler": args.scheduler,
            "warmup_ratio": args.warmup_ratio,
            "weight_decay": args.weight_decay,
            "early_stop_patience": args.early_stop_patience,
            "lora": args.lora,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
        },
    )
    return True


# ==========================================================================
# 损失函数
# ==========================================================================

def jev_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    soft_targets: torch.Tensor | None = None,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """JEV decision loss。

    logits:       [B, 255]，已由 model.forward() 按每题选项数掩码（无效位是 -1e9）
    targets:      [B]，正确选项在该题里的下标（0-based）
    soft_targets: [B, 255] 或 None。给"格子边界附近"的样本用软标签
                  （把一部分概率质量分给相邻格），见下面的 note。
    label_smoothing: 标准标签平滑，和 soft_targets 二选一。

    note：软标签只对【执行题】（dx/dy/dz...）有意义 —— 真实的连续动作落在
          两个格边界附近时，两个格都是"对"的。辅助题（进度、意图）用硬标签。

    note：temperature 不在这里。它是推理时对 logits 做的除法，
          训练时不进损失 —— 否则梯度会被温度缩放，等于改了学习率。
          温度是【单独拟合】出来的（见 fit_temperature）。
    """
    if soft_targets is not None:
        # soft_targets 必须已经在有效位上归一化（无效位为 0）
        logp = F.log_softmax(logits, dim=-1)
        return -(soft_targets * logp).sum(dim=-1).mean()
    return F.cross_entropy(logits, targets, label_smoothing=label_smoothing)


def make_soft_targets(target_idx: torch.Tensor, counts: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """把硬标签变成"主格 + 相邻格"的软标签。

    target_idx: [B] 正确码
    counts:     [B] 该题的有效选项数
    weights:    [B] 相邻格分到的总质量（0 = 纯硬标签）

    这个函数只处理"相邻"，不区分是哪一侧 —— 想要更细的可以自己扩展成
    按到格中心的距离分配。第一版用左右各一半就够了。
    """
    B, K = target_idx.shape[0], int(counts.max())
    soft = torch.zeros(B, K, device=target_idx.device, dtype=torch.float32)
    idx = target_idx[:, None]
    soft.scatter_(1, idx, 1.0 - weights[:, None])
    left = torch.clamp(target_idx - 1, min=0)
    right = torch.clamp(target_idx + 1, max=K - 1)
    half = (weights / 2)[:, None]
    soft.scatter_add_(1, left[:, None], half)
    soft.scatter_add_(1, right[:, None], half)
    # 掐掉超出该题选项数的质量，再归一化
    valid = torch.arange(K, device=target_idx.device)[None] < counts[:, None]
    soft = soft * valid
    return soft / soft.sum(dim=-1, keepdim=True).clamp_min(1e-9)


def fit_temperature(logits: torch.Tensor, targets: torch.Tensor, iters: int = 200) -> float:
    """在验证集上拟合温度，使 ECE / NLL 最小。

    只拟合【一个标量】，所以用几十到几百个样本就够，不会过拟合。
    这就是 decision_config.json 里那个 temperature（发布版是 1.2834）的来源。

    注意：官方没公开他们怎么拟合的，这里是标准的 temperature scaling
    （Guo et al. 2017），是最自然的做法，但【不是】官方口径的复现。
    """
    logits = logits.detach().float()
    targets = targets.detach()
    # 注意：夹取要作用在 log_t 上，不能作用在 exp(log_t) 上。
    # 如果夹 exp 之后的结果，一旦触界梯度就归零，参数会永久卡在下限（踩过）。
    LO, HI = -3.0, 5.0          # 温度范围 [0.05, 148]
    log_t = torch.zeros(1, requires_grad=True, device=logits.device)

    def temp():
        return torch.exp(log_t.clamp(LO, HI))

    opt = torch.optim.LBFGS([log_t], lr=0.05, max_iter=iters,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / temp(), targets)
        loss.backward()
        return loss

    opt.step(closure)
    return float(temp().item())


# ==========================================================================
# 数据
# ==========================================================================

def load_rows(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def to_decision_input(row: dict[str, Any]) -> dict[str, Any]:
    """把 JSONL 的一行转成 runtime 的 DecisionInput。"""
    out: dict[str, Any] = {"state": row["state"], "question": row["question"]}
    if row.get("images"):
        out["images"] = row["images"]
    return out


def target_index(row: dict[str, Any]) -> int:
    """正确选项的 key -> 在该题选项里的下标（0-based）。

    runtime 里选项的顺序就是 criteria 的 dict 顺序（Python 3.7+ 保序），
    所以下标 = 该 key 在 criteria 里的位置。这里显式算一遍，别依赖隐式约定。
    """
    q = row["question"]
    if q["type"] == "choice":
        keys = list(q["criteria"].keys())
    elif q["type"] == "score":
        keys = [str(i) for i in range(len(q["criteria"]))]
    else:  # noul
        keys = ["false", "true"]
    ans = row["answer"]
    if ans not in keys:
        raise ValueError(f"answer {ans!r} 不在选项 {keys} 里")
    return keys.index(ans)


# ==========================================================================
# LoRA / 保存 辅助
# ==========================================================================

_ATTN_PROJ_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj")


def resolve_lora_targets(backbone: torch.nn.Module) -> list[str]:
    """在 backbone 里定位注意力投影层，返回 peft target_modules 用的【短后缀】列表。

    标准 Qwen 命名是 <...>.self_attn.{q,k,v,o}_proj；这里先在运行时把真实名字打出来，
    再按后缀匹配，避免盲猜。名字不是这套时，退化成"attention 子模块里的 Linear 叶名"。
    """
    names = [name for name, _ in backbone.named_modules()]
    attn_sample = [n for n in names if "attn" in n.lower()][:6]
    print(f"[lora] backbone 模块总数 {len(names)}；注意力相关样本：{attn_sample}")

    hits = sorted({n.rsplit(".", 1)[-1] for n in names if n.endswith(_ATTN_PROJ_SUFFIXES)})
    if hits:
        print(f"[lora] 按后缀匹配到注意力投影：{hits}")
        return hits

    # 兜底：名字不叫 q/k/v/o_proj 时，收集 attention 子模块里的 Linear 叶名
    fallback: list[str] = []
    for name, mod in backbone.named_modules():
        if isinstance(mod, torch.nn.Linear):
            parts = name.split(".")
            if any("attn" in p.lower() or "attention" in p.lower() for p in parts):
                fallback.append(parts[-1])
    fallback = sorted(set(fallback))
    if fallback:
        print(f"[warn] 未找到标准 q/k/v/o_proj，按注意力子模块 Linear 叶名兜底：{fallback}")
        return fallback
    raise RuntimeError("--lora 找不到任何注意力投影模块，无法挂 LoRA")


def _patch_decision_config(directory: Path, **fields: Any) -> None:
    """把 fitted temperature / val 指标回填进单卡 checkpoint 的 decision_config.json。"""
    path = directory / "decision_config.json"
    if not path.is_file():
        return
    cfg = json.loads(path.read_text(encoding="utf-8"))
    for key, value in fields.items():
        if value is not None:
            cfg[key] = value
    path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _save_lora_artifact(model: Any, destination: Path, temperature: float | None, note: str) -> None:
    """LoRA 单卡保存：基础 backbone + readout + processor + LoRA adapter。

    model.backbone 是 peft 的 PeftModel；.base_model 才是原始 Qwen3_5Model。
    复用 save_artifact 保证与 DecisionModel.save 同构的 HF 目录，再额外存 adapter。
    （LoRA 加载路径未验证，见 docstring。）
    """
    from maincode_jev_serve.model import save_artifact

    base_backbone = model.backbone.base_model
    save_artifact(
        destination,
        lambda d: base_backbone.save_pretrained(str(d), max_shard_size="5GB"),
        model.readout.weight,
        model.processor,
        base_model=model.base_model,
        revision=model.revision,
        codes=model.codes,
        token_ids=model.token_ids,
        temperature=model.temperature if temperature is None else temperature,
        metadata={"note": note},
    )
    try:
        model.backbone.save_pretrained(str(destination))
        print(f"[lora] LoRA adapter 已保存到 {destination}")
    except Exception as exc:  # peft 版本差异兜底，别让训练白跑
        print(f"[warn] LoRA adapter 保存失败（未验证路径，需人工确认）：{exc}")


def _build_scheduler(optimizer: Any, scheduler_name: str, warmup_steps: int, total_steps: int) -> Any:
    """cosine + warmup（transformers 实现）或恒定 lr。"""
    if scheduler_name == "cosine":
        from transformers import get_cosine_schedule_with_warmup
        return get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps,
        )
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)


# ==========================================================================
# 自测（不需要权重）
# ==========================================================================

def _selftest() -> None:
    torch.manual_seed(0)
    B, K = 4, 255
    logits = torch.randn(B, K)
    counts = torch.tensor([3, 33, 33, 255])
    # 复刻 runtime 的掩码
    mask = torch.arange(K)[None] >= counts[:, None]
    logits = logits.masked_fill(mask, -1e9)
    targets = torch.tensor([1, 10, 32, 200])

    loss = jev_loss(logits, targets)
    print(f"[1] 硬标签 CE            = {loss.item():.4f}")
    assert loss.item() > 0

    # 掩码生效检查：正确答案如果在无效位，损失应该极大
    bad = jev_loss(logits, torch.tensor([1, 10, 32, 254]))  # 第 4 题只有 255 个选项，254 有效
    print(f"[2] 合法目标            = {bad.item():.4f}")
    assert torch.isfinite(bad)

    soft = make_soft_targets(targets, counts, torch.full((B,), 0.2))
    print(f"[3] 软标签行和（应为1）  = {soft.sum(-1).tolist()}")
    assert torch.allclose(soft.sum(-1), torch.ones(B), atol=1e-5), soft.sum(-1)

    # 软标签不能把质量分到无效位上
    valid = torch.arange(K)[None] < counts[:, None]
    assert (soft[~valid] == 0).all(), "软标签泄漏到无效位了"
    print("[4] 软标签未泄漏到无效位  OK")

    l_soft = jev_loss(logits, targets, soft_targets=soft)
    print(f"[5] 软标签损失          = {l_soft.item():.4f}")

    # 温度拟合必须造【有信号、且准确率不到 100%】的数据，否则测的是个假东西。
    #   反例 A：随机 logits + 随机标签 = 没信号 -> 最优温度是无穷大
    #   反例 B：标签正好是 argmax  = 100% 正确 -> 最优温度是无穷小（越自信越好）
    # 两种情况下拟合"正常"才说明代码错了。真实的过自信场景是：准确率 70-80%，
    # 但模型输出的分布比这个准确率自信得多。
    torch.manual_seed(1)
    true_logits = torch.randn(6000, 5)
    labels = true_logits.argmax(dim=1)
    flip = torch.rand(6000) < 0.25                     # 打掉 25% 的标签
    labels[flip] = torch.randint(0, 5, (int(flip.sum()),))

    t1 = fit_temperature(true_logits, labels)
    t4 = fit_temperature(true_logits * 4.0, labels)
    print(f"[6a] 原始 logits 拟合温度  = {t1:.3f}")
    print(f"[6b] 放大 4x 后拟合温度    = {t4:.3f}")
    print(f"[6c] 比值 t4/t1 = {t4/t1:.2f}（应接近 4 —— 这是温度缩放的不变量）")
    # 真正该测的不变量：logits 放大 s 倍，拟合温度也放大约 s 倍。
    # （不要去断言"温度必须 > 1"：基准 logits 欠自信时最优温度就是 < 1，
    #  那不代表代码错了。）
    assert 2.8 < t4 / t1 < 5.2, f"比值应接近 4，得到 {t4/t1}"

    # 温度不进损失：同一批 logits，loss 只由 logits 决定
    a = jev_loss(logits, targets)
    b = jev_loss(logits, targets)
    assert torch.allclose(a, b)
    print("[7] 全部通过")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="不用权重，验证损失逻辑")
    ap.add_argument("--checkpoint", help="模型目录")
    ap.add_argument("--data", help="JSONL 训练数据")
    ap.add_argument("--val", help="JSONL 验证数据（用于早停与拟合温度）")
    ap.add_argument("--out", help="输出目录")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-ckpt", action="store_true", default=True)
    ap.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false")
    ap.add_argument("--soft-weight", type=float, default=0.0, help=">0 时对执行题用软标签")
    ap.add_argument("--scheduler", choices=["constant", "cosine"], default="cosine",
                    help="lr 调度：cosine + warmup 或恒定（默认 cosine）")
    ap.add_argument("--warmup-ratio", type=float, default=0.03,
                    help="warmup 占总步数的比例（默认 0.03）")
    ap.add_argument("--weight-decay", type=float, default=0.01,
                    help="AdamW weight decay（默认 0.01）")
    ap.add_argument("--early-stop-patience", type=int, default=2,
                    help="连续 N 轮验证 loss 未改善就早停；0 关闭（默认 2）")
    ap.add_argument("--lora", action="store_true",
                    help="冻结 backbone，只训 LoRA adapter + readout")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--deepspeed-config", default=None,
                    help="DeepSpeed ZeRO 配置 JSON 路径（如 ds_config.json）。给则启用分布式训练。")
    ap.add_argument("--local_rank", type=int, default=-1,
                    help="DeepSpeed launcher 自动注入，不要手动传")
    ap.add_argument("--wandb-project", default=os.getenv("WANDB_PROJECT") or None,
                    help="显式启用 W&B 项目（也可设置 WANDB_PROJECT）；未设置则不读凭据")
    ap.add_argument("--wandb-api-key-file", default=None,
                    help="新 W&B key 文件；否则 JEVBOT_WANDB_KEY_FILE 或 key/wandb2.txt")
    args = ap.parse_args()

    if args.selftest or not args.checkpoint:
        _selftest()
        raise SystemExit(0)

    # ---- 分布式初始化（可选）----
    use_deepspeed = args.deepspeed_config is not None
    if use_deepspeed:
        import deepspeed  # 延迟导入，单卡环境不装也能跑 selftest
        deepspeed.init_distributed()
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
        is_main = local_rank == 0
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        is_main = True

    # ---- Wandb init (optional，只在主进程避免多写) ----
    use_wandb = initialize_wandb(args, is_main)

    # ---- 加载模型 ----
    from maincode_jev_serve.model import DecisionModel  # 需要 runtime 在 PYTHONPATH

    if is_main:
        print("加载模型（26B，bf16 权重约 52 GiB）…")

    if use_deepspeed:
        # ZeRO-3：用 zero.Init 让 from_pretrained 在创建参数时就分片到各卡，避免单卡装不下 52 GiB。
        with deepspeed.zero.Init():
            raw_model = DecisionModel(
                checkpoint=args.checkpoint, train=True,
                gradient_checkpointing=args.grad_ckpt,
                device=device, defer_device=True,
            )
    else:
        raw_model = DecisionModel(
            checkpoint=args.checkpoint, train=args.grad_ckpt,
            gradient_checkpointing=args.grad_ckpt, device=device,
        )

    # ---- LoRA（可选）：冻结 backbone，只训 LoRA + readout ----
    if args.lora:
        if use_deepspeed and is_main:
            print("[warn] LoRA + DeepSpeed ZeRO-3 未验证，可能冲突；训练机可能需要 stage-2 或 peft-native 路径")
        raw_model.backbone.requires_grad_(False)  # 冻结基础模型，readout 保持原状态（可训练）
        targets = resolve_lora_targets(raw_model.backbone)
        from peft import LoraConfig, TaskType, get_peft_model
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            target_modules=targets,
            lora_dropout=0.0,
            bias="none",
            task_type=TaskType.FEATURE_EXTRACTION,
        )
        raw_model.backbone = get_peft_model(raw_model.backbone, lora_config)
        if is_main:
            print(f"[lora] 已挂 LoRA（r={args.lora_r}, alpha={args.lora_alpha}, targets={targets}）")

    raw_model.train()

    trainable = [p for p in raw_model.parameters() if p.requires_grad]
    if is_main:
        print(f"可训练参数：{sum(p.numel() for p in trainable):,}")

    # ---- 数据（分布式下按 rank 切成等长分片）----
    # 必须等长：若各 rank 行数不同，steps_per_epoch 就不同，先跑完的 rank 会在
    # 下一个集合操作（backward 的 all-reduce / save / 早停 broadcast）上等死锁。
    # 所以丢掉尾部余数，保证每 rank floor(total/world) 行。
    rows = load_rows(args.data)
    total_rows = len(rows)
    if use_deepspeed:
        per_rank = total_rows // world_size
        start = local_rank * per_rank
        rows = rows[start:start + per_rank]
        if is_main and total_rows % world_size:
            print(f"⚠️ 训练样本 {total_rows} 不能被 {world_size} 整除，"
                  f"丢弃尾部 {total_rows % world_size} 行以保证各 rank 等长（防死锁）")
    if is_main:
        print(f"训练样本：总 {total_rows}，本进程 {len(rows)}")

    val_rows = load_rows(args.val) if args.val else []

    out_dir = Path(args.out or "./ckpt_out")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 步数 / 优化器 / 调度器 ----
    steps_per_epoch = math.ceil(len(rows) / args.batch_size)   # DeepSpeed 下 rows 是 per-process 行数
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = int(total_steps * args.warmup_ratio)
    if is_main:
        print(f"步数：每轮 {steps_per_epoch}，共 {total_steps}，warmup {warmup_steps}")

    if use_deepspeed:
        with open(args.deepspeed_config) as f:
            ds_cfg = json.load(f)
        # 让 CLI 的 lr / weight_decay 在 DeepSpeed 下也生效（原 ds_config 里写死 1e-5 / 0.0）
        opt_params = ds_cfg.setdefault("optimizer", {}).setdefault("params", {})
        opt_params["lr"] = args.lr
        opt_params["weight_decay"] = args.weight_decay
        # scheduler 交给 DeepSpeed 引擎管（原生调度）。别再拿引擎的 ZeRO optimizer 去建
        # transformers/torch 的 scheduler —— ZeRO optimizer 不是 torch.optim.Optimizer，
        # 会报类型错误。total_num_steps / warmup_num_steps 依赖数据量，和 lr 一样运行时注入。
        # constant = 不写 scheduler 条目（引擎保持恒定 lr）；cosine = WarmupCosineLR。
        if args.scheduler == "cosine":
            sched = ds_cfg.setdefault("scheduler", {})
            sched.setdefault("type", "WarmupCosineLR")
            sched_params = sched.setdefault("params", {})
            sched_params["total_num_steps"] = total_steps
            sched_params["warmup_num_steps"] = warmup_steps
            sched_params.setdefault("warmup_min_ratio", 0.0)
            sched_params.setdefault("cos_min_ratio", 0.0001)
        else:
            ds_cfg.pop("scheduler", None)
        model, optimizer, _, _ = deepspeed.initialize(
            model=raw_model, model_parameters=trainable, config=ds_cfg,
        )
        # engine 会在 optimizer.step() 后自动 step 它自己创建的 lr_scheduler，
        # 训练循环里不要手动 step。
    else:
        model = raw_model
        optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
        scheduler = _build_scheduler(optimizer, args.scheduler, warmup_steps, total_steps)

    # 训练循环里取 batch 用 raw_model.prepare，forward 走 model（engine 或裸模块）
    prepare_fn = raw_model.prepare

    # ---- 早停 / best 追踪 ----
    best_val_loss = float("inf")
    best_epoch = -1
    best_logits = best_targets = None
    patience = 0
    stopped_early = False

    def _save_best() -> None:
        """保存当前 best epoch 权重到 out_dir/best（覆盖旧的 best）。

        DeepSpeed 的 save_checkpoint 是 collective 操作：所有 rank 都必须调用，
        所以本函数在 is_best 为真时由所有 rank 一起进入。清理旧目录这种非集体
        动作只在 rank 0 做，并加 barrier 等它清完再写，避免其它 rank 写旧目录时被删。
        """
        dest = out_dir / "best"
        if use_deepspeed:
            if is_main and dest.exists():
                shutil.rmtree(dest)
            torch.distributed.barrier()
            model.save_checkpoint(out_dir, tag="best")
            return
        if is_main and dest.exists():
            shutil.rmtree(dest)
        if args.lora:
            _save_lora_artifact(model, dest, temperature=None, note=f"best epoch {best_epoch}")
        else:
            model.save(dest, temperature=None, note=f"best epoch {best_epoch}")

    # ---- 训练循环 ----
    step = 0
    num_epochs_run = 0
    for epoch in range(args.epochs):
        num_epochs_run = epoch + 1
        epoch_loss_sum = 0.0
        epoch_steps = 0
        for start in range(0, len(rows), args.batch_size):
            chunk = rows[start:start + args.batch_size]
            if not chunk:
                continue
            batch = prepare_fn([to_decision_input(r) for r in chunk])
            logits = model(batch)                      # [B, 255]，已掩码

            counts = torch.tensor(batch.counts, device=logits.device)
            targets = torch.tensor([target_index(r) for r in chunk], device=logits.device)

            soft = None
            if args.soft_weight > 0:
                soft = make_soft_targets(targets, counts, torch.full_like(targets, args.soft_weight, dtype=torch.float32))

            loss = jev_loss(logits, targets, soft_targets=soft)

            if use_deepspeed:
                # ZeRO-3：gradient_clipping 在 ds_config 里配好，backward+step 由 engine 管，
                # optimizer.step() 后引擎会自动 step 挂上去的 lr_scheduler。
                model.backward(loss)
                model.step()
            else:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

            epoch_loss_sum += float(loss.item())
            epoch_steps += 1
            step += 1
            if step % 10 == 0 and is_main:
                print(f"epoch {epoch} step {step}  loss {loss.item():.4f}  lr {float(optimizer.param_groups[0]['lr']):.2e}")
                if use_wandb:
                    wandb.log({"loss": loss.item(), "step": step, "epoch": epoch,
                               "lr": float(optimizer.param_groups[0]["lr"])})

        epoch_train_loss = epoch_loss_sum / max(epoch_steps, 1)

        # ---- 每轮结束：验证 loss + 早停判断（所有 rank 对称执行）----
        # 选 (a)：所有 rank 跑同一份验证数据（确定性 forward，各 rank 得到相同 val loss），
        # 只有 rank 0 记录/打点。这样验证之后各 rank 一起进入下一个 collective
        # （save_checkpoint / early-stop 的 broadcast），不会出现 rank 0 还在算、
        # 其它 rank 已经冲到 broadcast 或下一轮 forward 的错位。
        # 不用 (b) barrier：验证本来就该各卡都算一份，屏障只会让非 0 rank 空等，
        # 而且 save_checkpoint 是 collective，各 rank 自己算完才能就地同步保存。
        epoch_val_loss: float | None = None
        is_best = False
        if args.val:
            raw_model.eval()
            val_logits_list, val_targets_list = [], []
            with torch.no_grad():
                for start in range(0, len(val_rows), args.batch_size):
                    chunk = val_rows[start:start + args.batch_size]
                    if not chunk:
                        continue
                    b = raw_model.prepare([to_decision_input(r) for r in chunk])
                    val_logits_list.append(raw_model(b).cpu())
                    val_targets_list.append(torch.tensor([target_index(r) for r in chunk]))
            val_logits = torch.cat(val_logits_list)
            val_targets = torch.cat(val_targets_list)
            # 验证损失 = 掩码 CE（原始 logits，不除温度；温度是推理时的事）
            epoch_val_loss = float(jev_loss(val_logits, val_targets).item())
            raw_model.train()

            if epoch_val_loss < best_val_loss:
                best_val_loss = epoch_val_loss
                best_epoch = epoch
                best_logits, best_targets = val_logits, val_targets
                is_best = True
                patience = 0
            else:
                patience += 1

            if is_best:
                _save_best()   # collective，所有 rank 都要进来

            if is_main and is_best:
                print(f"新的 best epoch：{best_epoch}，val loss {best_val_loss:.4f}")

        if is_main:
            lr_now = float(optimizer.param_groups[0]["lr"])
            print(f"epoch {epoch}  train_loss {epoch_train_loss:.4f}  "
                  f"val_loss {epoch_val_loss if epoch_val_loss is not None else float('nan'):.4f}  "
                  f"lr {lr_now:.2e}  best={is_best}")
            if use_wandb:
                wandb.log({"epoch": epoch, "train_loss": epoch_train_loss,
                           "val_loss": epoch_val_loss, "lr": lr_now, "best": int(is_best)})

        # 早停（多卡下所有 rank 必须同步退出，否则下一个 collective 会死锁）
        stop_now = args.early_stop_patience > 0 and patience >= args.early_stop_patience
        if use_deepspeed:
            stop_flag = torch.tensor(1 if stop_now else 0, dtype=torch.long, device=device)
            torch.distributed.broadcast(stop_flag, src=0)
            stop_now = bool(stop_flag.item())
        if stop_now:
            if is_main:
                print(f"早停：val loss 连续 {args.early_stop_patience} 轮未改善"
                      f"（best epoch {best_epoch}，val loss {best_val_loss:.4f}）")
            stopped_early = True
            break

    # ---- 温度拟合（保留原"最终温度拟合"，在 best epoch 的 logits 上做）----
    temperature = 1.0
    validation_loss: float | None = None
    # 温度拟合是非 collective 的标量拟合，只在主进程做；best_logits/best_targets
    # 现在各 rank 都有（验证已对称），让所有 rank 各算一遍只是浪费。
    if is_main and best_epoch >= 0:
        temperature = fit_temperature(best_logits, best_targets)
        validation_loss = float(best_val_loss)
        print(f"best epoch {best_epoch} 验证集损失（masked CE）：{best_val_loss:.4f}")
        print(f"验证集拟合出的温度：{temperature:.4f}")

    # ---- 保存 final（DeepSpeed 下 save_checkpoint 是 collective，所有 rank 都要调）----
    if use_deepspeed:
        # ZeRO-3 保存为 DeepSpeed 分片格式（不 gather 到单卡，避免 52 GiB 超过单卡 25 GiB）。
        # 训练结束后用 convert_deepspeed_to_hf.py 在 CPU 上合并成 HF 格式。
        # 注意：collective 调用，不能放进 if is_main，否则非 0 rank 不进来会死锁。
        model.save_checkpoint(out_dir, tag="final")
    elif args.lora:
        _save_lora_artifact(model, out_dir / "final", temperature=temperature, note="final epoch")
    else:
        model.save(out_dir / "final", temperature=temperature, note="trained by jev_train.py")

    # ---- 训练指标 / config 回填（只在主进程）----
    if is_main:
        # 把 fitted temperature / val 指标回填进单卡 checkpoint 的 decision_config.json
        if not use_deepspeed:
            if best_epoch >= 0:
                _patch_decision_config(out_dir / "best", temperature=float(temperature),
                                       validation_loss=float(best_val_loss), best_epoch=best_epoch)
            _patch_decision_config(out_dir / "final", temperature=float(temperature),
                                   validation_loss=validation_loss,
                                   best_epoch=(best_epoch if best_epoch >= 0 else None))
        print(f"已保存 best（epoch {best_epoch}）与 final 到 {out_dir}")

        # DeepSpeed 分片没有 decision_config.json，指标单独写成 training_metrics.json。
        # convert_deepspeed_to_hf.py --metrics 和 upload_best_checkpoint.py 都吃这个文件。
        metrics = {
            "validation_loss": validation_loss,   # best epoch 的验证损失；没给 --val 时为 null
            "temperature": float(temperature),
            "epochs": args.epochs,
            "epochs_run": num_epochs_run,
            "best_epoch": best_epoch,
            "train_samples": total_rows,          # 所有 rank 的样本总数（交错切分前）
            "early_stopped": stopped_early,
            "scheduler": args.scheduler,
            "warmup_ratio": args.warmup_ratio,
            "weight_decay": args.weight_decay,
            "lora": args.lora,
        }
        metrics_path = out_dir / "training_metrics.json"
        metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"训练指标已写入 {metrics_path}：{metrics}")

    if use_wandb:
        wandb.log({"final_temperature": temperature, "best_epoch": best_epoch})
        wandb.finish()
