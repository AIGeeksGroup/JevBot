#!/usr/bin/env python3
"""
convert_deepspeed_to_hf.py —— 把 DeepSpeed ZeRO-3 分片 checkpoint 转成 HF 格式的 DecisionModel checkpoint。

【背景】
  jev_train.py 用 ZeRO-3 训练（ds_config.json），model_engine.save_checkpoint(out_dir, tag="final")
  保存的是【分片格式】：每个 rank 一组 bf16_zero_pp_rank_*_mp_rank_*.pt / mp_rank_00_model_states.pt /
  zero_pp_rank_*_mp_rank_*_optim_states.pt（外加 DeepSpeed 自动放进去的 zero_to_fp32.py），
  DecisionModel(checkpoint=...) 读不了。本脚本把分片权重合并成完整 BF16 权重，写成
  maincode_jev_serve/model.py 里 save_artifact() 同款目录：

      - backbone：save_pretrained（分片 safetensors + model.safetensors.index.json + config.json）
      - readout.safetensors（{"weight": [255, hidden]}，BF16）
      - processor 文件（tokenizer.json / processor_config.json / chat_template.jinja 等，从 --bf16-base 复制）
      - decision_config.json（format_version=1 + base_model/revision/codes/token_ids/temperature + --metrics 的 metadata）

【用的 DeepSpeed API（精确到方法）】
  主路径（默认，走训练引擎，最保真）：
    1. deepspeed.init_distributed()                     —— 单进程也能用（自动 RANK=0/WORLD_SIZE=1）
    2. with deepspeed.zero.Init():                      —— 构造 DecisionModel，参数在创建时就被分片，避免单卡装 52GB
         DecisionModel(checkpoint=--bf16-base, train=True, defer_device=True)
         ※ 注意：train=True 不是因为要训练 —— ZeRO-3 引擎只分片/加载"可训练"参数，train=False 会让
            requires_grad 全为假、deepspeed.initialize 退化成推理模式，load_checkpoint 就失效了。
            这里只是让引擎接管参数，一个 step 都不会跑。
    3. model_engine, _, _, _ = deepspeed.initialize(model, model_parameters=可训练参数, config=zero3 配置)
    4. model_engine.load_checkpoint(load_dir, tag, load_module_only=True)
         —— load_module_only=True：只回灌权重，跳过 optimizer/scheduler 状态（转换不需要它们，也避开了
            "8 卡保存、1~2 卡加载"时 optimizer 分片对不上的问题）。旧版 DeepSpeed 没有 load_module_only
            参数时自动降级成 load_optimizer_states=False + load_lr_scheduler_states=False。
    5. consolidated = model_engine._zero3_consolidated_16bit_state_dict()
         —— 【内部 API】返回整个模块的 16 位（BF16）合并权重，key 是模块 state_dict 的 key
            （backbone.<HF key> 和 readout.weight），张量在 CPU 上。
         —— 版本兜底（本脚本已实现，按顺序尝试）：
            a. model_engine._zero3_consolidated_16bit_state_dict()
            b. model_engine.optimizer._zero3_consolidated_16bit_state_dict()（更老版本的位置）
            c. 手动逐参数 deepspeed.zero.GatheredParameters([p], modifier_rank=0) 收集
               （public API；with 块内 p.data 是完整的 16 位权重，copy 到 CPU 即可。慢但任何版本都有）
         —— 第三种兜底（脚本外手工操作，写在"备选方案"里）：tag 目录里有 DeepSpeed 自带的
            zero_to_fp32.py，python zero_to_fp32.py <tag目录> <输出.pt> 也能出合并权重
            （默认 FP32，体积翻倍，cast 回 BF16 后一样用）。

  备选路径（--direct，不走引擎、不需要 GPU）：
    训练用的 ds_config.json 开了 stage3_gather_16bit_weights_on_model_save: true，所以保存时每个
    rank 的 bf16_zero_pp_rank_*_mp_rank_00.pt 里就是【完整的合并 BF16 权重】。--direct 直接
    torch.load rank 0 那一份，跳过整个 DeepSpeed 引擎 —— 单卡小显存 / 纯 CPU 机器也能转。
    （加载后照样做 strict 校验：若保存方实际没开 gather 标志、文件里只有 rank 0 自己的分片，
     校验会缺 key 报错，不会悄悄产出坏权重。）

【key 映射方法】
  引擎合并出来的 key 是 DecisionModel 的 named_parameters 全名："backbone.<HF key>" + "readout.weight"。
  checkpoint 里存的 backbone 是 AutoModel.from_pretrained 载出的裸模型，所以把 "backbone." 前缀剥掉
  就是 HF key；readout.weight 单独拿出来写 readout.safetensors。前缀缺失时原样保留，最终由
  load_state_dict 的 strict 校验兜底（unexpected 必须为空；missing 只允许是不参与训练的 buffer）。

【AMD/ROCm 注意事项】
  - ROCm 的 torch 里设备名仍是 "cuda"，torch.cuda.is_available() 在 MI 系列上为 True。本脚本不依赖
    CUDA-only 算子：zero.Init / GatheredParameters / _zero3_consolidated_16bit_state_dict 只用
    allgather（走 RCCL），BF16 在 MI250/MI300 系列原生支持。用训练时的同一套 ROCm torch + DeepSpeed
    环境直接跑即可（HANDOFF_TRAINING.md 第 2 节）。
  - 显存：引擎路径会按 ds_config 创建 optimizer 结构，26B BF16 + AdamW 状态在单卡 MI325X（256GB）上
    可能吃紧；推荐 deepspeed --num_gpus=2 跑，或者干脆用 --direct（零显存开销）。
  - 内存：无论哪条路径，合并权重 dict（约 52GB）+ 一份干净 backbone（约 52GB）要同时在内存里，
    峰值约 110GB。8×MI325X 那台机器 1TB 内存无压力。

【验证状态 —— 首次运行必须人工确认】
  本脚本按 DeepSpeed ZeRO-3 的 API 文档 + ds_config.json 的保存标志（stage3_gather_16bit_weights_
  on_model_save: true）编写，【没有在真实 checkpoint 上验证过】，需要首次运行验证：
    1. 看校验输出：unexpected 必须为空；missing 只允许是 backbone 的 buffer（如 inv_freq 一类未训练的量）。
    2. 拿转换产物跑一遍 DecisionModel(checkpoint=<out>) 的决策，跟训练日志最后的 loss / 温度趋势对一下。

  用法（对应 HANDOFF_TRAINING.md 3.5 之前的转换步骤）：
    python convert_deepspeed_to_hf.py --bf16-base ./models/matilda-jev-v1 \
        --load-dir ./ckpt_out/final --out ./ckpt_hf/final --metrics training_metrics.json
  或（小显存 / 无 GPU 机器）：
    python convert_deepspeed_to_hf.py --bf16-base ./models/matilda-jev-v1 \
        --load-dir ./ckpt_out/final --out ./ckpt_hf/final --direct
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import torch

# 让 maincode_jev_serve 可导入（脚本放在 train/ 下；从别的 cwd 运行时也能找到）
sys.path.insert(0, str(Path(__file__).resolve().parent))

# 从 --bf16-base 复制 processor 文件时，跳过这些"权重类"文件（输出目录里会重写/不需要它们）
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".h5", ".msgpack", ".ot")
_SKIP_FILES = {"model.safetensors.index.json", "decision_config.json", "readout.safetensors"}
_RESERVED_CFG_KEYS = ("format_version", "base_model", "revision", "codes", "token_ids", "temperature")


def log(msg: str) -> None:
    print(f"[convert] {msg}", flush=True)


def load_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def find_ds_config(load_dir: Path, explicit: str | None) -> dict[str, Any]:
    """找 ZeRO-3 配置：--ds-config > load_dir 上级的 ds_config.json > 上上级 > cwd > 内置最小配置。"""
    if explicit:
        log(f"使用 DeepSpeed 配置：{explicit}")
        return load_json(Path(explicit))
    for candidate in (load_dir.parent / "ds_config.json", load_dir.parent.parent / "ds_config.json",
                      Path("ds_config.json")):
        if candidate.is_file():
            log(f"使用 DeepSpeed 配置：{candidate}")
            return load_json(candidate)
    log("未找到 ds_config.json，用内置最小 ZeRO-3 配置（stage3 + gather_16bit_weights_on_model_save）")
    return {
        "train_batch_size": 1,
        "train_micro_batch_size_per_gpu": 1,
        "zero_optimization": {"stage": 3, "stage3_gather_16bit_weights_on_model_save": True},
        "bf16": {"enabled": True},
    }


def _try_consolidated_api(model_engine: Any) -> dict[str, torch.Tensor] | None:
    """先试引擎级、再试 optimizer 级的 _zero3_consolidated_16bit_state_dict（内部 API，按版本兜底）。"""
    for label, obj in (("model_engine", model_engine), ("model_engine.optimizer", getattr(model_engine, "optimizer", None))):
        getter = getattr(obj, "_zero3_consolidated_16bit_state_dict", None)
        if not callable(getter):
            continue
        try:
            state_dict = getter()
        except Exception as exc:  # 版本行为差异：接着走下一级兜底
            log(f"{label}._zero3_consolidated_16bit_state_dict() 失败（{exc}），试下一级兜底")
            continue
        state_dict = {k: v.detach().cpu() for k, v in state_dict.items()}
        log(f"权重合并完成（{label}._zero3_consolidated_16bit_state_dict），{len(state_dict)} 个张量")
        return state_dict
    return None


def consolidate_state_dict(model_engine: Any, raw_model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """合并 ZeRO-3 分片权重 → 完整 16 位 state_dict（CPU）。三级兜底，见文件头 docstring。"""
    state_dict = _try_consolidated_api(model_engine)
    if state_dict is not None:
        return state_dict

    import deepspeed

    log("当前 DeepSpeed 版本没有 _zero3_consolidated_16bit_state_dict，改用 GatheredParameters 逐参数收集（慢）")
    state_dict = {}
    for name, param in raw_model.named_parameters():
        # GatheredParameters 是 public API：with 块内 param.data 是该参数的完整 16 位权重（在加速器上），
        # 出块后自动恢复成分片，所以必须当场 copy 到 CPU。
        with deepspeed.zero.GatheredParameters([param], modifier_rank=0):
            if param.data is None:
                raise RuntimeError(f"参数 {name} 没有被 ZeRO-3 引擎接管（data 为空）—— 引擎初始化方式有问题")
            state_dict[name] = param.data.detach().cpu().clone()
    log(f"权重合并完成（GatheredParameters），{len(state_dict)} 个张量")
    return state_dict


def split_state_dict(consolidated: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """把 DecisionModel 的 state_dict 拆成 (HF backbone 权重, readout 权重)。

    key 映射：backbone.<HF key> → <HF key>（剥前缀）；readout.weight → readout.safetensors。
    前缀缺失时原样保留（--direct 读到的文件可能已经没前缀），最终由 strict 校验兜底。
    """
    backbone_dict: dict[str, torch.Tensor] = {}
    readout = None
    for key, tensor in consolidated.items():
        t = tensor.detach().cpu().contiguous()
        if key == "readout.weight":
            readout = t
        else:
            hf_key = key[len("backbone."):] if key.startswith("backbone.") else key
            backbone_dict[hf_key] = t
    if readout is None:
        raise RuntimeError("合并权重里没有 readout.weight —— checkpoint 和模型结构对不上？")
    return backbone_dict, readout


def load_fresh_backbone(bf16_base: Path) -> Any:
    """在 CPU 上加载 --bf16-base 的干净 backbone（BF16）。

    不用引擎里的那份 raw_model.backbone：它的参数是 ZeRO-3 的分片占位，直接 save_pretrained 会写出坏权重。
    """
    from transformers import AutoModel

    log("在 CPU 上加载 --bf16-base 的干净 backbone（BF16）……")
    return AutoModel.from_pretrained(
        str(bf16_base), dtype=torch.bfloat16, attn_implementation="sdpa",
        local_files_only=True, trust_remote_code=True,
    )


def verify_backbone_load(backbone: Any, backbone_dict: dict[str, torch.Tensor]) -> None:
    """把合并权重灌进干净 backbone 并严格校验。

    允许 missing 的只能是 buffer（未参与训练，保留 base 值是对的）；unexpected 和缺参数 key 都是真错误。
    """
    missing, unexpected = backbone.load_state_dict(backbone_dict, strict=False)
    if unexpected:
        raise RuntimeError(
            f"合并权重里有 {len(unexpected)} 个 backbone 不存在的 key（前 5 个）：{unexpected[:5]} —— 结构对不上"
        )
    param_names = {name for name, _ in backbone.named_parameters()}
    missing_params = [k for k in missing if k in param_names]
    if missing_params:
        raise RuntimeError(
            f"backbone 缺 {len(missing_params)} 个参数 key（前 5 个）：{missing_params[:5]} —— 权重不完整，"
            "保存时可能没开 stage3_gather_16bit_weights_on_model_save"
        )
    if missing:
        log(f"缺 {len(missing)} 个非参数 key（buffer，未参与训练，保留 base 值），例如：{missing[:5]}")
    else:
        log("backbone 权重 key 完全对齐")


def copy_processor_files(src: Path, dst: Path) -> None:
    """从 --bf16-base 复制 processor/tokenizer 文件（跳过权重类文件和 decision_config.json）。"""
    copied = 0
    for entry in src.iterdir():
        if not entry.is_file():
            continue
        if entry.name in _SKIP_FILES or entry.name.endswith(_WEIGHT_SUFFIXES):
            continue
        shutil.copy2(entry, dst / entry.name)
        copied += 1
    log(f"从 --bf16-base 复制了 {copied} 个 processor/杂项文件")


def build_decision_config(base_cfg: dict[str, Any], metrics: dict[str, Any] | None, source: str) -> dict[str, Any]:
    """decision_config.json = base 的 metadata + --metrics 的 metadata + 保留字段（base 为准，温度可被 metrics 覆盖）。"""
    for key in ("codes", "token_ids"):
        if key not in base_cfg:
            raise ValueError(f"--bf16-base 的 decision_config.json 缺 {key} 字段，不是完整的 DecisionModel checkpoint")
    cfg: dict[str, Any] = {}
    for k, v in base_cfg.items():
        if k not in _RESERVED_CFG_KEYS:
            cfg[k] = v
    if metrics:
        for k, v in metrics.items():
            if k not in _RESERVED_CFG_KEYS:
                cfg[k] = v
    temperature = base_cfg.get("temperature", 1.0)
    if metrics:
        for key in ("temperature", "fit_temperature"):
            if key in metrics:
                temperature = metrics[key]
                log(f"temperature 被 --metrics 覆盖：{temperature}")
                break
    cfg["format_version"] = 1
    cfg["base_model"] = base_cfg["base_model"]
    cfg["revision"] = base_cfg.get("revision", "unknown")
    cfg["codes"] = base_cfg["codes"]
    cfg["token_ids"] = base_cfg["token_ids"]
    cfg["temperature"] = float(temperature)
    cfg["converted_from"] = source
    return cfg


def write_hf_artifact(out: Path, backbone: Any, readout: torch.Tensor, bf16_base: Path,
                      metrics: dict[str, Any] | None, source: str, shard_size: str) -> None:
    """按 save_artifact() 的格式落盘（顺序、分片大小、拒绝覆盖的语义都保持一致）。"""
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"输出目录非空，拒绝覆盖（与 save_artifact 一致）：{out}")

    # 先做完全部校验再落盘，避免校验失败留下写了一半的输出目录
    base_cfg = load_json(bf16_base / "decision_config.json")
    if base_cfg.get("format_version") != 1:
        raise ValueError(f"--bf16-base 的 decision_config.json format_version 不是 1：{base_cfg.get('format_version')}")
    cfg = build_decision_config(base_cfg, metrics, source)

    out.mkdir(parents=True, exist_ok=True)

    log(f"backbone 写入 HF 格式（max_shard_size={shard_size}）……")
    backbone.save_pretrained(str(out), max_shard_size=shard_size)

    from safetensors.torch import save_file

    save_file({"weight": readout}, str(out / "readout.safetensors"))
    log("readout.safetensors 已写入")

    copy_processor_files(bf16_base, out)

    (out / "decision_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
    log(f"decision_config.json 已写入（temperature={cfg['temperature']}）")


def finish_conversion(args: argparse.Namespace, consolidated: dict[str, torch.Tensor], source: str) -> None:
    """引擎路径和 --direct 路径的公共收尾：拆 key → 干净 backbone 灌权重并校验 → 写 HF 目录。"""
    backbone_dict, readout = split_state_dict(consolidated)
    log(f"合并权重共 {len(consolidated)} 个张量；readout {tuple(readout.shape)} {readout.dtype}")
    del consolidated

    backbone = load_fresh_backbone(Path(args.bf16_base))
    verify_backbone_load(backbone, backbone_dict)
    del backbone_dict

    metrics = load_json(Path(args.metrics)) if args.metrics else None
    write_hf_artifact(Path(args.out), backbone, readout, Path(args.bf16_base), metrics, source, args.shard_size)
    log(f"完成 → {args.out}")


def run_engine_conversion(args: argparse.Namespace) -> None:
    """主路径：走 DeepSpeed 引擎加载 checkpoint 再合并（文件头 docstring 步骤 1~5）。"""
    import deepspeed  # 延迟导入：--direct 路径不装 deepspeed 也能跑

    deepspeed.init_distributed()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    elif local_rank == 0:
        log("警告：没有可用 GPU，引擎路径可能失败；纯 CPU 机器请用 --direct")
    log(f"进程 rank {local_rank}/{world_size}")

    load_dir = Path(args.load_dir)
    ds_cfg = find_ds_config(load_dir, args.ds_config)
    zero = ds_cfg.get("zero_optimization") or {}
    if int(zero.get("stage", 0)) != 3:
        raise SystemExit("DeepSpeed 配置不是 ZeRO stage 3，本脚本只处理 ZeRO-3 分片 checkpoint")
    if not zero.get("stage3_gather_16bit_weights_on_model_save"):
        log("警告：配置里 stage3_gather_16bit_weights_on_model_save 为假 —— 保存的 checkpoint 不带完整权重，加载可能缺 key")

    from maincode_jev_serve.model import DecisionModel

    # train=True 的原因见文件头 docstring（引擎只接管"可训练"参数；这里不跑任何 step）。
    with deepspeed.zero.Init():
        raw_model = DecisionModel(checkpoint=args.bf16_base, train=True, defer_device=True)
    trainable = [p for p in raw_model.parameters() if p.requires_grad]
    log(f"模型构造完成，可训练参数 {sum(p.numel() for p in trainable):,}")

    model_engine, _, _, _ = deepspeed.initialize(model=raw_model, model_parameters=trainable, config=ds_cfg)

    # 只回灌权重：load_module_only 是新版参数，旧版用 load_optimizer_states=False 等价。
    sig = inspect.signature(model_engine.load_checkpoint).parameters
    if "load_module_only" in sig:
        model_engine.load_checkpoint(str(load_dir), args.tag, load_module_only=True)
    else:
        model_engine.load_checkpoint(str(load_dir), args.tag,
                                     load_optimizer_states=False, load_lr_scheduler_states=False)
    log("DeepSpeed checkpoint 加载完成")

    consolidated = consolidate_state_dict(model_engine, raw_model)
    del model_engine, raw_model, trainable
    torch.cuda.empty_cache()

    if local_rank != 0:
        log("非主 rank，收尾转换由 rank 0 做，本进程退出")
        return
    finish_conversion(args, consolidated, source=f"{load_dir}（引擎路径）")


def validate_codes_vs_tokenizer(bf16_base: Path) -> None:
    """引擎路径下 DecisionModel 构造时会校验 codes/token_ids 与 tokenizer 一致；--direct 没构造模型，手动补一次。"""
    base_cfg = load_json(bf16_base / "decision_config.json")
    from transformers import AutoProcessor

    from maincode_jev_serve.model import answer_codes

    processor = AutoProcessor.from_pretrained(str(bf16_base), local_files_only=True, trust_remote_code=True)
    codes, token_ids = answer_codes(processor.tokenizer)
    if codes != base_cfg.get("codes") or token_ids != base_cfg.get("token_ids"):
        raise ValueError("--bf16-base 的 decision_config.json 里 codes/token_ids 与 tokenizer 重新算出的不一致")


def run_direct_conversion(args: argparse.Namespace) -> None:
    """备选路径：直接读 gather-on-save 保存的完整 BF16 权重文件，不碰 DeepSpeed 引擎、不需要 GPU。"""
    load_dir = Path(args.load_dir)
    exact = load_dir / "bf16_zero_pp_rank_0_mp_rank_00.pt"
    candidates = sorted(load_dir.glob("bf16_zero_pp_rank_*_mp_rank_*.pt"))
    if exact.is_file():
        path = exact
    elif candidates:
        path = candidates[0]
        log(f"没找到 rank 0 文件，改用 {path.name}")
    else:
        raise FileNotFoundError(f"{load_dir} 里没有 bf16_zero_pp_rank_*.pt —— 不是 ZeRO-3 分片 checkpoint？")

    log(f"直接读取 gather-on-save 的完整 BF16 权重：{path.name}")
    try:
        consolidated = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        log(f"weights_only=True 读取失败（{exc}），重试 weights_only=False（文件是训练机自己产生的）")
        consolidated = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(consolidated, dict):
        raise RuntimeError(f"{path.name} 的内容不是 state_dict（{type(consolidated)}）")

    validate_codes_vs_tokenizer(Path(args.bf16_base))
    finish_conversion(args, consolidated, source=f"{load_dir}（--direct）")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="DeepSpeed ZeRO-3 分片 checkpoint → HF 格式 DecisionModel checkpoint",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例：\n"
               "  python convert_deepspeed_to_hf.py --bf16-base ./models/matilda-jev-v1 \\\n"
               "      --load-dir ./ckpt_out/final --out ./ckpt_hf/final --metrics training_metrics.json\n"
               "小显存/无 GPU 机器（推荐先试这个）：\n"
               "  python convert_deepspeed_to_hf.py --bf16-base ./models/matilda-jev-v1 \\\n"
               "      --load-dir ./ckpt_out/final --out ./ckpt_hf/final --direct\n"
               "多卡跑引擎路径：\n"
               "  deepspeed --num_gpus=2 convert_deepspeed_to_hf.py --bf16-base ./models/matilda-jev-v1 \\\n"
               "      --load-dir ./ckpt_out/final --out ./ckpt_hf/final\n",
    )
    ap.add_argument("--bf16-base", required=True,
                    help="HF 格式的 base checkpoint 目录（如 ./models/matilda-jev-v1）。结构/processor/codes/temperature 从这里拿")
    ap.add_argument("--load-dir", required=True,
                    help="DeepSpeed 分片 checkpoint 目录（save_checkpoint 的 tag 目录本身，如 ./ckpt_out/final）")
    ap.add_argument("--out", required=True,
                    help="输出目录（HF 格式 checkpoint）。给 upload_best_checkpoint 用的话填 ./ckpt_hf/<名字>/，decision_config.json 会直接写在里面")
    ap.add_argument("--tag", default=None, help="DeepSpeed checkpoint 的 tag。--load-dir 已指到 tag 目录时不用给")
    ap.add_argument("--ds-config", default=None,
                    help="训练用的 ds_config.json（默认自动找：--load-dir 的上一级、上上级、当前目录）")
    ap.add_argument("--metrics", default=None,
                    help="训练指标 JSON（可选）。整个 JSON 作为 metadata 写进 decision_config.json；temperature/fit_temperature 键会覆盖温度")
    ap.add_argument("--direct", action="store_true",
                    help="不走 DeepSpeed 引擎：直接读 bf16_zero_pp_rank_0_mp_rank_00.pt（依赖保存时开了 stage3_gather_16bit_weights_on_model_save）。不需要 GPU")
    ap.add_argument("--shard-size", default="5GB", help="backbone 分片大小（save_pretrained 的 max_shard_size，默认 5GB）")
    ap.add_argument("--local_rank", type=int, default=-1, help="DeepSpeed launcher 自动注入，不要手动传")
    args = ap.parse_args()

    for p in (args.bf16_base, args.load_dir):
        if not Path(p).is_dir():
            ap.error(f"目录不存在：{p}")
    if not (Path(args.bf16_base) / "decision_config.json").is_file():
        ap.error(f"--bf16-base 不是 DecisionModel checkpoint（缺 decision_config.json）：{args.bf16_base}")

    if args.direct:
        run_direct_conversion(args)
    else:
        run_engine_conversion(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
