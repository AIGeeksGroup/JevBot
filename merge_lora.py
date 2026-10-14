#!/usr/bin/env python3
"""
merge_lora.py —— 把 LoRA 训练的产物合并成一个完整的 HF 格式 DecisionModel checkpoint。

【背景】
  jev_train.py --lora（单卡路径）保存的 final/best 目录【不是可直接推理的普通 checkpoint】。
  _save_lora_artifact 写出的目录同时含两部分：
      - 冻结的【基础】backbone（config.json + model-*.safetensors + model.safetensors.index.json）
        —— 这是【未经 LoRA 修改】的原始权重；
      - readout.safetensors —— 训练后的 255 路决策头；
      - processor 文件 + decision_config.json（温度已回填）；
      - adapter_config.json + adapter_model.safetensors —— peft 的 LoRA adapter（挂在注意力投影层）。
  LoRA adapter 必须【合并回】基础 backbone（W' = W + (lora_B @ lora_A) * lora_alpha / r），
  才是 DecisionModel(checkpoint=...) 能直接加载的普通 checkpoint。本脚本做这个合并。

  另一个来源是 DeepSpeed ZeRO-3 的 LoRA 训练（jev_train.py docstring 里明确标注【未验证】）：
  save_checkpoint 存的是 peft-wrapped 的完整 state dict（冻结基础权重 + lora_A/lora_B + readout），
  不是标准 peft adapter 目录。本脚本用 --lora-config 重建 LoraConfig 后同样能合并。
  【这条路径没在任何真机上验证过，首次运行必须人工确认。】

【输入布局（--lora 指向哪里、里面有什么）】
  布局 A —— 标准 peft adapter 目录（jev_train.py 单卡 LoRA 的产物）：
      --lora 是一个目录，含 adapter_config.json + adapter_model.safetensors
      （peft PeftModel.save_pretrained 的格式），通常还同目录带着基础 backbone、
      readout.safetensors、decision_config.json（_save_lora_artifact 就是这么写的）。
      检测：--lora 是目录且含 adapter_config.json → PeftModel.from_pretrained 加载 adapter。
  布局 B —— 原始 state dict（DeepSpeed 合并产物，或 PeftModel.state_dict() 手动存的单文件）：
      --lora 是一个文件（*.safetensors / *.pt / *.bin），或一个【不含 adapter_config.json】的目录
      （目录里必须恰好一个 *.safetensors/.pt/.bin，取它）。
      key 形如 backbone.base_model.model.layers.N.self_attn.q_proj.lora_A.default.weight
      （带 backbone. 前缀 = 来自 DecisionModel 的 ZeRO-3 合并权重；不带 = PeftModel.state_dict()）。
      检测到布局 B 时【必须】给 --lora-config（peft LoraConfig 的 JSON，含 r / lora_alpha / target_modules），
      否则 lora_alpha 无法从权重恢复，合并缩放会错。

【readout 来源（训练后的决策头，必须带过来）】
  LoRA 只冻结 backbone，readout 一直在训练，所以合并产物必须用【训练后】的 readout：
    1. 显式 --readout <readout.safetensors 文件>（最高优先级）；
    2. --lora 目录里的 readout.safetensors（_save_lora_artifact 会写，单卡路径通常命中这里）；
    3. 布局 B 的 state dict 里带 readout.weight 时从里面取；
    4. 兜底 --bf16-base/readout.safetensors（base 的旧 readout，会打印警告 —— 一般不该走到这里）。

【temperature 来源】
  优先 --lora 目录的 decision_config.json（训练后拟合的温度，_patch_decision_config 已回填）；
  没有则用 --bf16-base 的。

【验证状态 —— 首次运行必须人工确认】
  单卡 LoRA 路径按 peft 公开 API 编写，未在真实训练产物上验证；DeepSpeed ZeRO-3 + LoRA 更是
  jev_train.py 里就标注未验证。首次运行要：
    1. merge 后加载 DecisionModel(checkpoint=<out>)，跑一条训练数据，确认输出合理；
    2. 对比 merge 前 PeftModel 的 logits 与 merge 后 DecisionModel 的 logits，应一致（允许 bf16 舍入）。

  用法（布局 A，单卡 LoRA）：
    python merge_lora.py --bf16-base ./models/matilda-jev-v1 --lora ./ckpt_out/final --out ./ckpt_hf/final
  用法（布局 B，raw state dict）：
    python merge_lora.py --bf16-base ./models/matilda-jev-v1 --lora ./ckpt_out/zero_lora.pt \\
        --lora-config ./lora_config.json --out ./ckpt_hf/final
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

# 让 maincode_jev_serve 可导入（脚本放在 train/ 下；从别的 cwd 运行时也能找到）
sys.path.insert(0, str(Path(__file__).resolve().parent))

from maincode_jev_serve.model import save_artifact

_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".h5", ".msgpack", ".ot")


def log(msg: str) -> None:
    print(f"[merge_lora] {msg}", flush=True)


def load_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_base_backbone(bf16_base: Path) -> torch.nn.Module:
    """在 CPU 上加载 --bf16-base 的干净 backbone（BF16），供 peft 挂 adapter 并 merge。"""
    from transformers import AutoModel

    log("在 CPU 上加载 --bf16-base 的干净 backbone（BF16）……")
    return AutoModel.from_pretrained(
        str(bf16_base), dtype=torch.bfloat16, attn_implementation="sdpa",
        local_files_only=True, trust_remote_code=True,
    )


def load_readout_weight(path: Path) -> torch.Tensor:
    return load_file(str(path))["weight"].detach().cpu().to(torch.bfloat16).contiguous()


def load_state_dict_file(path: Path) -> dict[str, torch.Tensor]:
    if path.suffix == ".safetensors":
        return {k: v for k, v in load_file(str(path)).items()}
    try:
        sd = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        log(f"weights_only=True 读取 {path} 失败（{exc}），重试 weights_only=False")
        sd = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(sd, dict):
        raise RuntimeError(f"{path} 的内容不是 state_dict（{type(sd)}）")
    return sd


def detect_lora_input(lora_path: Path) -> tuple[str, Path | None, dict[str, torch.Tensor] | None]:
    """检测 --lora 是布局 A（peft adapter 目录）还是布局 B（raw state dict）。

    返回 (mode, adapter_dir_or_None, state_dict_or_None)，mode ∈ {"peft_dir", "state_dict"}。
    """
    if lora_path.is_dir():
        if (lora_path / "adapter_config.json").is_file():
            return ("peft_dir", lora_path, None)
        candidates = [p for p in lora_path.iterdir()
                      if p.is_file() and p.name.endswith(_WEIGHT_SUFFIXES)]
        if len(candidates) == 1:
            return ("state_dict", None, load_state_dict_file(candidates[0]))
        raise FileNotFoundError(
            f"{lora_path} 里既没有 adapter_config.json，也没有唯一的权重文件（找到 {len(candidates)} 个）"
            "—— 无法判断是 peft adapter 目录还是 raw state dict"
        )
    if lora_path.is_file():
        return ("state_dict", None, load_state_dict_file(lora_path))
    raise FileNotFoundError(f"--lora 不存在：{lora_path}")


def merge_peft_dir(base_backbone: torch.nn.Module, adapter_dir: Path) -> torch.nn.Module:
    """布局 A：标准 peft adapter 目录 → PeftModel.from_pretrained + merge_and_unload。"""
    from peft import PeftModel

    peft_model = PeftModel.from_pretrained(base_backbone, str(adapter_dir), is_trainable=False)
    merged = peft_model.merge_and_unload()
    log("PeftModel.from_pretrained + merge_and_unload() 完成")
    return merged


def merge_raw_state_dict(base_backbone: torch.nn.Module, state_dict: dict[str, torch.Tensor],
                         lora_config_path: Path) -> tuple[torch.nn.Module, torch.Tensor | None]:
    """布局 B：raw state dict → 用 --lora-config 重建 LoraConfig，灌权重后 merge_and_unload。

    返回 (merged_backbone, readout_from_state_dict_or_None)。
    """
    from peft import LoraConfig, get_peft_model

    cfg = load_json(lora_config_path)
    cfg.setdefault("task_type", "FEATURE_EXTRACTION")  # 与 jev_train.py 一致
    for required in ("r", "lora_alpha", "target_modules"):
        if required not in cfg:
            raise ValueError(f"--lora-config 必须含 {required}（peft LoraConfig 字段）")
    config = LoraConfig(**cfg)

    # 归一化 key：DecisionModel 合并权重的 key 带 backbone. 前缀，peft 内部 key 不带。
    sd: dict[str, torch.Tensor] = {}
    readout_from_sd: torch.Tensor | None = None
    for key, value in state_dict.items():
        if key in ("readout.weight", "backbone.readout.weight"):
            readout_from_sd = value.detach().cpu().contiguous()
            continue
        normalized = key[len("backbone."):] if key.startswith("backbone.") else key
        sd[normalized] = value.detach().cpu().contiguous()

    peft_model = get_peft_model(base_backbone, config)
    # 完整 state dict（含 base_layer 冻结权重）或纯 adapter state dict 都能用 load_state_dict(strict=False) 灌；
    # 之后校验 lora 参数确实被更新，防止 key 前缀对不上却悄悄用随机初始化的 adapter。
    before = {k: v.clone() for k, v in peft_model.state_dict().items() if "lora_" in k}
    missing, unexpected = peft_model.load_state_dict(sd, strict=False)
    if unexpected:
        raise RuntimeError(
            f"raw state dict 有 {len(unexpected)} 个 peft 不认识的 key（前 5 个）：{list(unexpected)[:5]}"
        )
    if missing:
        log(f"raw state dict 缺 {len(missing)} 个 key（含 base_layer 冻结权重属正常），例如：{missing[:5]}")
    updated = sum(
        1 for k, v in peft_model.state_dict().items()
        if "lora_" in k and k in sd and not torch.equal(v, before[k])
    )
    if updated == 0:
        raise RuntimeError("raw state dict 没有任何 lora 参数被加载 —— key 前缀对不上？")
    log(f"raw state dict 灌入 PeftModel，更新了 {updated} 个 lora 参数")
    merged = peft_model.merge_and_unload()
    log("get_peft_model + load_state_dict + merge_and_unload() 完成")
    return merged, readout_from_sd


def main() -> int:
    ap = argparse.ArgumentParser(
        description="LoRA 训练产物 → 合并后的 HF 格式 DecisionModel checkpoint",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例（布局 A）：\n"
               "  python merge_lora.py --bf16-base ./models/matilda-jev-v1 --lora ./ckpt_out/final --out ./ckpt_hf/final\n"
               "示例（布局 B）：\n"
               "  python merge_lora.py --bf16-base ./models/matilda-jev-v1 --lora ./ckpt_out/zero_lora.pt \\\n"
               "      --lora-config ./lora_config.json --out ./ckpt_hf/final\n",
    )
    ap.add_argument("--bf16-base", required=True,
                    help="HF 格式的 base DecisionModel checkpoint 目录（结构/processor/codes/token_ids/兜底 readout/温度）")
    ap.add_argument("--lora", required=True,
                    help="LoRA 训练产物：peft adapter 目录（布局 A），或 raw state dict 文件/目录（布局 B）。见 docstring")
    ap.add_argument("--lora-config", default=None,
                    help="布局 B（raw state dict）必填：peft LoraConfig 的 JSON（r / lora_alpha / target_modules / task_type）")
    ap.add_argument("--readout", default=None,
                    help="显式指定训练后 readout.safetensors 的路径（默认：--lora 目录里的，其次 raw state dict，最后 --bf16-base）")
    ap.add_argument("--out", required=True, help="输出目录（合并后的 HF checkpoint）")
    ap.add_argument("--shard-size", default="5GB", help="backbone 分片大小（save_pretrained 的 max_shard_size，默认 5GB）")
    args = ap.parse_args()

    bf16_base = Path(args.bf16_base)
    lora_path = Path(args.lora)
    out = Path(args.out)

    if not bf16_base.is_dir():
        ap.error(f"--bf16-base 目录不存在：{bf16_base}")
    if not (bf16_base / "decision_config.json").is_file():
        ap.error(f"--bf16-base 不是 DecisionModel checkpoint（缺 decision_config.json）：{bf16_base}")
    if not lora_path.exists():
        ap.error(f"--lora 不存在：{lora_path}")

    mode, adapter_dir, raw_sd = detect_lora_input(lora_path)

    backbone = load_base_backbone(bf16_base)

    readout_from_sd: torch.Tensor | None = None
    if mode == "peft_dir":
        merged = merge_peft_dir(backbone, adapter_dir)  # type: ignore[arg-type]
    else:
        if not args.lora_config:
            ap.error("--lora 是 raw state dict（布局 B），必须给 --lora-config（peft LoraConfig JSON）")
        merged, readout_from_sd = merge_raw_state_dict(backbone, raw_sd, Path(args.lora_config))  # type: ignore[arg-type]

    # readout：训练后的决策头。优先级：--readout > --lora 目录 > raw state dict > --bf16-base。
    if args.readout:
        readout = load_readout_weight(Path(args.readout))
    elif lora_path.is_dir() and (lora_path / "readout.safetensors").is_file():
        readout = load_readout_weight(lora_path / "readout.safetensors")
    elif readout_from_sd is not None:
        readout = readout_from_sd.detach().cpu().to(torch.bfloat16).contiguous()
    else:
        readout = load_readout_weight(bf16_base / "readout.safetensors")
        log("警告：--lora 产物里没有训练后的 readout，退回 --bf16-base 的 readout（可能不是训练后的）")

    # temperature：优先 --lora 目录的 decision_config.json（训练后拟合），否则 base。
    base_cfg = load_json(bf16_base / "decision_config.json")
    if base_cfg.get("format_version") != 1:
        raise ValueError(f"--bf16-base 的 decision_config.json format_version 不是 1：{base_cfg.get('format_version')}")
    for key in ("codes", "token_ids"):
        if key not in base_cfg:
            raise ValueError(f"--bf16-base 的 decision_config.json 缺 {key} 字段，不是完整的 DecisionModel checkpoint")
    temperature = base_cfg.get("temperature", 1.0)
    lora_cfg_path = lora_path / "decision_config.json" if lora_path.is_dir() else None
    if lora_cfg_path is not None and lora_cfg_path.is_file():
        lora_cfg = load_json(lora_cfg_path)
        if "temperature" in lora_cfg:
            temperature = lora_cfg["temperature"]
            log(f"temperature 取自 --lora 的 decision_config.json：{temperature}")

    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(str(bf16_base), local_files_only=True, trust_remote_code=True)

    save_artifact(
        out,
        lambda d: merged.save_pretrained(str(d), max_shard_size=args.shard_size),
        readout,
        processor,
        base_model=base_cfg["base_model"],
        revision=base_cfg.get("revision", "unknown"),
        codes=base_cfg["codes"],
        token_ids=base_cfg["token_ids"],
        temperature=float(temperature),
        metadata={"merged_from_lora": str(lora_path)},
    )
    log(f"完成 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
