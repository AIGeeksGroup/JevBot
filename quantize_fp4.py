#!/usr/bin/env python3
"""
把 BF16 的 matilda-jev checkpoint 量化成 fp4 (W4A16) 格式，纯 PyTorch 实现。

复刻 NVIDIA ModelOpt NVFP4 的格式（E2M1 权重 + E4M3 block scale），
格式由 jev_fp4.py 的 unpack_weight 完全指定，本脚本是它的逆操作。

用法：
    python quantize_fp4.py \
        --bf16 /path/to/matilda-jev-v1 \
        --ref-fp4 /path/to/matilda-jev-fp4 \   # 用于拿 400 模块清单 + preserved 列表
        --out /path/to/matilda-jev-fp4-new

原理（对应 jev_fp4.py 的 unpack）：
    反量化:  W[o,k] = E2M1[code(o,k)] * ( e4m3(scale[o, k//16]) * global_scale )
    其中 code 存在 uint8 里，偶数 k 在低 nibble，奇数 k 在高 nibble。
    量化（本脚本）:  对每 16 个连续列算一个 E4M3 block scale，
                    再把 W/(scale*global_scale) 四舍五入到最近的 E2M1 值，打包成 U8。

ModelOpt NVFP4 的 scale 配方：
    global_scale (weight_scale_2, F32) = amax(W) / (6 * 448)
    block_scale  (weight_scale, E4M3)  = clamp(amax(W_block) / (global_scale*6), 0, 448)

⚠️ 注意：
- 本脚本用 round-to-nearest 的 E2M1 量化，round 行为可能与 ModelOpt 有细微差异
  （不影响评测，但若要 bit-identical 需另装 nvidia-modelopt==0.47.0 对照）。
- 只量化 400 个"大 Linear"模块；embedding/norm/conv1d/小 gate/vision/readout 保持 BF16。
  模块清单从 ref-fp4 的 jev_quantization.json 里读。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


# E2M1 码表：4-bit 编码 → 值。前 8 个正数（含 +0），后 8 个负数（含 -0）。
E2M1_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
# 每个 E2M1 值对应的 code（去重后的 16 个，按值排序）
E2M1_VALUES, E2M1_CODES = torch.unique(E2M1_TABLE, return_inverse=True)  # 去重后 15 个唯一值（0 重复）


def quantize_e2m1(w_scaled: torch.Tensor) -> torch.Tensor:
    """把已除以 scale 的 float 张量四舍五入到最近的 E2M1 值，返回 code (0..15)。"""
    # 找到每个元素最近的 E2M1 值
    # E2M1_VALUES 去重后 15 个唯一值（0 只出现一次），但 code 需要 16 个（含 -0）
    vals = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32)
    # 每个值映射回 16 个 code 里的哪一个
    x = w_scaled.contiguous().view(-1)
    # 对 16 个候选算距离，取最近
    dist = (x[:, None] - vals[None, :]).abs()
    codes = dist.argmin(dim=-1)  # [N]
    return codes.to(torch.uint8).view(w_scaled.shape)


def quantize_linear(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """量化一个 Linear 权重 [out, in]，返回 (weight_u8, weight_scale_e4m3, weight_scale_2_f32)。"""
    w = w_bf16.float()
    out, in_ = w.shape
    assert in_ % 16 == 0, f"in_features {in_} 不是 16 的倍数，无法 block-quantize"

    # 全局 scale（weight_scale_2，F32 标量）
    amax = w.abs().max()
    global_scale = (amax / (6.0 * 448.0)).item()

    # 每 16 列的 block scale（weight_scale，E4M3）
    blocks = w.reshape(out, in_ // 16, 16)          # [out, nblock, 16]
    block_amax = blocks.abs().amax(dim=-1)          # [out, nblock]
    block_scale = torch.clamp(block_amax / (global_scale * 6.0), 0.0, 448.0)  # [out, nblock]

    # 量化到 E2M1
    scaled = w / (block_scale.unsqueeze(-1) * global_scale)  # [out, in]
    codes = quantize_e2m1(scaled)                   # [out, in]，uint8 0..15

    # pack 2 codes/byte，低 nibble first
    even = codes[:, 0::2]                            # [out, in//2]
    odd = codes[:, 1::2]
    packed = (even | (odd << 4)).to(torch.uint8)     # [out, in//2]

    # block_scale 转 E4M3（float8_e4m3fn）
    scale_e4m3 = block_scale.to(torch.float8_e4m3fn)  # [out, nblock]

    return packed, scale_e4m3, torch.tensor(global_scale, dtype=torch.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16", required=True, help="BF16 checkpoint 目录")
    ap.add_argument("--ref-fp4", required=True, help="参考 fp4 checkpoint（拿模块清单）")
    ap.add_argument("--out", required=True, help="输出 fp4 目录")
    ap.add_argument("--max-shard", default="5GB", help="分片大小")
    args = ap.parse_args()

    bf16_dir = Path(args.bf16)
    ref_dir = Path(args.ref_fp4)
    out_dir = Path(args.out)

    # 1. 读参考 fp4 的模块清单（哪些量化、哪些 preserved）
    qjson = json.loads((ref_dir / "jev_quantization.json").read_text())
    quant_modules = list(qjson["modules"].keys())  # 400 个量化模块名
    print(f"量化模块数：{len(quant_modules)}")

    # 2. 读 BF16 权重索引
    index = json.loads((bf16_dir / "model.safetensors.index.json").read_text())
    shard_files = sorted(set(index["weight_map"].values()))
    print(f"BF16 分片：{len(shard_files)} 个")

    # 3. 逐分片处理：量化 400 模块，其余保持 BF16
    out_dir.mkdir(parents=True, exist_ok=True)
    new_weight_map = {}
    new_shards = []

    for shard in shard_files:
        tensors = load_file(str(bf16_dir / shard))
        new_tensors = {}
        for name, t in tensors.items():
            # 张量名是 <module>.weight；模块名是 <module>（去 .weight 后缀）
            module_name = name[:-7] if name.endswith(".weight") else None
            if module_name in quant_modules:
                w_u8, w_scale, w_scale2 = quantize_linear(t)
                new_tensors[name] = w_u8                              # <module>.weight
                new_tensors[module_name + ".weight_scale"] = w_scale  # <module>.weight_scale
                new_tensors[module_name + ".weight_scale_2"] = w_scale2  # <module>.weight_scale_2
            else:
                new_tensors[name] = t
        # 写新分片（复用原名）
        save_file(new_tensors, str(out_dir / shard))
        for name in new_tensors:
            new_weight_map[name] = shard
        new_shards.append(shard)
        print(f"  处理完 {shard}：{len(tensors)} → {len(new_tensors)} 张量")

    # 4. 写 index
    index["weight_map"] = new_weight_map
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")

    # 5. 复制非权重文件 + readout + processor + config
    import shutil
    for f in ["readout.safetensors", "config.json", "decision_config.json",
              "tokenizer.json", "processor_config.json", "chat_template.jinja",
              "jev_quantization.json"]:
        src = ref_dir / f
        if src.exists():
            shutil.copy2(src, out_dir / f)

    print(f"完成。输出到 {out_dir}")
    print("验证：用 FP4DecisionModel 加载新 checkpoint，对比 relative_rmse 是否接近参考值。")


if __name__ == "__main__":
    main()
