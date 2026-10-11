#!/usr/bin/env python3
"""
自动上传最好的 checkpoint 到 HuggingFace。

使用：
    export HF_TOKEN="hf_..."
    export HF_REPO="username/repo-name"
    python upload_best_checkpoint.py --checkpoint-dir ./ckpt_hf --metric validation_loss

逻辑：
    1. 读取 checkpoint 目录里的 decision_config.json（包含验证 loss/accuracy）
    2. 按 validation_loss 最低（或 validation_accuracy 最高）选出最好的
    3. 上传那个 checkpoint 到 HF

--checkpoint-dir 支持两种布局：
    - 单个 checkpoint：目录本身就是转换产物（decision_config.json 直接在它下面，
      即 convert_deepspeed_to_hf.py --out ./ckpt_hf 的输出）
    - 多个 checkpoint：目录下若干子目录各带 decision_config.json（如 ./ckpt_hf/final）

注意：
    - 只上传最好的一个，不传中间 checkpoint
    - 如果 decision_config.json 里没有 validation_* 字段，脚本会报错
    - 指标（validation_loss 等）由 convert_deepspeed_to_hf.py --metrics 写进 decision_config.json
"""

import argparse
import json
import os
import sys
from pathlib import Path

try:
    from huggingface_hub import HfApi, upload_folder
except ImportError:
    print("ERROR: 需要安装 huggingface_hub")
    print("pip install huggingface_hub")
    sys.exit(1)


def find_best_checkpoint(base_dir: Path, metric: str = "validation_loss") -> Path | None:
    """找出最好的 checkpoint（按 validation_loss 最低或 validation_accuracy 最高）。

    支持两种布局：
      - 单个 checkpoint：base_dir 本身就是转换产物（decision_config.json 在 base_dir 下，
        即 convert_deepspeed_to_hf.py --out ./ckpt_hf 的输出）
      - 多个 checkpoint：base_dir 下若干子目录各带 decision_config.json（如 ./ckpt_hf/final）
    """
    # 布局 1：base_dir 本身就是 checkpoint
    if (base_dir / "decision_config.json").is_file():
        try:
            config = json.loads((base_dir / "decision_config.json").read_text())
        except Exception as e:
            print(f"⚠️  读取 {base_dir / 'decision_config.json'} 失败：{e}")
            return None
        value = config.get(metric)
        if not isinstance(value, (int, float)):
            print(f"⚠️  {base_dir.name} 缺少数值型的 {metric}，跳过")
            return None
        print(f"✓ 使用 checkpoint：{base_dir.name}（{metric}={value:.4f}）")
        return base_dir

    # 布局 2：base_dir 下多个 checkpoint 子目录
    candidates = []
    for ckpt_dir in base_dir.iterdir():
        if not ckpt_dir.is_dir():
            continue
        config_path = ckpt_dir / "decision_config.json"
        if not config_path.exists():
            continue

        try:
            config = json.loads(config_path.read_text())
            value = config.get(metric)
            if not isinstance(value, (int, float)):
                print(f"⚠️  {ckpt_dir.name} 缺少数值型的 {metric}，跳过")
                continue
            candidates.append((value, ckpt_dir))
        except Exception as e:
            print(f"⚠️  读取 {config_path} 失败：{e}")
            continue

    if not candidates:
        return None

    # validation_loss 越小越好，validation_accuracy 越大越好
    reverse = metric == "validation_accuracy"
    candidates.sort(reverse=reverse)
    best_value, best_dir = candidates[0]
    print(f"✓ 最好的 checkpoint：{best_dir.name}（{metric}={best_value:.4f}）")
    return best_dir


def upload_checkpoint(ckpt_dir: Path, hf_token: str, hf_repo: str):
    """上传 checkpoint 到 HuggingFace。"""
    api = HfApi()

    # 检查仓库是否存在，不存在就创建
    try:
        api.repo_info(repo_id=hf_repo, token=hf_token, repo_type="model")
    except Exception:
        print(f"创建 HF 仓库：{hf_repo}")
        api.create_repo(repo_id=hf_repo, token=hf_token, repo_type="model", exist_ok=True)

    print(f"上传 {ckpt_dir} → {hf_repo}")
    upload_folder(
        folder_path=str(ckpt_dir),
        repo_id=hf_repo,
        token=hf_token,
        repo_type="model",
        commit_message=f"Upload best checkpoint from {ckpt_dir.name}",
    )
    print(f"✓ 上传完成：https://huggingface.co/{hf_repo}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint-dir", required=True,
                    help="checkpoint 目录：单个转换产物本身，或包含多个 checkpoint 子目录的父目录")
    ap.add_argument("--metric", default="validation_loss", help="选择指标：validation_loss 或 validation_accuracy")
    args = ap.parse_args()

    hf_token = os.getenv("HF_TOKEN")
    hf_repo = os.getenv("HF_REPO")

    if not hf_token:
        print("ERROR: 缺少环境变量 HF_TOKEN")
        sys.exit(1)
    if not hf_repo:
        print("ERROR: 缺少环境变量 HF_REPO")
        sys.exit(1)

    base_dir = Path(args.checkpoint_dir)
    if not base_dir.exists():
        print(f"ERROR: checkpoint 目录不存在：{base_dir}")
        sys.exit(1)

    best = find_best_checkpoint(base_dir, args.metric)
    if not best:
        print("ERROR: 找不到任何有效的 checkpoint")
        sys.exit(1)

    upload_checkpoint(best, hf_token, hf_repo)
