# JevBot 训练 README

**目标读者**：在 8×AMD MI325X 上训练模型的朋友

**仓库**：https://github.com/AIGeeksGroup/MatildaJevBot

---

## 1. 环境搭建

### 1.1 克隆仓库
```bash
git clone https://github.com/AIGeeksGroup/MatildaJevBot.git
cd MatildaJevBot/train
```

### 1.2 安装依赖
```bash
pip install -r requirements.txt
pip install wandb huggingface_hub
```

**Python 版本**：3.12.3（推荐），CUDA 12.8

### 1.3 下载 BF16 模型
```bash
# 方法 1：用 huggingface-cli
huggingface-cli download Maincode/matilda-jev-v1 --local-dir ./models/matilda-jev-v1

# 方法 2：用 ModelScope 镜像（国内更快）
# （如果你有 ModelScope 访问的话，代码在 ../server/dl_ms.sh）
```

模型大小：**52GB BF16 权重**，需要多卡或 A100 80GB。

### 1.4 ⚠️ AMD MI325X（ROCm）环境注意事项 —— 必读

`requirements.txt` 是 **NVIDIA CUDA 版**（在 5090 上验证过），**不能直接在 AMD MI325X 上用**。
8×MI325X 是 ROCm 环境（gfx942），需要重配以下依赖：

| 依赖 | CUDA 版（requirements.txt） | AMD ROCm 需要改成 |
|---|---|---|
| torch | 2.14.0（CUDA） | **ROCm 版 torch 2.10~2.11**，用 `pip install torch --index-url https://download.pytorch.org/whl/rocm7.2` |
| flash-linear-attention | 0.5.2（CUDA Triton） | **ROCm 不兼容**，换 ROCm 版或禁用改用 sdpa attention |
| transformers | 5.17.0 | 依赖 torch 2.14，**需降级**到能配 ROCm torch 2.10/2.11 的版本 |
| DeepSpeed | （未写） | 装 **ROCm 版** DeepSpeed |

这些版本组合**没在 AMD 真机上验证过**，需要"那边"的 coding agent 在 MI325X 上重配。
`jev_train.py` 的训练逻辑（损失、数据、循环）与硬件无关，可以直接用；卡的只是上面的依赖版本。

---

## 2. 配置 Token

### 2.1 Wandb（训练曲线）
```bash
export WANDB_API_KEY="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"
export WANDB_BASE_URL="https://forge.coreweave.com"
export WANDB_ENTITY="zhy1780"
export WANDB_PROJECT="jevbot-training"
```

**查看训练曲线**：https://forge.coreweave.com/zhy1780/jevbot-training

### 2.2 HuggingFace（模型备份）
```bash
export HF_TOKEN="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"
export HF_REPO="KagUYa66/JB1"
```

---

## 3. 数据准备

### 3.1 生成训练数据
```bash
cd data_prep
python download_data.py  # 下载 LIBERO demos
python make_questions.py --data ./data/libero --suites libero_spatial --out train.jsonl
```

输出：`train.jsonl`（每行一个 JSON，包含 state + question + answer + images）

详细用法见 `data_prep/README.md`。

### 3.2 数据格式
```json
{
  "state": {"task": "...", "eef_pos_m": [...], ...},
  "question": {"type": "choice", "instructions": "...", "criteria": {"b000": "...", ...}},
  "answer": "b027",
  "images": ["/path/to/agentview.png", "/path/to/eye_in_hand.png"]
}
```

---

## 4. 训练

### 4.1 基本训练命令
```bash
export PYTHONPATH="./models/matilda-jev-v1/runtime:$PYTHONPATH"

python jev_train.py \
  --checkpoint ./models/matilda-jev-v1 \
  --data train.jsonl \
  --val val.jsonl \
  --out ./ckpt_out \
  --epochs 3 \
  --lr 1e-5 \
  --batch-size 8 \
  --grad-ckpt
```

**注意**：
- `--grad-ckpt` 启用梯度检查点（节省显存，必须开）
- `--val` 验证集用于拟合 temperature（可选但推荐）
- 单卡 5090 (31GB) **装不下 BF16 26B**，需要多卡或 A100 80GB

### 4.2 多卡训练（8×MI325X，DeepSpeed ZeRO-3）

26B BF16 权重 52GB，单卡装不下，用 DeepSpeed ZeRO-3 分片：

```bash
deepspeed --num_gpus=8 jev_train.py \
  --deepspeed-config ds_config.json \
  --checkpoint ./models/matilda-jev-v1 \
  --data train.jsonl \
  --val val.jsonl \
  --out ./ckpt_out \
  --epochs 3 \
  --batch-size 4 \
  --grad-ckpt
```

**说明**：
- 学习率、batch_size、bf16、梯度裁剪都在 `ds_config.json` 里配，命令行 `--lr` / `--batch-size` 在 DeepSpeed 模式下无效（以 config 为准）
- 保存产物是 **DeepSpeed 分片格式**（`ckpt_out/final/`），不是 HF 格式

**⚠️ 状态：ZeRO-3 训练代码是按标准写法补的，但没在 AMD MI325X 上真机验证过。**
第一次跑很可能有环境问题（DeepSpeed ROCm 版、flash-linear-attention 的 Triton kernel、
Qwen3.5 的 sdpa attention），需要真机调试。见下方"待办：真机首跑"。

---

## 5. 上传最好的 Checkpoint

**⚠️ 依赖第 4.2 的产物先转成 HF 格式。** DeepSpeed 保存的是分片格式，不能直接上传。
转换脚本（`convert_deepspeed_to_hf.py`）尚未完成，见下方"待办"。

转换完成、得到 HF 格式 checkpoint 后，**只上传最好的那个**：

```bash
python upload_best_checkpoint.py \
  --checkpoint-dir ./ckpt_hf \
  --metric validation_loss
```

这个脚本会：
1. 遍历 `./ckpt_hf/` 里的所有 checkpoint
2. 读取每个 `decision_config.json` 里的 `validation_loss`
3. 选出 loss 最低的那个
4. 上传到 `HF_REPO`（环境变量里配的 `KagUYa66/JB1`）

**上传后查看**：https://huggingface.co/KagUYa66/JB1

---

## 6. 常见问题

### Q1: CUDA OOM（显存不够）
**现象**：`torch.OutOfMemoryError: CUDA out of memory`

**解决**：
- 确认用的是 **BF16 版** `matilda-jev-v1`（不是 fp4）
- 减小 `--batch-size`（从 8 降到 4 或 2）
- 多卡训练（8×MI325X 应该够）

### Q2: Wandb 连不上
**现象**：`wandb: ERROR Unable to connect to https://forge.coreweave.com`

**解决**：
- 检查 `WANDB_BASE_URL` 和 `WANDB_API_KEY` 是否设对
- 如果网络访问 CoreWeave 有问题，训练会继续（只是不上传曲线）

### Q3: HF 上传失败
**现象**：`HTTPError: 401 Unauthorized`

**解决**：
- 检查 `HF_TOKEN` 是否有 **Write 权限**
- 检查仓库 `KagUYa66/JB1` 是否存在（脚本会自动创建）

---

## 6.5 待办 / 未完成（诚实清单）

以下还没就绪，**不要当成"能跑"**：

1. **DeepSpeed → HF 格式转换脚本（`convert_deepspeed_to_hf.py`）未写。**
   训练产出的 `ckpt_out/final/` 是 DeepSpeed 分片格式，需要 gather 成完整权重再写成
   HF 的 backbone + readout.safetensors 格式。这一步依赖 DeepSpeed 的
   `_zero3_consolidated_16bit_state_dict` 内部 API，没在真机验证过，写出来也可能要调。
   原作者会在真机首跑后补这个脚本。

2. **ZeRO-3 训练代码未在 AMD MI325X 上真机验证。** 三个环境风险点：
   - DeepSpeed 的 ROCm 版本兼容性
   - `flash-linear-attention==0.5.2` 的 Triton kernel 在 ROCm 上能否编译
   - Qwen3.5 的 `sdpa` attention 在 ROCm 上是否正常
   第一次跑大概率要 debug 环境，不是代码逻辑问题。

3. **训练循环没记录 validation_loss。** `upload_best_checkpoint.py` 依赖
   `decision_config.json` 里的 `validation_loss` 字段来挑最好 checkpoint，但 `jev_train.py`
   目前只在末尾拟合温度、没把验证 loss 写进 metadata。这一条要在真机首跑时补上。

---

## 7. 训练完成后

1. **查看训练曲线**：https://forge.coreweave.com/zhy1780/jevbot-training
2. **下载模型**：原作者从 https://huggingface.co/KagUYa66/JB1 下载训好的模型
3. **测试 baseline**：用训好的模型跑 LIBERO-Pro / RLBench baseline

---

## 联系方式

- 训练代码问题：联系原作者（张昊宇 / MeR）
- 集群/算力问题：联系你的集群管理员

**最后更新**：2026-10-09
