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

### 4.2 多卡训练（8×MI325X）
```bash
torchrun --nproc_per_node=8 jev_train.py \
  --checkpoint ./models/matilda-jev-v1 \
  --data train.jsonl \
  --val val.jsonl \
  --out ./ckpt_out \
  --epochs 3 \
  --lr 1e-5 \
  --batch-size 4 \
  --grad-ckpt
```

（如果需要分布式训练代码修改，联系原作者）

---

## 5. 上传最好的 Checkpoint

训练完成后，**只上传最好的 checkpoint** 到 HuggingFace：

```bash
python upload_best_checkpoint.py \
  --checkpoint-dir ./ckpt_out \
  --metric validation_loss
```

这个脚本会：
1. 遍历 `./ckpt_out/` 里的所有 checkpoint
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

## 7. 训练完成后

1. **查看训练曲线**：https://forge.coreweave.com/zhy1780/jevbot-training
2. **下载模型**：原作者从 https://huggingface.co/KagUYa66/JB1 下载训好的模型
3. **测试 baseline**：用训好的模型跑 LIBERO-Pro / RLBench baseline

---

## 联系方式

- 训练代码问题：联系原作者（张昊宇 / MeR）
- 集群/算力问题：联系你的集群管理员

**最后更新**：2026-10-09
