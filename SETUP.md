# JevBot 训练环境搭建

按顺序执行即可。目标环境：Python 3.12.3 + CUDA 12.8。

---

## 1. 前置条件

| 项 | 要求 |
|---|---|
| Python | 3.12+（与 `requirements.txt` 锁定的 3.12.3 对齐） |
| CUDA | 12.8（驱动需支持；`torch==2.14.0` 的 wheel 对应 cu128） |
| 磁盘 | 约 60GB 空闲（模型权重约 49GB，另需空间放 ckpt / 数据集） |
| 网络 | 能访问 PyPI 与 HuggingFace |

---

## 2. 安装依赖

```bash
pip install -r requirements.txt
```

`requirements.txt` 已包含推理侧运行时依赖（transformers / flash-linear-attention /
safetensors / fastapi / uvicorn / httpx）以及训练侧所需包（torch / torchvision）。
版本号已锁死，请勿单独升级 transformers —— 运行时调用了
`Qwen3_5ForConditionalGeneration` 等类，版本不符会直接 import 失败。

---

## 3. 下载模型

```bash
# 下载 Maincode/matilda-jev-v1 from HuggingFace (49GB bf16)
# 目标目录记作 $MODEL_DIR
```

下载 Maincode/matilda-jev-v1（49GB bf16）后，把存放目录记为 `$MODEL_DIR`。
模型自带 `runtime/` 子目录（随权重发布的完整运行时代码，含 `rt_model.py`）。

---

## 4. 设置 PYTHONPATH

训练脚本要 import 模型自带的运行时：

```bash
export PYTHONPATH="$MODEL_DIR/runtime:$PYTHONPATH"
```

（Windows CMD/PowerShell 用 `set` / `$env:` 等价写法。）

---

## 5. 冒烟测试

不需要权重，先验证损失逻辑本身：

```bash
python jev_train.py --selftest
```

预期输出以 `OK` 结尾的各步断言通过（硬标签 CE、软标签归一化、软标签不泄漏到无效位、
温度拟合等）。全部通过即环境可用。

---

## 6. 真正开始训练

```bash
export PYTHONPATH="$MODEL_DIR/runtime:$PYTHONPATH"
python jev_train.py --checkpoint $MODEL_DIR --data train.jsonl --val val.jsonl --out ./ckpt_out
```

注意事项见 `README.md`（前缀共享、训练目标、transformers 版本三个待确认问题）。
