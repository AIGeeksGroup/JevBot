# JevBot BPTT：单任务上机执行单

给 Zeyu / 训练侧，2026-10-26。代码：[AIGeeksGroup/MatildaJevBot](https://github.com/AIGeeksGroup/MatildaJevBot/tree/bptt-libero-pilot-20261026)，分支 `bptt-libero-pilot-20261026`。

本单替代旧 `HANDOFF_TRAINING_v5_MBRL.md` / `HANDOFF_MBRL_DEBUG_20261026.md` 的上机命令；旧文档保留作历史记录。

请先用一个 BC 能成功的抓放任务验证：世界模型能否学到接触后的物体运动，以及 BPTT 是否改善同输入的策略。完整链路已准备为 **BC 采数据 → 世界模型 → 小策略头 BC → 想象回报 BPTT → 独立初态仿真评测 → 新策略补数据**。

这版训练的是看 13 维仿真特权状态的 MLP head，不直接更新双图像 VLM；蒸馏回视觉策略尚未实现。它是有限 horizon 的 MBRL/BPTT 实验，借鉴 SuperMimic 思路，没有宣称完整复现。当前明确拒绝未可靠实现的 `--bootstrap`，不靠它提供远期价值梯度。

**已有结论：** iter8 回传结果位于 `from_zeyu/decision_grpo_iter8_panda_20261025/`（该目录在 Haoyu 本地，不属于本代码仓库）。iter8 为 33/80，BC 为 44/80，配对记录为新增成功 5、丢失成功 16，exact McNemar p=0.0266037；本地重读了 iter8 全部 80 集并核对哈希，BC 原始逐集文件未包含在该包中。“训练采样导致贪心退化”仍是未经消融验证的假说。不要把 GRPO 同起点组内采样全部换成贪心，确定性重复轨迹可能让组内优势归零。

同一个 Decision BC epoch03 / step32754 的已发布基线是 Panda80 **44/80=55%**、完整四扰动 Pro **1859/8000=23.2375%**。本实验只能用 `head_bptt` 与 `head_bc` 作同输入、同任务、同初态比较；特权状态小任务结果不能直接写成视觉模型提升或完整 Pro 成绩。

## 本次修复与验证范围

- 直接最大化想象回报，归一化尺度 detach，避免中心化后再取均值抵消梯度；actor/critic 分别裁剪梯度。
- sigmoid 距离势能使用差分，堵住在阈值外悬停反复刷 bonus；目标坐标在轨迹内固定，ensemble 分歧作为惩罚。
- 默认离散 one-hot 前向、STE 反传；每条想象轨迹固定一个 ensemble 成员，最终仿真用实际离散贪心动作。
- 从 BDDL 唯一 On/In 关系绑定源物体和目标，拒绝多目标/开抽屉等 13 维状态无法表达的任务。目标 body/site 锚点不等于成功位置，先用独立 BC 成功轨迹校准 offset。
- 采集优先使用完整 checkpoint 的 `decision_deployment.py`，保留 LoRA 和非因果 attention；前向直接调用 native model，避免 BF16 hidden / FP32 readout 错配。未知未合并 LoRA 不再静默丢失。
- schema3 保存 mask、接触可读性、独立初态 UID、目标和动作语义。按 episode 留出验证；head 的 BC/BPTT 使用同一 WM train_idx。禁止换 seed 把同一个 init 伪装成新样本。
- 世界模型报告严格 H 步终点误差、完整窗口数、独立 episode 数、接触/物体运动子集、静止和打乱动作对照。`dD/da` 只作诊断。

CPU 行为测试可一条命令运行：

```bash
python rl/run_bptt_checks.py --report runs/bptt/code_checks.json
```

本地未安装 LIBERO/MuJoCo，未跑真实仿真，也未证明成功率提升。测试含真实训练循环：关闭 BC/critic，在解析动力学和未见状态上，贪心执行终点距离从 0.1152 m 降至 0.0355 m。这只验证梯度与部署动作能起作用，不证明接触模型正确。

## 先在现有训练环境上跑一个任务

沿用已验收的 GPU、LIBERO、VLM 环境，不要为了本单重装 CUDA/ROCm 的 torch。世界模型/head 本身只依赖 torch 与 numpy；VLM 采集需要完整 checkpoint 的原生运行时、processor 和 peft。

```bash
git fetch origin
git switch bptt-libero-pilot-20261026
# 以下路径改为训练机已有路径。CKPT 必须是完整部署目录，含 decision_deployment.py。
export CKPT=/path/to/epoch03/checkpoint-restored
export SCHEME=/path/to/original/scheme.json
export BDDL_DIR=/path/to/bddl_files/libero_spatial
export INIT_DIR=/path/to/converted_init/libero_spatial
export TASK=pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate
export RUN=runs/bptt/pilot01
mkdir -p "$RUN"
```

示例任务名若在该目录不存在，选择现有、BC 有成功记录的单一 On/In 抓放任务。当前 13 维状态缺物体姿态/速度、关节和多物体上下文，不能对 40 任务混训。目标移动超过 2 cm 会明确报错；可移动盘子被撞开等情况需要更稳定的试验任务或扩展状态，不能忽略异常继续记成绩。

**1. 独立校准集，使用 init 0–9。** 先采两集核对图像、动作、接触与官方成功；检查通过后可用新的文件名扩到 10 集。下列命令直接采 10 集，若只冒烟把 episodes 改成 2、out 改名。

```bash
python rl/collect_transitions.py --ckpt "$CKPT" --scheme "$SCHEME" \
  --bddl-dir "$BDDL_DIR" --init-dir "$INIT_DIR" --tasks "$TASK" \
  --goal-offset 0 0 0 --init-offset 0 --episodes 10 --max-steps 300 \
  --out "$RUN/calibration.npz"

python rl/calibrate_bptt_goal.py --data "$RUN/calibration.npz" --out "$RUN/goal.json"
```

校准只读官方成功终止状态，至少两个不同初态成功才给出 offset；成功落点 P95 分散超过 3 cm 会拒绝。失败时先查看 BC 是否正确加载、任务是否合适、代理目标能否用一个点表达；不要靠放宽阈值绕过。零 offset 这批只用于校准，不直接拿来训练奖励策略。检查 `goal.json` 的 object/target、成功样本数、offset 和分散度；它仍然是代理距离目标，最终以官方成功谓词计分。

**2. 动力学数据，使用 init 10–29，与校准集分开。**

```bash
python rl/collect_transitions.py --ckpt "$CKPT" --scheme "$SCHEME" \
  --bddl-dir "$BDDL_DIR" --init-dir "$INIT_DIR" --tasks "$TASK" \
  --goal-calibration "$RUN/goal.json" --init-offset 10 --episodes 20 \
  --max-steps 300 --out "$RUN/bc_data.npz"

python rl/world_model.py train --data "$RUN/bc_data.npz" --scheme "$SCHEME" \
  --out "$RUN/wm.pt" --epochs 100 --batch-size 256 --hidden 256 --layers 3 \
  --n-models 5 --split-by episode --val-frac 0.2 --seed 0

python rl/world_model.py eval --data "$RUN/bc_data.npz" --scheme "$SCHEME" \
  --ckpt "$RUN/wm.pt" --horizons 1 8 32 --n-rollouts 128 --report "$RUN/wm_eval.json"
```

先看 `wm_eval.json` 的 `p1.status` 及理由。`not_ready` 表示独立接触/移动物体证据不足，不能当作通过或直接判算法无效；`fail` 需检查模型误差或动作依赖。H32 至少需两个独立验证 episode、16 个完整窗口，且接触/移动子集不应被大量静止状态掩盖。eef <30 mm、obj <50 mm 是这次 pilot 的试验标准，不是普适理论保证；H8 好而 H32 不好时，应保留结论并缩短试验范围，不能把 H8 成绩改报为 H32。

**3. 先训相同输入的 BC head，再做短 BPTT。**

```bash
python rl/mbrl_jev.py bc --data "$RUN/bc_data.npz" --scheme "$SCHEME" \
  --world-model "$RUN/wm.pt" --out "$RUN/head_bc.pt" --epochs 30 --batch-size 256

python rl/mbrl_jev.py train --data "$RUN/bc_data.npz" --scheme "$SCHEME" \
  --world-model "$RUN/wm.pt" --init "$RUN/head_bc.pt" --out "$RUN/head_bptt.pt" \
  --steps 1000 --horizon 8 --batch-size 128 --bc-coef 0.1 \
  --action-mode hard_ste --model-mode sample --uncertainty-coef 1.0
```

检查 `head_bptt_report.json` 的有限回报、policy_grad 和 BC 损失；非零梯度或想象回报变好不算任务提升。输出文件为 `head_bptt_final.pt`。确认模型在更长 horizon 上可靠、且实际仿真有收益后，另建运行目录尝试 H32；本单不直接安排 20000 步长训练。

**4. 留出 init 40–49，两个 head 在同一清单上贪心评测。**

```bash
OFFSET=$(python -c 'import json,sys; print(" ".join(map(str,json.load(open(sys.argv[1]))["goal_spec"]["goal_offset"])))' "$RUN/goal.json")
for POLICY in head_bc head_bptt_final; do
  python rl/mbrl_jev.py eval --head "$RUN/$POLICY.pt" --scheme "$SCHEME" \
    --bddl-dir "$BDDL_DIR" --init-dir "$INIT_DIR" --tasks "$TASK" \
    --goal-offset $OFFSET --init-offset 40 --episodes 10 --max-steps 300 \
    --out "$RUN/${POLICY}_eval.json"
done
```

这里预留 50 个初态；若实际 init 文件更少，先重新规划互不重叠的校准/训练/补采/测试区间，不能循环取模充数。评测会按 UID 拒绝已用于校准、WM/head 训练或验证选择的用例。只有 10 个测试初态时，只作小规模可行性对照，不据此宣称稳定普适收益；后续独立种子实验另行安排。多次据这 10 集选模型后，它们就是验证集，最终报告还需新的测试用例。

**5. 如策略偏离原数据，补采 init 30–39，再重新拟合模型。**

```bash
python rl/collect_transitions.py --head "$RUN/head_bptt_final.pt" --scheme "$SCHEME" \
  --bddl-dir "$BDDL_DIR" --init-dir "$INIT_DIR" --tasks "$TASK" \
  --goal-calibration "$RUN/goal.json" --init-offset 30 --episodes 10 --epsilon 0.05 \
  --max-steps 300 --out "$RUN/onpolicy_data.npz"

python rl/merge_shards.py "$RUN/bc_data.npz" "$RUN/onpolicy_data.npz" --out "$RUN/round1_data.npz"
```

下一轮 world_model 用新数据重新训练/验证，再配套训练 BC/head，输出到新目录。不要拿旧 wm.pt 的切分去解释新数据，也不要复用最终测试初态补训练数据。这是人工分轮交替更新，不是 SuperMimic 的完整在线训练器。

请先回传 `code_checks.json`、校准/采集的 `.meta.json`、`goal.json`、`wm_eval.json`、两个 head 的逐集 eval 和代表性视频，以及这轮实际命令/代码提交/环境版本。反馈重点是：目标是否合理、接触附近模型是否可靠、BPTT 是否改善同一组官方成功判定；不要只报 loss 或 dD/da。

方法参考：[SuperMimic 论文](https://arxiv.org/pdf/2610.28480)、[Uni-SuperMimic 独立下游复现](https://github.com/Motphys/Uni-SuperMimic)。论文的动作跟踪结果不直接证明 LIBERO 物体交互可行。[当前 BC 发布证据](https://huggingface.co/KagUYa66/JB1/tree/64bc980316b41a2fc5b4ebca5174a3474778c701/decision-v3-bc-epoch03-step32754-pro-audited-compact-20261023)。
