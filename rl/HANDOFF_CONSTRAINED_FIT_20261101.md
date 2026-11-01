# JevBot：训练失败片段的受限拟合诊断

给 Zeyu / 训练方，2026-11-01。代码分支：[wm-constrained-fit-20261101](https://github.com/AIGeeksGroup/MatildaJevBot/tree/wm-constrained-fit-20261101)，基于已完成离线审计的 `f3a0b206`。使用新的 checkout 和 RUN 目录，保留上一轮数据、权重、审计结果与成功 BC head。

本轮只在既有训练失败轨迹上做小规模诊断，比较同预算下的无历史、上一动作和因果状态差分。它不采集新数据，不训练 BC 或策略，不启动 BPTT，也不产生新的 LIBERO-Pro 成功率结果。init40–49 继续封存。

## 为什么先做这个

上一轮两组 H8 验证集 case-equal EEF/Object RMS 是 **245.56/73.92** 和 **242.97/77.97 mm**。H1 EEF 已有 **61.05/58.66 mm** 误差，不能只解释为长展开累积。

训练失败段本身也未拟合好：none / prev_action 的训练失败子集 H8 为 **84.61/47.34**、**97.86/60.13 mm**；验证失败子集为 **288.35/83.70**、**284.89/89.93 mm**。本轮先判断一段已有训练失败轨迹能否在受限预算内拟合，再决定后续该查表示、覆盖还是优化。单轨迹拟合成功只能说明能拟合这个片段，不能证明当前状态充分或可以推广。

## 数据与模型约束

- 使用上一轮 `merged.npz`、原 case plan、scheme 和已评测的 `wm_none.pt`。参考 checkpoint 用于核对数据身份、冻结划分和动作契约；各诊断模型从头初始化，不沿用上一轮权重。
- plan 固定一条训练集失败 rollout 的完整前缀，记录完整 rollout/case UID、所选行、数据与方案哈希。所有组、所有 seed 使用同一份 plan。
- 拟合片段最长128个决策。正式命令中的1000是优化器更新次数，不是1000个 episode 或1000个 epoch。
- `fit` 是被选择的训练片段；`other_train_cases` 排除该片段所属的整个物理 case；`validation` 保持原4个物理 case。相同 case 的其他 rollout 不算独立验证初态。
- 每组使用同一网络宽度、层数、优化器、损失和更新预算。新增输入会改变首层参数及初始化序列，相同 seed 不代表逐项相同的权重。
- 状态仍为13维物理状态，输出仍为13维状态增量。`prev_action` 加入上一决策真实执行的7维动作；`state_delta` 加入上一决策的 **ΔEEF xyz、Δ夹爪开度、ΔObject xyz，共7维**。这是每决策变化量，不是 m/s 或角速度，也不包含固定目标差分和 rotvec 差分。
- state delta 只使用当前及此前可用的状态。窗口内部展开后，历史由模型预测更新；不能将未来真实状态差分喂回模型。真实 episode/reset 或无效历史处清零，无效状态维度的变化量置零。
- 现有 NPZ 没有关节位置/速度字段，不能凭空构造“加入机器人关节状态”的对照。需要采集额外字段时另写采集方案。

## 1. 环境、固定 plan 和 CPU 冒烟

在新分支仓库根目录执行，沿用已有 mc2 Python，无需启动 LIBERO 仿真。以下 INPUT 路径来自上一轮 job；若使用下载的完整证据包，替换为包内 `offline-audit-v2/pilot01` 和 `offline-audit-v2/inputs/scheme.json`。

```bash
export PY=/shared/yue/jevbot-libero-20261010/rl-venv/bin/python
export INPUT=/shared/yue/jevbot-history-recovery-20261030/runs/pilot01
export SCHEME=/shared/yue/jevbot-decision-v3-20261018/evaluation-inputs/scheme.json
export RUN=/shared/yue/jevbot-constrained-fit-20261101/runs/pilot01
mkdir -p "$RUN"

"$PY" rl/constrained_fit.py plan \
  --data "$INPUT/merged.npz" --scheme "$SCHEME" \
  --case-plan "$INPUT/case_plan.json" \
  --reference-checkpoint "$INPUT/wm_none.pt" \
  --episode-uid 0d60b84c3654a6fe5ac28d0db1a8e3cefb5dc48b641b81bcedee413b10961c89 \
  --max-steps 128 --out "$RUN/fit_plan.json"

"$PY" rl/constrained_fit.py run \
  --data "$INPUT/merged.npz" --scheme "$SCHEME" \
  --case-plan "$INPUT/case_plan.json" \
  --reference-checkpoint "$INPUT/wm_none.pt" \
  --plan "$RUN/fit_plan.json" --out-dir "$RUN/smoke" \
  --contexts none prev_action state_delta --seeds 0 \
  --steps 3 --batch-size 128 --hidden 128 --layers 2 --lr 1e-3 \
  --rollout-coef 1 --position-weight 10 --eval-every 1 \
  --device cpu --threads 2
```

这个 UID 是现有数据中的训练失败恢复 rollout：原 episode25，300个决策，phase0/1/2分别为3/2/295。本命令固定使用它的前128步，包含3步正常动作、2步扰动和123步恢复；实际行范围以生成的 plan 为准。不要按验证集误差重新挑片段，不手改 plan；如果原始数据发生变化，使用新的 RUN 和 plan。

冒烟只检查数据绑定、历史、训练/评测入口、落盘和数值有限性，不用3步拟合结果判断方法是否有效。CPU 检查不读取 W&B key。

本地交付检查已完成：12个测试套件、**122项检查全部通过**，包括因果历史、固定case留出、fit-only选权重、凭据异常脱敏、最终历史行和轨迹导出。可用 `"$PY" rl/run_bptt_checks.py --report "$RUN/code_checks.json"` 在训练机复核。下面的默认1000次更新预算也已在本地真实数据上跑完；如只需查看本轮诊断结论，可先阅读 [CPU验证记录](CONSTRAINED_FIT_CPU_VALIDATION.json)，无需排队等待新的全量实验。

同一个训练失败case的前128步、seed0、从头初始化，H8 case-equal RMS如下，单位mm：

| 模型 | fit EEF/Object | validation EEF/Object | 本机CPU耗时 |
|---|---:|---:|---:|
| none | 28.43 / 6.06 | 453.11 / 158.88 | 8.83秒 |
| prev_action | 26.47 / 6.44 | 411.03 / 143.42 | 8.93秒 |
| state_delta | 29.00 / 6.88 | 355.96 / 137.19 | 9.45秒 |
| 同窗口保持状态基线（fit） | 211.45 / 0.56 | — | — |

三次任务合计约27.2秒，包含各自终局评测与轨迹导出，使用本机CPU两线程，期间同时运行回归检查；其他机器耗时会变化，未测GPU时间。本地运行未连接W&B。

这说明13维模型已能明显拟合该片段的EEF变化；但物体几乎不动，三个模型的物体误差仍差于保持状态基线，不能宣称物体动力学已解决。仅一个case、一个seed的结果也不能证明状态充分。独立case仍很差；这里从头仅拟合128行，不能与此前使用全部训练case的世界模型直接比较方法退化。后续应优先在其他已有训练失败片段上检查稳定性和物体运动覆盖，再决定是否增加观测字段，不按验证错误挑拟合片段。

## 2. 正式小预算诊断

需要远端复现时，冒烟通过后，同一份 plan 做3组、每组1个 seed、各1000次更新。下面使用已验证足够快的 `cpu`；可在已有 ROCm/CUDA 环境改为 `cuda`，保持其余预算和超参数不变。

```bash
"$PY" rl/constrained_fit.py run \
  --data "$INPUT/merged.npz" --scheme "$SCHEME" \
  --case-plan "$INPUT/case_plan.json" \
  --reference-checkpoint "$INPUT/wm_none.pt" \
  --plan "$RUN/fit_plan.json" --out-dir "$RUN/formal" \
  --contexts none prev_action state_delta --seeds 0 \
  --steps 1000 --batch-size 128 --hidden 128 --layers 2 --lr 1e-3 \
  --rollout-coef 1 --position-weight 10 --eval-every 100 \
  --device cpu --threads 2
```

训练目标固定为 H1 加 H8 自回归损失，checkpoint 按 **fit 片段目标**从记录的评测节点中选择。上述命令记录初始化、step1、每100次更新及最终节点。验证集只在结束时报告，不参与拟合、checkpoint选择或片段选择。各组必须报告已完成更新数、最优 fit 目标对应步数及实际耗时，不用第1000步末值替代最优权重结果。报告中的耗时包含最终评测，不能直接视为纯训练时间。

正式预算是3次拟合，不默认扩为9次。若结果提示某个历史特征可能有收益，再用新 RUN、同一 plan 和 `--seeds 0 1 2` 检查稳定性，明确这是额外预算。不要根据单 seed 的细小差距宣称状态表示已经解决。

## 3. 可选 W&B 监控

只用新的 `wandb2` 文件，由 `wandb_credentials.py` 加载。训练机将新文件安全放置后设置路径；不要将 token 本身写进命令、源码、日志或归档，也不回退旧环境凭据。

正式 run 若需 W&B，使用下面的完整命令替代上一节的离线正式命令，两者选择其一，避免将同一正式预算重复跑两遍。每个 context/seed 使用独立 run，记录训练过程历史和最终结果；不是只写 summary。

```bash
export JEVBOT_WANDB_KEY_FILE=/secure/path/wandb2.txt

"$PY" rl/constrained_fit.py run \
  --data "$INPUT/merged.npz" --scheme "$SCHEME" \
  --case-plan "$INPUT/case_plan.json" \
  --reference-checkpoint "$INPUT/wm_none.pt" \
  --plan "$RUN/fit_plan.json" --out-dir "$RUN/formal_wandb" \
  --contexts none prev_action state_delta --seeds 0 \
  --steps 1000 --batch-size 128 --hidden 128 --layers 2 --lr 1e-3 \
  --rollout-coef 1 --position-weight 10 --eval-every 100 \
  --device cpu --threads 2 \
  --wandb-project jevbot-training \
  --wandb-entity zhy1780-university-of-electronic-science-and-technology- \
  --wandb-api-key-file "$JEVBOT_WANDB_KEY_FILE"
```

不设置 `--wandb-project` 时保持离线运行。回传开始消息时给出实际 job ID、RUN 目录和各 W&B run 链接；目前没有这些记录就不能称为已启动。

默认每组有13条历史：初始化、step1、每100次更新及step1000，共12个训练记录节点，再加step1001的最终H1/H8指标。step1001仅是结果记录，不是额外一次优化更新。本地 `history.jsonl` 与在线历史都包含最终结果，监控可显示拟合目标和独立验证H8指标。

## 4. 如何看结果

每组会保存 checkpoint、`history.jsonl` 和报告，总表为输出目录的 `summary.json`。检查三类 split 上 H1/H8 的 EEF/Object case-equal RMS，以及使用完全相同窗口和掩码的 persistence 基线。拟合片段的结果是训练误差；只有一个物理 case，不能当作独立测试成绩。

每组还自动导出 `worst_windows.csv` 与6份 `worst_{split}_h{1|8}.npz`，分别包含三个split上H1/H8最差的至多10个完整窗口。NPZ包括起始行、初始状态/上下文、动作、预测、真值、mask、phase及case/rollout UID，可直接画轨迹；窗口排序只用于终局检查，不参与选择checkpoint。

- 若 fit 片段本身仍明显拟合不好，先检查最差窗口、目标、尺度、容量和优化行为；还不能仅据此确认缺失某个状态字段。
- 若 fit 片段拟合良好，其他训练 case 或验证仍差，支持进一步调查状态可观测性、覆盖和泛化。把状态差分变好作为线索，不能当作“已证明速度是根因”。
- 若 H1 可靠、H8明显漂移，再针对多步训练与稳定性设计下一次对照。
- 若新增历史只在一个 seed 或一个片段上变好，先检查稳定性和其他训练失败片段，保持原验证口径。不要把其他训练 case 的结果当成新的盲测结果。

本脚本是诊断工具，不输出工程 P1 通过证明，不放宽原 H8 gate，也不自动触发 BPTT。既有验证集已用于多轮开发，init40–49继续封存。

## 5. 交付与归档

开始时回传：源码 commit、job ID、RUN、计划使用的设备、上下文组与 seed、固定 fit rollout/case UID，以及 W&B 链接或“离线运行”。

完成时回传：

- `fit_plan.json`、每组 checkpoint/报告/`history.jsonl`、总 `summary.json`、stdout/stderr、实际命令及各组耗时。
- 使用的 data/scheme/case-plan/reference-checkpoint 哈希，源码 commit，以及检查结果；不要把“96/96”之类旧测试数直接沿用为本轮结果。
- 三个 split 的 learned/persistence H1/H8 表、拟合目标曲线、最差 fit 窗口及对应 EEF/Object 轨迹图或可复现数组。
- 归档的 `MANIFEST.sha256`。把结果包实际上传到有权限的 GitHub Release 或 HF，回复可下载链接、字节数、SHA-256；仅 `/Users/...` 或 `/shared/...` 本地路径不算完成交付。

原数据和旧权重不覆盖；若归档包含数据或原始参考权重，保留现有文件哈希。任何凭据文件、环境 token、netrc 都不进入结果包。
