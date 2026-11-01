# JevBot：有真实物体运动的失败恢复片段诊断

给 Zeyu / 训练方，2026-11-01。代码分支：[wm-motion-diagnostic-20261101](https://github.com/AIGeeksGroup/MatildaJevBot/tree/wm-motion-diagnostic-20261101)，基于 `933bdb11`。使用新的 checkout 和 RUN，保留已有数据、模型、审计和 BC head。

本轮只回答：**现有13维状态的小模型能否拟合训练失败恢复片段中的真实物体运动，同时避免在静止窗口虚构运动？** 先不增加普通训练 epoch，不采集新数据，不改算法，也不启动 BPTT。init40–49继续封存。

## 为什么更换诊断片段

上一轮固定的 episode25 前128步几乎没有物体运动：其 H8 Object 保持状态基线约 **0.56 mm**，三个模型约 **6.06/6.44/6.88 mm**。EEF 虽已能明显拟合，这个近静止片段不能证明物体运动动力学已经解决，也不足以确认缺速度或关节状态。

本轮只检查冻结 TRAIN 数据，已找到三个不同物理 case 的失败恢复前缀，物体确实发生运动，因此无需引入成功轨迹或任意滑动窗口。旧近静止片段保留为已有负对照，本轮不默认重跑。

当前数据库存中预期选中的三个前128步片段如下。最终以新生成的 `cohort.json`、子 plan、数据哈希为准；这些统计来自训练数据，不使用验证误差。

| 原 episode / init | rollout UID 前缀 | >1mm物体运动决策数 | 相对初态最大物体位移 | H8 Object保持状态基线 |
|---|---|---:|---:|---:|
| 23 / 21 | `f038e60f` | 20 | 185.05 mm | 56.58 mm |
| 34 / 18 | `9f0e83c0` | 15 | 317.35 mm | 75.74 mm |
| 51 / 13 | `95d21c96` | 14 | 325.64 mm | 78.43 mm |

三段分别来自不同物理 case，每段128个决策，phase0/1/2均为3/2/123。它们仍属于失败恢复协议；运动可能包含抓取、碰撞、掉落等，应查看轨迹，不能仅凭位移大小称为成功操控。

## 固定协议与边界

- 只使用已发布的 `merged.npz`、原 case plan、scheme 和 `wm_none.pt`。参考 checkpoint 约束数据身份、动作契约和原16/4物理case划分，不为诊断模型提供初始化权重。
- plan 只考虑 TRAIN 中失败且包含 phase1、phase2 的恢复 rollout；取每条 rollout 的前128步。物体每决策位移阈值为1 mm，至少8个运动决策，最大物体位移至少20 mm。
- 合格片段按运动决策数降序、物体路径长度降序、rollout UID排序，选取三个不同物理 case。不按验证误差选样；不足三个合格case就报告覆盖不足，不从验证集补、不临时降低阈值。
- 每个片段各训练一个独立模型，固定 `none`、seed0、从头初始化、各1000次更新，合计3次小拟合。不是用三个case联合训练一个世界模型，也不是默认跑多历史、多seed组合。
- 算法和预算与上一轮受限拟合相同：13维状态、当前动作、残差模型、H1加H8自回归损失、固定目标anchor。checkpoint只按该片段的fit目标从记录节点中选择；验证只做终局报告。
- 每个模型的 `other_train_cases` 排除其整个fit物理case；原验证case保持不变。其他case只用于诊断报告，不参与片段或权重选择。
- 运动分层仅用于选样和计分，不作为模型的未来输入。现有数据没有机器人关节位置/速度，不构造不存在的观测字段。

## 1. 固定 cohort 与 CPU 冒烟

在新分支仓库根目录执行。沿用现有 Python 和数据，无需启动 LIBERO 仿真，也无需为这次小诊断排长 GPU 队列。若改用完整证据包，将 INPUT 改为包内 `offline-audit-v2/pilot01`，SCHEME 改为包内 `offline-audit-v2/inputs/scheme.json`。

```bash
export PY=/shared/yue/jevbot-libero-20261010/rl-venv/bin/python
export INPUT=/shared/yue/jevbot-history-recovery-20261030/runs/pilot01
export SCHEME=/shared/yue/jevbot-decision-v3-20261018/evaluation-inputs/scheme.json
export RUN=/shared/yue/jevbot-motion-fit-20261101/runs/pilot01
mkdir -p "$RUN"

"$PY" rl/motion_fit.py plan \
  --data "$INPUT/merged.npz" --scheme "$SCHEME" \
  --case-plan "$INPUT/case_plan.json" \
  --reference-checkpoint "$INPUT/wm_none.pt" \
  --out-dir "$RUN/plans" --case-count 3 --max-steps 128 \
  --movement-mm 1 --min-moving-steps 8 --min-excursion-mm 20

"$PY" rl/motion_fit.py run \
  --data "$INPUT/merged.npz" --scheme "$SCHEME" \
  --case-plan "$INPUT/case_plan.json" \
  --reference-checkpoint "$INPUT/wm_none.pt" \
  --cohort "$RUN/plans/cohort.json" --out-dir "$RUN/smoke" \
  --steps 3 --batch-size 128 --hidden 128 --layers 2 --lr 1e-3 \
  --rollout-coef 1 --position-weight 10 --eval-every 1 \
  --device cpu --threads 2
```

plan目录包含冻结的 `cohort.json` 和每个片段的子plan。检查完整 rollout/case UID、前缀行范围、运动覆盖、phase计数及 source hashes。不得手改已有plan；更换数据或选样规则时使用新RUN。`--max-steps`限制拟合数据长度，`run --steps`是每个独立模型的优化器更新次数。

冒烟仅确认入口、数据绑定、分层、历史与报告落盘，不用3次更新判断科学效果。PT读取使用 `weights_only=True`；CPU离线检查不读取 W&B key。

## 本地实测：交付前补充

最终代码已通过14个测试套件、**137项检查**；固定cohort、三个独立模型各1000次更新也已在本地CPU两线程执行完成，未连接W&B。本地记录见 [MOTION_FIT_CPU_VALIDATION.json](MOTION_FIT_CPU_VALIDATION.json)，包含源文件哈希、数据/cohort身份、fit及其他训练/验证case的分层结果。训练机可先读取这些结果，需要复现时再执行下面的同预算命令，无需排长GPU队列。

以下是每个模型在自己训练片段上的H8 RMS，单位mm；每格为 learned / persistence，均为训练误差：

| 原 episode / init | all EEF | all Object | moving Object | stationary Object |
|---|---:|---:|---:|---:|
| 23 / 21 | 62.65 / 341.50 | 31.53 / 56.58 | 53.89 / 119.77 | 21.11 / 0.065 |
| 34 / 18 | 29.61 / 214.90 | 20.89 / 75.74 | 35.01 / 177.62 | 16.15 / 0.067 |
| 51 / 13 | 32.22 / 168.12 | 22.44 / 78.43 | 38.68 / 188.26 | 17.19 / 0.290 |

三个模型任务耗时分别约8.95、8.66、8.34秒，合计约26.0秒，包含各自终局评测和轨迹导出，不含外层进程启动；期间同时运行回归检查。不同机器会变化，未测GPU时间。每个模型保持固定seed0、1000次更新，并仅按自己的fit目标选择权重。

这个先导结果支持小模型在训练数据上学到一部分非零物体运动；同时，近静止窗口仍有明显虚构运动，不能只看all Object小于50mm就宣称问题解决。case21的all EEF及moving Object也仍较高。三个独立训练片段的结果不能证明共享世界模型或跨case泛化可用，更不能触发BPTT。下一步应先检查最差近静止窗口及联合损失/运动辨别，再按下一节条件决定是否做Object-only H1隔离诊断，避免直接把原因确定为缺速度或关节状态。

## 2. 正式小预算运行

需要训练机复现时，冒烟通过后，同一cohort做三个独立的13D无历史模型，各1000次更新，seed0。CPU足以执行此类小诊断；实际耗时按本轮记录回传。

```bash
"$PY" rl/motion_fit.py run \
  --data "$INPUT/merged.npz" --scheme "$SCHEME" \
  --case-plan "$INPUT/case_plan.json" \
  --reference-checkpoint "$INPUT/wm_none.pt" \
  --cohort "$RUN/plans/cohort.json" --out-dir "$RUN/formal" \
  --steps 1000 --batch-size 128 --hidden 128 --layers 2 --lr 1e-3 \
  --rollout-coef 1 --position-weight 10 --eval-every 100 \
  --device cpu --threads 2
```

本轮不开放上下文/seed组合扩展。若后续确需状态差分或多seed，单独记录下一轮问题、固定plan和预算，再做对照，不在本轮结果中混入额外任务。

## 3. 可选 W&B 监控

仅用新的 wandb2 文件并经 `wandb_credentials.py` 加载，不回退旧key或旧环境凭据。将新文件安全放在训练机上；只在命令中传文件路径，不传token内容。

需要 W&B 时，以下命令替代上一节正式离线命令，两者选择其一，避免重复预算。默认run前缀为 `wm-motion-fit`，各片段分别有独立run；记录训练历史与终局分层，不只写summary。

```bash
export JEVBOT_WANDB_KEY_FILE=/secure/path/wandb2.txt

"$PY" rl/motion_fit.py run \
  --data "$INPUT/merged.npz" --scheme "$SCHEME" \
  --case-plan "$INPUT/case_plan.json" \
  --reference-checkpoint "$INPUT/wm_none.pt" \
  --cohort "$RUN/plans/cohort.json" --out-dir "$RUN/formal_wandb" \
  --steps 1000 --batch-size 128 --hidden 128 --layers 2 --lr 1e-3 \
  --rollout-coef 1 --position-weight 10 --eval-every 100 \
  --device cpu --threads 2 \
  --wandb-project jevbot-training \
  --wandb-entity zhy1780-university-of-electronic-science-and-technology- \
  --wandb-api-key-file "$JEVBOT_WANDB_KEY_FILE"
```

开始时回传实际 job ID、RUN、源码commit和各run链接，离线运行则明确说明。保留stdout/stderr和本地history，W&B展示异常时仍可复核已运行的更新数。

## 4. 必须区分运动与静止窗口

对每个H1/H8窗口，根据该窗口内真实物体每步位移分层：

- `moving`：窗口内至少一步物体位移超过1 mm。
- `stationary`：物体运动可读，窗口内没有一步超过1 mm。

物体状态不可读的窗口不归入moving或stationary，报告另列 `motion_unknown_windows`；当前发布数据的该计数为0。选样阈值 `--movement-mm` 与评分分组用途不同，默认均为1mm；评分的moving定义固定为1mm，改变选样阈值不会自动改变评分定义。
- `all`：所有合格窗口。

这些是计分分组，不是互相独立的新case。每组都报告窗口数与物理case数，并在完全相同窗口/掩码上比较 learned 和 persistence。`summary.json` 与指标CSV应列出 fit 的 all/moving/stationary H1/H8 EEF、Object绝对RMS及 **learned减persistence的mm差值**；负值表示改善，正值表示更差。保持状态基线接近0时不要只报误差比值。

同时保留其他训练case和原验证case的终局结果；不要用一个片段的模型替另一个片段评分后冒充共同训练的模型，也不要把三个独立模型的分数合成“新世界模型已通过gate”。完整报告保留成功/失败、接触、恢复等已有分层。

## 5. 下一步如何决策

- 运动窗口的物体误差明显优于保持状态，且静止窗口没有新增明显漂移：说明小模型可以在这些训练片段拟合非零物体变化；仍需检查其他case和稳定性，不能宣称已具备可靠世界模型。
- all指标改善但moving仍差，或stationary明显差于保持状态：先查看窗口和预测轨迹，调查模型是否忽略运动或虚构运动，不能只看平均误差小于50 mm。
- 若真实运动片段的Object连H1也拟合不好，下一步才做小型object-only H1隔离诊断，检查输入、目标、尺度和优化，不先把根因确定为缺少关节/速度。
- 若H1好而H8明显漂移，再设计多步稳定性对照。若三个片段表现不一致，先解释差异，再决定是否追加一个明确的对照。

不因单片段拟合或简单动作敏感性就称动作因果关系已验证。此诊断的生产gate为 `not_evaluated`，不启动BPTT，也不产生视觉VLA/LIBERO-Pro成功率。

## 6. 回传与实际交付

回传源码commit、实际命令、job/设备、每个片段UID和caseUID、原数据/参考权重/方案哈希、cohort及子plan、各模型checkpoint与报告、history、总summary、指标CSV、最差运动/静止窗口和相应预测轨迹或可复现数组、stdout/stderr、各任务实际耗时和本轮检查结果。

打包时附 `MANIFEST.sha256`，保留原数据和权重哈希，凭据、token、netrc不进入包。**实际上传到可访问的 GitHub Release 或 HF，给出下载链接、字节数、SHA-256**；仅训练机 `/shared/...` 或Mac `/Users/...` 本地路径不算完成交付。保留旧结果，使用新目录和新包名。
