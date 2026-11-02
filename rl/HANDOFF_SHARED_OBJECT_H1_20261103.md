# JevBot：共享 Object-H1 跨 case 可预测性检查

给 Zeyu / 训练方，2026-11-03。交付分支：[shared-object-h1-20261103](https://github.com/AIGeeksGroup/MatildaJevBot/tree/shared-object-h1-20261103)。请使用新 checkout 和 RUN，保留已有数据、权重和调查结果。

这轮一起回答一个更直接的问题：**在真正共享训练、按物理 case 留出的条件下，现有状态能否预测下一步物体位移；已有的因果状态差分是否提供额外预测信息？** 研究阶段按固定计划推进，先核对输入，再运行矩阵，最后复核并交付。

## 本轮为何改为共享训练

上一轮33个诊断任务主要是单prefix拟合。去掉H8项改善了运动窗口的一步误差，单独训练Object没有稳定消除静止假运动；延长单prefix拟合改善了训练段，却没有改善其他case。这些结果不能代替共享模型的跨case评测，也没有证明缺少关节或速度信息。

本轮使用已有16个TRAIN物理case做两个固定fold，每个模型训练8个case、评测另外8个case。原4个validation开发case不参与预测、评分、选样或权重选择；加载原文件做身份校验不等于对这些case运行模型。init40–49保持封存。

## 固定模型与配对对照

每个fold、每个seed训练一对模型，共 **2 folds × 3 seeds × 2 arms＝12次共享拟合**。

| 对照臂 | 模型实际输入 | 目的 |
|---|---|---|
| `zero_history` | 当前13维状态＋当前7维动作＋7个恒零通道 | 相同架构的无历史对照 |
| `causal_delta` | 当前13维状态＋当前7维动作＋7维因果状态差分 | 检查已有历史是否提供额外预测信息 |

两臂均为27维输入、hidden128、两层隐藏网络、3维Object增量输出；最后输出层都零初始化，初始物理预测就是保持物体位置不变。每对共享相同初始参数、样本索引序列和该fold的预处理参数。不能拿旧20维输入模型直接替代新的零历史对照。

因果差分固定为上一决策的 ΔEEF xyz、Δ夹爪开度、ΔObject xyz，共7维；它是每决策变化量，不是 m/s、角速度或真实关节速度。只使用当前及此前观测；真实episode/reset或无效历史处不借用另一条rollout，即使两条rollout属于同一物理case。

仅输入特征做标准化，统计只来自该fold训练行。两臂共享统计，控制臂额外7维在标准化后仍强制为0，无效历史在标准化后置0。目标保持原始米单位的 `next_object_xyz - current_object_xyz`，不对目标减均值；否则零输出就不再对应保持状态基线。

这是Object-H1诊断模型，不预测EEF或完整13维状态，不作H8展开，不接入BPTT，也不产生P1或策略成功率结论。当前协议同时改变了共享训练覆盖、输入数值处理、输出目标和初始化，不能把相对旧单prefix模型的变化单独归因于其中一项。

## 阶段一：冻结输入和两个物理case fold

沿用原调查工作包的G0/G1：原16个TRAIN case按 `sha256('wm-workpack-20261102:' + case_uid)` 排序，前8个为G0、后8个为G1；fold0训练G0、留出G1，fold1相反。case的所有rollout跟随case，不能按行随机切分。

参考checkpoint使用上一轮已评测的 `wm_none.pt`，用于核对数据身份、scheme和原TRAIN/validation划分，不用于初始化新模型。数据身份固定为 `e73f16b89969df99b0f67fd83f7bed27904d4bf3aecbd69f2aca5a942a6e2ef2`，merged文件SHA-256为 `1a18d3842b258c8198bc3720d33e6f747f5b00cd6c9165d9a62e5e558091bd5e`。

沿用现有Python和数据，无需LIBERO仿真或新采集。若使用原始证据包，将INPUT改为 `offline-audit-v2/pilot01`，SCHEME改为 `offline-audit-v2/inputs/scheme.json`。原包为 `JevBot_WM_offline_audit_evidence_v2_20261101.tar.gz`，SHA-256：`f7434bad3dd6b5fa29d17edd6825b8e7e4eac2914a9828a91fd248f616e72d80`。

```bash
export PY=/shared/yue/jevbot-libero-20261010/rl-venv/bin/python
export INPUT=/shared/yue/jevbot-history-recovery-20261030/runs/pilot01
export SCHEME=/shared/yue/jevbot-decision-v3-20261018/evaluation-inputs/scheme.json
export RUN=/shared/yue/jevbot-shared-object-h1-20261103/runs/pilot01
mkdir -p "$RUN"

"$PY" rl/shared_object_h1.py plan \
  --data "$INPUT/merged.npz" --scheme "$SCHEME" \
  --case-plan "$INPUT/case_plan.json" \
  --reference-checkpoint "$INPUT/wm_none.pt" \
  --out "$RUN/shared_plan.json"
```

plan固定输入哈希和fold归属。请核对每fold为8个训练case、8个留出case，原4个开发case不在其中。已有plan不手改；数据或协议变化时创建新RUN。PT读取使用 `weights_only=True`，NPZ使用 `allow_pickle=False`。

## 阶段二：CPU冒烟与正式配对矩阵

先用fold0、seed0验证两臂入口、历史边界、标准化、零初始化、计分与落盘。这个小预算只用于实现验证。

```bash
"$PY" rl/shared_object_h1.py run \
  --data "$INPUT/merged.npz" --scheme "$SCHEME" \
  --case-plan "$INPUT/case_plan.json" \
  --reference-checkpoint "$INPUT/wm_none.pt" \
  --plan "$RUN/shared_plan.json" --out-dir "$RUN/smoke" \
  --folds fold0 --seeds 0 --arms zero_history causal_delta \
  --steps 3 --batch-size 128 --hidden 32 --layers 2 --lr 1e-3 \
  --eval-every 1 --device cpu --threads 2
```

正式矩阵固定每个模型3000次优化器更新，case-balanced batch128、Adam lr1e-3，使用相同fold计划。输入和目标中的未来真值只作监督与计分，不作为额外输入。采样按训练case平衡，留出评分仍使用其自然窗口分布和case等权口径。

```bash
"$PY" rl/shared_object_h1.py run \
  --data "$INPUT/merged.npz" --scheme "$SCHEME" \
  --case-plan "$INPUT/case_plan.json" \
  --reference-checkpoint "$INPUT/wm_none.pt" \
  --plan "$RUN/shared_plan.json" --out-dir "$RUN/formal" \
  --folds fold0 fold1 --seeds 0 1 2 --arms zero_history causal_delta \
  --steps 3000 --batch-size 128 --hidden 128 --layers 2 --lr 1e-3 \
  --eval-every 250 --device cpu --threads 2
```

主结果固定使用step3000末步模型，保存 `step-1000.pt`、`step-3000.pt` 和 `last.pt`；`best.pt`按训练转移行均方误差选择，仅作辅助，不能代替固定末步或称为case等权最优；不按留出误差挑轮次。step1000的曲线能说明学习过程，不能因为它表现更好就临时替代主比较。这个矩阵不是12个独立物理case，统计时区分case、fold和随机seed。

正式筛选对应完整两fold、两臂、seeds0/1/2以及注册的3000次更新、batch128、hidden128、layers2、lr1e-3。冒烟、子集或更换这些参数的运行只作为自定义诊断，不替代这次注册矩阵，也不能增加更新后仍按原3000步方案宣布通过。

### 本地验证记录

本地已用发布的真实数据跑完正式12模型矩阵，18个回归套件、**178项检查全部通过**。输入、采样、归一化、初始参数和评分支持集的配对身份已核对。完整记录见 [SHARED_OBJECT_H1_CPU_VALIDATION.json](SHARED_OBJECT_H1_CPU_VALIDATION.json)，不连接W&B，不使用原4个开发case或封存集。

下表是各fold三个seed的留出case Object-H1 RMS均值，单位mm；不是策略成功率：

| fold | 模型/基线 | moving | stationary |
|---|---|---:|---:|
| fold0 | zero_history | 18.36 | 9.78 |
| fold0 | causal_delta | 17.12 | 6.07 |
| fold0 | 保持状态 | 59.18 | 0.11 |
| fold0 | 初始因果差分外推 | 42.85 | 4.07 |
| fold1 | zero_history | 19.37 | 23.64 |
| fold1 | causal_delta | 16.37 | 12.25 |
| fold1 | 保持状态 | 56.46 | 0.09 |
| fold1 | 初始因果差分外推 | 43.00 | 0.51 |

共享H1模型能预测一部分未训case的物体运动，因果差分也降低了误差；但静止组仍明显差于保持状态，两臂均未满足本轮同seed双指标筛选线。这不能解释为“历史没有信息”或“13维状态绝对不可能”，也不能据运动组改善就推进完整H8或BPTT。

训练方可先读取这些先导结果，再按相同冻结协议复现；如复现一致，建议重点查看近静止误差的case和预测数组，讨论后续表示或模型结构，而不是直接追加普通训练步数。本地已完成的结果不等于训练机已经运行或上传；远端复现和W&B状态另行记录。

待交付前用实际检查和实测结果替换此段。冒烟结果不作为研究筛选结果。

## 可选W&B记录

只用新的wandb2文件，通过 `wandb_credentials.py` 加载，不回退旧key或缓存环境凭据。新文件安全放置在训练机上；传文件路径，不在命令中写token内容。

下面的完整命令替代上面的正式离线命令，两者选择其一。每个fold/seed/arm可区分，保留本地history、训练过程和最终物理指标，避免只写summary。

```bash
export JEVBOT_WANDB_KEY_FILE=/secure/path/wandb2.txt

"$PY" rl/shared_object_h1.py run \
  --data "$INPUT/merged.npz" --scheme "$SCHEME" \
  --case-plan "$INPUT/case_plan.json" \
  --reference-checkpoint "$INPUT/wm_none.pt" \
  --plan "$RUN/shared_plan.json" --out-dir "$RUN/formal_wandb" \
  --folds fold0 fold1 --seeds 0 1 2 --arms zero_history causal_delta \
  --steps 3000 --batch-size 128 --hidden 128 --layers 2 --lr 1e-3 \
  --eval-every 250 --device cpu --threads 2 \
  --wandb-project jevbot-training \
  --wandb-entity zhy1780-university-of-electronic-science-and-technology- \
  --wandb-api-key-file "$JEVBOT_WANDB_KEY_FILE"
```

开始运行、完成矩阵、完成上传时，请分享实际commit、job/run链接、RUN和当前完成项。网络或展示异常时保留完整本地记录，并在报告中区分通信状态与科学任务状态。

## 阶段三：同窗口基线与预登记筛选线

所有模型和基线在同一个fold、相同查询行和掩码上评分：

- 保持状态：预测Object增量为0。
- 初始因果Object差分外推：用当前与上一决策已有Object位置的差，预测下一步增量。episode/reset或历史无效处回退为0；不丢弃这些查询来另换一个更容易的支持集，也不读取未来真实状态。

按all、moving、stationary分别报告Object H1的3D case-equal RMS、每case误差、窗口与case数、缺失信息，并单列历史可用/不可用的覆盖。moving指该一步真实Object位移>1mm；stationary指运动可读且未超过1mm，未知运动不归入两组。case-equal RMS为 `sqrt(mean_cases(mean_windows_in_case(||xyz_error||²))) × 1000`，不能用mean(RMS)替代。训练MSE和这里的毫米RMS是不同指标，不能混用。

以下是研究筛选线，不是原工程P1 gate：

1. 每个留出fold的moving和stationary都至少有2个物理case、16个有效窗口，否则记覆盖不足。
2. 每个seed的moving Object H1须优于最佳简单基线至少 `max(2mm, 5% baseline)`。这里“最佳”是该fold/moving分组两个基线的整体case-equal RMS较小值，不能逐窗口使用真值挑一个较小误差作为oracle基线。
3. 同一个seed的stationary Object H1须不超过保持状态基线＋2mm；近零基线不用误差比值。
4. 每个fold至少2/3个seed同时满足上面两个指标，且两个fold都满足，才认为该臂达到本轮筛选线。不能由不同seed分别凑moving和stationary通过。

完整回传每个fold/arm/seed和每个case，保留失败或覆盖不足项。两臂间按同fold同seed配对报告物理mm差值，不把轻微均值差或一次好seed当稳定收益。

## 如何一起判断后续方向

- `zero_history`达到筛选线：说明本共享H1协议不依赖额外历史也可达到这条研究线。可以讨论是否进一步验证完整状态模型；不能单独证明历史无用，或把旧新变化唯一归因于数据覆盖。
- 只有`causal_delta`达到：支持已有因果历史增加跨case一步预测信息；还不能称作测到了真实速度、证明Markov性，或已得到可展开的世界模型。
- 两臂都达到：保留配对差异和基线比较，不因小差距重新挑一个“赢家”。先确认结果与覆盖，再讨论下一步。
- 两臂都未达到：一起评估当前数据、表示和WM/BPTT路线的投入价值，保留负结果。不要自动增加普通epoch、继续逐prefix记忆或凭猜测补一批字段；是否继续这条路线由用户决定。

本轮不会自动转成完整状态H8、策略RL或BPTT。只有一步Object输出，因此不能声称EEF预测、完整动力学、任务SR、视觉VLA或LIBERO-Pro改善。原4个开发case和init40–49继续不动。

## 结果交付

请保留并分享源码commit、实际命令、输入与源文件哈希、冻结plan/folds、每对初始化和采样身份、训练归一化统计、各模型末步/1000步/best权重、history、分组和每case指标、两条基线、覆盖与筛选判定、回归结果及独立重放记录。

为了方便下载复核，麻烦将结果包附上 `MANIFEST.sha256`，上传到可访问的GitHub Release或HF，并分享下载链接、字节数和SHA-256；如果上传遇到阻碍，先同步原因和可获取的位置即可。所有凭据文件、token和netrc不进入代码、日志或归档，原数据和旧结果保持可复现。
