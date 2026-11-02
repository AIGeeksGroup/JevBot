# JevBot：4–6小时世界模型机制排查与受控验证工作包

给 Zeyu / 训练方，2026-11-02。交付分支：[wm-investigation-workpack-20261102](https://github.com/AIGeeksGroup/MatildaJevBot/tree/wm-investigation-workpack-20261102)，基于结果提交 `55b986e52cd1686795c5525a6ed32181030b34d2`。机器可读预算和判据见同目录 [WM_4H6H_PLAN_20261102.json](WM_4H6H_PLAN_20261102.json)。

这次授权是一个连续推进的调查工作包：完成实现、测试、分析、受控试验、独立复核和实际上传。按下面的预登记规则自主推进，不在每个小实验结束后停下来等新MD。工作目标是判断静止物体的假运动主要来自优化预算、多步损失、联合目标竞争，还是当前表示和覆盖；允许结论为尚不能确定。

**总工时目标4–6小时，硬上限6小时。** 这是实现、分析和复核的总工时窗口，不是要求CPU/GPU至少运行4小时。全部交付提前完成可提前结束；不得空等或增加epoch凑时长。T+5小时15分停止启动新训练，最后45分钟用于复核、归档和上传。到T+6小时停止本轮仍在运行的自建任务，回传已完成及未完成项。

## 已知事实与本轮边界

- 上轮 Job80244：CPU45秒、137项检查通过，三个独立 `none/seed0` 模型各拟合一个训练失败恢复prefix，共用固定的选择规则；它们不是一个共享世界模型。
- H8训练运动窗口Object learned/persistence为53.89/119.77、35.01/177.62、38.68/188.26mm；近静止窗口为21.11/0.065、16.15/0.067、17.19/0.290mm。
- H1近静止Object误差已为8.29、8.40、10.22mm；不是只有H8展开才出现误差。
- 三个best_step均为1000，部分目标在最后100步仍下降，尚未证明优化已收敛。现有残余误差不能当成缺少观测信息的下界。
- 原始数据、三份新权重已在本地独立重放，fit/validation H1/H8主要分层最大差小于0.00002mm。
- 继续封存init40–49。默认不采新数据、不启动LIBERO仿真、视觉VLA训练、策略RL或BPTT；不放宽原工程gate。所有新模型首先标为diagnostic，不产生新的SR或P1通过结论。
- 未来motion、next_contact、未来真实状态可以作监督目标或评测分组，不能作预测输入或部署门控。

本MD及JSON是工作规范。下文要求新增的分析/训练入口是**训练方本轮需要实现并测试的工作**，不是声称现有CLI已经支持这些功能。

## 组织与时间安排

设一名主执行者维护唯一的 `run_manifest.json`、预算、代码合并和最终结论。有并行代理时，分为A残差/数据分析、B目标隔离实现与试验、C独立复核/证据归档；同一文件由一人负责。没有并行能力时按顺序执行并据实记录未完成项。

| 墙钟时间 | 工作 | 当段必须落盘 |
|---|---|---|
| 0:00–0:30 | 输入/源码/环境冻结、原结果复核、登记内部case划分 | manifest、哈希、环境、复核结果 |
| 0:30–1:30 | H1残差、假运动、接触/几何、近邻分析；并行实现三臂入口与测试 | CSV、图、分析脚本和行为测试 |
| 1:30–3:00 | 固定三臂×三个片段×三个seed；逐分量损失与梯度分析 | 每项历史、权重、H1分层、收敛判断 |
| 3:00–4:30 | 最多一个预登记后续分支：内部case留出、完整状态候选或优化预算控制 | 分支理由、配对结果、是否达到筛选线 |
| 4:30–5:15 | 候选通过时才做有限共享pilot；否则深入解释与负结果整理 | 固定结论、复现结果、未解问题 |
| 5:15–6:00 | 不再开新训练；代码回归、独立重放、图表、归档和实际上传 | commit、报告、可下载包、字节数及SHA-256 |

这些时间是工作分配预算。每60分钟在原对话报告一次：已完成任务、实际job/run ID、有效矩阵进度、训练调用计数、耗时、下一段计划和阻碍。不得把排队或尚未开始的任务称为已运行。

## 0. 输入、环境与预登记

从本交付分支创建新的工作分支和RUN目录，例如 `codex/wm-investigation-20261102`，保留旧数据、代码和结果。现有环境可直接使用，无需重装Torch或下载VLA权重：

```bash
export PY=/shared/yue/jevbot-libero-20261010/rl-venv/bin/python
export INPUT=/shared/yue/jevbot-history-recovery-20261030/runs/pilot01
export SCHEME=/shared/yue/jevbot-decision-v3-20261018/evaluation-inputs/scheme.json
export RUN=/shared/yue/jevbot-wm-investigation-20261102/runs/pilot01
mkdir -p "$RUN"
"$PY" rl/run_bptt_checks.py --report "$RUN/baseline_checks.json"
```

需要两类现成证据：

1. 原始完整包 `JevBot_WM_offline_audit_evidence_v2_20261101.tar.gz`，6,049,854 bytes，SHA-256 `f7434bad3dd6b5fa29d17edd6825b8e7e4eac2914a9828a91fd248f616e72d80`。含merged NPZ、scheme、case plan和参考WM。
2. 新结果包 `JevBot_motion_fit_pilot01_mc2_20261102.tar.gz`，2,435,392 bytes，SHA-256 `9dcafb2f39a4052295d2499f04d6b08a4ad74e482d1e11cb45aee1ae560c6cef`。含三个新PT、cohort、历史和日志；它不能单独替代原始NPZ包。

输入身份固定为：

- data identity：`e73f16b89969df99b0f67fd83f7bed27904d4bf3aecbd69f2aca5a942a6e2ef2`
- merged SHA-256：`1a18d3842b258c8198bc3720d33e6f747f5b00cd6c9165d9a62e5e558091bd5e`
- case plan SHA-256：`626567f52c6986e073e1e74eff62f3e68f6d2463cd9b25dafe844dcbc9de3245`
- cohort identity：`21dec76b2cf1ffe847ba8c7caa9aadccaf4cb547179ee6353ba85e2cb6672dd4`

加载PT必须显式 `weights_only=True`；NPZ必须 `allow_pickle=False`，不用包内未知脚本替代已核对源码。记录源码commit、规范化LF的源码哈希、实际命令、Python/Torch/NumPy、设备、起始时间和绝对截止时间。

阶段0的前向复核仅覆盖fit和其他TRAIN。原4个validation case此时只核已有JSON、权重/输入哈希，不重新前向或评分，避免在方案冻结前引入外层开发结果。

先冻结以下内容，之后不得根据结果修改：三条训练prefix、所有seed、预算、三臂目标、内层case划分、筛选线。原16个TRAIN case按 `sha256('wm-workpack-20261102:' + case_uid)` 排序，前8个为组G0、后8个为G1：fold0用G0训练/G1开发，fold1互换。相同case的所有rollout必须跟随case，不按转移随机切分。原4个validation case全部排除在这两个fold外，只在最终方案固定后作开发集报告；它们已被多轮开发使用，不能称为新的盲测。

## 1. 必做：残差、假运动和可观测性线索分析

实现并测试独立分析入口，例如 `rl/wm_residual_audit.py`。只对已有模型和数据做前向计算，不先更换模型。

1. 对三个模型的fit、其他TRAIN case，输出teacher-forced H1 Object误差的均值向量、各轴RMS、3D RMS、去均值RMS、偏置占比；核对平方误差的偏置/方差分解。不要把mean(RMS)冒充case-equal RMS。
2. 分开all、moving、stationary、phase、**当前**contact、gripper状态/命令、EEF–Object距离；给每组窗口数、rollout数、独立case数和mask缺失。moving仍定义为窗口内任一步真实Object位移>1mm，未知运动窗口不归入moving或stationary。
3. 在stationary H1组计算预测Object位移>1/5/10mm的假运动率，画预测位移与真实位移分布、误差向量与时间曲线，导出每组最差窗口。
4. 额外基线：保持状态、仅由TRAIN估计的平均Object增量、固定初始因果Object差分外推。最后一种只用窗口起点已有的过去状态，每个未来步重复同一初始差分；不是物理速度估计，不读取未来真值。对H1/H8使用同窗口和mask评分。
5. 做有限近邻一致性检查：查询/邻居排除相同物理case和相邻时间窗；仅匹配全部7个记录动作下标完全一致的样本，不临时放宽为近动作。归一化只用fold训练数据，恒定维度跳过，固定报告k=1/5及可用邻居数。报告距离、覆盖和真实next-delta离散度，以及加入已有因果差分后是否变化。没有足够邻居就记not_ready；最近邻可能并不近，应报告原始位置差距，近邻冲突只提供线索，不证明缺观测。
6. 仅A/B训练臂，在固定记录节点测共享层对Object、EEF、其他状态损失的梯度范数/夹角，以及Object运动/静止子组的梯度关系；不要据负夹角直接宣布因果根因。

注意：`FitData.contact_flags`用于旧评分时可能合并当前/下一步contact。若作为因果特征或当前接触分组，必须从NPZ读取当前 `contact_flags/contact_valid`，不能误用next-contact。分组专用的未来标签绝不回喂模型。

## 2. 必做：三臂目标隔离，最多27个小矩阵项

实现并测试新入口，例如 `rl/wm_objective_isolation.py`。现有 `constrained_fit.py` 没有Object-only功能，且默认会做原validation终局评测，不能直接把旧CLI当作本矩阵的完整实现。

每个冻结prefix独立拟合；三个prefix、seeds `[0,1,2]`、三臂，共27项。固定当前13维状态+当前动作，hidden128、layers2、13维输出、Adam lr1e-3、clip1、batch128、1000次更新；均从头初始化。同seed的三臂用相同初始state_dict、样本索引序列和超参数，不使用历史/新增观测。

| 臂 | 训练目标 | 要回答的问题 | 允许的主要评分 |
|---|---|---|---|
| A | 原joint H1 + H8，rollout_coef=1 | 已有对照 | 全状态H1/H8 |
| B | joint H1-only | 去掉H8损失的影响 | 全状态H1/H8，但H8是未直接优化的展开 |
| C | Object-only H1 | 联合预测目标竞争 | Object H1；未训练EEF等标N/A |

**Object损失尺度必须可比。** A/B的legacy H1为 `sum(W*M*error²)/sum(W*M)`，EEF xyz与Object xyz权重10、rotvec/夹爪1、固定goal0。C只保留分子的Object项，分母仍用同批A/B的完整joint分母；不能改成Object-only分母后悄悄放大梯度。另行记录原始Object三维MSE和物理mm指标。C仍保留同13维输出架构，但未监督的EEF/其他输出不得用于完整H8世界模型评分，也不能以真值EEF推进后称作真实自回归H8。

优先复用已经验证的A/seed0三个结果，仅在输入、初始化、采样、预算、loss定义、权重选择与源码身份全部对上时复用；不能拿不同预算或不同归一化的结果当同一基线。缓存复用计入矩阵项，但不计新的训练调用。

每个模型保存最后一步和按本臂fit目标选择的best权重；主比较报告固定step1000，best结果作辅助。验证指标不参与选样、选轮次或阶段决策。记录0、1、每100步、末步的总目标、Object/EEF/其他H1分量、H8分量、梯度和最后100/200步改善率。一次前向评分与一个新训练调用分开计数。

记录全局梯度裁剪前的范数与实际裁剪比例；Object-only与joint的裁剪行为可能不同，不能把有效梯度尺度变化直接解释成纯表示竞争。

开发阶段不对原4个validation case运行预测或打分。loader为核对全文件身份可以读取该文件，但模型/指标入口必须限制在fit或内层TRAIN开发fold；写行为测试确认外层validation行没有进入训练、checkpoint选择和分支筛选。

## 3. 有条件继续：最多6次额外训练，择一个分支

先依据三个片段、三个seed的物理mm指标和收敛曲线记录分支理由；不能依据原4个validation选择。不要把单seed的小差距当稳定结论。以下分支最多执行一个，总计不超过6次新训练。

### 3A. 全状态B值得继续时：两fold A/B/C对照

若B在至少两个片段、各至少两个seed上降低stationary H1 Object至少3mm和30%，moving H1 Object较A不恶化>5mm，且没有非有限值，则在预登记的两个内层fold各做A/B/C、seed0，共6次。使用该fold的全部训练case，case-balanced采样，固定1000次更新；checkpoint只按该fold训练目标选择，开发fold只评分。

优先在原数据和已核对reference身份下冻结fold行索引，训练/开发入口只接收对应pool，不必改变NPZ。新runner需要支持内部case pool，不能伪造reference的data identity来绕过旧loader。如果确需生成派生数据，保留UID、rollout、mask、phase、目标契约、源索引及独立哈希，并实现/测试派生数据校验；禁止把原validation混入。

### 3B. C明显优于B时：完整状态分离Object头的配对检查

若C在至少两个片段、各至少两个seed上降低stationary H1 Object至少3mm和30%，moving H1 Object不恶化>5mm，说明值得调查联合目标影响，但不能把C直接升级为完整WM。

只新增一个完整13维候选D：Object与其他状态使用独立残差MLP，输入不变，所有有效状态均受监督，目标为joint H1。固定goal不预测。原B hidden128/layers2约20,877参数；D两支hidden90/layers2（其他状态7维、Object3维）约21,070参数，尽量匹配总参数量，实际打印核对；不同时加入零初始化、history、门控或新损失。

D仍将两头加权误差分子相加后除以与B相同的完整joint分母，不能将每个头各自归一化再相加。B/D只改变表示共享方式，不同时改变目标尺度；参数量近似匹配和单seed的局限必须报告。

两个内层fold分别比较A/B/D、seed0，共6次。A为统一参考，B/D用于隔离共享表示的影响；所有模型1000次更新、case-balanced采样、相同数据和loss尺度。D仅有一个seed，此局限必须保留，不能宣称已证明跨seed优势。D是新的诊断模型格式，不自动接入生产WM/BPTT。

### 3C. 优化尚未充分时：受限预算控制

若固定case01的B或C在seed0、step1000时，fit stationary H1 Object仍>2mm或moving仍>20mm，且对应fit目标最后200步改善>10%，先不要认定缺观测。固定cohort case01，仅B/C、seeds `[0,1,2]`，上限5000更新，共6次。记录1000/3000/5000节点；保持输入、学习率、采样和loss定义不变，不把增预算和换表示同时改动。可安全恢复优化器/RNG状态或从同初始化重跑，必须说明做法；重跑也计入调用预算。

多条件同时满足时按优先顺序3B→3A→3C选择；理由和未满足项都落盘。没有满足项就继续残差/近邻/轨迹复核并整理负结果，不临时创造第四条算法分支。

## 4. 严格有条件：最多2个共享模型小pilot

只有3A或3B产生**全状态**候选且以下筛选线满足，才继续；C单独胜出、3C尚未解决拟合、缺覆盖或时间不足都不进入此阶段。这是诊断筛选线，不是原P1 gate，也不是显著性结论。

候选映射预先固定：3A只能选择B，3B只能选择D。指定候选未达标就跳过共享pilot，不在看到开发分数后改选另一个模型兜底。

每个内层开发fold的moving/stationary各至少2个物理case和16个有效H1窗口，未知运动不混入。全状态候选相对该fold A应同时达到：

- stationary H1 Object ≤ persistence+2mm，且较A至少降低2mm；近零基线不使用比值。
- moving H1 Object相对persistence至少改善 `max(5mm, 10%baseline)`，相对A至少改善 `max(2mm, 5%A)`。
- EEF H1/H8不比A恶化超过5/10mm；Object H8的moving不比A恶化>5mm，stationary不比A差。
- 两fold均满足。3A结合前一阶段三个seed的稳定性报告局限；3B的新D只有seed0，所有共享pilot只能作为探索性结果，不声明跨seed稳健或显著性。所有缺项如实记coverage_not_ready，不调整阈值补通过。

通过后，原16个TRAIN case上只比较A和一个已固定的全状态候选，各seed0、最多3000次更新，共2个共享模型；每次从头训练。使用固定预算末步作主结果，fit目标best作辅助，不按外层validation挑轮次。方案、预算、候选和哈希先写manifest后开跑。

此时才对原4个validation开发case统一出最终H1/H8及all/moving/stationary/failure/recovery表；注明是开发集。报告persistence、EOF/Object及动作依赖诊断，仍不宣布P1通过或启动BPTT。若共享pilot跳过，报告原因和已得到的机制证据即可，不补一个未登记试验凑工作量。

## 预算、监控与实现验收

- 新训练调用硬上限36：主矩阵最多27、阶段3最多6、共享pilot最多2、预留1次修复后重试。已验证缓存可减少新调用，不把节省额度转成新搜索。首次失败先定位；同项最多重试一次，计入总调用和墙钟预算。
- 普通小fit单次最多10分钟；共享pilot单次最多20分钟。先做一项微基准估计剩余时间，若矩阵无法在停止开新训练时间前完成，按固定case/seed/arm顺序执行并保留未完成条目，不按好坏挑结果。
- 微基准优先用第一个尚未缓存的必做矩阵任务的前若干步计时，再继续同一个run；另起任何真实数据优化进程也计入36次上限。合成单元测试不计科学训练调用，但其耗时仍计总墙钟预算。
- 队列超过10分钟时优先用现有CPU资源；不要为了这个小数据诊断重装依赖或下载大模型。预计无法按时完成的共享pilot直接跳过。
- W&B只经 `wandb_credentials.py` 用新wandb2文件和官方监控入口。不得用旧key、cached环境凭据，或擅自换域名携带密钥。403/网络失败时保存完整本地JSONL，科学任务继续；恢复后可用新key补传，实际历史条数和记录方式写清。
- 新logger应区分通信失败与科学失败：W&B失败标为 `telemetry_status=offline`，继续可靠的本地记录；数据身份错误、NaN或训练异常仍标该任务failed，不能被离线降级掩盖。旧Progress遇W&B异常会抛错，本轮应实现并测试上述明确降级行为，不能假定旧入口已支持。
- 不在聊天、命令、源码、日志、归档中写token。记录W&B run链接或明确“离线”；每个arm/case/seed可区分，历史必须含过程及最终物理指标，不能只有summary。
- 新实现必须有行为测试：三臂初始化/采样一致、Object梯度尺度、未来标签不作输入、C未训练字段不评分、case留出、checkpoint不读开发误差、persistence同窗、未知motion排除、预算与取消归属、出错/离线日志及凭据脱敏。
- T+5:15之后只做评分、复核和交付，不启动新训练。T+6仅停止manifest记录为本轮创建且尚未完成的进程/job，保留检查点和日志，不触碰他人任务或旧结果。

## 最终交付清单

1. 主报告先回答：哪些证据支持/反对“多步损失影响”“联合目标竞争”“优化不足”“信息不足”，分别列已证实、仅支持的线索和未解决问题；明确下一步只建议一条主线。
2. 代码提交、实际新增测试结果、全部命令和实现说明。不要将原137项原样当成新增代码已通过的数量；重跑并记录实际数。
3. `run_manifest.json`、冻结cohort/内层fold、预算计数、所有成功/失败/跳过项、微基准、job/run ID和时间线。不得只交最优seed。
4. 每个模型的输入/源码哈希、config、最后和best权重、优化状态（若恢复）、历史、物理指标、残差分解、分组覆盖、梯度诊断、近邻统计、最差窗口数组与图。
5. 一份独立重放记录：至少覆盖一个正常结果、一个最差结果、所有决定后续分支的关键指标。用可信源码、安全权重加载复核，差异及容忍度显式报告。
6. 完整证据包、`MANIFEST.sha256`、凭据扫描结果。实际上传GitHub Release或有权限的HF，回复可下载链接、字节数、SHA-256。仅 `/Users/...` 或 `/shared/...` 路径不算交付完成；上传受阻则同时给出可获取替代位置和准确阻碍。

完成定义是可复现的机制结论与完整交付，不要求本轮一定改善SR或通过gate。若4小时内所有必做项、条件判定、独立复核与可下载交付已完成，可以提前结束并报告实际工时。
