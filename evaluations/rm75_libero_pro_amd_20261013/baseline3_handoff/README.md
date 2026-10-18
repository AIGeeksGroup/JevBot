# baseline3：JEV-27B-VL / RM75 / LIBERO-Pro

**AMD 运行者请从 [AMD_MI325X_SETUP.md](AMD_MI325X_SETUP.md) 开始，按顺序完成目标机验收，再显式启动 4000 回合。** 此目录与 [baseline1](../baseline1_amd_handoff/README.md)、[baseline2](../baseline2_amd_handoff/README.md)、[baseline4](../baseline4_handoff/README.md) 并列，不修改它们的代码或成绩。

模型为 AutoTrust 的开源 [`autotrust/JEV-27B-VL`](https://huggingface.co/autotrust/JEV-27B-VL/tree/9e53b8a809d2ab98e3e6a55b2b2dbf94b4c1e84a)，固定 revision `9e53b8a809d2ab98e3e6a55b2b2dbf94b4c1e84a`。使用官方 BF16 基座＋rank32 LoRA、原版 `serve_decide.py`、System 1 `/v1/decide`、`thinking=off`、`strategy=single`。不是 TypeSafe 闭源 API，也不是 Maincode Matilda；无需 baseline2 的 API key，外部推理 API 费用为 0，服务器租金另计。

## 本次方法与比较口径

作者没有发布完整 LIBERO 策略。本交接按用户确认的“官方视觉问答＋控制器思路”扩展为真实 RM75 操作系统：模型回答任务关系、抓取部位、接近姿态、左右/上下/高度和机构状态，控制器执行实际 IK、夹爪与 MuJoCo 动力学。官方简化机器人示例中的物体附着/直接改物体 qpos 不用于本测评。

输入是实际 RGB、完整指令、机器人本体状态和最近 3 个控制动作；不提供物体坐标、分割标签、官方目标答案。两张 384×384 图像拼接为一个 768×384 PNG，十字只标记已知机器人位置。

| 设置 | 固定值 |
|---|---|
| 范围 | 40 基础任务×position/task 两类×50 初态＝4000 回合 |
| 机器人/物理 | RM75、implicitfast、timestep=0.002s、控制20Hz |
| 实际步 | 每步25个物理步；每个命令最多重复4步，四步计四步 |
| 上限 | Spatial 220 / Object 280 / Goal 300 / Long 520实际控制步 |
| 每步界限 | 平移范数≤6mm，旋转范数≤0.04rad，关节目标增量≤0.1rad |
| 伺服/调度 | 起始24mm，方向翻转减半、连续3次同向加倍，上限24mm；每阶段最多36次视觉观察，最多8个语义子任务 |
| 推理与并发 | 推理时物理暂停；单仿真worker；每组最多4个视觉问题；服务 `max-num-seqs=8` |
| 缓存/重试 | 无客户端响应缓存、无自动请求重试；保留官方前缀缓存 |
| 判分/故障 | 官方成功谓词；提前声明完成而官方未完成记失败；基础设施故障隔离并停止，不计模型失败 |

`Object` 是 LIBERO 的任务族名称；本次没有运行“object 扰动”。正式 flat task_index 仅0..79、init_index仅0..49。

论文中请标注 **JEV-27B-VL + visual-question/controller (our adaptation)**，放在 RM75 实测组内，公开策略、观测与预算。公开 Panda 方法放文献参考组，不跨机器人排名；各 baseline 保留各自策略，因此主表比较的是完整系统，不是仅替换模型的消融。

## 已验证与待验证

- A800-80GB 已完成官方文本/RGB 推理和原固定三题 `(26,14)、(0,25)、(43,3)`；严格独立审核通过。任务成功 **0/3**，是有效失败，不换题重刷。
- 完整回合为207.40、69.48、99.39秒，平均125.42秒；289个原生模型请求、740个实际控制步。首次审核器的渲染初始化顺序问题已修正，原始成绩未改。
- 原验收包括80条件的真实接口（各init=0）、全部4000初态文件的有限性/唯一性、12方向实际控制和相机投影；不等于4000回合已测。
- [A800历史报告](validation_a800_20261018/REPORT_BASELINE3_A800_TEST.md) 和 [原始审核回执](validation_a800_20261018/INDEPENDENT_AUDIT_PASS.json) 供溯源。它们不作为新AMD运行目录的准入凭证。
- **本项目未在 MI325X 实机验证。** AMD 的驱动、原生内核、LoRA、RGB渲染及同一固定三题均须在目标机通过；不要求其概率、动作或成绩与A800逐位相同。发布检查详见 `HANDOFF_CHECKS.json`。

## 包含内容

- 安装与下载：`install_cpu.sh`、`install_amd.sh`、`weights.py`、固定59文件元数据。权重约56.05GB，另行下载，不放GitHub。
- 公共素材：`prepare_reference.py` 从本仓库固定历史快照提取已有 LIBERO-Pro/RM75 代码、场景、网格、纹理、80条件及50初态，并校验2550文件；不用再下载训练演示数据。
- 运行与验收：`prepare_runtime.py`、`precheck.py`、`native_server.py`、`native_smoke.py`、`campaign.py`、`audit.py`。
- 正式运行：`formal.py` 只有显式命令入口，先验三题/全部接口/磁盘/源版本，逐回合独立审核后才累计成绩，支持显式 `--resume`。
- 监督与交付：`monitor.py`、`recovery.py`、`report.py`；自动输出JSON/CSV/中文报告，满4000个唯一有效回合后写完成标记。

## 时间和存储

A800 三题均值线性外推约5.85天；按四任务族均跑满上限、沿用实测每步成本的容量场景约7.67天。只有Goal/Spatial三题，缺Object/Long完整样本，两者不是置信区间或上限。

**发布的正式队列还对每个回合执行完整独立审核。** 原三题审核共96.20秒；若简单摊销，额外约1.48天，长任务审核也可能更久。以上只是A800容量参考，不承诺AMD速度；目标机跑完三题后重新估算，运行中的ETA使用正式完整队列时间（包含审核），不拿短步测试乘倍数。

建议权重、两个环境、缓存与输出合计至少150GiB持久存储；正式输出单独预留30–50GiB更稳妥。A800三题输出线性外推约5.90GiB，但不是包含Long任务、完整审核、录像和日志的上限。正式入口按三题输出保守估计并保留5GiB余量，不会自动扩盘或删除其他baseline。

详细流程：[AMD MI325X 配置、三题验收、正式4000回合与恢复](AMD_MI325X_SETUP.md)。可选NVIDIA参考：[NVIDIA_A800_REFERENCE.md](NVIDIA_A800_REFERENCE.md)。
