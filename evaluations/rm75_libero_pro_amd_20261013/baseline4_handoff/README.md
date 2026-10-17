# baseline4：Matilda Decision v1 / RM75 / LIBERO-Pro

本目录为 baseline4 的完整测评交接入口，与同级 baseline1、baseline2 分别运行、分别记录结果。AMD MI325X 操作者从 **[AMD逐步复现说明](AMD_MI325X_SETUP.md)** 开始；NVIDIA A800 操作者参考 [NVIDIA说明](NVIDIA_A800_SETUP.md)。

模型固定为 `Maincode/matilda-decision-v1`，revision `be4954283ee026a279b01ffe21b7579b10d4465d`。使用官方原生 `DecisionModel` 与自由函数 `system_one`、BF16主干、FP32 readout、`noncausal_full_attention`；不量化、不训练、不以普通因果生成接口替代。模型官方未发布本项目的LIBERO/RM75机器人策略；本方法应称为 **Matilda Decision v1 + 本项目RM75适配器**。

## 测评规则

| 项目 | 固定设置 |
|---|---|
| 机器人/范围 | RM75；仅 position、task 两类扰动 |
| 正式规模 | 40基础任务 × 2类 × 50初态 = 4000回合；80个条件，各取官方前50个初态 |
| 观测 | 实际 agentview RGB 256×256、文字指令、测得的关节/TCP/夹爪状态、最近3个实际执行动作 |
| 信息边界 | 不向模型提供官方目标谓词、成功标志或物体真值几何；目标只用于独立判分 |
| 决策 | 一个16选项Choice：6个正负平移、6个正负旋转、开/闭夹爪、保持、finish；每次一个运动轴 |
| 执行/反馈 | 所选动作最多执行4个真实控制步再观察；每步均检查成功 |
| 控制/物理 | 20 Hz仿真控制；每步25个0.002秒物理步；`implicitfast`；推理期间仿真暂停 |
| 动作/IK | 平移范数≤6mm、旋转≤0.04rad、单关节目标变化≤0.1rad；局部求解24次仍受迭代限制时进入有界TRF；合计预算≤2000；保留独立FK限幅 |
| 真实控制步上限 | Spatial 220 / Object 280 / Goal 300 / Long 520；Object在此为任务族名称 |
| 进程 | 正式计分单worker；模型持久加载一次；数值及编译线程均为1；仿真/渲染只用CPU |
| 渲染 | OSMesa + 单线程 llvmpipe；不使用EGL；保持图像重放审核 |
| 终止/故障 | 官方成功才算成功；模型finish但未成功是有效失败；数值/HTTP/绑定/进程故障隔离停止，不计模型失败 |
| 三题验收 | 固定 seed=20261016 预抽样：task10/init46、task59/init32、task45/init46；不按结果换题 |

与其他baseline同表时比较的是完整系统，输入、动作接口和预算差异必须披露，不能解释成只换模型的消融。公开Panda成绩单列文献参考，不与RM75跨组排名。

## 当前验证状态

NVIDIA A800完成25项离线检查、4000输入清单、4任务族真实控制、12方向位姿保真、80真实场景接口、固定三题完整回合及独立图像/控制/判分审核。三题任务成功 **0/3**，完整链路通过；技术验收不等于任务成功，也不保证全量无新问题。

完整回合分别50.63、49.91、48.65秒；含worker启动/清理的均值50.26秒。仅按三题构成外推4000回合约2.33天，未覆盖Goal/Long完整回合，不能当成AMD工期。详情见 [A800实测报告](validation_a800_20261017/README_BASELINE4_VALIDATION_20261017.md)。

**MI325X尚未实机验收。** AMD安装器只创建隔离环境并记录依赖；必须在目标机重新完成全部准入、原三题和独立审核后，操作者才能显式启动正式4000回合。仓库附带的A800凭证只用于参考，不复制为AMD的PASS。正式测评当前未启动。

## 文件与产出

- `AMD_MI325X_SETUP.md`：AMD从主机检查到正式测评的完整命令、验收条件、故障处理与估时。
- `env_amd.sh`、`install_amd.sh`：每个终端的线程/路径配置，以及独立ROCm环境安装。
- `download_http.py`：固定26文件、11权重分片，共52,196,188,977字节；断点续传及官方摘要校验。
- `prepare_runtime.py`：从固定共享素材生成新目录，冻结协议/源码/初态；不启动模型或队列。
- `validate_after_gpu.sh`：离线、控制、场景、模型、三题、独立审核及正式测评入口。
- `formal.py`、`report.py`、`comparison.py`：准入/断点保护、自动JSON/CSV/中文汇总与分组表格。4000唯一有效回合完整后才给正式主表分数。
- `validation_a800_20261017/`：历史验收凭证，保留原始JSON标识与摘要供追溯；与本机新输出分开。

共享包已包含LIBERO-Pro代码、场景、RM75网格和官方初态；按AMD说明提取固定Git快照即可，**无需下载训练demonstrations**。模型权重、Python依赖和服务器资源由操作者另行准备。baseline4不使用付费API，外部API费用为0，GPU租金另计。
