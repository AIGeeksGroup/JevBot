# baseline4：Matilda Decision v1 / RM75 / LIBERO-Pro

技术验收：修复版v5在A800通过原固定三题完整回合及独立审核，任务成功0/3；80场景、四任务族控制、12方向目标保真均PASS。正式0/4000，未自动启动；样本构成外推约39.89天，非保证工期，AMD需目标验收。详见 [实测报告](validation_a800_20261017/README_BASELINE4_A800_VALIDATION_20261017.md) 和 [从头配置](NVIDIA_A800_SETUP.md)。

## 模型与硬件

- 模型：[Maincode/matilda-decision-v1](https://huggingface.co/Maincode/matilda-decision-v1)。baseline3 的 AutoTrust JEV-27B-VL 继续暂停。
- 固定模型及原生代码版本：`be4954283ee026a279b01ffe21b7579b10d4465d`。
- 全仓库文件约 52,196,188,977 字节，约 48.61 GiB。11 个主权重分片，另外有 FP32 readout、tokenizer 与配置。
- 官方 BF16 主干、FP32 readout；官方 `noncausal_full_attention`；Gated DeltaNet 保留其原生因果扫描。不替换为普通 causal LLM，不使用 baseline1 的 FP4 加载器。
- 使用官方 `DecisionModel(..., device='cuda:0', dtype=torch.bfloat16, cpu_threads=1)` 和自由函数 `system_one(model, ...)`。官方默认 CPU 线程是 8，这里显式设为 1。
- 建议单卡 A100/A800 80 GB 或同等/更大显存卡；24 GB 的 4090D 不能装下原精度权重。48 GB 卡也没有足够空间容纳这些权重与激活。
- 官方加载器先在主存加载再移入 GPU，因此还需要充足主存：启动检查要求当前可用主存大于权重总字节数 + 8 GiB；建议分配至少 80 GB 主存。无卡模式的 0.5 核、2 GiB 不能进行完整场景或模型测试。
- 模型环境按官方 `requirements-runtime.txt` 固定：Python 3.12.15、torch 2.14.0 / torchvision 0.29.0（NVIDIA CUDA 13.0）、transformers 5.17.0、flash-linear-attention 0.5.2、safetensors 0.8.0、pillow 12.3.0、numpy 2.5.3。GPU 上的 FLA 内核编译和数值行为仍需实际检查。
- 当前 A800 驱动 580.126.09；迁移时重新检查驱动能否支持 CUDA 13.0。不要将 ROCm 轮子装进 NVIDIA 环境。本轮不代表 AMD MI325X 实测通过；官方仅记录 ROCm 7.2/MI355X 验证，MI325X 需单独准备兼容运行时并重新通过全部准入，不能运行本包的 NVIDIA 安装器。

## 论文表格应如何描述

官方模型提供多模态离散决策接口，没有发布 LIBERO-Pro / RM75 动作策略、动作归一化统计或该 benchmark 的分数。这里是 **Matilda Decision v1 + our RM75 zero-shot RGB action adapter**，不是“官方 Matilda LIBERO-Pro 复现”。

建议论文表格明确列出模型、机器人、输入、是否在原始 LIBERO 上微调、控制策略、动作预算、扰动与回合数。本方案没有在 LIBERO 或 LIBERO-Pro 上训练。不能只凭换了模型名字把 RM75 成绩当作原生 Panda 官方榜单成绩。

选择 RGB 的依据是该模型的官方多模态输入能力与 LIBERO-Pro 的视觉语言操作任务。没有继承 baseline1 的 FP4 服务或 baseline2 的高层操作选择、intent/motor 两阶段策略。只复用已核验的场景、RM75 几何/运动学和独立官方判分基础设施。

## 冻结的实验协议

| 项目 | 设置 |
|---|---|
| 范围 | position / task 两类，40 基础任务 × 2 × 50 初态 = 4000；当前只准备固定三题测试 |
| 机器人 | RM75；使用固定 neutral home，按桌面高度安装；不导入 baseline1/2 成绩 |
| 输入 | 当前真实 `agentview` 256×256 RGB、官方文字指令、机器人 7 关节位置/TCP 位姿/夹爪开度、最近 3 个已执行动作 |
| 禁止的模型输入 | 官方目标列表、官方成功标志、正确物体/目标标签、物体真值坐标、目标路径、真值子任务完成反馈 |
| 原生模型接口 | 每次 8 个 typed Choice 问题，按官方方式批处理；batch_size=8，token_budget/max_tokens=131072，保留选项顺序 |
| 动作 | 世界坐标 xyz 平移方向、rx/ry/rz 右手旋转方向、夹爪 open/close/stay、整题 finish/continue |
| 动作幅度 | 平移向量范数 ≤ 0.006 m，旋转向量范数 ≤ 0.04 rad，每关节目标变化 ≤ 0.1 rad；IK 每起点最多 2000 迭代 |
| 执行器 | 模型选择的方向进入有界 IK / FK 检查及位置伺服；无可接受关节目标时记录 hold，不用答案替换动作 |
| 小位姿IK | 单次当前状态温启动，scratch非线性6D位姿优化，最多2000迭代，保留原有最终FK限幅；不读取目标物体/官方判分 |
| 仿真 | implicitfast，timestep=0.002；每控制步 25 个物理步，即 20 Hz 仿真控制；开始时 10 个 settling 控制步 |
| 派生坐标缓存 | 每次动作结束后 mj_forward，断言 qpos/qvel/time 不变；修复旧版一个物理步的缓存滞后 |
| 每回合动作上限 | Spatial 220 / Object 280 / Goal 300 / Long 520，按官方 LIBERO-Pro 示例设置 |
| 推理时的物理时钟 | 暂停；20 Hz 是仿真动作频率，不代表模型可实时达到 20 Hz |
| 成功 | 官方 LIBERO 谓词检查真实最终物理状态，并独立转回原生场景再次核验 |
| 模型提前结束 | 官方判分未成功则保留 `premature_finish` 失败，不刷题或重选初态 |
| 故障 | 数值、MuJoCo warning、接口/模型服务、源文件漂移、异常退出与 watchdog：保存现场、停止，不计入模型失败率 |
| 重试/缓存 | 无自动重试、无响应缓存；模型持久加载一次，之后切换任务，不反复加载权重 |
| 测试回合 | seed20261016 均匀无放回抽样 flat=[546,2982,2296]，即 (10,46)、(59,32)、(45,46)；首次推理前固定，正式4000不自动启动 |
| 费用 | 本地开源模型没有 TypeSafe API 费用；只产生服务器租金、存储与可能的网络费用 |

三题覆盖 Object/Spatial，不覆盖 Goal/Long；Object 是任务族名称，没有启动 object 扰动。即使三题技术审核通过，也不能证明所有80条件完全无漏洞。迁移后的新冻结目录仍须完成80条件绑定与四任务族控制/相机验收。

## 当前服务器目录与空间

服务器：`autodl-bl4`（A800-SXM4-80GB、16核CPU、120GiB主存）。本次独立根：`/root/autodl-tmp/baseline4_matilda_v1_20261016`。

- `preparation/`：准备工具、说明、无卡测试。
- `checkpoint/`：完整逻辑模型目录；分片 1、2 链接至系统盘 `/root/baseline4_system_20261016/weight_shards/`。
- `/root/baseline4_system_20261016/env-model/`：独立 NVIDIA 模型环境。
- `runtime_v5_a800/`：当前冻结评测代码与协议；v4及旧诊断目录全部保留。
- CPU 仿真与 GPU 服务复用本次独立 env-model，但仿真进程隐藏 GPU；不修改 baseline2 的环境、代码、结果或密钥。

开始时系统盘可用约 27.0 GiB，数据盘可用约 47.2 GiB。全权重不能单放数据盘；两个分片约 9.13 GiB 放系统盘，其余约 39.48 GiB 放数据盘。下载逐文件检查空间并预留系统盘 6 GiB、数据盘 5 GiB；安装环境另占空间。若配额变化，准备程序必须停下，不能自动付费扩盘。

本机未发现 baseline1 权重，未删除任何 baseline1 文件。旧 baseline1 继续停止。系统盘上的两个分片不是数据盘的独立备份；换实例、重装系统或导出时必须包含两个物理目录，或者先在更大数据盘重新组装并验证。

下载可使用显式 BASELINE4_RESOLVE_PROXY 或 HTTPS_PROXY，模型推理不依赖代理。文件固定到 SHA；LFS 文件逐个 SHA256，其他文件检查 Git blob SHA1。A800 全部26文件已验证，`WEIGHTS_READY.json` 只说明下载完整，不说明 GPU 推理已通过。

## 切换有卡后的验收顺序

使用单卡 80 GB 级别及足够主存后再做。不要仅恢复原来的 4090D 24 GB 就尝试官方 BF16 加载。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MAX_JOBS=1 LP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 RAYON_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false TORCHINDUCTOR_COMPILE_THREADS=1
BASE=/root/autodl-tmp/baseline4_matilda_v1_20261016
bash "$BASE/preparation/validate_after_gpu.sh" check
bash "$BASE/preparation/validate_after_gpu.sh" control
bash "$BASE/preparation/validate_after_gpu.sh" fidelity
bash "$BASE/preparation/validate_after_gpu.sh" interfaces
```

以上预检不调用模型：control 检查四任务族，fidelity 检查可达动作幅度，interfaces 检查80个条件的真实RM75初态、相机图片与目标泄漏反事实。检查初始/最终PNG的视角、朝向与本体安装。

在一个已导出线程限制的 tmux 会话中启动一次模型服务：

```bash
bash "$BASE/preparation/validate_after_gpu.sh" serve
```

待健康检查为 READY、模型版本/协议哈希一致且无模型故障，再在另一个线程受限的终端运行：

```bash
bash "$BASE/preparation/validate_after_gpu.sh" warmup
bash "$BASE/preparation/validate_after_gpu.sh" pilot
```

服务仅监听 `127.0.0.1:8904`。三题结束自动执行 `audit.py` 并写汇总。模型失败可以是有效测试回合；代码、物理或服务故障不能用“成功率 0”掩盖。发生故障不自动重跑；修复后新建冻结版本，保留所有历史。

需要查看输出时：

```bash
bash "$BASE/preparation/validate_after_gpu.sh" summary
```

验收输出：`PILOT_COMPLETE.json`、`INDEPENDENT_AUDIT_PASS.json`、`PILOT_SUMMARY.json`、`REPORT_BASELINE4.md`。完整三题审核通过前，`PILOT_COMPLETE` 只代表回合完成，不能单独代表技术验收通过。

独立审核会重新渲染已有轨迹的每次模型输入，核对 PNG 哈希、机器人状态、请求/问题/实际 forward batch 数、时间和控制数、FK 限幅，以及原生官方最终状态判分。审核不产生新模型请求、不推进物理、不改变已有成绩。

## 耗时估算与后续

下载、安装、模型加载/编译、离线检查和完整回合分别计时。A800的完整实测与条件预算见开头链接的验收报告；AMD或其他资源配置需要重新测量，不能直接套用A800时间。

三题完整结束后报告逐题成功/失败、控制步数、提前结束/跑满上限、完整 wall time、模型耗时、logical_requests、question_count、forward_batches、input_tokens、显存峰值。只用完整实际回合估时；三题均值乘 4000 只能作为覆盖不足的粗略数字，不保证精确工期。

本版实现固定三题及独立审核，也提供 `formal.py` 和 `report.py`：操作者明确决定后才手动运行 `validate_after_gpu.sh formal`。正式入口要求当前冻结版三题/80接口/控制/目标保真通过、存储投影足够、独占锁及模型健康。故障保留现场停止，不自动重跑。每回合及结束自动输出 JSON/CSV/中文汇总；4000唯一有效回合全部完成前，主表分数为 null。不会自动启动后三扰动、训练或其他baseline。

参考：[模型官方说明](https://huggingface.co/Maincode/matilda-decision-v1/blob/be4954283ee026a279b01ffe21b7579b10d4465d/README.md)、[LIBERO-Pro 官方代码](https://github.com/Zxy-MLlab/LIBERO-PRO)。
