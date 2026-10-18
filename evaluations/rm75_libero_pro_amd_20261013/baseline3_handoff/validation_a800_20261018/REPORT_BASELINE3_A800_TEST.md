# Baseline3：A800 原生推理与视觉问答控制器三题验收

> 历史验收记录（2026-10-18 21:49）。下文“仅三题入口”和服务器路径描述当时的测试版本；当前发布版已另加入正式队列。执行命令请使用上一级 `AMD_MI325X_SETUP.md`，不要把本历史报告当作目标AMD验收结果。

检查时间：2026-10-18T21:48:58.673064+08:00。三题完整链路与独立审核通过，任务成功 0/3；正式测评尚未启动（0/4000）。

## 模型与服务器

- 模型 `autotrust/JEV-27B-VL`，固定 revision `9e53b8a809d2ab98e3e6a55b2b2dbf94b4c1e84a`。59 文件的固定摘要和张量/LoRA/分词器检查通过。
- A800-SXM4-80GB、16 核 CPU 配额、120 GiB 内存；所有数值/编译/渲染线程均为 1。CPU 仿真与 GPU 原生推理分开。
- 官方 `serve_decide.py` 未修改，BF16 基座＋rank32 LoRA，无量化；System 1、`thinking=off`、`strategy=single`、`max-num-seqs=8`。
- 官方文本和实际 RGB 请求均通过。vLLM 0.32.0、Torch 2.13.0+cu130、Transformers 5.17.0，完整环境 freeze 留档。
- 稳态显存约 74.3 GiB（权重本身 51.54 GiB，其余为 KV 缓存等）；当前配置能在这张 80GB 卡运行。

## 当前评测定义

- 用户选择的“视觉问答＋控制器”路线；这是参考官方简单机器人示例构建的 RM75/LIBERO 扩展，官方没有发布完整 LIBERO 策略。此前直接电机动作的未完成诊断已停止并保留，不计本次结果或均值。
- 输入：完整自然语言指令＋实际顶视正交 RGB/agentview RGB＋实测本体状态＋最近 3 个控制动作。两张 384×384 RGB 拼接为 768×384；十字仅标记已知机器人位置。不给物体坐标、掩码、目标真值或官方答案。
- 模型回答剩余关系、可抓部位、接近姿态、左右/上下/高度、机构方向和状态。控制器负责真实 RM75 定向、视觉伺服、夹爪闭合、抬升、搬运、释放和后退；开闭抽屉/门及开关使用视觉反馈。没有物体附着、传送或目标 qpos 写入。
- RM75、implicitfast、timestep=0.002s、控制 20Hz；每个实际步 25 个物理步，每个命令最多执行 4 个实际步。推理期间物理暂停。每步平移≤6mm、旋转≤0.04rad、关节目标增量≤0.1rad；逆解只用机器人自身状态。
- 上限：Spatial 220、Object 280、Goal 300、Long 520 个实际控制步；一个四步命令计四步。XY/高度对齐阶段最多 36 次观察，语义子任务最多 8 个。高度阶段有台面限幅；这不是完整碰撞规避保证。
- 无客户端重试或响应缓存；保留官方前缀缓存。同一时刻仅一个仿真 worker，模型问题小批量并发最多 4 个。
- 范围：40 基础任务×position/task 两类×50 初态＝4000 回合。当前仅原固定三题，不能以 smoke 结果代替正式成功率。

## 实测完整回合

| task/init | 任务族 | 任务成功 | 控制步/上限 | 完整耗时 | 原生 HTTP 请求 | 模型往返 wall | IK wall |
|---|---|---|---:|---:|---:|---:|---:|
| 26/14 | libero_goal | 否 | 300/300 | 207.40s | 111 | 46.03s | 120.04s |
| 0/25 | libero_spatial | 否 | 220/220 | 69.48s | 84 | 31.01s | 1.91s |
| 43/3 | libero_spatial | 否 | 220/220 | 99.39s | 94 | 37.02s | 24.83s |

三题平均完整 worker 耗时 **125.42s**，含 worker 启动的队列平均 **126.30s**。外部付费 API 调用 0、费用 $0；不含服务器租金。

## 验收及边界

- 11 项控制器回归、12 方向实际控制、两相机独立投影核验；全部 4000 初态文件的有限性/唯一性检查通过。80 条件均以 init=0 完成真实接口及非机器人初态精确保持检查；原固定三题另用各自 init 完成完整实测。这些不是 4000 回合测试，也不代表 40 任务均已成功完成。
- 三题独立重建实际 RGB 与完整请求摘要，核对原始响应和官方 argmax，逐命令重放整个控制器状态机，核对关节/FK/旋转/手爪限幅、物理时钟与官方成功判分。重放没有追加模型请求或推进物理。
- 独立审核耗时 96.20s，与上述回合均值分开。`PILOT_COMPLETE.json`、`INDEPENDENT_AUDIT_PASS.json`、`PILOT_ACCEPTED.json` 均保留在服务器运行目录。

首次审核曾因与 worker 不同的渲染导入顺序导致 PNG 不一致。修正审核器初始化顺序后重新严格审核已有轨迹，没有重跑模型、改变成绩、放宽像素或动作容差。修正版另存 `native_tools_v1/audit_replay_import_order_v2.py`，旧冻结审核器、失败日志和现场保留；PASS 回执同时记录新审核器和原冻结源清单的 SHA256。

失败表示模型＋当前控制器系统在本回合未完成官方目标；无数值/HTTP错误不能单独证明全部失败均由模型自身造成。IK 限幅/退回等实际控制信息完整保留，见下表。

| task/init | 结束原因 | 不可达/保持次数 | 局部 IK 退回次数 | 最后阶段 |
|---|---|---:|---:|---|
| 26/14 | environment_action_limit | 108 | 31 | lift |
| 0/25 | environment_action_limit | 0 | 0 | destination_xy |
| 43/3 | environment_action_limit | 41 | 34 | source_z |

## 4000 回合工期估计

1. 按三题完整队列耗时均值线性外推：**5.85 天**。
2. 若四个任务族均跑满上限，共 1,320,000 个实际控制步；沿用本次完整回合的每步成本与启动开销，容量规划场景为 **7.67 天**。

只有三题、只覆盖 Goal/Spatial，Object/Long 尚无完整 GPU 样本，不能把两种估计当作置信区间或承诺截止日期。真实耗时会随提前终止、视觉问题数量、IK 退回和目标机性能变化。下载、安装、首次编译/模型加载与独立审核不混入回合均值；正式全量审核如启用，还须另计。

三题当前每题输出 1.65 MiB, 1.41 MiB, 1.47 MiB，线性外推 4000 题约 5.90 GiB（不含全量审核、录像、日志增长）。当前数据盘空闲 6.51 GiB；正式测评前需单独规划存储余量，不应现在自动启动。

## 代码与复核位置

- 本地代码：本报告所在目录；服务器冻结源 `visual_source_v2`，有效运行根 `/root/autodl-tmp/baseline3_jev27b_vl_20261018/visual_runtime_v2`。
- 源清单 SHA256：`b7a925a117bab17257c30fa56a698069b7352144d19a86b9df19f93abf36dc0e`。现有冻结不能热改。
- 汇总：`PILOT_SUMMARY.json`、`REPORT_BASELINE3.md`；逐题：`result.json`、`native_raw_responses.jsonl`、`requests.jsonl`、`commands.jsonl`、`control_trace.jsonl`、`trajectory.npz`、初末图像。
- 本地 `pilot_results_snapshot.json`、`TIME_ESTIMATE.json` 保存本报告对应的新鲜证据和计算。
- 当前 campaign 仅提供三题测试和汇总，无正式 4000 入口；正式队列、目标 AMD 复现和 GitHub 发布均为后续单独工作。

## 论文表格口径

主表可放在用户确认的 RM75 组内，方法名标记为“JEV-27B-VL＋visual-question/controller（our adaptation）”，并公开输入、控制器、预算与版本。其他 baseline 保留各自模型所需策略；这比较完整系统，不是仅替换模型的消融。公开 Panda 方法放文献参考组，不跨机器人直接排名。

## 官方参考

- [固定版本模型说明](https://huggingface.co/autotrust/JEV-27B-VL/blob/9e53b8a809d2ab98e3e6a55b2b2dbf94b4c1e84a/README.md)
- [作者视觉问答机器人示例](https://huggingface.co/autotrust/JEV-9B/blob/7ac669b8fb476ba926491e3d1c39f9330d68dbed/vl/demos/robot_arm.py)
- [LIBERO-Pro 官方代码](https://github.com/Zxy-MLlab/LIBERO-PRO)
