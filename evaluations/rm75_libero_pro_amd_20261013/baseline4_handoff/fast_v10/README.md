# baseline4 加速版：Matilda Decision v1 + RM75 primitive/repeat4

技术验收PASS：A800完整三题任务成功0/3，80场景与独立审核通过。完整queue均值50.260秒，按三题构成外推4000回合2.327天；非保证工期，AMD需重测。正式0/4000。[完整实测报告](validation_a800_fast_20261017/README_BASELINE4_FAST_VALIDATION_20261017.md)。本版改变动作空间与观测频率，不能与旧版合并成绩。

## 改动与保留的规则

| 项目 | 加速版 |
|---|---|
| 模型 | Maincode/matilda-decision-v1，固定 be4954283ee026a279b01ffe21b7579b10d4465d |
| 精度/接口 | 官方BF16主干、FP32 readout、noncausal_full_attention，原生 system_one；无量化/缓存/自动重试 |
| 输入 | 同一agentview 256×256真实RGB、文字指令、机器人关节/TCP/手指状态、最近3个实际执行动作 |
| 单次决策 | 1个原生Choice问题，16选项：xyz正负6项、旋转正负6项、开夹爪、闭夹爪、保持、finish；batch=1 |
| 执行 | 一个所选primitive最多重复4个控制步，每0.20仿真秒获取新观测；夹爪选项保持机械臂位置 |
| 每个控制步 | 0.05仿真秒，25个0.002s物理步，implicitfast；平移≤6mm、旋转≤0.04rad、关节目标变化≤0.1rad |
| 上限计数 | Spatial220/Object280/Goal300/Long520个实际控制步，未减少；完整跑满时模型请求分别55/70/75/130 |
| 中止 | 每个控制步后核验官方成功；finish且官方未成功为有效失败；数值/接口/模型故障隔离停止 |
| 渲染 | 单线程OSMesa/llvmpipe，替代旧softpipe；实际renderer须匹配，保持逐像素审核 |
| IK/判分 | 保留已核验的机器人运动学、非线性位姿求解和最终FK限幅；官方谓词独立核验 |
| IK加速 | 正常局部求解路径保留，24次迭代仍未结束时才切到有界TRF；合计预算≤2000，使用原FK限幅；无目标物体信息 |
| 范围 | RM75、position/task，40×2×50=4000；原随机三题10/46、59/32、45/46 |

减少的是每次观测的问题数和重新查询频率，并未把4步算成1步、缩短物理预算或用重复回答冒充真实推理。单轴primitive限制了同时多轴动作能力，也增加了开环执行长度，可能影响成功率；这是明确披露的策略取舍。模型推理期间物理暂停，因此20Hz是仿真控制频率，不是实时推理保证。

## 在新服务器运行

见 [配置步骤](NVIDIA_A800_SETUP.md)，设置 CODE 为本 fast_v10 目录。固定共享场景/初态在现有baseline2交接包的Git快照中，无需训练demo；完整模型仍需单独下载并校验26文件。所有数值/编译线程1。

```bash
export BASELINE4_RENDER_BACKEND=osmesa
# CPU渲染使用llvmpipe且LP_NUM_THREADS=1；模型仍在GPU上。
# 不升级宿主驱动，不将NVIDIA轮子安装到AMD机器。
bash "$CODE/validate_after_gpu.sh" check
bash "$CODE/validate_after_gpu.sh" control
bash "$CODE/validate_after_gpu.sh" fidelity
bash "$CODE/validate_after_gpu.sh" interfaces
# 在独立、线程受限终端中启动一次持久模型服务：
bash "$CODE/validate_after_gpu.sh" serve
# 另一个线程受限终端：
bash "$CODE/validate_after_gpu.sh" warmup
bash "$CODE/validate_after_gpu.sh" pilot
bash "$CODE/validate_after_gpu.sh" summary
```

三题完整结束后自动独立审核：按每次请求对应的实际控制步重放RGB/机器人状态，逐步核对primitive与4次重复映射、控制上限、FK限幅、物理时钟及原生判分。审核无新模型调用，无物理推进。必须以PILOT_ACCEPTED.json和INDEPENDENT_AUDIT_PASS.json确认通过，模型失败不会重刷。

25项离线检查、80×50输入、4任务族控制、12方向目标保真、80真实场景和原固定三题均要在目标冻结目录通过。修复后新建目录；不能只复制A800的PASS凭证到AMD。

## AMD与论文报告

本轮只验证NVIDIA A800，AMD MI325X需按 [AMD说明](AMD_MI325X_SETUP.md) 配置ROCm并重新验收。仿真与llvmpipe渲染仍在CPU，模型在AMD GPU；全部入口沿用同一后端，重新测量速度，不保证A800的加速幅度。EGL探测在本机出现少量1灰度像素抖动，未通过严格图像审核，因此本发布版不启用EGL；没有放宽图像哈希检查。

正式运行须操作者明确执行formal入口；本包不会因三题结束自动派发4000。故障停止不计模型失败，每回合及结束自动JSON/CSV/中文汇总。三题仅为工程验证，不进入论文完整成绩。RM75实测组与公开Panda参考组分开，不能跨组排名，也不能将不同输入/控制策略的结果解释为纯模型权重消融。

## 时间、费用和历史清理

只以本版完整三题实测估时，安装/加载/编译/预检/独立审核单独计时。只有Object/Spatial三题，未覆盖Goal/Long，工期是条件估计。外部API费用0，服务器租金另计。

用户已授权删除本机旧测试原始历史及临时安装文件；权重、依赖、共享素材与少量对照汇总保留。后续测试故障先留现场诊断，确认可复现后按授权清理，不能在审计前删除当前结果。

来源：[固定模型说明](https://huggingface.co/Maincode/matilda-decision-v1/blob/be4954283ee026a279b01ffe21b7579b10d4465d/README.md)、[MuJoCo渲染后端](https://mujoco.readthedocs.io/en/3.3.7/programming.html)。这是本项目的零样本机器人适配，模型官方未发布此LIBERO策略。
