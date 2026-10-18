# JevBot Baseline 1 测评交接文档——AMD MI325X / MI355X

更新：2026-10-18。项目：**JevBot: Decision Models Shaping the Future of Efficient Embodied Control**。

本文是测评交接文档，组织形式参考 `HANDOFF_TRAINING_v3.md`。该训练文档中的训练命令、账号凭据、训练检查点和八卡配置不适用于本次测评。使用 **一张经确认空闲的 AMD MI325X或MI355X**，记录实际型号。Baseline 2 与它共用服务器，但只进行 CPU 仿真并调用远程 API。

> **2026-10-18 V8更新：先阅读 [放置阶段修复](PLACE_REPAIR_V8.md) 和 [AMD重新验收流程](AMD_RECOVERY_20261018.md)。** 已修复CPU渲染冲突、重试日志重名、模型选方向后又改变放置目标的问题，限定单次lower幅度，并使用固定动作时钟。按负责人要求，移除AMD/NVIDIA选择及confidence一致性的强制门槛；保留本次输出格式、NaN/Inf、HTTP、场景、控制与独立判分检查。新版五题须在目标AMD重新验收；本次发布不等于真实GPU闭环已复测。这里不启动训练。

## 1. 当前状态与具体任务

Baseline 1 的 RM75 测评链路已在原 NVIDIA RTX 3090 服务器上跑通。该服务器切换为无卡模式后，冻结的 V6 测评停止。导出的成绩记录包含 **840 个唯一有效回合，其中 38 个成功**。这是一批未完成的测评记录，不能视为完整 benchmark 成绩。原服务器必须保持停止；它原有的两项桌面端监督自动化已删除。

旧MI355X已完成五个完整诊断回合（0/5）。此前额外设置的跨GPU confidence门槛现已按负责人要求移除，不再据此阻止正式测评。新放置控制器V8和固定时钟需要在自身硬件重新验收，然后建立从零开始的新AMD批次。不能将旧五题或840个NVIDIA回合当作新版成绩，也不要求新五题成功率必须大于0。

| 项目 | 冻结设置 |
|---|---|
| 模型 | `Maincode/matilda-jev-fp4`，保留原始打包权重和决策读出层 |
| 机械臂 | RM75，使用已适配的官方 LIBERO-Pro 场景 |
| 测评范围 | 仅 `position` 和 `task` 两类扰动 |
| 总量 | 40 个基础任务 × 2 类扰动 × 50 个初态 = **4000 回合** |
| 任务索引 | 0–39 为 position；40–79 为 task |
| 初态索引 | 0–49，每个条件使用提供的 50 个唯一初态 |
| 基础任务族 | Spatial、Object、Goal、Long（`libero_10`），每族十个任务 |
| 策略上限 | 每回合最多 100 次决策；保留提前终止的回合 |
| 动作时钟（新版） | `fixed-0.96`：每个实际执行的非终止决策60帧×8物理步=0.96 s，与推理wall时间分离 |
| 最大物理预算 | 250启动步＋100×480动作步=48250步，即最多96.5 s仿真时间；提前终止可更短 |
| 仿真 | MuJoCo 3.3.2，`implicitfast`，物理步长 0.002 s，每个控制帧推进 8 个物理步 |
| 放置控制器（新版） | `rm75_place_geometry_v8`；统一模型与IK目标；lower每轴最多0.03 m，lift最多0.06 m |
| 逆运动学 IK | 冻结的 scratch 实现，2000 次迭代，保留原有确定性起点 |
| Worker／故障期限 | 单个串行测评 worker；基础设施故障期限为 600 秒 |
| 成功判定 | 在实际 RM75 物理状态上计算官方 LIBERO 谓词 |
| 基础设施故障回合 | 保存现场、隔离、排除出成绩分母并停止；不得自动补跑 |

**Object 基础任务族仍在范围内。** 不运行 `object` 扰动，不等于排除 Object 任务族。不得在本批次名下启动 object／semantic／environment 扰动、训练或其他策略。旧交接文档中每任务 500 回合的要求已由负责人纠正为 50 回合。Euler 积分器和 100 次决策上限都不是那份原始文档明确规定的强制规则；本文记录的是之后已冻结的测评设置。

## 2. 压缩包内容与溯源

本目录是原交接压缩包的展开代码，包含全部脚本、官方场景资源、80 组任务／初态和历史证明。使用 GitHub 克隆版本的 `baseline1_amd_handoff/`；无需下载 ZIP。

| 目录／文件 | 用途 |
|---|---|
| `original_runtime/` | 未修改的 V6 适配器、队列、测试及原始配置清单；供溯源，不作为启动目录 |
| `tools/` | 路径迁移、ROCm 服务、验收、CPU 回放及带保护的协调程序 |
| `shared/official_code/` | 固定版本的官方 LIBERO-Pro 代码和场景资源，不包含 `.git` 或凭据 |
| `shared/benchmark_inputs/` | 全部 80 个 BDDL 文件、原始初态文件及精确转换的 NumPy 文件 |
| `shared/robot_meshes/` | 原来通过服务器绝对路径引用的八个 RM75 网格文件 |
| `shared/model_runtime/` | 归档的模型代码、分词器／配置、读出层、许可证和权重校验清单 |
| `shared/model_golden_queries.json` | 18 组已保存的推理输入，包含问题／选项顺序和原始回答 |
| `provenance/old_results/` | 旧 840 回合的成绩记录，以及每回合 result／binding 元数据 |
| `provenance/old_validation_receipts/` | 历史数值、IK 和执行验证证据 |
| `PACKAGE_HASHES.json` | 所有交付文件的 SHA256 清单 |
| `LOCAL_MIGRATION_VALIDATION.json` | 本地源码、输入和保护机制检查结果；明确不代表 AMD 运行验收 |

官方代码版本：`eafdb809426b13153aa1e4c42d6601844217dfec`。数据集版本：`c86fc3b8293185a6f373677018ff3e37f8391602`。

**仓库代码不包含：** 十一个大模型权重分片、虚拟环境、旧 840 回合的全部录像／请求日志、SSH 私钥、API 密钥、Hugging Face／W&B／GitHub token，以及含有凭据的训练交接文档。小型决策读出层已包含在包中。按下文下载公开的打包权重，不得替换为 BF16 源模型或新训练的 JevBot 检查点。

## 3. AMD 的具体适配方案与限制

该检查点的 FP4 格式为 W4A16：E2M1 打包权重、E4M3 分块标度，计算使用 BF16。它不要求原生 FP4 GEMM。发布方记录了 AMD MI355X 上的运行情况，可作为采用 ROCm 路线的依据，**但不能证明 MI325X 已兼容**。[模型说明](https://huggingface.co/Maincode/matilda-jev-fp4)。

| 原 NVIDIA 实现 | MI325X 迁移方案 |
|---|---|
| PyTorch 2.14.0 + CUDA 13.0 | 在独立环境中使用 PyTorch 2.14.0 + ROCm 7.2 |
| 设备字符串 `cuda:0` | 仍使用 `cuda:0`：PyTorch 的 HIP 后端沿用 CUDA 命名空间 |
| 每次使用时通过 portable Triton 解包权重 | 先验收 **reference** 后端；它缓存从相同打包权重解码得到的 BF16 矩阵 |
| 原生 `scale.float()` 转换 | 软件位解码器保留 E4M3fn 字节含义，避免在 MI325X／gfx942 上进行原生 FP8 格式转换 |
| NVIDIA 显存监测 | 由本地回环服务报告 HIP 已分配／保留显存；该值只描述本模型，不代表整张卡的总占用 |
| 在线 EGL 录像，双 640×640 视角、25 fps | 在相同采样点保存实际状态，再以 256×256 分辨率离线生成 CPU 录像 |
| 原绝对路径、PID 和 Git 工作区检查 | 迁移资源路径，记录新的 PID／启动时间，使用导出版本号和源码哈希检查 |

ROCm 仍使用 `torch.cuda`；`hip:0` 不是 PyTorch 的设备命名约定。[PyTorch HIP 语义说明](https://docs.pytorch.org/docs/stable/notes/hip.html)。

reference 后端保留 **同一份量化权重**，只是将其解码用于 GEMM；它不会恢复成原始未量化模型。规划显存时，应考虑打包权重与解码后的 BF16 矩阵合计约 70 GB，且还未计入其他缓冲区；必须实测峰值。MI325X 的显存容量显著大于原 3090，但仍需核对其他进程占用后剩余的可用容量。

软件标度解码器已在 CPU 上对全部 256 种字节编码与原生转换进行核对，包括带符号零和 NaN；仍须通过目标 GPU 上的检查。小张量后端测试先将 FP4／标度结果与独立 CPU 位解码器比较，再在可用时检查 portable 解包。**不得把检查点的 E4M3fn 标度重新解释成 AMD FNUZ 格式。** 若 reference 转换、标准注意力或 FLA 循环内核失败，应保留日志，并在新版本中修复后端。仅选择 SDPA 并不能移除所有 FLA 内核。不得安装 CUDA 专用 FlashAttention，也不得替换 ROCm wheel 提供的 Triton。[FLA 后端依赖配置](https://github.com/fla-org/flash-linear-attention/blob/main/pyproject.toml)。

### 必须明确记录的结果可比性细节

继承的控制器根据 **实际测得的决策延迟**，再加上缓存命中保留的逻辑延迟，确定控制帧数：

```text
n_frames = clamp(round(controller_duration / (8 × 0.002)), 1, 60)
```

因此，旧实现的推理变快可能改变轨迹。负责人现已委托选择适合主表的规范方案：**新版默认 `fixed-0.96`**，保留原单次物理上限、100决策、IK和动作插值；新增V8放置目标一致性与下降幅度约束，独立记录真实推理耗时；新建目录并重新验收。旧 `latency-v6` 仅保留供历史诊断，本版正式入口拒绝该时钟。**旧840回合、旧AMD诊断及新固定时钟成绩不得混合。** 见 [动作时钟说明](AMD_RECOVERY_20261018.md#5-动作时钟与主表口径)。

固定的是仿真时间，0.96秒是本RM75控制器的自定义参数，**不是LIBERO-Pro官方规定**。官方LIBERO环境默认20 Hz，LIBERO-Pro示例使用任务族动作上限；不要将本实现标成原生Panda协议。公开Panda分数按负责人要求单列文献参考。RM75组可以比较完整系统，但必须披露模型各自的观察、控制频率、决策/物理预算；baseline2/4此次不变，不能声称其全部预算已与baseline1统一。


### LIBERO-Pro 是否还需要下载？

**本次 position＋task 测评不需要额外下载 LIBERO-Pro，也不需要 imitation-learning demo／训练数据。** 仓库已经包含固定官方代码、实际使用的场景资源、RM75 网格、80 个任务条件及每条件 50 个官方初态。

| 本次使用的内容 | 包内位置 |
|---|---|
| 固定官方实现及完整场景资产 | `shared/official_code/`，场景资产在 `libero/libero/assets/` |
| 80 个正式 BDDL 任务文件 | `shared/benchmark_inputs/bddl/` |
| 80 组初态数组，每组 50 个唯一初态 | `shared/benchmark_inputs/init_numpy/` |
| 原始初态文件，供哈希与溯源检查 | `shared/benchmark_inputs/init_original/` |
| RM75 网格与本体参数 | `shared/robot_meshes/` 和 `original_runtime/source/rm75.xml` |

`prepare_run.py` 会创建配置并指向这些冻结资源。先运行 `verify_package.py` 检查文件完整性；不要再用 `pip install libero` 或另外克隆最新 benchmark 来覆盖这套资源。`unused_training_datasets` 是未使用的配置占位，不需要创建或下载训练数据。

额外准备项只有运行环境／系统图形库、baseline1 的 11 个大型 FP4 分片、baseline2 的密钥／可用余额／网络隧道。接收者需要有这个私有 GitHub 仓库的读取权限，使用自己的 GitHub 账号认证；本机的授权 token 不随交接传递。

## 4. 服务器准备与目录布局

下文命令均为 **学长服务器上的 Linux 命令**；Baseline 2 文档中另有明确标注的隧道命令。选择独立的本地数据目录，保持训练代码目录和训练环境不变。

在独立数据目录克隆仓库。源码留在新测评目录；模型、环境、运行输出均放在仓库之外：

```bash
export BASE="$HOME/jev-evaluation"
mkdir -p "$BASE"
cd "$BASE"
git clone https://github.com/AIGeeksGroup/MatildaJevBot.git repo
export EVAL_SRC="$BASE/repo/evaluations/rm75_libero_pro_amd_20261013"
export PKG1="$EVAL_SRC/baseline1_amd_handoff"
export RUN1="$BASE/runs/baseline1_rm75_v8_20261018"
export CKPT="$BASE/models/matilda-jev-fp4"
source "$PKG1/tools/threads.sh"
python3.12 "$PKG1/tools/verify_package.py"
```

预期输出为 `PACKAGE_HASHES_PASS`。不得修改不可变的包内文件来绕过检查。`prepare_run.py` 会生成新的可运行副本，并拒绝覆盖非空运行目录。

模型、测评、监督、渲染进程及 **每个 tmux shell** 都必须加载 `threads.sh`。新增Rayon及TorchInductor编译线程上限也为1。它将 OMP／MKL／OpenBLAS／NumExpr／Numba／MAX_JOBS／LP 的线程上限设为 **1**。每个 baseline 一个 worker，意味着服务器上同时最多两个串行测评 worker，不是每张卡运行大量 worker。模型服务的 GPU／运行时辅助线程可能超过一个；数值 CPU 线程池与实际测评 worker 分别受限。

通过 `amd-smi`／`rocm-smi` 及管理员提供的工具检查显卡。设置可见设备前，先确认空闲物理 GPU。只使用 **一个** 可见性屏蔽变量，例如：

```bash
export ROCR_VISIBLE_DEVICES=0    # CHANGE 0 to the confirmed idle physical card
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
```

可见设备会映射成逻辑 `cuda:0`。重映射后，不要再应用第二个物理卡序号。不得停止其他人的任务或升级共享驱动。若主机驱动栈要求特定环境／容器，应使用管理员认可的 ROCm 7.2 环境／容器。

建议预留若干专用 CPU 核、至少 32 GB 可用主机内存用于开始验收，并为环境、检查点和保留日志预留 **200 GB 本地空闲磁盘**。这些是规划预留量，不是已实测的峰值保证。正式启动前应测量实际占用，避免再次使用原来的 0.5 核／2 GB 无卡配置。若缺少 CPU 渲染所需系统库，请通过管理员安装：`libosmesa6`、`libgl1`、`libglfw3`、`ffmpeg`、`unzip`。

## 5. 安装独立环境与指定模型

### 5.1 CPU 测评环境

```bash
python3.12 -m venv "$BASE/.venv-eval"
export EVALPY="$BASE/.venv-eval/bin/python"
"$EVALPY" -m pip install -r "$PKG1/requirements-eval.txt"
"$EVALPY" -m pip check
"$EVALPY" -m pip freeze > "$BASE/evaluation_environment.txt"
```

原测评进程实际不需要本地 Torch 模型；该 requirements 文件包含仿真依赖。代码从包内固定的官方快照加载。不得用最新、未固定版本的 LIBERO 或 robosuite 覆盖它。若缺少指定版本的 wheel／依赖，应作为安装故障明确解决，不能默默降低数值软件栈版本。

### 5.2 ROCm 模型环境

```bash
python3.12 -m venv "$BASE/.venv-model-rocm"
export MODELPY="$BASE/.venv-model-rocm/bin/python"
"$MODELPY" -m pip install torch==2.14.0 torchvision==0.29.0 \
  --index-url https://download.pytorch.org/whl/rocm7.2
"$MODELPY" -m pip install -r "$PKG1/requirements-model.txt"
"$MODELPY" -m pip install --no-deps fla-core==0.5.2 flash-linear-attention==0.5.2
"$MODELPY" -m pip check
"$MODELPY" -m pip freeze > "$BASE/model_environment_rocm.txt"
"$MODELPY" -c 'import torch,triton; print(torch.__version__,torch.version.hip,triton.__version__); assert torch.version.hip and torch.cuda.is_available(); assert torch.cuda.device_count()==1; print(torch.cuda.get_device_name(0),torch.cuda.get_device_properties(0))'
```

指定的 ROCm wheel 已发布在 [Torch 索引](https://download.pytorch.org/whl/rocm7.2/torch/) 与 [torchvision 索引](https://download.pytorch.org/whl/rocm7.2/torchvision/)。训练示例中的较旧 Torch 版本不能直接替代本模型运行时。保留 ROCm 提供的 Triton。`--no-deps` 用于防止注意力依赖包替换已选定的加速器软件栈；应解决 `pip check` 报告的真实缺失依赖，并保存安装版本。若涉及 ROCm Triton 的发行包名称不匹配，应先核对，不能盲目安装 CUDA 版本。

### 5.3 下载并校验打包权重

下载工具使用独立环境，避免改变已经配置好的 ROCm 模型依赖。该检查点公开可下载；本交接不提供账号 token。

```bash
source "$PKG1/tools/threads.sh"
python3.12 -m venv "$BASE/.venv-download"
"$BASE/.venv-download/bin/python" -m pip install --upgrade huggingface_hub
"$BASE/.venv-download/bin/python" -m pip freeze > "$BASE/download_environment.txt"
export HFCLI="$BASE/.venv-download/bin/hf"
```


```bash
"$HFCLI" download Maincode/matilda-jev-fp4 \
  --revision c69aaec24282c670120a908a9a905d6448dff8a7 --max-workers 1 --local-dir "$CKPT"
"$EVALPY" "$PKG1/tools/verify_checkpoint.py" --checkpoint "$CKPT" --package "$PKG1"
"$MODELPY" "$PKG1/tools/verify_fp4_backend.py" --checkpoint "$CKPT" \
  --output "$BASE/fp4_backend_probe.json" > "$BASE/fp4_backend_probe.log" 2>&1
cat "$BASE/fp4_backend_probe.json"
```

`verify_checkpoint.py` 校验发布权重的哈希，包括全部十一个分片和读出层；随后覆盖为归档的模型代码／配置／分词器，并应用已声明的 E4M3fn 位解码补丁。`AMD_RUNTIME_PATCH.json` 记录原代码和补丁后代码的哈希；打包权重不变。下载权重必须匹配，不能自动换用更新权重。附加模型服务后，检查点应保持不变。reference 后端必须通过独立位解码检查。portable 检查失败时不得使用 portable；reference 检查成功后，仍需完成下述完整模型检查。

## 6. Baseline 1 验收：依次完成每一步

### 第一步：仅启动模型服务

在专用 tmux shell 中恢复第 4–5 节的变量、加载线程限制，并选择单张空闲卡，然后执行：

```bash
source "$PKG1/tools/threads.sh"
export SERVICE_DIR="$(mktemp -d "$BASE/model-service-XXXXXXXX")"
export SERVICE_ID="$SERVICE_DIR/identity.json"
"$MODELPY" -u "$PKG1/tools/model_service.py" --checkpoint "$CKPT" \
  --backend reference --port 8899 --identity-file "$SERVICE_ID" \
  > "$SERVICE_DIR/service.log" 2>&1
```

该命令会持续占用模型服务会话。将实际SERVICE_ID路径复制到CPU shell；不能在CPU shell重新生成另一个SERVICE_DIR。在另一个 shell 中检查 `http://127.0.0.1:8899/health` 和服务就绪日志。必须确认模型为 `matilda-jev-fp4`、后端为 `reference`、HIP 版本非空、设备为实际的MI325X/MI355X，且包含 `runtime_fingerprint`、显存占用合理。服务只监听本地回环地址。若 8899 端口已由其他服务占用，应停止准备并核对归属，不得挤占。

### 第二步：迁移路径并冻结新测评批次

推荐使用 [修复流程](AMD_RECOVERY_20261018.md) 第4节的 `b1_acceptance_pipeline.py` 一次顺序完成验收并隔离日志。以下手工步骤继续保留用于定位；仍需验证本次模型输出有效性和精确缓存，但不要求与旧GPU输出一致。不能使用旧诊断目录。

```bash
source "$PKG1/tools/threads.sh"
"$EVALPY" "$PKG1/tools/prepare_run.py" --baseline 1 --run-root "$RUN1"
"$EVALPY" "$PKG1/tools/attach_model.py" --run-root "$RUN1" \
  --identity-file "$SERVICE_ID"
```

附加服务时，会核验当前 PID、命令行和进程启动时间，记录检查点清单与服务源码快照，并冻结迁移后的源码。旧 PID、缓存验收证明、成绩、完成标记和旧模型在线证明不会导入新批次。不得在正式计分中途重新附加／重新冻结，掩盖代码或模型变化。

### 第三步：运行源码与队列故障测试

```bash
cd "$RUN1"
"$EVALPY" -m unittest -v test_v6_runtime_fixes
"$EVALPY" test_v6_runtime_fixes.py "$RUN1/v5_adapter_reference.py"
"$EVALPY" test_baseline1_phase_fault_guard.py "$RUN1"
```

所有测试都必须通过。测试覆盖：拒绝把容器放入自身／已完成子任务、最多三次重选、包含顺序的精确缓存键、缓存逻辑时长保留、冻结执行器／物理循环一致，以及注入数值／HTTP／缺失结果故障后队列停止。合成故障测试不是计分机器人回合。

### 第四步：验证模型输出与精确缓存（跨GPU一致性已移除）

```bash
"$EVALPY" "$PKG1/tools/golden_model_check.py" --run-root "$RUN1" --package "$PKG1"
```

要求schema3的 `cache_service_proof.json` 与当前源码、服务身份、时钟和18组固定输入绑定。每组两次本地HTTP＋一次精确缓存查询，共36次HTTP和18次缓存命中。只检查行数、选项顺序、有限/合法/归一化概率、choice/confidence与本次概率一致，以及精确缓存原样返回。**不要求choice与旧NVIDIA相同，不检查跨GPU confidence≤0.001或重复差≤1e-5。** 历史对比只记录，不参与放行；原问题/选项顺序仍保持。输出 `MODEL_OUTPUT_REPORT.json`，原始响应保存在 `golden_model_validation/`（历史目录名保留）。HTTP/畸形输出等真实故障保存 `MODEL_OUTPUT_CHECK_FAILED.json` 并停止。可选数值诊断不在正式验收必经链路中。

### 第五步：检查全部 80 个条件的接口绑定

```bash
"$EVALPY" "$PKG1/tools/b1_acceptance.py" --run-root "$RUN1" --stage bindings
```

要求 80/80 绑定回执及 `BINDING_PASS.json`。这些绑定测试不进行策略模型推理。RM75 安装高度必须根据每个场景的支撑面高度确定，不能重新给所有厨房／桌面使用同一个固定高度。每个任务和初态输入都须通过导出哈希检查。Worker 必须只有一个线程。

### 第六步：运行五个完整诊断回合

```bash
"$EVALPY" "$PKG1/tools/b1_acceptance.py" --run-root "$RUN1" --stage episodes
```

预先声明的顺序是任务 10、50、42、5、0，初态均为 0。每题执行完整回合，保留 100 次决策上限和 600 秒故障期限；任务 0 保存轨迹供录像验收。**五个回合都必须在没有基础设施或数值故障的情况下完成，但不要求任务成功。** 有效的提前结束、目标不可达或决策耗尽失败都必须保留。原来反复查询已完成子任务而不执行动作的循环不得再次出现。诊断成绩和耗时不得进入正式分母或正式平均耗时。

### 第七步：独立审核最终状态与 CPU 录像

```bash
"$EVALPY" "$PKG1/tools/audit_b1_acceptance.py" --run-root "$RUN1"
"$EVALPY" "$PKG1/tools/replay_trajectory.py" \
  --case "$RUN1/runtime_validation/task_000" \
  --output "$RUN1/runtime_validation/task_000/overview.mp4" --overview
"$EVALPY" "$PKG1/tools/b1_acceptance.py" --run-root "$RUN1" --stage finalize
```

快照审核使用适配判分器和独立索引的官方场景，检查实际最终状态，不新增推理或 `mj_step`。目标原子谓词及成功标志必须一致。渲染器必须报告软件渲染、GPU 禁用、单线程，且首／中／末帧可解码。还应查看录像及完整控制／请求日志。`--overview` 输出明确标注的、最多 12 帧的抽样延时录像，供快速视觉核验；它不是连续实时视频。不加该参数则按保存的全部状态生成 10 fps 回放。

只有本次模型输出/缓存检查、80绑定、匹配的 `AMD_INDEPENDENT_AUDIT_PASS.json`、录像验收和五回合证明齐全，才能生成schema2的 `AMD_ACCEPTANCE_PASS.json`；协调程序和公开队列启动前再次逐项核验。任一故障都会停止验收，应保留目录，排查后再使用新版本／新输出。不得反复重跑有效失败，直到其变为成功。

## 7. 正式启动、监督与恢复

上述七步全部通过后，在另一个持久 tmux 会话中运行正式协调程序。如果变量没有继承，应在该 shell 中重新设置 `BASE`、`PKG1`、`RUN1`、`EVALPY`：

```bash
source "$PKG1/tools/threads.sh"
"$EVALPY" -u "$RUN1/coordinate_split_v3.py" "$RUN1" > "$RUN1/coordinator.log" 2>&1
```

带保护的协调程序只启动 `phase1_position_task`，交错执行两类扰动和四个任务族，以一个 worker 测评全部 50 个初态索引。不会衔接第二阶段或自动训练。退出 tmux 前台并不会停止服务器任务；关闭服务器／容器会停止任务。依赖桌面机器的 API 隧道只影响 Baseline 2。

同时使用每回合即时故障保护和由学长负责的独立 **每三小时监督**。在单独的持久 shell 中加载线程限制，测评活动期间每三小时执行一次：

```bash
"$EVALPY" "$RUN1/monitor_baseline1_split.py" "$RUN1" --enforce \
  > "$RUN1/monitor_current.json"
df -h "$BASE"
du -sh "$RUN1"
```

读取本次新快照中的 `healthy`、`issues`、已保存告警、活动 worker 身份、有效完成数／成功数、正式平均耗时和 ETA。验收期间不要启用该正式测评监督。原桌面自动化不会监督这台新服务器。仅写入监督结果文件不等于已通知负责人；通知渠道需按团队现有方式另行安排。

发生数值警告、HTTP／接口故障、进程缺失、冻结源码／模型变化或超时，应保留原始日志、场景 XML、状态、任务／初态编号和版本；只停止身份确认后的自有队列／worker，排除中断回合，并通知负责人。数值有限本身不能证明每个规划／IK 失败都纯粹由模型造成。不得使用宽泛的 `pkill python`，重启其他人的模型，或删除失败尝试。

负责人主动要求停止时，应先标记 `USER_REQUESTED_STOP.json`，再中断前台协调程序。协调程序会向已核验的队列发送 SIGINT，让队列停止具有独立进程组的 worker。计划恢复时，只有核验身份、冻结文件、没有未解决的无效成绩／告警，以及当前保存输出后，才能使用同一协调程序继续。有效完成回合会跳过；已有但未完成的输出会 **阻止** 自动补跑。基础设施恢复必须记录对该次尝试的处理，不能保留告警却绕过保护继续运行。

重启模型服务会改变其身份。不得默默覆盖身份快照后继续计分。应归档原因、核验权重／源码，并在已声明的恢复方案或新测评版本中重新完成相关验收。

## 8. 耗时、存储与单卡共用

从导出成绩记录统计的旧 NVIDIA 正式完整回合：

| 正式完整回合样本 | 回合数 | 平均实际耗时 |
|---|---:|---:|
| 全部 | 840 | 148.51 s |
| 达到 100 次决策 | 514 | 210.40 s |
| 未达到 100 次即结束 | 326 | 50.92 s |
| 在线录像回合 | 24 | 171.56 s |
| 无录像回合 | 816 | 147.83 s |

用旧总体均值外推，4000 回合约需 **6.88 天**，但这不是 AMD 耗时估计，且旧样本采用了不同的在线录像实现。应直接测量 AMD 验收耗时；正式开始后，只用 **正式完整回合** 估算剩余时间，并分别报告提前终止／满 100 次决策、保存轨迹／不保存轨迹的样本。不得将 20 次决策测试乘五、假定每回合 48 s，或把缓存复用的逻辑时长加入实际 wall time。

冻结缓存只在单回合内生效，模型、完整状态、问题文本及插入顺序都必须完全一致。分别报告 `logical_requests`、`http_requests`、`cache_hits` 及实际 HTTP／模型／控制耗时。模型在持久服务中只加载一次，但新观测仍需要推理。

只有 24 个预选正式回合保存录像轨迹：两类扰动中，基础任务索引 3、6、9、13、16、19、23、26、29、33、36、39 的初态 0。录像离线生成，不参与官方计分。每回合不会输出模型检查点大小的文件。应保留日志／结果／快照，并实测每个完整回合的文件字节数，额外预留故障现场和录像空间。仅仅因为是推理代码，并不能保证存储增长很小。

先单独启动 Baseline 1，观察稳定状态的延迟／主机内存／显存，再运行 Baseline 2 的 CPU 三题测试。比较共用前后 Baseline 1 新正式完整回合的耗时。两者都限制数值线程且各自只有一个 worker，但 CPU、内存、磁盘和模型服务延迟仍共享，**未经实测不能承诺完全互不干扰**。CPU 回放不得分配 GPU。若 Baseline 1 出现故障或持续资源压力，应暂停新加入的负载。

## 9. 最终验收与交付

必须同时满足：

1. `AMD_ACCEPTANCE_PASS.json` 与冻结源码哈希匹配。
2. `phases/phase1_position_task/COMPLETE.json` 确认完成 4000 回合。
3. 恰好 4000 个唯一有效 `(task_index, init_index)`，完整覆盖 0–79 × 0–49，且不存在未解决的基础设施故障回合。
4. 存在 `COMPLETE_TWO_PERTURBATIONS.json` 和根目录 `COMPLETE` 标记。
5. 保存源码／模型／后端／环境清单、完整成绩记录、result／binding／request／control 文件及选定录像验收结果。

报告总体、两类扰动分别以及四个基础任务族分别的成功率。每类扰动分母为 2000。最终报告必须明确模型、RM75 几何／文字观测、控制预算、`implicitfast`、后端／硬件和本次迁移协议版本。这是负责人定义的 **RM75 适配 LIBERO-Pro 协议** 的结果，不能自动视为与公开图像输入 VLA 完全同口径的成绩。

向负责人交付汇总、数量／唯一性检查、冻结哈希、完整现场位置、有效失败和隔离故障历史。旧 NVIDIA 成绩单独保留。本次完成不代表授权继续其他三类扰动、训练、新模型或自动重跑。

## 10. GitHub 版新增：自动汇总与中止报告

正式协调程序每 30 秒更新 `LIVE_MONITOR.json` 和 `reports/LIVE_SUMMARY.json`。正常结束、故障停止或收到正常终止信号时，自动写入：

- `reports/FINAL_SUMMARY.json`：实际有效回合、成功／失败、覆盖率、满 100 决策／提前结束耗时、采集轨迹／不采集耗时、请求与缓存次数、完整回合均值及剩余时间粗估。
- `reports/RESULT_REPORT.md`：中文结果报告。
- `reports/BY_GROUP.csv`：两扰动及四个任务族分组。
- `reports/BY_TASK.csv`：80 个条件逐任务结果。

只有 4000 个唯一有效回合、成绩记录哈希与完成证明对应，且不存在未解决异常时，`complete_verified` 才为 true。部分成绩清楚标注为部分结果；旧 840 回合及验收五题不会进入新正式统计。

若服务器强制关闭或进程被 SIGKILL，任何程序都无法保证执行 finally。恢复只读访问后先保存现场、确认进程状态，再单独生成中止报告，不重新调用模型：

```bash
source "$PKG1/tools/threads.sh"
"$EVALPY" "$PKG1/tools/evaluation_report.py" --baseline 1 --run-root "$RUN1" --lifecycle STOPPED
```

接收者先执行第 6 节全部七步验收，再启动第 7 节正式队列。源码适配及 CPU 回归通过不代表 MI325X 实测完成。独立监督仍按第 7 节至少每三小时检查冻结源码、模型、队列、日志和磁盘，不以最近快照代替当前检查。不得使用 `python -O` 禁用协议断言。
