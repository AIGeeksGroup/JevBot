# baseline4：从 GitHub 到目标服务器

本文件为配置步骤。是否通过三题以 `PILOT_ACCEPTED.json` 和 `INDEPENDENT_AUDIT_PASS.json` 为准；不因文件存在或模型能加载就宣称测评通过。

```bash
git clone https://github.com/AIGeeksGroup/MatildaJevBot.git
cd MatildaJevBot
export REPO_ROOT="$PWD"
export CODE="$REPO_ROOT/evaluations/rm75_libero_pro_amd_20261013/baseline4_handoff/fast_v10"
```

## 1. 准备目录与共享素材

在 Linux 克隆 AIGeeksGroup/MatildaJevBot。设 `REPO_ROOT` 为克隆目录，`CODE` 为本 baseline4 目录。安装/冻结前先设置所有路径。需要可容纳约48.61GiB权重、环境及回合输出的存储；不能把全部内容放入单独50GB数据盘。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MAX_JOBS=1 LP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 RAYON_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false TORCHINDUCTOR_COMPILE_THREADS=1
export BASELINE4_RENDER_BACKEND=osmesa
export BASELINE4_BASE=/root/autodl-tmp/baseline4_eval
export BASELINE4_SYSTEM=/root/baseline4_system
export BASELINE4_RUN_ROOT="$BASELINE4_BASE/runtime_v1"
export BASELINE4_PYTHON="$BASELINE4_SYSTEM/env-model/bin/python"
mkdir -p "$BASELINE4_BASE/reference_snapshot"
git -C "$REPO_ROOT" archive d7fae85e555cd374b0510f0cd7169da7e4686d35 \
  evaluations/rm75_libero_pro_amd_20261013/baseline2_amd_handoff \
  | tar -xf - -C "$BASELINE4_BASE/reference_snapshot"
export BASELINE4_REFERENCE_PACKAGE="$BASELINE4_BASE/reference_snapshot/evaluations/rm75_libero_pro_amd_20261013/baseline2_amd_handoff"
python3 "$CODE/audit_reference_assets.py" --reference-package "$BASELINE4_REFERENCE_PACKAGE"
```

共享素材只取上述固定仓库版本，不受 baseline2 后续改动影响。全部2,550文件须通过摘要校验，包括官方源文件、场景XML/网格/纹理、RM75和官方初态。场景和测试初态已经包含在共享包中；不需要下载原始训练 demonstrations。本模型权重需要单独下载。不要忽略缺失文件；Windows长路径可能让普通打包静默漏文件，推荐在Linux完成克隆/归档。

## 2. 安装对应 GPU 的环境

NVIDIA A800：

```bash
bash "$CODE/install_nvidia.sh"
```

使用本轮固定 Python3.12.15、Torch2.14.0+cu130、torchvision0.29.0、transformers5.17.0、FLA0.5.2 等。要求驱动支持CUDA13.0。安装器不下载模型、不启动服务/仿真/正式队列，不需要API key。

AMD MI325X：不要运行 NVIDIA 安装器，不要混装CUDA wheels。官方要求 Torch2.14.0/torchvision0.29.0 等并记录 ROCm7.2/MI355X 验证；本次A800测试不能证明MI325X兼容。先准备MI325X驱动匹配的ROCm环境，确认 `torch.version.hip`、BF16和FLA/Triton内核，再安装与本包一致的其余模型/仿真依赖。应沿用ROCm提供的Triton，不允许普通依赖安装把它替换为CUDA版本。PyTorch ROCm使用 `cuda:0` 接口。不得为跑通而改精度、量化或改为因果模型。AMD必须在自己的环境完成全部准入；如固定版本运行时不可用，先解决依赖，不能启动正式成绩。

AMD的具体双阶段安装命令和官方来源见 [MI325X 分支](AMD_MI325X_SETUP.md)。依赖安装齐后记录准入凭证（不加载模型）：

```bash
"$BASELINE4_PYTHON" "$CODE/record_environment.py" --base "$BASELINE4_BASE" --backend amd
```

## 3. 下载固定权重与冻结新目录

```bash
export BASELINE4_RESOLVE_PROXY="${HTTPS_PROXY:-}"
python3 "$CODE/download_http.py"
"$BASELINE4_PYTHON" "$CODE/prepare_runtime.py" \
  --reference-package "$BASELINE4_REFERENCE_PACKAGE" --root "$BASELINE4_RUN_ROOT"
```

单流断点下载，逐文件核对官方SHA256/Git blob SHA1；模型revision固定，不用main分支。前两个主分片放SYSTEM/weight_shards，其余BASE/checkpoint，通过链接构成完整逻辑目录，迁移须包含两个物理位置。下载完成不等于模型/场景通过。冻结目录必须是新目录，不覆盖旧版本，不导入旧成绩。

## 4. 完整准入（新目录各执行一次）

```bash
bash "$CODE/validate_after_gpu.sh" check
bash "$CODE/validate_after_gpu.sh" control
bash "$CODE/validate_after_gpu.sh" fidelity
bash "$CODE/validate_after_gpu.sh" interfaces
```

离线25项、80×50初态清单、四任务族真实控制、12方向目标保真检查、80场景接口都要通过。可达的6mm目标必须达到至少5.9mm，防止近似IK把动作无故缩小。查看真实初态PNG，确认相机/物体/机器人安装；实际renderer须为单线程llvmpipe。故障保留现场修复，不作为模型任务失败。场景预检默认一个进程；资源足够时可显式export BASELINE4_PREFLIGHT_WORKERS=4，最多四个预检进程且每进程数值线程1；计分pilot/formal始终单worker。

在已export线程限制的tmux内启动一次持久模型：

```bash
bash "$CODE/validate_after_gpu.sh" serve
```

服务127.0.0.1:8904的health为READY、模型版本/源码摘要匹配后，在另一个线程受限终端：

```bash
bash "$CODE/validate_after_gpu.sh" warmup
bash "$CODE/validate_after_gpu.sh" pilot
bash "$CODE/validate_after_gpu.sh" summary
```

三题固定10/46、59/32、45/46，不换题刷分。pilot结束自动独立审核并汇总。模型提前finish且未成功也是完整有效失败；数值/接口/模型故障不计分，先隔离修复。独立审核会核对每次RGB输入、机器人状态、请求及控制数、限幅和原生判分，不额外推进物理或调用模型。

## 5. 决定正式开始后

```bash
bash "$CODE/validate_after_gpu.sh" formal
# 仅正常预算停止后的显式续跑：formal --resume
```

准入需当前冻结版控制、80接口、三题独立审核全部PASS，存储保守投影足够。不会因pilot结束自动启动4000。正式运行每回合和结束自动写JSON/CSV/中文汇总；只有4000个唯一有效回合完整后才写完成标志并提供正式主表分数。故障不自动重试，不启动后三扰动、训练或其他baseline。

耗时依据完整实测三题，分开安装、下载、首次编译/加载；三题均值的全量粗估需注明未覆盖Goal/Long及提前结束偏差。外部API费用0，服务器租金另计。RM75结果与公开Panda文献数据分组，不跨组排名。
