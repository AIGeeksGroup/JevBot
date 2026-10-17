# AMD MI325X 安装分支：待目标服务器验收

本轮实际测试的是 NVIDIA A800。下述为根据官方安装说明准备的 AMD 分支，**未在 MI325X 实测，不应直接启动4000回合**。模型官方验证记录为 ROCm7.2/MI355X；MI325X 必须重新通过同样场景、原生RGB及三题独立审核。A800耗时不能直接作为MI325X耗时。

先使用管理员已配置好的、与MI325X/宿主驱动匹配的Linux ROCm7.2环境，兼容关系对照 [AMD官方矩阵](https://rocm.docs.amd.com/en/docs-7.2.2/compatibility/compatibility-matrix.html)。本脚本包不会升级宿主驱动。沿用 [从头配置步骤](NVIDIA_A800_SETUP.md) 第1节的目录和线程设置，准备独立 Python3.12.15 环境，不运行 install_nvidia.sh。

已核验官方稳定索引提供 Python3.12/Linux x86_64 的 [Torch2.14.0+rocm7.2](https://download.pytorch.org/whl/rocm7.2/torch/) 和 [torchvision0.29.0+rocm7.2](https://download.pytorch.org/whl/rocm7.2/torchvision/)。FLA0.5.2官方要求先从对应PyTorch索引安装后端，再安装匹配extra，避免混装CUDA/ROCm；见 [固定版本安装说明](https://github.com/fla-org/flash-linear-attention/blob/v0.5.2/INSTALL.md)。

```bash
# 使用独立的 Python3.12.15；BASELINE4_PYTHON 指向该环境。
"$BASELINE4_PYTHON" -m pip install \
  --index-url https://download.pytorch.org/whl/rocm7.2 \
  torch==2.14.0 torchvision==0.29.0
"$BASELINE4_PYTHON" -m pip install \
  'flash-linear-attention[rocm]==0.5.2' -r "$CODE/requirements_common.txt"
"$BASELINE4_PYTHON" -m pip check
"$BASELINE4_PYTHON" "$CODE/record_environment.py" \
  --base "$BASELINE4_BASE" --backend amd
```

渲染依赖包含libosmesa6、libglfw3、ffmpeg、tmux，由管理员在该隔离环境/容器内配置。加速版使用CPU OSMesa/llvmpipe，LP_NUM_THREADS=1，仿真进程隐藏CUDA/HIP；模型服务使用ROCm的PyTorch cuda设备接口，仍写cuda:0。冻结前显式export BASELINE4_RENDER_BACKEND=osmesa，重新完成全部准入并重新估时，不保证A800速度。本机EGL诊断有像素抖动，本发布版未采用该路径。

record_environment只验证固定包版本、ROCm/BF16可见性并写依赖凭证，不加载模型，也不证明FLA内核或完整评测已通过。随后按主配置文档执行权重校验、新目录冻结、离线/4任务族控制/80场景、serve、warmup、pilot、独立审核。任何失败先保留现场修复，不改为普通因果模型、量化模型或CPU推理来绕过验收。

正式运行仍需当前冻结版全部准入、存储投影及操作者明确启动。报告应注明实际AMD软件/驱动版本；不要合并不同版本或用A800的旧PASS文件替代本机验收。
