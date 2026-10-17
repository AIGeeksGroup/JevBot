# baseline4：AMD MI325X逐步复现与测评验收

先在学长的MI325X完成原固定三题及独立审核，再显式运行 position/task 4000回合。本交接的策略与A800已验收版本一致；**本项目未在MI325X实测**，以下安装流程不能替代目标机验收。每一步失败都先停止定位，不能跳过准入直接跑4000。

## 1. 核对主机、存储与权限

使用Linux x86_64服务器和管理员已配置的ROCm 7.2兼容环境。MI325X及宿主系统/驱动的组合以 [AMD兼容矩阵](https://rocm.docs.amd.com/en/docs-7.2.2/compatibility/compatibility-matrix.html) 和 [Linux系统要求](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.2.2/reference/system-requirements.html) 为准；本仓库不安装或升级宿主驱动。容器须由管理员透传 `/dev/kfd`、`/dev/dri` 并赋予当前用户访问权限。

```bash
uname -m
cat /etc/os-release
ls -l /dev/kfd /dev/dri
rocminfo
free -h
df -h /root /root/autodl-tmp
```

`rocminfo`若不在PATH，可查看 `/opt/rocm/bin/rocminfo`。权限错误交管理员处理，不以虚假的GPU架构变量绕过。不要把NVIDIA容器、CUDA版Torch或 `install_nvidia.sh` 用到AMD。

资源要求：模型约48.61GiB BF16权重；加载器会经过主机内存，需至少“权重字节数+8GiB”的当前可用RAM，建议分配80GiB以上RAM。GPU准入检查至少72GiB总显存及“权重字节数+10GiB”空闲显存。MI325X容量足够，但仍须核对其他作业占用，不停止他人的作业。

建议为权重、环境、缓存及输出合计预留至少100GiB持久存储。单独50GB数据盘不能容纳全部内容。下面默认前2个权重分片和Python环境放SYSTEM，其余权重及输出放BASE；可在配置前改到容量充足的实际分区。正式入口还会根据三题输出体积保守投影，不足时拒绝启动，不会自动购买扩容。

## 2. 克隆仓库、配置每个终端

以下路径是示例；若替换路径，在每个终端使用同一组设置。不能只取浅层Git历史，因为共享素材固定在较早快照。

```bash
set -euo pipefail
cd /root/autodl-tmp
git clone https://github.com/AIGeeksGroup/MatildaJevBot.git
cd MatildaJevBot
export REPO_ROOT="$PWD"
export BASELINE4_BASE=/root/autodl-tmp/baseline4_eval
export BASELINE4_SYSTEM=/root/baseline4_system
export BASELINE4_RUN_ROOT="$BASELINE4_BASE/runtime_v1"
source "$REPO_ROOT/evaluations/rm75_libero_pro_amd_20261013/baseline4_handoff/env_amd.sh"
python3 "$CODE/check_release.py"
mkdir -p "$BASELINE4_BASE/logs" "$BASELINE4_SYSTEM"
git -C "$REPO_ROOT" rev-parse HEAD > "$BASELINE4_BASE/CODE_COMMIT.txt"
```

成功标准：`RELEASE_HASHES_PASS`。`env_amd.sh`只配置变量，不安装或启动实验；OMP/MKL/OpenBLAS/NumExpr/Numba/编译/渲染线程均限制为1。**tmux中新建窗口后也要重新source该文件**。自定义BASE/SYSTEM时，先export相同路径再source，不要混用runtime。

仓库若已存在，使用独立干净checkout并核对当前文档；不要在他人有未提交修改的目录直接更新。

## 3. 安装OS库与隔离ROCm Python环境

由管理员在该容器/环境配置系统库，以下为Ubuntu/Debian示例，不涉及GPU驱动：

```bash
# 需要root或由管理员执行。
apt-get update
apt-get install -y --no-install-recommends \
  git ca-certificates python3-venv libosmesa6 libgl1-mesa-dri libglfw3 ffmpeg tmux
bash "$CODE/install_amd.sh" 2>&1 | tee "$BASELINE4_BASE/logs/install_amd.log"
```

安装器使用独立Python3.12.15，先从 [PyTorch ROCm7.2索引](https://download.pytorch.org/whl/rocm7.2/) 装 `torch==2.14.0+rocm7.2`、`torchvision==0.29.0+rocm7.2`，再按 [FLA 0.5.2双阶段安装要求](https://github.com/fla-org/flash-linear-attention/blob/v0.5.2/INSTALL.md) 装 `flash-linear-attention[rocm]==0.5.2` 和固定依赖；约束文件保护Torch/ROCm Triton。不要额外安装PyPI通用 `triton` 或 `flash-attn` 来试错。

也可在独立Python3.12.15环境手工执行相同两阶段命令，但须保留固定版本及ROCm Triton并通过以下检查。不要静默改成FP32、量化、CPU模型或普通因果注意力。

```bash
"$BASELINE4_PYTHON" -m pip check
"$BASELINE4_PYTHON" "$CODE/record_environment.py" --base "$BASELINE4_BASE" --backend amd
cat "$BASELINE4_BASE/MODEL_ENV_INSTALLED.json"
```

成功标准：Torch带 `+rocm7.2`、`torch.version.hip`有值、BF16设备可见，写出 `DEPENDENCIES_INSTALLED_GPU_SMOKE_PENDING`。PyTorch在AMD仍使用 `torch.cuda` 和 `cuda:0` API，并不代表安装CUDA。此时只验证环境/设备，不证明FLA内核或模型已通过；原生内核须后续warmup/三题验证。固定wheel缺失或主机不兼容时，保留日志交管理员修复，不自动升级其他版本。

## 4. 提取固定LIBERO-Pro/RM75素材

```bash
# 首次配置使用新目录，避免混入旧文件。
test ! -e "$BASELINE4_BASE/reference_snapshot"
mkdir -p "$BASELINE4_BASE/reference_snapshot"
git -C "$REPO_ROOT" archive d7fae85e555cd374b0510f0cd7169da7e4686d35 \
  evaluations/rm75_libero_pro_amd_20261013/baseline2_amd_handoff \
  | tar -xf - -C "$BASELINE4_BASE/reference_snapshot"
"$BASELINE4_PYTHON" "$CODE/audit_reference_assets.py" \
  --reference-package "$BASELINE4_REFERENCE_PACKAGE"
```

成功标准：2,550个共享文件固定摘要通过，包括LIBERO-Pro官方代码、场景XML/网格/纹理、RM75、80个条件及每条件50个官方初态。**不用再下载LIBERO训练演示数据**。浅克隆缺少该commit时先 `git -C "$REPO_ROOT" fetch --unshallow`，再归档；不要替换成baseline2当前目录。建议Linux完成，避免Windows长路径漏文件。

## 5. 断点下载模型、冻结新runtime

```bash
# 仅需要代理时设置；不在命令行或日志中写密钥。
export BASELINE4_RESOLVE_PROXY="${HTTPS_PROXY:-}"
"$BASELINE4_PYTHON" "$CODE/download_http.py" \
  2>&1 | tee "$BASELINE4_BASE/logs/download_model.log"
"$BASELINE4_PYTHON" - "$BASELINE4_BASE" <<'PY'
import json, pathlib, sys
v=json.loads((pathlib.Path(sys.argv[1])/'WEIGHTS_READY.json').read_text())
assert v['status']=='PINNED_FILES_VERIFIED'
assert v['revision']=='be4954283ee026a279b01ffe21b7579b10d4465d'
assert len(v['files'])==26 and v['total_bytes']==52196188977
print('26 fixed model files verified; GPU inference still pending')
PY
"$BASELINE4_PYTHON" "$CODE/prepare_runtime.py" \
  --reference-package "$BASELINE4_REFERENCE_PACKAGE" --root "$BASELINE4_RUN_ROOT"
```

下载器单流、断点续传、分块核验SHA256/Git blob SHA1；只允许一个下载进程。中断后确认旧进程已结束，再运行同一命令，不删分片。首2个分片位于 `$BASELINE4_SYSTEM/weight_shards`，其余位于 `$BASELINE4_BASE/checkpoint`，逻辑checkpoint由链接组成；迁移须带上两处实际文件，不能只拷贝链接。

冻结命令必须选择不存在的新runtime，写入源码/协议/初态摘要，不读取API key，不启动模型或测评。修复代码或改变依赖/渲染器后，使用新runtime重新验收，不覆盖旧输出或混合成绩。

## 6. 零模型调用准入

```bash
bash "$CODE/validate_after_gpu.sh" check
bash "$CODE/validate_after_gpu.sh" control
bash "$CODE/validate_after_gpu.sh" fidelity
bash "$CODE/validate_after_gpu.sh" interfaces
```

依次要求：25项离线检查和4000初态清单、4任务族真实控制、12方向位姿保真、80真实场景接口全部通过。核对runtime内 `INPUT_INVENTORY_PASS.json`、`REAL_RM75_CONTROL_PROBE_PASS.json`、`POSE_TARGET_FIDELITY_PASS.json`、`FULL_INTERFACE_AUDIT_PASS.json` 均为PASS。查看初态PNG确认安装高度、桌面和物体；真实renderer必须为OSMesa/llvmpipe。不要跳过图像、目标保真或反事实信息泄漏检查。

默认预检一个进程，先保持此设置保护其他作业；计分始终单worker。仿真/渲染隐藏CUDA/HIP/ROCR设备，只有模型服务占AMD GPU。`implicitfast`、0.002秒物理步及实际控制上限保持不变。

## 7. 持久模型服务与原三题

开两个独立tmux会话，每个重新配置相同环境。以下使用默认路径；第2节若自定义过路径，先export同样设置再source。

```bash
tmux new -s baseline4-model
source /root/autodl-tmp/MatildaJevBot/evaluations/rm75_libero_pro_amd_20261013/baseline4_handoff/env_amd.sh
bash "$CODE/validate_after_gpu.sh" serve \
  2>&1 | tee "$BASELINE4_BASE/logs/model_service.log"
# Ctrl-b d 脱离会话，不关闭模型服务。
```

该命令在前台持续运行。先在另一终端检查 `http://127.0.0.1:8904/health` 为READY、revision与本runtime摘要一致；模型只加载一次。端口被其他作业占用时先查身份，不停止他人服务。

```bash
tmux new -s baseline4-pilot
source /root/autodl-tmp/MatildaJevBot/evaluations/rm75_libero_pro_amd_20261013/baseline4_handoff/env_amd.sh
"$BASELINE4_PYTHON" - <<'PY'
import json, urllib.request
with urllib.request.urlopen('http://127.0.0.1:8904/health',timeout=10) as r:
    v=json.load(r)
assert v['status']=='READY'
print(json.dumps(v,indent=2))
PY
bash "$CODE/validate_after_gpu.sh" warmup
bash "$CODE/validate_after_gpu.sh" pilot \
  2>&1 | tee "$BASELINE4_BASE/logs/pilot.log"
bash "$CODE/validate_after_gpu.sh" summary
```

warmup是真实原生推理，包含ROCm/FLA首次编译；不能用CPU或假响应代替。首次编译/加载单独记时，不纳入完整回合均值。

三题固定task10/init46、task59/init32、task45/init46，每题1个完整回合。末尾自动重放实际输入及轨迹，审核RGB、机器人状态、请求/动作重复映射、FK限幅、物理计数和原生成功判分；审核不新增模型调用或推进原回合。

**通过条件**：本runtime的 `PILOT_ACCEPTED.json` 与 `INDEPENDENT_AUDIT_PASS.json` 均为PASS、三个唯一有效完整回合、无未解决基础设施故障、源码和权重未漂移。官方成功数可以是0；不能为取得成功分数换题或重刷有效失败。已有pilot不会自动覆盖；故障修复后新建runtime验收，保留故障尝试。

## 8. 按AMD本机完整回合估时，再正式开始

查看 `$BASELINE4_RUN_ROOT/PILOT_SUMMARY.json` 和 `REPORT_BASELINE4.md`，记录完整wall、控制步数、请求数、模型wall及终止原因。仅三题均完整时报告“平均完整wall × 4000 / 86400”的条件天数估计；跑满与提前结束分开，安装/加载/首次编译/审核另计。三题未覆盖Goal/Long，不保证全量工期；A800约50.26秒/回合只能参考。

全部准入通过、操作者接受本机估时且存储足够后，在单独线程受限tmux中显式启动：

```bash
tmux new -s baseline4-eval
source /root/autodl-tmp/MatildaJevBot/evaluations/rm75_libero_pro_amd_20261013/baseline4_handoff/env_amd.sh
bash "$CODE/validate_after_gpu.sh" formal \
  2>&1 | tee "$BASELINE4_BASE/logs/formal.log"
```

也可首次指定 `formal --wall-budget-hours 6`，完成当前回合后按声明预算正常停止；这是在回合边界检查的软预算。仅正常预算停止、无故障且源码/权重/依赖不变时，显式 `formal --resume --wall-budget-hours 6` 续跑同一集合，不重跑已接受回合。故障不能自动恢复，不以 `--resume` 绕过。

只运行position/task 4000唯一有效 `(task_index,init_index)`；不自动启动其他扰动、训练、baseline1/2/3，不因三题完成自动正式开跑。baseline4外部API费用为0，不需要baseline2密钥。与其他作业同卡时须确认空闲显存、主机RAM和CPU配额，不能承诺互不影响。

## 9. 监控、最终汇总与故障交接

```bash
df -h "$BASELINE4_BASE" "$BASELINE4_SYSTEM"
free -h
tail -n 1 "$BASELINE4_RUN_ROOT/FORMAL_RESULTS.jsonl"
cat "$BASELINE4_RUN_ROOT/active_worker.json"
```

用 `amd-smi` 或 `rocm-smi` 查看GPU，不使用NVIDIA命令。每回合自动更新正式JSON/CSV/中文汇总；最终核验 `COMPLETE_TWO_PERTURBATIONS.json`、`COMPLETE`、4000唯一有效回合及无未解决故障。未完整前正式主表分数保持空值；有效模型失败保留在分母，基础设施故障隔离。

故障先保存当前回合目录、日志、原始响应/轨迹、`source_manifest.json`、`FROZEN_PROTOCOL.json`、`MODEL_ENV_INSTALLED.json`、Git commit、发生时间和(task,init)。只停止身份确认的本baseline4队列/worker；不停止其他baseline或他人任务，不删除现场后重试。图像差异、ROCm/Triton编译、HTTP或数值异常须定位，不能统称模型失败。实质修改协议、精度或物理设置前先确认比较口径，再重新冻结/验收。

正式表中将RM75完整系统结果与公开Panda文献参考分组，披露RGB输入、16选项动作、每4控制步反馈、步数预算、ROCm版本及硬件。不同适配器结果不解释为纯模型权重差异。
