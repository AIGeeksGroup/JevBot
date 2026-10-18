# baseline3：AMD MI325X 完整配置与测评流程

按顺序执行；每步先核对成功条件。先安装、下载、校验、80条件接口、原生推理和固定三题，再由运行者显式开始4000回合。**NVIDIA A800验收通过，AMD目标机尚未实测**；这些步骤是待目标机执行的复现方案，不能跳过验收直接宣称AMD已跑通。

## 1. 主机资源和ROCm前提

目标是Linux x86_64、单张MI325X。管理员应已配置可用、与ROCm7.2.3用户态兼容的宿主驱动和系统。主流程使用官方vLLM0.32.0的ROCm7.2.3 wheel；不要直接安装PyPI的CUDA版vLLM，也不要套baseline4的FLA安装命令。

```bash
uname -m
cat /etc/os-release
ldd --version
ls -l /dev/kfd /dev/dri
rocminfo
free -h
df -h /root /root/autodl-tmp
```

Ubuntu22.04/24.04、Python3.12、glibc≥2.35作为基础；最终以[vLLM0.32.0发布说明](https://github.com/vllm-project/vllm/releases/tag/v0.32.0)、[官方ROCm安装说明](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/index.html?device=rocm)及[AMD兼容矩阵](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html)为准。`rocminfo`可能在`/opt/rocm/bin/rocminfo`。设备权限/宿主驱动问题交管理员处理，脚本不升级驱动、不伪造GPU型号。

建议分配≥80GiB主机RAM，最好120GiB；模型加载需要当前可用RAM不少于权重字节数＋8GiB。单个CPU仿真至少3GiB当前可用RAM及1核配额。GPU需80GB档以上，BF16可用。所有数值、编译、渲染线程限制为1，不抢占其他任务的CPU线程。

权重共59文件、56,048,001,858字节，包含18个基座分片及LoRA等文件。权重、环境、缓存、输出合计建议≥150GiB持久空间，正式输出建议另有30–50GiB余量；50GB单盘不足以容纳全部。下面BASE放大数据盘，SYSTEM放环境；可在配置前改为实际容量足够的目录。

模型服务默认最多使用约80GiB的显存预算（A800上不超过总显存的92%），而不是占满MI325X的256GB。仍需核对其他模型实际占用；不会结束其他任务，也不能只凭总容量断言多个模型一定可并行。

## 2. 克隆仓库并设置每个终端

完整克隆；共享素材固定在历史快照，不建议`--depth 1`。

```bash
set -euo pipefail
cd /root/autodl-tmp
git clone https://github.com/AIGeeksGroup/MatildaJevBot.git
cd MatildaJevBot
export REPO_ROOT="$PWD"
export BASELINE3_BASE=/root/autodl-tmp/baseline3_eval
export BASELINE3_SYSTEM=/root/baseline3_system
export BASELINE3_RUN_ROOT="$BASELINE3_BASE/runtime_v1"
source "$REPO_ROOT/evaluations/rm75_libero_pro_amd_20261013/baseline3_handoff/env_amd.sh"
python3 "$CODE/check_release.py"
mkdir -p "$BASELINE3_BASE/logs" "$BASELINE3_SYSTEM"
git rev-parse HEAD > "$BASELINE3_BASE/CODE_COMMIT.txt"
```

成功：`RELEASE_HASHES_PASS`。已有仓库请使用独立干净checkout，不覆盖别人的未提交文件。后面每个终端、每个新tmux窗口都重新export相同BASE/SYSTEM并source `env_amd.sh`。它设置OMP、MKL、OpenBLAS、NumExpr、Numba、编译、渲染线程为1，不启动程序。

## 3. 系统库与两个独立Python环境

由管理员安装系统库，以下为Ubuntu/Debian示例，不涉及GPU驱动：

```bash
apt-get update
apt-get install -y --no-install-recommends \
  git ca-certificates python3 python3-venv libosmesa6 libgl1-mesa-dri libglfw3 ffmpeg tmux
bash "$CODE/install_cpu.sh" 2>&1 | tee "$BASELINE3_BASE/logs/install_cpu.log"
bash "$CODE/install_amd.sh" 2>&1 | tee "$BASELINE3_BASE/logs/install_amd.log"
```

安装器创建独立Python3.12.15：

- `env-cpu`：CPU Torch2.14.0＋MuJoCo3.3.2、NumPy2.5.3等，执行仿真、渲染、审核；GPU隐藏。
- `env-model`：vLLM0.32.0的ROCm wheel及其匹配Torch/ROCm Triton，Transformers5.17.0、NumPy2.3.5等，执行官方模型。
- `env-bootstrap`：uv/Hugging Face CLI，安装和下载用。

uv优先从`https://wheels.vllm.ai/rocm/0.32.0/rocm723`解析，避免同版本CUDA包覆盖。不要把CUDA、ROCm、baseline4的FLA或通用PyPI Triton混进同一环境，不静默退回CPU模型、量化或FP32。安装失败保留日志；wheel/驱动不兼容时先按官方版本匹配修复。

```bash
"$BASELINE3_CPU_PYTHON" -m pip check
"$BASELINE3_MODEL_PYTHON" -m pip check
cat "$BASELINE3_BASE/environment/CPU_ENV.json"
cat "$BASELINE3_BASE/environment/MODEL_ENV.json"
```

成功：两个`ENVIRONMENT_RECORDED`。模型环境的`torch.version.hip`有值、BF16 GPU可见、vLLM版本0.32.0；CPU环境Torch不带CUDA/HIP。PyTorch在AMD仍使用`torch.cuda`和`cuda:0`接口，这是ROCm Torch的正常API。

**可选容器路线**：管理员可先部署[vLLM官方ROCm镜像](https://github.com/vllm-project/vllm/releases/tag/v0.32.0) `vllm/vllm-openai-rocm:v0.32.0`，记录实际RepoDigest，透传`/dev/kfd`、`/dev/dri`及相应组权限，挂载持久的代码/BASE/SYSTEM。示例：

```bash
docker pull vllm/vllm-openai-rocm:v0.32.0
docker image inspect vllm/vllm-openai-rocm:v0.32.0 --format '{{json .RepoDigests}}'
docker run --name jev-b3-eval --device /dev/kfd --device /dev/dri \
  --group-add video --group-add render --ipc=host --shm-size=16g \
  -v /root/autodl-tmp:/root/autodl-tmp -v /root/baseline3_system:/root/baseline3_system \
  --entrypoint /bin/bash -it vllm/vllm-openai-rocm:v0.32.0
```

所有后续步骤在同一容器内运行，包括CPU环境、模型服务、队列和监督，使PID身份检查位于同一命名空间。仍按本节创建独立两个环境，不能把宿主已有CUDA虚拟环境拿进镜像直接用。记录镜像摘要但不要假设容器能修复宿主驱动不兼容。无Docker权限就用主流程的独立ROCm环境。

## 4. 提取固定LIBERO-Pro与RM75素材

```bash
"$BASELINE3_CPU_PYTHON" "$CODE/prepare_reference.py" \
  --repo "$REPO_ROOT" --destination "$BASELINE3_BASE/reference_snapshot"
```

成功：`REFERENCE_READY.json`及2550文件摘要`PASS`。素材来自本仓库固定commit `d7fae85e555cd374b0510f0cd7169da7e4686d35`中的baseline2历史素材目录；只复用场景、机器人、初态及判分，不使用闭源策略或密钥。**不用额外下载LIBERO训练demonstration/HDF5**。

如浅克隆缺commit，先`git -C "$REPO_ROOT" fetch --unshallow`；已有目标目录不要删除重建来掩盖错误，先看该目录的校验结果。Windows长路径或LFS指针导致文件缺失时，回Linux完整克隆核对固定文件，不能绕过摘要检查。

## 5. 下载固定模型并逐文件核验

```bash
mkdir -p "$BASELINE3_CHECKPOINT"
"$BASELINE3_SYSTEM/env-bootstrap/bin/hf" download autotrust/JEV-27B-VL \
  --revision 9e53b8a809d2ab98e3e6a55b2b2dbf94b4c1e84a \
  --local-dir "$BASELINE3_CHECKPOINT" --max-workers 1
"$BASELINE3_SYSTEM/env-bootstrap/bin/python" "$CODE/weights.py" \
  --checkpoint "$BASELINE3_CHECKPOINT"
```

成功：`ALL_59_PINNED_FILES_VERIFIED`，总字节56,048,001,858，写出BASE下`BASELINE3_WEIGHTS_VERIFIED.json`。LFS文件核对SHA256，小文件核对Git blob SHA1；分块读取，不整份权重进内存。不要只看分片文件存在就认为下载完成。中断后在同一固定revision/目录执行相同`hf download`续传，再完整校验，不用`--force-download`删旧分片。

该模型公开可下载，不需要TypeSafe key；如果HF限流，可按HF官方方法登录自己的账号，密钥不写进代码、命令历史或Git。代理只影响下载；本地模型请求固定走127.0.0.1且不读HTTP代理。

## 6. 新建并冻结runtime

```bash
"$BASELINE3_CPU_PYTHON" "$CODE/prepare_runtime.py" \
  --reference-package "$BASELINE3_REFERENCE_PACKAGE" \
  --checkpoint "$BASELINE3_CHECKPOINT" \
  --model-environment "$BASELINE3_BASE/environment/MODEL_ENV.json" \
  --root "$BASELINE3_RUN_ROOT"
"$BASELINE3_CPU_PYTHON" "$CODE/audit_input_inventory.py" --runtime "$BASELINE3_RUN_ROOT"
```

成功：`PREPARED_NOT_ACCEPTED`、`INPUT_INVENTORY_PASS.json`。运行目录冻结模型/环境引用、正式范围、源代码、原始输入及共享官方代码摘要；不拷贝旧分数。不要求此时模型服务已启动。

runtime必须是新目录；冻结后不要热改`policy.py`、提示词、控制器、初态或horizon。模型/协议/源代码改变要建新版本，重做验收，旧成绩不混入。不要把A800历史PASS文件拷到AMD新目录来“通过”检查。

## 7. CPU离线与80条件真实接口验收

```bash
"$BASELINE3_CPU_PYTHON" "$BASELINE3_RUN_ROOT/test_handoff.py"
"$BASELINE3_CPU_PYTHON" "$BASELINE3_RUN_ROOT/precheck.py" \
  --root "$BASELINE3_RUN_ROOT" 2>&1 | tee "$BASELINE3_BASE/logs/precheck.log"
cat "$BASELINE3_RUN_ROOT/PRECHECKS_PASS.json"
```

成功：当前source_manifest对应的`PRECHECKS_PASS=PASS`；80条件各init=0真实建场景、初态精确保持和观测检查通过，4000初态文件有限性/唯一性通过；12方向控制及两相机独立投影通过。这里模型调用0、正式成绩0，不代表40任务均能完成。

渲染使用CPU OSMesa＋llvmpipe，LP线程1，不依赖AMD EGL/图形桌面。审核器在LIBERO绑定之后初始化渲染，已修复A800发现的导入顺序问题；同一环境必须能严格重建其自身PNG摘要，不降低像素容差掩盖错误。

## 8. 启动官方原生模型服务

```bash
"$BASELINE3_MODEL_PYTHON" "$BASELINE3_RUN_ROOT/native_server.py" \
  --root "$BASELINE3_RUN_ROOT" start
"$BASELINE3_MODEL_PYTHON" "$BASELINE3_RUN_ROOT/native_server.py" \
  --root "$BASELINE3_RUN_ROOT" status
```

服务仅监听127.0.0.1:8003。启动命令保持官方`serve_decide.py`，BF16、rank32 LoRA、`processed_logprobs`、max-model-len32768、prefix caching、mamba-cache-mode=align、max-num-seqs=8、seed0。不能把max-num-seqs改大；官方模型说明提示多模态LoRA并发过大会影响读出。

首次加载、编译和预热独立于回合耗时。A800原环境加载权重51.54GiB，最终总显存约74.3GiB。AMD默认按80GiB预算计算vLLM占总卡比例，为其他任务留空间；内存不足/端口已占用会拒绝，不会结束别人的服务或自动降低精度。

查看`native_server_identity.json`里的`log_path`；先确认PID/start_ticks仍匹配，再检查日志。等待`/health`就绪：

```bash
"$BASELINE3_CPU_PYTHON" - <<'PY'
import urllib.request, time
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
for _ in range(180):
    try:
        with opener.open('http://127.0.0.1:8003/health',timeout=3) as r:
            if r.status==200:
                print('NATIVE_HEALTH_READY'); break
    except OSError: pass
    time.sleep(5)
else: raise SystemExit('Not ready: inspect identity/log before any restart')
PY
"$BASELINE3_CPU_PYTHON" "$BASELINE3_RUN_ROOT/native_smoke.py" --root "$BASELINE3_RUN_ROOT"
```

成功：当前源版本`NATIVE_SMOKE_PASS.json=PASS`，`/v1/models`包含基座和`jev-decision`，协议`jev27-bare-v1`。检查文本及实际场景RGB、少量并发请求、概率有限/归一化/argmax、原始回执。这里不评价任务准确率，也不计三题/正式均值。

如果LoRA、logprob字段、原生kernel、HTTP或数值出错，先修复环境并保留现场；不退回其他模型、System2、普通生成或量化。只需在AMD自己的环境通过一致性检查，**不要求AMD概率/动作/成功率与NVIDIA逐位相同**。

## 9. 原固定三题完整测试与独立审核

```bash
"$BASELINE3_CPU_PYTHON" "$BASELINE3_RUN_ROOT/campaign.py" \
  --root "$BASELINE3_RUN_ROOT" pilot 2>&1 | tee "$BASELINE3_BASE/logs/pilot.log"
cat "$BASELINE3_RUN_ROOT/PILOT_SUMMARY.json"
cat "$BASELINE3_RUN_ROOT/INDEPENDENT_AUDIT_PASS.json"
cat "$BASELINE3_RUN_ROOT/PILOT_ACCEPTED.json"
```

固定task/init：26/14、0/25、43/3，与此前baseline2配对。不按成绩换题、不为了拿成功反复刷。完整回合允许官方成功、跑满上限失败、模型提前结束失败或已声明策略预算失败；基础设施故障无效、停止保存。

成功条件：三题各1个有效完整回合＋严格独立审核PASS，**不要求任务成功数大于0**。审核重建实际图像与完整请求摘要、核对原始模型读出、逐命令复现控制器状态机、真实重复步数、FK/旋转/关节/夹爪边界、物理时钟和独立官方判分。审核无额外模型调用、不推进原回合物理。三题均失败时保留失败，不能称“代码没跑通”。同样，有限数值也不能证明全部失败都仅由模型造成，IK保持等信息须留在报告。

重新估时只用这三题完整wall；单列模型启动、编译、审核。三题只覆盖Goal/Spatial，不保证Object/Long性能或准确工期。A800参考见本目录`validation_a800_20261018`，AMD结果和环境单独保存。

## 10. 显式开始4000回合

先做不启动回合的准入检查：

```bash
"$BASELINE3_CPU_PYTHON" "$BASELINE3_RUN_ROOT/formal.py" \
  --root "$BASELINE3_RUN_ROOT" --admission-only
```

成功：当前目标机的源版本、80条件/4000初态、官方推理和三题审核全部匹配；没有未解决故障；磁盘满足保守输出投影和5GiB预留。成功数0/3也可准入。空间不足先安排更大持久盘，不自动删除权重/他人文件或付费扩容。

随后由运行者在tmux内执行（路径按自己的部署设置）：

```bash
tmux new -s baseline3-formal
# 新窗口内重新设置，不依赖上一个SSH终端的变量。
export BASELINE3_BASE=/root/autodl-tmp/baseline3_eval
export BASELINE3_SYSTEM=/root/baseline3_system
source /root/autodl-tmp/MatildaJevBot/evaluations/rm75_libero_pro_amd_20261013/baseline3_handoff/env_amd.sh
set -euo pipefail
"$BASELINE3_CPU_PYTHON" "$BASELINE3_RUN_ROOT/formal.py" \
  --root "$BASELINE3_RUN_ROOT" 2>&1 | tee "$BASELINE3_BASE/logs/formal_$(date +%Y%m%d_%H%M%S).log"
```

按`Ctrl+b`再`d`脱离tmux；关闭SSH/Codex窗口不停止服务器上的tmux任务。实例关机/切无卡会使GPU服务与队列消失，不能把它当成“实验仍继续”。

队列按每个init依次遍历80条件，平衡覆盖两扰动和四任务族。每回合完成后先独立严格审核，再fsync写入正式ledger；三题及诊断不混入4000。任何数值、HTTP、绑定、源漂移、超时、异常退出或审核故障均隔离停止，不计模型失败、不自动重启。

如希望在完整回合边界停下，首次可加`--wall-budget-hours 24`；达到预算后停止派发下一题，当前回合和审核会先完成。该时间是队列wall预算，不是额外控制步或推理预算。

## 11. 监督进度、ETA与输出

在另一个已source相同环境的终端执行：

```bash
"$BASELINE3_CPU_PYTHON" "$BASELINE3_RUN_ROOT/monitor.py" --root "$BASELINE3_RUN_ROOT"
cat "$BASELINE3_RUN_ROOT/reports/LIVE_SUMMARY.json"
```

监督仅读取，不启动/重启/终止任何实验。输出有效完成数/4000、成功数、每组进度、完整回合均值、含审核的队列均值、预计剩余时间、故障现场与活动进程。正常观察可用`watch -n 180`调用同一条命令，或在实验室调度系统配置每3小时读取并在故障时通知；本发布不会擅自安装系统cron、发送外部消息或消耗API额度。

自动生成：`reports/LIVE_SUMMARY.json`、`BY_GROUP.csv`、`REPORT_BASELINE3_ZH.md`；退出时另写`FINAL_SUMMARY.json`。只采用正式完整回合耗时估ETA，不混入旧版本、三题、下载或短测试。模型本地运行，付费API费用始终0；原生HTTP次数不是TypeSafe账单。

每题保留原始请求/响应、控制轨迹、状态、初末图像、冻结版本及独立审核。默认不录大视频；如需录像，另在CPU重放已保存轨迹，不改变分数，并另计磁盘和时间。

## 12. 停止、断点恢复和故障恢复

按完整边界wall预算正常停止后，源码、权重、环境及所有证据未改变，可显式恢复：

```bash
"$BASELINE3_CPU_PYTHON" "$BASELINE3_RUN_ROOT/formal.py" --root "$BASELINE3_RUN_ROOT" --resume
```

只补尚未完成的唯一task/init，已经成功或失败的有效回合都跳过。存在故障标记、未记账尝试、证据修改或版本混杂时拒绝恢复，不能直接删输出再跑。

```bash
"$BASELINE3_CPU_PYTHON" "$BASELINE3_RUN_ROOT/recovery.py" --root "$BASELINE3_RUN_ROOT" inspect
```

先定位实际故障（模型/HTTP/内核/控制/审计/磁盘/断电），确认没有自有队列或worker仍运行。`result.json`是有效完整回合、但队列在写ledger前退出时，可只重新审核并收录原轨迹，**不重发模型请求**：

```bash
"$BASELINE3_CPU_PYTHON" "$BASELINE3_RUN_ROOT/recovery.py" --root "$BASELINE3_RUN_ROOT" \
  adopt-completed --confirmed-infrastructure-only --reason '填写已核实的故障原因及修复证据'
```

只有确认属于未完成或无效基础设施尝试时，才可显式隔离，不删除现场：

```bash
"$BASELINE3_CPU_PYTHON" "$BASELINE3_RUN_ROOT/recovery.py" --root "$BASELINE3_RUN_ROOT" \
  quarantine-incomplete --confirmed-infrastructure-only --reason '填写已核实的故障原因及修复证据'
```

隔离器拒绝隔离有效完整失败；它们必须先adopt。所有故障现场进入`quarantine/`和`fault_history/`，只有未记账尝试全部处理后才归档故障标记；不会自动继续队列。之后重新核对源/模型服务/资金无关的本地推理链路，再执行`formal.py --resume`。

如果需要改策略、提示词、控制/观测或冻结代码，不能用上述工具清标记后混跑：新建版本，重做三题，旧结果分开。只修复瞬时网络/磁盘等外部条件且源码完全不变时才在原freeze恢复。模型服务重启也须显式执行`native_server.py start`并重过`native_smoke.py`，无自动重启。

如需释放本次自有模型服务，先确认队列/worker已停止，然后执行：

```bash
"$BASELINE3_MODEL_PYTHON" "$BASELINE3_RUN_ROOT/native_server.py" --root "$BASELINE3_RUN_ROOT" stop
```

只按本运行目录记录的PID/start_ticks/argv核对并停止其自有进程组，不使用`pkill python`等宽泛命令。

## 13. 完成与论文交付

成功结束必须同时具备：

- `COMPLETE_TWO_PERTURBATIONS.json=PASS`和`COMPLETE`；
- ledger中4000个唯一有效`(task_index, init_index)`，仅0..79和0..49；
- 同一冻结版本、全部独立审核证据有效、没有未解决基础设施故障。

可再次核验并汇总：

```bash
"$BASELINE3_CPU_PYTHON" "$BASELINE3_RUN_ROOT/report.py" --root "$BASELINE3_RUN_ROOT"
```

交付`FINAL_SUMMARY.json`、`BY_GROUP.csv`、中文汇总、冻结source/protocol/reference、模型/环境版本、正式ledger及逐题证据。部分结果的`main_table_success_rate`保持空值，不能填成完整4000成绩。RM75实测组与公开Panda文献参考组分组列出，方法名明确为自有视觉问答控制器适配。
