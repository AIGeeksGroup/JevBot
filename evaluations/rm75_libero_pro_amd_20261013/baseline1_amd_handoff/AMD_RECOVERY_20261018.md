# Baseline1 AMD 修复版：重新验收与正式测评

本次是测评代码修复，不启动训练。范围仍为RM75、position/task两类、40基础任务×2×50初态=4000回合。只修改本baseline1目录；baseline2、baseline4和仓库其他区域不变。

## 先明确实际状态

2026-10-18提供的MI355X诊断包中，75641因EGL/OSMesa冲突退出，75642因重名日志退出，75643完成5个诊断回合，成功0/5。数值警告为0，完整回合记录存在；这不等于正式验收通过。

AMD相对旧NVIDIA的最大confidence差为0.0154993，原阈值0.001尚未通过。18项choice一致不代表后续任意状态都一致。**本次发布没有声称已经修复具体GPU算子的数值差异，没有放宽阈值，也没有将历史诊断结果升级成正式成绩。** 需要在目标服务器运行新版数值诊断，必要时补充NVIDIA对照后继续定位。未知原因没有被通过标记掩盖。

## 本次修复

1. CPU仿真统一OSMesa，设置发生在MuJoCo导入前；包括适配器、参考适配器、验收、队列和协调程序，不再只修入口而遗漏正式队列的EGL覆盖。
2. `b1_acceptance_pipeline.py` 使用运行名＋UTC时间＋随机后缀建立独立日志目录，修复重试公共日志重名。拒绝覆盖已有运行输出，失败现场全部保留。
3. 模型返回的行数、选项数、有限性、概率范围、归一化、choice/confidence关系均检查。不再让非法概率通过截断/裁剪伪装成正常答案。保持原始问题/选项顺序、批大小8、模型权重、temperature和argmax方式。
4. 数值检查保存全部18组请求的完整概率、读出logits、读出输入指纹和环境/模块源码版本。纯数值漂移会检查完18组再汇总失败；HTTP/畸形输出等接口故障立即停止并保留已取得证据。通过时36次本地HTTP调用、18次缓存命中；没有付费API。
5. 最终验收、协调程序和公开正式队列入口都会复核全部数值回执、80绑定、五个完整回合、独立判分和录像。旧PASS标签、DIAGNOSTIC_COMPLETE、旧服务、源码漂移及未解决故障不能开启正式队列。
6. 新增 `control_trace.jsonl`：记录IK目标、残差、q_goal、动作前实际关节/TCP和连续失败数。它只补充记录，不修改目标、IK迭代、随机种子或执行器数学。
7. 每次运行冻结 `CONTROL_PROTOCOL.json`，报告标注实际硬件和动作时钟，禁止混入旧NVIDIA成绩。

## 1. 更新源码，保留旧现场

先在旧仓库检查有无本地修改；有修改则另建克隆，不能用reset/clean覆盖。仅正常快进更新：

```bash
git -C "$BASE/repo" status --short
git -C "$BASE/repo" pull --ff-only
export PKG1="$BASE/repo/evaluations/rm75_libero_pro_amd_20261013/baseline1_amd_handoff"
source "$PKG1/tools/threads.sh"
"$EVALPY" "$PKG1/tools/verify_package.py"
```

如果旧运行仍在活动，不能边运行边更新其冻结helper目录。先确认归属并按旧协议停止自己的进程；不要停止其他人的作业。源码更新之后需要新运行目录，不能给旧诊断目录重新freeze来清除故障。不要删除原日志、结果、权重或场景。

## 2. 环境、权重和离线检查

首次安装仍按主README第4–5节执行：独立CPU环境＋独立ROCm模型环境，单张空闲卡，不能改系统驱动。MI325X与MI355X须记录真实型号；本次已提供的硬件证据来自MI355X。

大权重只下载一次并固定revision：

```bash
"$HFCLI" download Maincode/matilda-jev-fp4 \
  --revision c69aaec24282c670120a908a9a905d6448dff8a7 --max-workers 1 --local-dir "$CKPT"
```

如果检查点已经由旧服务加载，不要在线运行会覆盖模型代码的 `verify_checkpoint.py`；先在确认归属后停止自己的旧服务，再校验并应用归档运行时。打包权重字节保持不变：

```bash
"$EVALPY" "$PKG1/tools/verify_checkpoint.py" --checkpoint "$CKPT" --package "$PKG1"
"$MODELPY" "$PKG1/tools/verify_fp4_backend.py" --checkpoint "$CKPT" --output "$BASE/fp4_backend_probe_repair.json"
EVALPY="$EVALPY" bash "$PKG1/tools/run_offline_checks.sh"
```

小张量reference解码必须通过。离线检查不运行模型、MuJoCo场景或付费API，队列故障检查只使用合成worker。离线PASS不能代替AMD GPU验收。

## 3. 启动新版模型服务

在模型专用tmux shell中加载线程限制，仅暴露已确认空闲的物理GPU。CPU验收在另一个shell执行；不要在模型shell中隐藏GPU。8899若被占用，先核对归属，不能抢占。

```bash
source "$PKG1/tools/threads.sh"
export ROCR_VISIBLE_DEVICES=0   # 改成已确认空闲的物理卡
unset CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export SERVICE_DIR="$(mktemp -d "$BASE/model-service-XXXXXXXX")"
export SERVICE_ID="$SERVICE_DIR/identity.json"
"$MODELPY" -u "$PKG1/tools/model_service.py" --checkpoint "$CKPT" \
  --backend reference --port 8899 --identity-file "$SERVICE_ID" > "$SERVICE_DIR/service.log" 2>&1
```

该进程持续运行。将实际SERVICE_ID路径交给CPU shell，不能重新执行mktemp取得另一个空路径。健康检查应返回model=`matilda-jev-fp4`、backend=`reference`、实际GPU型号及 `runtime_fingerprint`；旧版没有指纹的服务不能附加。主动Ctrl-C结束时输出 `MODEL_STOPPED_BY_OWNER`。

## 4. 新目录一键验收，失败即停止

CPU shell恢复BASE/PKG1/EVALPY等变量，并设置模型shell输出的SERVICE_ID。保留原V6动作时钟的命令为：

```bash
source "$PKG1/tools/threads.sh"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export RUN1="$BASE/runs/baseline1_amd_repair_$(date -u +%Y%m%dT%H%M%SZ)"
export SERVICE_ID="/实际/model-service-XXXXXXXX/identity.json"
"$EVALPY" -u "$PKG1/tools/b1_acceptance_pipeline.py" \
  --run-root "$RUN1" --identity-file "$SERVICE_ID" --control-clock latency-v6
```

顺序：包校验→生成新副本→附加模型→源码/缓存/故障测试→全部18组数值检查→80条件绑定→五题完整回合→独立最终状态判分→CPU轨迹录像→最终验收。五题仍为task10/50/42/5/0、init0、最多100决策；有效失败保留，不要求成功率大于0。

日志位于 `$BASE/runs/acceptance_logs/<RUN名>_<时间>_<随机后缀>/`。`STATUS.json`给出失败阶段。**该命令不会自动启动正式4000回合。**

数值仍失败时，保留 `MODEL_NUMERIC_REPORT.json`、`MODEL_NUMERIC_FAILED.json` 和 `golden_model_validation/`；后续五题/正式队列不会启动。必须先定位修复、保存版本，再在新目录重验。不能修改阈值、删除失败标记或手写 `cache_service_proof.json`。

## 5. 动作时钟必须明确

默认 `latency-v6` 保留原公式：`clamp(round((实际决策耗时＋缓存原请求耗时)/0.016),1,60)`。它会受硬件速度影响，所以AMD成绩作为单独新批次，不能拼接原840个NVIDIA回合。

另提供 `fixed-0.96`，每次实际执行的决策固定60帧×8物理步=0.96秒，不改变100决策和原单次最大物理步上限。它是**新协议**，不能在没有负责人确认时自动启用；CLI额外要求 `--acknowledge-new-control-protocol`：

```bash
# 仅在负责人明确确认固定时钟后，使用另一个全新RUN1：
"$EVALPY" -u "$PKG1/tools/b1_acceptance_pipeline.py" \
  --run-root "$RUN1" --identity-file "$SERVICE_ID" \
  --control-clock fixed-0.96 --acknowledge-new-control-protocol
```

固定时钟不是把延迟伪装成实测耗时。wall时间仍真实测量，缓存逻辑时长只在诊断字段中记录。两种时钟成绩不能混合；模型之间如采用不同控制协议，主表需明确披露，不能仅凭同为4000回合声称全部控制条件一致。

## 6. 数值差异的下一步证据

在已有AMD服务上可以单独收集36次本地推理，不运行机器人、不生成验收PASS：

```bash
"$EVALPY" "$PKG1/tools/collect_numeric_evidence.py" --output "$BASE/numeric_amd_$(date -u +%Y%m%dT%H%M%SZ)"
```

在可用的NVIDIA对照机上，使用同一权重和归档代码，在独立诊断服务加入 `--diagnostic-cuda`，再运行相同收集器。不要覆盖原NVIDIA实验服务，也不要让两服务抢同一端口。CUDA诊断身份明确标记diagnostic_only，附加器拒绝用其开始AMD正式测评。

比较同输入/选项顺序的完整概率、读出logits、读出输入指纹、temperature、Transformers/FLA/卷积包版本及实际模块源码哈希。读出前已经不同则向上游前向算子定位；读出输入一致但概率不一致则检查readout/校准。不要通过重新训练、改提示词、使用官方目标答案选物体或替换模型来掩盖迁移差异。

## 7. 何时可以正式开始

只有以下条件全部满足才运行下一条命令：数值回归完整通过；80绑定通过；五个完整回合没有基础设施/数值故障；独立最终状态判分和CPU录像通过；所有回执对应当前源码、权重服务身份和CONTROL_PROTOCOL；没有未解决故障；已查看录像与控制轨迹。

```bash
source "$PKG1/tools/threads.sh"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
"$EVALPY" -u "$RUN1/coordinate_split_v3.py" "$RUN1" > "$RUN1/coordinator.log" 2>&1
```

公开正式队列 `rm75_pro_queue.py` 也会重复核验；`rm75_pro_queue_core.py` 是私有实现，不是替代启动入口。正式队列仅前两类、单worker、50唯一初态；故障600秒截止，数值/HTTP/接口/绑定/进程/源码变化会保存现场并停止。只停止身份确认的自有进程，不自动重试，不把基础设施故障记作模型失败。

沿用主README的三小时监督和自动汇总。完成时需4000个唯一有效task/init、完整结束回执且无未解决故障；自动报告包括分扰动/任务族/任务的成功率、满步/提前结束耗时、真实请求/缓存数、剩余时间估计和实际动作时钟。5题固定诊断不能给出可靠正式成功率或精确4000回合ETA。

## 本地验证与仍需目标机完成的验证

`tools/test_amd_repair.py` 使用合成回执验证保护机制和两种时钟，不加载模型、仿真或付费API；另核对生成的IK/重力补偿与动作目标数学不变。实际ROCm模型数值、OSMesa上下文、真实物理控制与五题完整回合必须在目标机重新验收，不能由本地测试结果替代。
