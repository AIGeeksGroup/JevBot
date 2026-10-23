# Baseline 3：前两类结束后补Object／Semantic（AMD）

2026-10-23增量。模型/设置：**autotrust/JEV-27B-VL；原官方BF16＋LoRA、视觉问答＋控制器**。依赖、权重、观测、提示词、控制器及其余设置沿用本目录原README/AMD说明。本文件只列补测核心步骤，不修改旧目录，不重新测旧有效失败。

详见[公共增量说明](../supplement_object_semantic/README.md)。新增输入已打包并做本地检查，但后两类AMD实际验收仍待运行；不把历史NVIDIA验收当当前AMD已完成。

## 1. 更新代码，复用原环境

确认前两类已完整结束且无活动worker。已有本地修改先保留，不reset/clean/覆盖。

```bash
cd /实际/MatildaJevBot
git pull --ff-only
export REPO_ROOT="$PWD"
export SUP="$REPO_ROOT/evaluations/rm75_libero_pro_amd_20261013/supplement_object_semantic"
source "$SUP/threads.sh"
export EVALPY="/实际/本baseline原CPU评测环境/bin/python"
export BASELINE=3
export PREV_RUN="/实际/baseline3/前两类已完成目录"
export NEW_RUN="/实际/baseline3/object_semantic_v1"
```

所有路径填写实际绝对路径。NEW_RUN尚不存在，且与PREV_RUN并列。每个新终端/tmux重新恢复变量并source线程限制。

## 2. 核验原4000成绩，准备独立补测

```bash
"$EVALPY" "$SUP/verify_release.py"
"$EVALPY" "$SUP/test_supplement.py"
"$EVALPY" "$SUP/verify_previous.py" --baseline "$BASELINE" --root "$PREV_RUN"
"$EVALPY" "$SUP/prepare.py" --baseline "$BASELINE" \
  --previous-root "$PREV_RUN" --new-root "$NEW_RUN"
"$EVALPY" "$SUP/inventory.py" --root "$NEW_RUN"
```

要求原4000唯一有效回合、完成证明/冻结哈希有效且无未解决故障；旧840回合、三/五题诊断不满足。准备只换为固定官方Object/Semantic输入和范围/报告标签，保留策略/控制设置。新增80条件各50初态，共4000；不下载训练demo或模型。

## 3. 新增场景的CPU检查

复用原CPU/AMD模型环境和权重，不重装ROCm，不改变官方接口、视觉问答＋控制器或任何预算。

```bash
export CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
"$EVALPY" "$NEW_RUN/test_handoff.py"
"$EVALPY" "$NEW_RUN/precheck.py" --root "$NEW_RUN"
```

要求PRECHECKS_PASS属于新冻结版本，新增80场景、4000初态、12方向控制目标和双视角投影通过；模型请求0。

## 4. 新目录模型服务和原生烟测、三题

确认旧目录无活动队列/worker，在独立模型终端恢复原MODELPY，正常停止旧自有服务并启动新目录；不停止其他服务。端口8003有冲突时先查身份。

```bash
source "$SUP/threads.sh"
export MODELPY="/实际/baseline3原模型环境/bin/python"
"$MODELPY" "$PREV_RUN/native_server.py" --root "$PREV_RUN" stop
export CUDA_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0
"$MODELPY" "$NEW_RUN/native_server.py" --root "$NEW_RUN" start
"$MODELPY" "$NEW_RUN/native_server.py" --root "$NEW_RUN" status
```

等待/health正常，回到CPU终端：

```bash
export CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
"$EVALPY" "$NEW_RUN/native_smoke.py" --root "$NEW_RUN"
"$EVALPY" "$NEW_RUN/campaign.py" --root "$NEW_RUN" pilot
```

固定task26/init14、task0/init25、task43/init3为新的Object/Object/Semantic。campaign自动执行原独立轨迹/图像/判分审核。当前NATIVE_SMOKE_PASS、PILOT_ACCEPTED、INDEPENDENT_AUDIT_PASS必须通过，0/3成功仍可为有效验收，三题不计正式成绩。

## 5. 显式启动补测

```bash
"$EVALPY" "$NEW_RUN/formal.py" --root "$NEW_RUN" --admission-only
# 在自己的tmux中恢复变量并source "$SUP/threads.sh"
"$EVALPY" -u "$SUP/run.py" --root "$NEW_RUN"
```

保留每个正式回合独立审核后才累计成绩。原monitor.py/recovery.py使用NEW_RUN；正常边界停止后可显式--resume／--wall-budget-hours。用含审核的补测完整回合耗时估算剩余；外部API费用0，GPU租金另计。

## 6. 结束后的报告

```bash
"$EVALPY" "$SUP/table.py" --root "$NEW_RUN" --require-complete
```

新目录应有COMPLETE_OBJECT_SEMANTIC.json和COMPLETE。自动生成reports/four_perturbations/下的MAIN_TABLE.json、MAIN_TABLE.csv、MAIN_TABLE_ZH.md、MAIN_TABLE_ROW.tex，按截图16格填写，前4000＋后4000＝8000。每格500，缺测为空，不填0；全16格齐才给Avg.，Panda文献参考与RM75自测仍分组。

异常保存现场并停止，不自动重试、不计模型失败。正常停止且无故障时才显式--resume，baseline2保留同一总费用上限。沿用原故障恢复流程，不删日志或手改PASS。若改变策略/控制逻辑或预算，先建立新版本并审核两阶段可比性，不能直接拼表。仅用补测完整回合更新费用/剩余时间，诊断不计正式均值。
