# Baseline 1：前两类结束后补Object／Semantic（AMD）

2026-10-23增量。模型/设置：**Maincode/matilda-jev-fp4；原AMD计算精度和V8固定动作时钟**。依赖、权重、观测、提示词、控制器及其余设置沿用本目录原README/AMD说明。本文件只列补测核心步骤，不修改旧目录，不重新测旧有效失败。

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
export BASELINE=1
export PREV_RUN="/实际/baseline1/前两类已完成目录"
export NEW_RUN="/实际/baseline1/object_semantic_v1"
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

## 3. 附加同一模型服务、检查新增场景

原服务还在线可复用SERVICE_ID；若已退出，按原AMD恢复说明启动相同服务，使用新的真实身份文件。只对NEW_RUN attach，不修改PREV_RUN。不得混入旧V6延迟时钟或修复前控制器的成绩。

```bash
export TOOLS="$NEW_RUN/operator_package/tools"
export SERVICE_ID="/实际/原模型服务/identity.json"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
"$EVALPY" "$TOOLS/attach_model.py" --run-root "$NEW_RUN" --identity-file "$SERVICE_ID"
cd "$NEW_RUN"
"$EVALPY" -m unittest -v test_v6_runtime_fixes
"$EVALPY" "$NEW_RUN/test_v6_runtime_fixes.py" "$NEW_RUN/v5_adapter_reference.py"
"$EVALPY" "$NEW_RUN/test_baseline1_phase_fault_guard.py" "$NEW_RUN"
"$EVALPY" "$TOOLS/golden_model_check.py" --run-root "$NEW_RUN" --package "$NEW_RUN/operator_package"
"$EVALPY" "$TOOLS/b1_acceptance.py" --run-root "$NEW_RUN" --stage bindings
```

模型输出/缓存完整性、80个新绑定必须通过；没有AMD/NVIDIA数值一致性门槛，NaN/Inf/HTTP/接口保护保留。

## 4. 原五题数量的补测诊断、独立判分与录像

```bash
"$EVALPY" "$TOOLS/b1_acceptance.py" --run-root "$NEW_RUN" --stage episodes
"$EVALPY" "$TOOLS/audit_b1_acceptance.py" --run-root "$NEW_RUN"
"$EVALPY" "$TOOLS/replay_trajectory.py" --case "$NEW_RUN/runtime_validation/task_000" \
  --output "$NEW_RUN/runtime_validation/task_000/overview.mp4" --overview
"$EVALPY" "$TOOLS/b1_acceptance.py" --run-root "$NEW_RUN" --stage finalize
```

要求当前新源码的AMD_ACCEPTANCE_PASS、独立判分和CPU录像PASS。原五个局部任务索引/初态用于新的Object/Semantic场景，诊断不计正式分数。有效失败保留。

## 5. 显式启动后4000回合

```bash
# 在自己的tmux中恢复变量并source "$SUP/threads.sh"
"$EVALPY" -u "$SUP/run.py" --root "$NEW_RUN"
```

新结果位于phases/phase2_object_semantic。两阶段模型运行时/精度指纹、CONTROL_PROTOCOL必须相同，不能将修复前后结果拼表。

## 6. 结束后的报告

```bash
"$EVALPY" "$SUP/table.py" --root "$NEW_RUN" --require-complete
```

新目录应有COMPLETE_OBJECT_SEMANTIC.json和COMPLETE。自动生成reports/four_perturbations/下的MAIN_TABLE.json、MAIN_TABLE.csv、MAIN_TABLE_ZH.md、MAIN_TABLE_ROW.tex，按截图16格填写，前4000＋后4000＝8000。每格500，缺测为空，不填0；全16格齐才给Avg.，Panda文献参考与RM75自测仍分组。

异常保存现场并停止，不自动重试、不计模型失败。正常停止且无故障时才显式--resume，baseline2保留同一总费用上限。沿用原故障恢复流程，不删日志或手改PASS。若改变策略/控制逻辑或预算，先建立新版本并审核两阶段可比性，不能直接拼表。仅用补测完整回合更新费用/剩余时间，诊断不计正式均值。
