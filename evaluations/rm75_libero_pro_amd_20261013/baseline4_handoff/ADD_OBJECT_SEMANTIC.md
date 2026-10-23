# Baseline 4：前两类结束后补Object／Semantic（AMD）

2026-10-23增量。模型/设置：**Maincode/matilda-decision-v1；原BF16、FP32读出、非因果注意力和repeat4**。依赖、权重、观测、提示词、控制器及其余设置沿用本目录原README/AMD说明。本文件只列补测核心步骤，不修改旧目录，不重新测旧有效失败。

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
export BASELINE=4
export PREV_RUN="/实际/baseline4/前两类已完成目录"
export NEW_RUN="/实际/baseline4/object_semantic_v1"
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

复用原AMD环境、checkpoint、非因果原生DecisionModel/System1、RGB观测、16选项和repeat4；不加几何真值，不更换控制器。

```bash
export CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
export BASELINE4_RENDER_BACKEND=osmesa
"$EVALPY" "$NEW_RUN/test_offline.py"
"$EVALPY" "$NEW_RUN/acceptance.py" --root "$NEW_RUN" control
"$EVALPY" "$NEW_RUN/test_pose_fidelity.py" --root "$NEW_RUN"
"$EVALPY" "$NEW_RUN/acceptance.py" --root "$NEW_RUN" interfaces
```

要求新增80场景的INPUT_INVENTORY_PASS、REAL_RM75_CONTROL_PROBE_PASS、POSE_TARGET_FIDELITY_PASS、FULL_INTERFACE_AUDIT_PASS通过，模型请求0，单线程OSMesa/llvmpipe。

## 4. 模型服务绑定新目录，warmup与原三题

确认旧正式队列结束后，在原模型服务终端Ctrl+C正常结束旧自有serve.py，确认8904释放；不使用pkill。服务回执绑定源码，不能拿旧服务冒充新目录。

```bash
# 单独模型终端，恢复以上路径变量并使用原模型环境/权重。
source "$SUP/threads.sh"
export MODELPY="/实际/baseline4原模型环境/bin/python"
export CHECKPOINT="/实际/baseline4/checkpoint"
export CUDA_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0
"$MODELPY" "$NEW_RUN/serve.py" --root "$NEW_RUN" --checkpoint "$CHECKPOINT"
```

保持模型终端运行，在CPU终端：

```bash
source "$SUP/threads.sh"
export CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
export BASELINE4_RENDER_BACKEND=osmesa
"$EVALPY" "$NEW_RUN/warmup.py" --root "$NEW_RUN"
"$EVALPY" "$NEW_RUN/campaign.py" --root "$NEW_RUN" pilot
```

固定task10/init46、task59/init32、task45/init46为新的Object/Semantic/Semantic。campaign自动做原独立图像/控制/判分审核，当前PILOT_ACCEPTED与INDEPENDENT_AUDIT_PASS必须通过，有效失败不换题。三题不计正式分数。

## 5. 显式启动补测

```bash
# 在自己的tmux中恢复变量并source "$SUP/threads.sh"
"$EVALPY" -u "$SUP/run.py" --root "$NEW_RUN"
```

保留原单worker、动作上限、物理和故障保护。正常边界停止后可显式--resume／--wall-budget-hours。外部API费用0，GPU租金另计；用补测自己的完整样本估时。

## 6. 结束后的报告

```bash
"$EVALPY" "$SUP/table.py" --root "$NEW_RUN" --require-complete
```

新目录应有COMPLETE_OBJECT_SEMANTIC.json和COMPLETE。自动生成reports/four_perturbations/下的MAIN_TABLE.json、MAIN_TABLE.csv、MAIN_TABLE_ZH.md、MAIN_TABLE_ROW.tex，按截图16格填写，前4000＋后4000＝8000。每格500，缺测为空，不填0；全16格齐才给Avg.，Panda文献参考与RM75自测仍分组。

异常保存现场并停止，不自动重试、不计模型失败。正常停止且无故障时才显式--resume，baseline2保留同一总费用上限。沿用原故障恢复流程，不删日志或手改PASS。若改变策略/控制逻辑或预算，先建立新版本并审核两阶段可比性，不能直接拼表。仅用补测完整回合更新费用/剩余时间，诊断不计正式均值。
