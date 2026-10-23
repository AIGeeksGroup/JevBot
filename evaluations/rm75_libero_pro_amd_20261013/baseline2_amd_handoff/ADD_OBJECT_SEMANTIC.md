# Baseline 2：前两类结束后补Object／Semantic（AMD）

> **2026-10-23资金恢复更新：** 新付费入口为 `budget_control/campaign.py`。额度不足明确输出“额度不够”并停止；补充额度后保留累计账本和全部有效成绩，显式断点继续。完整步骤见 [BUDGET_TOPUP_RESUME.md](BUDGET_TOPUP_RESUME.md)。原策略/控制/判分工具未改，不能用资金修订代替技术验收。

2026-10-23增量。模型/设置：**TypeSafe jev-1.13.0；原CPU仿真、API、隧道和几何＋文字输入**。依赖、权重、观测、提示词、控制器及其余设置沿用本目录原README/AMD说明。本文件只列补测核心步骤，不修改旧目录，不重新测旧有效失败。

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
export BASELINE=2
export PREV_RUN="/实际/baseline2/前两类已完成目录"
export NEW_RUN="/实际/baseline2/object_semantic_v1"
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

## 3. 新增80条件的CPU零付费检查

复用原环境、API版本、受限密钥文件和原隧道；仍是几何＋文字，不额外增加RGB。如果原配置绑定baseline1健康引用，补测保留保护；相关健康故障按原配置诊断，不计模型失败。

```bash
export TOOLS="$NEW_RUN/operator_package/tools"
export BUDGETCTL="$REPO_ROOT/evaluations/rm75_libero_pro_amd_20261013/baseline2_amd_handoff/budget_control"
export CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=softpipe
cd "$NEW_RUN"
"$EVALPY" "$TOOLS/test_budget_guards.py"
"$EVALPY" "$TOOLS/test_forecast_units.py"
"$EVALPY" -m unittest -v test_protocol
"$EVALPY" "$NEW_RUN/baseline2_offline_queue.py" --root "$NEW_RUN" --mode offline
"$EVALPY" "$NEW_RUN/test_runtime_chain.py" --root "$NEW_RUN"
```

要求INTERFACE_VALIDATED、REQUEST_CHAIN_VALIDATED为当前源码PASS；新增80绑定、四族控制和信息泄漏检查通过，云端请求0。

## 4. 核验新余额和本阶段预算，再测试三题

填写前两类结束后的实际余额与独占分配额，不把最初约50美元当成剩余余额。新预算只覆盖本补测目录三题＋正式4000＋故障回执，旧账本保留。先核对供应商价格仍符合原计价；若变化，先审查会计版本。

```bash
export TYPESAFE_API_KEY_FILE="/实际/受限目录/typesafe.key"
export TYPESAFE_PROXY='http://127.0.0.1:17890'
export VERIFIED_BALANCE_USD='填写实际余额'
export SUPPLEMENT_LIMIT_USD='填写本阶段分配总额'
export RESERVE_USD='填写保留金额'
export MAX_PROJECTED_DAYS='填写允许的最长剩余天数'
export PILOT_LIMIT_USD='0.20'
"$EVALPY" "$TOOLS/configure_budget.py" --run-root "$NEW_RUN" \
  --verified-balance-usd "$VERIFIED_BALANCE_USD" --allocation-usd "$SUPPLEMENT_LIMIT_USD" \
  --safety-reserve-usd "$RESERVE_USD" --pilot-ceiling-usd "$PILOT_LIMIT_USD" \
  --max-projected-days "$MAX_PROJECTED_DAYS" --balance-source 'Owner verified TypeSafe console after stage1' \
  --exclusive-allocation-confirmed
"$EVALPY" "$BUDGETCTL/test_budget_resume.py"
"$EVALPY" "$BUDGETCTL/manage.py" attach --run-root "$NEW_RUN"
"$EVALPY" -u "$BUDGETCTL/campaign.py" --run-root "$NEW_RUN" --mode pilot --max-spend-usd "$PILOT_LIMIT_USD"
"$EVALPY" "$NEW_RUN/audit_completed.py" --root "$NEW_RUN"
"$EVALPY" "$TOOLS/b2_servo_audit.py" --run-root "$NEW_RUN"
for CASE in case_01 case_02 case_03; do
  "$EVALPY" "$TOOLS/replay_trajectory.py" --case "$NEW_RUN/pilot/$CASE" \
    --output "$NEW_RUN/pilot/$CASE/overview.mp4" --overview
done
```

固定task26/init14、task0/init25、task43/init3分别为新的Object/Object/Semantic。0.20是三题限额，不是实际费用预测；不足或外部故障保存现场停止，不无限重试。三题有效完整、逐请求有计价回执、独立判分/控制/CPU录像PASS后人工看动作，按新完整样本更新费用/工期预测；不能保证现有余额足够。审核不增加API请求。

## 5. 人工准入后显式启动补测

```bash
"$EVALPY" "$TOOLS/approve_formal.py" --run-root "$NEW_RUN" --reviewer '填写审核人' \
  --confirm-video-and-control-review --confirm-no-unresolved-code-bugs
# 在自己的tmux中恢复变量并source "$SUP/threads.sh"
"$EVALPY" -u "$BUDGETCTL/campaign.py" --run-root "$NEW_RUN" --mode formal --max-spend-usd "$SUPPLEMENT_LIMIT_USD"
```

恢复时仍传本目录同一累计总上限，不清零账本。原资金/ETA预测和未知回执拦截保留。新结果在formal/episodes.jsonl。桌面代理隧道随电脑/SSH断开而失效，tmux不会替你维持它。

## 6. 结束后的报告

```bash
"$EVALPY" "$SUP/table.py" --root "$NEW_RUN" --require-complete
```

新目录应有COMPLETE_OBJECT_SEMANTIC.json和COMPLETE。自动生成reports/four_perturbations/下的MAIN_TABLE.json、MAIN_TABLE.csv、MAIN_TABLE_ZH.md、MAIN_TABLE_ROW.tex，按截图16格填写，前4000＋后4000＝8000。每格500，缺测为空，不填0；全16格齐才给Avg.，Panda文献参考与RM75自测仍分组。

异常保存现场并停止，不自动重试、不计模型失败。正常停止且无故障时才显式--resume，baseline2保留同一总费用上限。沿用原故障恢复流程，不删日志或手改PASS。若改变策略/控制逻辑或预算，先建立新版本并审核两阶段可比性，不能直接拼表。仅用补测完整回合更新费用/剩余时间，诊断不计正式均值。

## 7. 额度不足、补充额度和断点续补测

出现“额度不够”即停止且退出78，不计模型失败。按 [资金恢复完整步骤](BUDGET_TOPUP_RESUME.md) 将 `RUN2` 设置为 `NEW_RUN`，核验补充后的当前余额、登记新累计上限、对账并离线 `recover`，再执行：

```bash
"$EVALPY" -u "$BUDGETCTL/campaign.py" --run-root "$NEW_RUN" --mode formal \
  --resume --max-spend-usd "$SUPPLEMENT_LIMIT_USD" >> "$NEW_RUN/supplement_budget_resume.log" 2>&1
```

恢复时将 `SUPPLEMENT_LIMIT_USD` 更新为已审核的新累计总上限，不填充值金额或剩余差额。只保留原正式协议，跳过本补测目录已完成的全部有效回合；资金打断的未完成回合归档后才重做，不修改前两类成绩。新驱动结束后同样自动生成16格汇总。
