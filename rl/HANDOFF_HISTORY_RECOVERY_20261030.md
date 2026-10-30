# 下一轮：冻结成功的 BC，补恢复数据，对照世界模型动作历史

给 Zeyu / 训练侧，2026-10-30。代码分支：[bptt-history-recovery-20261030](https://github.com/AIGeeksGroup/MatildaJevBot/tree/bptt-history-recovery-20261030)。请使用该分支的新 checkout 和新 RUN 目录，保留已有成功 head、原数据及旧报告。

本轮目标是世界模型，不重训已经达到开发集 10/10 的 BC head。训练/采集不应接触 init40–49。本单不会自动启动 BPTT，也没有声称已取得新的仿真收益。

已核实：成功 BC 的输入是13维物理状态＋上一决策的7维物理动作；开发集30–39已全部使用。统一原来的 RMS 口径，采样对照是 EEF/Object **70.08/72.41 → 90.87/59.98 mm**，不是70.08/72.41→54.88/40.67。后者是先对各episode开方再求平均，不能混作门槛。

## 这次代码准备了什么

- WM新增 `--history-mode prev_action`，输入物理状态、上一动作、当前动作，仍只预测13维物理状态。episode首步历史清零，后续只使用实际已执行动作；想象展开时同步更新，梯度保留。
- BC/head、采集、WM共用动作编码：六轴 `reps/horizon` 只转换一次，夹爪open/close/hold为-1/+1/0。
- 恢复采集使用冻结 BC，注入短时限幅XYZ偏移，旋转和夹爪不随机改动；之后恢复参考策略。实际是否失败仍用官方成功/超时判断，不伪造“失败”标签。
- `case_uids` 表示物理初态，`episode_uids` 表示具体rollout。重复同一初态不算新增独立case；训练/验证按冻结case分组。BC监督排除强制扰动动作，WM学习所有真实施加动作。
- 统一 H8 **case-equal RMS**：`sqrt(mean_cases(mean_windows(||xyz_error||²))) × 1000`。同时报告成功/失败、接触、运动、扰动及恢复分层，H32继续作诊断。

## 1. 环境与检查

沿用已经完成10/10的mc2 Python、LIBERO和OSMesa环境，不重装torch。下列路径来自已有job，实际移动过时按原记录调整。

```bash
export PY=/shared/yue/jevbot-libero-20261010/rl-venv/bin/python
export ORIGINAL=/shared/yue/jevbot-bptt-pilot-20261026/runs/bowl-stove-prototype-pilot18
export HEAD=/shared/yue/jevbot-bptt-h8-diagnostic-20261029/runs/h8-sampling-pilot01/bc_clone_diag/head_prev_action_h512.pt
export SCHEME=/shared/yue/jevbot-decision-v3-20261018/evaluation-inputs/scheme.json
export BDDL_DIR=/shared/yue/jevbot-libero-20261010/LIBERO-ORIGINAL/libero/libero/bddl_files/libero_goal
export INIT_DIR=/shared/yue/jevbot-bptt-pilot-20261026/inputs/inits/libero_goal
export TASK=put_the_bowl_on_the_stove
export RUN=/shared/yue/jevbot-history-recovery-20261030/runs/pilot01
mkdir -p "$RUN"

# 在新分支仓库根目录，继承已成功job中的LIBERO_PATH/CONFIG、PYTHONPATH、OSMesa/ROCm设置。
"$PY" rl/run_bptt_checks.py --report "$RUN/code_checks.json"
"$PY" rl/make_recovery_plan.py --data "$ORIGINAL/bc_data.npz" \
  --metadata "$ORIGINAL/bc_data.meta.json" --world-model "$ORIGINAL/wm_h8_pos10.pt" \
  --out "$RUN/case_plan.json"
```

plan应为原16个训练case和4个验证case，后续新rollout沿用其归属。它校验原npz/模型内容身份与metadata，不靠重新随机切分分配case。已存在的plan不要手改或覆盖；更换原数据时另建RUN。

## 2. 先做恢复采集冒烟，再补完整的受控数据

先各取一个已登记训练/验证case、各做两次受扰动rollout。核对case UID、阶段标签、动作限幅、上一动作、接触可读性及仿真异常；这些smoke文件不加入正式合并，避免重复计算同一rollout。

```bash
for SPLIT in train validation; do
  "$PY" rl/collect_transitions.py --head "$HEAD" --scheme "$SCHEME" \
    --bddl-dir "$BDDL_DIR" --init-dir "$INIT_DIR" --tasks "$TASK" \
    --goal-calibration "$ORIGINAL/goal.json" --case-plan "$RUN/case_plan.json" \
    --collection-split "$SPLIT" --case-limit 1 --episodes-per-init 2 \
    --perturb-at 3 --perturb-steps 2 --perturb-max-bin-offset 2 --max-steps 300 \
    --seed 0 --device cuda --out "$RUN/smoke_${SPLIT}.npz"
done
```

`collection_phase`为0参考策略、1受扰动、2扰动后恢复；history应记录扰动后实际执行的动作。XYZ最多偏移2个离散bin，不是2米；这只是初始受控设置，不保证一定造成失败。若过早成功、无接触或没有恢复覆盖，应如实报告，不能修改success或无限延长同一失败回合来充样本。

冒烟通过后，保持同一设置，去掉 `--case-limit 1`，输出改为 `recovery_train.npz` / `recovery_validation.npz`。默认是16×2训练rollout和4×2验证rollout，共40条，仍只有20个物理case。不要混用epsilon全动作探索；若后续换扰动时刻或幅度，使用新文件并记录新设置。

```bash
"$PY" rl/merge_shards.py "$ORIGINAL/bc_data.npz" \
  "$RUN/recovery_train.npz" "$RUN/recovery_validation.npz" --out "$RUN/merged.npz"
```

合并会保留case、独立rollout和phase，拒绝重复rollout。原BC数据缺phase时只作为已知旧policy数据处理；旧random/epsilon探索缺标记的资料不能混作BC标签。

## 3. 同一批数据、同一case划分，对照无历史与上一动作

两组固定网络宽度、层数、损失、seed、学习率、训练预算与选择规则；history组仅增加7维历史输入。首层输入维度变化会改变参数及随机初始化序列，同seed不代表逐项相同的初始权重。不要同时加入关节/速度字段或换奖励。相同数据上两组更新数相同；与旧数据旧结果比较只能视为整套新方案的探索，不把补数据效果和训练量差异单独归因。

```bash
for HISTORY in none prev_action; do
  "$PY" rl/world_model.py train --data "$RUN/merged.npz" --scheme "$SCHEME" \
    --case-plan "$RUN/case_plan.json" --history-mode "$HISTORY" --sampling-mode case \
    --rollout-horizon 8 --rollout-coef 1 --position-weight 10 \
    --epochs 300 --batch-size 256 --hidden 256 --layers 3 --n-models 5 --lr 1e-3 \
    --seed 0 --device cuda --out "$RUN/wm_${HISTORY}.pt"

  "$PY" rl/world_model.py eval --data "$RUN/merged.npz" --scheme "$SCHEME" \
    --ckpt "$RUN/wm_${HISTORY}.pt" --horizons 1 4 8 32 --all-windows --gate-horizon 8 \
    --device cuda --report "$RUN/wm_${HISTORY}_eval.json"
done
```

只用checkpoint的验证case，不加 `--all-transitions`。观察 `endpoint_diagnostics.*.case_equal`、每case误差、接触/运动/恢复及失败分组和case数。不能把同case的多次尝试当作多个独立验证初态，也不能只筛成功轨迹。报告区分 `not_ready`（证据覆盖不足）与 `fail`（误差/动作依赖不合要求）。

本轮工程参考线仍是EEF <30 mm、Object <50 mm；全体、接触/运动、恢复及存在的失败分组均需审视。原H32失败不改写成通过。单seed若有改善，再复核稳定性；局部dD/da非零不能代替真实动作效果检查。

## 4. 新W&B凭据与结果回传

凭据统一为**新的wandb2文件**。本机默认 `F:\JevBot\key\wandb2.txt`；训练机请安全放置新文件并设置路径，不把token写入MD、Git、命令参数值或日志。旧 `WANDB_API_KEY` 环境值不作为后备。

```bash
export JEVBOT_WANDB_KEY_FILE=/secure/path/wandb2.txt
"$PY" monitor_wandb.py --full

# 先离线检查报告字段；不读key、不联网。
"$PY" rl/upload_wm_report.py --report "$RUN/wm_prev_action_eval.json" \
  --run-id history-recovery-pilot01-prev-action-seed0 --dry-run

# 确认后登记已完成的评估与JSON附件；none组用不同run-id同样登记。
"$PY" rl/upload_wm_report.py --report "$RUN/wm_prev_action_eval.json" \
  --run-id history-recovery-pilot01-prev-action-seed0
```

上传器使用明确的case RMS键，不会把mean(RMS)写成门槛指标；它登记的是已完成评估，不代表正在持续训练。运行中请回传job ID、RUN目录和最新日志，结束后回传case_plan、各npz及meta、两组WM/JSON、checks和源码commit，提供可下载证据位置。

通过H8后才讨论短BPTT。代码已让历史head与历史WM接口一致、保留上一动作梯度、继承已成功512维head并排除强制扰动BC标签，但本轮不自动启动策略优化。已成功的BC head和init40–49继续保留。
