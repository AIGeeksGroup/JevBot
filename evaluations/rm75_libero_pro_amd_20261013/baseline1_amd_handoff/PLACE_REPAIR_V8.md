# Baseline1 V8：放置阶段修复与重新测评

本次依据负责人提供的 `FIX_RM75_PLACE_PHASE_FOR_SIMING.md`，结合原始源码与五题日志核验后修改。文件中的推断作为线索，不直接当作已证实根因。此次只更新baseline1，不改baseline2/4、原始归档、场景、权重或其他仓库文件。

## 核验结论

1. task0确实存在夹持着碗反复lower/lift/carry的现象。但不能据此断言“模型全对、一定只是Z0”。正式 `TaskSim.state()` 已对TCP、物体、目标统一减去动态 `support_z`；IK入口统一加回一次。旧 `source/libero_rm75_policy.py` 的Z0常量仍在只读归档中，但这几个方法在正式TaskSim被覆盖，不参与正式放置坐标转换。
2. 旧step0记录的TCP相对z约1.028，不能仅凭这个数字认定为世界坐标。相对坐标也可以高于1米。实际目标z=0.9920949与相对approach z=0.0936949的差为0.8984001，与运行时原点相符。新版同时记录世界和相对坐标，并逐字段校验，避免继续猜测。
3. **确认的逻辑错误**：bridge先根据目标算offset并让模型选方向，adapter随后又将lift/carry的世界目标抬到 `goal_point.z+0.16`，没有重新计算模型看到的方向。task0 step31原carry z偏移约−0.0081米，模型选择negative；实际执行目标相对当前TCP却是约+0.0054米。这是目标和方向不一致，不是跨GPU confidence差异。

## V8修改

- 搬运高度在模型motor请求前统一计算：相对高度 `max(0.18, selected_target_center_z+0.16)`；geometry的“已到搬运高度”判据同步使用该值减0.015米。目的地仍由模型选择，不读取评测答案替模型规划。
- 删除模型请求之后的目标抬高。模型看到的目标与传给IK的目标只相差一次坐标原点转换；不替换模型的intent、xyz方向或手指输出。
- 保留lift每次最多上升0.06米；lower每轴目标位移限制为±0.03米，避免一次要求下降十多厘米。这是明确披露的控制器变更，不保证任务一定成功。
- 坐标记录增加 `coordinate_frame=support_relative`、`support_origin_world_xyz_m` 以及TCP/物体/目标的world字段。bridge在几何计算前检查换算一致、长度和有限性；不使用“找最接近0.9米的table/floor”启发式，也不静默退回错误常量。
- 动作时钟默认固定0.96秒，最多100次决策；与推理wall时间分离。实际控制器版本为 `rm75_place_geometry_v8`，生成代码和新服务证据重新冻结。

保留IK、随机起点、执行器、重力补偿、implicitfast和0.002秒物理步。`original_runtime/` 是旧版本溯源，不能直接执行它启动新版正式测评；使用tools生成的新目录。

## 取消跨GPU数值门槛

按负责人明确要求，**不再要求AMD相对旧NVIDIA的choice一致、confidence误差≤0.001或重复推理误差≤1e-5**。这些是之前添加的迁移回归条件，不是LIBERO-Pro官方评分要求。新的正式入口不会因为这类差异拒绝运行，也不将差异解释为任务失败。

`golden_model_check.py` 文件名为兼容保留，现在执行18组**输出格式与精确缓存检查**：36次真实本地HTTP请求、18次缓存命中；检查请求/选项顺序、返回行数、概率有限/合法/归一化、choice/confidence与本次概率的关系，以及缓存是否原样返回。结果为schema3的 `MODEL_OUTPUT_REPORT.json` 和 `cache_service_proof.json`；旧值比较仅为不参与放行的记录。可选 `collect_numeric_evidence.py` / `compare_numeric_evidence.py` 不在正式验收链路中。

NaN/Inf、MuJoCo警告、HTTP/接口故障、场景绑定错误、源码/权重漂移、异常退出、600秒故障期限仍会拦截并保存现场。旧 `MODEL_NUMERIC_FAILED.json` 不再作为新版放行条件，但也不删除旧目录；旧证明不能用于新版，需要新目录。

## 学长如何重跑

1. 确认停止的是自己的旧作业；保留旧现场。正常快进更新GitHub，不覆盖本地修改。按主README恢复BASE、PKG1、EVALPY、MODELPY、CKPT和新SERVICE_ID。
2. 校验包、权重，运行 `EVALPY="$EVALPY" bash "$PKG1/tools/run_offline_checks.sh"`。模型服务与CPU仿真分开shell，双方都先加载线程限制；模型用reference/单张空闲AMD卡，CPU用OSMesa。
3. 新建V8运行目录，运行一键验收：

```bash
source "$PKG1/tools/threads.sh"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export RUN1="$BASE/runs/baseline1_rm75_v8_$(date -u +%Y%m%dT%H%M%SZ)"
"$EVALPY" -u "$PKG1/tools/b1_acceptance_pipeline.py" \
  --run-root "$RUN1" --identity-file "$SERVICE_ID"
```

它按顺序完成包/源码、模型输出/缓存、80条件绑定、原五题10/50/42/5/0（init0，最多100决策）、独立最终状态判分、CPU录像和最终验收。不会自动启动4000回合。检查task0的目标/方向、下降幅度、夹持和释放轨迹；task5的IK残差；模型选择错误必须如实保留。

4. 五题**完整且无基础设施故障**即可通过，不要求成功数>0。不得为了出现成功重刷，不得把task10/42标记为unsupported并从分母删除。仍是40基础任务×2类×50初态=4000回合。
5. 只有全部验收通过后，使用 `AMD_RECOVERY_20261018.md` 的正式启动命令。若任务有效失败，记为失败；若控制/接口仍异常，保留日志并停止。继续自动输出分扰动/任务族/任务成功率、失败原因、真实耗时与剩余时间。

这是一批新控制器/时钟成绩，不能合并旧840回合或旧五题。公开Panda成绩单列文献参考，RM75组披露各系统自己的控制/预算。这里进行测评，不启动训练。

## 已验证与待验证

本地及bl12可执行的离线回归验证用于检查代码与故障拦截，不等于AMD模型或真实闭环验收。bl12目前无卡、0.5CPU/2GiB，未运行GPU模型，也未产生新的五题成绩。**不能承诺task0修复后一定成功，不能把原五题0/5改为成功。** 目标AMD机按上述五题流程重新验收即可，不再需要先解决跨GPU confidence差异。
