# Baseline1 AMD V8：更新、验收、正式测评

范围：RM75、position/task两类、40基础任务×2×50初态=4000回合。这里只测评，不训练。先读 [放置阶段修复](PLACE_REPAIR_V8.md)。baseline2/4和其他仓库区域不变。

## 1. 更新与环境

确认停止的是自己的旧作业，保留旧现场。检查本地修改；有修改则另建克隆，不用reset/clean覆盖。模型运行中不能修改冻结helper或检查点运行时代码。

```bash
git -C "$BASE/repo" status --short
git -C "$BASE/repo" pull --ff-only
export PKG1="$BASE/repo/evaluations/rm75_libero_pro_amd_20261013/baseline1_amd_handoff"
source "$PKG1/tools/threads.sh"
"$EVALPY" "$PKG1/tools/verify_package.py"
```

首次安装按主README第4–5节配置BASE、EVALPY、MODELPY、CKPT、HFCLI。已有环境可复用，但核验依赖、记录实际MI325X或MI355X，不把模板当真机型号。不升级共享驱动，不装CUDA专用扩展到ROCm环境。

## 2. 权重与离线检查

权重下载一次；已有正确权重不重复下载。固定revision：

```bash
"$HFCLI" download Maincode/matilda-jev-fp4 \
  --revision c69aaec24282c670120a908a9a905d6448dff8a7 --max-workers 1 --local-dir "$CKPT"
"$EVALPY" "$PKG1/tools/verify_checkpoint.py" --checkpoint "$CKPT" --package "$PKG1"
"$MODELPY" "$PKG1/tools/verify_fp4_backend.py" --checkpoint "$CKPT" --output "$BASE/fp4_backend_probe_v8.json"
EVALPY="$EVALPY" bash "$PKG1/tools/run_offline_checks.sh"
```

verify_checkpoint会覆盖检查点中的运行时代码，须先停止自己的旧服务。12个权重字节不变，E4M3fn软件解码不换成FNUZ。小矩阵检查仍须通过，但不要求完整AMD模型匹配旧NVIDIA confidence。离线测试使用合成响应/worker，不运行GPU模型、机器人回合或付费API。

## 3. 模型服务

在模型专用shell先限线程，仅暴露确认空闲的卡。CPU验收在另一个shell执行。8899被占用先核对归属，不抢端口。

```bash
source "$PKG1/tools/threads.sh"
export ROCR_VISIBLE_DEVICES=0   # 改成确认空闲的物理卡
unset CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export SERVICE_DIR="$(mktemp -d "$BASE/model-service-XXXXXXXX")"
export SERVICE_ID="$SERVICE_DIR/identity.json"
"$MODELPY" -u "$PKG1/tools/model_service.py" --checkpoint "$CKPT" \
  --backend reference --port 8899 --identity-file "$SERVICE_ID" \
  > "$SERVICE_DIR/service.log" 2>&1
```

该进程持续运行。将实际SERVICE_ID路径交给CPU shell，不能重新生成空目录。health应返回matilda-jev-fp4、reference、实际AMD型号、HIP及runtime_fingerprint。CUDA诊断服务不能附加AMD正式测评。模型权重/源码/运行时变化和非法输出仍会拦截。

## 4. 新目录一键验收

CPU shell恢复BASE/PKG1/EVALPY，并填写模型shell提供的真实SERVICE_ID：

```bash
source "$PKG1/tools/threads.sh"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export RUN1="$BASE/runs/baseline1_rm75_v8_$(date -u +%Y%m%dT%H%M%SZ)"
export SERVICE_ID="/实际/model-service-XXXXXXXX/identity.json"
"$EVALPY" -u "$PKG1/tools/b1_acceptance_pipeline.py" \
  --run-root "$RUN1" --identity-file "$SERVICE_ID"
```

顺序：包→生成V8副本→附加模型→源码/缓存/合成故障→模型输出有效性→80条件绑定→五题10/50/42/5/0（init0，最多100决策）→独立最终状态判分→CPU录像→最终验收。

**已取消跨GPU choice/confidence一致性门槛。** golden_model_check.py保留名称，现在只要求schema3的输出/缓存完整性证明，不因旧值不同失败；不检查0.001/1e-5容差。NaN/Inf、HTTP、非法概率、接口格式和缓存损坏仍会停止。

五题有效失败也可以通过，不要求成功率>0，不重刷失败，不剔除task10/42。重点查看task0目标/方向、下降、夹持及释放轨迹与task5的IK残差。仍有控制故障时保留现场，修复后新版本/新目录复验。

日志在 `$BASE/runs/acceptance_logs/<RUN名>_<UTC时间>_<随机后缀>/`，STATUS.json记录失败阶段。旧PASS、旧服务、旧诊断不能继承。该命令不会自动启动正式4000回合。

## 5. 动作时钟与主表口径

默认fixed-0.96：每个实际执行的非终止决策60帧×8步×0.002秒=0.96秒，最多100决策；加250启动步，总上限48250步=96.5秒仿真时间。提前终止可更短。wall、模型耗时、缓存逻辑时长分别记录。

固定仿真时钟避免显卡快慢改变动作时长。参考 [LIBERO固定control_freq=20](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/libero/libero/envs/env_wrapper.py) 和 [LIBERO-Pro任务族动作上限](https://github.com/Zxy-MLlab/LIBERO-PRO#evaluation-on-openvla)。0.96秒是本RM75高层控制器自定义值，不是官方20 Hz单步或论文规定。

latency-v6仅供历史诊断，本版正式入口拒绝该模式。旧acknowledge参数为兼容保留，新默认不需额外确认。V8、旧AMD诊断和旧840个NVIDIA回合不能混合。

主表RM75实验组与公开Panda文献参考分组。RM75组披露各系统观察、控制频率、动作/物理预算；此次未改baseline2/4，baseline3尚待验收，不能宣称四者控制预算已统一。

## 6. 正式启动、监督、汇总

只有输出/缓存、80绑定、五题完整回合、独立判分、CPU录像及源码/服务/固定时钟证据都通过，且无未解决基础设施故障，才另行启动：

```bash
source "$PKG1/tools/threads.sh"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
"$EVALPY" -u "$RUN1/coordinate_split_v3.py" "$RUN1" > "$RUN1/coordinator.log" 2>&1
```

公开队列重复核验，不绕过入口运行private core。仅前两类、单worker、50唯一初态，600秒故障期限。数值损坏、HTTP/接口/绑定故障、异常退出、模型/源码变化保存现场并停止，不计模型失败、不自动重试，只停止身份确认的自有进程。

沿用主README的三小时监督与自动汇总。报告包括分扰动/任务族/任务成功率、失败原因、完整回合真实耗时、满步/提前终止及有无轨迹分组、请求/缓存次数和剩余时间。完成必须4000个唯一有效task/init且无未解决故障。五题不能可靠外推全量成功率或精确ETA。

## 7. 验证边界

[可选数值诊断](NUMERICAL_DIAGNOSIS.md)不在正式链路中，不必先解决旧confidence差异。bl12实查无卡、0.5CPU/2GiB，只运行可执行的离线源码/控制几何/合成故障测试，没有新的GPU或五题闭环成绩。学长在目标AMD按第4节重验即可，无需提供SSH。
