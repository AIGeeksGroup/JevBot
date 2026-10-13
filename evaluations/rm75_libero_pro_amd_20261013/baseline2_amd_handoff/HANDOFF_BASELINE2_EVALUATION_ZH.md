# JevBot Baseline 2 测评交接文档——TypeSafe Jev 1.13／RM75

日期：2026-10-13。项目：**JevBot: Decision Models Shaping the Future of Efficient Embodied Control**。

本文交接尚未完成验收的闭源模型测评实现及其验收流程，组织形式参考提供的训练交接文档；**不需要训练、训练凭据或训练检查点**。Baseline 2 在 CPU 上仿真并调用 TypeSafe。只有 Baseline 1 使用选定的一张空闲 AMD MI325X。两者的运行目录、日志和验收证明必须分别保存。

## 1. 当前真实状态与下一步任务

**Baseline 2 的完整链路尚未通过三回合运行验收，不能描述为已完成或已验证的 benchmark 成绩。** 最新导出实现为 RM75／Jev 1.13 V5。

中断前，V5 在旧服务器通过了 80 个条件的接口绑定、四个任务族的控制检查，以及真实场景的离线请求链路测试。这些是历史回执，不能替代新服务器或迁移后源码的验收。第一道固定付费测试题已完整结束；第二题在 AutoDL 切换为无卡模式、仅剩 0.5 核 CPU 和 2 GB 内存时中断；第三题未启动。原服务器必须保持停止，其监督自动化已删除。

| 历史固定测试题 | 结果 |
|---|---|
| 任务 26／初态 14，position／Goal | 已完整结束，`success=false`，终止原因 `environment_action_limit`；300 个控制步、601 次 HTTP 调用、546,019 个输入 token、273.33 s，估算费用 $0.022932798；未记录到数值／接口故障；独立最终状态审核仍未完成 |
| 任务 0／初态 25，position／Spatial | 已记录 86 个控制步、保存 174 次请求后中断；159,677 个已计价输入 token，已知估算费用 $0.006706434；缺少完整最终结果／轨迹，作为基础设施中断排除 |
| 任务 43／初态 3，task／Spatial | 未启动 |

包内事故记录和隔离元数据保留了上述历史。完整且有效的失败是实验记录，不得为了获得成功而重刷。“验收通过”指三个有效完整回合，以及独立的请求回执、判分、控制和轨迹审核均通过；**即使任务成功数为 0/3，测评链路仍可能通过有效验收**。

下一步：在新 CPU 环境中重建冻结协议；通过离线保护检查；对 **相同的三道预注册题目** 各运行一个完整回合；独立审核；实测时间和费用；只有验收与预算检查都通过后，才能启动带保护的 4000 回合正式测评。不得将旧中断测试混入新批次的成绩分母。

## 2. 冻结的测评定义

| 项目 | 设置 |
|---|---|
| 闭源模型 | TypeSafe **`jev-1.13.0`**，固定精确版本 |
| 接口地址 | `https://api.typesafe.ai/v1/systemone` |
| 机械臂 | **RM75**；负责人已舍弃早期原生 Panda 方案 |
| 范围 | 仅 position 和 task 两类扰动 |
| 正式总量 | 40 个基础任务 × 2 类扰动 × 50 个提供的初态 = **4000 回合** |
| 索引 | 任务 0–39 为 position，40–79 为 task；初态 0–49 |
| 包含的基础任务族 | Spatial、Object、Goal、Long（`libero_10`），每族十个任务 |
| 控制时钟 | 20 Hz；每个控制动作推进 25 × 0.002 s 的 MuJoCo 物理步 |
| 初始稳定阶段 | 10 个控制步，即 0.5 秒仿真时间 |
| 积分器 | `implicitfast` |
| 动作上限 | Spatial 220、Object 280、Goal 300、Long 520 |
| 等待 API 时的仿真 | 暂停；网络延迟不推进物理时间 |
| 请求方式 | 子任务切换时批量选择带类型的操作／参数；每个动作先选择 intent，再批量选择 xyz／手指动作 |
| 重选 | 最多三次有界规划尝试；不得无限循环 finish／重选 |
| 观测 | 官方英文指令、公开仿真几何／接触／关节状态及模型选择的历史 |
| 仅供判分的数据 | 官方目标列表、正确目标对象和完整任务成功标签 |
| 成功判定 | 在实际 RM75 最终物理状态上计算官方 LIBERO 谓词 |
| API 超时 | 每请求 20 s；不自动重试 HTTP；不缓存回答 |
| API 连接 | 校验 TLS，复用持久连接 |
| 请求数量保护 | `5 × family_action_cap + 5`；属于基础设施保护，不是策略失败上限 |
| 回合故障期限 | `110 × family_action_cap + 180` 秒；与仿真动作预算分开 |
| Worker | 单个串行 CPU worker；数值线程池限制为一个线程；隐藏 CUDA／HIP／ROCR 设备 |

详细、可机读的规范见 `FROZEN_PROTOCOL.json`。原先 500 回合的要求已由负责人纠正为 **50 回合**。100 次决策上限属于 Baseline 1，不得直接复制到这个独立的 Baseline 2 协议。两者共享测评范围和官方成功任务，但负责人明确允许不同的观测、候选动作、提示词、控制方式与推理预算。

两类扰动中都包含 **Object 基础任务族**。无论速度或剩余资金如何，`object`、`semantic`、`environment` 扰动类别都不在本次范围内。完成后不会自动启动这些类别。

### “官方 Jev 协议”的具体含义

TypeSafe 文档规定了结构化／文字状态、带类型的决策问题和版本化 Jev 模型。未找到供应商提供的 LIBERO／RM75 机器人策略或规定的机器人控制协议。本实现采用其文档中的 API 模式；机器人策略／控制器由我们适配。不得将其标注为供应商的官方 LIBERO baseline。[TypeSafe API](https://docs.typesafe.ai/api)、[状态定义](https://docs.typesafe.ai/concepts/state)、[问题并行分发](https://docs.typesafe.ai/patterns/fan-out)、[封闭选项函数调用](https://docs.typesafe.ai/cookbooks/function_calling)。

API 模型 `jev-1.13.0` 与 Maincode 的 `matilda-jev-fp4` 不是同一模型。不得把云端桥接指向 Baseline 1 的本地服务，也不得默默替换为其他 Jev 版本。

## 3. 包内内容与外部准备项

本目录是原交接压缩包的展开代码，包含全部脚本、官方场景资源、80 组任务／初态和历史证明。使用 GitHub 克隆版本的 `baseline2_amd_handoff/`；无需下载 ZIP。

| 路径 | 用途 |
|---|---|
| `original_runtime/` | 未修改的 V5 worker、策略、适配器、API 客户端、测试、审核和协议 |
| `tools/prepare_run.py` | 创建新运行目录，迁移资源路径，将凭据／隧道配置外置，并冻结源码 |
| `tools/b2_campaign.py` | 分开的 pilot／正式阶段，排他锁，唯一回合成绩记录，验收／费用／故障保护 |
| `tools/b2_servo_audit.py` | 独立重算每个完整测试回合中关节目标的正运动学 FK 及坐标轴约束 |
| `tools/replay_trajectory.py` | 对已保存物理状态进行 CPU 回放，不新增推理或重新计分 |
| `tools/render_selected_b2.py` | 冻结的首批成功／失败录像选择规则，最多 48 个录像 |
| `shared/official_code/` | 固定版本的 LIBERO-Pro 实现和场景资源 |
| `shared/benchmark_inputs/` | 80 组精确任务／初态，每组 50 个初态 |
| `shared/robot_meshes/` | 原始 RM75 网格 |
| `provenance/old_results/` | 首个完整 V5 回合，以及服务器中断事故／隔离元数据 |
| `provenance/old_validation_receipts/` | 历史离线诊断，不代表新验收证明 |
| `PACKAGE_HASHES.json` | 文件完整性清单 |
| `LOCAL_MIGRATION_VALIDATION.json` | 源码／输入／预算保护检查，不代表新增真实 API 或仿真验收 |

代码版本：`eafdb809426b13153aa1e4c42d6601844217dfec`。数据集版本：`c86fc3b8293185a6f373677018ff3e37f8391602`。

Baseline 2 不需要大型本地模型。本目录不含 API 密钥、SSH 凭据、Hugging Face／GitHub／W&B token 或含凭据的训练参考文档。通过团队认可的私密渠道向负责人取得密钥，存放在包外。密钥的实际剩余余额 **尚未核验**。


### LIBERO-Pro 是否还需要下载？

**本次 position＋task 测评不需要额外下载 LIBERO-Pro，也不需要 imitation-learning demo／训练数据。** 仓库已经包含固定官方代码、实际使用的场景资源、RM75 网格、80 个任务条件及每条件 50 个官方初态。

| 本次使用的内容 | 包内位置 |
|---|---|
| 固定官方实现及完整场景资产 | `shared/official_code/`，场景资产在 `libero/libero/assets/` |
| 80 个正式 BDDL 任务文件 | `shared/benchmark_inputs/bddl/` |
| 80 组初态数组，每组 50 个唯一初态 | `shared/benchmark_inputs/init_numpy/` |
| 原始初态文件，供哈希与溯源检查 | `shared/benchmark_inputs/init_original/` |
| RM75 网格与本体参数 | `shared/robot_meshes/` 和 `original_runtime/source/rm75.xml` |

`prepare_run.py` 会创建配置并指向这些冻结资源。先运行 `verify_package.py` 检查文件完整性；不要再用 `pip install libero` 或另外克隆最新 benchmark 来覆盖这套资源。`unused_training_datasets` 是未使用的配置占位，不需要创建或下载训练数据。

额外准备项只有运行环境／系统图形库、baseline1 的 11 个大型 FP4 分片、baseline2 的密钥／可用余额／网络隧道。接收者需要有这个私有 GitHub 仓库的读取权限，使用自己的 GitHub 账号认证；本机的授权 token 不随交接传递。

## 4. 准备共用服务器并保护 Baseline 1

按照 Baseline 1 交接文档准备 ROCm 模型并验收 AMD 运行。Baseline 2 只需要 CPU 测评环境；Baseline 1 未运行时，也可单独完成 CPU 验收。默认并行方案会绑定新 Baseline 1 的配置清单，并在启动新的云端回合前检查其健康状态。

以下为 **学长服务器上的 Linux 命令**：

```bash
export BASE="$HOME/jev-evaluation"
mkdir -p "$BASE"
cd "$BASE"
# Reuse the clone from baseline1; if not cloned yet, clone it once.
# git clone https://github.com/AIGeeksGroup/MatildaJevBot.git repo
export EVAL_SRC="$BASE/repo/evaluations/rm75_libero_pro_amd_20261013"
export PKG2="$EVAL_SRC/baseline2_amd_handoff"
export RUN2="$BASE/runs/baseline2_rm75_jev113_v5_amd_20261013"
export RUN1="$BASE/runs/baseline1_rm75_v6_amd_20261013"
export EVALPY="$BASE/.venv-eval/bin/python"
source "$PKG2/tools/threads.sh"
export CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
"$EVALPY" "$PKG2/tools/verify_package.py"
```

如果测评环境还不存在：

```bash
python3.12 -m venv "$BASE/.venv-eval"
"$EVALPY" -m pip install -r "$PKG2/requirements-eval.txt"
"$EVALPY" -m pip check
"$EVALPY" -m pip freeze > "$BASE/evaluation_environment.txt"
```

使用 Python 3.12 和固定版本的仿真依赖，不使用训练环境。CPU 录像需要 OSMesa／软件 OpenGL 及常规 GLFW／GL 库；如缺少 `libosmesa6`、`libgl1`、`libglfw3`、`ffmpeg`，请管理员提供。不要为了修复 Baseline 2 安装问题而安装 CUDA Torch 或使用 GPU 渲染。

必须在 **每个 tmux shell 内** 加载线程限制，然后在 Baseline 2 shell 中隐藏全部三个 GPU 可见性变量。模型服务的 GPU 屏蔽设置属于单独的 Baseline 1 shell。Python 入口也会强制这些 CPU 设置。CPU／主机内存／磁盘仍然共享，因此需要实测干扰；CPU-only 不代表不占用资源。

## 5. 密钥、隧道与请求发送前检查

将密钥存放在包和运行目录之外，仅当前用户可读的文件中。下列方式不会把密钥值写入 shell 历史：

```bash
mkdir -p "$BASE/private"
chmod 700 "$BASE/private"
umask 077
read -r -s -p 'TypeSafe API key: ' TYPESAFE_SECRET
printf '\n'
printf '%s' "$TYPESAFE_SECRET" > "$BASE/private/typesafe.key"
unset TYPESAFE_SECRET
chmod 600 "$BASE/private/typesafe.key"
export TYPESAFE_API_KEY_FILE="$BASE/private/typesafe.key"
export TYPESAFE_PROXY='http://127.0.0.1:17890'
```

不得打印／cat 密钥文件、把密钥放入提示词、提交到代码库、作为命令行参数传递，或装入共享压缩包。请求／响应日志会对凭据脱敏。Worker 从文件读取密钥；不能根据密钥字符串推断供应商身份或余额。

### 在新服务器上重建原来已确认的隧道

旧 AutoDL 隧道不会自动迁移。在 **运行 7890 端口本地代理的 Windows 电脑上**，使用学长确认的新服务器 SSH 别名：

```powershell
ssh -N -o ExitOnForwardFailure=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -R 127.0.0.1:17890:127.0.0.1:7890 SENIOR_SSH_ALIAS
```

`SENIOR_SSH_ALIAS` 是新服务器别名的占位符，不是旧 `autodl-JevBot`。按正常流程核验新主机密钥，并保持隧道运行。付费调用前，检查新服务器的回环监听和经过证书校验的 TLS 连接。如果供应商允许该服务器出口直接访问，也可取消 `TYPESAFE_PROXY`，改用校验 TLS 的直连；测评中途不得在没有记录的情况下切换线路。

客户端只接受已确认的 **127.0.0.1:17890** 回环 HTTP CONNECT 代理，或证书校验正常的直连 HTTPS。它不会关闭证书校验，也不接受任意含认证信息的代理字符串。TCP 隧道连通不能证明密钥／模型可用；第一次付费测试响应必须核对 HTTP 状态、`jev-1.13.0` 和 token 回执。HTTP 403／429、地域／供应商限制、余额不足或隧道缺失，均属于基础设施／外部故障。保存响应并停止，不得计为策略失败或循环重试。

**持续运行的关键区别：** tmux 可以使 CPU 实验在 Codex 关闭后继续运行，但从桌面电脑建立的 SSH 隧道会随着该电脑、代理或 SSH 会话停止而断开。无人值守测评应安排供应商认可的持久线路，或可靠维护的隧道。采用当前线路时，不能声称云端测评完全不依赖本地电脑。

## 6. 离线验收：零付费调用

### 第一步：创建并冻结运行副本

并行测评时，应在 Baseline 1 已绑定在线模型服务，且其配置清单将保持稳定后，执行：

```bash
"$EVALPY" "$PKG2/tools/prepare_run.py" --baseline 2 --run-root "$RUN2" \
  --baseline1-root "$RUN1"
```

如单独完成 CPU 验收，可不传 `--baseline1-root`，但要使用独立运行目录。后续不得默默修改已冻结的引用。不会导入旧测试成绩或旧 PASS 标记。本次迁移保留策略、中性机械臂初始姿态、官方非机器人初态和控制预算；新源码清单记录路径／网络线路／保护机制变化。

### 第二步：协议检查、全部 80 个条件绑定及四任务族控制测试

```bash
cd "$RUN2"
source "$PKG2/tools/threads.sh"
export CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
"$EVALPY" -m unittest -v test_protocol
"$EVALPY" "$RUN2/baseline2_offline_queue.py" --root "$RUN2" --mode offline
```

要求 `INTERFACE_VALIDATED.json` 为 PASS，`source_manifest_sha256` 匹配，完成 80 个绑定、四个任务族控制测试、80 个目标泄漏反事实检查，worker 为单线程，模型调用数为零。必须 **重新完整绑定验证**，不得跨服务器使用 `--reuse-bindings-from` 跳过验证。每个条件必须有 50 个唯一且有限的初态，并通过精确导出哈希检查。

绑定后的非机器人 qpos／qvel 必须与官方场景初态相同。V5 机械臂复位使用固定、仅由机器人本体确定的中性姿态，每个场景都检查 FK 和外部穿透；它不是复制 Panda 的关节数值，也不是根据任务目标选择。Baseline 1 保留其自身冻结的机械臂初始姿态，不得为了让两者相同而默默修改任一方案。

### 第三步：真实场景上的完整类型化请求链路测试

```bash
"$EVALPY" "$RUN2/test_runtime_chain.py" --root "$RUN2"
```

要求 `REQUEST_CHAIN_VALIDATED.json` 为 PASS，覆盖七个真实场景上下文，云端调用数为零，请求链路审核期间物理状态不推进。该测试验证指令／状态序列化、原生 JSON 布尔值／标量、planner→intent→motor 数据格式和复合操作切换，不支付推理费用，也不以优化 benchmark 成功率为目的。

### 付费测试前需要检查的控制器约束

- 每个控制动作，命令对应的手指垫中点位移最多 0.006 m，姿态增量最多 0.04 rad，关节目标变化最多 0.1 rad。
- 保留模型选择的轴向符号；未激活坐标轴的漂移不得超出既定限制。
- 关节限幅采用整体缩放／FK 检查，不能逐关节截断而使实际笛卡尔运动反向。
- 在有界的位置优先回退中，只有未持物的空手可以暂缓不可执行的旋转；已经夹持时保留锁定的夹持朝向。
- 相应操作切换前，须处理悬停→下降、观测到的物体中心／TCP 偏移补偿、接触／夹持稳定，以及释放／撤离。
- 官方完整任务未成功时的 `finish`，以及所选物理关系未满足时的 `done`，都保留为有效失败。不得通过判分目标列表给规划器提供正确参数。
- MuJoCo 警告、NaN、HTTP 故障、源码变化或缺少计价信息的响应会停止链路并排除出成绩；有限数值本身不能证明每次失败都纯粹由模型造成。

原协议记录了历史修复，包括此前拒绝四舍五入概率的问题，以及关节限幅后的 FK 检查。受大小限制的原始供应商响应会在解析／验证 **之前** 保存。两位小数概率和使用冻结的舍入容差，不重新归一化，也不替换选择。若新响应被拒绝，应保留并排查，不能先假定是供应商或模型造成。

## 7. 三道付费测试题验收：有效失败不得补刷

预注册固定，随机种子为 20261012：

| 顺序 | 任务／初态 | 扰动 | 任务族 |
|---:|---|---|---|
| 1 | 26／14 | position | Goal |
| 2 | 0／25 | position | Spatial |
| 3 | 43／3 | task | Spatial |

使用原始 BDDL 文件及其解析出的指令。第一题的描述性文件名含有“in the bowl”，但官方成功原子谓词为 `on`；不得根据文件名猜测并替换谓词。

离线保护检查通过后，负责人先在供应商控制台确认 **真实可用余额、当前价格和本次独占分配额度**。不能用原先“约 $50”的说法当作已核验余额。本实现没有供应商余额查询端点；后续剩余金额由确认的起始额度减去全部本地回执推算。该账号其他任务不得同时消费本次分配资金；平台余额变化时停止并人工核对。

在创建 RUN2 后、第一次付费调用前，记录资金规则。下列变量必须由负责人填写，不能直接使用示例金额猜测：

```bash
export VERIFIED_BALANCE_USD=实际余额
export ALLOCATION_USD=本次测试加正式测评分配总额
export RESERVE_USD=保留金额
export MAX_PROJECTED_DAYS=负责人接受的最长剩余天数
"$EVALPY" "$PKG2/tools/configure_budget.py" --run-root "$RUN2" \
  --verified-balance-usd "$VERIFIED_BALANCE_USD" --allocation-usd "$ALLOCATION_USD" \
  --safety-reserve-usd "$RESERVE_USD" --pilot-ceiling-usd 0.20 \
  --max-projected-days "$MAX_PROJECTED_DAYS" --balance-source 'TypeSafe console verified by owner' \
  --exclusive-allocation-confirmed
```

金额必须有限且非负、分配总额必须大于零，且不能超过已核验余额减保留金。没有 `BUDGET_POLICY.json`、离线接口 PASS 和零付费请求链路 PASS，驱动程序不会进入付费测试。第一条实际响应再核验精确模型、HTTP 状态和 token 回执；它也是三题测试的一部分，不增加第四题连接测试。

保持隧道运行，再执行：

```bash
source "$PKG2/tools/threads.sh"
export CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
export TYPESAFE_API_KEY_FILE="$BASE/private/typesafe.key"
export TYPESAFE_PROXY='http://127.0.0.1:17890'
"$EVALPY" -u "$PKG2/tools/b2_campaign.py" --run-root "$RUN2" --mode pilot \
  --max-spend-usd 0.20 > "$RUN2/pilot_driver.log" 2>&1
```

$0.20 是 **三题测试的费用上限**，不是实际费用预测。机器人测试严格限定为三道预注册题目。驱动程序记录每次尝试、使用排他锁、核验冻结源码／官方代码，以及配置了 Baseline 1 引用时检查其健康状态，并保留全部原始回执。三题完成后不会自行启动正式测评。

要求三个结果均为 `VALID_EPISODE`、`metric_eligible=true`，模型 ID 一致，轨迹完整，请求有计价回执，无数值／接口故障，并生成 `PILOT_COMPLETE.json`。新完整链路仍可能暴露代码／后端缺陷，应保留现场并诊断。基础设施修复后，使用明确声明的新版本，保留全部历史并重新完成相关验收。不得替换有效任务失败或改选更简单的任务。负责人授权修复基础设施／代码并重试未通过验收的尝试，不代表授权调优成功率、增加任务、更换 API 版本或无限花费。

## 8. 三道付费题完成后的独立验收

```bash
"$EVALPY" "$RUN2/audit_completed.py" --root "$RUN2"
"$EVALPY" "$PKG2/tools/b2_servo_audit.py" --run-root "$RUN2"
for CASE in case_01 case_02 case_03; do
  "$EVALPY" "$PKG2/tools/replay_trajectory.py" \
    --case "$RUN2/pilot/$CASE" --output "$RUN2/pilot/$CASE/overview.mp4" --overview
done
```

这些步骤只在 scratch／最终状态上审核，不新增模型尝试。必须满足：

1. `INDEPENDENT_AUDIT_PASS.json`：严格对应预注册三题，请求回执编号连续，token／时间总量精确对应，缓存／重试／未计价请求为零，控制步／轨迹长度正确，原生和适配判分器的最终成功判断一致。
2. `SERVO_TARGET_AUDIT_PASS.json`：独立重算的目标 FK 在每个测试控制命令中满足位移、旋转、关节和模型请求轴向约束，不推进原始轨迹。
3. 每个测试回合均有 `VIDEO_QA_PASS.json`：CPU／软件渲染、单线程、抽样帧可解码，不新增模型请求或改判分。
4. 人工查看录像和控制轨迹：机械臂与夹爪按声明的操作切换执行，没有瞬移、直接摆放物体或隐藏的强制成功分支。

控制时钟必须满足：物理步数为 **25 × (control_steps + 10)**，轨迹间隔为 **0.05 s**。正式启动前的保护会核验这些审核标记及当前源码清单。审核与保存的成绩不一致时，应停止并保留现场，不得覆盖成绩使审核通过。

`--overview` 生成明确标记的短延时录像，最多十二个抽样帧。不加该参数，则以 10 fps 回放全部保存状态。渲染不增加 API 请求、不修改成功结果。Baseline 2 的推理、物理和录像均不分配 MI325X 显存。

## 9. 正式启动前的预算与时间决策

交接时官方列出的指定 Jev 系列价格为 **每百万输入 token $0.042，输出 token 免费**。设置费用上限前，核验当前账号／价格。费用由回执总量估算，不代表已查询账号余额。[TypeSafe 模型／价格](https://docs.typesafe.ai/models)。

三道完整测试结束后，逐题报告实际耗时、HTTP 请求数、输入／输出 token、终止原因和估算费用。估算方法：

```text
formal mean-cost extrapolation = mean complete pilot input-token cost × 4000
action-cap planning estimate = max(pilot_cost / max(1, control_steps)) × sum(remaining family action caps)
planning budget with reserve = max(mean-cost extrapolation, action-cap estimate) × 1.25
serial time extrapolation     = mean complete pilot wall time × 4000
```

这三题 **没有覆盖 Object 或 Long 任务**，也未覆盖更长指令或全部失败模式。样本只能提供规划范围，不能保证整个 benchmark 的精确费用／时间。正式启动后，应根据完整正式回合更新估计；不得放大短的部分测试，或排除耗时较长的有效失败。

若只用旧的单个完整回合外推，4000 回合约为 **$91.73**，再加 25% 预留约 **$114.66**；若其 273.33 秒耗时具有代表性，则约需 **12.65 天**。该单样本不足以确认这两个总量，但足以说明不能承诺初始约 **$50** 余额覆盖 4000 回合。投入正式费用前，必须完成新三题测试并核验真实余额。不得为了压到 $50 以内，默默缩短回合、删任务、减少调用或修改提示词。

驱动程序要求明确的最高花费，且必须在核验的本次资金分配范围内。每次 HTTP 前按 65,536 输入 token 的最大上下文请求预留费用；收到响应后，完整请求日志和全局费用账本持久化。计入 **本运行目录全部付费调用**，包括三题、正式回合、被隔离的代码／网络故障及其已知回执，不能只累计有效正式成绩。

`api_cost_ledger.jsonl` 和 `API_COST_STATE.json` 在排他锁中一并更新，避免监督读取到一半写入的计费检查点。未计价请求、未关闭的在途请求、账本／检查点不一致均阻止后续付费。代码不存在预算估算越过开关；不足则停止并给负责人报告，不靠重跑、自动充值或修改测评范围凑出完整成绩。

三题均有效完整，并完成独立判分／请求／控制目标审核、CPU 录像验收及人工轨迹检查后，负责人确认测试阶段没有未解决代码漏洞，再记录正式准入：

```bash
"$EVALPY" "$PKG2/tools/approve_formal.py" --run-root "$RUN2" --reviewer '接收负责人姓名' \
  --confirm-video-and-control-review --confirm-no-unresolved-code-bugs
```

此步骤不发 API 请求。它核验当前冻结版本及实际余额分配，再按三题完整数据计算时间／资金需求。任何一项不足都不生成 `FORMAL_READY.json`；先向负责人反馈实际缺口。不能承诺当前约 $50 能跑完前两类扰动。发现代码 bug 时，保留现场，在明确的新版本中修复并重新执行相应验收；有效模型失败不属于为了成功率而继续修复的理由。

## 10. 验收后的正式启动与持续运行

以下示例 **仅在三题验收通过、余额已核验，并取得足够且获负责人认可的正式费用上限后** 执行：

```bash
# Total campaign allocation, INCLUDING pilot and fault receipts.
# Read the previously verified amount; do not invent an available balance.
export FORMAL_BUDGET_USD="$ALLOCATION_USD"
source "$PKG2/tools/threads.sh"
export CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
export TYPESAFE_API_KEY_FILE="$BASE/private/typesafe.key"
export TYPESAFE_PROXY='http://127.0.0.1:17890'
"$EVALPY" -u "$PKG2/tools/b2_campaign.py" --run-root "$RUN2" --mode formal \
  --max-spend-usd "$FORMAL_BUDGET_USD" > "$RUN2/formal_driver.log" 2>&1
```

使用持久 tmux shell，恢复变量并在其中导出线程限制。正式阶段从新成绩开始，诊断三题单独保留；交错执行 position／task 及四个任务族，每个有效完整回合结束后持久写入成绩记录。正式命令的费用上限针对本次运行目录三题＋正式＋故障回执的累计总花费；经审查恢复时仍填写同一总上限，不能清零账本或只填剩余差额。不得对同一目录启动两个驱动程序。

数值／接口／HTTP／缺失结果／源码变化／范围越界／回执／超时故障都会触发即时保护。已有未完成输出或 `formal/UNRESOLVED_FAULT.json` 会阻止自动补跑。没有自动 HTTP 重试，也没有自动新建测评批次。正常有效失败保留在分母中，不会仅因任务失败而停止队列。

正式活动期间，使用独立监督至少每三小时检查一次。检查本次新 `LIVE_MONITOR.json`、`API_COST_STATE.json`、`BUDGET_TIME_FORECAST.json`、`FORMAL_SUMMARY.json`、`active_worker.json`、worker 身份／日志更新、故障／预算标记、Baseline 1 当前监督结果、可用内存和 `df`／`du`。发生新故障时，报告任务／初态、时间、已知原因／证据、自有队列是否停止，以及现场路径。对保存的活动 worker PID 发信号前，必须与 `/proc` 启动时间核对。不得停止无关进程，或为修复 Baseline 2 重启 Baseline 1。

隧道中断或余额不足时，保留尝试、停止并等待外部状态恢复／负责人决策。不得将网络中断写成有效计分记录中的 `success=false`。不得删除日志，把 HTTP 错误算作模型失败，或修改冻结协议后继续沿用旧验收。源码修改应建立新版本并完成相应验收；源码清单用于证明版本，不能通过中途重新计算哈希来掩盖问题。

共用服务器时，先观察 Baseline 1 单独运行，再观察其在三题 CPU 测试期间的延迟／主机内存／磁盘占用。每个 baseline 一个 worker，并限制线程，可以使用同一服务器／单卡安排。**尚未在新服务器实测相互干扰。** Baseline 1 的模型服务必须持续在线，以支持已配置的健康检查，包括 Baseline 2 仍引用该服务期间。

## 11. 保存数据、录像与最终验收

每回合保留场景 XML、初始／最终状态、实际轨迹、原始请求／响应回执、控制轨迹和结果。这些是普通日志／状态数组，不是模型检查点。但 4000 回合的完整 JSON 请求／响应仍可能占用可观磁盘。应测量三道完整测试的目录大小，并为最长任务族和故障历史预留空间。尽可能把模型／环境放在数据盘而不是小系统分区；200 GB 本地空闲数据空间只是保守规划预留量，不是实测保证。

冻结的录像选择规则分八组，即两类扰动 × 四个任务族；每组按照成绩记录顺序，选最早至多三个有效成功和三个有效失败，最多 48 个录像。不得为获取录像或成功而重跑回合。有部分或全部正式成绩后，可以离线执行：

```bash
"$EVALPY" "$PKG2/tools/render_selected_b2.py" --run-root "$RUN2"
```

快速查看时可加 `--overview`，输出和选择记录会明确标记抽样延时录像。CPU 渲染仍为单线程串行，不使用 GPU。无论生成多少录像，都要保留原始实际状态轨迹。

正式完成必须满足：

1. 当前版本匹配的离线／请求链路／三题测试／独立判分／控制目标／录像验收证明。
2. `formal/episodes.jsonl` 中有 **4000 个唯一有效** `(task_index, init_index)`，完整覆盖 0–79 × 0–49。
3. 没有未解决的基础设施故障回合，也没有使用缺少计价信息的请求来声称预算合规。
4. 存在 `COMPLETE_TWO_PERTURBATIONS.json` 和根目录 `COMPLETE`；不能仅凭进程停止或时间已过判断完成。

交付总体、各扰动（每类 2000 回合）、各基础任务族的成功数／成功率，完整 token／费用／耗时总量，配置清单／环境／模型／网络线路信息，隔离尝试记录，轨迹／控制审核及录像选择记录。有效失败全部保留。结果应标为 **TypeSafe Jev 1.13 配合我们适配的 RM75／LIBERO-Pro 策略与控制器**，不能标为供应商提供的机器人 benchmark 成绩，也不能自动视为与图像输入 VLA 完全同口径的分数。

两类扰动完成后，停止本批次并报告。不得自动增加其他三类扰动、更换机械臂／模型、训练、充值或重刷失败回合。

## 12. GitHub 版新增：实时资金／时间监督和自动结果报告

每条实际 API 响应后立刻累计全局 token 和费用；每个在跑 worker 至少每 15 秒刷新 `LIVE_MONITOR.json`，每个完整回合后更新成功率、完整实际耗时和剩余天数。正式阶段每次派发前重新计算剩余 4000 回合计划的费用／时间；超过负责人接受的额度或天数即停止派发。每条请求仍有即时费用保护，不能依赖三小时监督来拦截超支。

正常结束、保护停止或正常终止信号后自动生成 `reports/FINAL_SUMMARY.json`、中文 `reports/RESULT_REPORT.md`、`reports/BY_GROUP.csv` 和 `reports/BY_TASK.csv`。三题另写 `reports/PILOT_SUMMARY.json`／`reports/PILOT_REPORT.md`，不会进入正式分母。报告包含已知累计费用、声明资金剩余、未计价／在途请求、各扰动／任务族结果、完整耗时分组和部分结果标记。

`complete_verified=true` 要求 4000 个唯一有效回合、同版本完整标记、无未解决基础设施／计费问题。预算耗尽而停在部分回合时，只会生成部分结果报告，不能包装成完整指标。缺少回执时费用标为待核对，不冒充零费用。

强制关机／SIGKILL 无法执行最终汇总；恢复只读访问、核对现场后可离线补生成中止报告，不新增 API 调用：

```bash
source "$PKG2/tools/threads.sh"
"$EVALPY" "$PKG2/tools/evaluation_report.py" --baseline 2 --mode formal --run-root "$RUN2" --lifecycle STOPPED
```

**启动顺序：先修复并通过离线测试 → 核验资金／隧道 → 固定三题付费 → 独立审核及人工录像／控制检查 → 资金／时间预测通过 → 人工准入 → 正式 4000 回合。** 本次上传不启动任何实际 API／正式测评，也不表示 baseline2 已跑通。不得使用 `python -O` 禁用验收断言。

## 13. 交接前整体复查修正

生成的离线入口已更名为 `baseline2_offline_queue.py`，避免遮蔽 Python 标准库 `queue`（会导致第三方线程池模块启动报错）。`original_runtime/queue.py` 保留原始历史字节，不能直接当作新入口。

新离线入口仅支持 `--mode offline`／`summary`；历史自动恢复入口已停用。所有付费三题／正式运行均走 `tools/b2_campaign.py` 的版本、验收和资金保护。此修正不改变模型输入、选项顺序、动作、物理时钟或判分规则。

如果已经用较旧交接版本生成运行目录，保留旧现场并新建运行目录，不在已冻结目录里覆盖源码／重算哈希。小的移植问题也先隔离异常，修复后重新完成相应验收；不把基础设施异常计成模型失败。
