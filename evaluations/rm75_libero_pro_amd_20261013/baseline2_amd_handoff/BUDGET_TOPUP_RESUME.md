# Baseline2：额度不足停测、补充额度与断点续测

2026-10-23。适用于原 position/task 4000 回合，也适用于独立 Object/Semantic 补测 4000 回合。每个运行目录独立核验余额、保留金与累计总上限；同一个钱包不能把同一笔资金重复分配给并行任务。AMD/NVIDIA 主机都在 CPU 上执行 baseline2，模型固定 `jev-1.13.0`。

此增量只改资金管理、调度恢复和日志命名。冻结的模型请求、观测、选项顺序、策略、控制器、动作预算、仿真与判分代码不变。原工具保留，新的付费入口为 `budget_control/campaign.py`；不要混用旧付费入口。它仍要求原 README 的离线接口、请求链路、三题独立审核、录像与人工正式准入，资金更新不能代替这些验收。

## 1. 明确的停止行为

以下情况直接输出独立一行 **`额度不够`**，保存 `INSUFFICIENT_CREDIT.json`，退出码 **78**，不再启动下一个请求/回合，也不自动充值或重启：

- 本目录已核验分配额或命令指定的累计总上限不足以预留下一次最大上下文请求。
- 根据当前完整回合更新的保守资金预测超过可用分配额/命令总上限；此时可能仍有少量余额，但不足以承担剩余计划。
- 供应商明确返回付款/余额不足，例如 HTTP 402，或 429 响应中明确的 `insufficient_quota` / `insufficient_balance` 等错误码。

普通 403、普通 429 限流、网络断开、数值异常、接口故障、时间计划超限和未知收费回执分别保留原故障拦截，不能一律归因于额度不足。已完成的模型失败仍保留为有效失败。

资金管理没有实时钱包查询接口。负责人仍须在 TypeSafe 控制台核验真实余额、当前价格和独占分配额；程序持续统计全部调用回执，包括三题、正式回合、被隔离尝试。日志或 `LIVE_MONITOR.json` 可以交给原有监督检查；本更新没有创建新的通知服务。

## 2. 更新及零付费检查

不要停止其他 baseline。先确认本 baseline2 队列已结束/停止且没有活动 worker，再更新代码；保留本地修改，不 reset/clean。原冻结运行目录、冻结工具和已有成绩保持原位。此补丁没有修改原 `tools/*.py`，已有冻结工具的哈希应继续通过；若检查报源码漂移，先诊断，不能重新计算哈希掩盖。

```bash
cd /实际/MatildaJevBot
git pull --ff-only
export REPO_ROOT="$PWD"
export PKG2="$REPO_ROOT/evaluations/rm75_libero_pro_amd_20261013/baseline2_amd_handoff"
export BUDGETCTL="$PKG2/budget_control"
export RUN2="/实际/baseline2/本次运行目录"
export EVALPY="/实际/本baseline的CPU环境/bin/python"
source "$PKG2/tools/threads.sh"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MAX_JOBS=1 LP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 RAYON_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=softpipe
"$EVALPY" "$PKG2/tools/verify_package.py"
"$EVALPY" "$BUDGETCTL/test_budget_resume.py"
"$EVALPY" "$BUDGETCTL/manage.py" attach --run-root "$RUN2"
"$EVALPY" "$BUDGETCTL/manage.py" status --run-root "$RUN2"
```

`attach` 只核验旧冻结源码/官方资源并绑定新增资金管理版本，不启动测评、不改旧冻结清单、不生成验收 PASS。测试中的队列/回执是离线假数据，不能当作 AMD 实际冒烟。目标 Linux 文件锁和完整测评仍需在本机确认；测试中的硬链接检查也必须通过。收据流使用唯一文件名，并以硬链接保留 `requests.jsonl` 供原审核读取，不重复付费、不改变 API 内容。

首次新建目录仍先按原 README 的 `configure_budget.py` 记录实际余额与本目录总额度。上述 `status` 需要已有资金文件；`attach` 可在资金配置前运行。每次新终端/tmux 重新设置以上变量、线程及密钥文件/隧道。

## 3. 从现在开始使用的新付费入口

先完成原 README 的零付费检查与资金配置。第一次启动固定三题时：

```bash
export TYPESAFE_API_KEY_FILE="/实际/受限目录/typesafe.key"
export TYPESAFE_PROXY='http://127.0.0.1:17890'
export PILOT_LIMIT_USD='0.20'
"$EVALPY" -u "$BUDGETCTL/campaign.py" --run-root "$RUN2" --mode pilot \
  --max-spend-usd "$PILOT_LIMIT_USD"
```

三题累计费用不能超过已批准的三题上限。原独立判分、控制审核、CPU 录像及 `approve_formal.py` 流程照常执行。三题通过不自动启动正式回合。

完成全部正式准入后，首次启动正式阶段：

```bash
export TOTAL_LIMIT_USD='填写本目录已批准的累计总上限'
"$EVALPY" -u "$BUDGETCTL/campaign.py" --run-root "$RUN2" --mode formal \
  --max-spend-usd "$TOTAL_LIMIT_USD"
```

总上限覆盖本目录全部三题＋正式＋故障费用。已有有效成绩/尝试时，必须按第5节显式 `--resume`。正式阶段按原顺序跳过所有已完成的有效 `(task_index, init_index)`，包括失败；不缩短控制预算、不换题。若只为测试获批小额 allowance，仍不能进入正式测评。

Object/Semantic 补测将 `RUN2` 设为新补测目录；先完成其 `ADD_OBJECT_SEMANTIC.md` 的前置4000成绩核验和新80条件/三题验收，再使用相同资金入口。新入口保留两阶段源码/成绩绑定检查，结束后自动输出补测完成证明、原汇总及16格表格汇总。无需同时启动 `supplement_object_semantic/run.py`。

## 4. 出现“额度不够”后补充额度

等原队列真正退出，不对活动队列直接更改资金文件。先看 `INSUFFICIENT_CREDIT.json`、最后结果、原始回执和 `API_COST_STATE.json`，再在供应商控制台补充额度，核验补充后的**当前余额**。

如果旧版本已因资金停止、尚无 `INSUFFICIENT_CREDIT.json`，先显式识别原保存的资金停止现场：

```bash
"$EVALPY" "$BUDGETCTL/manage.py" adopt-legacy-stop --run-root "$RUN2" --mode formal
```

三题阶段改为 `--mode pilot`。它只接受已有明确资金不足证据，不能转换数值/接口/时间/未知收费故障。

如果有未计价请求或未关闭的在途请求，先按第6节核验。已知回执正常后，登记资金修订：

```bash
export CURRENT_BALANCE_USD='填写控制台补充后的实际当前余额'
export TOTAL_LIMIT_USD='填写负责人新批准的本目录累计总上限'
export RESERVE_USD='填写保留金额'
"$EVALPY" "$BUDGETCTL/manage.py" topup --run-root "$RUN2" \
  --verified-current-balance-usd "$CURRENT_BALANCE_USD" \
  --total-ceiling-usd "$TOTAL_LIMIT_USD" --reserve-usd "$RESERVE_USD" \
  --balance-source '填写控制台核验时间及凭据位置，不含密钥' \
  --reviewer '填写资金审核人' --confirm-exclusive-allocation
"$EVALPY" "$BUDGETCTL/manage.py" recover --run-root "$RUN2"
"$EVALPY" "$BUDGETCTL/manage.py" status --run-root "$RUN2"
```

**`TOTAL_LIMIT_USD` 填累计总上限，不填充值金额、不填剩余差额。** 若本目录已花40美元，补充后钱包当前100美元、保留5美元，则累计上限最多为 `40 + 100 - 5 = 135` 美元；实际仍须负责人明确批准。不能把100美元再当成新增充值额重复加一次。

`topup` 保留旧资金文件、旧资金审核和资金修订记录于 `budget_history/funding/`；`api_cost_ledger.jsonl`、`API_COST_STATE.json` 与已有成绩不会清零或改写。为兼容原计费模块，新政策中的 effective opening balance 采用“历史已知消费＋本次真实当前余额”，历史真实起始记录保留在修订档案。

原 `FORMAL_READY.json` 若已有效，只续签其资金文件哈希并记录审核人；技术验收字段和原审核人不变。没有技术准入时不会创造 PASS；恢复派发前会重新计算当前资金/时间预测。只充值、未重新批准更高总上限，不能突破原限额；本目录总限额不得超过已知消费＋当前真实余额－保留金。

`recover` 只处理有证据的未计分资金停止。回合尚未开始时，从下一个未完成回合继续；额度在回合中途耗尽时，把该回合的无效尝试、收据和日志移入 `budget_history/stops/` 后，在原任务/初态重新开始这一个未完成回合，费用仍累计。**这是回合级断点恢复，不是恢复模型/仿真的回合内部状态。** 已完成的有效失败不会重刷；无关故障不会被清除。

## 5. 显式断点续测

资金核验、回执核验和资金停止恢复全部完成后，手动启动：

```bash
"$EVALPY" -u "$BUDGETCTL/campaign.py" --run-root "$RUN2" --mode formal \
  --resume --max-spend-usd "$TOTAL_LIMIT_USD" >> "$RUN2/formal_budget_resume.log" 2>&1
```

普通安全停止且无未解决故障时，也用此入口并继续原累计总上限。不要删 `episodes.jsonl`、费用账本、失败回合或冻结文件，不要新建空目录规避总支出。三题被资金打断时用 `--mode pilot --resume`，并传原或重新批准的**累计三题上限**；增加三题限额须在 `topup` 中显式加 `--pilot-ceiling-usd`，正式上限不会自动放宽三题限制。

所有真实启动保存在 `budget_history/ALL_ATTEMPTS.jsonl`；三题独立审核所读 `PILOT_ATTEMPTS.jsonl` 只列最后三题各一个有效完整回合，旧版尝试清单另行保留。无效资金尝试及其费用继续留档；有效0分仍是有效0分。

每回合更新原 `LIVE_MONITOR.json`、费用与时间预测、有效成功率和剩余耗时。原 position/task 完成标记是 `COMPLETE_TWO_PERTURBATIONS.json`；补测为 `COMPLETE_OBJECT_SEMANTIC.json`。资金核验/修订/恢复本身不调用 API，只有上面的显式测评命令会派发付费 worker。

## 6. 供应商额度拒绝但收费回执未知

HTTP 402/明确额度错误也输出“额度不够”，但不能凭此假定本次调用免费。负责人应从供应商控制台或支持回执确认该**确切请求**的模型、实际输入/输出 token 和收费；没有证据时保持停止。

只有单个明确额度拒绝且其余账本一致时，才可使用下述手工核验路径。文件放包外，不含 API key。模板的文字占位必须换成已核验值，token 必须为整数；不允许猜测为0：

```json
{
  "model": "jev-1.13.0",
  "request_key": "复制对应api_cost_ledger.jsonl请求的request_key",
  "raw_response_sha256": "复制对应requests.jsonl响应的raw_response_sha256",
  "provider_confirmed": true,
  "evidence_source": "供应商核验回执/控制台记录位置及时间",
  "input_tokens": "填写供应商确认的整数",
  "output_tokens": "填写供应商确认的整数",
  "charged_usd": "填写供应商确认的收费"
}
```

```bash
export PROVIDER_EVIDENCE_JSON="/实际/受限目录/已核验的收费证据.json"
"$EVALPY" "$BUDGETCTL/manage.py" reconcile --run-root "$RUN2" \
  --provider-evidence-json "$PROVIDER_EVIDENCE_JSON" --reviewer '填写核验人'
```

它追加对账记录，保留原未知回执，不删旧记录；确认后的费用计入累计总费用。收费与原固定价格不一致、多条未知回执、缺失关闭结果或未知在途请求仍拒绝恢复，应先完整人工对账，不自动重发可能已计费的请求。对账通过后再执行第4节 `topup`、`recover` 和第5节 `--resume`。

## 7. 操作中断与验收范围

若资金登记过程中断电，存在 `FUNDING_CHANGE_PENDING.json`，原始费用文件未发生变化、冻结版本一致时，可离线完成已暂存的同一修订，不能另起一份覆盖：

```bash
"$EVALPY" "$BUDGETCTL/manage.py" finish-funding --run-root "$RUN2"
```

若无效回合归档过程中意外中断，保留 `budget_history/stops/` 与原输出，由负责人按保存哈希核对，不删除现场后强行开跑。源码、判分或物理设置改变时应另建测评版本，资金修订不能用来混合不同策略成绩。

本次本地验收：新增30项离线回归＋原16项资金/预测回归通过，含真实本地文件硬链接、费用累计、补充额度、未知回执拦截、资金事务恢复、断点跳过有效失败和错误分类。驱动中的 worker/HTTP 是假数据，Linux文件锁由测试替身隔离；未进行新的真实 API/AMD 场景测试，消费0美元。交接者须在目标 Linux 先运行上述零付费检查，按原三题验收及正式准入操作，不据本地通过承诺目标机器无 bug。
