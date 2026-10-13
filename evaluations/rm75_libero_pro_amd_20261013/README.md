# RM75／LIBERO-Pro 两扰动测评交接（AMD MI325X）

项目：JevBot: Decision Models Shaping the Future of Efficient Embodied Control。交接日期：2026-10-13。

此独立区域包含两个交接压缩包的展开源码、冻结任务／初态、官方场景资源、RM75 网格、测试和结果汇总代码。仓库原有训练代码、依赖及文档均不修改。运行输出、虚拟环境、模型权重和密钥放在仓库之外。

| 测评 | 模型／设备 | 范围 | 交接时状态 | 启动说明 |
|---|---|---|---|---|
| baseline1 | Maincode Matilda-Jev FP4；一张 MI325X | position＋task，4000 回合 | 原 NVIDIA 已跑通；AMD 源码／CPU 回归通过，目标卡验收尚待完成 | [中文完整交接](baseline1_amd_handoff/README.md) |
| baseline2 | TypeSafe jev-1.13.0；CPU 仿真＋远程 API | position＋task，4000 回合 | 固定三题完整验收未通过；先排查测试阶段 bug | [中文完整交接](baseline2_amd_handoff/README.md) |

默认一个 baseline 一个串行 worker，两个 baseline 共用一台服务器／一张卡。只有 baseline1 的模型服务用 GPU。每个模型／测评／监督／tmux shell 都加载 `tools/threads.sh`；并行运行的实际 CPU、内存、模型延迟和磁盘干扰仍需在目标服务器测量。

## 接收者执行顺序

1. 克隆仓库；核验各包 `PACKAGE_HASHES.json`。不要运行 `original_runtime/`，它是历史冻结版本。
2. baseline1 按中文文档准备 ROCm、下载并核验原 11 个公开 FP4 权重分片，依次完成后端、18 组模型请求、80 条件绑定、五个完整验收回合、独立判分／录像验收。只有 `AMD_ACCEPTANCE_PASS.json` 对应当前源码才启动新 AMD 正式 4000 回合。旧 840 回合（38 成功）单独留存，禁止拼入新结果。
3. baseline2 先零付费验证全部接口、控制和七场景请求链路；修复任何测试阶段 bug 后才进入真实调用。密钥从私密渠道放到包外 600 权限文件，核验真实余额及独占分配。第一条 API 实际响应也属于固定三题，不额外刷连接测试。
4. 固定 `(26,14)、(0,25)、(43,3)` 三题各一个完整有效回合；独立判分／回执／控制审核、CPU 录像及人工检查都通过，再做费用和时间预测。`0/3` 可以是有效模型失败，不为成功而重刷。
5. `approve_formal.py` 确认源码、人工控制审查、没有未解决代码 bug，且预测符合可用资金／时间后才写 `FORMAL_READY.json`。三题不会自动衔接正式。随后由接收负责人启动正式命令；不中途改协议或增加后三扰动。

## 自动保护与输出

- baseline1 每 30 秒更新统计；baseline2 每条请求更新计费、每 15 秒刷新监督、每个完整回合更新 ETA，并在下次派发前核算费用／时间。
- 两者结束或正常保护停止后自动写中文报告、JSON 总结、分扰动／任务族和逐条件 CSV；异常／部分结果不冒充完整 4000 回合。脚本及路径见各 README。
- baseline2 计费涵盖本批三题、正式和故障尝试；未计价、未关闭在途请求、账本不一致时停止。没有预算越过参数，也不自动充值。实际平台余额需要负责人核验，代码不会假装能实时查询钱包。
- 仅旧单完整回合均值就外推约 $91.73／4000，说明约 $50 不能被承诺足够。新三题测量及保留金额是必要准入；资金不足则交付缺口与部分结果，不能删任务或缩短回合凑费用。

## 源码检查范围

交付前的 CPU／零付费回归检查见 [VALIDATION_REPORT.json](VALIDATION_REPORT.json)。新报告／预算保护、80×50 唯一输入、原控制／IK、原协议单测均有检查。没有在当前工作区运行 MI325X 或新 MuJoCo 回合，也没有发真实 API 请求；不能用这些离线检查替代目标服务器验收。

```bash
source baseline2_amd_handoff/tools/threads.sh
python3.12 tests/test_reports_and_budget.py
# Requires the separately installed evaluation dependencies and CPU Torch:
python3.12 tests/test_migration.py
```

11 个大型 FP4 分片和 API key 不上传；小型读出层和分词器已包含。供应商原始 SDK／许可证和固定官方源码保留其原有声明；此区域代码是我们适配的 RM75 测评系统。两类扰动完成后停止并交付结果，不自动启动另外三类、训练或新模型。

## LIBERO-Pro 资源与交接前复查

本次两扰动所需的官方代码、场景、80 组任务／初态已完整内置，**无需额外下载 LIBERO-Pro 或训练示范数据**。依照两份中文 README 安装环境并运行验收即可；baseline1 大型权重另行下载，baseline2 密钥／真实余额／隧道另行准备。私有仓库需要接收者具备读取权限。

本次整体复查已修正 baseline2 离线脚本与 Python 标准库 queue 的名称冲突，停用历史付费入口，保持两类范围、模型／控制／判分不变。详情见 [交接前复查记录](HANDOFF_READINESS_REVIEW_ZH.md)。代码检查不能保证零 bug，AMD 实测及闭源 API 完整三题验收仍是正式启动条件。
