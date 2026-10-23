# Object／Semantic补测公共说明

2026-10-23增量。先按各baseline原README完成position/task的4000回合，再用本目录补object/semantic的4000回合。依赖、模型、提示词、观测、控制器、物理、预算和单worker保持各自原设置；不修改旧目录，不重跑旧有效失败，不自动启动Environment或其他baseline。

四任务族为Goal、Spatial、10/Long、Object，每族10任务。每个任务族×每种扰动10×50＝500回合。主表列为每族Obj/Pos/Sem/Task，共16格、8000回合/模型。补测局部task_index0–39为object，40–79为semantic（官方后缀lan）；它们与旧阶段同号回合不同，不能直接合并JSONL后按局部编号去重。

## 已附输入与验证边界

固定官方数据集zhouxueyang/LIBERO-Pro@c86fc3b8293185a6f373677018ff3e37f8391602，160个BDDL/原初态文件＋80个NumPy转换文件，合计约3.38MB。保留前50行原顺序、dtype和数值；不随机生成场景，不重复初态。ASSETS.json记录Git blob SHA1、SHA256与来源。每条件50初态有限且唯一。无需下载训练demo、完整新数据集或模型权重。

数据来自[官方数据集](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro)，按原CC-BY-4.0许可使用，引用LIBERO/LIBERO-Pro论文及数据来源。代码使用原评测适配器，继承原项目许可声明。

本增量做本地输入、迁移、策略保留及汇总回归；不声称后两类已经在AMD完成真实验收。历史NVIDIA烟测、旧840回合、下载完成都不代表当前AMD正式完成。新增80场景必须在目标机检查，再做本baseline原数量的完整诊断和独立审核；0成功也可为有效技术验收，不得为分数重刷。

## 准备与运行

从四个baseline各自的ADD_OBJECT_SEMANTIC.md操作，复用原CPU/模型环境。所有新终端和tmux先source本目录threads.sh。CPU进程隐藏CUDA/HIP/ROCR；GPU模型服务使用独立终端及原模型环境。不要同时在小显存卡装入四个模型。

prepare.py核验原4000唯一有效回合及冻结/完成证明，建立独立新目录，仅复制冻结代码与静态配置，不复制旧成绩或PASS。修改限定为范围、输入、元数据和报告名称；原策略/控制模块保留，另存两阶段关联摘要。operator_package是新目录专用操作脚本，不是重装环境。

各baseline完成自己的新增接口、原生烟测、三/五题及独立审核后，手工调用run.py，它保留原正式引擎的准入和故障保护。baseline2必须再核验前两类消费后的实际余额，预算仅分配新增阶段，旧账本保留。

## 汇总与恢复

结束自动生成NEW_RUN/reports/four_perturbations/MAIN_TABLE.json、MAIN_TABLE.csv、MAIN_TABLE_ZH.md、MAIN_TABLE_ROW.tex。四任务族按Goal/Spatial/10/Object排序，每族Obj/Pos/Sem/Task。成功率0–1；16格各500回合齐全、两阶段完成证据有效才输出Avg.＝总成功数/8000。缺测显示—，不是0；不使用前两类均值或含Environment的官方Total。公开Panda与RM75实测仍分组，不跨机器人排名。

table.py --root NEW_RUN只读重建汇总；加--require-complete则缺失/漂移即失败，不产生模型请求。原reports持续显示进度、完整回合wall及ETA。后两类难度/请求量不同，应以其自己的完整回合估时，满上限与提前终止分别看；不把诊断回合混入正式均值。baseline2同时核对累计API费用、未知回执和资金预测。

正常回合边界停止且无故障时，用run.py --resume显式继续；baseline3/4保留--wall-budget-hours。数值/HTTP/接口/绑定/进程/漂移/超时故障保留现场并停止，不自动重试或计作模型失败。沿用原baseline恢复流程；baseline3的recovery.py仍可审核/隔离。不要删日志、手改PASS、清空账本或重刷有效失败。若改变策略/控制设置，需新版本和可比性审核，不能直接拼接。
