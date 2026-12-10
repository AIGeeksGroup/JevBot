# robot_use：观察 → 原子动作 → 执行

新增目录。`jev_train.py`、`data_prep/`、`rl/`、`evaluations/` 未改。尚未提交。

参考 Jiaming Tang 等人工作中的机器人使用协议，接到现有决策模型上。模型每轮只回答一道 33 选 1：平移 ±2/5/10 cm，转动 ±0.15/0.40 rad，夹爪 ±8 cm，或保持不动。每个选项只改一个量。控制器在模型外把这个变化量走到静止，或在被挡住时停下，然后把新的图像和测到的位姿交回来。任务成功只由环境判定，不写进 `state`。推理文本这一版不放进输入，模型仍只回复选项码。

本地运动学植物用来锁这条约定，不是 LIBERO 仿真。

## 文件

| 文件 | 作用 |
|---|---|
| `protocol.py` | 33 个选项、测量值 state、给 `system_one` 的请求 |
| `execute.py` | 执行到静止、被挡住或步数用尽 |
| `plant.py` | 植物接口和运动学参考实现 |
| `loop.py` | 一轮和整集 |
| `test_robot_use.py` | 契约测试 |

## 逻辑

1. `model_request` 组出 `state` 和唯一一道 `action` 选择题。`state` 里是任务、当前末端位姿、夹爪开度、最近 3 条变化量。
2. 现有 `system_one` 照旧打分。`choice_from_answer` 取出选项；未知选项不推动植物。
3. `execute` 按变化量步进。到位且静止为 `reached`，走不动为 `blocked`。
4. `run_episode` 的 `success()` 只在环境侧调用，整集奖励为 0 或 1。

选项顺序锁在 `test_robot_use.py` 的 `EXPECTED_KEYS`。字母码跟着这个顺序走。

## 本地检查

```bash
python -m robot_use
```

不需要 GPU、LIBERO 或权重。当前 18/18 通过。

## 接下来（或许）

1. 为 LIBERO 写一个 `Plant`：`measure` / `command` / `at_rest` / `current_images`。单步限幅用环境自己的，不要沿用运动学植物里的 2 cm。
2. 先用固定选项打通 1 个任务，再接 Matilda-Decision-v1。试点建议 20 集，不写入现有主表，不启动 4000 回合。
3. 图像要转成现有服务要求的格式。本目录不起服务，也不编码 PNG。
4. 模型成功率离开 0 之后，再考虑整集 0/1 的 GRPO。短推理放进 `state` 会改输出契约，需要另确认。RLBench-18 等 LIBERO 这条闭环跑通再接。
