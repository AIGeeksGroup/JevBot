# 分组主实验表（模板）

RM75 实测与公开 Panda 文献参考值分组，不跨组排名。各方法保留自己的输入、策略和预算，属于完整系统比较；三题 smoke 不填主表。

| group | method | robot | position_percent | task_percent | position_task_mean_percent |
| --- | --- | --- | --- | --- | --- |
| RM75 experiments (this work) | baseline1 / open FP4 policy | RM75 | — | — | — |
| RM75 experiments (this work) | baseline2 / TypeSafe jev-1.13.0 | RM75 | — | — | — |
| RM75 experiments (this work) | baseline3 / AutoTrust JEV-27B-VL | RM75 | — | — | — |
| RM75 experiments (this work) | baseline4 / Matilda Decision v1 + our adapter | RM75 | — | — | — |
| Published Panda reference; no cross-group ranking | OpenVLA | Panda | 0.0 | 0.0 | 0.0 |
| Published Panda reference; no cross-group ranking | Pi0 | Panda | 0.0 | 0.0 | 0.0 |
| Published Panda reference; no cross-group ranking | Pi0.5 | Panda | 20.75 | 0.75 | 10.75 |
| Published Panda reference; no cross-group ranking | Molmoact | Panda | 1.5 | 1.5 | 1.5 |
| Published Panda reference; no cross-group ranking | NORA | Panda | 0.0 | 0.0 | 0.0 |
| Published Panda reference; no cross-group ranking | x-VLA | Panda | 0.75 | 6.75 | 3.75 |

Panda 两扰动指标由固定官方 README 的四任务族 Pos/Task 八个格子等权平均得到，不能当作榜单五扰动 Total。baseline1/2/3 完整验收后再填自己的正式成绩。