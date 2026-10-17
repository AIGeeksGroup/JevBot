# baseline4 三题测试报告

有效完整回合：3/3；成功：0。正式回合：0/4000。

模型：Maincode/matilda-decision-v1，官方 BF16 原精度与非因果完整注意力。

完整回合实测耗时（秒）：[884.0859610661864, 889.3582902736962, 810.0554065667093]。

三题不覆盖所有任务族。未完成真实 GPU 回合时不输出预计测评天数。

{
  "status": "PILOT_AUDIT_ACCEPTED",
  "valid_complete_episodes": 3,
  "successes": 0,
  "attempts": 3,
  "planned_pilot_episodes": 3,
  "formal_completed": 0,
  "formal_planned": 4000,
  "external_api_cost_usd": 0.0,
  "timing_basis": "Complete real GPU + simulation episodes only; excludes install/download/model load and offline tests",
  "full_episode_wall_seconds": [
    884.0859610661864,
    889.3582902736962,
    810.0554065667093
  ],
  "mean_complete_episode_wall_seconds": 861.1665526355306,
  "naive_4000_episode_days": 39.86882188127456,
  "estimate_limitations": "Only three preregistered random cases (Object/Spatial), no Goal/Long coverage; early model finish is not representative of full-cap episodes. Do not promise an exact completion date.",
  "episodes": [
    {
      "task_index": 10,
      "init_index": 46,
      "success": false,
      "termination": "environment_action_limit",
      "wall_seconds": 884.0859610661864,
      "control_steps": 280,
      "at_action_cap": true,
      "logical_requests": 280,
      "forward_batches": 280,
      "question_count": 2240,
      "input_tokens": 1984976,
      "model_wall_seconds": 582.95346352458
    },
    {
      "task_index": 59,
      "init_index": 32,
      "success": false,
      "termination": "environment_action_limit",
      "wall_seconds": 889.3582902736962,
      "control_steps": 280,
      "at_action_cap": true,
      "logical_requests": 280,
      "forward_batches": 280,
      "question_count": 2240,
      "input_tokens": 1972512,
      "model_wall_seconds": 578.1318253912032
    },
    {
      "task_index": 45,
      "init_index": 46,
      "success": false,
      "termination": "environment_action_limit",
      "wall_seconds": 810.0554065667093,
      "control_steps": 220,
      "at_action_cap": true,
      "logical_requests": 220,
      "forward_batches": 220,
      "question_count": 1760,
      "input_tokens": 1567136,
      "model_wall_seconds": 460.8957513384521
    }
  ]
}