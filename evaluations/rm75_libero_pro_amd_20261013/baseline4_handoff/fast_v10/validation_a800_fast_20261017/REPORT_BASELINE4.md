# baseline4 三题测试报告

有效完整回合：3/3；成功：0。正式回合：0/4000。

模型：Maincode/matilda-decision-v1，官方 BF16 原精度与非因果完整注意力。

完整回合实测耗时（秒）：[50.63220888748765, 49.90862433984876, 48.65470489859581]。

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
    50.63220888748765,
    49.90862433984876,
    48.65470489859581
  ],
  "mean_complete_episode_wall_seconds": 49.731846041977406,
  "naive_4000_episode_days": 2.302400279721176,
  "estimate_limitations": "Only three preregistered random cases (Object/Spatial), no Goal/Long coverage; early model finish is not representative of full-cap episodes. Do not promise an exact completion date.",
  "episodes": [
    {
      "task_index": 10,
      "init_index": 46,
      "success": false,
      "termination": "environment_action_limit",
      "wall_seconds": 50.63220888748765,
      "control_steps": 280,
      "at_action_cap": true,
      "logical_requests": 70,
      "forward_batches": 70,
      "question_count": 70,
      "input_tokens": 82415,
      "model_wall_seconds": 27.106963105499744
    },
    {
      "task_index": 59,
      "init_index": 32,
      "success": false,
      "termination": "environment_action_limit",
      "wall_seconds": 49.90862433984876,
      "control_steps": 280,
      "at_action_cap": true,
      "logical_requests": 70,
      "forward_batches": 70,
      "question_count": 70,
      "input_tokens": 82158,
      "model_wall_seconds": 27.258693911135197
    },
    {
      "task_index": 45,
      "init_index": 46,
      "success": false,
      "termination": "environment_action_limit",
      "wall_seconds": 48.65470489859581,
      "control_steps": 220,
      "at_action_cap": true,
      "logical_requests": 55,
      "forward_batches": 55,
      "question_count": 55,
      "input_tokens": 64927,
      "model_wall_seconds": 21.327835973352194
    }
  ]
}