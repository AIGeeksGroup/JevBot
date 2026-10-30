#!/usr/bin/env python3
"""Upload the audited mc2 H8 diagnostic to Weights & Biases."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wandb_credentials import configure_wandb


ENTITY = "zhy1780-university-of-electronic-science-and-technology-"
PROJECT = "jevbot-training"
RUN_ID = "bptt-h8-diag-20261030-74eea2e"
REMOTE_RUN = Path("/shared/yue/jevbot-bptt-h8-diagnostic-20261029/runs/h8-sampling-pilot01")


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-key-file", default=None,
                        help="New W&B key file; otherwise JEVBOT_WANDB_KEY_FILE or key/wandb2.txt")
    args = parser.parse_args(argv)
    configure_wandb(args.api_key_file)
    import wandb

    summary = read(REMOTE_RUN / "final_report/summary.json")
    run = wandb.init(
        entity=ENTITY,
        project=PROJECT,
        id=RUN_ID,
        resume="allow",
        name="JevBot H8 + BC clone diagnostic (2026-10-30)",
        group="bptt-h8-diagnostic",
        job_type="evaluation",
        tags=["JevBot", "BPTT", "H8", "BC", "LIBERO", "mc2"],
        config={
            "git_commit": "74eea2e01e6362258acff9ebc9879b041dfbcd84",
            "task": "put_the_bowl_on_the_stove",
            "scope": summary["scope"],
            "policy_input": "13d_world_state+previous_action_7d",
            "calibration_inits": "0-9",
            "dynamics_inits": "10-29",
            "development_inits": "30-39",
            "sealed_inits": "40-49",
            "horizon": 8,
            "world_model_gate_eef_mm": 30.0,
            "world_model_gate_object_mm": 50.0,
        },
    )

    bc = summary["bc_offline"]
    closed = summary["bc_closed_loop"]
    bc_rows = []
    variants = [
        ("100ep_h256_state_only", bc["original_100_epoch_no_history_val_episode_equal"],
         closed["original_100_epoch_no_history"]),
        ("1000ep_h256_state_only", bc["converged_h256_no_history"]["val"],
         closed["converged_h256_no_history"]),
        ("1000ep_h512_state_only", bc["converged_h512_no_history"]["val"],
         closed["converged_h512_no_history"]),
        ("1000ep_h512_previous_action", bc["converged_h512_previous_action"]["val"],
         closed["converged_h512_previous_action"]),
    ]
    for name, metrics, result in variants:
        bc_rows.append([name, metrics["axis_choice_accuracy"], metrics["axis_bin_mae"],
                        metrics["axis_action_mae"], metrics["gripper_accuracy"],
                        metrics["joint_action_accuracy"], result["successes"],
                        result["episodes"], result["successes"] / result["episodes"],
                        result.get("mean_steps")])
    bc_table = wandb.Table(
        columns=["variant", "val_axis_choice_accuracy", "val_axis_bin_mae",
                 "val_axis_action_mae", "val_gripper_accuracy", "val_joint_accuracy",
                 "closed_loop_successes", "closed_loop_episodes", "closed_loop_success_rate",
                 "closed_loop_mean_steps"],
        data=bc_rows,
    )

    wm_rows = []
    for sampling, metrics in summary["world_model_h8"].items():
        for aggregate in ("window_weighted", "episode_equal_rms", "mean_of_episode_rms",
                          "success_episode_equal_rms", "failure_episode_equal_rms",
                          "contact_episode_equal_rms", "moving_episode_equal_rms"):
            row = metrics[aggregate]
            wm_rows.append([sampling, aggregate, row["eef_mm"], row["obj_mm"]])
    wm_table = wandb.Table(columns=["sampling", "aggregate", "eef_mm", "object_mm"],
                           data=wm_rows)

    head_smoke = read(REMOTE_RUN / "bc_clone_diag/closed_loop_prev_action_h512.json")
    head_expand = read(REMOTE_RUN / "bc_clone_diag/closed_loop_prev_action_h512_expand_32_39.json")
    teacher_smoke = read(REMOTE_RUN / "dev_eval/vlm_smoke_30_31/eval_results.json")
    teacher_expand = read(REMOTE_RUN / "bc_clone_diag/vlm_expand_32_39/eval_results.json")
    head_details = {row["init_idx"]: row for row in head_smoke["details"] + head_expand["details"]}
    teacher_details = {
        row["init_idx"]: row
        for report in (teacher_smoke, teacher_expand)
        for task in report["tasks"]
        for row in task["episodes_detail"]
    }
    teacher_video_roots = {
        30: REMOTE_RUN / "dev_eval/vlm_smoke_30_31",
        31: REMOTE_RUN / "dev_eval/vlm_smoke_30_31",
        **{idx: REMOTE_RUN / "bc_clone_diag/vlm_expand_32_39" for idx in range(32, 40)},
    }
    episode_rows = []
    for idx in range(30, 40):
        h = head_details[idx]
        t = teacher_details[idx]
        head_video = wandb.Video(h["video"], fps=30, format="mp4")
        teacher_video = wandb.Video(str(teacher_video_roots[idx] / t["video"]), fps=30, format="mp4")
        episode_rows.append([idx, h["success"], h["steps"], t["success"], t["steps"],
                             head_video, teacher_video])
    episode_table = wandb.Table(
        columns=["init_idx", "history_bc_success", "history_bc_steps", "teacher_success",
                 "teacher_steps", "history_bc_video", "teacher_video"], data=episode_rows)

    run.log({"bc_variants": bc_table, "world_model_h8": wm_table,
             "development_episodes": episode_table})
    wm_episode = summary["world_model_h8"]["episode"]
    run.summary.update({
        "bc/history_success_rate": closed["converged_h512_previous_action"]["success_rate"],
        "bc/history_mean_steps": closed["converged_h512_previous_action"]["mean_steps"],
        "bc/teacher_success_rate": closed["visual_teacher"]["success_rate"],
        "bc/teacher_mean_steps": closed["visual_teacher"]["mean_steps"],
        "bc/history_val_action_mae": bc["converged_h512_previous_action"]["val"]["axis_action_mae"],
        "wm/episode_h8_eef_rms_mm": wm_episode["episode_equal_rms"]["eef_mm"],
        "wm/episode_h8_object_rms_mm": wm_episode["episode_equal_rms"]["obj_mm"],
        "wm/episode_h8_failure_eef_rms_mm": wm_episode["failure_episode_equal_rms"]["eef_mm"],
        "wm/episode_h8_failure_object_rms_mm": wm_episode["failure_episode_equal_rms"]["obj_mm"],
        "gate/world_model_pass": int(summary["gate"]["pass"]),
        "gate/bptt_started": 0,
    })

    artifact = wandb.Artifact(
        "jevbot-bptt-h8-diagnostic-20261030",
        type="evaluation",
        description="Audited H8 sampling, BC clone, videos, and go/no-go evidence from mc2.",
        metadata={"git_commit": "74eea2e01e6362258acff9ebc9879b041dfbcd84",
                  "world_model_gate_pass": False, "bptt_started": False},
    )
    artifact.add_file(str(REMOTE_RUN / "final_report/README.md"), name="README.md")
    artifact.add_file(str(REMOTE_RUN / "final_report/summary.json"), name="summary.json")
    artifact.add_file(str(REMOTE_RUN / "DIAGNOSTIC_FINAL_COMPLETE.json"),
                      name="DIAGNOSTIC_FINAL_COMPLETE.json")
    for path in sorted(REMOTE_RUN.rglob("*.json")):
        if "final_report" in path.parts or path.name == "DIAGNOSTIC_FINAL_COMPLETE.json":
            continue
        artifact.add_file(str(path), name=str(Path("raw") / path.relative_to(REMOTE_RUN)))
    artifact.add_dir(str(REMOTE_RUN / "bc_clone_diag/videos/head_prev_action_h512"),
                     name="videos/history_bc")
    artifact.add_dir(str(REMOTE_RUN / "dev_eval/vlm_smoke_30_31/videos"),
                     name="videos/teacher_30_31")
    artifact.add_dir(str(REMOTE_RUN / "bc_clone_diag/vlm_expand_32_39/videos"),
                     name="videos/teacher_32_39")
    run.log_artifact(artifact)
    url = run.url
    run.finish()
    print("WANDB_RUN_URL", url)


if __name__ == "__main__":
    main()
