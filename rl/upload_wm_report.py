#!/usr/bin/env python3
"""Publish a completed, case-equal WM evaluation; never start training."""
import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wandb_credentials import configure_wandb


def report_summary(report):
    gate = report.get("p1", {})
    horizon = int(gate.get("gate_horizon", 8))
    if gate.get("metric") != "sqrt(mean_cases(mean_windows_in_case(squared_3D_error)))":
        raise ValueError("Only explicit case-equal RMS reports can be published by this entry point")
    if gate.get("status") not in ("pass", "fail", "not_ready"):
        raise ValueError("Missing explicit gate status")
    result = next((r for r in report.get("results", []) if r.get("horizon") == horizon), None)
    if result is None:
        raise ValueError("Gate horizon is absent from the evaluated results")
    out = {"gate/world_model_pass": int(gate["status"] == "pass"), "gate/bptt_started": 0,
           "gate/horizon": horizon, "gate/status": gate["status"]}
    for group in ("all", "failure", "contact", "moving", "recovery"):
        values = result.get("endpoint_diagnostics", {}).get(group, {}).get("case_equal", {})
        prefix = f"wm/case_h{horizon}_" + ("" if group == "all" else group + "_")
        for field, label in (("eef_mm", "eef_rms_mm"), ("obj_mm", "object_rms_mm"), ("cases", "cases")):
            value = values.get(field)
            if value is not None:
                if not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError("Evaluation metric is not finite")
                out[prefix + label] = value
    if f"wm/case_h{horizon}_eef_rms_mm" not in out or f"wm/case_h{horizon}_object_rms_mm" not in out:
        raise ValueError("All-case endpoint RMS is missing")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", required=True)
    ap.add_argument("--project", default="jevbot-training")
    ap.add_argument("--entity", default="zhy1780-university-of-electronic-science-and-technology-")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--api-key-file")
    ap.add_argument("--dry-run", action="store_true", help="Validate metrics without reading a key or using the network")
    args = ap.parse_args()
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    summary = report_summary(report)
    if args.dry_run:
        print(json.dumps(summary, indent=2))
        return
    configure_wandb(args.api_key_file)
    import wandb
    run = wandb.init(entity=args.entity, project=args.project, id=args.run_id, resume="allow",
                     group="bptt-history-recovery", job_type="evaluation",
                     config={"scope": "single-task privileged-state WM, not VLA success",
                             "data_identity": report.get("data_identity"),
                             "history_mode": report.get("history_mode"),
                             "gate_horizon": summary["gate/horizon"]})
    # Write one history row as well as the terminal summary.  Summary-only
    # runs are stored correctly but appear to have no new data in W&B charts.
    run.log(summary)
    run.summary.update(summary)
    artifact = wandb.Artifact(args.run_id + "-evaluation", type="evaluation")
    artifact.add_file(args.report, name="world_model_eval.json")
    run.log_artifact(artifact)
    url = run.url
    run.finish()
    print("WANDB_RUN_URL", url)


if __name__ == "__main__":
    main()
