#!/usr/bin/env python3
"""Backfill training curves and final H8 rows into the existing W&B runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys


ROOT = Path("/shared/yue/jevbot-history-recovery-20261030")
RUN = ROOT / "runs/pilot01"
ENTITY = "zhy1780-university-of-electronic-science-and-technology-"
PROJECT = "jevbot-training"
EPOCH_RE = re.compile(
    r"^\[wm\] epoch (\d+)/(\d+) train ([0-9.eE+-]+) "
    r"val1 ([0-9.eE+-]+) valH ([0-9.eE+-]+) "
    r"select ([0-9.eE+-]+) best ([0-9.eE+-]+)$"
)


def parse_training_log(path: Path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        match = EPOCH_RE.match(line)
        if not match:
            continue
        epoch, total = map(int, match.group(1, 2))
        values = list(map(float, match.group(3, 4, 5, 6, 7)))
        rows.append({
            "epoch": epoch,
            "train/loss": values[0],
            "val/one_step_loss": values[1],
            "val/h8_rollout_loss": values[2],
            "val/selection_objective": values[3],
            "val/best_selection_objective": values[4],
        })
        if total != 300:
            raise ValueError(f"unexpected epoch budget: {total}")
    if [row["epoch"] for row in rows] != list(range(1, 301)):
        raise ValueError(f"training log is incomplete: {path} ({len(rows)} rows)")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-key-file", required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "source"))
    sys.path.insert(0, str(ROOT / "source/rl"))
    from wandb_credentials import configure_wandb
    from upload_wm_report import report_summary
    configure_wandb(args.api_key_file)
    import wandb

    for mode, job_id in (("none", 80069), ("prev_action", 80070)):
        rows = parse_training_log(ROOT / f"logs/wm-{('prev' if mode == 'prev_action' else 'none')}-{job_id}.log")
        report = json.loads((RUN / f"wm_{mode}_eval.json").read_text(encoding="utf-8"))
        final_metrics = report_summary(report)
        run_id = f"history-recovery-pilot01-{mode}-seed0"
        run = wandb.init(entity=ENTITY, project=PROJECT, id=run_id, resume="must")
        wandb.define_metric("epoch")
        for namespace in ("train/*", "val/*", "wm/*", "gate/*"):
            wandb.define_metric(namespace, step_metric="epoch")
        for row in rows:
            run.log(row)

        horizon = final_metrics["gate/horizon"]
        h8 = next(row for row in report["results"] if row["horizon"] == horizon)
        table_rows = []
        for group in ("all", "success", "failure", "contact", "moving", "recovery"):
            values = h8["endpoint_diagnostics"][group]["case_equal"]
            table_rows.append([group, values["cases"], values["eef_mm"], values["obj_mm"]])
        table = wandb.Table(
            columns=["group", "cases", "eef_rms_mm", "object_rms_mm"],
            data=table_rows,
        )
        run.log({"epoch": 300, **final_metrics, "h8_case_equal": table})
        run.summary.update({
            **final_metrics,
            "train/epochs": 300,
            "train/final_loss": rows[-1]["train/loss"],
            "val/best_selection_objective": min(row["val/best_selection_objective"] for row in rows),
            "wandb/history_backfilled": 1,
        })
        url = run.url
        run.finish()
        print(json.dumps({"mode": mode, "history_rows": 301, "url": url}))


if __name__ == "__main__":
    main()
