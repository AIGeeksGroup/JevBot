#!/usr/bin/env python3
"""Export metadata for the finished shared Object-H1 W&B runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-key-file", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--entity", default="zhy1780-university-of-electronic-science-and-technology-")
    parser.add_argument("--project", default="jevbot-training")
    parser.add_argument("--group", default="wm-shared-object-h1")
    parser.add_argument("--data-identity", required=True)
    args = parser.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        parser.error("output already exists")

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from wandb_credentials import configure_wandb
    configure_wandb(args.api_key_file)
    import wandb

    api = wandb.Api(overrides={"base_url": "https://api.wandb.ai"})
    runs = api.runs(f"{args.entity}/{args.project}", filters={
        "group": args.group, "config.data_identity": args.data_identity})
    records = []
    for run in runs:
        config = dict(run.config)
        if config.get("data_identity") != args.data_identity:
            continue
        summary = dict(run.summary)
        records.append({"id": run.id, "name": run.name, "state": run.state,
                        "url": run.url, "group": run.group, "created_at": run.created_at,
                        "fold": config.get("fold"), "seed": config.get("seed"),
                        "arm": config.get("arm"), "steps": config.get("steps"),
                        "history_rows": run.lastHistoryStep,
                        "completed": summary.get("shared_object_h1/completed"),
                        "dev_moving_learned_mm": summary.get("shared_object_h1/dev_moving_learned_mm"),
                        "dev_stationary_learned_mm": summary.get("shared_object_h1/dev_stationary_learned_mm")})
    records.sort(key=lambda row: (row["fold"] or "", row["seed"] if row["seed"] is not None else -1,
                                  row["arm"] or "", row["id"]))
    payload = {"schema": "jevbot-shared-object-h1-wandb-export-v1",
               "entity": args.entity, "project": args.project, "group": args.group,
               "data_identity": args.data_identity, "count": len(records), "runs": records}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"[wandb-export] {len(records)} runs -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
