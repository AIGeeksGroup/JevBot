#!/usr/bin/env python3
"""Freeze a TRAIN-only motion cohort and run three bounded none/seed0 probes."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import sys

import numpy as np

import constrained_fit as fit
from constrained_fit_core import create_plan, load_fit_data, validate_plan

SCHEMA = "jevbot-motion-fit-cohort-v1"
RUN_SCHEMA = "jevbot-motion-fit-run-v1"
RULE = "failed TRAIN recovery prefixes; descending moving decisions, descending object path length, lexical rollout UID; distinct physical cases"
COMMON_FLAGS = ("data", "scheme", "case_plan", "reference_checkpoint")
SELECTOR_FLAGS = ("case_count", "max_steps", "movement_mm", "min_moving_steps", "min_excursion_mm")
BUDGET_FLAGS = ("steps", "batch_size", "hidden", "layers", "lr", "rollout_coef", "position_weight", "eval_every", "device", "threads")


def encoded(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def validate_selector(config):
    if set(config) != set(SELECTOR_FLAGS):
        raise ValueError("Unexpected motion selector configuration")
    for name, low, high in (("case_count", 1, 3), ("max_steps", 8, 128), ("min_moving_steps", 1, 128)):
        value = config[name]
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ValueError(f"{name} must be in {low}..{high}")
    if config["min_moving_steps"] > config["max_steps"]:
        raise ValueError("min-moving-steps exceeds the prefix length")
    for name in ("movement_mm", "min_excursion_mm"):
        value = config[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")


def motion_inventory(data, config):
    """Candidate data are restricted to failed training recovery prefixes."""
    validate_selector(config)
    candidates = []
    for episode, uid in enumerate(data.episode_uids):
        if data.episode_success[episode]:
            continue
        rows = np.flatnonzero(data.eids == episode)
        if not len(rows) or not np.isin(rows, data.train_rows).all():
            continue
        if np.isin(rows, data.val_rows).any():
            continue
        prefix = rows[:config["max_steps"]]
        phase = data.phase[prefix]
        if len(prefix) < 8 or not ((phase == 1).any() and (phase == 2).any()):
            continue
        plan = create_plan(data, max_steps=config["max_steps"], episode_uid=str(uid))
        prefix = validate_plan(data, plan)
        masks = data.M[prefix]
        valid = (masks[:, :3] > .5).all(1) & (masks[:, 7:10] > .5).all(1)
        obj = data.S[prefix, 7:10].astype(np.float64)
        nxt = data.S2[prefix, 7:10].astype(np.float64)
        finite = np.isfinite(obj).all() and np.isfinite(nxt).all()
        delta = np.linalg.norm(nxt-obj, axis=1) * 1000 if finite else np.zeros(len(prefix))
        path_length = float(delta[valid].sum()) if finite else 0.0
        excursion = float(np.linalg.norm(nxt-obj[0], axis=1).max()*1000) if finite else 0.0
        moving = int((valid & (delta > config["movement_mm"])).sum())
        chain = bool(np.allclose(data.S2[prefix[:-1]], data.S[prefix[1:]], rtol=1e-5, atol=1e-6))
        complete = bool(valid.all() and finite and chain and not data.D[prefix[:-1]].any())
        eligible = complete and moving >= config["min_moving_steps"] and excursion >= config["min_excursion_mm"]
        candidates.append({"episode_uid": str(uid), "case_uid": str(data.row_cases[prefix[0]]),
            "rollout_rows": len(rows), "prefix_rows": len(prefix), "start_row": int(prefix[0]),
            "end_row": int(prefix[-1]), "valid_pose_rows": int(valid.sum()),
            "complete_pose_evidence": complete, "eligible": bool(eligible),
            "object_moving_steps": moving, "object_path_length_mm": path_length,
            "object_max_excursion_mm": excursion,
            "phase_counts": {str(int(k)): int(v) for k,v in zip(*np.unique(phase, return_counts=True))}})
    return sorted(candidates, key=lambda row: (-row["object_moving_steps"], -row["object_path_length_mm"], row["episode_uid"]))


def select_cohort(data, config):
    inventory = motion_inventory(data, config)
    chosen, cases = [], set()
    for row in inventory:
        if not row["eligible"] or row["case_uid"] in cases:
            continue
        chosen.append(row)
        cases.add(row["case_uid"])
        if len(chosen) == config["case_count"]:
            break
    if len(chosen) != config["case_count"]:
        raise ValueError("Insufficient distinct TRAIN recovery cases at the frozen motion thresholds; do not lower them automatically")
    return inventory, chosen


def create_cohort(data, config, out_dir):
    out = Path(out_dir)
    if out.exists():
        raise ValueError("Cohort output directory already exists")
    inventory, selected = select_cohort(data, config)
    # Finish all selection checks before creating any output.
    plans = [create_plan(data, max_steps=config["max_steps"], episode_uid=row["episode_uid"]) for row in selected]
    for plan in plans:
        validate_plan(data, plan)
    out.mkdir(parents=True, exist_ok=False)
    (out / "plans").mkdir()
    inventory_payload = {"schema": SCHEMA, "scope": "TRAIN failed recovery prefixes only; validation errors not used",
                         "selector": config, "selection_rule": RULE, "candidates": inventory}
    (out / "inventory.json").write_bytes(encoded(inventory_payload))
    entries = []
    for index, (row, plan) in enumerate(zip(selected, plans), 1):
        relative = f"plans/case-{index:02d}.json"
        (out / relative).write_bytes(encoded(plan))
        entries.append({"case_index": index, **row, "plan_path": relative, "plan_sha256": digest(out / relative)})
    cohort = {"schema": SCHEMA, "diagnostic_only": True, "gate_status": "not_evaluated", "bptt_started": False,
        "selector": config, "selection_rule": RULE, "data_identity": data.identity,
        "source_hashes": data.source_hashes, "case_plan_sha256": data.case_plan_sha256,
        "inventory_path": "inventory.json", "inventory_sha256": digest(out / "inventory.json"), "selected": entries}
    cohort["cohort_identity"] = identity(cohort)
    (out / "cohort.json").write_bytes(encoded(cohort))
    return cohort


def safe_child(root, name):
    if not isinstance(name, str) or "\\" in name or ":" in name:
        raise ValueError("Invalid cohort-relative artifact path")
    relative = PurePosixPath(name)
    if relative.is_absolute() or not relative.parts or any(p in (".", "..") for p in relative.parts):
        raise ValueError("Cohort artifact path escapes its directory")
    resolved = Path(root).joinpath(*relative.parts).resolve()
    try:
        resolved.relative_to(Path(root).resolve())
    except ValueError:
        raise ValueError("Cohort artifact path escapes its directory") from None
    return resolved


def validate_cohort(data, cohort_path):
    path = Path(cohort_path)
    cohort = json.loads(path.read_text(encoding="utf-8"))
    unhashed = {key: value for key, value in cohort.items() if key != "cohort_identity"}
    if cohort.get("cohort_identity") != identity(unhashed):
        raise ValueError("Motion cohort identity differs; do not edit the frozen cohort")
    if (cohort.get("schema") != SCHEMA or cohort.get("selection_rule") != RULE
            or cohort.get("diagnostic_only") is not True or cohort.get("gate_status") != "not_evaluated"
            or cohort.get("bptt_started") is not False):
        raise ValueError("Unsupported motion cohort schema or scope")
    for key, expected in (("data_identity", data.identity), ("source_hashes", data.source_hashes),
                          ("case_plan_sha256", data.case_plan_sha256)):
        if cohort.get(key) != expected:
            raise ValueError(f"Motion cohort has stale {key}")
    inventory, chosen = select_cohort(data, cohort["selector"])
    if cohort.get("inventory_path") != "inventory.json":
        raise ValueError("Unexpected motion inventory path")
    inv_path = safe_child(path.parent, cohort["inventory_path"])
    if digest(inv_path) != cohort.get("inventory_sha256"):
        raise ValueError("Motion inventory hash differs")
    saved_inventory = json.loads(inv_path.read_text(encoding="utf-8"))
    expected_inventory = {"schema": SCHEMA, "scope": "TRAIN failed recovery prefixes only; validation errors not used",
                          "selector": cohort["selector"], "selection_rule": RULE, "candidates": inventory}
    if not equivalent(saved_inventory, expected_inventory):
        raise ValueError("Motion inventory differs from TRAIN-only recomputation")
    selected = cohort.get("selected")
    if not isinstance(selected, list) or len(selected) != len(chosen):
        raise ValueError("Unexpected number of frozen motion cases")
    plans = []
    cases = set()
    for index, (saved, candidate) in enumerate(zip(selected, chosen), 1):
        relative = f"plans/case-{index:02d}.json"
        if saved.get("case_index") != index or saved.get("plan_path") != relative:
            raise ValueError("Motion plan path or order differs")
        if not equivalent({k: saved.get(k) for k in candidate}, candidate):
            raise ValueError("Selected motion case differs from TRAIN-only recomputation")
        if saved["case_uid"] in cases:
            raise ValueError("Motion cohort repeats a physical case")
        cases.add(saved["case_uid"])
        plan_path = safe_child(path.parent, relative)
        if digest(plan_path) != saved.get("plan_sha256"):
            raise ValueError("Frozen child plan hash differs")
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        validate_plan(data, plan)
        if plan != create_plan(data, max_steps=cohort["selector"]["max_steps"], episode_uid=saved["episode_uid"]):
            raise ValueError("Child plan differs from the frozen cohort case")
        plans.append(plan_path)
    return cohort, plans


def equivalent(actual, expected):
    """Allow negligible cross-platform float reduction differences, never IDs/counts."""
    if isinstance(expected, dict):
        return isinstance(actual, dict) and set(actual) == set(expected) and all(equivalent(actual[k], v) for k,v in expected.items())
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(equivalent(a,b) for a,b in zip(actual,expected))
    if isinstance(expected, float):
        return isinstance(actual, (int, float)) and not isinstance(actual, bool) and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-8)
    return type(actual) is type(expected) and actual == expected


def child_arguments(args, plan, output, index):
    values = ["run"]
    for key in COMMON_FLAGS:
        values += ["--" + key.replace("_", "-"), str(getattr(args, key))]
    values += ["--plan", str(plan), "--out-dir", str(output), "--contexts", "none", "--seeds", "0"]
    for key in BUDGET_FLAGS:
        values += ["--" + key.replace("_", "-"), str(getattr(args, key))]
    if args.wandb_project:
        values += ["--wandb-project", args.wandb_project, "--wandb-entity", args.wandb_entity,
                   "--wandb-run-prefix", f"{args.wandb_run_prefix}-case{index:02d}"]
        if args.wandb_api_key_file:
            values += ["--wandb-api-key-file", args.wandb_api_key_file]
    return values


def metric_rows(entry, result):
    rows = []
    for horizon in ("H1", "H8"):
        for group in ("all", "moving", "stationary"):
            evaluated = result["fit"][horizon]
            if any(group not in evaluated[model] for model in ("learned", "persistence")):
                raise ValueError("Child report is missing required moving/stationary diagnostics")
            learned = evaluated["learned"][group]["case_equal"]
            base = evaluated["persistence"][group]["case_equal"]
            row = {"case_index": entry["case_index"], "episode_uid": entry["episode_uid"], "case_uid": entry["case_uid"],
                "horizon": horizon, "group": group, "cases": learned.get("cases", 0),
                "windows": evaluated["learned"][group].get("windows", 0)}
            for axis, label in (("eef", "eef"), ("obj", "object")):
                a, b = learned.get(axis+"_mm"), base.get(axis+"_mm")
                row["learned_"+label+"_mm"] = a
                row["persistence_"+label+"_mm"] = b
                row["delta_"+label+"_mm"] = a-b if a is not None and b is not None else None
            rows.append(row)
    return rows


def run_cohort(args, data):
    out = Path(args.out_dir)
    if out.exists():
        raise ValueError("Batch output directory already exists")
    cohort, plans = validate_cohort(data, args.cohort)
    # Validate every child argument before making output or running the first fit.
    for index, plan in enumerate(plans, 1):
        fit.validate_arguments(fit.parser().parse_args(child_arguments(args, plan, out/f"case-{index:02d}", index)))
    out.mkdir(parents=True, exist_ok=False)
    (out / "plans").mkdir()
    (out/"cohort.json").write_bytes(Path(args.cohort).read_bytes())
    (out/"inventory.json").write_bytes((Path(args.cohort).parent/"inventory.json").read_bytes())
    for index, plan in enumerate(plans, 1):
        (out/f"plans/case-{index:02d}.json").write_bytes(plan.read_bytes())
    summary = {"schema": RUN_SCHEMA, "diagnostic_only": True, "gate_status": "not_evaluated", "bptt_started": False,
               "status": "running", "cohort_identity": cohort["cohort_identity"], "data_identity": data.identity,
               "contexts": ["none"], "seeds": [0], "independent_fits": True, "shared_model": False,
               "config": {key: getattr(args,key) for key in BUDGET_FLAGS},
               "source_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
                                  for name in ("motion_fit.py", "constrained_fit.py", "constrained_fit_core.py", "world_model.py", "case_identity.py", "action_context.py")},
               "results": []}
    fit.write_json(out / "summary.json", summary)
    metrics = []
    try:
        for index, entry in enumerate(cohort["selected"], 1):
            child_out = out/f"case-{index:02d}"
            status = fit.main(child_arguments(args, out/f"plans/case-{index:02d}.json", child_out, index))
            if status != 0:
                raise RuntimeError("A bounded child diagnostic returned a nonzero exit status")
            child = json.loads((child_out/"summary.json").read_text(encoding="utf-8"))
            if (child.get("status") != "complete" or child.get("diagnostic_only") is not True
                    or child.get("gate_status") != "not_evaluated" or child.get("bptt_started") is not False
                    or len(child.get("results", [])) != 1):
                raise ValueError("Child output is not a complete bounded diagnostic")
            result = child["results"][0]
            if result.get("context") != "none" or result.get("seed") != 0 or result.get("steps") != args.steps:
                raise ValueError("Child diagnostic changed the frozen context/seed/budget")
            metrics.extend(metric_rows(entry, result))
            summary["results"].append({"case_index": index, "episode_uid": entry["episode_uid"], "case_uid": entry["case_uid"],
                "context": "none", "seed": 0, "steps": result["steps"], "best_step": result["best_step"],
                "seconds": result["seconds"], "fit": result["fit"],
                "report_path": f"case-{index:02d}/none-seed0/report.json", "child_summary_sha256": digest(child_out/"summary.json")})
            fit.write_json(out / "summary.json", summary)
            with (out/"metrics.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(metrics[0]))
                writer.writeheader(); writer.writerows(metrics)
    except BaseException as exc:
        summary["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        summary["failed_case_index"] = len(summary["results"]) + 1
        fit.write_json(out/"summary.json", summary)
        raise
    summary["status"] = "complete"
    fit.write_json(out/"summary.json", summary)
    return summary


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(dest="command", required=True)
    for name in ("plan", "run"):
        sub = commands.add_parser(name)
        for key in COMMON_FLAGS:
            sub.add_argument("--"+key.replace("_", "-"), required=True)
        sub.add_argument("--out-dir", required=True)
        if name == "plan":
            for flag, default in (("case-count", 3), ("max-steps", 128), ("min-moving-steps", 8)):
                sub.add_argument("--"+flag, type=int, default=default)
            sub.add_argument("--movement-mm", type=float, default=1.0)
            sub.add_argument("--min-excursion-mm", type=float, default=20.0)
        else:
            sub.add_argument("--cohort", required=True)
            for key, default in (("steps",1000),("batch_size",128),("hidden",128),("layers",2),("eval_every",100),("threads",2)):
                sub.add_argument("--"+key.replace("_", "-"), type=int, default=default)
            for key, default in (("lr",1e-3),("rollout_coef",1.),("position_weight",10.)):
                sub.add_argument("--"+key.replace("_", "-"), type=float, default=default)
            sub.add_argument("--device", choices=("cpu","cuda"), default="cpu")
            sub.add_argument("--wandb-project")
            sub.add_argument("--wandb-entity", default="zhy1780-university-of-electronic-science-and-technology-")
            sub.add_argument("--wandb-api-key-file")
            sub.add_argument("--wandb-run-prefix", default="wm-motion-fit")
    return ap


def main(argv=None):
    ap = parser()
    args = ap.parse_args(argv)
    try:
        if Path(args.out_dir).exists():
            raise ValueError("Output directory already exists; choose a new directory")
        if args.command == "plan":
            config = {key: getattr(args,key) for key in SELECTOR_FLAGS}
            validate_selector(config)
        else:
            fit.validate_arguments(fit.parser().parse_args(child_arguments(args, args.cohort, Path(args.out_dir)/"case-01", 1)))
        data = load_fit_data(args.data, args.scheme, args.case_plan, args.reference_checkpoint)
        if args.command == "plan":
            result = create_cohort(data, config, args.out_dir)
            print(f"[motion-plan] frozen {len(result['selected'])} TRAIN cases -> {Path(args.out_dir)/'cohort.json'}")
        else:
            result = run_cohort(args,data)
            print(f"[motion-fit] {result['status']} -> {Path(args.out_dir)/'summary.json'}; production gate not evaluated")
        return 0
    except (ValueError, OSError, RuntimeError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
