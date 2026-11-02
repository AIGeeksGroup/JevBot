#!/usr/bin/env python3
"""Paired shared Object-H1 predictability across held-out physical TRAIN cases."""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

from constrained_fit_core import load_fit_data
from object_h1_core import (ObjectH1, causal_delta, evaluate_h1, fit_normalizer,
    fold_plan, fold_rows, predict_h1, sample_schedule, supported_rows,
    transform_features, validate_fold_plan)
from wm_objective_isolation import Telemetry

SCHEMA = "jevbot-shared-object-h1-run-v1"
ARMS = ("zero_history", "causal_delta")
SCOPE = "Object H1 only on physical-case TRAIN folds; not complete WM, P1, BPTT or SR"


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if exclusive else "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def snapshot_steps(total_steps):
    return tuple(sorted({min(1000, total_steps), min(3000, total_steps), total_steps}))


def state_hash(state):
    hasher = hashlib.sha256()
    for name, value in sorted(state.items()):
        hasher.update(name.encode())
        hasher.update(value.detach().cpu().numpy().tobytes())
    return hasher.hexdigest()


def score_entry(entry):
    score = entry["development"]
    moving = score["learned"]["moving"]["case_equal"]
    stationary = score["learned"]["stationary"]["case_equal"]
    base_moving = [score[name]["moving"]["case_equal"]["obj_mm"] for name in ("persistence", "constant_delta")]
    base_stationary = score["persistence"]["stationary"]["case_equal"]["obj_mm"]
    coverage = all(score["learned"][group]["case_equal"]["cases"] >= 2 and
                   score["learned"][group]["windows"] >= 16 for group in ("moving", "stationary"))
    finite = all(v is not None and math.isfinite(v) for v in
                 [moving["obj_mm"], stationary["obj_mm"], base_stationary, *base_moving])
    best = min(base_moving) if finite else None  # Whole-group baseline, never oracle per-row selection.
    moving_pass = bool(coverage and finite and moving["obj_mm"] <= best - max(2., .05 * best))
    stationary_pass = bool(coverage and finite and stationary["obj_mm"] <= base_stationary + 2.)
    return {"coverage_ready": coverage, "moving_pass": moving_pass, "stationary_pass": stationary_pass,
            "same_seed_both_pass": moving_pass and stationary_pass,
            "best_simple_moving_mm": best, "stationary_limit_mm": None if base_stationary is None else base_stationary + 2.}


def research_screen(entries, args):
    coordinates = [(entry["fold"], entry["seed"], entry["arm"]) for entry in entries]
    expected = {(fold, seed, arm) for fold in ("fold0", "fold1") for seed in (0, 1, 2) for arm in ARMS}
    complete = (set(args.folds) == {"fold0", "fold1"} and set(args.arms) == set(ARMS)
                and set(args.seeds) == {0, 1, 2} and args.steps == 3000 and len(entries) == 12
                and len(set(coordinates)) == 12 and set(coordinates) == expected
                and args.batch_size == 128 and args.hidden == 128 and args.layers == 2 and args.lr == 1e-3)
    results = {}
    for arm in ARMS:
        folds = {}
        for fold in ("fold0", "fold1"):
            matching = [entry for entry in entries if entry["arm"] == arm and entry["fold"] == fold]
            passed = sorted({entry["seed"] for entry in matching if score_entry(entry)["same_seed_both_pass"]})
            folds[fold] = {"passing_seeds": sorted(passed), "passed": complete and len(passed) >= 2}
        results[arm] = {"folds": folds, "passed": complete and all(v["passed"] for v in folds.values())}
    outcome = "incomplete_diagnostic"
    if complete:
        outcome = ("both_arms_clear_research_screen" if all(results[arm]["passed"] for arm in ARMS) else
                   "current_state_arm_clears_research_screen" if results["zero_history"]["passed"] else
                   "only_history_arm_clears_research_screen" if results["causal_delta"]["passed"] else
                   "neither_arm_clears_research_screen")
    return {"registered_matrix_complete": complete, "outcome": outcome, "arms": results,
            "scope": "Research screening only; not P1 or statistical significance; no automatic follow-up",
            "gate_status": "not_evaluated", "bptt_started": False}


def trace_evidence(model, data, pools, arm, normalizer, folder, device):
    files = []
    for split, rows in pools.items():
        prediction = predict_h1(model, data, rows, arm, normalizer, device=device)
        squared = ((prediction["delta"].astype(np.float64) - prediction["truth_delta"].astype(np.float64)) ** 2).sum(axis=1)
        moving = np.linalg.norm(prediction["truth_delta"], axis=1) > .001
        for group, selected in (("moving", moving), ("stationary", ~moving)):
            candidates = np.flatnonzero(selected)
            chosen = candidates[np.argsort(-squared[candidates], kind="stable")[:10]]
            indices = prediction["rows"][chosen]
            name = f"worst_{split}_{group}.npz"
            np.savez_compressed(folder / name, rows=indices, delta=prediction["delta"][chosen],
                truth_delta=prediction["truth_delta"][chosen], current_object=prediction["current_object"][chosen],
                previous_delta=prediction["previous_delta"][chosen], case_uids=data.row_cases[indices],
                episode_uids=data.episode_uids[data.eids[indices]])
            files.append(name)
    return files


def train_entry(data, plan, fold, arm, seed, normalizer, schedule, initial_state, args, folder):
    train_rows, dev_rows = fold_rows(data, plan, fold)
    train_rows = supported_rows(data, train_rows)
    if np.intersect1d(train_rows, dev_rows).size or np.intersect1d(np.r_[train_rows, dev_rows], data.val_rows).size:
        raise ValueError("Fold exposure overlaps development or original validation")
    features = transform_features(data, train_rows, arm, normalizer)
    target = data.S2[train_rows, 7:10] - data.S[train_rows, 7:10]
    x = torch.as_tensor(features, device=args.device)
    y = torch.as_tensor(target, device=args.device)
    lookup = np.full(len(data.S), -1, np.int64)
    lookup[train_rows] = np.arange(len(train_rows))
    batches = lookup[schedule]
    if (batches < 0).any():
        raise ValueError("Sampling schedule contains non-training or unsupported rows")
    model = ObjectH1(args.hidden, args.layers).to(args.device)
    model.load_state_dict(deepcopy(initial_state))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    config = {"scope": SCOPE, "fold": fold, "arm": arm, "seed": seed, "steps": args.steps,
              "hidden": args.hidden, "layers": args.layers, "batch_size": args.batch_size, "lr": args.lr,
              "data_identity": data.identity, "target_units": "raw metre displacement", "output_dimensions": 3,
              "initial_state_sha256": state_hash(initial_state), "normalizer_sha256": identity(normalizer),
              "sample_schedule_sha256": hashlib.sha256(schedule.tobytes()).hexdigest()}
    log_args = deepcopy(args)
    log_args.wandb_group = "wm-shared-object-h1"
    log_args.wandb_run_prefix = f"{args.wandb_run_prefix}-{fold}-{arm}-s{seed}"
    logger = Telemetry(folder, config, log_args)
    started = time.monotonic()
    best, best_step, history_rows = float("inf"), -1, 0
    snapshots = []
    gradient_norm = 0.

    def checkpoint(step, selection):
        return {"schema": SCHEMA, "diagnostic_only": True, "object_h1_only": True,
            "gate_status": "not_evaluated", "bptt_started": False, "full_state_predicted": False,
            "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "model_config": {"hidden": args.hidden, "layers": args.layers, "input_dimensions": 27, "output_dimensions": 3},
            "step": step, "selection_source": selection, "normalizer": normalizer,
            "fold_plan_sha256": identity(plan), "config": config}

    def record(step):
        nonlocal best, best_step, history_rows
        model.eval()
        with torch.no_grad():
            value = float(((model(x) - y) ** 2).mean())
        if not math.isfinite(value):
            raise ValueError("Nonfinite shared Object-H1 training loss")
        if value < best:
            best, best_step = value, step
            torch.save(checkpoint(step, "training_loss_only"), folder / "best.pt")
        logger.log({"step": step, "train/loss": value, "train/best_loss": best,
                    "train/gradient_norm": gradient_norm})
        history_rows += 1
        print(f"[object-h1] {fold} {arm} s{seed} step={step}/{args.steps} train={value:.7g}", flush=True)

    try:
        record(0)
        for step in range(1, args.steps + 1):
            model.train()
            batch = torch.as_tensor(batches[step-1], dtype=torch.long, device=args.device)
            optimizer.zero_grad(set_to_none=True)
            loss = ((model(x[batch]) - y[batch]) ** 2).mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite shared Object-H1 optimizer loss")
            loss.backward()
            gradient_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
            if not math.isfinite(gradient_norm):
                raise ValueError("Nonfinite shared Object-H1 gradient")
            optimizer.step()
            if step == 1 or step % args.eval_every == 0 or step in snapshot_steps(args.steps):
                record(step)
            if step in snapshot_steps(args.steps):
                name = f"step-{step}.pt"
                torch.save(checkpoint(step, "fixed_snapshot"), folder / name)
                snapshots.append(name)
        torch.save(checkpoint(args.steps, "fixed_last_step"), folder / "last.pt")
        # Development is first evaluated only after all updates and fixed last selection.
        result = {"schema": SCHEMA, "scope": SCOPE, "diagnostic_only": True, "object_h1_only": True,
            "gate_status": "not_evaluated", "bptt_started": False, "original_validation_forward_evaluated": False,
            **config, "last_step": args.steps, "primary_checkpoint": "last.pt", "best_step": best_step,
            "best_training_loss": best, "best_selection_metric": "training_row_mean_Object_MSE_only",
            "normalizer": normalizer, "snapshots": snapshots,
            "train_cases": sorted(set(map(str, data.row_cases[train_rows]))),
            "development_cases": sorted(set(map(str, data.row_cases[dev_rows]))),
            "train": evaluate_h1(model, data, train_rows, arm, normalizer, device=args.device),
            "development": evaluate_h1(model, data, dev_rows, arm, normalizer, device=args.device)}
        result["research_screen"] = score_entry(result)
        result["trace_files"] = trace_evidence(model, data, {"train": train_rows, "development": dev_rows}, arm, normalizer, folder, args.device)
        values = {"step": args.steps + 1, "shared_object_h1/completed": 1,
                  "shared_object_h1/research_screen": int(result["research_screen"]["same_seed_both_pass"])}
        for group in ("all", "moving", "stationary"):
            for family in ("learned", "persistence", "constant_delta"):
                value = result["development"][family][group]["case_equal"]["obj_mm"]
                if value is not None:
                    values[f"shared_object_h1/dev_{group}_{family}_mm"] = value
        logger.log(values)
        history_rows += 1
        result.update(history_rows=history_rows, seconds=round(time.monotonic()-started, 3),
                      checkpoint_sha256=digest(folder/"last.pt"))
        write_json(folder / "report.json", result)
    finally:
        logger.finish()
    result["telemetry_status"] = logger.status
    write_json(folder / "report.json", result)
    return result


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    subparsers = ap.add_subparsers(dest="command", required=True)
    for name in ("plan", "run"):
        sub = subparsers.add_parser(name)
        for field in ("data", "scheme", "case-plan", "reference-checkpoint"):
            sub.add_argument("--" + field, required=True)
        if name == "plan":
            sub.add_argument("--out", required=True)
            continue
        sub.add_argument("--plan", required=True)
        sub.add_argument("--out-dir", required=True)
        sub.add_argument("--folds", nargs="+", choices=("fold0", "fold1"), default=["fold0", "fold1"])
        sub.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
        sub.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
        for field, default in (("steps", 3000), ("batch-size", 128), ("hidden", 128), ("layers", 2), ("eval-every", 250), ("threads", 2)):
            sub.add_argument("--" + field, type=int, default=default)
        sub.add_argument("--lr", type=float, default=1e-3)
        sub.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        sub.add_argument("--wandb-project")
        sub.add_argument("--wandb-entity", default="zhy1780-university-of-electronic-science-and-technology-")
        sub.add_argument("--wandb-api-key-file")
        sub.add_argument("--wandb-run-prefix", default="wm-shared-object-h1")
    return ap


def validate_args(args):
    target = Path(args.out if args.command == "plan" else args.out_dir)
    if target.exists():
        raise ValueError("Output already exists; use a new path")
    if args.command == "plan":
        return
    for field, maximum in (("steps", 10000), ("batch_size", 4096), ("hidden", 1024), ("layers", 4), ("eval_every", 10000), ("threads", 64)):
        if not 1 <= getattr(args, field) <= maximum:
            raise ValueError(f"{field} outside 1..{maximum}")
    for field in ("folds", "arms", "seeds"):
        values = getattr(args, field)
        if len(set(values)) != len(values):
            raise ValueError(f"Duplicate {field}")
    if set(args.seeds) - {0, 1, 2}:
        raise ValueError("Registered seeds are 0,1,2")
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Learning rate must be finite and positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("Requested accelerator unavailable")


def main(argv=None):
    ap = parser()
    args = ap.parse_args(argv)
    try:
        validate_args(args)
        data = load_fit_data(args.data, args.scheme, args.case_plan, args.reference_checkpoint)
        if args.command == "plan":
            write_json(args.out, fold_plan(data), exclusive=True)
            print(f"[fold-plan] frozen -> {args.out}")
            return 0
        plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
        validate_fold_plan(data, plan)
        torch.set_num_threads(args.threads)
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=False)
        write_json(out/"fold_plan.json", plan, exclusive=True)
        config = {field: getattr(args, field) for field in ("folds", "arms", "seeds", "steps", "batch_size", "hidden", "layers", "lr", "eval_every", "device", "threads")}
        sources = ("shared_object_h1.py", "object_h1_core.py", "constrained_fit_core.py", "wm_objective_isolation.py", "world_model.py", "case_identity.py", "action_context.py")
        summary = {"schema": SCHEMA, "status": "running", "scope": SCOPE, "diagnostic_only": True,
            "object_h1_only": True, "gate_status": "not_evaluated", "bptt_started": False,
            "original_validation_forward_evaluated": False, "fold_plan_sha256": identity(plan),
            "data_identity": data.identity, "source_hashes": data.source_hashes, "config": config,
            "python": platform.python_version(), "torch": str(torch.__version__), "numpy": str(np.__version__),
            "source_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for name in sources}, "entries": []}
        write_json(out/"summary.json", summary)
        try:
            for fold in args.folds:
                rows, _ = fold_rows(data, plan, fold)
                normalizer = fit_normalizer(data, rows)
                write_json(out/f"normalizers/{fold}.json", normalizer)
                for seed in args.seeds:
                    torch.manual_seed(seed)
                    initial = {k: v.detach().cpu().clone() for k, v in ObjectH1(args.hidden,args.layers).state_dict().items()}
                    schedule = sample_schedule(data, rows, args.steps, args.batch_size, seed)
                    schedule_path = out/f"sampling/{fold}-seed{seed}.npy"
                    schedule_path.parent.mkdir(exist_ok=True)
                    np.save(schedule_path, schedule, allow_pickle=False)
                    for arm in args.arms:
                        folder = out/fold/f"seed-{seed}"/arm
                        folder.mkdir(parents=True)
                        summary["entries"].append(train_entry(data,plan,fold,arm,seed,normalizer,schedule,initial,args,folder))
                        write_json(out/"summary.json",summary)
            summary["research_screen"] = research_screen(summary["entries"], args)
            summary["status"] = "complete"
        except BaseException as exc:
            summary["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            write_json(out/"summary.json", summary)
            raise
        write_json(out/"summary.json", summary)
        rows = []
        for entry in summary["entries"]:
            for split in ("train", "development"):
                for group in ("all", "moving", "stationary"):
                    values = entry[split]
                    rows.append({"fold":entry["fold"],"seed":entry["seed"],"arm":entry["arm"],"split":split,"group":group,
                        "cases":values["learned"][group]["case_equal"]["cases"],"rows":values["learned"][group]["windows"],
                        **{family+"_object_mm":values[family][group]["case_equal"]["obj_mm"] for family in ("learned","persistence","constant_delta")}})
        with (out/"metrics.csv").open("x",encoding="utf-8",newline="") as handle:
            writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        print(f"[object-h1] complete -> {out/'summary.json'}; only Object H1, no production gate")
        return 0
    except (ValueError,OSError,RuntimeError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
