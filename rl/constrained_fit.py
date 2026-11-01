#!/usr/bin/env python3
"""Bounded, train-only failed-rollout fitting; never produces a production WM."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time
import uuid

import numpy as np
import torch

from constrained_fit_core import (ContextResidual, context_features, create_plan,
    eligible_starts, evaluate_model, load_fit_data, rollout_tensors, validate_plan)

SCHEMA = "jevbot-constrained-fit-run-v1"
SCOPE = "Single failed training rollout capacity diagnostic; not P1, BPTT, VLA or LIBERO-Pro SR"
MODES = ("none", "prev_action", "state_delta")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value, *, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if exclusive else "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


class Progress:
    """Local JSONL is always live; W&B is explicitly opt-in and uses the new key."""
    def __init__(self, args, folder, config):
        self.handle = (folder / "history.jsonl").open("x", encoding="utf-8")
        self.run = None
        if args.wandb_project:
            try:
                sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
                from wandb_credentials import configure_wandb
                configure_wandb(args.wandb_api_key_file)
                import wandb
                run_id = f"{args.wandb_run_prefix}-{config['context']}-s{config['seed']}-{uuid.uuid4().hex[:8]}"
                self.run = wandb.init(entity=args.wandb_entity, project=args.wandb_project,
                    id=run_id, resume="never", group="wm-constrained-fit", job_type="diagnostic",
                    config=config)
            except Exception:
                self.handle.close()
                raise RuntimeError("W&B initialization failed; no cached credential fallback") from None

    def log(self, metrics, step):
        row = {"step": int(step), **metrics}
        self.handle.write(json.dumps(row, allow_nan=False) + "\n")
        self.handle.flush()
        if self.run is not None:
            try:
                self.run.log(metrics, step=int(step))
            except Exception:
                raise RuntimeError("W&B history logging failed") from None

    def finish(self, report, checkpoint):
        values = {"diagnostic/status": "complete", "diagnostic/best_step": report["best_step"],
                  "diagnostic/bptt_started": 0, "diagnostic/gate_evaluated": 0}
        for split in ("fit", "other_train_cases", "validation"):
            for horizon, result in report[split].items():
                ce = result["learned"]["all"]["case_equal"]
                for axis in ("eef", "obj"):
                    if ce.get(axis + "_mm") is not None:
                        values[f"diagnostic/{split}_{horizon.lower()}_{axis}_mm"] = ce[axis + "_mm"]
                if split == "fit":
                    for group in ("moving", "stationary"):
                        learned = result["learned"].get(group, {}).get("case_equal", {})
                        baseline = result.get("persistence", {}).get(group, {}).get("case_equal", {})
                        for axis in ("eef", "obj"):
                            actual, base = learned.get(axis + "_mm"), baseline.get(axis + "_mm")
                            if actual is not None and base is not None:
                                prefix = f"diagnostic/fit_{horizon.lower()}_{group}_{axis}"
                                values[prefix + "_mm"] = actual
                                values[prefix + "_persistence_mm"] = base
                                values[prefix + "_minus_persistence_mm"] = actual - base
        try:
            self.log(values, step=report["steps"] + 1)
            if self.run is not None:
                try:
                    import wandb
                    report["wandb_url"] = self.run.url
                    write_json(checkpoint.parent / "report.json", report)
                    self.run.summary.update(values)
                    artifact = wandb.Artifact(self.run.id + "-evidence", type="diagnostic")
                    for path in (checkpoint, checkpoint.parent / "report.json", checkpoint.parent / "history.jsonl"):
                        artifact.add_file(str(path), name=path.name)
                    for name in report.get("trace_files", []):
                        artifact.add_file(str(checkpoint.parent / name), name=name)
                    self.run.log_artifact(artifact)
                    self.run.finish()
                    self.run = None
                except Exception:
                    raise RuntimeError("W&B final evidence publication failed") from None
        finally:
            self.handle.close()

    def abort(self):
        try:
            if self.run is not None:
                try:
                    self.run.finish(exit_code=1)
                except Exception:
                    pass  # Cleanup must not replace the original, sanitized error.
                self.run = None
        finally:
            if not self.handle.closed:
                self.handle.close()


def loss_terms(model, tensors, rows, starts, mode, rollout_coef):
    """Both objectives use fit rows only; future truth appears only in the loss."""
    s, a, target, masks, contexts, weight = tensors
    prediction = model(s[rows], a[rows], contexts[rows])
    one_mask = masks[rows] * weight
    one = (((prediction - (target[rows] - s[rows])) ** 2) * one_mask).sum() / one_mask.sum().clamp_min(1)
    if rollout_coef:
        indices = starts[:, None] + torch.arange(8, device=starts.device)[None, :]
        sequence = rollout_tensors(model, s[starts], a[indices], contexts[starts], mode)
        roll_mask = masks[indices] * weight
        rollout = (((sequence - target[indices]) ** 2) * roll_mask).sum() / roll_mask.sum().clamp_min(1)
    else:
        rollout = one.new_zeros(())
    return one + rollout_coef * rollout, one, rollout


def save_worst_traces(model, data, pools, folder, mode, device):
    """Export post-selection evidence; ranking never affects checkpoint choice."""
    contexts = context_features(data, mode)
    files = []
    records = []
    model.eval()
    for split, rows in pools.items():
        for horizon in (1, 8):
            starts = eligible_starts(data, rows, horizon)
            scores, eefs, objects = [], [], []
            for offset in range(0, len(starts), 512):
                batch = starts[offset:offset + 512]
                indices = batch[:, None] + np.arange(horizon)[None, :]
                with torch.no_grad():
                    pred = rollout_tensors(model,
                        torch.as_tensor(data.S[batch], device=device),
                        torch.as_tensor(data.A[indices], device=device),
                        torch.as_tensor(contexts[batch], device=device), mode)[:, -1].cpu().numpy()
                error = pred.astype(np.float64) - data.S2[indices[:, -1]].astype(np.float64)
                masks = data.M[indices].prod(axis=1)
                valid = (masks[:, :3] > .5).all(axis=1) & (masks[:, 7:10] > .5).all(axis=1)
                eef = np.sum(error[:, :3] ** 2, axis=1)
                obj = np.sum(error[:, 7:10] ** 2, axis=1)
                scores.extend(np.where(valid, eef + obj, -np.inf))
                eefs.extend(np.sqrt(eef) * 1000)
                objects.extend(np.sqrt(obj) * 1000)
            scores = np.asarray(scores)
            order = np.argsort(-scores, kind="stable")[:10]
            order = order[np.isfinite(scores[order])]
            chosen = starts[order]
            indices = chosen[:, None] + np.arange(horizon)[None, :]
            with torch.no_grad():
                pred = (rollout_tensors(model, torch.as_tensor(data.S[chosen], device=device),
                        torch.as_tensor(data.A[indices], device=device),
                        torch.as_tensor(contexts[chosen], device=device), mode).cpu().numpy()
                        if len(chosen) else np.empty((0, horizon, 13), np.float32))
            name = f"worst_{split}_h{horizon}.npz"
            np.savez_compressed(folder / name, starts=chosen, initial_state=data.S[chosen],
                initial_context=contexts[chosen], actions=data.A[indices], prediction=pred,
                truth=data.S2[indices], masks=data.M[indices], phase=data.phase[indices],
                episode_uids=data.episode_uids[data.eids[chosen]], case_uids=data.row_cases[chosen])
            files.append(name)
            for rank, (position, start) in enumerate(zip(order, chosen), 1):
                records.append({"split": split, "horizon": horizon, "rank": rank, "start_row": int(start),
                    "episode_uid": str(data.episode_uids[data.eids[start]]), "case_uid": str(data.row_cases[start]),
                    "eef_mm": float(eefs[position]), "object_mm": float(objects[position]), "trace_file": name})
    columns = ["split", "horizon", "rank", "start_row", "episode_uid", "case_uid", "eef_mm", "object_mm", "trace_file"]
    with (folder / "worst_windows.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)
    return files + ["worst_windows.csv"]


def train_variant(data, plan, mode, seed, args, folder, logger):
    """Select exclusively on fit loss, then evaluate independent cases once."""
    fit_rows = validate_plan(data, plan)
    for label, columns in (("EEF", slice(0, 3)), ("Object", slice(7, 10))):
        if not np.all(data.M[fit_rows, columns] > .5):
            raise ValueError(f"Fit prefix requires observed {label} coordinates on every transition")
    fit_starts = eligible_starts(data, fit_rows, 8)
    if not len(fit_starts):
        raise ValueError("Fit plan needs at least one complete H8 window")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device(args.device)
    model = ContextResidual(mode, hidden=args.hidden, layers=args.layers).to(device)
    contexts = context_features(data, mode)
    weight = np.ones(13, np.float32)
    weight[:3] = args.position_weight
    weight[7:10] = args.position_weight
    weight[10:13] = 0
    tensors = tuple(torch.as_tensor(value, dtype=torch.float32, device=device)
                    for value in (data.S, data.A, data.S2, data.M, contexts, weight))
    all_rows = torch.as_tensor(fit_rows, dtype=torch.long, device=device)
    all_starts = torch.as_tensor(fit_starts, dtype=torch.long, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    checkpoint = folder / "best.pt"
    best, best_step = float("inf"), -1
    begun = time.monotonic()
    history_rows = 0
    last_gradient = 0.0
    plan_hash = hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def record(step):
        nonlocal best, best_step, history_rows
        model.eval()
        with torch.no_grad():
            objective, one, rollout = loss_terms(model, tensors, all_rows, all_starts, mode, args.rollout_coef)
        values = (float(objective), float(one), float(rollout))
        if not all(math.isfinite(x) for x in values):
            raise ValueError("Fit objective became nonfinite")
        if values[0] < best:
            best, best_step = values[0], step
            state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            torch.save({"schema": SCHEMA, "diagnostic_only": True, "gate_status": "not_evaluated",
                        "bptt_started": False, "scope": SCOPE, "model_state_dict": state,
                        "model_config": {"context": mode, "hidden": args.hidden, "layers": args.layers},
                        "seed": seed, "best_step": step, "fit_objective": best,
                        "selection_source": "fit_rows_only", "fit_plan": plan,
                        "fit_plan_sha256": plan_hash, "data_identity": data.identity}, checkpoint)
        logger.log({"train/loss": values[0], "fit/objective": values[0], "fit/h1_loss": values[1],
                    "fit/h8_loss": values[2], "fit/best_objective": best,
                    "fit/gradient_norm": last_gradient, "diagnostic/bptt_started": 0}, step)
        print(f"[fit] {mode} seed={seed} step={step}/{args.steps} objective={values[0]:.7g} best={best:.7g}", flush=True)
        history_rows += 1

    record(0)
    for step in range(1, args.steps + 1):
        model.train()
        rows = torch.as_tensor(rng.choice(fit_rows, size=min(args.batch_size, len(fit_rows)), replace=True),
                               dtype=torch.long, device=device)
        starts = torch.as_tensor(rng.choice(fit_starts, size=min(args.batch_size, len(fit_starts)), replace=True),
                                 dtype=torch.long, device=device)
        optimizer.zero_grad(set_to_none=True)
        objective, _, _ = loss_terms(model, tensors, rows, starts, mode, args.rollout_coef)
        if not torch.isfinite(objective):
            raise ValueError("Training loss became nonfinite")
        objective.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        last_gradient = float(gradient)
        if not math.isfinite(last_gradient):
            raise ValueError("Training gradient became nonfinite")
        optimizer.step()
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            record(step)

    # No validation metric has been computed or consulted before this selection.
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved["model_state_dict"])
    fit_case = str(data.row_cases[fit_rows[0]])
    other = data.train_rows[data.row_cases[data.train_rows] != fit_case]
    report = {"schema": SCHEMA, "diagnostic_only": True, "gate_status": "not_evaluated",
              "bptt_started": False, "scope": SCOPE, "context": mode, "seed": seed,
              "steps": args.steps, "best_step": best_step, "best_fit_objective": best,
              "selection_source": "fit_rows_only", "history_rows": history_rows + 1,
              "fit_plan_sha256": plan_hash, "data_identity": data.identity,
              "checkpoint_sha256": digest(checkpoint), "parameter_count": sum(p.numel() for p in model.parameters()),
              "initialization": "from_scratch", "joint_states_available": False,
              "state_delta_units": "per-decision displacement, not velocity",
              "fit": evaluate_model(model, data, fit_rows, device=args.device),
              "other_train_cases": evaluate_model(model, data, other, device=args.device),
              "validation": evaluate_model(model, data, data.val_rows, device=args.device),
              "trace_ranking": "sum of squared EEF/Object endpoint errors, valid poses only"}
    report["trace_files"] = save_worst_traces(model, data,
        {"fit": fit_rows, "other_train_cases": other, "validation": data.val_rows}, folder, mode, args.device)
    report["seconds"] = round(time.monotonic() - begun, 3)
    write_json(folder / "report.json", report)
    logger.finish(report, checkpoint)
    write_json(folder / "report.json", report)
    return report


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(dest="command", required=True)
    for name in ("plan", "run"):
        sub = commands.add_parser(name)
        for flag in ("data", "scheme", "case-plan", "reference-checkpoint"):
            sub.add_argument("--" + flag, required=True)
        if name == "plan":
            sub.add_argument("--out", required=True)
            sub.add_argument("--max-steps", type=int, default=128)
            sub.add_argument("--episode-uid")
        else:
            sub.add_argument("--plan", required=True)
            sub.add_argument("--out-dir", required=True)
            sub.add_argument("--contexts", nargs="+", choices=MODES, default=list(MODES))
            sub.add_argument("--seeds", nargs="+", type=int, default=[0])
            for flag, default in (("steps", 1000), ("batch-size", 128), ("hidden", 128),
                                  ("layers", 2), ("eval-every", 100), ("threads", 2)):
                sub.add_argument("--" + flag, type=int, default=default)
            for flag, default in (("lr", 1e-3), ("rollout-coef", 1.0), ("position-weight", 10.0)):
                sub.add_argument("--" + flag, type=float, default=default)
            sub.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
            sub.add_argument("--wandb-project")
            sub.add_argument("--wandb-entity", default="zhy1780-university-of-electronic-science-and-technology-")
            sub.add_argument("--wandb-api-key-file")
            sub.add_argument("--wandb-run-prefix", default="wm-constrained-fit")
    return ap


def validate_arguments(args):
    if args.command == "plan":
        if not 8 <= args.max_steps <= 128:
            raise ValueError("max-steps must be in 8..128")
        if Path(args.out).exists():
            raise ValueError("Frozen plan already exists; choose a new path")
        return
    if Path(args.out_dir).exists():
        raise ValueError("Output directory already exists; choose a new run directory")
    for field, upper in (("steps", 10000), ("batch_size", 4096), ("hidden", 1024),
                         ("layers", 4), ("eval_every", 10000), ("threads", 64)):
        if not 1 <= getattr(args, field) <= upper:
            raise ValueError(f"{field} must be in 1..{upper}")
    if len(args.seeds) > 3 or len(set(args.seeds)) != len(args.seeds) or any(s < 0 or s >= 2**32 for s in args.seeds):
        raise ValueError("Use one to three distinct nonnegative seeds below 2**32")
    if len(set(args.contexts)) != len(args.contexts):
        raise ValueError("Contexts must not be repeated")
    for name in ("lr", "position_weight", "rollout_coef"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0 or (name != "rollout_coef" and value == 0):
            raise ValueError(f"{name} must be finite and {'nonnegative' if name == 'rollout_coef' else 'positive'}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("Requested CUDA/ROCm device is unavailable")


def main(argv=None):
    ap = parser()
    args = ap.parse_args(argv)
    try:
        validate_arguments(args)
        data = load_fit_data(args.data, args.scheme, args.case_plan, args.reference_checkpoint)
        if args.command == "plan":
            plan = create_plan(data, max_steps=args.max_steps, episode_uid=args.episode_uid)
            write_json(args.out, plan, exclusive=True)
            print(f"[plan] frozen -> {args.out}")
            return 0
        plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
        validate_plan(data, plan)
        torch.set_num_threads(args.threads)
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=False)
        write_json(out / "fit_plan.json", plan, exclusive=True)
        config = {key: getattr(args, key) for key in ("contexts", "seeds", "steps", "batch_size", "hidden",
                  "layers", "lr", "rollout_coef", "position_weight", "eval_every", "device", "threads")}
        config.update(scope=SCOPE, data_identity=data.identity, source_hashes=data.source_hashes)
        source_files = [Path(__file__).with_name(name) for name in
                        ("constrained_fit.py", "constrained_fit_core.py", "world_model.py", "case_identity.py", "action_context.py")]
        source_files.append(Path(__file__).resolve().parent.parent / "wandb_credentials.py")
        summary = {"schema": SCHEMA, "diagnostic_only": True, "gate_status": "not_evaluated",
                   "bptt_started": False, "status": "running", "scope": SCOPE, "config": config,
                   "python": platform.python_version(), "torch": str(torch.__version__), "numpy": str(np.__version__),
                   "source_sha256": {p.name: hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest() for p in source_files},
                   "results": []}
        write_json(out / "summary.json", summary)
        for mode in args.contexts:
            for seed in args.seeds:
                folder = out / f"{mode}-seed{seed}"
                folder.mkdir()
                logger = None
                try:
                    logger = Progress(args, folder, {**config, "context": mode, "seed": seed})
                    result = train_variant(data, plan, mode, seed, args, folder, logger)
                except BaseException as exc:
                    if logger is not None:
                        logger.abort()
                    summary["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
                    write_json(out / "summary.json", summary)
                    raise
                summary["results"].append(result)
                write_json(out / "summary.json", summary)
        summary["status"] = "complete"
        write_json(out / "summary.json", summary)
        print(f"[diagnostic] complete -> {out / 'summary.json'}; production gate not evaluated")
        return 0
    except (ValueError, OSError, RuntimeError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
