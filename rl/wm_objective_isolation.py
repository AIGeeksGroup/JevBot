#!/usr/bin/env python3
"""Registered TRAIN-only WM objective-isolation experiment.

The core comparison changes only the loss target.  It never collects simulator
data, trains a policy, or evaluates sealed init 40--49.  Original validation
cases are unavailable to model/branch selection and are scored only after a
full-state candidate has passed both frozen TRAIN-only development folds.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time
import uuid

import numpy as np
import torch
from torch import nn

from constrained_fit_core import (ContextResidual, eligible_starts, evaluate_model,
                                  load_fit_data, rollout_tensors, validate_plan)
import motion_fit


SCHEMA = "jevbot-wm-objective-isolation-v1"
SCOPE = "privileged-state one-task TRAIN-only WM objective diagnosis"
ARMS = ("A_joint_h1_h8", "B_joint_h1", "C_object_h1")
WEIGHTS = np.asarray([10., 10., 10., 1., 1., 1., 1., 10., 10., 10., 0., 0., 0.], np.float32)
COMPONENTS = {"eef": np.arange(0, 3), "other": np.arange(3, 7), "object": np.arange(7, 10)}


def encoded(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded(value))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_digest(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def stable_case_order(cases):
    return sorted(set(map(str, cases)), key=lambda value: hashlib.sha256(
        ("wm-workpack-20261102:" + value).encode()).hexdigest())


def make_inner_folds(data, expected=16):
    cases = stable_case_order(data.row_cases[data.train_rows])
    if len(cases) != expected:
        raise ValueError(f"Expected {expected} original TRAIN physical cases, got {len(cases)}")
    if expected % 2:
        raise ValueError("The frozen case split requires an even case count")
    half = expected // 2
    groups = {"G0": cases[:half], "G1": cases[half:]}
    folds = {
        "fold0": {"train_cases": groups["G0"], "development_cases": groups["G1"]},
        "fold1": {"train_cases": groups["G1"], "development_cases": groups["G0"]},
    }
    validation = set(map(str, data.row_cases[data.val_rows]))
    if validation & set(cases):
        raise ValueError("Original validation cases leaked into TRAIN folds")
    return groups, folds


class SplitHeadResidual(nn.Module):
    """Registered 3B model: independent other-state and Object residual heads."""
    mode = "none"

    def __init__(self, hidden=90, layers=2):
        super().__init__()
        if hidden < 1 or layers < 1:
            raise ValueError("Invalid split-head dimensions")

        def head(out):
            seq = [nn.Linear(20, hidden), nn.SiLU()]
            for _ in range(layers - 1):
                seq += [nn.Linear(hidden, hidden), nn.SiLU()]
            seq += [nn.Linear(hidden, out)]
            return nn.Sequential(*seq)

        self.other = head(7)
        self.object = head(3)
        self.hidden, self.layers = hidden, layers

    def forward(self, state, action, context):
        if context.shape != (*state.shape[:-1], 0):
            raise ValueError("Split-head D has no context input")
        features = torch.cat((state, action), dim=-1)
        zeros = torch.zeros((*state.shape[:-1], 3), dtype=state.dtype, device=state.device)
        return torch.cat((self.other(features), self.object(features), zeros), dim=-1)

    def step(self, state, action, context):
        return state + self(state, action, context)


def make_model(arm, hidden=128, layers=2):
    if arm == "D_split_h1":
        model = SplitHeadResidual(hidden=90, layers=2)
        if sum(p.numel() for p in model.parameters()) != 21070:
            raise ValueError("Registered D parameter count changed")
        return model
    if arm not in ARMS:
        raise ValueError(f"Unknown registered arm {arm}")
    model = ContextResidual("none", hidden=hidden, layers=layers)
    if hidden == 128 and layers == 2 and sum(p.numel() for p in model.parameters()) != 20877:
        raise ValueError("Registered A/B/C parameter count changed")
    return model


def rows_for_cases(data, cases):
    cases = set(map(str, cases))
    rows = data.train_rows[np.isin(data.row_cases[data.train_rows], list(cases))]
    if not len(rows) or set(map(str, data.row_cases[rows])) != cases:
        raise ValueError("A frozen TRAIN case pool is missing data")
    if np.isin(rows, data.val_rows).any():
        raise ValueError("Original validation rows entered a TRAIN-only pool")
    return rows.astype(np.int64)


def _sample_case_balanced(pool, data, count, rng):
    case_values = np.asarray(sorted(set(map(str, data.row_cases[pool]))))
    by_case = {case: pool[data.row_cases[pool] == case] for case in case_values}
    chosen_cases = rng.choice(case_values, size=count, replace=True)
    return np.asarray([rng.choice(by_case[str(case)]) for case in chosen_cases], np.int64)


def make_sample_plan(data, rows, starts, *, steps, batch_size, seed, case_balanced=False):
    rows, starts = np.asarray(rows, np.int64), np.asarray(starts, np.int64)
    if not len(rows) or not len(starts):
        raise ValueError("Training requires nonempty H1 and H8 pools")
    rng = np.random.default_rng(seed)
    batches, windows = [], []
    for _ in range(steps):
        if case_balanced:
            batches.append(_sample_case_balanced(rows, data, batch_size, rng))
            windows.append(_sample_case_balanced(starts, data, batch_size, rng))
        else:
            batches.append(rng.choice(rows, size=batch_size, replace=True))
            windows.append(rng.choice(starts, size=batch_size, replace=True))
    return {"rows": np.asarray(batches, np.int64), "starts": np.asarray(windows, np.int64),
            "seed": int(seed), "case_balanced": bool(case_balanced),
            "identity": hashlib.sha256(np.asarray(batches, np.int64).tobytes()
                                       + np.asarray(windows, np.int64).tobytes()).hexdigest()}


def _full_denominator(mask, weights):
    return (mask * weights).sum().clamp_min(1.)


def objective_terms(model, tensors, rows, starts, arm):
    """Return registered losses; C retains the full joint H1 denominator."""
    state, action, target, masks, weights = tensors
    rows = torch.as_tensor(rows, dtype=torch.long, device=state.device)
    starts = torch.as_tensor(starts, dtype=torch.long, device=state.device)
    context = state.new_empty((len(rows), 0))
    delta = model(state[rows], action[rows], context)
    error2 = (delta - (target[rows] - state[rows])) ** 2
    weighted = masks[rows] * weights
    denominator = _full_denominator(masks[rows], weights)
    numerators = {name: (error2[:, dims] * weighted[:, dims]).sum()
                  for name, dims in COMPONENTS.items()}
    h1_joint = sum(numerators.values()) / denominator
    h1_object = numerators["object"] / denominator
    h8 = h1_joint.new_zeros(())
    if arm == "A_joint_h1_h8":
        indices = starts[:, None] + torch.arange(8, device=state.device)[None, :]
        sequence = rollout_tensors(model, state[starts], action[indices],
                                   state.new_empty((len(starts), 0)), "none")
        roll_mask = masks[indices] * weights
        h8 = (((sequence - target[indices]) ** 2) * roll_mask).sum() / roll_mask.sum().clamp_min(1.)
        total = h1_joint + h8
    elif arm == "C_object_h1":
        total = h1_object
    elif arm in ("B_joint_h1", "D_split_h1"):
        total = h1_joint
    else:
        raise ValueError(f"Unknown arm {arm}")
    return {"total": total, "h1_joint": h1_joint, "h1_object": h1_object,
            "h8_joint": h8, "denominator": denominator,
            **{f"h1_{name}": value / denominator for name, value in numerators.items()}}


def _gradient_vector(model, loss):
    gradients = torch.autograd.grad(loss, tuple(model.parameters()), retain_graph=True, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1)
                      for p, g in zip(model.parameters(), gradients)])


def gradient_diagnostics(model, tensors, rows, arm, max_rows=128):
    """Component norms/cosines at fixed record nodes for A/B conflict diagnosis."""
    if arm not in ("A_joint_h1_h8", "B_joint_h1"):
        return None
    rows = np.asarray(rows, np.int64)[:max_rows]
    state, _, target, masks, weights = tensors
    starts = torch.as_tensor(rows, dtype=torch.long, device=state.device)
    empty = np.asarray(rows[:1], np.int64)
    terms = objective_terms(model, tensors, rows, empty, "B_joint_h1")
    vectors = {name: _gradient_vector(model, terms[f"h1_{name}"]) for name in COMPONENTS}
    movement = np.linalg.norm((target[starts, 7:10] - state[starts, 7:10]).detach().cpu().numpy(), axis=1) > .001
    for name, selection in (("object_moving", movement), ("object_stationary", ~movement)):
        chosen = rows[selection]
        if len(chosen):
            group = objective_terms(model, tensors, chosen, empty, "B_joint_h1")["h1_object"]
            vectors[name] = _gradient_vector(model, group)
    norms = {name: float(torch.linalg.vector_norm(value)) for name, value in vectors.items()}
    cosines = {}
    names = list(vectors)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            denominator = torch.linalg.vector_norm(vectors[left]) * torch.linalg.vector_norm(vectors[right])
            cosines[f"{left}:{right}"] = (None if float(denominator) == 0 else
                                            float(torch.dot(vectors[left], vectors[right]) / denominator))
    return {"rows": len(rows), "norms": norms, "cosines": cosines,
            "moving_rows": int(movement.sum()), "stationary_rows": int((~movement).sum())}


def _evaluation(model, data, pools, arm, device):
    horizons = (1,) if arm == "C_object_h1" else (1, 8)
    output = {}
    for name, rows in pools.items():
        raw = evaluate_model(model, data, rows, horizons=horizons, device=device)
        if arm == "C_object_h1":
            # Retain only the registered Object metric and shared persistence comparator.
            h1 = raw["H1"]
            output[name] = {"H1": {"n_windows": h1["n_windows"], "n_cases": h1["n_cases"],
                "motion_readable_windows": h1["motion_readable_windows"],
                "motion_unknown_windows": h1["motion_unknown_windows"],
                "learned": {group: {"windows": h1["learned"][group]["windows"],
                    "case_equal": {key: h1["learned"][group]["case_equal"].get(key)
                                   for key in ("cases", "obj_mm", "obj_n")}}
                    for group in ("all", "moving", "stationary")},
                "persistence": {group: {"windows": h1["persistence"][group]["windows"],
                    "case_equal": {key: h1["persistence"][group]["case_equal"].get(key)
                                   for key in ("cases", "obj_mm", "obj_n")}}
                    for group in ("all", "moving", "stationary")}}}
        else:
            output[name] = raw
    return output


class Telemetry:
    """Local history is authoritative; W&B communication failures are non-scientific."""
    def __init__(self, folder, config, args):
        self.folder = Path(folder)
        self.handle = (self.folder / "history.jsonl").open("x", encoding="utf-8")
        self.run = None
        self.status = "disabled"
        self.error_type = None
        if args.wandb_project:
            try:
                sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
                from wandb_credentials import configure_wandb
                configure_wandb(args.wandb_api_key_file)
                import wandb
                self.run = wandb.init(entity=args.wandb_entity, project=args.wandb_project,
                    id=f"{getattr(args, 'wandb_run_prefix', 'wm-objective')}-{uuid.uuid4().hex[:12]}", resume="never",
                    group=getattr(args, "wandb_group", "wm-objective-isolation"), job_type="diagnostic", config=config,
                    settings=wandb.Settings(base_url="https://api.wandb.ai"))
                self.status = "online"
            except Exception as exc:
                self.status, self.error_type = "offline", type(exc).__name__

    def log(self, row):
        self.handle.write(json.dumps(row, allow_nan=False) + "\n")
        self.handle.flush()
        if self.run is not None:
            try:
                self.run.log({k: v for k, v in row.items() if isinstance(v, (int, float))}, step=row["step"])
            except Exception as exc:
                self.status, self.error_type = "offline", type(exc).__name__
                try:
                    self.run.finish(exit_code=0)
                except Exception:
                    pass
                self.run = None

    def finish(self):
        if self.run is not None:
            try:
                self.run.finish()
            except Exception as exc:
                self.status, self.error_type = "offline", type(exc).__name__
            self.run = None
        self.handle.close()
        write_json(self.folder / "telemetry.json", {"status": self.status, "error_type": self.error_type,
            "policy": "local history authoritative; communication failure does not fail science"})


def _state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def train_entry(data, *, arm, seed, train_rows, sample_plan, eval_pools, folder, args,
                initial_state=None, steps=1000, case_balanced=False, allow_validation=False):
    folder = Path(folder)
    if folder.exists():
        report = folder / "report.json"
        if report.exists():
            saved = json.loads(report.read_text(encoding="utf-8"))
            if saved.get("status") == "complete":
                return saved
        raise ValueError(f"Incomplete entry already exists: {folder}")
    folder.mkdir(parents=True)
    train_rows = np.asarray(train_rows, np.int64)
    validation_overlap = np.intersect1d(train_rows, data.val_rows)
    if len(validation_overlap):
        raise ValueError("Original validation rows cannot train a WM arm")
    for name, rows in eval_pools.items():
        overlap = np.intersect1d(rows, data.val_rows)
        if len(overlap) and not allow_validation:
            raise ValueError(f"Original validation forward evaluation is forbidden in {name}")
    starts = eligible_starts(data, train_rows, 8)
    if not len(starts):
        raise ValueError("No complete H8 training windows")
    if sample_plan["rows"].shape != (steps, args.batch_size):
        raise ValueError("Sample plan does not match the registered update budget")
    torch.manual_seed(seed)
    model = make_model(arm, args.hidden, args.layers).to(args.device)
    if initial_state is not None:
        model.load_state_dict(deepcopy(initial_state))
    initial_hash = hashlib.sha256(b"".join(v.numpy().tobytes() for v in _state(model).values())).hexdigest()
    tensors = tuple(torch.as_tensor(value, dtype=torch.float32, device=args.device)
                    for value in (data.S, data.A, data.S2, data.M, WEIGHTS))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    config = {"schema": SCHEMA, "scope": SCOPE, "arm": arm, "seed": seed, "steps": steps,
              "batch_size": args.batch_size, "hidden": args.hidden, "layers": args.layers,
              "learning_rate": args.lr, "gradient_clip": 1., "sample_identity": sample_plan["identity"],
              "case_balanced": case_balanced, "initial_state_sha256": initial_hash,
              "data_identity": data.identity}
    telemetry = Telemetry(folder, config, args)
    best, best_step = float("inf"), -1
    history = []
    last_gradient = last_multiplier = 0.
    begun = time.monotonic()

    def record(step):
        nonlocal best, best_step
        model.eval()
        with torch.no_grad():
            terms = objective_terms(model, tensors, train_rows, starts, arm)
        values = {key: float(value) for key, value in terms.items()}
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError("A registered objective became nonfinite")
        if values["total"] < best:
            best, best_step = values["total"], step
            torch.save({"schema": SCHEMA, "arm": arm, "seed": seed, "step": step,
                        "selection_source": "own_training_objective_only", "model_state_dict": _state(model),
                        "model_config": {"hidden": args.hidden, "layers": args.layers},
                        "data_identity": data.identity, "sample_identity": sample_plan["identity"]}, folder / "best.pt")
        gradient = gradient_diagnostics(model, tensors, train_rows, arm)
        row = {"step": int(step), "objective": values["total"], "best_objective": best,
               "h1_joint": values["h1_joint"], "h1_object": values["h1_object"],
               "h1_eef": values["h1_eef"], "h1_other": values["h1_other"],
               "h8_joint": values["h8_joint"], "full_joint_denominator": values["denominator"],
               "gradient_norm_pre_clip": last_gradient, "clip_multiplier": last_multiplier,
               "gradient_diagnostics": gradient}
        telemetry.log(row)
        history.append(row)
        print(f"[objective] {folder.name} {arm} seed={seed} step={step}/{steps} loss={values['total']:.7g}", flush=True)

    try:
        record(0)
        for step in range(1, steps + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            terms = objective_terms(model, tensors, sample_plan["rows"][step-1],
                                    sample_plan["starts"][step-1], arm)
            if not torch.isfinite(terms["total"]):
                raise ValueError("Training objective became nonfinite")
            terms["total"].backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            last_gradient = float(norm)
            last_multiplier = min(1., 1. / max(last_gradient, 1e-12))
            if not math.isfinite(last_gradient):
                raise ValueError("Training gradient became nonfinite")
            optimizer.step()
            if step == 1 or step % 100 == 0 or step == steps:
                record(step)
        torch.save({"schema": SCHEMA, "arm": arm, "seed": seed, "step": steps,
                    "selection_source": "fixed_registered_last_step", "model_state_dict": _state(model),
                    "model_config": {"hidden": args.hidden, "layers": args.layers},
                    "data_identity": data.identity, "sample_identity": sample_plan["identity"]}, folder / "last.pt")
        primary = _evaluation(model, data, eval_pools, arm, args.device)
        saved = torch.load(folder / "best.pt", map_location=args.device, weights_only=True)
        best_model = make_model(arm, args.hidden, args.layers).to(args.device)
        best_model.load_state_dict(saved["model_state_dict"])
        secondary = _evaluation(best_model, data, eval_pools, arm, args.device)
        reference_step = max(0, steps - 200)
        older = min(history, key=lambda row: abs(row["step"] - reference_step))["objective"]
        latest = history[-1]["objective"]
        report = {**config, "status": "complete", "parameter_count": sum(p.numel() for p in model.parameters()),
            "best_step": best_step, "best_objective": best, "last_objective": latest,
            "last_200_relative_improvement": (older-latest) / max(abs(older), 1e-12),
            "history_rows": len(history), "seconds": round(time.monotonic()-begun, 3),
            "train_rows": len(train_rows), "train_cases": len(set(map(str, data.row_cases[train_rows]))),
            "validation_rows_used_for_training": 0,
            "original_validation_forward_evaluated": bool(allow_validation),
            "primary_checkpoint": "last.pt", "primary": primary,
            "secondary_checkpoint": "best.pt", "secondary": secondary,
            "last_sha256": digest(folder / "last.pt"), "best_sha256": digest(folder / "best.pt")}
        write_json(folder / "report.json", report)
        return report
    finally:
        telemetry.finish()


def _metric(report, pool, group, family="learned", axis="obj"):
    return report["primary"][pool]["H1"][family][group]["case_equal"].get(axis + "_mm")


def common_gain(core_reports, candidate, baseline):
    passing = {}
    for prefix in (1, 2, 3):
        seeds = []
        details = []
        for seed in (0, 1, 2):
            c, b = core_reports[(prefix, seed, candidate)], core_reports[(prefix, seed, baseline)]
            cs, bs = _metric(c, "fit", "stationary"), _metric(b, "fit", "stationary")
            cm, bm = _metric(c, "fit", "moving"), _metric(b, "fit", "moving")
            valid = all(v is not None for v in (cs, bs, cm, bm))
            passed = bool(valid and bs-cs >= 3. and (bs-cs)/max(bs, 1e-12) >= .30 and cm-bm <= 5.)
            details.append({"seed": seed, "candidate_stationary_mm": cs, "baseline_stationary_mm": bs,
                            "candidate_moving_mm": cm, "baseline_moving_mm": bm, "passed": passed})
            if passed:
                seeds.append(seed)
        passing[prefix] = {"passing_seeds": seeds, "details": details, "passed": len(seeds) >= 2}
    return {"prefixes": passing, "passed": sum(v["passed"] for v in passing.values()) >= 2}


def choose_branch(core_reports):
    c_vs_b = common_gain(core_reports, "C_object_h1", "B_joint_h1")
    b_vs_a = common_gain(core_reports, "B_joint_h1", "A_joint_h1_h8")
    if c_vs_b["passed"]:
        chosen, reason = "3B", "C versus B meets the preregistered common stable gain"
    elif b_vs_a["passed"]:
        chosen, reason = "3A", "B versus A meets the preregistered common stable gain"
    else:
        evidence = []
        for arm in ("B_joint_h1", "C_object_h1"):
            report = core_reports[(1, 0, arm)]
            stationary, moving = _metric(report, "fit", "stationary"), _metric(report, "fit", "moving")
            learns = report["last_200_relative_improvement"] > .10
            qualifies = learns and ((stationary is not None and stationary > 2.) or
                                    (moving is not None and moving > 20.))
            evidence.append({"arm": arm, "stationary_mm": stationary, "moving_mm": moving,
                             "last_200_relative_improvement": report["last_200_relative_improvement"],
                             "qualifies": qualifies})
        if any(row["qualifies"] for row in evidence):
            chosen, reason = "3C", "case01 underfit trigger meets the preregistered threshold"
        else:
            chosen, reason = None, "No registered conditional branch qualifies"
        return {"schema": SCHEMA, "chosen_branch": chosen, "reason": reason,
                "priority": ["3B", "3A", "3C"], "C_vs_B": c_vs_b, "B_vs_A": b_vs_a,
                "underfit_trigger": evidence, "original_validation_consulted": False}
    return {"schema": SCHEMA, "chosen_branch": chosen, "reason": reason,
            "priority": ["3B", "3A", "3C"], "C_vs_B": c_vs_b, "B_vs_A": b_vs_a,
            "original_validation_consulted": False}


def create_manifest(args, data):
    out = Path(args.out_dir)
    if out.exists():
        raise ValueError("Run directory already exists")
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    for key, expected in (("data_identity", data.identity), ("merged_sha256", data.source_hashes["data_sha256"]),
                          ("case_plan_sha256", data.case_plan_sha256)):
        if spec["inputs"].get(key) != expected:
            raise ValueError(f"Workpack and actual input differ: {key}")
    cohort, plans = motion_fit.validate_cohort(data, args.cohort)
    expected_uids = spec["inputs"]["fit_episode_uids"]
    actual_uids = [entry["episode_uid"] for entry in cohort["selected"]]
    if actual_uids != expected_uids or cohort["cohort_identity"] != spec["inputs"]["cohort_identity"]:
        raise ValueError("Motion cohort differs from the registered workpack")
    groups, folds = make_inner_folds(data)
    out.mkdir(parents=True)
    (out / "plans").mkdir()
    for index, plan in enumerate(plans, 1):
        shutil.copy2(plan, out / "plans" / f"case-{index:02d}.json")
    shutil.copy2(args.spec, out / "WM_INVESTIGATION_PLAN_20261102.json")
    entries = [{"prefix": prefix, "seed": seed, "arm": arm, "status": "pending"}
               for prefix in (1, 2, 3) for seed in (0, 1, 2) for arm in ARMS]
    manifest = {"schema": SCHEMA, "status": "planned", "scope": SCOPE,
        "data_identity": data.identity, "source_hashes": data.source_hashes,
        "cohort_identity": cohort["cohort_identity"], "fit_episode_uids": actual_uids,
        "groups": groups, "folds": folds,
        "original_validation_cases": sorted(set(map(str, data.row_cases[data.val_rows]))),
        "original_validation_used_for_phase_decisions": False,
        "sealed_init_range": [40, 49], "core_entries": entries,
        "inputs": {name: str(Path(getattr(args, name)).resolve()) for name in
                   ("data", "scheme", "case_plan", "reference_checkpoint", "cohort", "spec")},
        "source_sha256": {name: source_digest(Path(__file__).with_name(name)) for name in
            ("wm_objective_isolation.py", "constrained_fit_core.py", "world_model.py", "motion_fit.py")}}
    write_json(out / "run_manifest.json", manifest)
    return manifest


def load_run(args):
    root = Path(args.run_dir)
    manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
    inputs = manifest["inputs"]
    data = load_fit_data(inputs["data"], inputs["scheme"], inputs["case_plan"], inputs["reference_checkpoint"])
    if data.identity != manifest["data_identity"] or data.source_hashes != manifest["source_hashes"]:
        raise ValueError("Run inputs changed after planning")
    return root, manifest, data


def run_core(args):
    root, manifest, data = load_run(args)
    reports = {}
    summary_path = root / "core_summary.json"
    summary = {"schema": SCHEMA, "status": "running", "logical_entries": 27, "complete": 0,
               "failed": 0, "original_validation_forward_evaluated": False, "entries": []}
    write_json(summary_path, summary)
    for prefix in (1, 2, 3):
        plan = json.loads((root / "plans" / f"case-{prefix:02d}.json").read_text(encoding="utf-8"))
        fit_rows = validate_plan(data, plan)
        starts = eligible_starts(data, fit_rows, 8)
        fit_case = str(data.row_cases[fit_rows[0]])
        other = data.train_rows[data.row_cases[data.train_rows] != fit_case]
        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            initial = _state(make_model("A_joint_h1_h8", args.hidden, args.layers))
            samples = make_sample_plan(data, fit_rows, starts, steps=1000, batch_size=args.batch_size, seed=seed)
            for arm in ARMS:
                folder = root / "core" / f"prefix-{prefix:02d}" / f"seed-{seed}" / arm
                try:
                    report = train_entry(data, arm=arm, seed=seed, train_rows=fit_rows,
                        sample_plan=samples, eval_pools={"fit": fit_rows, "other_train": other},
                        folder=folder, args=args, initial_state=initial, steps=1000)
                    reports[(prefix, seed, arm)] = report
                    summary["entries"].append({"prefix": prefix, "seed": seed, "arm": arm,
                        "status": "complete", "report": str(folder.relative_to(root) / "report.json")})
                    summary["complete"] += 1
                except BaseException as exc:
                    summary["failed"] += 1
                    summary["entries"].append({"prefix": prefix, "seed": seed, "arm": arm,
                        "status": "failed", "error_type": type(exc).__name__})
                    summary["status"] = "failed"
                    write_json(summary_path, summary)
                    raise
                write_json(summary_path, summary)
    # Re-load reports from disk so branch logic uses serialized evidence only.
    reports = {(p, s, a): json.loads((root / "core" / f"prefix-{p:02d}" / f"seed-{s}" / a / "report.json").read_text())
               for p in (1, 2, 3) for s in (0, 1, 2) for a in ARMS}
    decision = choose_branch(reports)
    write_json(root / "branch_decision.json", decision)
    summary["status"] = "complete"
    summary["branch_decision"] = decision["chosen_branch"]
    write_json(summary_path, summary)
    return decision


def _fold_screen(branch, reports):
    candidate = "D_split_h1" if branch == "3B" else "B_joint_h1"
    rows, passed = [], True
    for fold in ("fold0", "fold1"):
        base, cand = reports[(fold, "A_joint_h1_h8")], reports[(fold, candidate)]
        checks = {}
        for horizon in ("H1", "H8"):
            for group in ("moving", "stationary"):
                c = cand["primary"]["development"][horizon]["learned"][group]["case_equal"]
                a = base["primary"]["development"][horizon]["learned"][group]["case_equal"]
                p = base["primary"]["development"][horizon]["persistence"][group]["case_equal"]
                checks[f"{horizon}_{group}"] = {"candidate": c, "A": a, "persistence": p,
                    "windows": cand["primary"]["development"][horizon]["learned"][group]["windows"]}
        h1s, h1m = checks["H1_stationary"], checks["H1_moving"]
        metrics_ready = all(row["candidate"].get("obj_mm") is not None and row["A"].get("obj_mm") is not None
                            and row["persistence"].get("obj_mm") is not None for row in checks.values())
        enough = all(row["candidate"].get("cases", 0) >= 2 and row["windows"] >= 16 for row in (h1s, h1m))
        fold_pass = bool(metrics_ready and enough
            and h1s["candidate"]["obj_mm"] <= h1s["persistence"]["obj_mm"] + 2.
            and h1s["A"]["obj_mm"] - h1s["candidate"]["obj_mm"] >= 2.
            and h1m["persistence"]["obj_mm"] - h1m["candidate"]["obj_mm"] >= max(5., .10*h1m["persistence"]["obj_mm"])
            and h1m["A"]["obj_mm"] - h1m["candidate"]["obj_mm"] >= max(2., .05*h1m["A"]["obj_mm"])
            and checks["H1_stationary"]["candidate"]["eef_mm"] - checks["H1_stationary"]["A"]["eef_mm"] <= 5.
            and checks["H1_moving"]["candidate"]["eef_mm"] - checks["H1_moving"]["A"]["eef_mm"] <= 5.
            and checks["H8_stationary"]["candidate"]["eef_mm"] - checks["H8_stationary"]["A"]["eef_mm"] <= 10.
            and checks["H8_moving"]["candidate"]["eef_mm"] - checks["H8_moving"]["A"]["eef_mm"] <= 10.
            and checks["H8_moving"]["candidate"]["obj_mm"] - checks["H8_moving"]["A"]["obj_mm"] <= 5.
            and checks["H8_stationary"]["candidate"]["obj_mm"] <= checks["H8_stationary"]["A"]["obj_mm"])
        rows.append({"fold": fold, "passed": fold_pass, "metrics_ready": metrics_ready,
                     "minimum_evidence": enough, "metrics": checks})
        passed = passed and fold_pass
    return {"candidate": candidate, "passed": passed, "folds": rows,
            "original_validation_consulted": False}


def run_branch(args):
    root, manifest, data = load_run(args)
    decision = json.loads((root / "branch_decision.json").read_text())
    branch = decision["chosen_branch"]
    summary = {"schema": SCHEMA, "status": "running", "branch": branch,
               "original_validation_forward_evaluated": False, "entries": []}
    if branch is None:
        summary.update(status="skipped", reason="No registered branch qualified")
        write_json(root / "branch_summary.json", summary)
        return summary
    reports = {}
    if branch in ("3A", "3B"):
        arms = ARMS if branch == "3A" else ("A_joint_h1_h8", "B_joint_h1", "D_split_h1")
        for fold, pools in manifest["folds"].items():
            train = rows_for_cases(data, pools["train_cases"])
            development = rows_for_cases(data, pools["development_cases"])
            starts = eligible_starts(data, train, 8)
            samples = make_sample_plan(data, train, starts, steps=1000, batch_size=args.batch_size,
                                       seed=0, case_balanced=True)
            torch.manual_seed(0)
            shared = _state(make_model("A_joint_h1_h8", args.hidden, args.layers))
            for arm in arms:
                initial = shared if arm != "D_split_h1" else None
                folder = root / "branch" / branch / fold / arm
                report = train_entry(data, arm=arm, seed=0, train_rows=train, sample_plan=samples,
                    eval_pools={"train": train, "development": development}, folder=folder,
                    args=args, initial_state=initial, steps=1000, case_balanced=True)
                reports[(fold, arm)] = report
                summary["entries"].append({"fold": fold, "arm": arm, "status": "complete",
                                            "report": str(folder.relative_to(root) / "report.json")})
                write_json(root / "branch_summary.json", summary)
        screen = _fold_screen(branch, reports)
        write_json(root / "fold_screen.json", screen)
        summary["fold_screen_passed"] = screen["passed"]
        summary["shared_candidate"] = screen["candidate"] if screen["passed"] else None
    else:
        plan = json.loads((root / "plans" / "case-01.json").read_text())
        train = validate_plan(data, plan)
        other = data.train_rows[data.row_cases[data.train_rows] != data.row_cases[train[0]]]
        starts = eligible_starts(data, train, 8)
        for seed in (0, 1, 2):
            samples = make_sample_plan(data, train, starts, steps=5000, batch_size=args.batch_size, seed=seed)
            torch.manual_seed(seed)
            shared = _state(make_model("A_joint_h1_h8", args.hidden, args.layers))
            for arm in ("B_joint_h1", "C_object_h1"):
                folder = root / "branch" / branch / f"seed-{seed}" / arm
                report = train_entry(data, arm=arm, seed=seed, train_rows=train, sample_plan=samples,
                    eval_pools={"fit": train, "other_train": other}, folder=folder,
                    args=args, initial_state=shared, steps=5000)
                summary["entries"].append({"seed": seed, "arm": arm, "status": "complete",
                                            "report": str(folder.relative_to(root) / "report.json")})
                write_json(root / "branch_summary.json", summary)
        summary["fold_screen_passed"] = False
        summary["shared_candidate"] = None
    summary["status"] = "complete"
    write_json(root / "branch_summary.json", summary)
    return summary


def run_shared(args):
    root, manifest, data = load_run(args)
    branch = json.loads((root / "branch_summary.json").read_text())
    candidate = branch.get("shared_candidate")
    summary = {"schema": SCHEMA, "status": "running", "candidate": candidate, "entries": []}
    if candidate is None:
        summary.update(status="skipped", reason="No full-state candidate passed both frozen TRAIN folds",
                       original_validation_forward_evaluated=False)
        write_json(root / "shared_summary.json", summary)
        return summary
    train = data.train_rows
    starts = eligible_starts(data, train, 8)
    samples = make_sample_plan(data, train, starts, steps=3000, batch_size=args.batch_size,
                               seed=0, case_balanced=True)
    torch.manual_seed(0)
    shared = _state(make_model("A_joint_h1_h8", args.hidden, args.layers))
    for arm in ("A_joint_h1_h8", candidate):
        folder = root / "shared" / arm
        report = train_entry(data, arm=arm, seed=0, train_rows=train, sample_plan=samples,
            eval_pools={"train": train, "validation": data.val_rows}, folder=folder,
            args=args, initial_state=shared if arm != "D_split_h1" else None,
            steps=3000, case_balanced=True, allow_validation=True)
        summary["entries"].append({"arm": arm, "status": "complete",
                                    "report": str(folder.relative_to(root) / "report.json")})
        write_json(root / "shared_summary.json", summary)
    summary.update(status="complete", original_validation_forward_evaluated=True,
                   selection_on_original_validation=False)
    write_json(root / "shared_summary.json", summary)
    return summary


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    for name in ("data", "scheme", "case-plan", "reference-checkpoint", "cohort", "spec", "out-dir"):
        plan.add_argument("--" + name, required=True)
    for name in ("run-core", "run-branch", "run-shared", "run-all"):
        sub = commands.add_parser(name)
        sub.add_argument("--run-dir", required=True)
        sub.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        sub.add_argument("--batch-size", type=int, default=128)
        sub.add_argument("--hidden", type=int, default=128)
        sub.add_argument("--layers", type=int, default=2)
        sub.add_argument("--lr", type=float, default=1e-3)
        sub.add_argument("--threads", type=int, default=4)
        sub.add_argument("--wandb-project")
        sub.add_argument("--wandb-entity", default="zhy1780-university-of-electronic-science-and-technology-")
        sub.add_argument("--wandb-api-key-file")
    return ap


def validate_runtime(args):
    if args.command == "plan":
        return
    if (args.batch_size, args.hidden, args.layers, args.lr) != (128, 128, 2, 1e-3):
        raise ValueError("The registered batch/model/optimizer configuration cannot be changed")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("Requested ROCm/CUDA device is unavailable")
    if not 1 <= args.threads <= 64:
        raise ValueError("threads must be in 1..64")


def main(argv=None):
    args = parser().parse_args(argv)
    validate_runtime(args)
    if args.command == "plan":
        data = load_fit_data(args.data, args.scheme, args.case_plan, args.reference_checkpoint)
        create_manifest(args, data)
        print(f"[plan] frozen -> {args.out_dir}")
        return 0
    torch.set_num_threads(args.threads)
    if args.command in ("run-core", "run-all"):
        run_core(args)
    if args.command in ("run-branch", "run-all"):
        run_branch(args)
    if args.command in ("run-shared", "run-all"):
        run_shared(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
