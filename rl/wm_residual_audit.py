#!/usr/bin/env python3
"""Causal residual and TRAIN-only nearest-neighbor audit for frozen WM probes."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from constrained_fit_core import (ContextResidual, eligible_starts, load_fit_data,
                                  rollout_tensors, validate_plan)
import motion_fit
from wm_objective_isolation import encoded, make_inner_folds, rows_for_cases
import world_model as wm


SCHEMA = "jevbot-wm-residual-audit-v1"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded(value))


def residual_decomposition(errors, valid=None):
    errors = np.asarray(errors, np.float64)
    if errors.ndim != 2 or errors.shape[1] != 3:
        raise ValueError("Residuals must be [N,3]")
    valid = np.ones(len(errors), bool) if valid is None else np.asarray(valid, bool)
    valid &= np.isfinite(errors).all(axis=1)
    if not valid.any():
        return {"windows": 0, "mean_vector_mm": None, "axis_rms_mm": None,
                "rms_3d_mm": None, "demeaned_rms_3d_mm": None,
                "bias_fraction": None, "identity_error_m2": None}
    values = errors[valid]
    mean = values.mean(axis=0)
    axis_mse = np.mean(values ** 2, axis=0)
    total_mse = float(axis_mse.sum())
    bias_sq = float(np.sum(mean ** 2))
    variance = float(np.mean(np.sum((values-mean) ** 2, axis=1)))
    return {"windows": int(len(values)), "mean_vector_mm": (mean*1000).tolist(),
            "axis_rms_mm": (np.sqrt(axis_mse)*1000).tolist(),
            "rms_3d_mm": math.sqrt(total_mse)*1000,
            "demeaned_rms_3d_mm": math.sqrt(max(variance, 0))*1000,
            "bias_fraction": bias_sq/total_mse if total_mse > 0 else 0.,
            "bias_norm_mm": math.sqrt(bias_sq)*1000,
            "identity_error_m2": abs(total_mse-bias_sq-variance)}


def false_motion_rates(predicted_delta, actual_delta, valid=None, stationary_mm=1.):
    predicted_delta, actual_delta = np.asarray(predicted_delta), np.asarray(actual_delta)
    valid = np.ones(len(predicted_delta), bool) if valid is None else np.asarray(valid, bool)
    stationary = valid & (np.linalg.norm(actual_delta, axis=1)*1000 <= stationary_mm)
    magnitude = np.linalg.norm(predicted_delta, axis=1)*1000
    return {"stationary_windows": int(stationary.sum()),
            **{f"predicted_over_{threshold}mm": (None if not stationary.any() else
                float((magnitude[stationary] > threshold).mean())) for threshold in (1, 5, 10)}}


def causal_object_delta(data):
    out = np.zeros((len(data.S), 3), np.float32)
    valid = np.zeros(len(data.S), bool)
    for row in range(1, len(data.S)):
        if data.eids[row] != data.eids[row-1] or data.D[row-1]:
            continue
        if not np.allclose(data.S2[row-1], data.S[row], rtol=1e-5, atol=1e-6):
            continue
        if (data.M[row-1, 7:10] > .5).all() and (data.M[row, 7:10] > .5).all():
            out[row] = data.S2[row-1, 7:10] - data.S[row-1, 7:10]
            valid[row] = True
    return out, valid


def _group_stats(errors, predicted, actual, data, rows, raw):
    rows = np.asarray(rows, np.int64)
    readable = (data.M[rows, 7:10] > .5).all(axis=1)
    actual_norm = np.linalg.norm(actual, axis=1)*1000
    phase_names = {0: "initial", 1: "perturb", 2: "recovery"}
    contact = np.asarray(raw.get("contact_flags", np.zeros(len(data.S), bool))).astype(bool)[rows]
    contact_valid = np.asarray(raw.get("contact_valid", np.zeros(len(data.S), bool))).astype(bool)[rows]
    distance = np.linalg.norm(data.S[rows, :3]-data.S[rows, 7:10], axis=1)*1000
    labels = {
        "all": np.ones(len(rows), bool),
        "motion/moving": actual_norm > 1.,
        "motion/stationary": actual_norm <= 1.,
        **{f"phase/{name}": data.phase[rows] == value for value, name in phase_names.items()},
        "contact/current": contact & contact_valid,
        "contact/no_current": (~contact) & contact_valid,
        "contact/missing": ~contact_valid,
        "gripper_state/open": data.S[rows, 6] > .5,
        "gripper_state/closed": data.S[rows, 6] <= .5,
        **{f"gripper_command/{value}": np.isclose(data.A[rows, 6], value) for value in (-1., 0., 1.)},
        "eef_object_distance/lt50mm": distance < 50.,
        "eef_object_distance/50to100mm": (distance >= 50.) & (distance < 100.),
        "eef_object_distance/ge100mm": distance >= 100.,
    }
    result = {}
    for name, selected in labels.items():
        valid = selected & readable
        stats = residual_decomposition(errors, valid)
        stats.update({"rollouts": int(len(np.unique(data.eids[rows[valid]]))),
                      "cases": int(len(np.unique(data.row_cases[rows[valid]]))),
                      "missing_windows": int((selected & ~readable).sum())})
        if name == "motion/stationary":
            stats["false_motion"] = false_motion_rates(predicted, actual, valid)
        result[name] = stats
    return result


def predict_h1(model, data, rows, device):
    rows = np.asarray(rows, np.int64)
    with torch.no_grad():
        delta = model(torch.as_tensor(data.S[rows], device=device),
                      torch.as_tensor(data.A[rows], device=device),
                      torch.empty((len(rows), 0), device=device)).cpu().numpy()
    actual = data.S2[rows]-data.S[rows]
    return delta[:, 7:10], actual[:, 7:10], delta[:, 7:10]-actual[:, 7:10]


def baseline_metrics(data, rows, mean_delta):
    rows = np.asarray(rows, np.int64)
    causal, causal_valid = causal_object_delta(data)
    output = {}
    for horizon in (1, 8):
        starts = eligible_starts(data, rows, horizon)
        indices = starts[:, None] + np.arange(horizon)[None, :]
        truth = data.S2[indices[:, -1], 7:10]
        initial = data.S[starts, 7:10]
        valid = (data.M[indices, 7:10] > .5).all(axis=(1, 2))
        predictions = {
            "persistence": initial,
            "train_mean_object_delta": initial + horizon*np.asarray(mean_delta)[None, :],
            "initial_causal_delta_extrapolation": initial + horizon*causal[starts],
        }
        output[f"H{horizon}"] = {}
        for name, pred in predictions.items():
            selected = valid & (causal_valid[starts] if name == "initial_causal_delta_extrapolation" else True)
            output[f"H{horizon}"][name] = residual_decomposition(pred-truth, selected)
    return output


def nearest_neighbor_audit(data, raw_actions, folds, k_values=(1, 5)):
    """Exact-action, case-excluded TRAIN-fold consistency; no relaxed fallback."""
    causal, causal_valid = causal_object_delta(data)
    outputs = []
    for fold, pools in folds.items():
        training = rows_for_cases(data, pools["train_cases"])
        queries = rows_for_cases(data, pools["development_cases"])
        readable_train = (data.M[training, :10] > .5).all(1)
        training = training[readable_train]
        action_map = {}
        for row in training:
            action_map.setdefault(tuple(map(int, raw_actions[row])), []).append(int(row))
        for feature_name in ("state", "state_plus_causal_object_delta"):
            base_features = data.S[:, :10].astype(np.float64)
            if feature_name.endswith("delta"):
                base_features = np.concatenate((base_features, causal.astype(np.float64)), axis=1)
            mean = base_features[training].mean(axis=0)
            std = base_features[training].std(axis=0)
            keep = std > 1e-12
            normalized = (base_features[:, keep]-mean[keep])/std[keep]
            by_k = {k: [] for k in k_values}
            physical = {k: [] for k in k_values}
            attempted = eligible = 0
            for query in queries:
                attempted += 1
                if not (data.M[query, :10] > .5).all() or (feature_name.endswith("delta") and not causal_valid[query]):
                    continue
                candidates = np.asarray(action_map.get(tuple(map(int, raw_actions[query])), []), np.int64)
                candidates = candidates[data.row_cases[candidates] != data.row_cases[query]]
                if feature_name.endswith("delta"):
                    candidates = candidates[causal_valid[candidates]]
                if not len(candidates):
                    continue
                eligible += 1
                distances = np.linalg.norm(normalized[candidates]-normalized[query], axis=1)
                order = candidates[np.argsort(distances, kind="stable")]
                actual = data.S2[:, 7:10]-data.S[:, 7:10]
                for k in k_values:
                    if len(order) < k:
                        continue
                    neighbors = order[:k]
                    estimate = actual[neighbors].mean(axis=0)
                    by_k[k].append(np.linalg.norm(estimate-actual[query])*1000)
                    physical[k].append(float(np.linalg.norm(data.S[neighbors, :10]-data.S[query, :10], axis=1).mean()))
            for k in k_values:
                values = np.asarray(by_k[k], float)
                outputs.append({"fold": fold, "features": feature_name, "k": k,
                    "status": "ready" if len(values) else "not_ready",
                    "action_match": "exact_all7_indices", "relaxed_matching_used": False,
                    "attempted_queries": attempted, "queries_with_any_exact_neighbor": eligible,
                    "scored_queries": int(len(values)),
                    "object_delta_disagreement_rms_mm": (None if not len(values) else float(np.sqrt(np.mean(values**2)))),
                    "object_delta_disagreement_mean_mm": (None if not len(values) else float(values.mean())),
                    "mean_physical_state_distance": (None if not physical[k] else float(np.mean(physical[k])))})
    return outputs


def load_probe(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    config = checkpoint.get("model_config", {})
    if config.get("context") != "none":
        raise ValueError("Residual audit expects the registered no-context motion probe")
    model = ContextResidual("none", hidden=config["hidden"], layers=config["layers"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def save_plots(out, window_rows, neighbor_rows):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise RuntimeError("matplotlib is required for the registered residual figures") from exc
    errors = np.asarray([row["object_error_mm"] for row in window_rows], float)
    movement = np.asarray([row["actual_object_delta_mm"] for row in window_rows], float)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(errors, bins=40); axes[0].set_xlabel("H1 Object residual norm (mm)")
    axes[0].set_ylabel("windows")
    axes[1].scatter(movement, errors, s=5, alpha=.35); axes[1].set_xlabel("actual Object delta (mm)")
    axes[1].set_ylabel("H1 Object residual norm (mm)")
    figure.tight_layout(); figure.savefig(out / "residual_hist_scatter.png", dpi=160); plt.close(figure)
    ready = [row for row in neighbor_rows if row["status"] == "ready"]
    figure, ax = plt.subplots(figsize=(8, 4))
    if ready:
        labels = [f"{r['fold']}\n{r['features']}\nk={r['k']}" for r in ready]
        values = [r["object_delta_disagreement_rms_mm"] for r in ready]
        ax.bar(np.arange(len(values)), values); ax.set_xticks(np.arange(len(values)), labels, rotation=35, ha="right")
    ax.set_ylabel("Object-delta disagreement RMS (mm)")
    figure.tight_layout(); figure.savefig(out / "neighbor_consistency.png", dpi=160); plt.close(figure)


def run(args):
    out = Path(args.out_dir)
    if out.exists():
        raise ValueError("Residual audit output already exists")
    data = load_fit_data(args.data, args.scheme, args.case_plan, args.reference_checkpoint)
    cohort, plans = motion_fit.validate_cohort(data, args.cohort)
    groups, folds = make_inner_folds(data)
    raw = wm.read_arrays(args.data)
    raw_actions = np.asarray(raw["actions"])
    if raw_actions.dtype.kind not in "iu":
        raise ValueError("Nearest-neighbor audit requires exact integer action indices")
    out.mkdir(parents=True)
    window_rows, cases = [], []
    all_train = data.train_rows
    train_valid = (data.M[all_train, 7:10] > .5).all(1)
    mean_delta = (data.S2[all_train[train_valid], 7:10]-data.S[all_train[train_valid], 7:10]).mean(axis=0)
    for index, (entry, plan_path) in enumerate(zip(cohort["selected"], plans), 1):
        plan = json.loads(Path(plan_path).read_text())
        fit = validate_plan(data, plan)
        other = data.train_rows[data.row_cases[data.train_rows] != entry["case_uid"]]
        checkpoint = Path(args.motion_run_dir) / f"case-{index:02d}" / "none-seed0" / "best.pt"
        model, metadata = load_probe(checkpoint, args.device)
        pools = {"fit": fit, "other_train": other}
        case_result = {"case_index": index, "episode_uid": entry["episode_uid"],
                       "case_uid": entry["case_uid"], "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                       "checkpoint_best_step": metadata.get("best_step"), "pools": {}}
        for pool_name, rows in pools.items():
            predicted, actual, errors = predict_h1(model, data, rows, args.device)
            group = _group_stats(errors, predicted, actual, data, rows, raw)
            case_result["pools"][pool_name] = {"groups": group,
                "baselines": baseline_metrics(data, rows, mean_delta)}
            for row, pred, truth, error in zip(rows, predicted, actual, errors):
                window_rows.append({"case_index": index, "pool": pool_name, "row": int(row),
                    "episode_uid": str(data.episode_uids[data.eids[row]]), "case_uid": str(data.row_cases[row]),
                    "actual_object_delta_mm": float(np.linalg.norm(truth)*1000),
                    "predicted_object_delta_mm": float(np.linalg.norm(pred)*1000),
                    "object_error_mm": float(np.linalg.norm(error)*1000)})
        cases.append(case_result)
    neighbors = nearest_neighbor_audit(data, raw_actions, folds)
    with (out / "window_residuals.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(window_rows[0])); writer.writeheader(); writer.writerows(window_rows)
    with (out / "nearest_neighbor.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(neighbors[0])); writer.writeheader(); writer.writerows(neighbors)
    save_plots(out, window_rows, neighbors)
    report = {"schema": SCHEMA, "scope": "fit and other TRAIN only; no new original-validation forward scoring",
        "status": "complete", "data_identity": data.identity, "cohort_identity": cohort["cohort_identity"],
        "groups": groups, "folds": folds, "current_contact_only": True,
        "object_movement_threshold_mm": 1., "train_mean_object_delta_mm": (mean_delta*1000).tolist(),
        "cases": cases, "nearest_neighbor": neighbors,
        "original_validation_forward_evaluated": False,
        "artifacts": ["window_residuals.csv", "nearest_neighbor.csv", "residual_hist_scatter.png", "neighbor_consistency.png"]}
    write_json(out / "report.json", report)
    return report


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "scheme", "case-plan", "reference-checkpoint", "cohort", "motion-run-dir", "out-dir"):
        ap.add_argument("--" + name, required=True)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    return ap


def main(argv=None):
    args = parser().parse_args(argv)
    if not 1 <= args.threads <= 64:
        raise ValueError("threads must be in 1..64")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("Requested ROCm/CUDA device is unavailable")
    torch.set_num_threads(args.threads)
    run(args)
    print(f"[audit] complete -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
