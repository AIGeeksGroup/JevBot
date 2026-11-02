"""TRAIN-only, paired Object-H1 models; no full-state or policy rollout API.

Features are S13 + current physical A7 + causal per-decision state delta7.
Only observed TRAIN feature values are normalized. Targets stay raw metres.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import torch
from torch import nn

from wm_objective_isolation import make_inner_folds

PLAN_SCHEMA = "jevbot-object-h1-fold-plan-v1"
FEATURE_CONTRACT = "object_h1_S13_A7_causal_delta7_train_observed_v1"
ARMS = ("zero_history", "causal_delta")
DELTA_INDICES = np.asarray([0, 1, 2, 6, 7, 8, 9])


def _rows(data, rows, *, train_only=True):
    rows = np.asarray(rows)
    if (rows.ndim != 1 or rows.dtype.kind not in "iu" or len(np.unique(rows)) != len(rows)
            or (len(rows) and (rows.min() < 0 or rows.max() >= len(data.S)))):
        raise ValueError("Rows must be unique in-range integer indices")
    rows = rows.astype(np.int64)
    if train_only and not np.isin(rows, data.train_rows).all():
        raise ValueError("Object-H1 diagnostics may use original TRAIN cases only")
    return rows


def fold_plan(data):
    groups, folds = make_inner_folds(data, expected=16)
    return {"schema": PLAN_SCHEMA, "diagnostic_only": True,
            "gate_status": "not_evaluated", "bptt_started": False,
            "data_identity": data.identity, "source_hashes": dict(data.source_hashes),
            "case_plan_sha256": data.case_plan_sha256,
            "groups": groups, "folds": folds,
            "original_validation_cases": sorted(set(map(str, data.row_cases[data.val_rows]))),
            "feature_contract": FEATURE_CONTRACT}


def validate_fold_plan(data, plan):
    if not isinstance(plan, dict) or plan != fold_plan(data):
        raise ValueError("Frozen Object-H1 folds, source identity or scope differ")


def fold_rows(data, plan, fold):
    validate_fold_plan(data, plan)
    if fold not in plan["folds"]:
        raise ValueError("Unknown frozen fold")
    membership = plan["folds"][fold]
    original = _rows(data, data.train_rows)
    train = original[np.isin(data.row_cases[original], membership["train_cases"])]
    development = original[np.isin(data.row_cases[original], membership["development_cases"])]
    if not len(train) or not len(development) or set(data.row_cases[train]) & set(data.row_cases[development]):
        raise ValueError("TRAIN fold is empty or shares physical cases")
    return train, development


def causal_delta(data):
    """Observed S[t]-S[t-1], with component validity; never S2[t]-S[t].

    Same-case resets are still episode resets. A broken observable state chain
    invalidates history, and S2[t-1] is used only to verify the already past chain.
    """
    n = len(data.S)
    context = np.zeros((n, 7), np.float32)
    valid = np.zeros((n, 7), bool)
    for row in range(1, n):
        if data.eids[row] != data.eids[row - 1] or data.D[row - 1]:
            continue
        observed = (data.next_masks[row - 1] > .5) & (data.state_masks[row] > .5)
        observed &= np.isfinite(data.S2[row - 1]) & np.isfinite(data.S[row])
        if not observed.any() or not np.allclose(data.S2[row - 1, observed], data.S[row, observed],
                                                rtol=1e-5, atol=1e-6):
            continue
        ok = ((data.state_masks[row, DELTA_INDICES] > .5)
              & (data.state_masks[row - 1, DELTA_INDICES] > .5)
              & (data.next_masks[row - 1, DELTA_INDICES] > .5))
        values = (data.S[row, DELTA_INDICES].astype(np.float64)
                  - data.S[row - 1, DELTA_INDICES].astype(np.float64))
        ok &= np.isfinite(values)
        context[row] = np.where(ok, values, 0)
        valid[row] = ok
    return context, valid


def _features(data):
    context, history_valid = causal_delta(data)
    values = np.concatenate([data.S, data.A, context], axis=1).astype(np.float64)
    valid = np.concatenate([data.state_masks > .5, np.isfinite(data.A), history_valid], axis=1)
    valid &= np.isfinite(values)
    return values, valid


def fit_normalizer(data, train_rows):
    rows = _rows(data, train_rows)
    if not len(rows):
        raise ValueError("Feature normalization needs TRAIN rows")
    values, valid = _features(data)
    means = np.zeros(27, np.float64)
    scales = np.ones(27, np.float64)
    counts = valid[rows].sum(axis=0)
    constants = []
    for dimension in range(27):
        observed = values[rows, dimension][valid[rows, dimension]]
        if len(observed):
            means[dimension] = observed.mean()
            deviation = observed.std(ddof=0)
            if deviation >= 1e-6:
                scales[dimension] = deviation
            else:
                constants.append(dimension)
        else:
            constants.append(dimension)
    return {"feature_contract": FEATURE_CONTRACT, "data_identity": data.identity,
            "mean": means.tolist(), "scale": scales.tolist(), "observed_counts": counts.tolist(),
            "constant_dimensions": constants, "std_floor": 1e-6,
            "train_cases": sorted(set(map(str, data.row_cases[rows]))), "train_rows": len(rows),
            "target_normalized": False, "target_units": "raw_Object_delta_metres"}


def transform_features(data, rows, arm, normalizer):
    rows = _rows(data, rows)
    if arm not in ARMS:
        raise ValueError("Unknown Object-H1 arm")
    mean = np.asarray(normalizer.get("mean"), np.float64)
    scale = np.asarray(normalizer.get("scale"), np.float64)
    if (normalizer.get("feature_contract") != FEATURE_CONTRACT
            or normalizer.get("data_identity") != data.identity
            or normalizer.get("target_normalized") is not False
            or mean.shape != (27,) or scale.shape != (27,)
            or not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any()):
        raise ValueError("Object-H1 feature normalization contract differs")
    values, valid = _features(data)
    selected = np.where(valid[rows], values[rows], mean)
    transformed = np.where(valid[rows], (selected - mean) / scale, 0).astype(np.float32)
    if arm == "zero_history":
        transformed[:, 20:27] = 0  # after centering, never the standardized zero value
    if not np.isfinite(transformed).all():
        raise ValueError("Normalized Object-H1 features are nonfinite")
    return transformed


def supported_rows(data, rows):
    """One shared scoring/training support; unavailable history does not drop rows."""
    rows = _rows(data, rows)
    observed_inputs = ((data.state_masks[rows] > .5).all(axis=1)
                       & np.isfinite(data.S[rows]).all(axis=1)
                       & np.isfinite(data.A[rows]).all(axis=1))
    observed_target = ((data.next_masks[rows, 7:10] > .5).all(axis=1)
                       & (data.M[rows, 7:10] > .5).all(axis=1)
                       & np.isfinite(data.S2[rows, 7:10]).all(axis=1))
    return rows[observed_inputs & observed_target]


class ObjectH1(nn.Module):
    """Paired 27-input network, raw metre delta3 output and exact copy prior."""
    def __init__(self, hidden=128, layers=2):
        super().__init__()
        if not isinstance(hidden, int) or not isinstance(layers, int) or hidden < 1 or layers < 1:
            raise ValueError("Positive integer Object-H1 hidden/layers are required")
        parts = [nn.Linear(27, hidden), nn.SiLU()]
        for _ in range(layers - 1):
            parts += [nn.Linear(hidden, hidden), nn.SiLU()]
        parts += [nn.Linear(hidden, 3)]
        self.net = nn.Sequential(*parts)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features):
        if features.shape[-1] != 27:
            raise ValueError("Object-H1 requires 27 feature columns")
        return self.net(features)


def sample_schedule(data, train_rows, steps, batch_size, seed):
    rows = _rows(data, train_rows)
    if (not isinstance(steps, int) or not isinstance(batch_size, int)
            or steps < 1 or batch_size < 1 or not isinstance(seed, int) or not 0 <= seed < 2**32):
        raise ValueError("Invalid Object-H1 update/batch/seed budget")
    supported = supported_rows(data, rows)
    cases = sorted(set(map(str, data.row_cases[rows])))
    if not cases or set(cases) != set(map(str, data.row_cases[supported])):
        raise ValueError("Every training physical case needs supported H1 rows")
    by_case = {case: supported[data.row_cases[supported] == case] for case in cases}
    rng = np.random.default_rng(seed)
    chosen = rng.choice(cases, size=(steps, batch_size), replace=True)
    return np.asarray([[rng.choice(by_case[c]) for c in batch] for batch in chosen], np.int64)


def predict_h1(model, data, rows, arm, normalizer, device="cpu", batch_size=512):
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("Object-H1 evaluation batch size must be positive")
    rows = supported_rows(data, rows)
    features = transform_features(data, rows, arm, normalizer)
    was_training = model.training
    model.eval()
    predictions = []
    try:
        with torch.no_grad():
            for begin in range(0, len(rows), batch_size):
                x = torch.as_tensor(features[begin:begin + batch_size], device=device)
                predictions.append(model(x).detach().cpu().numpy())
    finally:
        model.train(was_training)
    delta = np.concatenate(predictions) if predictions else np.empty((0, 3), np.float32)
    if delta.shape != (len(rows), 3) or not np.isfinite(delta).all():
        raise ValueError("Object-H1 prediction must be finite [N,3] raw metre deltas")
    context, valid = causal_delta(data)
    return {"rows": rows, "delta": delta,
            "truth_delta": data.S2[rows, 7:10] - data.S[rows, 7:10],
            "current_object": data.S[rows, 7:10], "previous_delta": context[rows, 4:7],
            "history_valid": valid[rows], "history_available": valid[rows, 4:7].all(axis=1),
            "object_mask": (data.M[rows, 7:10] > .5)}


def evaluate_h1(model, data, rows, arm, normalizer, device="cpu", batch_size=512):
    requested = _rows(data, rows)
    prediction = predict_h1(model, data, requested, arm, normalizer, device, batch_size)
    scored = prediction["rows"]
    cases = data.row_cases[scored].astype(str)
    true = prediction["truth_delta"].astype(np.float64)
    moving = np.linalg.norm(true, axis=1) > .001
    families = {"learned": prediction["delta"], "persistence": np.zeros_like(true),
                "constant_delta": prediction["previous_delta"]}
    groups = {"all": np.ones(len(scored), bool), "moving": moving, "stationary": ~moving,
              "history_available": prediction["history_available"],
              "history_unavailable": ~prediction["history_available"]}
    result = {"schema": "jevbot-object-h1-evaluation-v1", "horizon": 1,
              "n_requested": len(requested), "n_rows": len(scored), "n_cases": len(set(cases)),
              "unsupported_rows": len(requested) - len(scored),
              "motion_unknown_rows": int((~((data.state_masks[requested, 7:10] > .5).all(axis=1)
                  & (data.next_masks[requested, 7:10] > .5).all(axis=1)
                  & (data.M[requested, 7:10] > .5).all(axis=1)
                  & np.isfinite(data.S[requested, 7:10]).all(axis=1)
                  & np.isfinite(data.S2[requested, 7:10]).all(axis=1))).sum()),
              "history_available_rows": int(prediction["history_available"].sum()),
              "query_identity": hashlib.sha256(np.ascontiguousarray(scored, dtype=np.int64).tobytes()).hexdigest(),
              "metric": "sqrt(mean_cases(mean_rows_in_case(squared_3D_Object_error)))"}
    for family, predicted in families.items():
        error_squared = np.square(predicted.astype(np.float64) - true).sum(axis=1)
        scored_groups = {}
        for group, selected in groups.items():
            per_case = {}
            for case in np.unique(cases[selected]):
                take = selected & (cases == case)
                per_case[str(case)] = {"rows": int(take.sum()),
                                      "obj_mm": float(np.sqrt(error_squared[take].mean()) * 1000)}
            values = [row["obj_mm"] ** 2 for row in per_case.values()]
            report = {"windows": int(selected.sum()), "case_equal": {"cases": len(per_case),
                      "obj_cases": len(per_case), "obj_mm": float(np.sqrt(np.mean(values))) if values else None},
                      "per_case": per_case,
                      "query_identity": hashlib.sha256(np.ascontiguousarray(scored[selected], dtype=np.int64).tobytes()).hexdigest()}
            if group == "stationary":
                norms = np.linalg.norm(predicted[selected].astype(np.float64), axis=1) * 1000
                report["false_motion"] = {"stationary_rows": len(norms),
                    **{f"predicted_over_{threshold}mm": float((norms > threshold).mean()) if len(norms) else None
                       for threshold in (1, 5, 10)}}
            scored_groups[group] = report
        result[family] = scored_groups
    return result
