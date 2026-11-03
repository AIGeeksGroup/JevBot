#!/usr/bin/env python3
"""Independently retrain and verify a completed shared Object-H1 matrix."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from constrained_fit_core import load_fit_data
from object_h1_core import (ObjectH1, evaluate_h1, fit_normalizer, fold_rows,
                            sample_schedule, supported_rows, transform_features,
                            validate_fold_plan)


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def state_hash(state):
    hasher = hashlib.sha256()
    for name, value in sorted(state.items()):
        hasher.update(name.encode())
        hasher.update(value.detach().cpu().numpy().tobytes())
    return hasher.hexdigest()


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def compare_state(actual, expected):
    return (set(actual) == set(expected)
            and all(torch.equal(actual[name].detach().cpu(), expected[name].detach().cpu())
                    for name in actual))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "scheme", "case-plan", "reference-checkpoint", "plan", "formal", "out"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args(argv)

    out = Path(args.out)
    if out.exists():
        parser.error("output already exists")
    formal = Path(args.formal)
    summary = json.loads((formal / "summary.json").read_text(encoding="utf-8"))
    if summary.get("status") != "complete" or len(summary.get("entries", [])) != 12:
        parser.error("formal matrix is not a complete 12-entry run")
    config = summary["config"]
    if (set(config["folds"]) != {"fold0", "fold1"}
            or set(config["arms"]) != {"zero_history", "causal_delta"}
            or set(config["seeds"]) != {0, 1, 2}
            or config["steps"] != 3000 or config["batch_size"] != 128
            or config["hidden"] != 128 or config["layers"] != 2 or config["lr"] != 1e-3):
        parser.error("formal matrix does not match the registered configuration")

    data = load_fit_data(args.data, args.scheme, args.case_plan, args.reference_checkpoint)
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    validate_fold_plan(data, plan)
    if summary["data_identity"] != data.identity:
        parser.error("formal matrix data identity differs")
    torch.set_num_threads(config["threads"])

    reports = {(entry["fold"], entry["seed"], entry["arm"]): entry
               for entry in summary["entries"]}
    replay = {"schema": "jevbot-shared-object-h1-independent-replay-v1",
              "source_matrix": str(formal), "data_identity": data.identity,
              "registered_matrix_complete": True,
              "original_validation_forward_evaluated": False,
              "entries": []}

    for fold in config["folds"]:
        train_rows, development_rows = fold_rows(data, plan, fold)
        train_rows = supported_rows(data, train_rows)
        normalizer = fit_normalizer(data, train_rows)
        recorded_normalizer = json.loads((formal / "normalizers" / f"{fold}.json").read_text(encoding="utf-8"))
        if normalizer != recorded_normalizer:
            raise ValueError(f"normalizer replay mismatch for {fold}")
        target = torch.as_tensor(data.S2[train_rows, 7:10] - data.S[train_rows, 7:10])
        lookup = np.full(len(data.S), -1, np.int64)
        lookup[train_rows] = np.arange(len(train_rows))

        for seed in config["seeds"]:
            regenerated = sample_schedule(data, train_rows, config["steps"], config["batch_size"], seed)
            recorded = np.load(formal / "sampling" / f"{fold}-seed{seed}.npy", allow_pickle=False)
            if not np.array_equal(regenerated, recorded):
                raise ValueError(f"sampling replay mismatch for {fold} seed {seed}")
            batches = lookup[regenerated]
            if (batches < 0).any():
                raise ValueError("replayed schedule contains unsupported rows")
            torch.manual_seed(seed)
            initial = {name: value.detach().cpu().clone()
                       for name, value in ObjectH1(config["hidden"], config["layers"]).state_dict().items()}

            for arm in config["arms"]:
                expected_report = reports[(fold, seed, arm)]
                if expected_report["initial_state_sha256"] != state_hash(initial):
                    raise ValueError(f"initial state mismatch for {fold} seed {seed} {arm}")
                features = torch.as_tensor(transform_features(data, train_rows, arm, normalizer))
                model = ObjectH1(config["hidden"], config["layers"])
                model.load_state_dict(deepcopy(initial))
                optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
                snapshots = {}
                for step in range(1, config["steps"] + 1):
                    batch = torch.as_tensor(batches[step - 1], dtype=torch.long)
                    optimizer.zero_grad(set_to_none=True)
                    loss = ((model(features[batch]) - target[batch]) ** 2).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    optimizer.step()
                    if step in (1000, 3000):
                        actual = {name: value.detach().cpu().clone()
                                  for name, value in model.state_dict().items()}
                        expected = load_checkpoint(formal / fold / f"seed-{seed}" / arm / f"step-{step}.pt")
                        matched = compare_state(actual, expected["model_state_dict"])
                        snapshots[str(step)] = {"matched": matched,
                                                "actual_state_sha256": state_hash(actual),
                                                "expected_state_sha256": state_hash(expected["model_state_dict"])}
                        if not matched:
                            raise ValueError(f"checkpoint replay mismatch for {fold} seed {seed} {arm} step {step}")
                actual_development = evaluate_h1(model, data, development_rows, arm, normalizer)
                metrics_match = canonical_hash(actual_development) == canonical_hash(expected_report["development"])
                last = load_checkpoint(formal / fold / f"seed-{seed}" / arm / "last.pt")
                last_match = compare_state(model.state_dict(), last["model_state_dict"])
                if not metrics_match or not last_match:
                    raise ValueError(f"final replay mismatch for {fold} seed {seed} {arm}")
                replay["entries"].append({"fold": fold, "seed": seed, "arm": arm,
                                          "normalizer_matched": True, "schedule_matched": True,
                                          "snapshots": snapshots, "last_matched": last_match,
                                          "development_metrics_matched": metrics_match,
                                          "development_query_identity": actual_development["query_identity"]})

    replay["all_matched"] = (len(replay["entries"]) == 12 and all(
        entry["last_matched"] and entry["development_metrics_matched"]
        and all(value["matched"] for value in entry["snapshots"].values())
        for entry in replay["entries"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as handle:
        json.dump(replay, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"[object-h1-replay] {len(replay['entries'])}/12 entries matched -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
