#!/usr/bin/env python3
"""Independent deterministic replay of registered 3C, with frozen snapshots."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from constrained_fit_core import eligible_starts, validate_plan
from wm_objective_isolation import (ARMS, WEIGHTS, _state, encoded, load_run, make_model,
                                    make_sample_plan, objective_terms, write_json)


SCHEMA = "jevbot-wm-independent-replay-v1"


def compare_states(actual, expected):
    if set(actual) != set(expected):
        return {"exact": False, "missing_or_extra_keys": sorted(set(actual) ^ set(expected)),
                "max_abs_difference": None}
    exact, maximum = True, 0.
    for key in actual:
        left, right = actual[key].detach().cpu(), expected[key].detach().cpu()
        if left.shape != right.shape:
            return {"exact": False, "shape_mismatch": key, "max_abs_difference": None}
        exact = exact and torch.equal(left, right)
        maximum = max(maximum, float(torch.max(torch.abs(left-right))) if left.numel() else 0.)
    return {"exact": exact, "max_abs_difference": maximum}


def replay(args):
    root, manifest, data = load_run(args)
    decision = json.loads((root / "branch_decision.json").read_text())
    if decision.get("chosen_branch") != "3C":
        raise ValueError("Independent snapshot replay is registered only for chosen branch 3C")
    out = root / "independent_replay"
    if out.exists():
        raise ValueError("Independent replay output already exists")
    out.mkdir()
    plan = json.loads((root / "plans" / "case-01.json").read_text())
    train = validate_plan(data, plan)
    starts = eligible_starts(data, train, 8)
    tensors = tuple(torch.as_tensor(value, dtype=torch.float32, device=args.device)
                    for value in (data.S, data.A, data.S2, data.M, WEIGHTS))
    entries = []
    begun = time.monotonic()
    for seed in (0, 1, 2):
        samples = make_sample_plan(data, train, starts, steps=5000, batch_size=128, seed=seed)
        torch.manual_seed(seed)
        initial = _state(make_model("A_joint_h1_h8", 128, 2))
        for arm in ("B_joint_h1", "C_object_h1"):
            folder = out / f"seed-{seed}" / arm
            folder.mkdir(parents=True)
            model = make_model(arm, 128, 2).to(args.device)
            model.load_state_dict(initial)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            snapshots = {}
            for step in range(1, 5001):
                optimizer.zero_grad(set_to_none=True)
                terms = objective_terms(model, tensors, samples["rows"][step-1],
                                        samples["starts"][step-1], arm)
                terms["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                if step in (1000, 3000, 5000):
                    state = _state(model)
                    path = folder / f"step-{step}.pt"
                    torch.save({"schema": SCHEMA, "arm": arm, "seed": seed, "step": step,
                        "model_state_dict": state, "data_identity": data.identity,
                        "sample_identity": samples["identity"]}, path)
                    with torch.no_grad():
                        objective = float(objective_terms(model, tensors, train, starts, arm)["total"])
                    snapshots[step] = {"path": str(path.relative_to(root)), "objective": objective}
            core = torch.load(root / "core" / "prefix-01" / f"seed-{seed}" / arm / "last.pt",
                              map_location="cpu", weights_only=True)
            formal = torch.load(root / "branch" / "3C" / f"seed-{seed}" / arm / "last.pt",
                                map_location="cpu", weights_only=True)
            one = torch.load(folder / "step-1000.pt", map_location="cpu", weights_only=True)
            five = torch.load(folder / "step-5000.pt", map_location="cpu", weights_only=True)
            comparisons = {"step1000_vs_core": compare_states(one["model_state_dict"], core["model_state_dict"]),
                           "step5000_vs_formal": compare_states(five["model_state_dict"], formal["model_state_dict"])}
            entries.append({"seed": seed, "arm": arm, "sample_identity": samples["identity"],
                            "snapshots": snapshots, "comparisons": comparisons})
            write_json(out / "summary.partial.json", {"schema": SCHEMA, "status": "running", "entries": entries})
    exact = all(value["exact"] for entry in entries for value in entry["comparisons"].values())
    summary = {"schema": SCHEMA, "status": "complete" if exact else "failed",
        "independent_optimizer_loop": True, "data_identity": data.identity,
        "original_validation_forward_evaluated": False, "entries": entries,
        "all_reference_states_bit_exact": exact, "seconds": round(time.monotonic()-begun, 3)}
    write_json(out / "summary.json", summary)
    if not exact:
        raise RuntimeError("Independent replay differs from the original registered states")
    return summary


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    return ap


def main(argv=None):
    args = parser().parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("Requested ROCm/CUDA device is unavailable")
    torch.set_num_threads(args.threads)
    summary = replay(args)
    print(f"[replay] exact={summary['all_reference_states_bit_exact']} -> {args.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
