#!/usr/bin/env python3
"""Calibrate a reachable distance-proxy anchor from independent successful BC cases.

    python rl/calibrate_bptt_goal.py --data bc_calibration.npz --out goal.json

Only official successes=True terminal next_states contribute offsets. Every case
in the calibration archive becomes exposed data, including unsuccessful cases.
The median is a distance proxy, not an implementation of LIBERO task success.
This command never changes the archive or starts a simulator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from world_state_contract import STATE_CONTRACT


def calibrate(data_path, max_p95_m=0.03, representation="point"):
    if not np.isfinite(max_p95_m) or max_p95_m <= 0:
        raise ValueError("max-p95-m must be a finite positive distance in metres")
    if representation not in ("point", "prototypes"):
        raise ValueError("representation must be 'point' or 'prototypes'")
    with np.load(data_path, allow_pickle=False) as archive:
        required = {"schema_version", "state_contract", "data_source", "tasks", "task_ids",
                    "goal_specs_json", "states", "next_states", "state_masks", "next_state_masks",
                    "dones", "successes", "episode_ids", "episode_uids"}
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"Calibration data is missing schema3 fields: {sorted(missing)}")
        data = {key: archive[key] for key in required}
        if "case_uids" in archive.files:
            data["case_uids"] = archive["case_uids"]
    if int(data["schema_version"]) != 3 or str(data["state_contract"]) != STATE_CONTRACT:
        raise ValueError("Calibration requires the supported schema3 state_contract")
    if str(data["data_source"]) != "libero":
        raise ValueError("Calibration requires real LIBERO data with official success labels")
    tasks = data["tasks"]
    if tasks.ndim != 1 or len(tasks) != 1:
        raise ValueError("Calibration requires exactly one task")
    task = str(tasks[0])
    try:
        specs = json.loads(str(data["goal_specs_json"]))
        spec = specs[task]
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError("goal_specs_json must describe the single calibration task") from exc
    if (set(specs) != {task} or not isinstance(spec, dict)
            or str(spec.get("predicate", "")).lower() not in ("on", "in")
            or not spec.get("object") or not spec.get("target")
            or spec["object"] == spec["target"] or spec.get("target_kind") not in ("object", "site")):
        raise ValueError("Calibration supports one explicit movable source / On-or-In target relation")
    old_offset = np.asarray(spec.get("goal_offset", []), dtype=float)
    if old_offset.shape != (3,) or not np.isfinite(old_offset).all():
        raise ValueError("Existing goal_offset must be a finite three-vector")
    states, nxt = data["states"], data["next_states"]
    if states.ndim != 2 or states.shape[1] != 13 or not len(states) or nxt.shape != states.shape:
        raise ValueError("states/next_states must be nonempty matching [N,13] matrices")
    n = len(states)
    for name in ("states", "next_states"):
        if not np.isfinite(data[name]).all():
            raise ValueError(f"{name} contains non-finite coordinates")
    for name in ("state_masks", "next_state_masks"):
        if data[name].shape != states.shape or not np.isfinite(data[name]).all() \
                or not np.isin(data[name], [0, 1]).all():
            raise ValueError(f"{name} must be a matching finite 0/1 matrix")
        if not (data[name][:, 7:13] > 0.5).all():
            raise ValueError("Calibration source and goal coordinates must be readable")
    for name in ("dones", "successes", "task_ids", "episode_ids"):
        if data[name].shape != (n,):
            raise ValueError(f"{name} must have one entry per transition")
    if not np.equal(data["task_ids"], 0).all():
        raise ValueError("Single-task calibration task_ids must all be zero")
    if not all(np.isin(data[name], [0, 1]).all() for name in ("dones", "successes")):
        raise ValueError("dones/successes must contain only official boolean labels")
    eids, uids = data["episode_ids"], data["episode_uids"].astype(str)
    if (eids.dtype.kind not in "iu" or (eids < 0).any() or uids.ndim != 1
            or not len(uids) or len(set(uids)) != len(uids) or any(not uid for uid in uids)
            or not np.array_equal(np.unique(eids), np.arange(len(uids)))):
        raise ValueError("Calibration requires distinct episode_uids and dense integer episode_ids")
    rollout_uids = uids.copy()
    from case_identity import episode_case_uids
    uids = episode_case_uids(data)
    if len(uids) != len(rollout_uids) or len(set(uids)) != len(uids):
        raise ValueError("Goal calibration requires independent physical cases, not repeated recovery rollouts")
    offsets, success_uids = [], []
    for eid, uid in enumerate(uids):
        rows = np.flatnonzero(eids == eid)
        if len(rows) > 1 and (np.diff(rows) != 1).any():
            raise ValueError("Episode transitions must be contiguous")
        if data["dones"][rows[:-1]].any():
            raise ValueError("Episode contains transitions after done")
        # The state contract pins this anchor for the whole episode.
        goal = states[rows[0], 10:13]
        if not np.allclose(states[rows, 10:13], goal, atol=1e-6, rtol=0) \
                or not np.allclose(nxt[rows, 10:13], goal, atol=1e-6, rtol=0):
            raise ValueError("Goal anchor drifted within a calibration episode")
        terminal = rows[-1]
        if bool(data["dones"][terminal]) and bool(data["successes"][terminal]):
            anchor = nxt[terminal, 10:13] - old_offset
            offsets.append(nxt[terminal, 7:10] - anchor)
            success_uids.append(str(uid))
    if len(offsets) < 2:
        raise ValueError("Need at least 2 independent officially successful terminal episodes")
    offsets = np.asarray(offsets, dtype=float)
    median = np.median(offsets, axis=0)
    deviations = np.linalg.norm(offsets - median, axis=1)
    p95 = float(np.quantile(deviations, 0.95))
    if representation == "point" and p95 > max_p95_m:
        raise ValueError(f"Successful offsets are too dispersed: p95={p95:.4f} m > {max_p95_m:.4f} m; "
                         "a single fixed offset is inadequate; use a richer goal representation")
    updated_spec = dict(spec, goal_offset=median.tolist())
    if representation == "prototypes":
        if len(offsets) < 5:
            raise ValueError("Prototype goal representation needs at least 5 independent official successes")
        updated_spec["goal_representation"] = {
            "kind": "success_offset_prototypes_v1",
            "offsets_m": offsets.tolist(),
            "count": int(len(offsets)),
            "source": "independent_official_success_terminals",
        }
    digest = hashlib.sha256()
    with Path(data_path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"calibration_schema_version": 2 if representation == "prototypes" else 1,
            "state_contract": STATE_CONTRACT, "task": task,
            "goal_spec": updated_spec, "calibration_episode_uids": sorted(uids.tolist()),
            "calibration_rollout_uids": sorted(rollout_uids.tolist()),
            "successful_episode_uids": success_uids, "successful_samples": len(offsets),
            "successful_episodes": len(success_uids), "calibration_episodes": len(uids),
            "dispersion": {"median_m": float(np.median(deviations)), "p95_m": p95,
                           "max_m": float(deviations.max()), "limit_p95_m": float(max_p95_m)},
            "previous_goal_offset": old_offset.tolist(), "source_data": str(Path(data_path).resolve()),
            "source_sha256": digest.hexdigest(),
            "method": ("official_success_offset_prototypes" if representation == "prototypes" else
                       "median_terminal_source_minus_unshifted_anchor"),
            "representation": representation,
            "note": "Reachable distance proxy from successful BC cases; official simulator success remains authoritative. "
                    "All calibration episode_uids are exposed cases and must be excluded from final evaluation."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-p95-m", type=float, default=0.03)
    parser.add_argument("--representation", choices=("point", "prototypes"), default="point")
    args = parser.parse_args()
    target = Path(args.out)
    if target.exists():
        parser.error("Output exists; choose a new calibration artifact path")
    try:
        result = calibrate(args.data, args.max_p95_m, args.representation)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"[calibrate] {result['successful_episodes']} successes; offset={result['goal_spec']['goal_offset']}; "
          f"p95={result['dispersion']['p95_m']:.4f} m -> {target}")


if __name__ == "__main__":
    main()
