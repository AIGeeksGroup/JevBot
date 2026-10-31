#!/usr/bin/env python3
"""Merge transition shards without dropping masks, semantic contracts or case IDs.

Schema3 is the normal pipeline. Legacy archives require --allow-legacy-data and
remain diagnostic data; missing episode labels are never silently called real failures.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from world_model import STATE_CONTRACT, load_data_contract, read_arrays, validate_data_contract
from case_identity import episode_case_uids

PER_TRANSITION = ["states", "actions", "next_states", "rewards", "dones", "successes",
                  "state_masks", "next_state_masks", "task_ids", "episode_ids",
                  "episode_success_of_transition", "contact_flags", "next_contact_flags",
                  "contact_valid", "next_contact_valid", "collection_phase"]
PER_EPISODE = ["episode_success", "episode_truncated", "episode_steps", "episode_task", "episode_uids", "case_uids"]
METADATA = {"tasks", "schema_version", "scheme_fp", "state_contract", "data_source", "goal_specs_json",
            "episode_labels_complete", "shard_provenance_json", "calibration_episode_uids",
            "recovery_spec_json", "collection_run_id", "policy_source_fp"}


def _integer_ids(values, n, name):
    values = np.asarray(values)
    if values.shape != (n,) or values.dtype.kind not in "iu" or np.any(values < 0):
        raise SystemExit(f"{name} must be [N] nonnegative integers")
    return values.astype(np.int64)


def merge(shards, output, allow_legacy_data=False, allow_missing_episode_labels=False):
    paths = [Path(p).resolve() for p in shards]
    output = Path(output).resolve()
    if len(set(paths)) != len(paths) or output in paths:
        raise SystemExit("Duplicate input path or output is an input shard")
    records, digests, seen_uids, calibration_uids = [], set(), set(), set()
    task_names, goals, name_to_id = [], {}, {}
    common = None
    legacy_phase_paths = set()
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in digests:
            raise SystemExit("Duplicate shard content, even if the file has another name")
        digests.add(digest)
        contract = validate_data_contract(path, allow_legacy_data)
        d = read_arrays(path)
        if "calibration_episode_uids" in d:
            values = d["calibration_episode_uids"]
            if values.ndim != 1 or any(not str(v) for v in values):
                raise SystemExit(f"{path}: invalid calibration_episode_uids")
            calibration_uids.update(map(str, values))
        unknown = set(d) - set(PER_TRANSITION) - set(PER_EPISODE) - METADATA
        if unknown:
            raise SystemExit(f"{path}: unrecognized fields {sorted(unknown)}; refuse to silently drop metadata")
        current = {k: contract[k] for k in ("schema_version", "state_contract", "scheme_fp", "data_source")}
        if common is None:
            common = current
        elif common != current:
            raise SystemExit(f"{path}: schema/state_contract/scheme_fp/data_source mismatch")
        n = len(d["states"])
        if n == 0:
            raise SystemExit(f"{path}: empty shard")
        if "collection_phase" not in d:
            legacy_phase_paths.add(path)
            legacy_sidecar = path.with_suffix(".meta.json")
            legacy_meta = json.loads(legacy_sidecar.read_text(encoding="utf-8")) if legacy_sidecar.is_file() else {}
            try:
                epsilon = float(legacy_meta.get("epsilon", 0))
            except (TypeError, ValueError) as exc:
                raise SystemExit(f"{path}: invalid legacy epsilon metadata") from exc
            policy = legacy_meta.get("policy") or {}
            loader = str(policy.get("loader", "")) if isinstance(policy, dict) else ""
            if not np.isfinite(epsilon) or epsilon < 0:
                raise SystemExit(f"{path}: invalid legacy epsilon metadata")
            if epsilon > 0 or loader == "uniform_random":
                raise SystemExit(f"{path}: legacy random/epsilon data lack collection_phase; cannot label them as BC policy")
            # Preserve the old, verified epsilon=0 BC source; assumptions remain
            # visible in per-shard provenance if no explicit sidecar was supplied.
            d["collection_phase"] = np.zeros(n, np.int64)
        phase = np.asarray(d["collection_phase"])
        if (phase.shape != (n,) or phase.dtype.kind not in "iu"
                or np.any((phase < 0) | (phase > 2))):
            raise SystemExit(f"{path}: collection_phase must be [N] integers in [0,2]")
        # Canonicalize old policy-only shards and new recovery shards before
        # the cross-shard dtype check.  The legacy path used to synthesize
        # uint8 zeros while collection writes int64, making valid mixtures
        # impossible to merge.
        d["collection_phase"] = phase.astype(np.int64, copy=False)
        eids = _integer_ids(d["episode_ids"], n, "episode_ids")
        ne = int(eids.max()) + 1
        if not np.array_equal(np.unique(eids), np.arange(ne)):
            raise SystemExit(f"{path}: episode_ids must densely index per-episode arrays")
        runs = eids[np.r_[True, eids[1:] != eids[:-1]]]
        if len(runs) != ne:
            raise SystemExit(f"{path}: interleaved/repeated episode blocks")
        tids = _integer_ids(d["task_ids"], n, "task_ids")
        names = contract["tasks"] or [f"task{i}" for i in range(int(tids.max()) + 1)]
        if len(set(names)) != len(names) or tids.max() >= len(names):
            raise SystemExit(f"{path}: task_ids/tasks invalid")
        lut = np.empty(len(names), np.int64)
        for local, name in enumerate(names):
            spec = contract["goal_specs"].get(name)
            if name in goals and goals[name] != spec:
                raise SystemExit(f"{name}: same task name has different goal_specs")
            goals[name] = spec
            if name not in name_to_id:
                name_to_id[name] = len(task_names)
                task_names.append(name)
            lut[local] = name_to_id[name]
        required = PER_TRANSITION[:10]
        for key in required:
            if key not in d or len(d[key]) != n:
                raise SystemExit(f"{path}: {key} missing or not per-transition")
        for key in ("states", "next_states", "state_masks", "next_state_masks"):
            if d[key].shape != (n, 13):
                raise SystemExit(f"{path}: {key} must be [N,13]")
        if d["actions"].shape != (n, 7) or d["actions"].dtype.kind not in "iu":
            raise SystemExit(f"{path}: actions must be [N,7] integers")
        actual_steps = np.bincount(eids, minlength=ne)
        actual_tasks = np.asarray([tids[np.flatnonzero(eids == e)[0]] for e in range(ne)])
        if any(np.unique(tids[eids == e]).size != 1 for e in range(ne)):
            raise SystemExit(f"{path}: one episode contains multiple tasks")
        has_labels = all(k in d for k in PER_EPISODE[:4])
        if not has_labels and not allow_missing_episode_labels:
            raise SystemExit(f"{path}: missing episode labels; use --allow-missing-episode-labels only for diagnostic legacy data")
        if has_labels:
            for key in PER_EPISODE[:4]:
                if d[key].shape != (ne,):
                    raise SystemExit(f"{path}: {key} is not aligned to episode_ids")
            if not np.array_equal(d["episode_steps"], actual_steps) or not np.array_equal(d["episode_task"], actual_tasks):
                raise SystemExit(f"{path}: episode_steps/episode_task disagree with transition rows")
        else:
            d.update(episode_success=np.zeros(ne, bool), episode_truncated=np.zeros(ne, bool),
                     episode_steps=actual_steps, episode_task=actual_tasks)
        if "episode_success_of_transition" not in d:
            d["episode_success_of_transition"] = d["episode_success"][eids]
        if not np.array_equal(d["episode_success_of_transition"], d["episode_success"][eids]):
            raise SystemExit(f"{path}: transition and episode success labels disagree")
        if "episode_uids" not in d:
            # Legacy fallback is not a physical init identity and cannot validate P1.
            d["episode_uids"] = np.asarray([f"legacy:{digest}:{e}" for e in range(ne)])
        d["case_uids"] = episode_case_uids(d)
        uids = [str(u) for u in d["episode_uids"]]
        if len(uids) != ne or len(set(uids)) != ne or any(not u for u in uids) or seen_uids.intersection(uids):
            raise SystemExit(f"{path}: duplicate/missing rollout UID (same rollout cannot be counted twice)")
        seen_uids.update(uids)
        records.append((path, d, eids, tids, lut, ne, digest, has_labels))

    if not records:
        raise SystemExit("No shards supplied")
    keys = set(records[0][1]) & set(PER_TRANSITION)
    for path, d, *_ in records:
        if set(d) & set(PER_TRANSITION) != keys:
            raise SystemExit(f"{path}: per-transition fields differ across shards; masks/contact validity cannot be silently filled")
    result = {key: [] for key in keys | set(PER_EPISODE)}
    offset, provenance = 0, []
    for path, d, eid, tid, lut, ne, digest, labels in records:
        for key in result:
            v = d[key]
            if key == "episode_ids":
                v = eid + offset
            elif key == "task_ids":
                v = lut[tid]
            elif key == "episode_task":
                v = lut[v.astype(np.int64)]
            if result[key] and (v.shape[1:] != result[key][0].shape[1:] or v.dtype.kind != result[key][0].dtype.kind):
                raise SystemExit(f"{path}: {key} shape/dtype mismatch")
            result[key].append(v)
        sidecar = path.with_suffix(".meta.json")
        meta = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else None
        scalar_meta = {}
        for name in ("collection_run_id", "policy_source_fp"):
            if name in d:
                if d[name].ndim != 0 or d[name].dtype.kind not in "US":
                    raise SystemExit(f"{path}: {name} must be a scalar string")
                scalar_meta[name] = str(d[name])
        scalar_meta["recovery_spec"] = json.loads(str(d.get("recovery_spec_json", '{"mode":"none"}')))
        provenance.append({"path": str(path), "sha256": digest, "episode_offset": offset,
                           "episodes": ne, "metadata": meta,
                           "phase_source": "legacy_assumed_policy" if path in legacy_phase_paths else "recorded",
                           **scalar_meta})
        offset += ne
    result = {key: np.concatenate(parts, axis=0) for key, parts in result.items()}
    result.update(tasks=np.asarray(task_names), schema_version=np.int64(common["schema_version"]),
                  episode_labels_complete=np.bool_(all(r[-1] for r in records)),
                  shard_provenance_json=np.str_(json.dumps(provenance, sort_keys=True)))
    result["recovery_spec_json"] = np.str_(json.dumps({"shards": [p["recovery_spec"] for p in provenance]}, sort_keys=True))
    if calibration_uids:
        result["calibration_episode_uids"] = np.asarray(sorted(calibration_uids))
    for key in ("scheme_fp", "state_contract", "data_source"):
        if common[key] is not None:
            result[key] = np.str_(common[key])
    if common["state_contract"] == STATE_CONTRACT:
        result["goal_specs_json"] = np.str_(json.dumps(goals, sort_keys=True))
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **result)
    meta = {"shards": provenance, "episodes": offset, "cases": len(set(result["case_uids"])),
            "transitions": len(result["states"]),
            "tasks": task_names, **common,
            "episode_labels_complete": bool(result["episode_labels_complete"])}
    output.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[merge] {len(paths)} shards -> {len(result['states'])} transitions / {offset} distinct episodes: {output}")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("shards", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-legacy-data", action="store_true")
    ap.add_argument("--allow-missing-episode-labels", action="store_true")
    args = ap.parse_args()
    merge(args.shards, args.out, args.allow_legacy_data, args.allow_missing_episode_labels)


if __name__ == "__main__":
    main()
