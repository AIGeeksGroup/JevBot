#!/usr/bin/env python3
"""Freeze case membership before collecting repeated perturbation/recovery rolls."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from case_identity import episode_case_uids
from world_model import data_fingerprint, load_data_contract


def make_plan(data_path, metadata_path, model_path, sealed_start=40):
    with np.load(data_path, allow_pickle=False) as f:
        data = {key: f[key] for key in f.files}
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    if checkpoint.get("data_identity") != data_fingerprint(data_path):
        raise ValueError("Reference model does not identify this exact source dataset")
    contract = load_data_contract(data_path)
    if checkpoint.get("data_contract") != contract:
        raise ValueError("Reference model/data semantic contract differs")
    meta = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    records = meta.get("episode_records", [])
    case_ids = episode_case_uids(data)
    if len(records) != len(case_ids):
        raise ValueError("Source sidecar must have one episode record per episode")
    lookup = {}
    for eid, (case, record) in enumerate(zip(case_ids, records)):
        if int(record.get("episode", -1)) != eid or record.get("uid") != str(data["episode_uids"][eid]):
            raise ValueError("Sidecar episode identity does not match the source arrays")
        index = record.get("init_idx")
        if not isinstance(index, int) or index < 0 or index >= sealed_start:
            raise ValueError("Collection plan requires explicit non-sealed init indices")
        entry = {"case_uid": str(case), "init_idx": index, "seed": int(record["seed"])}
        if case in lookup and lookup[case] != entry:
            raise ValueError("Same physical case has conflicting initialization records")
        lookup[str(case)] = entry
    eids = np.asarray(data["episode_ids"])
    sets = {}
    for split, field in [("train", "train_idx"), ("validation", "val_idx")]:
        rows = np.asarray(checkpoint.get(field, []))
        if rows.ndim != 1 or not len(rows) or rows.dtype.kind not in "iu" or rows.min() < 0 or rows.max() >= len(eids):
            raise ValueError(f"Reference checkpoint has invalid {field}")
        sets[split] = sorted(set(str(case_ids[int(e)]) for e in np.unique(eids[rows])))
    if set(sets["train"]) & set(sets["validation"]):
        raise ValueError("Physical case leaks across reference training/validation")
    digest = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    return {"schema": "jevbot-recovery-case-plan-v1", "task": contract["tasks"][0],
            "state_contract": contract["state_contract"], "scheme_fp": contract["scheme_fp"],
            "goal_spec": contract["goal_specs"][contract["tasks"][0]],
            "source_data_identity": checkpoint["data_identity"],
            "source_data_sha256": digest(data_path), "source_metadata_sha256": digest(metadata_path),
            "source_model_sha256": digest(model_path), "sealed_init_start": int(sealed_start),
            "train": [lookup[c] for c in sets["train"]],
            "validation": [lookup[c] for c in sets["validation"]]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--world-model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sealed-start", type=int, default=40)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        ap.error("Plan already exists; do not overwrite the frozen plan")
    plan = make_plan(args.data, args.metadata, args.world_model, args.sealed_start)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(f"[plan] {len(plan['train'])} train cases, {len(plan['validation'])} validation cases -> {out}")


if __name__ == "__main__":
    main()
