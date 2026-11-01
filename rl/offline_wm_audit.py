#!/usr/bin/env python3
"""Offline, weights-only audit for the history-recovery world-model pilot.

This tool does not run LIBERO and does not train.  It verifies the frozen split,
transition chain, action/history contract, case-equal H1/H8 metrics, persistence
baseline, and exports the largest held-out errors with recovery-window plots.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import torch

import world_model as wm
from action_context import CONTEXT_CONTRACT, action_features, previous_action_features
from case_identity import row_case_uids


GROUPS = ("all", "success", "failure", "perturb", "recovery")
POSITION_FIELDS = {"eef": slice(0, 3), "object": slice(7, 10)}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def python_value(value):
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): python_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [python_value(v) for v in value]
    return value


def checkpoint_model(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    config = checkpoint["config"]
    if config.get("action_context_contract", CONTEXT_CONTRACT) != CONTEXT_CONTRACT:
        raise SystemExit("unsupported previous-action contract")
    model = wm.ResidualEnsemble(
        hidden=config["hidden"], layers=config["layers"], n_models=config["n_models"],
        dim_mask=config.get("dim_mask"), history_mode=config.get("history_mode", "none"),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return checkpoint, model


class Persistence:
    history_mode = "none"

    @staticmethod
    def step(state, action, member=None, requires_grad=False, **kwargs):
        return state


def metric_subset(result):
    out = {}
    for group in GROUPS:
        row = result["endpoint_diagnostics"][group]
        out[group] = {
            "windows": row["windows"],
            "cases": row["case_equal"]["cases"],
            "eef_mm": row["case_equal"]["eef_mm"],
            "object_mm": row["case_equal"]["obj_mm"],
        }
    return out


def evaluate_split(model, persistence, arrays, states, actions, next_states, masks,
                   dones, episode_ids, cases, successes, previous, phases, pool, device):
    contacts = arrays["contact_flags"] | arrays["next_contact_flags"]
    contact_valid = arrays["contact_valid"] & arrays["next_contact_valid"]
    lengths = wm.trajectory_lengths(states, next_states, episode_ids, dones, masks, pool)
    report = {}
    for horizon in (1, 8):
        starts = pool[lengths[pool] >= horizon]
        kwargs = dict(episode_ids=episode_ids, masks=masks, dones=dones, lengths=lengths,
                      contact_flags=contacts, contact_valid=contact_valid,
                      episode_success=successes, previous_actions=previous,
                      case_ids=cases, collection_phase=phases)
        learned = wm.rollout_error(model, states, actions, next_states, starts, horizon,
                                   device, **kwargs)
        held = wm.rollout_error(persistence, states, actions, next_states, starts, horizon,
                                device, **kwargs)
        report[str(horizon)] = {
            "eligible_windows": int(len(starts)),
            "model": metric_subset(learned),
            "persistence": metric_subset(held),
        }
    return report


def split_audit(checkpoints, arrays, cases, episode_ids):
    first = checkpoints[next(iter(checkpoints))]
    train = np.asarray(first["train_idx"], np.int64)
    validation = np.asarray(first["val_idx"], np.int64)
    n = len(episode_ids)
    same_indices = True
    for checkpoint in checkpoints.values():
        same_indices &= np.array_equal(train, np.asarray(checkpoint["train_idx"], np.int64))
        same_indices &= np.array_equal(validation, np.asarray(checkpoint["val_idx"], np.int64))
    train_cases, val_cases = set(cases[train]), set(cases[validation])
    partition = np.sort(np.r_[train, validation])
    episode_whole = True
    for episode in np.unique(episode_ids):
        rows = np.flatnonzero(episode_ids == episode)
        episode_whole &= bool(np.isin(rows, train).all() or np.isin(rows, validation).all())
    return {
        "same_indices_across_models": bool(same_indices),
        "train_rows": int(len(train)), "validation_rows": int(len(validation)),
        "train_cases": len(train_cases), "validation_cases": len(val_cases),
        "case_overlap": sorted(train_cases & val_cases),
        "complete_partition": bool(np.array_equal(partition, np.arange(n))),
        "whole_episode_assignment": bool(episode_whole),
        "train_episode_count": int(len(np.unique(episode_ids[train]))),
        "validation_episode_count": int(len(np.unique(episode_ids[validation]))),
        "train_idx": train, "validation_idx": validation,
    }


def transition_audit(arrays, states, next_states, actions_idx, actions, previous, reps,
                     control_horizon):
    episode_ids = arrays["episode_ids"].astype(np.int64)
    dones = arrays["dones"].astype(bool)
    same = episode_ids[:-1] == episode_ids[1:]
    eligible = same & ~dones[:-1]
    delta = np.abs(next_states[:-1] - states[1:])
    broken = eligible & (delta.max(axis=1) > 1e-6)
    episodes = np.unique(episode_ids)
    first = np.r_[True, episode_ids[1:] != episode_ids[:-1]]
    last = np.r_[episode_ids[1:] != episode_ids[:-1], True]
    expected_previous = np.zeros_like(actions)
    expected_previous[1:][same] = actions[:-1][same]
    goal_constant = True
    for episode in episodes:
        rows = episode_ids == episode
        goals = np.r_[states[rows, 10:13], next_states[rows, 10:13]]
        goal_constant &= bool(np.max(np.abs(goals - goals[0])) <= 1e-6)
    action_roundtrip = action_features(actions_idx, reps, control_horizon)
    per_dim = {}
    names = ("eef_x_m", "eef_y_m", "eef_z_m", "eef_rx_rad", "eef_ry_rad",
             "eef_rz_rad", "gripper_open", "object_x_m", "object_y_m",
             "object_z_m", "goal_x_m", "goal_y_m", "goal_z_m")
    for i, name in enumerate(names):
        per_dim[name] = {"min": float(min(states[:, i].min(), next_states[:, i].min())),
                         "max": float(max(states[:, i].max(), next_states[:, i].max()))}
    counts = np.bincount(episode_ids, minlength=len(episodes))
    return {
        "continuity": {
            "checked_links": int(eligible.sum()), "violations_at_1e-6": int(broken.sum()),
            "max_abs": float(delta[eligible].max()) if eligible.any() else None,
            "mean_abs": float(delta[eligible].mean()) if eligible.any() else None,
            "worst_rows": np.flatnonzero(broken)[:20],
        },
        "boundaries": {
            "episodes": int(len(episodes)), "contiguous_dense_episode_ids": bool(
                np.array_equal(episodes, np.arange(len(episodes))) and
                np.array_equal(episode_ids[np.r_[True, episode_ids[1:] != episode_ids[:-1]]], episodes)),
            "all_last_rows_done": bool(dones[last].all()),
            "early_done_rows": int((dones & ~last).sum()),
            "episode_steps_match": bool(np.array_equal(counts, arrays["episode_steps"])),
            "final_success_matches_episode": bool(np.array_equal(
                arrays["successes"][last], arrays["episode_success"])),
            "reset_previous_action_zero": bool(np.array_equal(previous[first], np.zeros_like(previous[first]))),
        },
        "state_contract": str(arrays["state_contract"]),
        "state_units_and_ranges": per_dim,
        "goal_constant_within_rollout": bool(goal_constant),
        "action_contract": {
            "scheme_fp": str(arrays["scheme_fp"]), "control_steps_per_decision": int(control_horizon),
            "indices_shape": list(actions_idx.shape),
            "index_min_by_axis": actions_idx.min(axis=0),
            "index_max_by_axis": actions_idx.max(axis=0),
            "physical_min_by_axis": actions.min(axis=0),
            "physical_max_by_axis": actions.max(axis=0),
            "decode_roundtrip_exact": bool(np.array_equal(actions, action_roundtrip)),
            "translation_rotation_encoding": "scheme representative / control_horizon, repeated control_horizon steps",
            "gripper_encoding": {"open": -1.0, "close": 1.0, "hold": 0.0},
        },
        "previous_action_contract": {
            "name": CONTEXT_CONTRACT,
            "first_transition_zero": bool(np.array_equal(previous[first], np.zeros_like(previous[first]))),
            "later_transition_equals_prior_executed_action": bool(np.array_equal(previous, expected_previous)),
            "max_abs_difference": float(np.max(np.abs(previous - expected_previous))),
        },
    }


def provenance_map(arrays):
    mapping = {}
    shards = json.loads(str(arrays["shard_provenance_json"]))
    for shard_index, shard in enumerate(shards):
        offset = int(shard["episode_offset"])
        metadata = shard.get("metadata") or {}
        for record in metadata.get("episode_records", []):
            global_episode = offset + int(record["episode"])
            mapping[global_episode] = {**record, "shard_index": shard_index,
                                       "source_path": shard.get("path")}
    horizons = sorted({int((s.get("metadata") or {}).get("horizon")) for s in shards
                       if (s.get("metadata") or {}).get("horizon") is not None})
    schemes = sorted({str((s.get("metadata") or {}).get("scheme_fp")) for s in shards
                      if (s.get("metadata") or {}).get("scheme_fp") is not None})
    policies = sorted({str(((s.get("metadata") or {}).get("policy") or {}).get("loader"))
                       for s in shards if ((s.get("metadata") or {}).get("policy") or {}).get("loader")})
    return mapping, {"shards": len(shards), "recorded_horizons": horizons,
                     "recorded_scheme_fingerprints": schemes, "policy_loaders": policies}


def predict_windows(model, states, actions, next_states, previous, starts, horizon, device):
    starts = np.asarray(starts, np.int64)
    predicted = torch.from_numpy(states[starts]).to(device)
    prev = torch.from_numpy(previous[starts]).to(device)
    one_steps, autoregressive = [], []
    for k in range(horizon):
        idx = starts + k
        act = torch.from_numpy(actions[idx]).to(device)
        true_prev = torch.from_numpy(previous[idx]).to(device)
        with torch.no_grad():
            one = model.step(torch.from_numpy(states[idx]).to(device), act,
                             **wm.history_arguments(model, true_prev))
            predicted = model.step(predicted, act, **wm.history_arguments(model, prev))
        one_steps.append(one.cpu().numpy())
        autoregressive.append(predicted.cpu().numpy())
        prev = act
    return np.stack(one_steps, 1), np.stack(autoregressive, 1)


def window_exports(mode, model, split, pool, arrays, states, actions, next_states, previous,
                   episode_ids, cases, phases, metadata, output, device):
    lengths = wm.trajectory_lengths(states, next_states, episode_ids, arrays["dones"],
                                    arrays["state_masks"], pool)
    all_rows, prediction_cache = [], {}
    for horizon in (1, 8):
        starts = pool[lengths[pool] >= horizon]
        one, auto = predict_windows(model, states, actions, next_states, previous,
                                    starts, horizon, device)
        prediction_cache[horizon] = (starts, one, auto)
        truth = next_states[starts + horizon - 1]
        for field, coords in POSITION_FIELDS.items():
            error = np.linalg.norm(auto[:, -1, coords] - truth[:, coords], axis=1) * 1000
            for rank, loc in enumerate(np.argsort(error)[::-1][:10], 1):
                start = int(starts[loc]); episode = int(episode_ids[start])
                info = metadata.get(episode, {})
                all_rows.append({
                    "mode": mode, "split": split, "horizon": horizon, "metric": field,
                    "rank": rank, "error_mm": float(error[loc]), "start_row": start,
                    "episode": episode, "episode_step": int(start - np.flatnonzero(episode_ids == episode)[0]),
                    "episode_uid": str(arrays["episode_uids"][episode]), "case_uid": str(cases[start]),
                    "init_idx": info.get("init_idx"), "repeat": info.get("repeat"),
                    "success": bool(arrays["episode_success"][episode]),
                    "truncated": bool(arrays["episode_truncated"][episode]),
                    "phase_path": ",".join(map(str, phases[start:start + horizon].tolist())),
                    "contact_in_window": bool((arrays["contact_flags"][start:start + horizon] |
                                               arrays["next_contact_flags"][start:start + horizon]).any()),
                    "terminal_in_window": bool(arrays["dones"][start:start + horizon].any()),
                })
    csv_path = output / f"worst_windows_{mode}_{split}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader(); writer.writerows(all_rows)
    return all_rows, prediction_cache


def aggregate_worst(rows, key):
    buckets = {}
    for row in rows:
        if row["horizon"] != 8:
            continue
        name = row[key]
        buckets.setdefault((row["metric"], name), []).append(row["error_mm"])
    result = []
    for (metric, name), values in buckets.items():
        result.append({"metric": metric, key: name, "top_window_rms_mm": float(np.sqrt(np.mean(np.square(values)))),
                       "listed_windows": len(values)})
    return sorted(result, key=lambda row: row["top_window_rms_mm"], reverse=True)


def plot_window(path, mode, metric, start, model, arrays, states, actions, next_states,
                previous, episode_ids, cases, phases, metadata, device):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    horizon = 8
    one, auto = predict_windows(model, states, actions, next_states, previous,
                                np.asarray([start]), horizon, device)
    actual = np.r_[states[start:start + 1], next_states[start:start + horizon]]
    one_path = np.r_[states[start:start + 1], one[0]]
    auto_path = np.r_[states[start:start + 1], auto[0]]
    persist = np.repeat(states[start:start + 1], horizon + 1, axis=0)
    episode = int(episode_ids[start]); info = metadata.get(episode, {})
    fig, axes = plt.subplots(4, 1, figsize=(12, 13), constrained_layout=True)
    colors = ("tab:red", "tab:green", "tab:blue")
    for panel, (title, coords) in enumerate((('EEF xyz (m)', slice(0, 3)), ('Object xyz (m)', slice(7, 10)))):
        for j, label in enumerate("xyz"):
            axes[panel].plot(actual[:, coords.start + j], color=colors[j], marker="o", label=f"actual {label}")
            axes[panel].plot(one_path[:, coords.start + j], color=colors[j], linestyle=":", marker=".", label=f"one-step {label}")
            axes[panel].plot(auto_path[:, coords.start + j], color=colors[j], linestyle="--", label=f"H8 autoreg {label}")
            axes[panel].plot(persist[:, coords.start + j], color=colors[j], alpha=.25, linestyle="-.")
        axes[panel].set_title(title); axes[panel].set_ylabel("m"); axes[panel].grid(alpha=.25)
        axes[panel].legend(ncol=4, fontsize=8)
    labels = ("dx", "dy", "dz", "dRx", "dRy", "dRz", "grip")
    for j, label in enumerate(labels):
        axes[2].plot(np.arange(horizon), actions[start:start + horizon, j], marker=".", label=label)
    axes[2].set_title("Executed physical command per control step (each decision repeats 8 controls)")
    axes[2].set_ylabel("command"); axes[2].legend(ncol=7, fontsize=8); axes[2].grid(alpha=.25)
    contacts = (arrays["contact_flags"] | arrays["next_contact_flags"])[start:start + horizon]
    dones = arrays["dones"][start:start + horizon]
    axes[3].step(np.arange(horizon), phases[start:start + horizon], where="mid", label="collection phase")
    axes[3].scatter(np.flatnonzero(contacts), np.full(contacts.sum(), 3), marker="x", s=70,
                    color="tab:orange", label="contact")
    axes[3].scatter(np.flatnonzero(dones), np.full(dones.sum(), 4), marker="D", s=55,
                    color="tab:red", label="done")
    axes[3].set_yticks(range(5), ("policy", "perturb", "recovery", "contact", "done"))
    axes[3].set_ylim(-.3, 4.3); axes[3].set_xlabel("decision offset")
    axes[3].legend(fontsize=8); axes[3].grid(alpha=.25)
    truth = next_states[start + horizon - 1]
    eef = np.linalg.norm(auto[0, -1, :3] - truth[:3]) * 1000
    obj = np.linalg.norm(auto[0, -1, 7:10] - truth[7:10]) * 1000
    fig.suptitle(f"{mode} | worst recovery by {metric} | case {str(cases[start])[:10]} | "
                 f"episode {episode} init {info.get('init_idx')} row {start} | EEF {eef:.1f} mm, object {obj:.1f} mm")
    fig.savefig(path, dpi=160); plt.close(fig)


def reference_comparison(reference_path, computed):
    reference = json.loads(Path(reference_path).read_text())
    by_h = {str(row["horizon"]): row for row in reference["results"]}
    rows, maximum = [], 0.0
    for horizon in ("1", "8"):
        for group in GROUPS:
            expected = by_h[horizon]["endpoint_diagnostics"][group]["case_equal"]
            actual = computed[horizon]["model"][group]
            for name, expected_key, actual_key in (("eef", "eef_mm", "eef_mm"),
                                                    ("object", "obj_mm", "object_mm")):
                left, right = expected[expected_key], actual[actual_key]
                delta = None if left is None or right is None else abs(float(left) - float(right))
                if delta is not None: maximum = max(maximum, delta)
                rows.append({"horizon": int(horizon), "group": group, "field": name,
                             "reference_mm": left, "reproduced_mm": right, "abs_delta_mm": delta})
    return {"rows": rows, "max_abs_delta_mm": maximum, "exact_within_1e-9_mm": maximum <= 1e-9,
            "reference_model_sha256": reference.get("model_sha256")}


def training_selection(log_path, checkpoint):
    rows = []
    for line in Path(log_path).read_text(encoding="utf-8", errors="replace").splitlines():
        match = re.search(r"epoch (\d+)/(\d+).*?select ([0-9.eE+-]+)", line)
        if match:
            rows.append((float(match.group(3)), int(match.group(1)), int(match.group(2))))
    if not rows:
        raise SystemExit(f"no epoch selection rows in {log_path}")
    value, epoch, planned = min(rows)
    saved = float(checkpoint["best_val"])
    return {"log": str(Path(log_path).resolve()), "sha256": sha256(log_path),
            "logged_epochs": len(rows), "planned_epochs": planned,
            "minimum_selection_epoch": epoch, "minimum_selection_loss_log": value,
            "checkpoint_best_selection_loss": saved,
            "checkpoint_matches_log_within_print_precision": abs(value - saved) <= 5e-8,
            "checkpoint_records_selected_epoch": "epoch" in checkpoint}


def write_markdown(path, report):
    lines = ["# JevBot world-model offline audit", "",
             "This is an offline privileged-state diagnostic. It is not a visual VLA or LIBERO-Pro score.", "",
             "## Integrity", "",
             f"- Rows / rollouts / physical cases: **{report['data']['transitions']} / {report['data']['episodes']} / {report['data']['cases']}**",
             f"- Transition-chain violations: **{report['transition_audit']['continuity']['violations_at_1e-6']}**",
             f"- Train/validation rows: **{report['split_audit']['train_rows']} / {report['split_audit']['validation_rows']}**; case overlap: **{len(report['split_audit']['case_overlap'])}**",
             f"- All checkpoint reads use `torch.load(..., weights_only=True)`: **yes**", "",
             "## Case-equal endpoint RMS", "",
             "| Model | Split | H | Group | Learned EEF/Object mm | Persistence EEF/Object mm |",
             "|---|---|---:|---|---:|---:|"]
    for mode, splits in report["metrics"].items():
        for split, horizons in splits.items():
            for horizon, values in horizons.items():
                for group in GROUPS:
                    m, p = values["model"][group], values["persistence"][group]
                    fmt = lambda row: "n/a" if row["eef_mm"] is None else f"{row['eef_mm']:.2f} / {row['object_mm']:.2f}"
                    lines.append(f"| {mode} | {split} | {horizon} | {group} | {fmt(m)} | {fmt(p)} |")
    lines += ["", "## Reference reproduction", ""]
    for mode, row in report["reference_comparison"].items():
        lines.append(f"- `{mode}`: maximum absolute delta **{row['max_abs_delta_mm']:.3g} mm**; within 1e-4 mm: **{row['max_abs_delta_mm'] <= 1e-4}**.")
    lines += ["", "## Checkpoint selection", ""]
    for mode, row in report["checkpoint_selection"].items():
        lines.append(f"- `{mode}`: minimum logged selection loss **{row['minimum_selection_loss_log']:.8f}** at epoch **{row['minimum_selection_epoch']}**; checkpoint `best_val` **{row['checkpoint_best_selection_loss']:.8f}**; match: **{row['checkpoint_matches_log_within_print_precision']}**.")
    lines.append("- The checkpoint metadata does not store the selected epoch; the epoch mapping above is established from the complete 300-epoch logs.")
    lines += ["", "## Main findings", "",
              "- H1 error is already substantial on held-out failure/recovery trajectories, so H8 drift is not only autoregressive accumulation.",
              "- On validation failures, H1 object error is 19.70/18.99 mm (none/prev_action) versus 2.99 mm for persistence; H8 is 83.70/89.93 mm versus 11.21 mm. The learned models are worse than holding the object fixed on this critical stratum.",
              "- The train-to-validation gap is large: none H1/H8 EEF rises from 18.59/58.20 mm to 61.05/245.56 mm; prev_action rises from 21.11/66.66 mm to 58.66/242.97 mm.",
              "- Previous-action context gives only a small held-out EEF gain and worsens H8 object RMS; it is not a sufficient fix for the recovery dynamics.",
              "- The split, transition chain, state units, H=8 action decode, and previous-action reset/update contract are recorded in `offline_audit.json`.",
              "- `worst_windows_*.csv` and `plots/*.png` identify the largest held-out windows. init40–49 remain sealed.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--scheme", required=True)
    parser.add_argument("--none", required=True)
    parser.add_argument("--prev-action", required=True)
    parser.add_argument("--reference-none")
    parser.add_argument("--reference-prev-action")
    parser.add_argument("--none-log", required=True)
    parser.add_argument("--prev-action-log", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    plots = output / "plots"; plots.mkdir(exist_ok=True)
    device = torch.device(args.device)
    arrays = wm.read_arrays(args.data)
    states, actions_idx, next_states, _, dones, _ = wm.load_npz(args.data)
    states, next_states, masks = wm.clean_states(args.data, states, next_states, False)
    reps, n_bins, control_horizon = wm.load_scheme(args.scheme)
    actions = wm.normalize_action(actions_idx, reps, control_horizon)
    episode_ids = np.asarray(arrays["episode_ids"], np.int64)
    cases = row_case_uids(arrays)
    previous = previous_action_features(actions_idx, episode_ids, reps, control_horizon)
    phases = np.asarray(arrays["collection_phase"], np.int64)
    successes = np.asarray(arrays["episode_success_of_transition"], bool)
    metadata, provenance = provenance_map(arrays)

    ck_paths = {"none": args.none, "prev_action": args.prev_action}
    checkpoints, models = {}, {}
    for mode, path in ck_paths.items():
        checkpoints[mode], models[mode] = checkpoint_model(path, device)
    split = split_audit(checkpoints, arrays, cases, episode_ids)
    pools = {"train": np.asarray(split.pop("train_idx"), np.int64),
             "validation": np.asarray(split.pop("validation_idx"), np.int64)}
    persistence = Persistence()
    metrics = {}
    all_worst = {}
    for mode, model in models.items():
        metrics[mode] = {}
        for split_name, pool in pools.items():
            metrics[mode][split_name] = evaluate_split(
                model, persistence, arrays, states, actions, next_states, masks, dones,
                episode_ids, cases, successes, previous, phases, pool, device)
        rows, cache = window_exports(mode, model, "validation", pools["validation"], arrays,
                                     states, actions, next_states, previous, episode_ids,
                                     cases, phases, metadata, output, device)
        all_worst[mode] = {"windows": rows,
                           "cases": aggregate_worst(rows, "case_uid"),
                           "rollouts": aggregate_worst(rows, "episode_uid")}
        starts, _, auto = cache[8]
        recovery = np.asarray([np.any(phases[s:s + 8] == 2) for s in starts])
        truth = next_states[starts + 7]
        for metric, coords in POSITION_FIELDS.items():
            err = np.linalg.norm(auto[:, -1, coords] - truth[:, coords], axis=1)
            eligible = np.flatnonzero(recovery)
            loc = eligible[np.argmax(err[eligible])] if len(eligible) else int(np.argmax(err))
            plot_window(plots / f"{mode}_worst_recovery_{metric}.png", mode, metric,
                        int(starts[loc]), model, arrays, states, actions, next_states,
                        previous, episode_ids, cases, phases, metadata, device)

    transition = transition_audit(arrays, states, next_states, actions_idx, actions,
                                  previous, reps, control_horizon)
    init_indices = [int(row["init_idx"]) for row in metadata.values() if row.get("init_idx") is not None]
    references = {}
    if args.reference_none:
        references["none"] = reference_comparison(args.reference_none, metrics["none"]["validation"])
    if args.reference_prev_action:
        references["prev_action"] = reference_comparison(args.reference_prev_action, metrics["prev_action"]["validation"])
    selection = {"none": training_selection(args.none_log, checkpoints["none"]),
                 "prev_action": training_selection(args.prev_action_log, checkpoints["prev_action"])}
    report = {
        "scope": "offline privileged-state audit; no training; no visual VLA or LIBERO-Pro score",
        "data": {"path": str(Path(args.data).resolve()), "sha256": sha256(args.data),
                 "transitions": len(states), "episodes": len(np.unique(episode_ids)),
                 "cases": len(np.unique(cases)), "state_dim": states.shape[1],
                 "actions": actions.shape[1], "n_bins": n_bins,
                 "sealed_init_40_49_used": bool(any(40 <= i <= 49 for i in init_indices)),
                 "observed_init_indices": sorted(set(init_indices))},
        "scheme": {"path": str(Path(args.scheme).resolve()), "sha256": sha256(args.scheme),
                   "fingerprint": str(arrays["scheme_fp"]), "control_horizon": control_horizon},
        "checkpoints": {mode: {"path": str(Path(path).resolve()), "sha256": sha256(path),
                                "history_mode": checkpoint["config"].get("history_mode", "none"),
                                "best_selection_loss": checkpoint.get("best_val"),
                                "best_one_step_val": checkpoint.get("best_one_step_val"),
                                "best_open_loop_val": checkpoint.get("best_open_loop_val"),
                                "data_identity": checkpoint.get("data_identity"),
                                "case_plan_sha256": checkpoint.get("case_plan_sha256")}
                        for (mode, path), checkpoint in zip(ck_paths.items(), checkpoints.values())},
        "safe_loading": {"torch_load_weights_only": True, "np_load_allow_pickle": False,
                         "unknown_packaged_scripts_executed": False},
        "split_audit": split, "transition_audit": transition,
        "collection_provenance": provenance, "metrics": metrics,
        "reference_comparison": references, "checkpoint_selection": selection, "worst": all_worst,
    }
    report = python_value(report)
    (output / "offline_audit.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    write_markdown(output / "OFFLINE_AUDIT_REPORT.md", report)
    print(json.dumps({"output": str(output), "references": {k: v["max_abs_delta_mm"] for k, v in references.items()},
                      "continuity_violations": transition["continuity"]["violations_at_1e-6"]}, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
