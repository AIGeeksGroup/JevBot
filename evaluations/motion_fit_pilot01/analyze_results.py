#!/usr/bin/env python3
"""Audit motion-fit pilot01 and export group-specific worst-window evidence."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


SPLITS = ("fit", "other_train_cases", "validation")
HORIZONS = ("H1", "H8")
GROUPS = ("all", "moving", "stationary")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def provenance_records(data_path: Path) -> dict[str, dict]:
    with np.load(data_path, allow_pickle=False) as arrays:
        shards = json.loads(str(arrays["shard_provenance_json"].item()))
    records = {}
    for shard in shards:
        offset = shard["episode_offset"]
        for record in shard["metadata"]["episode_records"]:
            records[record["uid"]] = {"global_episode": offset + record["episode"], **record}
    return records


def load_reports(formal: Path) -> dict[int, dict]:
    return {index: json.loads((formal / f"case-{index:02d}" / "none-seed0" / "report.json").read_text())
            for index in range(1, 4)}


def group_metric(report: dict, split: str, horizon: str, group: str, model: str) -> dict:
    block = report[split][horizon][model][group]
    equal = block["case_equal"]
    return {"windows": block["windows"], "cases": equal["cases"],
            "eef_mm": equal["eef_mm"], "object_mm": equal["obj_mm"]}


def write_metrics(root: Path, reports: dict[int, dict]) -> None:
    fields = ["case_index", "split", "horizon", "group", "cases", "windows",
              "learned_eef_mm", "persistence_eef_mm", "delta_eef_mm",
              "learned_object_mm", "persistence_object_mm", "delta_object_mm"]
    with (root / "all_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, report in reports.items():
            for split in SPLITS:
                for horizon in HORIZONS:
                    for group in GROUPS:
                        learned = group_metric(report, split, horizon, group, "learned")
                        base = group_metric(report, split, horizon, group, "persistence")
                        writer.writerow({"case_index": index, "split": split, "horizon": horizon,
                            "group": group, "cases": learned["cases"], "windows": learned["windows"],
                            "learned_eef_mm": learned["eef_mm"], "persistence_eef_mm": base["eef_mm"],
                            "delta_eef_mm": learned["eef_mm"] - base["eef_mm"],
                            "learned_object_mm": learned["object_mm"],
                            "persistence_object_mm": base["object_mm"],
                            "delta_object_mm": learned["object_mm"] - base["object_mm"]})


def plot_loss(root: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for index in range(1, 4):
        history = root / "formal" / f"case-{index:02d}" / "none-seed0" / "history.jsonl"
        rows = [json.loads(line) for line in history.read_text().splitlines()]
        rows = [row for row in rows if "fit/objective" in row]
        ax.plot([row["step"] for row in rows], [row["fit/objective"] for row in rows],
                marker="o", markersize=3, label=f"case {index}")
    ax.set_yscale("log")
    ax.set_xlabel("Update")
    ax.set_ylabel("Fit objective (log scale)")
    ax.set_title("Motion-fit objective on three frozen 128-step prefixes")
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(root / "loss_curves.png", dpi=180)
    plt.close(fig)


def plot_group_bars(root: Path, reports: dict[int, dict], split: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2), sharey=False)
    x = np.arange(3)
    width = .36
    for ax, group in zip(axes, ("moving", "stationary")):
        learned = [group_metric(reports[i], split, "H8", group, "learned")["object_mm"] for i in range(1, 4)]
        base = [group_metric(reports[i], split, "H8", group, "persistence")["object_mm"] for i in range(1, 4)]
        ax.bar(x - width / 2, learned, width, label="learned")
        ax.bar(x + width / 2, base, width, label="persistence")
        ax.set_xticks(x, ["case 1", "case 2", "case 3"])
        ax.set_title(group)
        ax.set_ylabel("H8 object error (mm)")
        ax.grid(axis="y", alpha=.25)
    axes[0].legend()
    fig.suptitle(f"{split.replace('_', ' ')}: motion versus stationary control")
    fig.tight_layout()
    fig.savefig(root / f"{split}_h8_object_groups.png", dpi=180)
    plt.close(fig)


def export_worst_groups(root: Path, data_args: dict, cohort: dict) -> list[dict]:
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo / "rl"))
    from constrained_fit_core import (ContextResidual, context_features, eligible_starts,
                                      load_fit_data, rollout_tensors, validate_plan)

    data = load_fit_data(**data_args)
    contexts = context_features(data, "none")
    trace_dir = root / "group_traces"
    trace_dir.mkdir(exist_ok=True)
    records = []
    for entry in cohort["selected"]:
        index = entry["case_index"]
        folder = root / "formal" / f"case-{index:02d}" / "none-seed0"
        saved = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        config = saved["model_config"]
        model = ContextResidual(config["context"], hidden=config["hidden"], layers=config["layers"])
        model.load_state_dict(saved["model_state_dict"])
        model.eval()
        plan = json.loads((root / "formal" / "plans" / f"case-{index:02d}.json").read_text())
        fit_rows = validate_plan(data, plan)
        for horizon in (1, 8):
            starts = eligible_starts(data, fit_rows, horizon)
            indices = starts[:, None] + np.arange(horizon)[None, :]
            with torch.no_grad():
                prediction = rollout_tensors(model, torch.as_tensor(data.S[starts]),
                    torch.as_tensor(data.A[indices]), torch.as_tensor(contexts[starts]), "none").numpy()
            truth = data.S2[indices]
            object_steps = np.linalg.norm(data.S2[indices, 7:10] - data.S[indices, 7:10], axis=2) * 1000
            valid = (data.M[indices, 7:10] > .5).all(axis=(1, 2))
            moving = valid & (object_steps > 1.0).any(axis=1)
            stationary = valid & ~(object_steps > 1.0).any(axis=1)
            object_error = np.linalg.norm(prediction[:, -1, 7:10] - truth[:, -1, 7:10], axis=1) * 1000
            eef_error = np.linalg.norm(prediction[:, -1, :3] - truth[:, -1, :3], axis=1) * 1000
            persistence_object = np.linalg.norm(data.S[starts, 7:10] - truth[:, -1, 7:10], axis=1) * 1000
            for group, mask in (("moving", moving), ("stationary", stationary)):
                positions = np.flatnonzero(mask)
                if not len(positions):
                    raise ValueError(f"case {index} H{horizon} has no {group} windows")
                chosen = int(positions[np.argmax(object_error[positions])])
                name = f"case-{index:02d}_h{horizon}_{group}.npz"
                np.savez_compressed(trace_dir / name, start_row=starts[chosen],
                    row_indices=indices[chosen], initial_state=data.S[starts[chosen]],
                    actions=data.A[indices[chosen]], prediction=prediction[chosen], truth=truth[chosen],
                    masks=data.M[indices[chosen]], object_step_movement_mm=object_steps[chosen],
                    learned_object_endpoint_mm=object_error[chosen], learned_eef_endpoint_mm=eef_error[chosen],
                    persistence_object_endpoint_mm=persistence_object[chosen],
                    episode_uid=np.asarray(entry["episode_uid"]), case_uid=np.asarray(entry["case_uid"]))
                records.append({"case_index": index, "horizon": horizon, "group": group,
                    "start_row": int(starts[chosen]), "episode_uid": entry["episode_uid"],
                    "case_uid": entry["case_uid"], "learned_eef_endpoint_mm": float(eef_error[chosen]),
                    "learned_object_endpoint_mm": float(object_error[chosen]),
                    "persistence_object_endpoint_mm": float(persistence_object[chosen]), "trace_file": name})

    fields = list(records[0])
    with (root / "worst_group_windows.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(records)
    return records


def plot_worst_group_traces(root: Path) -> None:
    for index in range(1, 4):
        fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.2), sharex=True)
        for row, group in enumerate(("moving", "stationary")):
            path = root / "group_traces" / f"case-{index:02d}_h8_{group}.npz"
            with np.load(path, allow_pickle=False) as arrays:
                truth = arrays["truth"][:, 7:10]
                prediction = arrays["prediction"][:, 7:10]
                initial = arrays["initial_state"][7:10]
                start = int(arrays["start_row"])
            t = np.arange(1, len(truth) + 1)
            for col, axis in enumerate("xyz"):
                axes[row, col].plot(t, truth[:, col], marker="o", label="truth")
                axes[row, col].plot(t, prediction[:, col], marker="o", label="learned")
                axes[row, col].plot(t, np.full(len(t), initial[col]), linestyle="--", label="persistence")
                axes[row, col].set_title(f"{group} object {axis}; row {start}")
                axes[row, col].set_xlabel("Horizon step")
                axes[row, col].set_ylabel("Position (m)")
                axes[row, col].grid(alpha=.25)
        axes[0, 0].legend()
        fig.suptitle(f"Worst object-error fit windows for case {index}")
        fig.tight_layout()
        fig.savefig(root / f"worst_group_traces_case{index:02d}.png", dpi=180)
        plt.close(fig)


def metric_cell(report: dict, split: str, horizon: str, group: str, axis: str) -> str:
    learned = group_metric(report, split, horizon, group, "learned")[axis]
    base = group_metric(report, split, horizon, group, "persistence")[axis]
    return f"{learned:.2f}/{base:.2f} ({learned-base:+.2f})"


def result_table(reports: dict[int, dict], split: str, horizon: str) -> list[str]:
    lines = ["| Case | EEF all | Object all | Object moving | Object stationary |",
             "|---:|---:|---:|---:|---:|"]
    for index in range(1, 4):
        report = reports[index]
        lines.append(f"| {index} | {metric_cell(report, split, horizon, 'all', 'eef_mm')} | "
            f"{metric_cell(report, split, horizon, 'all', 'object_mm')} | "
            f"{metric_cell(report, split, horizon, 'moving', 'object_mm')} | "
            f"{metric_cell(report, split, horizon, 'stationary', 'object_mm')} |")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_root", type=Path)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--scheme", required=True, type=Path)
    ap.add_argument("--case-plan", required=True, type=Path)
    ap.add_argument("--reference-checkpoint", required=True, type=Path)
    args = ap.parse_args()
    root = args.run_root.resolve()
    formal = root / "formal"
    cohort = json.loads((root / "plans" / "cohort.json").read_text())
    summary = json.loads((formal / "summary.json").read_text())
    checks = json.loads((root / "code_checks.json").read_text())
    if summary["status"] != "complete" or not checks["passed"] or len(summary["results"]) != 3:
        raise ValueError("Motion fit or code checks are incomplete")
    reports = load_reports(formal)
    records = provenance_records(args.data)

    write_metrics(root, reports)
    plot_loss(root)
    plot_group_bars(root, reports, "fit")
    plot_group_bars(root, reports, "validation")
    worst = export_worst_groups(root, {"data": args.data, "scheme": args.scheme,
        "case_plan": args.case_plan, "reference_checkpoint": args.reference_checkpoint}, cohort)
    plot_worst_group_traces(root)

    unknown = {}
    for index, report in reports.items():
        unknown[str(index)] = {split: {horizon: report[split][horizon]["learned"]["all"]["windows"]
            - report[split][horizon]["learned"]["moving"]["windows"]
            - report[split][horizon]["learned"]["stationary"]["windows"]
            for horizon in HORIZONS} for split in SPLITS}
    if any(value for case in unknown.values() for split in case.values() for value in split.values()):
        raise ValueError("Unexpected motion-unknown windows")

    cases = []
    for entry in cohort["selected"]:
        index = entry["case_index"]
        record = records[entry["episode_uid"]]
        report = reports[index]
        cases.append({"case_index": index, "global_episode": record["global_episode"],
            "init_idx": record["init_idx"], "episode_uid": entry["episode_uid"],
            "case_uid": entry["case_uid"], "moving_steps": entry["object_moving_steps"],
            "max_excursion_mm": entry["object_max_excursion_mm"], "best_step": report["best_step"],
            "seconds": report["seconds"], "wandb_url": report.get("wandb_url")})
    analysis = {"schema": "jevbot-motion-fit-analysis-v1", "diagnostic_only": True,
        "production_gate_evaluated": False, "bptt_started": False,
        "source_commit": "2dd717f02e9934f9681ca57c819fe74762e95661",
        "job_id": 80244, "job_elapsed_seconds": 45, "code_checks": checks["total_checks"],
        "cohort_identity": cohort["cohort_identity"], "motion_unknown_windows": unknown,
        "cases": cases, "worst_group_windows": worst,
        "conclusion": ("All three probes fit nonzero object motion better than persistence on their selected "
            "moving windows, including H1, but each hallucinates substantial motion on stationary windows. "
            "Independent validation remains unstable, so this is partial fit capacity rather than a usable shared world model.")}
    write_json(root / "analysis.json", analysis)

    lines = ["# JevBot motion-fit pilot01", "",
        "This train-only diagnostic fits three independent none/seed0 models. It is not a shared world model, BPTT, policy RL, or LIBERO-Pro evaluation.", "",
        f"- Source commit: `{analysis['source_commit']}`", "- Slurm job: `80244` (`COMPLETED`, exit `0:0`, 45 seconds, CPU-only)",
        f"- CPU checks: `{checks['total_checks']}` passed", f"- Cohort identity: `{cohort['cohort_identity']}`",
        "- Every reported split has zero motion-unknown windows.", "",
        "Cells are `learned/persistence (learned - persistence)` in millimetres; negative deltas improve on persistence.", "",
        "## Selected fit prefixes, H8", "", *result_table(reports, "fit", "H8"), "",
        "## Selected fit prefixes, H1", "", *result_table(reports, "fit", "H1"), "",
        "## Other training cases, H8", "", *result_table(reports, "other_train_cases", "H8"), "",
        "## Validation, H8", "", *result_table(reports, "validation", "H8"), "",
        "## Validation, H1", "", *result_table(reports, "validation", "H1"), "",
        "## Interpretation", "",
        "The moving-window signal is real: fit H8 object error improves by 65.88, 142.61, and 149.58 mm for cases 1–3. Fit H1 moving-object error also improves for all three cases. The same models invent motion on stationary controls: fit H8 stationary object error is 21.11, 16.15, and 17.19 mm while persistence is 0.065, 0.067, and 0.290 mm.", "",
        "Validation confirms the tradeoff rather than resolving it. H1 moving-object error beats persistence for all three probes, but H8 moving-object improvement is inconsistent and stationary drift becomes severe. The evidence supports partial nonzero-motion fit capacity and a failure to distinguish when the object should remain still. It does not establish a reliable shared model, state sufficiency, or a production/BPTT gate.", "",
        "The package includes checkpoints, histories, full per-split metrics, source/input hashes, raw worst moving/stationary arrays, plots, Slurm logs, and W&B links."]
    (root / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    source_commit = root / "source_snapshot" / "SOURCE_COMMIT"
    if not source_commit.exists():
        source_commit = root.parent.parent / "source" / "SOURCE_COMMIT"
    write_json(root / "PROVENANCE.json", {"source_commit": analysis["source_commit"],
        "source_commit_file_sha256": digest(source_commit), "inputs": cohort["source_hashes"],
        "cohort_sha256": digest(root / "plans" / "cohort.json"),
        "code_checks_sha256": digest(root / "code_checks.json"),
        "formal_summary_sha256": digest(formal / "summary.json"),
        "analysis_script_sha256": digest(Path(__file__).resolve())})


if __name__ == "__main__":
    main()
