#!/usr/bin/env python3
"""Build the auditable tables and figures for constrained-fit pilot01."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CONTEXTS = ("none", "prev_action", "state_delta")
SPLITS = ("fit", "other_train_cases", "validation")
HORIZONS = ("H1", "H8")
MODELS = ("learned", "persistence")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def pct_delta(value: float, baseline: float) -> float:
    return 100.0 * (value / baseline - 1.0)


def result_map(summary: dict) -> dict:
    return {entry["context"]: entry for entry in summary["results"]}


def write_metrics(root: Path, results: dict) -> None:
    fields = ["context", "split", "horizon", "model", "cases", "eef_mm", "object_mm"]
    with (root / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for context in CONTEXTS:
            for split in SPLITS:
                for horizon in HORIZONS:
                    for model in MODELS:
                        row = results[context][split][horizon][model]["all"]["case_equal"]
                        writer.writerow({"context": context, "split": split, "horizon": horizon,
                            "model": model, "cases": row["cases"], "eef_mm": row["eef_mm"],
                            "object_mm": row["obj_mm"]})


def plot_loss(root: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for context in CONTEXTS:
        rows = [json.loads(line) for line in
            (root / "formal" / f"{context}-seed0" / "history.jsonl").read_text().splitlines()]
        rows = [row for row in rows if "fit/objective" in row]
        ax.plot([row["step"] for row in rows], [row["fit/objective"] for row in rows],
                marker="o", markersize=3, label=context)
    ax.set_yscale("log")
    ax.set_xlabel("Update")
    ax.set_ylabel("Fit objective (log scale)")
    ax.set_title("Constrained fit objective on the frozen 128-step prefix")
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(root / "loss_curves.png", dpi=180)
    plt.close(fig)


def plot_h8(root: Path, results: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.0), sharex=True)
    x = np.arange(len(CONTEXTS))
    width = .36
    for col, split in enumerate(("other_train_cases", "validation")):
        for row_index, (axis_name, label) in enumerate((("eef_mm", "EEF error (mm)"),
                                                        ("obj_mm", "Object error (mm)"))):
            ax = axes[row_index, col]
            learned = [results[c][split]["H8"]["learned"]["all"]["case_equal"][axis_name]
                       for c in CONTEXTS]
            baseline = [results[c][split]["H8"]["persistence"]["all"]["case_equal"][axis_name]
                        for c in CONTEXTS]
            ax.bar(x - width / 2, learned, width, label="learned")
            ax.bar(x + width / 2, baseline, width, label="persistence")
            ax.set_title(split.replace("_", " "))
            ax.set_ylabel(label)
            ax.set_xticks(x, CONTEXTS, rotation=15)
            ax.grid(axis="y", alpha=.25)
    axes[0, 0].legend()
    fig.suptitle("Independent H8 error: learned model versus persistence")
    fig.tight_layout()
    fig.savefig(root / "h8_independent_comparison.png", dpi=180)
    plt.close(fig)


def plot_worst_fit(root: Path, context: str) -> None:
    path = root / "formal" / f"{context}-seed0" / "worst_fit_h8.npz"
    with np.load(path, allow_pickle=False) as arrays:
        truth = arrays["truth"][0]
        prediction = arrays["prediction"][0]
        start = int(arrays["starts"][0])
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.2), sharex=True)
    t = np.arange(1, truth.shape[0] + 1)
    for col, axis in enumerate("xyz"):
        axes[0, col].plot(t, truth[:, col], marker="o", label="truth")
        axes[0, col].plot(t, prediction[:, col], marker="o", label="prediction")
        axes[0, col].set_title(f"EEF {axis}")
        axes[1, col].plot(t, truth[:, 7 + col], marker="o", label="truth")
        axes[1, col].plot(t, prediction[:, 7 + col], marker="o", label="prediction")
        axes[1, col].set_title(f"Object {axis}")
        axes[1, col].set_xlabel("Horizon step")
        for row in range(2):
            axes[row, col].grid(alpha=.25)
            axes[row, col].set_ylabel("Position (m)")
    axes[0, 0].legend()
    fig.suptitle(f"Worst ranked fit H8 window: {context}, start row {start}")
    fig.tight_layout()
    fig.savefig(root / f"worst_fit_h8_{context}.png", dpi=180)
    plt.close(fig)


def table_lines(results: dict, split: str) -> list[str]:
    lines = ["| Context | H1 EEF learned/base | H1 Obj learned/base | H8 EEF learned/base | H8 Obj learned/base |",
             "|---|---:|---:|---:|---:|"]
    for context in CONTEXTS:
        cells = []
        for horizon in HORIZONS:
            for axis in ("eef_mm", "obj_mm"):
                learned = results[context][split][horizon]["learned"]["all"]["case_equal"][axis]
                base = results[context][split][horizon]["persistence"]["all"]["case_equal"][axis]
                cells.append(f"{learned:.2f}/{base:.2f}")
        lines.append(f"| {context} | " + " | ".join(cells) + " |")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_root", type=Path)
    args = ap.parse_args()
    root = args.run_root.resolve()
    summary_path = root / "formal" / "summary.json"
    checks_path = root / "code_checks.json"
    plan_path = root / "fit_plan.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    checks = json.loads(checks_path.read_text(encoding="utf-8"))
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if summary["status"] != "complete" or not checks["passed"]:
        raise ValueError("Formal fit or code checks are incomplete")
    results = result_map(summary)

    write_metrics(root, results)
    plot_loss(root)
    plot_h8(root, results)
    for context in CONTEXTS:
        plot_worst_fit(root, context)

    analysis = {
        "schema": "jevbot-constrained-fit-analysis-v1",
        "diagnostic_only": True,
        "bptt_started": False,
        "production_gate_evaluated": False,
        "fit_episode_uid": plan["episode_uid"],
        "fit_rows": plan["fit_row_count"],
        "code_checks": checks["total_checks"],
        "source_commit": "a5662489d126257e7fb3484187098b8ed409fc99",
        "conclusion": (
            "All contexts fit EEF motion on the selected rollout, but independent validation remains worse "
            "than persistence for both EEF and object position. State-delta is the best learned validation "
            "variant, which is evidence of context sensitivity but does not establish state sufficiency."
        ),
        "validation_h8_percent_vs_persistence": {
            context: {axis: pct_delta(
                results[context]["validation"]["H8"]["learned"]["all"]["case_equal"][axis],
                results[context]["validation"]["H8"]["persistence"]["all"]["case_equal"][axis])
                for axis in ("eef_mm", "obj_mm")}
            for context in CONTEXTS
        },
        "wandb_urls": {context: results[context].get("wandb_url") for context in CONTEXTS},
    }
    dump(root / "analysis.json", analysis)

    lines = [
        "# JevBot constrained-fit pilot01",
        "",
        "This is a train-only capacity diagnostic on one failed training rollout. It is not BPTT, policy RL, LIBERO-Pro evaluation, or a production world model.",
        "",
        f"- Source commit: `{analysis['source_commit']}`",
        f"- Slurm job: `80195` (`COMPLETED`, exit `0:0`, 46 seconds, CPU-only)",
        f"- Fixed episode: `{plan['episode_uid']}`; first `{plan['fit_row_count']}` of `{plan['rollout_rows']}` transitions",
        f"- CPU checks: `{checks['total_checks']}` passed",
        f"- Data identity: `{plan['data_identity']}`",
        "- Model selection used fit rows only; other train cases and validation were evaluated after selection.",
        "",
        "Values below are case-equal EEF/object position error in millimetres, written as `learned/persistence`.",
        "",
        "## Selected fit rollout",
        "",
        *table_lines(results, "fit"),
        "",
        "## Other training cases (15 independent cases)",
        "",
        *table_lines(results, "other_train_cases"),
        "",
        "## Validation (4 independent cases)",
        "",
        *table_lines(results, "validation"),
        "",
        "## Interpretation",
        "",
        "All three variants learn the selected rollout's EEF motion: fit H8 EEF drops from the 211.45 mm persistence baseline to 26.46–29.00 mm. The object is almost static on that segment, so persistence remains much better for object position (0.56 mm versus 6.06–6.88 mm).",
        "",
        "The result does not generalize strongly. On validation H8, every learned variant is worse than persistence for both EEF and object position. State-delta is the best learned validation variant (355.96 mm EEF, 137.19 mm object), but persistence is still 290.16 mm and 103.95 mm. This supports context sensitivity and rollout-specific fit capacity; it does not establish state sufficiency and does not clear a production or BPTT gate.",
        "",
        "Raw worst-window arrays, per-case metrics, checkpoints, histories, W&B links, source hashes, and Slurm logs are included in this package.",
    ]
    (root / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    source_commit_file = root / "source_snapshot" / "SOURCE_COMMIT"
    if not source_commit_file.exists():
        source_commit_file = root.parent.parent / "source" / "SOURCE_COMMIT"
    provenance = {
        "source_commit": analysis["source_commit"],
        "source_commit_file_sha256": digest(source_commit_file),
        "inputs": plan["source_hashes"],
        "fit_plan_sha256": digest(plan_path),
        "code_checks_sha256": digest(checks_path),
        "formal_summary_sha256": digest(summary_path),
        "analysis_script_sha256": digest(Path(__file__).resolve()),
    }
    dump(root / "PROVENANCE.json", provenance)


if __name__ == "__main__":
    main()
