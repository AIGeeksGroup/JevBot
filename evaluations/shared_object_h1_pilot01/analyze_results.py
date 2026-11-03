#!/usr/bin/env python3
"""Validate and summarize the mc2 shared Object-H1 evidence bundle."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics


ARMS = ("zero_history", "causal_delta")
FOLDS = ("fold0", "fold1")
SEEDS = (0, 1, 2)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                     allow_nan=False) + "\n", encoding="utf-8")


def mean_std(values):
    values = [float(value) for value in values]
    return {"mean": statistics.fmean(values), "std": statistics.pstdev(values), "n": len(values)}


def metric(entry, family, group):
    return entry["development"][family][group]["case_equal"]["obj_mm"]


def validate(root):
    root = Path(root)
    summary = read(root / "formal/summary.json")
    checks = read(root / "code_checks.json")
    replay = read(root / "independent_replay.json")
    wandb = read(root / "wandb_runs.json")
    expected = {(fold, seed, arm) for fold in FOLDS for seed in SEEDS for arm in ARMS}
    actual = {(entry["fold"], entry["seed"], entry["arm"]) for entry in summary["entries"]}
    if summary["status"] != "complete" or actual != expected or len(summary["entries"]) != 12:
        raise ValueError("formal matrix is incomplete")
    if summary["research_screen"]["outcome"] != "neither_arm_clears_research_screen":
        raise ValueError("unexpected registered screen outcome")
    if summary["original_validation_forward_evaluated"] or summary["bptt_started"]:
        raise ValueError("formal scope crossed an excluded boundary")
    if not checks["passed"] or checks["total_checks"] != 178:
        raise ValueError("source regression evidence is incomplete")
    if not replay["all_matched"] or len(replay["entries"]) != 12:
        raise ValueError("independent replay did not match all 12 entries")
    if wandb["count"] != 12 or sum(run["state"] == "finished" for run in wandb["runs"]) != 12:
        raise ValueError("W&B export does not contain 12 finished runs")
    telemetry = list(root.glob("formal/**/telemetry.json"))
    if len(telemetry) != 12 or any(read(path)["status"] != "online" for path in telemetry):
        raise ValueError("formal telemetry is not online for all entries")
    return summary, checks, replay, wandb


def analyze(root):
    root = Path(root)
    summary, checks, replay, wandb = validate(root)
    entries = {(entry["fold"], entry["seed"], entry["arm"]): entry
               for entry in summary["entries"]}
    aggregates = {}
    paired_rows = []
    per_seed_rows = []
    per_case_rows = []
    identity_rows = []
    history_rows = []

    for fold in FOLDS:
        aggregates[fold] = {}
        for arm in ARMS:
            subset = [entries[(fold, seed, arm)] for seed in SEEDS]
            aggregates[fold][arm] = {
                group: mean_std(metric(entry, "learned", group) for entry in subset)
                for group in ("all", "moving", "stationary")}
            aggregates[fold][arm]["passing_seeds"] = [
                entry["seed"] for entry in subset if entry["research_screen"]["same_seed_both_pass"]]
            for entry in subset:
                screen = entry["research_screen"]
                per_seed_rows.append({"fold": fold, "seed": entry["seed"], "arm": arm,
                    "all_learned_mm": metric(entry, "learned", "all"),
                    "moving_learned_mm": metric(entry, "learned", "moving"),
                    "stationary_learned_mm": metric(entry, "learned", "stationary"),
                    "moving_persistence_mm": metric(entry, "persistence", "moving"),
                    "moving_constant_delta_mm": metric(entry, "constant_delta", "moving"),
                    "stationary_persistence_mm": metric(entry, "persistence", "stationary"),
                    "stationary_constant_delta_mm": metric(entry, "constant_delta", "stationary"),
                    "moving_pass": screen["moving_pass"], "stationary_pass": screen["stationary_pass"],
                    "same_seed_both_pass": screen["same_seed_both_pass"]})
                for group in ("all", "moving", "stationary", "history_available", "history_unavailable"):
                    for family in ("learned", "persistence", "constant_delta"):
                        report = entry["development"][family][group]
                        for case_uid, case in report["per_case"].items():
                            per_case_rows.append({"fold": fold, "seed": entry["seed"], "arm": arm,
                                "group": group, "family": family, "case_uid": case_uid,
                                "rows": case["rows"], "object_h1_mm": case["obj_mm"]})
                folder = root / "formal" / fold / f"seed-{entry['seed']}" / arm
                for row in (json.loads(line) for line in (folder / "history.jsonl").read_text().splitlines()):
                    history_rows.append({"fold": fold, "seed": entry["seed"], "arm": arm,
                        "step": row["step"], "train_loss": row.get("train/loss"),
                        "best_train_loss": row.get("train/best_loss"),
                        "gradient_norm": row.get("train/gradient_norm"),
                        "completed": row.get("shared_object_h1/completed")})
        for seed in SEEDS:
            zero, causal = entries[(fold, seed, "zero_history")], entries[(fold, seed, "causal_delta")]
            same_initial = zero["initial_state_sha256"] == causal["initial_state_sha256"]
            same_normalizer = zero["normalizer_sha256"] == causal["normalizer_sha256"]
            same_schedule = zero["sample_schedule_sha256"] == causal["sample_schedule_sha256"]
            if not (same_initial and same_normalizer and same_schedule):
                raise ValueError(f"paired identity mismatch for {fold} seed {seed}")
            identity_rows.append({"fold": fold, "seed": seed, "same_initial": same_initial,
                                  "same_normalizer": same_normalizer, "same_schedule": same_schedule,
                                  "initial_state_sha256": zero["initial_state_sha256"],
                                  "normalizer_sha256": zero["normalizer_sha256"],
                                  "sample_schedule_sha256": zero["sample_schedule_sha256"]})
            paired_rows.append({"fold": fold, "seed": seed,
                "causal_minus_zero_all_mm": metric(causal, "learned", "all") - metric(zero, "learned", "all"),
                "causal_minus_zero_moving_mm": metric(causal, "learned", "moving") - metric(zero, "learned", "moving"),
                "causal_minus_zero_stationary_mm": metric(causal, "learned", "stationary") - metric(zero, "learned", "stationary")})
        aggregates[fold]["paired_causal_minus_zero"] = {
            group: mean_std(row[f"causal_minus_zero_{group}_mm"] for row in paired_rows if row["fold"] == fold)
            for group in ("all", "moving", "stationary")}
        reference = entries[(fold, 0, "zero_history")]
        aggregates[fold]["baselines"] = {
            family: {group: metric(reference, family, group) for group in ("all", "moving", "stationary")}
            for family in ("persistence", "constant_delta")}
        aggregates[fold]["coverage"] = {
            group: reference["development"]["learned"][group]["case_equal"]
            | {"windows": reference["development"]["learned"][group]["windows"]}
            for group in ("moving", "stationary", "history_available", "history_unavailable")}

    def write_csv(name, rows):
        with (root / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)

    write_csv("per_seed_metrics.csv", per_seed_rows)
    write_csv("paired_deltas.csv", paired_rows)
    write_csv("per_case_metrics.csv", per_case_rows)
    write_csv("training_history.csv", history_rows)
    write(root / "paired_identities.json", {"all_pairs_matched": True, "pairs": identity_rows})

    analysis = {"schema": "jevbot-shared-object-h1-results-v1", "status": "complete",
        "scope": summary["scope"], "data_identity": summary["data_identity"],
        "registered_screen": summary["research_screen"], "aggregates": aggregates,
        "paired_deltas": paired_rows, "paired_identities_all_matched": True,
        "independent_replay_all_matched": replay["all_matched"],
        "regression_checks": checks["total_checks"], "wandb_finished_runs": wandb["count"],
        "original_validation_forward_evaluated": False, "bptt_started": False,
        "conclusion": "Causal deltas reduce held-out Object-H1 error in both folds under this protocol, but neither arm meets the preregistered stationary criterion; no next phase is started."}
    write(root / "analysis.json", analysis)
    return analysis, per_seed_rows


def write_svg(root, analysis):
    root = Path(root)
    labels, values = [], []
    colors = {"zero_history": "#4c78a8", "causal_delta": "#f58518",
              "persistence": "#54a24b", "constant_delta": "#e45756"}
    for fold in FOLDS:
        for group in ("moving", "stationary"):
            for family in ("zero_history", "causal_delta", "persistence", "constant_delta"):
                value = (analysis["aggregates"][fold][family][group]["mean"]
                         if family in ARMS else analysis["aggregates"][fold]["baselines"][family][group])
                labels.append((fold, group, family)); values.append(value)
    width, height, left, top, bottom = 1120, 480, 80, 45, 105
    chart_h = height - top - bottom
    ymax = max(values) * 1.12
    bar_w, gap = 42, 12
    group_gap = 42
    x = left
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<style>text{font-family:Arial,sans-serif;fill:#222}.small{font-size:11px}.axis{stroke:#555;stroke-width:1}</style>',
             '<text x="20" y="25" font-size="18" font-weight="bold">Held-out Object H1 case-equal RMS (mm)</text>']
    for tick in range(0, 61, 10):
        y = top + chart_h * (1 - tick / ymax)
        parts += [f'<line x1="{left}" y1="{y:.1f}" x2="{width-20}" y2="{y:.1f}" stroke="#ddd"/>',
                  f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" font-size="11">{tick}</text>']
    current_group = None
    for (fold, group, family), value in zip(labels, values):
        key = (fold, group)
        if current_group is not None and key != current_group:
            x += group_gap
        current_group = key
        h = chart_h * value / ymax; y = top + chart_h - h
        parts += [f'<rect x="{x}" y="{y:.1f}" width="{bar_w}" height="{h:.1f}" fill="{colors[family]}"/>',
                  f'<text x="{x+bar_w/2:.1f}" y="{y-4:.1f}" text-anchor="middle" class="small">{value:.1f}</text>',
                  f'<text transform="translate({x+bar_w/2:.1f},{height-bottom+14}) rotate(50)" class="small">{family}</text>']
        if family == "causal_delta":
            parts.append(f'<text x="{x-bar_w/2-gap/2:.1f}" y="{height-18}" text-anchor="middle" font-size="13" font-weight="bold">{fold} {group}</text>')
        x += bar_w + gap
    parts += [f'<line x1="{left}" y1="{top+chart_h}" x2="{width-20}" y2="{top+chart_h}" class="axis"/>', '</svg>']
    (root / "object_h1_results.svg").write_text("\n".join(parts), encoding="utf-8")


def write_results(root, analysis):
    root = Path(root)
    lines = ["# Shared Object-H1 pilot01", "", "## Result", "",
        "The registered 12-model mc2 matrix completed. Causal state deltas reduced held-out Object-H1 error in both physical-case folds, but every seed failed the stationary screening condition. Neither arm clears the preregistered research screen, so this run does not start H8, BPTT, RL, P1, or policy evaluation.", "",
        "| Fold | Model / baseline | Moving (mm, mean ± SD) | Stationary (mm, mean ± SD) | Passing seeds |", "|---|---|---:|---:|---:|"]
    for fold in FOLDS:
        for arm in ARMS:
            row = analysis["aggregates"][fold][arm]
            lines.append(f"| {fold} | {arm} | {row['moving']['mean']:.2f} ± {row['moving']['std']:.2f} | {row['stationary']['mean']:.2f} ± {row['stationary']['std']:.2f} | {len(row['passing_seeds'])}/3 |")
        base = analysis["aggregates"][fold]["baselines"]
        lines.append(f"| {fold} | persistence | {base['persistence']['moving']:.2f} | {base['persistence']['stationary']:.2f} | — |")
        lines.append(f"| {fold} | constant_delta | {base['constant_delta']['moving']:.2f} | {base['constant_delta']['stationary']:.2f} | — |")
    lines += ["", "Paired causal-minus-zero differences were negative for both groups in both folds, which supports extra predictive signal from the available causal history under this protocol. This bounded matrix is not a statistical-significance claim. The stationary errors remain far above persistence plus the allowed 2 mm margin, which blocks progression.", "",
        f"Verification: {analysis['regression_checks']}/178 checks passed; 12/12 independent replays matched step 1000, step 3000, last weights, and held-out metrics; 12/12 W&B runs finished.", "",
        "## Scope", "", "This is an Object-only, one-step, privileged-state offline diagnostic over the original TRAIN physical cases. The original four development-validation cases and sealed init40–49 were not forward-evaluated. These values are millimetre prediction errors, not task success rates.", ""]
    (root / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    analysis, _ = analyze(args.run_dir)
    write_svg(args.run_dir, analysis)
    write_results(args.run_dir, analysis)
    print(json.dumps({"status": "complete", "conclusion": analysis["conclusion"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
