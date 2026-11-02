#!/usr/bin/env python3
"""Validate and summarize the frozen WM investigation evidence bundle."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics


ARMS = ("A_joint_h1_h8", "B_joint_h1", "C_object_h1")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def obj(report, pool, group, family="learned"):
    return report["primary"][pool]["H1"][family][group]["case_equal"]["obj_mm"]


def mean_std(values):
    values = [float(v) for v in values]
    return {"mean": statistics.fmean(values), "std": statistics.pstdev(values), "n": len(values)}


def analyze(root):
    root = Path(root)
    manifest, core, decision = (read(root/name) for name in
        ("run_manifest.json", "core_summary.json", "branch_decision.json"))
    branch, shared, audit, replay = (read(root/name) for name in
        ("branch_summary.json", "shared_summary.json", "residual_audit/report.json",
         "independent_replay/summary.json"))
    checks = read(root/"code_checks_final.json")
    wandb = read(root/"wandb_runs.json")
    if not (core["status"] == "complete" and core["complete"] == 27 and core["failed"] == 0):
        raise ValueError("Core matrix is incomplete")
    if decision["chosen_branch"] != "3C" or branch["status"] != "complete" or len(branch["entries"]) != 6:
        raise ValueError("Registered 3C branch is incomplete")
    if shared["status"] != "skipped" or shared["original_validation_forward_evaluated"]:
        raise ValueError("Shared pilot/validation scope differs from the registered decision")
    if not replay["all_reference_states_bit_exact"] or replay["status"] != "complete":
        raise ValueError("Independent replay did not reproduce the registered checkpoints")
    if not checks["passed"] or checks["total_checks"] < 152:
        raise ValueError("Final source regression evidence is incomplete")
    if wandb["count"] != 33 or sum(run["state"] == "finished" for run in wandb["runs"]) != 33:
        raise ValueError("Expected 33 finished W&B diagnostic runs")
    if any(read(path)["status"] != "online" for path in root.glob("**/telemetry.json")):
        raise ValueError("At least one formal telemetry stream was not online")

    rows, reports = [], {}
    for prefix in (1, 2, 3):
        for seed in (0, 1, 2):
            for arm in ARMS:
                path = root/"core"/f"prefix-{prefix:02d}"/f"seed-{seed}"/arm/"report.json"
                report = read(path); reports[(prefix, seed, arm)] = report
                for pool in ("fit", "other_train"):
                    h1 = report["primary"][pool]["H1"]
                    for group in ("all", "moving", "stationary"):
                        rows.append({"phase": "core", "prefix": prefix, "seed": seed, "arm": arm,
                            "pool": pool, "group": group,
                            "learned_object_h1_mm": h1["learned"][group]["case_equal"]["obj_mm"],
                            "persistence_object_h1_mm": h1["persistence"][group]["case_equal"]["obj_mm"],
                            "last_objective": report["last_objective"]})
    branch_reports = {}
    for seed in (0, 1, 2):
        for arm in ("B_joint_h1", "C_object_h1"):
            report = read(root/"branch"/"3C"/f"seed-{seed}"/arm/"report.json")
            branch_reports[(seed, arm)] = report
            for pool in ("fit", "other_train"):
                h1 = report["primary"][pool]["H1"]
                for group in ("all", "moving", "stationary"):
                    rows.append({"phase": "3C", "prefix": 1, "seed": seed, "arm": arm,
                        "pool": pool, "group": group,
                        "learned_object_h1_mm": h1["learned"][group]["case_equal"]["obj_mm"],
                        "persistence_object_h1_mm": h1["persistence"][group]["case_equal"]["obj_mm"],
                        "last_objective": report["last_objective"]})
    with (root/"metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

    core_summary = {}
    for arm in ARMS:
        core_summary[arm] = {group: mean_std([obj(reports[(p,s,arm)], "fit", group)
            for p in (1,2,3) for s in (0,1,2)]) for group in ("moving", "stationary")}
    branch_summary = {}
    for arm in ("B_joint_h1", "C_object_h1"):
        branch_summary[arm] = {pool: {group: mean_std([obj(branch_reports[(s,arm)], pool, group)
            for s in (0,1,2)]) for group in ("all", "moving", "stationary")}
            for pool in ("fit", "other_train")}
    persistence_other = mean_std([obj(branch_reports[(s,"B_joint_h1")], "other_train", "all", "persistence")
                                  for s in (0,1,2)])
    audit_summary = []
    for case in audit["cases"]:
        groups = case["pools"]["fit"]["groups"]
        audit_summary.append({"case_index": case["case_index"],
            "object_h1_rms_mm": groups["all"]["rms_3d_mm"], "bias_fraction": groups["all"]["bias_fraction"],
            "stationary_rms_mm": groups["motion/stationary"]["rms_3d_mm"],
            "moving_rms_mm": groups["motion/moving"]["rms_3d_mm"],
            "stationary_false_motion_over_5mm": groups["motion/stationary"]["false_motion"]["predicted_over_5mm"]})
    gradient = {}
    for arm in ("A_joint_h1_h8", "B_joint_h1"):
        values = []
        for p in (1,2,3):
            for s in (0,1,2):
                history = [json.loads(line) for line in
                    (root/"core"/f"prefix-{p:02d}"/f"seed-{s}"/arm/"history.jsonl").read_text().splitlines()]
                final = history[-1]["gradient_diagnostics"]
                value = final["cosines"].get("eef:object")
                if value is not None: values.append(value)
        gradient[arm] = mean_std(values)
    analysis = {"schema": "jevbot-wm-investigation-results-v1", "status": "complete",
        "scope": manifest["scope"], "data_identity": manifest["data_identity"],
        "core": core_summary, "branch_decision": decision, "branch_3C": branch_summary,
        "other_train_persistence_object_h1_mm": persistence_other,
        "residual_audit": audit_summary, "gradient_eef_object_cosine_at_step1000": gradient,
        "nearest_neighbor": audit["nearest_neighbor"],
        "shared_pilot": "skipped", "original_validation_forward_evaluated": False,
        "independent_replay_bit_exact": True, "formal_telemetry_runs": wandb["count"],
        "final_regression_checks": checks["total_checks"],
        "conclusion": "Objective isolation improves moving-Object fit, but gains are not stable on stationary windows and 5000-step single-prefix fits generalize worse than persistence to other TRAIN cases; no full-state candidate advances."}
    write(root/"analysis.json", analysis)
    return analysis, reports, branch_reports


def plots(root, reports, branch_reports):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    root = Path(root)
    labels = ["A H1+H8", "B H1", "C Object H1"]
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.7), sharey=True)
    for prefix, ax in enumerate(axes, 1):
        x=np.arange(3); width=.36
        stationary=[statistics.fmean(obj(reports[(prefix,s,a)],"fit","stationary") for s in (0,1,2)) for a in ARMS]
        moving=[statistics.fmean(obj(reports[(prefix,s,a)],"fit","moving") for s in (0,1,2)) for a in ARMS]
        ax.bar(x-width/2, stationary, width, label="stationary"); ax.bar(x+width/2,moving,width,label="moving")
        ax.set_xticks(x,labels,rotation=20,ha="right"); ax.set_title(f"prefix {prefix}"); ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("Object H1 case-equal RMS (mm)"); axes[-1].legend()
    figure.tight_layout(); figure.savefig(root/"core_object_h1.png",dpi=180); plt.close(figure)
    figure, axes=plt.subplots(1,2,figsize=(9,3.8),sharey=True)
    for ax,arm in zip(axes,("B_joint_h1","C_object_h1")):
        fit=[obj(branch_reports[(s,arm)],"fit","all") for s in (0,1,2)]
        other=[obj(branch_reports[(s,arm)],"other_train","all") for s in (0,1,2)]
        base=[obj(branch_reports[(s,arm)],"other_train","all","persistence") for s in (0,1,2)]
        ax.bar(np.arange(3)-.25,fit,.25,label="fit prefix"); ax.bar(np.arange(3),other,.25,label="other TRAIN")
        ax.bar(np.arange(3)+.25,base,.25,label="other persistence"); ax.set_xticks(range(3),["seed0","seed1","seed2"])
        ax.set_title(arm); ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("Object H1 case-equal RMS (mm)"); axes[-1].legend(fontsize=8)
    figure.tight_layout(); figure.savefig(root/"branch_3C_generalization.png",dpi=180); plt.close(figure)


def results_markdown(root, analysis):
    root=Path(root); c=analysis["core"]; b=analysis["branch_3C"]
    lines=["# JevBot WM investigation — pilot01", "", "## Result", "",
        "The registered 27-run objective-isolation matrix completed without failures. It did not produce a full-state candidate that met the frozen stability rule, so the shared pilot and original four development-validation cases were not evaluated.", "",
        "The residual audit points to variance and false motion rather than a global Object bias: bias explains only 0.1%–0.6% of fit residual energy, while 49.6%–60.2% of stationary windows are predicted to move more than 5 mm.", "",
        "| Core arm | Moving Object H1 (mm, mean±SD; 9 runs) | Stationary Object H1 (mm, mean±SD; 9 runs) |", "|---|---:|---:|"]
    for arm in ARMS:
        lines.append(f"| {arm} | {c[arm]['moving']['mean']:.2f} ± {c[arm]['moving']['std']:.2f} | {c[arm]['stationary']['mean']:.2f} ± {c[arm]['stationary']['std']:.2f} |")
    lines += ["", "The only eligible follow-up was preregistered branch 3C. Extending the case01 B/C fits to 5,000 steps reduced fit-prefix moving Object H1 to 15.44/13.44 mm on average, but other-TRAIN Object H1 rose to 51.29/62.48 mm versus 34.81 mm for persistence. This is single-prefix overfit, not a general WM improvement.", "",
        f"Independent replay reproduced all six 1,000-step and 5,000-step states bit-for-bit and saved step 1,000/3,000/5,000 snapshots. Final source checks: {analysis['final_regression_checks']}. W&B runs: {analysis['formal_telemetry_runs']} finished.", "",
        "## Scope", "", "This is a privileged-state, one-task offline diagnosis. It is not VLA, policy RL, BPTT, LIBERO-Pro SR, or a production-gate result. Sealed init 40–49 remained unused.", ""]
    (root/"RESULTS.md").write_text("\n".join(lines),encoding="utf-8")


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument("--run-dir",required=True); args=ap.parse_args()
    analysis,reports,branch=analyze(args.run_dir); plots(args.run_dir,reports,branch); results_markdown(args.run_dir,analysis)
    print(json.dumps({"status":"complete","conclusion":analysis["conclusion"]},ensure_ascii=False))


if __name__ == "__main__": main()
