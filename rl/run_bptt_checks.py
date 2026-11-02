#!/usr/bin/env python3
"""Run the CPU behavioural regressions and optionally save their source identity."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", help="JSON with test exits, versions and checked source hashes")
    args = ap.parse_args()
    root = Path(__file__).resolve().parent.parent
    suites = ["rl/test_mbrl_smoke.py", "rl/test_bptt_policy.py", "rl/test_collection_contract.py",
              "rl/test_world_model_pipeline.py", "rl/test_goal_calibration.py",
              "rl/test_wm_history_recovery.py", "rl/test_bptt_history_context.py",
              "rl/test_recovery_collection.py", "rl/test_wm_report_upload.py", "test_wandb_credentials.py",
              "rl/test_constrained_fit_core.py", "rl/test_constrained_fit_cli.py",
              "rl/test_motion_fit.py", "rl/test_motion_fit_eval.py",
              "rl/test_wm_objective_isolation.py", "rl/test_wm_residual_audit.py",
              "rl/test_object_h1_core.py", "rl/test_shared_object_h1.py"]
    results = []
    env = dict(os.environ, PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for suite in suites:
        start = time.monotonic()
        cp = subprocess.run([sys.executable, "-B", str(root / suite)], cwd=root, env=env,
                            capture_output=True, text=True, encoding="utf-8", errors="replace")
        output = cp.stdout + cp.stderr
        result = {"suite": suite, "exit_code": cp.returncode,
                  "seconds": round(time.monotonic() - start, 3), "output": output}
        count = re.search(r"Ran (\d+) tests?", output)
        result["checks"] = int(count.group(1)) if count else len(re.findall(r"\[test\] \w+ PASS", output))
        results.append(result)
        print(f"{suite}: {'PASS' if cp.returncode == 0 else 'FAIL'} ({result['seconds']}s)", flush=True)
        if cp.returncode:
            print(output, flush=True)
    import numpy
    import torch
    files = sorted(p for p in (root / "rl").glob("*.py") if "rl/"+p.name in suites or p.name in {
        "world_model.py", "mbrl_jev.py", "env_libero.py", "merge_shards.py", "collect_transitions.py",
        "world_state_contract.py", "policy_loading.py", "run_bptt_checks.py", "calibrate_bptt_goal.py",
        "action_context.py", "case_identity.py", "recovery_collection.py", "make_recovery_plan.py", "upload_wm_report.py",
        "constrained_fit.py", "constrained_fit_core.py", "motion_fit.py", "shared_object_h1.py", "object_h1_core.py",
        "wm_objective_isolation.py", "wm_residual_audit.py", "wm_independent_replay.py"})
    files += [root/name for name in ("wandb_credentials.py", "monitor_wandb.py", "test_wandb_credentials.py")]
    files += [root/'jev_train.py', root/'evaluations/bptt_h8_diagnostic_mc2_20261030/upload_wandb.py']
    report = {"passed": all(r["exit_code"] == 0 for r in results),
              "scope": "CPU regression and analytic dynamics; no actual LIBERO or VLM weights loaded",
              "python": platform.python_version(), "torch": torch.__version__, "numpy": numpy.__version__,
              "report_schema": "jevbot-bptt-checks-v2", "total_checks": sum(r["checks"] for r in results),
              "sources_sha256": {str(p.relative_to(root)).replace('\\', '/'): hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
                                 for p in files}, "results": results}
    if args.report:
        out = Path(args.report)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"report: {out}")
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
