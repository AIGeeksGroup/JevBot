#!/usr/bin/env python3
"""Run the CPU behavioural regressions and optionally save their source identity."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", help="JSON with test exits, versions and checked source hashes")
    args = ap.parse_args()
    root = Path(__file__).resolve().parent
    suites = ["test_mbrl_smoke.py", "test_bptt_policy.py", "test_collection_contract.py",
              "test_world_model_pipeline.py", "test_goal_calibration.py"]
    results = []
    env = dict(os.environ, PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for suite in suites:
        start = time.monotonic()
        cp = subprocess.run([sys.executable, "-B", str(root / suite)], cwd=root.parent, env=env,
                            capture_output=True, text=True, encoding="utf-8", errors="replace")
        output = cp.stdout + cp.stderr
        result = {"suite": suite, "exit_code": cp.returncode,
                  "seconds": round(time.monotonic() - start, 3), "output": output}
        results.append(result)
        print(f"{suite}: {'PASS' if cp.returncode == 0 else 'FAIL'} ({result['seconds']}s)", flush=True)
        if cp.returncode:
            print(output, flush=True)
    import numpy
    import torch
    files = sorted(p for p in root.glob("*.py") if p.name in suites or p.name in {
        "world_model.py", "mbrl_jev.py", "env_libero.py", "merge_shards.py", "collect_transitions.py",
        "world_state_contract.py", "policy_loading.py", "run_bptt_checks.py", "calibrate_bptt_goal.py"})
    report = {"passed": all(r["exit_code"] == 0 for r in results),
              "scope": "CPU regression and analytic dynamics; no actual LIBERO or VLM weights loaded",
              "python": platform.python_version(), "torch": torch.__version__, "numpy": numpy.__version__,
              "sources_sha256": {p.name: hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
                                 for p in files}, "results": results}
    if args.report:
        out = Path(args.report)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"report: {out}")
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
