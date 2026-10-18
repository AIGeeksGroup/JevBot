"""Fresh-root, serial acceptance only. Formal evaluation is a separate command."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from handoff_common import limit_threads, read, write
from b1_runtime_contract import CLOCK_MODES,DEFAULT_CONTROL_CLOCK, configure_cpu_renderer


def reserve_log_directory(root):
    root = Path(root).resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = root.parent / "acceptance_logs" / (root.name + "_" + stamp + "_" + uuid.uuid4().hex[:10])
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def main():
    limit_threads()
    configure_cpu_renderer()
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", required=True)
    p.add_argument("--identity-file", required=True)
    p.add_argument("--control-clock", choices=CLOCK_MODES, default=DEFAULT_CONTROL_CLOCK)
    p.add_argument("--acknowledge-new-control-protocol", action="store_true", help="Deprecated compatibility flag; fixed clock is now the reviewed default")
    args = p.parse_args()
    root = Path(args.run_root).resolve()
    if root.exists() and any(root.iterdir()):
        raise RuntimeError("Use a new empty run root; preserve every prior attempt")
    package = Path(__file__).resolve().parents[1]
    logs = reserve_log_directory(root)
    prepare = [sys.executable, package / "tools/prepare_run.py", "--baseline", "1", "--run-root", root,
               "--control-clock", args.control_clock]
    if args.acknowledge_new_control_protocol:
        prepare.append("--acknowledge-new-control-protocol")
    command = lambda name, *extra: [sys.executable, package / "tools" / name, "--run-root", root, *extra]
    stages = [
        ("package", [sys.executable, package / "tools/verify_package.py"]),
        ("placement_source", [sys.executable, package / "tools/test_place_geometry.py"]),
        ("prepare", prepare),
        ("attach", command("attach_model.py", "--identity-file", args.identity_file)),
        ("unit", [sys.executable, "-m", "unittest", "-v", "test_v6_runtime_fixes"]),
        ("source", [sys.executable, root / "test_v6_runtime_fixes.py", root / "v5_adapter_reference.py"]),
        ("queue_faults", [sys.executable, root / "test_baseline1_phase_fault_guard.py", root]),
        ("model_interface", command("golden_model_check.py", "--package", package)),
        ("bindings", command("b1_acceptance.py", "--stage", "bindings")),
        ("episodes", command("b1_acceptance.py", "--stage", "episodes")),
        ("independent", command("audit_b1_acceptance.py")),
        ("video", [sys.executable, package / "tools/replay_trajectory.py", "--case", root / "runtime_validation/task_000",
                   "--output", root / "runtime_validation/task_000/overview.mp4", "--overview"]),
        ("finalize", command("b1_acceptance.py", "--stage", "finalize")),
    ]
    current = None
    receipts = []
    try:
        for current, argv in stages:
            started = time.monotonic()
            print(json.dumps(dict(stage=current, log_directory=str(logs), formal_started=False)), flush=True)
            with (logs / (current + ".log")).open("x", encoding="utf-8") as stream:
                subprocess.run(list(map(str, argv)), cwd=root if root.exists() else package,
                               stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, check=True)
            receipts.append(dict(stage=current, wall_seconds=time.monotonic() - started))
            write(logs / "STATUS.json", dict(status="RUNNING", completed=receipts, formal_started=False))
        write(logs / "STATUS.json", dict(status="ACCEPTANCE_COMPLETE", completed=receipts, formal_started=False))
        print(json.dumps(dict(status="ACCEPTANCE_COMPLETE_NOT_FORMAL", run_root=str(root), log_directory=str(logs))))
    except BaseException as exc:
        write(logs / "STATUS.json", dict(status="STOPPED", failed_stage=current,
              error=type(exc).__name__ + ": " + str(exc), completed=receipts, formal_started=False))
        raise


if __name__ == "__main__":
    main()
