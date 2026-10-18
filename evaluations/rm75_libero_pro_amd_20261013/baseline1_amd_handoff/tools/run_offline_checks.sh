#!/usr/bin/env bash
set -euo pipefail
pkg="$(cd -- "$(dirname -- "$0")/.." && pwd)"
source "$pkg/tools/threads.sh"
python_bin="${EVALPY:-python3.12}"
"$python_bin" "$pkg/tools/verify_package.py"
"$python_bin" "$pkg/tools/test_amd_repair.py"
"$python_bin" "$pkg/tools/test_numeric_comparison.py"
"$python_bin" "$pkg/tools/test_place_geometry.py"
# Linux-only queue/worker process identity and fault handling, with fake workers.
scratch="$(mktemp -d "${TMPDIR:-/tmp}/b1-offline-XXXXXXXX")"
"$python_bin" "$pkg/tools/prepare_run.py" --baseline 1 --run-root "$scratch/run" --control-clock fixed-0.96
cd "$scratch/run"
"$python_bin" -m unittest -v test_v6_runtime_fixes
"$python_bin" test_v6_runtime_fixes.py "$scratch/run/v5_adapter_reference.py"
"$python_bin" test_baseline1_phase_fault_guard.py "$scratch/run"
echo "OFFLINE_CHECKS_PASS_NOT_AMD_GPU_ACCEPTANCE; retained scratch: $scratch"
