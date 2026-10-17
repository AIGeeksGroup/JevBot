#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MAX_JOBS=1 LP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 RAYON_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
BASE="${BASELINE4_BASE:?Source env_amd.sh or set BASELINE4_BASE}"
ROOT="${BASELINE4_RUN_ROOT:-$BASE/runtime_v1}"
export BASELINE4_RENDER_BACKEND=osmesa
SIM="${BASELINE4_PYTHON:?Source env_amd.sh or set BASELINE4_PYTHON}"
MODEL="$SIM"
export TORCHINDUCTOR_CACHE_DIR="$BASE/cache/torchinductor" TRITON_CACHE_DIR="$BASE/cache/triton"
MODE="${1:-check}"
case "$MODE" in
  check)
    if [[ -n "${BASELINE4_REFERENCE_PACKAGE:-}" ]]; then
      "$SIM" "$(dirname "$0")/audit_reference_assets.py" --reference-package "$BASELINE4_REFERENCE_PACKAGE"
    fi
    "$SIM" "$ROOT/test_offline.py"
    "$SIM" "$(dirname "$0")/audit_input_inventory.py" --runtime "$ROOT"
    "$MODEL" - "$ROOT" "$BASE" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from common import read
from resource_gate import gpu_gate
base=Path(sys.argv[2])
assert (base/'WEIGHTS_READY.json').exists(),'Weight download not verified complete'
assert (base/'MODEL_ENV_INSTALLED.json').exists(),'Model environment not installed'
meta=read(Path(sys.argv[1])/'model_files_metadata.json')
print(gpu_gate(sum(x['size'] for x in meta['siblings'] if x['rfilename'].endswith('.safetensors'))))
PY
    ;;
  interfaces)
    if [[ "${BASELINE4_PREFLIGHT_WORKERS:-1}" == 1 ]]; then
      "$SIM" "$ROOT/acceptance.py" --root "$ROOT" interfaces
    else
      "$SIM" "$(dirname "$0")/parallel_interfaces.py" --root "$ROOT" --workers "$BASELINE4_PREFLIGHT_WORKERS"
    fi
    ;;
  serve)
    # Run inside the senior's own thread-limited tmux session. One visible GPU.
    export CUDA_VISIBLE_DEVICES="${BASELINE4_GPU_INDEX:-0}"
    exec "$MODEL" "$ROOT/serve.py" --root "$ROOT" --checkpoint "$BASE/checkpoint"
    ;;
  pilot)
    CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' "$SIM" "$ROOT/campaign.py" --root "$ROOT" pilot
    ;;
  summary)
    "$SIM" "$ROOT/campaign.py" --root "$ROOT" summary
    ;;
  control|warmup|audit|fidelity)
    if [[ "$MODE" == control ]]; then "$SIM" "$ROOT/acceptance.py" --root "$ROOT" control
    elif [[ "$MODE" == fidelity ]]; then "$SIM" "$ROOT/test_pose_fidelity.py" --root "$ROOT"
    else "$SIM" "$ROOT/$MODE.py" --root "$ROOT"; fi
    ;;
  formal)
    shift
    exec "$SIM" "$ROOT/formal.py" --root "$ROOT" "$@"
    ;;
  *) echo 'Usage: validate_after_gpu.sh {check|interfaces|control|fidelity|serve|warmup|pilot|audit|summary|formal [--resume] [--wall-budget-hours N]}' >&2;exit 2;;
esac
