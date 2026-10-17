#!/usr/bin/env bash
# Source this file in EVERY new terminal/tmux pane. It launches no process.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo 'Use: source /path/to/baseline4_handoff/env_amd.sh' >&2
  exit 2
fi
export CODE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export REPO_ROOT="${REPO_ROOT:-$(git -C "$CODE" rev-parse --show-toplevel)}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MAX_JOBS=1 LP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 RAYON_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 TORCHINDUCTOR_COMPILE_THREADS=1
export UV_CONCURRENT_DOWNLOADS=1 UV_CONCURRENT_INSTALLS=1 UV_CONCURRENT_BUILDS=1
export BASELINE4_BASE="${BASELINE4_BASE:-/root/autodl-tmp/baseline4_eval}"
export BASELINE4_SYSTEM="${BASELINE4_SYSTEM:-/root/baseline4_system}"
export BASELINE4_RUN_ROOT="${BASELINE4_RUN_ROOT:-$BASELINE4_BASE/runtime_v1}"
export BASELINE4_PYTHON="${BASELINE4_PYTHON:-$BASELINE4_SYSTEM/env-model/bin/python}"
export BASELINE4_REFERENCE_PACKAGE="${BASELINE4_REFERENCE_PACKAGE:-$BASELINE4_BASE/reference_snapshot/evaluations/rm75_libero_pro_amd_20261013/baseline2_amd_handoff}"
export BASELINE4_RENDER_BACKEND=osmesa
export BASELINE4_PREFLIGHT_WORKERS="${BASELINE4_PREFLIGHT_WORKERS:-1}"
export BASELINE4_GPU_INDEX="${BASELINE4_GPU_INDEX:-0}"
export TORCHINDUCTOR_CACHE_DIR="$BASELINE4_BASE/cache/torchinductor"
export TRITON_CACHE_DIR="$BASELINE4_BASE/cache/triton"
