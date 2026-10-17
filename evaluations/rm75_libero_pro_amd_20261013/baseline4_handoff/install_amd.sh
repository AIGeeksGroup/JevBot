#!/usr/bin/env bash
# Installs a separate user-space environment. No driver, weights or episodes.
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MAX_JOBS=1 LP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 RAYON_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 TORCHINDUCTOR_COMPILE_THREADS=1
export UV_CONCURRENT_DOWNLOADS=1 UV_CONCURRENT_INSTALLS=1 UV_CONCURRENT_BUILDS=1
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
CODE="$(cd -- "$(dirname -- "$0")" && pwd -P)"
BASE="${BASELINE4_BASE:?Source env_amd.sh first}"
SYSTEM="${BASELINE4_SYSTEM:?Source env_amd.sh first}"
PYTHON="${BASELINE4_PYTHON:?Source env_amd.sh first}"
INDEX="${BASELINE4_PIP_INDEX:-https://pypi.org/simple}"
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
  echo 'This installer requires Linux x86_64 with an administrator-configured ROCm host.' >&2; exit 2
fi
if [[ ! -r /dev/kfd || ! -w /dev/kfd || ! -d /dev/dri ]]; then
  echo 'AMD device/permissions missing. Ask the administrator to expose /dev/kfd and /dev/dri; no driver changes are made.' >&2; exit 2
fi
EXPECTED="$SYSTEM/env-model/bin/python"
if [[ "$PYTHON" != "$EXPECTED" ]]; then
  echo 'This installer manages BASELINE4_SYSTEM/env-model only. Set BASELINE4_PYTHON accordingly or install manually.' >&2; exit 2
fi
python3 "$CODE/check_release.py"
mkdir -p "$BASE" "$SYSTEM/tmp" "$SYSTEM/uv-cache"
export TMPDIR="$SYSTEM/tmp" UV_PYTHON_INSTALL_DIR="$SYSTEM/python-managed"
if [[ ! -x "$SYSTEM/env-bootstrap/bin/python" ]]; then python3 -m venv "$SYSTEM/env-bootstrap"; fi
"$SYSTEM/env-bootstrap/bin/python" -m pip install --index-url "$INDEX" uv==0.13.0
UV="$SYSTEM/env-bootstrap/bin/uv"
"$UV" python install 3.12.15
if [[ ! -x "$PYTHON" ]]; then "$UV" venv --seed --python 3.12.15 "$SYSTEM/env-model"; fi
if "$PYTHON" -c 'import torch' >/dev/null 2>&1; then
  "$PYTHON" - <<'PY'
import torch
assert torch.version.hip is not None, 'Existing environment contains non-ROCm Torch. Choose a NEW BASELINE4_SYSTEM.'
PY
fi
# Stage 1: Torch and its ROCm Triton come exclusively from the proper index.
"$PYTHON" -m pip install --index-url https://download.pytorch.org/whl/rocm7.2 \
  'torch==2.14.0+rocm7.2' 'torchvision==0.29.0+rocm7.2'
"$PYTHON" - "$SYSTEM/backend_constraints.txt" <<'PY'
import importlib.metadata as metadata, pathlib, sys, torch
assert torch.__version__ == '2.14.0+rocm7.2' and torch.version.hip is not None
constraints = ['torch==2.14.0+rocm7.2', 'torchvision==0.29.0+rocm7.2']
found = False
for name in ('pytorch-triton-rocm', 'triton-rocm'):
    try:
        constraints.append(name + '==' + metadata.version(name)); found = True
    except metadata.PackageNotFoundError:
        pass
assert found, 'Matching ROCm Triton was not installed by the Torch index'
pathlib.Path(sys.argv[1]).write_text('\n'.join(constraints) + '\n')
PY
# Stage 2: backend extra + pinned common packages; protect the installed backend.
"$PYTHON" -m pip install --index-url "$INDEX" --constraint "$SYSTEM/backend_constraints.txt" \
  'flash-linear-attention[rocm]==0.5.2' -r "$CODE/requirements_common.txt"
"$PYTHON" -m pip check
"$PYTHON" "$CODE/record_environment.py" --base "$BASE" --backend amd
echo 'AMD dependencies recorded. Next: fixed weights, new runtime, full local acceptance. No model or evaluation was started.'
