#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/env_amd.sh"
export CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
python3 "$CODE/check_release.py"
mkdir -p "$BASELINE3_BASE/logs" "$BASELINE3_BASE/environment" "$BASELINE3_SYSTEM/tmp"
export TMPDIR="$BASELINE3_SYSTEM/tmp" UV_PYTHON_INSTALL_DIR="$BASELINE3_SYSTEM/python-managed"
if [[ ! -x "$BASELINE3_SYSTEM/env-bootstrap/bin/python" ]]; then python3 -m venv "$BASELINE3_SYSTEM/env-bootstrap"; fi
"$BASELINE3_SYSTEM/env-bootstrap/bin/python" -m pip install uv==0.13.0 huggingface-hub==1.33.0
UV="$BASELINE3_SYSTEM/env-bootstrap/bin/uv"
"$UV" python install 3.12.15
if [[ ! -x "$BASELINE3_CPU_PYTHON" ]]; then "$UV" venv --seed --python 3.12.15 "$BASELINE3_SYSTEM/env-cpu"; fi
"$BASELINE3_CPU_PYTHON" -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.14.0+cpu'
"$BASELINE3_CPU_PYTHON" -m pip install -r "$CODE/requirements_cpu.txt"
"$BASELINE3_CPU_PYTHON" -m pip check
"$BASELINE3_CPU_PYTHON" "$CODE/record_environment.py" --output-dir "$BASELINE3_BASE/environment" --kind cpu --backend cpu
echo 'CPU environment recorded; no GPU model or episodes started.'
