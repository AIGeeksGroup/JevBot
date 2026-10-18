#!/usr/bin/env bash
# ROCm vLLM environment only; never installs a host driver or starts a model.
set -euo pipefail
source "$(dirname -- "$0")/env_amd.sh"
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 || ! -r /dev/kfd || ! -w /dev/kfd || ! -d /dev/dri ]]; then
  echo 'Linux x86_64 and administrator-configured AMD device access required.' >&2; exit 2
fi
python3 "$CODE/check_release.py"
mkdir -p "$BASELINE3_BASE/environment" "$BASELINE3_SYSTEM/tmp"
export TMPDIR="$BASELINE3_SYSTEM/tmp" UV_PYTHON_INSTALL_DIR="$BASELINE3_SYSTEM/python-managed"
if [[ ! -x "$BASELINE3_SYSTEM/env-bootstrap/bin/python" ]]; then python3 -m venv "$BASELINE3_SYSTEM/env-bootstrap"; fi
"$BASELINE3_SYSTEM/env-bootstrap/bin/python" -m pip install uv==0.13.0 huggingface-hub==1.33.0
UV="$BASELINE3_SYSTEM/env-bootstrap/bin/uv"
"$UV" python install 3.12.15
if [[ ! -x "$BASELINE3_MODEL_PYTHON" ]]; then "$UV" venv --seed --python 3.12.15 "$BASELINE3_SYSTEM/env-model"; fi
if "$BASELINE3_MODEL_PYTHON" -c 'import torch' >/dev/null 2>&1; then
 "$BASELINE3_MODEL_PYTHON" -c 'import torch; assert torch.version.hip is not None, "Choose a NEW environment; existing Torch is not ROCm"'
fi
# uv gives the explicit ROCm index priority. Do not replace this with a plain
# PyPI pip install, which can select CUDA wheels of the same version.
"$UV" pip install --python "$BASELINE3_MODEL_PYTHON" --index-strategy first-index \
 --index https://wheels.vllm.ai/rocm/0.32.0/rocm723 \
 'vllm==0.32.0' 'transformers==5.17.0' 'numpy==2.3.5' 'safetensors==0.8.0' 'pillow==12.3.0' 'httpx==0.28.1'
"$BASELINE3_MODEL_PYTHON" -m pip check
"$BASELINE3_MODEL_PYTHON" "$CODE/record_environment.py" --output-dir "$BASELINE3_BASE/environment" --kind model --backend amd
echo 'ROCm environment recorded. Native kernels and complete episodes still require target acceptance.'
