#!/usr/bin/env bash
# NVIDIA installation from the exact versions exercised on the A800.
# Does not download model weights or launch inference / episodes.
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MAX_JOBS=1 LP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 RAYON_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 TORCHINDUCTOR_COMPILE_THREADS=1
export UV_CONCURRENT_DOWNLOADS=1 UV_CONCURRENT_INSTALLS=1 UV_CONCURRENT_BUILDS=1
export UV_HTTP_TIMEOUT=600 UV_HTTP_RETRIES=3 PIP_DISABLE_PIP_VERSION_CHECK=1
BASE="${BASELINE4_BASE:?Set BASELINE4_BASE to a persistent run/data directory}"
SYSTEM="${BASELINE4_SYSTEM:-$BASE/system}"
INDEX="${BASELINE4_PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"
if ! nvidia-smi --query-gpu=name --format=csv,noheader >/dev/null 2>&1; then
  echo 'This installer requires a visible NVIDIA GPU. Use a separate ROCm environment for AMD.' >&2; exit 2
fi
mkdir -p "$BASE" "$SYSTEM/tmp" "$SYSTEM/uv-cache"
export TMPDIR="$SYSTEM/tmp" UV_PYTHON_INSTALL_DIR="$SYSTEM/python-managed"
if [[ ! -x "$SYSTEM/env-bootstrap/bin/python" ]]; then python3 -m venv "$SYSTEM/env-bootstrap"; fi
"$SYSTEM/env-bootstrap/bin/python" -m pip install --no-cache-dir --index-url "$INDEX" uv==0.13.0
UV="$SYSTEM/env-bootstrap/bin/uv"
"$UV" python install 3.12.15
if [[ ! -x "$SYSTEM/env-model/bin/python" ]]; then "$UV" venv --python 3.12.15 "$SYSTEM/env-model"; fi
"$UV" pip install --python "$SYSTEM/env-model/bin/python" --cache-dir "$SYSTEM/uv-cache" --link-mode hardlink --index-url "$INDEX" \
  torch==2.14.0 torchvision==0.29.0 transformers==5.17.0 safetensors==0.8.0 pillow==12.3.0 numpy==2.5.3 flash-linear-attention==0.5.2 \
  scipy==1.18.1 mujoco==3.3.2 robosuite==1.4.0 opencv-python==5.0.0.93 gym==0.25.2 bddl==1.0.1 pyopengl==3.1.10 matplotlib==3.11.2 pyyaml==6.0.3 numba==0.68.0 glfw==2.10.2 termcolor==3.3.0 einops==0.8.2 easydict==1.13 omegaconf==2.3.1 hydra-core==1.2.0 cloudpickle==3.1.2 'etils[epath]==1.14.0' absl-py==2.5.0 future==1.0.0
"$UV" pip check --python "$SYSTEM/env-model/bin/python"
if [[ "$(id -u)" != 0 ]]; then echo 'Install libosmesa6 libglfw3 ffmpeg tmux with your administrator, then rerun.' >&2; exit 2; fi
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y --no-install-recommends libosmesa6 libglfw3 ffmpeg tmux
"$SYSTEM/env-model/bin/python" - "$BASE" <<'PY'
import datetime,importlib.metadata,json,pathlib,sys,torch
assert torch.__version__.split('+')[0]=='2.14.0' and torch.version.cuda=='13.0' and torch.version.hip is None,'NVIDIA CUDA 13.0 wheel required; do not reuse this installer for AMD'
value={'status':'DEPENDENCIES_INSTALLED_GPU_SMOKE_PENDING','checked_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'versions':{d.metadata['Name']:d.version for d in importlib.metadata.distributions()},'model_loaded':False}
(pathlib.Path(sys.argv[1])/'MODEL_ENV_INSTALLED.json').write_text(json.dumps(value,indent=2));print(json.dumps({'status':value['status'],'torch':torch.__version__,'cuda':torch.version.cuda},indent=2))
PY
