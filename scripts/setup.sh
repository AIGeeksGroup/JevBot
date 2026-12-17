#!/bin/bash
# One-time setup under $JEVBOT_ROOT: Python environment, simulator, base model.
# usage: bash scripts/setup.sh nvidia|amd      (needs conda on PATH; run from the repository root)
set -uo pipefail
GPU=${1:?nvidia or amd}; J=${JEVBOT_ROOT:?set JEVBOT_ROOT}; REPO=${SLURM_SUBMIT_DIR:-$PWD}
[ -f $REPO/env_setup.sh ] || { echo "run from the repository root"; exit 1; }
case $GPU in
  nvidia) INDEX=https://download.pytorch.org/whl/cu128 ;;
  amd)    INDEX=https://download.pytorch.org/whl/rocm7.1 ;;
  *) echo "usage: bash scripts/setup.sh nvidia|amd"; exit 1 ;;
esac
mkdir -p $J/env $J/models $J/data $J/runs $J/hf

if [ ! -x $J/conda/bin/python ]; then
  conda create -y -q -p $J/conda --override-channels -c conda-forge python=3.12 pip || exit 1
fi
PY=$J/conda/bin/python
$PY -m pip install -q --index-url $INDEX torch==2.10.0 torchvision==0.25.0 || exit 1
$PY -m pip install -q transformers==5.19.0 peft==0.21.2 accelerate==1.15.0 safetensors pillow numpy scipy \
  huggingface_hub flash-linear-attention==0.5.2 fla-core==0.5.2 einops cffi matplotlib imageio-ffmpeg || exit 1
$PY -c "import torch, transformers, peft, fla; print('[setup] torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__)" || exit 1

JEVBOT_PYTHON=$PY bash $REPO/scripts/fetch_sim_assets.sh || exit 1
export JB_ENV=$J/env JB_PY=$PY
source $REPO/env_setup.sh
$PY -c "import pyrep, rlbench; print('[setup] pyrep + rlbench ok')" || exit 1

if [ ! -f $J/models/matilda-decision-v1/config.json ]; then
  HF_HOME=$J/hf $J/conda/bin/hf download Maincode/Matilda-Decision-v1 \
    --revision be4954283ee026a279b01ffe21b7579b10d4465d --local-dir $J/models/matilda-decision-v1 || exit 1
fi
echo "[setup] done"
