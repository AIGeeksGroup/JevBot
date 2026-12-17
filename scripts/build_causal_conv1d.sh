#!/bin/bash
# NVIDIA only: build causal-conv1d (fast convolution kernel of the linear-attention layers) against torch's CUDA 12.8.
# usage: bash scripts/build_causal_conv1d.sh      (TORCH_CUDA_ARCH_LIST defaults to 10.0, the B200)
set -uo pipefail
J=${JEVBOT_ROOT:?set JEVBOT_ROOT}; TK=$J/cudatk
export TMPDIR=$J/tmp/build_$$; mkdir -p $TMPDIR
if [ ! -x $TK/bin/nvcc ]; then  # own CUDA toolkit prefix, so the host needs no nvcc
  conda create -y -q -p $TK -c nvidia/label/cuda-12.8.1 cuda-toolkit || exit 1
fi
export CUDA_HOME=$TK PATH=$TK/bin:$J/conda/bin:$PATH
export CPATH=$TK/targets/x86_64-linux/include:$TK/include${CPATH:+:$CPATH}
export LIBRARY_PATH=$TK/targets/x86_64-linux/lib:$TK/lib${LIBRARY_PATH:+:$LIBRARY_PATH}
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-10.0} MAX_JOBS=${MAX_JOBS:-32} CAUSAL_CONV1D_FORCE_BUILD=TRUE
$J/conda/bin/pip install -q ninja packaging wheel || exit 1
$J/conda/bin/pip install -q --no-build-isolation --no-cache-dir causal-conv1d || exit 1
$J/conda/bin/python -c "import causal_conv1d, causal_conv1d_cuda; print('causal_conv1d', causal_conv1d.__version__, 'ok')"
