# Sourced by every job script. Submit from the repository root:
#   sbatch jobs/NAME.sbatch ARGS    (Slurm)        bash jobs/NAME.sbatch ARGS    (no Slurm)
# JEVBOT_ROOT holds env/ conda/ models/ data/ runs/. Optional: JEVBOT_GPUS (default 4), JEVBOT_PYTHON.
J=${JEVBOT_ROOT:?set JEVBOT_ROOT}
REPO=${SLURM_SUBMIT_DIR:-$PWD}
[ -f $REPO/rlbench_rl/kf_common.py ] || { echo "submit from the repository root"; exit 1; }
PY=${JEVBOT_PYTHON:-$J/conda/bin/python}
GPUS=${JEVBOT_GPUS:-4}
JOB=${SLURM_JOB_ID:-$(date +%m%d%H%M%S)}
export JB_ENV=$J/env JB_PY=$PY JB_CODE=$REPO
source $REPO/env_setup.sh
DISP=$((100 + ${SLURM_JOB_ID:-$$} % 800))
start_xvfb $DISP
trap "kill $! 2>/dev/null" EXIT
export SIM_DISPLAY=:$DISP SIM_ENV_SH=$REPO/sim_env.sh SIM_PYTHON=$PY
export HF_HOME=$J/hf NCCL_NVLS_ENABLE=0 OMP_NUM_THREADS=8
export TRITON_CACHE_DIR=$J/cache/triton-$JOB
mkdir -p $TRITON_CACHE_DIR $J/runs $J/data
# keyframe action space of JevBot: 200 bins per position axis, 144 per Euler angle, four camera views
export JEVBOT_KF_BINS=${JEVBOT_KF_BINS:-200x144}
if [ -n "${JEVBOT_RECORD_DIR:-}" ] && [ -z "${JEVBOT_FFMPEG:-}" ]; then  # video recording (sim_worker.Recorder)
  export JEVBOT_FFMPEG=$($PY -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
fi
CKPT=$J/models/matilda-decision-v1
cd $REPO
echo "[job] $(date -u +%FT%TZ) $(hostname) job=$JOB gpus=${CUDA_VISIBLE_DEVICES:-all} display=$DISP"
