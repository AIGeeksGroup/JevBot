#!/bin/bash
#SBATCH --job-name=jevbot-kftrain
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=384G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%j-kftrain.log

# Behavior cloning on keyframes (LoRA + keyframe head).
# usage: kf_train.sbatch TAG DATA_DIRS(comma) [kf_train.py args...]   ->  $JEVBOT_ROOT/runs/<job>-kftrain-TAG/final
set -uo pipefail
source ${SLURM_SUBMIT_DIR:-$PWD}/jobs/common.sh
TAG=${1:?tag}; DATA=${2:?data dirs}; shift 2
OUT=$J/runs/$JOB-kftrain-$TAG
$PY -u rlbench_rl/kf_train.py --ckpt $CKPT --gpus $GPUS --data "$DATA" --out $OUT "$@"
echo "[job] exit $? $(date -u +%FT%TZ)"
