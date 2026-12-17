#!/bin/bash
#SBATCH --job-name=jevbot-bc
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%j-bc.log

# Step options: behavior cloning (LoRA + readout) on expert / DAgger rows.
# usage: bc.sbatch TAG DATA_DIRS(comma) [bc_train.py args...]   ->  $JEVBOT_ROOT/runs/<job>-bc-TAG/final
set -uo pipefail
source ${SLURM_SUBMIT_DIR:-$PWD}/jobs/common.sh
TAG=${1:?tag}; DATA=${2:?data dirs}; shift 2
OUT=$J/runs/$JOB-bc-$TAG
$PY -u rlbench_rl/bc_train.py --ckpt $CKPT --gpus $GPUS --data "$DATA" --out $OUT "$@"
echo "[job] exit $? $(date -u +%FT%TZ)"
