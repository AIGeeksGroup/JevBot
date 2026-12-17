#!/bin/bash
#SBATCH --job-name=jevbot-kfeval
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=512G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%j-kfeval.log

# Evaluation of a keyframe policy on held-out initial states (25 episodes per task by default).
# With JEVBOT_RECORD_DIR set, every successful episode is also saved there as an H.264 mp4.
# usage: kf_eval.sbatch TAG POLICY_DIR [kf_eval.py args...]   ->  $JEVBOT_ROOT/runs/<job>-kfeval-TAG/eval_summary.json
set -uo pipefail
source ${SLURM_SUBMIT_DIR:-$PWD}/jobs/common.sh
export JEVBOT_VIEWS=${JEVBOT_VIEWS:-front,left_shoulder,right_shoulder,wrist}
TAG=${1:?tag}; POL=${2:?policy}; shift 2
RUN=$J/runs/$JOB-kfeval-$TAG
$PY -u rlbench_rl/kf_eval.py --ckpt $CKPT --gpus $GPUS --policy $POL --run-dir $RUN "$@"
echo "[job] exit $? $(date -u +%FT%TZ)"
