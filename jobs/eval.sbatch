#!/bin/bash
#SBATCH --job-name=jevbot-eval
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=512G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%j-eval.log

# Step options: evaluation on held-out initial states (MODE eval), or DAgger data collection (MODE dagger).
# usage: eval.sbatch TAG eval|dagger POLICY_DIR EXPERT_SUMMARY_JSON [evaluate.py args...]
#   eval   ->  $JEVBOT_ROOT/runs/<job>-eval-TAG/eval_summary.json
#   dagger ->  $JEVBOT_ROOT/data/dagger-TAG
set -uo pipefail
source ${SLURM_SUBMIT_DIR:-$PWD}/jobs/common.sh
TAG=${1:?tag}; MODE=${2:?eval or dagger}; POL=${3:?policy}; ROUNDS=${4:?expert_summary.json}; shift 4
RUN=$J/runs/$JOB-$MODE-$TAG
$PY -u rlbench_rl/evaluate.py --mode $MODE --ckpt $CKPT --policy $POL --gpus $GPUS --run-dir $RUN \
  --data-dir $J/data/dagger-$TAG --sims 64 --max-rounds 400 --rounds-json $ROUNDS "$@"
echo "[job] exit $? $(date -u +%FT%TZ)"
