#!/bin/bash
#SBATCH --job-name=jevbot-kfgrpo
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=512G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%j-kfgrpo.log

# RL on a keyframe policy: GRPO (groups of 8 rollouts from one initial state, binary reward, all-0 / all-1
# groups dropped) with the DAPO update (clip-higher, 2 epochs x 4 minibatches, top-5 sampling at T=1).
# Later arguments override the defaults below.
# usage: kf_grpo.sbatch TAG POLICY_DIR INIT_RATES_JSON [kf_grpo.py args...]   ->  $JEVBOT_ROOT/runs/<job>-kfgrpo-TAG/uNNNN
set -uo pipefail
source ${SLURM_SUBMIT_DIR:-$PWD}/jobs/common.sh
export JEVBOT_VIEWS=${JEVBOT_VIEWS:-front,left_shoulder,right_shoulder,wrist}
export TORCH_NCCL_ENABLE_MONITORING=0 TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=14400
TAG=${1:?tag}; POL=${2:?policy}; RATES=${3:?eval_summary.json or init_rates.json of the policy}; shift 3
RUN=$J/runs/$JOB-kfgrpo-$TAG
$PY -u rlbench_rl/kf_grpo.py --ckpt $CKPT --gpus $GPUS --policy $POL --init-rates $RATES --run-dir $RUN \
  --max-updates 20 --topk 5 --sample-temperature 1.0 --ppo-epochs 2 --minibatches 4 --eps-low 0.2 --eps-high 0.28 \
  --lr 2e-5 --head-lr 1e-4 --groups-per-rank 4 "$@"
echo "[job] exit $? $(date -u +%FT%TZ)"
