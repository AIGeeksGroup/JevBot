#!/bin/bash
#SBATCH --job-name=jevbot-grpo
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=512G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%j-grpo.log

# Step options: GRPO (groups of 8, binary reward, all-0 / all-1 groups dropped, REINFORCE update) from a BC / DAgger policy.
# usage: grpo.sbatch TAG POLICY_DIR INIT_RATES_JSON EXPERT_SUMMARY_JSON [grpo_lora.py args...]
set -uo pipefail
source ${SLURM_SUBMIT_DIR:-$PWD}/jobs/common.sh
TAG=${1:?tag}; POL=${2:?policy}; RATES=${3:?eval_summary.json of the policy}; ROUNDS=${4:?expert_summary.json}; shift 4
export TORCH_NCCL_ENABLE_MONITORING=0 TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=14400
RUN=$J/runs/$JOB-grpo-$TAG
$PY -u rlbench_rl/grpo_lora.py --ckpt $CKPT --gpus $GPUS --policy $POL --init-rates $RATES \
  --rounds-json $ROUNDS --max-rounds 400 --sims-per-rank 16 --groups-per-rank 4 --hours 46 --run-dir $RUN "$@"
echo "[job] exit $? $(date -u +%FT%TZ)"
