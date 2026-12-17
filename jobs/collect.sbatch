#!/bin/bash
#SBATCH --job-name=jevbot-collect
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=384G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%j-collect.log

# Step options, data (CPU only): rollouts of the scripted expert; successful episodes become BC rows.
# usage: collect.sbatch DATA_NAME [collect.py args...]   ->  $JEVBOT_ROOT/data/DATA_NAME, runs/<job>-collect-DATA_NAME/expert_summary.json
set -uo pipefail
source ${SLURM_SUBMIT_DIR:-$PWD}/jobs/common.sh
NAME=${1:?data name}; shift
RUN=$J/runs/$JOB-collect-$NAME
$PY -u rlbench_rl/collect.py --save --sims 64 --run-dir $RUN --data-dir $J/data/$NAME "$@"
echo "[job] exit $? $(date -u +%FT%TZ)"
