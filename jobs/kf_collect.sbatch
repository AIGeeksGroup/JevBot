#!/bin/bash
#SBATCH --job-name=jevbot-kfcol
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%j-kfcol.log

# Data (CPU only): replay the keyframes of RLBench demonstrations through the motion planner; with --save,
# successful replays become training rows.
# usage: kf_collect.sbatch DATA_NAME [kf_collect.py args...]   ->  $JEVBOT_ROOT/data/DATA_NAME
set -uo pipefail
source ${SLURM_SUBMIT_DIR:-$PWD}/jobs/common.sh
export JEVBOT_VIEWS=${JEVBOT_VIEWS:-front,left_shoulder,right_shoulder,wrist}
NAME=${1:?data name}; shift
RUN=$J/runs/$JOB-kfcol-$NAME
$PY -u rlbench_rl/kf_collect.py --run-dir $RUN --data-dir $J/data/$NAME "$@"
echo "[job] exit $? $(date -u +%FT%TZ)"
