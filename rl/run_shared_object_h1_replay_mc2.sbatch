#!/bin/bash
#SBATCH --job-name=obj-h1-replay
#SBATCH --partition=mi355x
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/shared/yue/jevbot-shared-object-h1-20261103/runs/pilot01/replay-slurm-%j.out
#SBATCH --error=/shared/yue/jevbot-shared-object-h1-20261103/runs/pilot01/replay-slurm-%j.err

set -euo pipefail

BASE=/shared/yue/jevbot-shared-object-h1-20261103
SRC="$BASE/source"
RUN="$BASE/runs/pilot01"
PY=/shared/yue/jevbot-libero-20261010/rl-venv/bin/python
INPUT=/shared/yue/jevbot-history-recovery-20261030/runs/pilot01
SCHEME=/shared/yue/jevbot-decision-v3-20261018/evaluation-inputs/scheme.json

export PYTHONPATH="$SRC/rl:$SRC"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONNOUSERSITE=1

printf 'started_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
printf 'host=%s\n' "$(hostname)"
printf 'job_id=%s\n' "${SLURM_JOB_ID:-none}"
cd "$SRC"
"$PY" -B rl/replay_shared_object_h1.py \
  --data "$INPUT/merged.npz" \
  --scheme "$SCHEME" \
  --case-plan "$INPUT/case_plan.json" \
  --reference-checkpoint "$INPUT/wm_none.pt" \
  --plan "$RUN/shared_plan.json" \
  --formal "$RUN/formal" \
  --out "$RUN/independent_replay.json"
printf 'finished_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
