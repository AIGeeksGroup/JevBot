#!/bin/bash
#SBATCH --job-name=shared-obj-h1
#SBATCH --partition=mi355x
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/shared/yue/jevbot-shared-object-h1-20261103/runs/pilot01/slurm-%j.out
#SBATCH --error=/shared/yue/jevbot-shared-object-h1-20261103/runs/pilot01/slurm-%j.err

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
export WANDB_SILENT=true
export PYTHONNOUSERSITE=1

printf 'started_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
printf 'host=%s\n' "$(hostname)"
printf 'job_id=%s\n' "${SLURM_JOB_ID:-none}"
printf 'source_commit=%s\n' "$(cat "$SRC/SOURCE_COMMIT.txt")"

cd "$SRC"
"$PY" -B rl/run_bptt_checks.py --report "$RUN/code_checks.json"
"$PY" -B rl/shared_object_h1.py run \
  --data "$INPUT/merged.npz" \
  --scheme "$SCHEME" \
  --case-plan "$INPUT/case_plan.json" \
  --reference-checkpoint "$INPUT/wm_none.pt" \
  --plan "$RUN/shared_plan.json" \
  --out-dir "$RUN/formal" \
  --folds fold0 fold1 \
  --seeds 0 1 2 \
  --arms zero_history causal_delta \
  --steps 3000 \
  --batch-size 128 \
  --hidden 128 \
  --layers 2 \
  --lr 1e-3 \
  --eval-every 250 \
  --device cpu \
  --threads 2 \
  --wandb-project jevbot-training \
  --wandb-entity zhy1780-university-of-electronic-science-and-technology- \
  --wandb-api-key-file /shared/yue/.secrets/wandb2.txt

printf 'finished_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
