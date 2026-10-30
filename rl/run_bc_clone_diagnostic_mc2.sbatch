#!/bin/bash
#SBATCH --job-name=jev-bc-clone-diag
#SBATCH --nodes=1
#SBATCH --gres=gpu:mi355x:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/shared/yue/jevbot-bptt-h8-diagnostic-20261029/logs/bc-clone-%j.log

set -euo pipefail

ROOT=/shared/yue/jevbot-bptt-h8-diagnostic-20261029
SRC="$ROOT/source"
INPUT=/shared/yue/jevbot-bptt-pilot-20261026/runs/bowl-stove-prototype-pilot18
RUN="$ROOT/runs/h8-sampling-pilot01/bc_clone_diag"
PY=/shared/yue/jevbot-libero-20261010/rl-venv/bin/python
SCHEME=/shared/yue/jevbot-decision-v3-20261018/evaluation-inputs/scheme.json

export PYTHONNOUSERSITE=1
export PYTHONPATH="$SRC:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="/opt/rocm-7.1.1/lib:/opt/rocm-7.1.1/lib64:${LD_LIBRARY_PATH:-}"
mkdir -p "$RUN" "$ROOT/logs"

train_head () {
  local LABEL=$1
  local EPOCHS=$2
  local HIDDEN=$3
  local LAYERS=$4
  local LR=$5
  "$PY" "$SRC/rl/mbrl_jev.py" bc \
    --data "$INPUT/bc_data.npz" --scheme "$SCHEME" \
    --world-model "$INPUT/wm_h8_pos10.pt" \
    --out "$RUN/head_${LABEL}.pt" --report "$RUN/head_${LABEL}_offline.json" \
    --epochs "$EPOCHS" --batch-size 256 --hidden "$HIDDEN" --layers "$LAYERS" --lr "$LR" \
    --sampling-mode episode --seed 0 --device cuda
}

# The original used 100 epochs = about 300 optimizer updates and was still improving.
# These two runs isolate update budget and capacity without changing data or state.
train_head converged_h256 1000 256 3 3e-4
train_head converged_h512 1000 512 4 3e-4

"$PY" - "$RUN" <<'PY'
import json, sys, time
from pathlib import Path
run = Path(sys.argv[1])
rows = {}
for label in ("converged_h256", "converged_h512"):
    report = json.loads((run / f"head_{label}_offline.json").read_text())
    rows[label] = {
        "train": report["train"]["episode_equal"],
        "val": report["val"]["episode_equal"],
    }
(run / "BC_CLONE_DIAGNOSTIC_COMPLETE.json").write_text(json.dumps({
    "schema": "jevbot-bc-clone-capacity-v1",
    "completed_at": time.time(),
    "variants": rows,
}, indent=2) + "\n")
PY
