#!/bin/bash
#SBATCH --job-name=jev-bc-clone-eval
#SBATCH --nodes=1
#SBATCH --gres=gpu:mi355x:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=/shared/yue/jevbot-bptt-h8-diagnostic-20261029/logs/bc-clone-eval-%j.log

set -euo pipefail

ROOT=/shared/yue/jevbot-bptt-h8-diagnostic-20261029
SRC="$ROOT/source"
INPUT=/shared/yue/jevbot-bptt-pilot-20261026/runs/bowl-stove-prototype-pilot18
RUN="$ROOT/runs/h8-sampling-pilot01/bc_clone_diag"
PY=/shared/yue/jevbot-libero-20261010/rl-venv/bin/python
SCHEME=/shared/yue/jevbot-decision-v3-20261018/evaluation-inputs/scheme.json
BDDL=/shared/yue/jevbot-libero-20261010/LIBERO-ORIGINAL/libero/libero/bddl_files/libero_goal
INITS=/shared/yue/jevbot-bptt-pilot-20261026/inputs/inits/libero_goal
TASK=put_the_bowl_on_the_stove

export PYTHONNOUSERSITE=1
export PYTHONPATH="$SRC:/shared/yue/jevbot-libero-20261010/LIBERO-ORIGINAL:${PYTHONPATH:-}"
export LIBERO_CONFIG_PATH=/shared/yue/jevbot-libero-20261010/libero-original-config
export LIBERO_PATH=/shared/yue/jevbot-libero-20261010/LIBERO-ORIGINAL
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export LD_LIBRARY_PATH="/shared/yue/jevbot-libero-20261010/tools/osmesa/usr/lib/x86_64-linux-gnu:/opt/rocm-7.1.1/lib:/opt/rocm-7.1.1/lib64:${LD_LIBRARY_PATH:-}"
OFFSET=$("$PY" -c 'import json,sys; print(" ".join(map(str,json.load(open(sys.argv[1]))["goal_spec"]["goal_offset"])))' "$INPUT/goal.json")

eval_head () {
  local LABEL=$1
  ROCR_VISIBLE_DEVICES=0 "$PY" "$SRC/rl/mbrl_jev.py" eval \
    --head "$RUN/head_${LABEL}.pt" --scheme "$SCHEME" \
    --bddl-dir "$BDDL" --init-dir "$INITS" --tasks "$TASK" \
    --goal-offset $OFFSET --init-offset 30 --episodes 2 --max-steps 300 \
    --save-video-every 1 --out "$RUN/closed_loop_${LABEL}.json" --device cuda
}

# Same two already-exposed cases; no development or sealed case is consumed.
eval_head converged_h256 &
P1=$!
eval_head converged_h512 &
P2=$!
wait "$P1"
wait "$P2"

"$PY" - "$RUN" <<'PY'
import json, sys, time
from pathlib import Path
run = Path(sys.argv[1])
results = {}
for label in ("converged_h256", "converged_h512"):
    d = json.loads((run / f"closed_loop_{label}.json").read_text())
    results[label] = {"successes": d["successes"], "episodes": d["episodes"],
                      "details": d["details"]}
(run / "BC_CLONE_CLOSED_LOOP_COMPLETE.json").write_text(json.dumps({
    "schema": "jevbot-bc-clone-closed-loop-v1",
    "completed_at": time.time(), "init_indices": [30, 31], "variants": results,
}, indent=2) + "\n")
PY
