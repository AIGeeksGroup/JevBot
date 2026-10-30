#!/bin/bash
#SBATCH --job-name=jev-bc-history
#SBATCH --nodes=1
#SBATCH --gres=gpu:mi355x:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=/shared/yue/jevbot-bptt-h8-diagnostic-20261029/logs/bc-history-%j.log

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

"$PY" "$SRC/rl/mbrl_jev.py" bc \
  --data "$INPUT/bc_data.npz" --scheme "$SCHEME" \
  --world-model "$INPUT/wm_h8_pos10.pt" \
  --out "$RUN/head_prev_action_h512.pt" \
  --report "$RUN/head_prev_action_h512_offline.json" \
  --epochs 1000 --batch-size 256 --hidden 512 --layers 4 --lr 3e-4 \
  --sampling-mode episode --history-mode prev_action --seed 0 --device cuda

# Evaluate only if the controlled history variant improves on the matched
# no-history h512 validation action MAE (0.0735850998664642).
"$PY" - "$RUN/head_prev_action_h512_offline.json" <<'PY'
import json, sys
d=json.load(open(sys.argv[1]))
mae=d["val"]["episode_equal"]["axis_action_mae"]
print(f"[history-gate] val episode-equal physical action MAE={mae:.9f}")
raise SystemExit(0 if mae < 0.0735850998664642 else 4)
PY

OFFSET=$("$PY" -c 'import json,sys; print(" ".join(map(str,json.load(open(sys.argv[1]))["goal_spec"]["goal_offset"])))' "$INPUT/goal.json")
"$PY" "$SRC/rl/mbrl_jev.py" eval \
  --head "$RUN/head_prev_action_h512.pt" --scheme "$SCHEME" \
  --bddl-dir "$BDDL" --init-dir "$INITS" --tasks "$TASK" \
  --goal-offset $OFFSET --init-offset 30 --episodes 2 --max-steps 300 \
  --save-video-every 1 --out "$RUN/closed_loop_prev_action_h512.json" --device cuda

"$PY" - "$RUN" <<'PY'
import json, sys, time
from pathlib import Path
run=Path(sys.argv[1])
offline=json.loads((run/'head_prev_action_h512_offline.json').read_text())
closed=json.loads((run/'closed_loop_prev_action_h512.json').read_text())
(run/'BC_HISTORY_DIAGNOSTIC_COMPLETE.json').write_text(json.dumps({
  'schema':'jevbot-bc-history-diagnostic-v1', 'completed_at':time.time(),
  'history_mode':'prev_action', 'init_indices':[30,31],
  'offline_train':offline['train']['episode_equal'],
  'offline_val':offline['val']['episode_equal'],
  'closed_loop':{'successes':closed['successes'],'episodes':closed['episodes'],
                 'details':closed['details']},
},indent=2)+'\n')
PY
