#!/bin/bash
#SBATCH --job-name=jev-h8diag-resume
#SBATCH --nodes=1
#SBATCH --gres=gpu:mi355x:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=24:00:00
#SBATCH --output=/shared/yue/jevbot-bptt-h8-diagnostic-20261029/logs/dev-resume-%j.log

set -euo pipefail

ROOT=/shared/yue/jevbot-bptt-h8-diagnostic-20261029
SRC="$ROOT/source"
INPUT=/shared/yue/jevbot-bptt-pilot-20261026/runs/bowl-stove-prototype-pilot18
RUN="$ROOT/runs/h8-sampling-pilot01"
PY=/shared/yue/jevbot-libero-20261010/rl-venv/bin/python
CKPT=/shared/yue/jevbot-decision-v3-20261018/diagnostics/panda-epoch03-20261019/checkpoint
SCHEME=/shared/yue/jevbot-decision-v3-20261018/evaluation-inputs/scheme.json
BDDL_DIR=/shared/yue/jevbot-libero-20261010/LIBERO-ORIGINAL/libero/libero/bddl_files/libero_goal
INIT_DIR=/shared/yue/jevbot-bptt-pilot-20261026/inputs/inits/libero_goal
TASK=put_the_bowl_on_the_stove

export PYTHONNOUSERSITE=1
export PYTHONPATH="$SRC:/shared/yue/jevbot-libero-20261010/LIBERO-ORIGINAL:${PYTHONPATH:-}"
export LIBERO_CONFIG_PATH=/shared/yue/jevbot-libero-20261010/libero-original-config
export LIBERO_PATH=/shared/yue/jevbot-libero-20261010/LIBERO-ORIGINAL
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export LD_LIBRARY_PATH="/shared/yue/jevbot-libero-20261010/tools/osmesa/usr/lib/x86_64-linux-gnu:/opt/rocm-7.1.1/lib:/opt/rocm-7.1.1/lib64:${LD_LIBRARY_PATH:-}"

test -f "$RUN/DIAGNOSTIC_TRAIN_COMPLETE.json"
test -f "$RUN/dev_eval/head_smoke_30_31.json"
test ! -e "$RUN/DIAGNOSTIC_DEV_EVAL_COMPLETE.json"
test ! -e "$RUN/DEV_EXPANSION_BLOCKED.json"
mkdir -p "$RUN/dev_eval"
OFFSET=$("$PY" -c 'import json,sys; print(" ".join(map(str,json.load(open(sys.argv[1]))["goal_spec"]["goal_offset"])))' "$INPUT/goal.json")

run_vlm () {
  local START=$1 COUNT=$2 LABEL=$3
  "$PY" "$SRC/rl/eval_vla.py" \
    --rl-ckpt "$CKPT" --scheme "$SCHEME" \
    --bddl-dir "$BDDL_DIR" --init-dir "$INIT_DIR" --tasks "$TASK" \
    --init-offset "$START" --episodes "$COUNT" --max-steps 300 \
    --save-video-every 1 --out "$RUN/dev_eval/vlm_${LABEL}" --device cuda
}

run_head () {
  local START=$1 COUNT=$2 LABEL=$3
  "$PY" "$SRC/rl/mbrl_jev.py" eval \
    --head "$RUN/head_bc_episode.pt" --scheme "$SCHEME" \
    --bddl-dir "$BDDL_DIR" --init-dir "$INIT_DIR" --tasks "$TASK" \
    --goal-offset $OFFSET --init-offset "$START" --episodes "$COUNT" --max-steps 300 \
    --save-video-every 1 --out "$RUN/dev_eval/head_${LABEL}.json" --device cuda
}

# Resume exactly where the first job stopped: the BC smoke and its videos exist.
run_vlm 30 2 smoke_30_31

# If the visual teacher completes a smoke case that BC loses, preserve inits
# 32-39 and stop for action/input/clone diagnosis as required by the handoff.
if ! "$PY" - "$RUN" <<'PY'
import json, sys
from pathlib import Path
r = Path(sys.argv[1])
head = json.loads((r / "dev_eval/head_smoke_30_31.json").read_text())
vlm = json.loads((r / "dev_eval/vlm_smoke_30_31/eval_results.json").read_text())
raise SystemExit(0 if vlm["overall"]["successes"] <= head["successes"] else 1)
PY
then
  "$PY" - "$RUN" <<'PY'
import json, time, sys
from pathlib import Path
r = Path(sys.argv[1])
head = json.loads((r / "dev_eval/head_smoke_30_31.json").read_text())
vlm = json.loads((r / "dev_eval/vlm_smoke_30_31/eval_results.json").read_text())
(r / "DEV_EXPANSION_BLOCKED.json").write_text(json.dumps({
    "schema": "jevbot-bptt-h8-dev-expansion-blocked-v1", "created_at": time.time(),
    "reason": "BC head lost at least one smoke case completed by the visual teacher",
    "head_successes": head["successes"], "vlm_successes": vlm["overall"]["successes"],
    "evaluated_inits": [30, 31], "preserved_inits": list(range(32, 40)),
}, indent=2) + "\n")
PY
  exit 0
fi

run_head 32 8 expand_32_39
run_vlm 32 8 expand_32_39

"$PY" - "$RUN" <<'PY'
import hashlib, json, os, sys, time
from pathlib import Path
run = Path(sys.argv[1]); root = run / "dev_eval"
head = [json.loads((root / f"head_{label}.json").read_text())
        for label in ("smoke_30_31", "expand_32_39")]
vlm = [json.loads((root / f"vlm_{label}" / "eval_results.json").read_text())
       for label in ("smoke_30_31", "expand_32_39")]
assert sum(r["episodes"] for r in head) == 10
assert sum(r["overall"]["episodes"] for r in vlm) == 10
files = sorted(p for p in root.rglob("*") if p.is_file())
summary = {
    "schema": "jevbot-bptt-h8-dev-eval-v1", "completed_at": time.time(),
    "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "init_indices": list(range(30, 40)),
    "head_successes": sum(r["successes"] for r in head),
    "vlm_successes": sum(r["overall"]["successes"] for r in vlm),
    "files_sha256": {str(p.relative_to(run)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in files},
}
(run / "DIAGNOSTIC_DEV_EVAL_COMPLETE.json").write_text(json.dumps(summary, indent=2) + "\n")
PY
