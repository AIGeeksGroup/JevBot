#!/bin/bash
#SBATCH --job-name=jev-h8diag-train
#SBATCH --nodes=1
#SBATCH --gres=gpu:mi355x:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/shared/yue/jevbot-bptt-h8-diagnostic-20261029/logs/train-%j.log

set -euo pipefail

ROOT=/shared/yue/jevbot-bptt-h8-diagnostic-20261029
SRC="$ROOT/source"
INPUT=/shared/yue/jevbot-bptt-pilot-20261026/runs/bowl-stove-prototype-pilot18
RUN="$ROOT/runs/h8-sampling-pilot01"
PY=/shared/yue/jevbot-libero-20261010/rl-venv/bin/python
SCHEME=/shared/yue/jevbot-decision-v3-20261018/evaluation-inputs/scheme.json

export PYTHONNOUSERSITE=1
export PYTHONPATH="$SRC:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="/opt/rocm-7.1.1/lib:/opt/rocm-7.1.1/lib64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

mkdir -p "$RUN" "$ROOT/logs"
test -f "$INPUT/BC_DATA_COMPLETE.json"
test -f "$INPUT/wm_h8_pos10.pt"
test ! -e "$RUN/DIAGNOSTIC_TRAIN_COMPLETE.json"

cat > "$RUN/commands.txt" <<EOF
BC: episode-balanced, 100 epochs, same world-model train_idx
WM-A: transition-balanced, H8, position_weight=10, 300 epochs
WM-B: episode-balanced, H8, position_weight=10, 300 epochs
Both WM runs: seed=0, lr=1e-3, batch=256, hidden=256, layers=3, ensemble=5
Evaluation: all legal H1/H4/H8 validation windows
EOF

echo "node=$HOSTNAME job=$SLURM_JOB_ID rocr=${ROCR_VISIBLE_DEVICES:-unset}"

"$PY" "$SRC/rl/mbrl_jev.py" bc \
  --data "$INPUT/bc_data.npz" --scheme "$SCHEME" \
  --world-model "$INPUT/wm_h8_pos10.pt" \
  --out "$RUN/head_bc_episode.pt" --report "$RUN/head_bc_episode_offline.json" \
  --epochs 100 --batch-size 256 --hidden 256 --layers 3 --lr 3e-4 \
  --sampling-mode episode --seed 0 --device cuda

for MODE in transition episode; do
  "$PY" "$SRC/rl/world_model.py" train \
    --data "$INPUT/bc_data.npz" --scheme "$SCHEME" \
    --out "$RUN/wm_h8_pos10_${MODE}.pt" \
    --epochs 300 --batch-size 256 --hidden 256 --layers 3 --n-models 5 \
    --split-by episode --val-frac 0.2 --rollout-horizon 8 --rollout-coef 1.0 \
    --position-weight 10 --sampling-mode "$MODE" --seed 0 --device cuda
  "$PY" "$SRC/rl/world_model.py" eval \
    --data "$INPUT/bc_data.npz" --scheme "$SCHEME" \
    --ckpt "$RUN/wm_h8_pos10_${MODE}.pt" \
    --horizons 1 4 8 --all-windows \
    --report "$RUN/wm_h8_pos10_${MODE}_diagnostic.json" --device cuda
done

"$PY" - "$RUN" <<'PY'
import hashlib, json, os, sys, time
from pathlib import Path
run = Path(sys.argv[1])
names = ["commands.txt", "head_bc_episode.pt", "head_bc_episode_offline.json"]
for mode in ("transition", "episode"):
    names += [f"wm_h8_pos10_{mode}.pt", f"wm_h8_pos10_{mode}_diagnostic.json"]
reports = {mode: json.loads((run / f"wm_h8_pos10_{mode}_diagnostic.json").read_text())
           for mode in ("transition", "episode")}
assert all({row["horizon"] for row in report["results"]} == {1, 4, 8}
           for report in reports.values())
assert all(report["all_windows"] for report in reports.values())
summary = {
    "schema": "jevbot-bptt-h8-sampling-diagnostic-v1",
    "completed_at": time.time(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    "sampling_modes": ["transition", "episode"],
    "horizons": [1, 4, 8], "all_windows": True,
    "artifacts_sha256": {name: hashlib.sha256((run / name).read_bytes()).hexdigest()
                         for name in names},
}
(run / "DIAGNOSTIC_TRAIN_COMPLETE.json").write_text(json.dumps(summary, indent=2) + "\n")
PY
