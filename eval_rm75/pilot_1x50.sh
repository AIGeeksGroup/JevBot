#!/bin/bash
cd /root/autodl-tmp/rm75work
export MUJOCO_GL=egl
LOG=pilot_1x50_$(date +%Y%m%d_%H%M).log
echo "RM75 Route C pilot: 1 task × 50 episodes" | tee $LOG
echo "Start: $(date)" | tee -a $LOG
SUCCESS=0
TOTAL=50
for i in $(seq 1 50); do
  echo "" | tee -a $LOG
  echo "===== Episode $i / 50 =====" | tee -a $LOG
  timeout 180 /root/autodl-tmp/libero_env/bin/python -u libero_rm75_policy.py 2>&1 | tee -a $LOG
  EXIT=${PIPESTATUS[0]}
  if [ $EXIT -eq 0 ]; then
    # Check last line for "finish" intent or cube_on_goal=True
    if grep -q "intent=finish\|cube_on_goal.*True" <(tail -50 $LOG); then
      SUCCESS=$((SUCCESS + 1))
      echo "[Episode $i] SUCCESS (exit=$EXIT)" | tee -a $LOG
    else
      echo "[Episode $i] COMPLETED but no success signal (exit=$EXIT)" | tee -a $LOG
    fi
  else
    echo "[Episode $i] FAILED (exit=$EXIT)" | tee -a $LOG
  fi
done
echo "" | tee -a $LOG
echo "===== SUMMARY =====" | tee -a $LOG
echo "Success: $SUCCESS / $TOTAL ($((SUCCESS * 100 / TOTAL))%)" | tee -a $LOG
echo "End: $(date)" | tee -a $LOG
