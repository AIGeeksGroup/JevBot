# Sourced by every simulation process (rlbench_rl/simpool.py): library paths + the display of the job.
source ${JB_CODE:?set JB_CODE to the repository root}/env_setup.sh
export DISPLAY=${SIM_DISPLAY:-:99}
export LP_NUM_THREADS=${LP_NUM_THREADS:-2}
