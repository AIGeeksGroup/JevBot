# JevBot: Embodied Decision Models as Efficient Robot-Use Agents

## 1. Environment

```bash
export JEVBOT_ROOT=/path/to/work_dir        # holds env/ conda/ models/ data/ runs/

# NVIDIA (CUDA 12.8, Slurm)
bash scripts/setup.sh nvidia
bash scripts/build_causal_conv1d.sh
RUN=sbatch                                  # cluster options: export SBATCH_PARTITION=... SBATCH_ACCOUNT=... SBATCH_QOS=...

# AMD (ROCm 7.1)
bash scripts/setup.sh amd
RUN=bash
```

All commands below run from the repository root and use 4 GPUs (`export JEVBOT_GPUS=N` to change).

```bash
D=$JEVBOT_ROOT/data; R=$JEVBOT_ROOT/runs    # <id> below is the job id in the run folder name
```

## 2. Data

```bash
# keyframes of RLBench demonstrations: 100 + 400 + 500 = 1000 demonstrations per task
$RUN jobs/kf_collect.sbatch kf_v2 --episodes 100 --seed-offset 0   --save
$RUN jobs/kf_collect.sbatch kf_v3 --episodes 400 --seed-offset 100 --save
$RUN jobs/kf_collect.sbatch kf_v4 --episodes 500 --seed-offset 500 --save

# step options (only for the DAgger ablation): rollouts of the scripted expert
$RUN jobs/collect.sbatch expert_v2  --episodes 100
$RUN jobs/collect.sbatch expert_v2b --episodes 100 --seed-offset 100
```

## 3. Training

BC

```bash
$RUN jobs/kf_train.sbatch bc1 $D/kf_v2,$D/kf_v3 --epochs 2
$RUN jobs/kf_train.sbatch bc2 $D/kf_v2,$D/kf_v3,$D/kf_v4 --init-policy $R/<id>-kftrain-bc1/final --epochs 1 --lr 5e-5 --head-lr 3e-4
$RUN jobs/kf_train.sbatch bc3 $D/kf_v2,$D/kf_v3,$D/kf_v4 --init-policy $R/<id>-kftrain-bc2/final --epochs 2 --lr 3e-5 --head-lr 2e-4
$RUN jobs/kf_eval.sbatch  bc3 $R/<id>-kftrain-bc3/final
```

RL: GRPO with the DAPO update (final model, 20 + 20 updates)

```bash
$RUN jobs/kf_grpo.sbatch rl1 $R/<id>-kftrain-bc3/final $R/<id>-kfeval-bc3/eval_summary.json
$RUN jobs/kf_grpo.sbatch rl2 $R/<id>-kfgrpo-rl1/u0020  $R/<id>-kfgrpo-rl1/u0020/init_rates.json
```

RL: GRPO with the PEAR update (ablation)

```bash
$RUN jobs/kf_grpo.sbatch pear $R/<id>-kftrain-bc2/final $R/<id>-kfeval-bc2/eval_summary.json \
  --topk 0 --sample-temperature 0.5 --ppo-epochs 1 --minibatches 1 --lr 5e-6 --head-lr 5e-6 --groups-per-rank 2 --max-updates 100000 --hours 10
```

DAgger (step options; an ablation, not used in the final model)

```bash
E=$R/<id>-collect-expert_v2/expert_summary.json
$RUN jobs/bc.sbatch   v2 $D/expert_v2 --epochs 2
$RUN jobs/eval.sbatch r1 dagger $R/<id>-bc-v2/final $E --episodes 40 --seed-offset 300 --temperature 0.7 --beta 0.2
$RUN jobs/bc.sbatch   r2 $D/expert_v2b,$D/dagger-r1 --init-policy $R/<id>-bc-v2/final --epochs 1 --lr 5e-5 --readout-lr 1.5e-4
$RUN jobs/eval.sbatch r2 eval $R/<id>-bc-r2/final $E
$RUN jobs/grpo.sbatch r2 $R/<id>-bc-r2/final $R/<id>-eval-r2/eval_summary.json $E
```

## 4. Inference

```bash
$JEVBOT_ROOT/conda/bin/hf download AIGeeksGroup/JevBot --local-dir $JEVBOT_ROOT/weights
W=$JEVBOT_ROOT/weights/rl/2_40updates       # final JevBot; bc/3_1000demos_more_epochs is BC only

# RLBench-18, 25 episodes per task -> $R/<id>-kfeval-final/eval_summary.json
$RUN jobs/kf_eval.sbatch final $W
$RUN jobs/kf_eval.sbatch final_s100 $W --seed-offset 100    # also 200 and 300: the four evaluations of the paper

# simulation videos: one H.264 mp4 per successful episode
JEVBOT_RECORD_DIR=$JEVBOT_ROOT/videos $RUN jobs/kf_eval.sbatch video $W --tasks push_buttons,turn_tap --episodes 5

# step-option model of the DAgger ablation
$RUN jobs/eval.sbatch dagger eval $JEVBOT_ROOT/weights/dagger/2_dagger $R/<id>-collect-expert_v2/expert_summary.json
```
