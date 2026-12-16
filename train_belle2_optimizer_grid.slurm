#!/bin/bash
#SBATCH --job-name=belle2-opt40
#SBATCH --account=m5392_g
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/%x-%A_%a.out
#SBATCH --error=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/%x-%A_%a.err

set -euo pipefail
root=/global/u1/x/xziyao/OmniBelle
work=${1:?Pass the prepared grid work directory}
stage=${2:-grid}
module load pytorch
export PYTHONPATH="$root:$work/OmniLearned/src:${PYTHONPATH:-}"
export HDF5_USE_FILE_LOCKING=FALSE NCCL_NET_GDR_LEVEL=PHB OMP_NUM_THREADS=1
export MASTER_ADDR
step_placement=()
if [[ -n ${BELLE_GRID_STEP_NODE:-} ]]; then
    MASTER_ADDR=$BELLE_GRID_STEP_NODE
    step_placement=(--exact --nodes=1 --nodelist="$BELLE_GRID_STEP_NODE")
else
    MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
fi
export MASTER_PORT=29500

if [[ $stage == grid || $stage == validate ]]; then
    mapfile -t tags < "$work/tags.txt"
    name=${tags[SLURM_ARRAY_TASK_ID]}
elif [[ $stage == warmup ]]; then
    routes=(scratch finetune)
    name=$(python "$root/belle2_optimizer_grid.py" warmup "$work" "${routes[SLURM_ARRAY_TASK_ID]}")
elif [[ $stage == interaction || $stage == interaction-both || $stage == kscan ]]; then
    name=$(python "$root/belle2_optimizer_grid.py" "$stage" "$work" "$SLURM_ARRAY_TASK_ID")
    [[ -n $name ]] || exit 0
elif [[ $stage == xy-distance ]]; then
    name=$(python "$root/prepare_belle2_xy_interaction.py" "$work" "$SLURM_ARRAY_TASK_ID")
    [[ -n $name ]] || exit 0
    [[ ! -s $work/runs/$name/validation.json ]] || exit 0
else
    echo "Unknown stage $stage" >&2
    exit 2
fi

echo "Grid config: $name"
run_ranks() {
    srun -l -u --kill-on-bad-exit=1 "${step_placement[@]}" --ntasks=4 --gpus-per-task=1 \
      --cpu-bind=cores --gpu-bind=none bash -c '
      export RANK=$SLURM_PROCID WORLD_RANK=$SLURM_PROCID
      export LOCAL_RANK=$SLURM_LOCALID WORLD_SIZE=$SLURM_NTASKS
      exec "$@"
    ' bash "$@"
}

config=$work/configs/$name.yaml
score_options=()
historical_checkpoint=
if [[ $stage == interaction-both || $stage == kscan ]]; then
    if [[ -s $work/runs/$name/validation.json ]]; then
        exit 0
    fi
    historical_checkpoint=$(python "$root/belle2_optimizer_grid.py" historical-interaction "$work" "$name")
fi
if [[ $stage == validate ]]; then
    historical_checkpoint=${3:?Pass a saved checkpoint to evaluate}
fi
if [[ -n $historical_checkpoint ]]; then
    checkpoint=$historical_checkpoint
    test -r "$checkpoint"
    echo "Evaluating saved checkpoint: $checkpoint"
    mkdir -p "$work/runs/$name"
    score_options=(--checkpoint "$checkpoint")
else
    checkpoint="$work/runs/$name/best_model_${name}.pt"
    history="$work/runs/$name/training_${name}.json"
    if [[ -s $checkpoint && -s $history ]] && python - "$config" "$history" <<'PY'
import json
import sys
from pathlib import Path
import yaml

config = yaml.safe_load(Path(sys.argv[1]).read_text())
history = json.loads(Path(sys.argv[2]).read_text())
last_epoch = history.get("first_recorded_epoch", 1) - 1 + len(history["val_loss"])
sys.exit(last_epoch != config["epoch"])
PY
    then
        echo "Training already complete, evaluating saved checkpoint: $checkpoint"
    else
        run_ranks python -u "$root/belle2_lr100_cli.py" train --config "$config"
    fi
fi
run_ranks python -u "$root/belle2_validation_cli.py" evaluate \
    --config "$root/lr_sweep_configs/evaluate_belle2_exact_a_lite.yaml" \
    --checkpoint-path "$checkpoint" \
    --save-tag "$name" --output_dir "$work/predictions/$name"
python "$root/belle2_optimizer_grid.py" score "$work" "$name" "${score_options[@]}"
