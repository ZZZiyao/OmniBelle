#!/bin/bash
#SBATCH --job-name=belle2-small-ft-lr
#SBATCH --account=m5392_g
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00
#SBATCH --array=0-9%2
#SBATCH --output=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/%x-%A_%a.out
#SBATCH --error=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/%x-%A_%a.err

set -euo pipefail
root=/global/u1/x/xziyao/OmniBelle
base=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact
mapfile -t tags < "$root/lr_sweep_configs/small_finetune_lr_sweep/tags.txt"
if (( ${#tags[@]} != 10 )) || [[ ${SLURM_ARRAY_TASK_ID:-} == '' ]] \
    || (( SLURM_ARRAY_TASK_ID >= ${#tags[@]} )); then
  echo "Expected ten configs and array task 0..9" >&2
  exit 2
fi
tag=${tags[$SLURM_ARRAY_TASK_ID]}
config=$root/lr_sweep_configs/small_finetune_lr_sweep/${tag}.yaml
test -f "$config"
test -f "$base/omnibelle_preprocessed/train/train.h5"
test -f "$base/omnibelle_preprocessed/val/val.h5"
test -f /pscratch/sd/x/xziyao/omnilearned_checkpoints/best_model_pretrain_s.pt
module load python
echo "Job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}: ${tag}; ${SLURM_NTASKS} ranks"
bash "$root/run_belle2_omnilearned.sh" train "$config"
