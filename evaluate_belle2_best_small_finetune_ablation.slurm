#!/bin/bash
#SBATCH --job-name=belle2-best-ft-eval
#SBATCH --account=m5392_g
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:25:00
#SBATCH --array=0-7%2
#SBATCH --output=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/%x-%A_%a.out
#SBATCH --error=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/%x-%A_%a.err

set -euo pipefail
root=/global/u1/x/xziyao/OmniBelle
base=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact
mapfile -t tags < "$root/lr_sweep_configs/small_finetune_best_ablation/tags.txt"
if (( ${#tags[@]} != 8 )) || [[ ${SLURM_ARRAY_TASK_ID:-} == '' ]] \
    || (( SLURM_ARRAY_TASK_ID >= ${#tags[@]} )); then
  echo "Expected eight configs and array task 0..7" >&2
  exit 2
fi
tag=${tags[$SLURM_ARRAY_TASK_ID]}
checkpoint=$base/small_finetune_best_ablation/$tag/best_model_${tag}.pt
output=$base/small_finetune_best_ablation_evaluation/$tag
test -f "$checkpoint"
test -f "$base/omnibelle_preprocessed/test/test.h5"
mkdir -p "$output"
module load python
bash "$root/run_belle2_omnilearned.sh" evaluate \
  "$root/lr_sweep_configs/evaluate_belle2_exact_a_lite.yaml" \
  --checkpoint-path "$checkpoint" --save-tag "$tag" --output_dir "$output"
