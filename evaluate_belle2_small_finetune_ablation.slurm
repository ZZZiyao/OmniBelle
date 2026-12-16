#!/bin/bash
#SBATCH --job-name=belle2-small-ft-eval
#SBATCH --account=m5392_g
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:25:00
#SBATCH --array=0-8%2
#SBATCH --output=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/%x-%A_%a.out
#SBATCH --error=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/%x-%A_%a.err

set -euo pipefail
tags=(
  belle2_exact_a_small_finetune_lr5e-5_factor6_k5
  belle2_exact_a_small_finetune_lr5e-5_factor6_int_off_k5
  belle2_exact_a_small_finetune_lr5e-5_factor6_local_int_off_k5
  belle2_exact_a_small_finetune_lr5e-5_factor6_k1
  belle2_exact_a_small_finetune_lr5e-5_factor6_k3
  belle2_exact_a_small_finetune_lr5e-5_factor6_k8
  belle2_exact_a_small_finetune_lr5e-5_factor6_k12
  belle2_exact_a_small_finetune_lr5e-5_factor6_k16
  belle2_exact_a_small_finetune_lr5e-5_factor6_k24
)
if [[ ${SLURM_ARRAY_TASK_ID:-} == '' ]] || (( SLURM_ARRAY_TASK_ID >= ${#tags[@]} )); then
  echo "Expected array task 0..8" >&2
  exit 2
fi
tag=${tags[$SLURM_ARRAY_TASK_ID]}
base=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact
checkpoint=${base}/small_finetune_ablation/${tag}/best_model_${tag}.pt
output=${base}/small_finetune_ablation_evaluation/${tag}
test -f "$checkpoint"
test -f "${base}/omnibelle_preprocessed/test/test.h5"
mkdir -p "$output"
module load python
bash /global/u1/x/xziyao/OmniBelle/run_belle2_omnilearned.sh evaluate \
  /global/u1/x/xziyao/OmniBelle/lr_sweep_configs/evaluate_belle2_exact_a_lite.yaml \
  --checkpoint-path "$checkpoint" --save-tag "$tag" --output_dir "$output"
