#!/bin/bash
#SBATCH --job-name=belle2-a-lite-lr
#SBATCH --account=m5392_g
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:15:00
#SBATCH --array=0-11%2
#SBATCH --output=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/%x-%A_%a.out
#SBATCH --error=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/%x-%A_%a.err

set -euo pipefail

configs=(
  belle2_exact_a_lite_scratch_lr1e-4.yaml
  belle2_exact_a_lite_scratch_lr3e-5.yaml
  belle2_exact_a_lite_scratch_lr1e-5.yaml
  belle2_exact_a_lite_finetune_lr1e-5_factor1.yaml
  belle2_exact_a_lite_finetune_lr1e-5_factor5.yaml
  belle2_exact_a_lite_finetune_lr1e-5_factor10.yaml
  belle2_exact_a_lite_finetune_lr3e-6_factor1.yaml
  belle2_exact_a_lite_finetune_lr3e-6_factor5.yaml
  belle2_exact_a_lite_finetune_lr3e-6_factor10.yaml
  belle2_exact_a_lite_finetune_lr1e-6_factor1.yaml
  belle2_exact_a_lite_finetune_lr1e-6_factor5.yaml
  belle2_exact_a_lite_finetune_lr1e-6_factor10.yaml
)

if [[ ${SLURM_ARRAY_TASK_ID:-} == '' ]] || (( SLURM_ARRAY_TASK_ID >= ${#configs[@]} )); then
  echo "Expected Slurm array task 0..11" >&2
  exit 2
fi

config=/global/u1/x/xziyao/OmniBelle/lr_sweep_configs/${configs[$SLURM_ARRAY_TASK_ID]}
test -f "$config"
test -f /pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/omnibelle_preprocessed/train/train.h5
test -f /pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/omnibelle_preprocessed/val/val.h5

module load python

echo "Job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}: ${configs[$SLURM_ARRAY_TASK_ID]}"
echo "Ranks: ${SLURM_NTASKS}; GPUs per task: ${SLURM_GPUS_PER_TASK:-unknown}"
bash /global/u1/x/xziyao/OmniBelle/run_belle2_omnilearned.sh train "$config"
