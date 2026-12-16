#!/bin/bash
#SBATCH --job-name=belle2-lr-100
#SBATCH --account=m5392_g
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:40:00
#SBATCH --array=0-16%2
#SBATCH --output=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/%x-%A_%a.out
#SBATCH --error=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/%x-%A_%a.err

set -euo pipefail
configs=(/global/u1/x/xziyao/OmniBelle/lr_sweep_configs/epoch100/belle2_exact_a_lite_*.yaml)
if (( ${#configs[@]} != 17 )) || [[ ${SLURM_ARRAY_TASK_ID:-} == '' ]] ||
   (( SLURM_ARRAY_TASK_ID >= ${#configs[@]} )); then
  echo "Expected 17 configurations and array task 0..16" >&2
  exit 2
fi

config=${configs[$SLURM_ARRAY_TASK_ID]}
tag=${config##*/}
tag=${tag%.yaml}
base=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact
test -f "${base}/omnibelle_preprocessed/train/train.h5"
test -f "${base}/omnibelle_preprocessed/val/val.h5"
module load python
module load pytorch

if [[ $tag != belle2_exact_a_lite_finetune_lr4e-5_factor7p5 &&
      $tag != belle2_exact_a_lite_finetune_lr5e-5_factor6 ]]; then
  python -u /global/u1/x/xziyao/OmniBelle/prepare_belle_lr100.py stage "$tag"
fi

echo "Job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}: ${tag}"
echo "Ranks: ${SLURM_NTASKS}; GPUs per task: ${SLURM_GPUS_PER_TASK:-unknown}"
bash /global/u1/x/xziyao/OmniBelle/run_belle2_lr100.sh "$config"
