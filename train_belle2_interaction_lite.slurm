#!/bin/bash
#SBATCH --job-name=belle2-lite-int
#SBATCH --account=m5392_g
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:40:00
#SBATCH --array=0-1%2
#SBATCH --output=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/%x-%A_%a.out
#SBATCH --error=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/%x-%A_%a.err

set -euo pipefail
tags=(
  belle2_exact_a_lite_scratch_int_on_fresh100
  belle2_exact_a_lite_scratch_int_off_fresh100
)
if [[ ${SLURM_ARRAY_TASK_ID:-} == '' ]] || (( SLURM_ARRAY_TASK_ID >= ${#tags[@]} )); then
  echo "Expected array task 0..1" >&2
  exit 2
fi
tag=${tags[$SLURM_ARRAY_TASK_ID]}
config=/global/u1/x/xziyao/OmniBelle/lr_sweep_configs/interaction_ablation/${tag}.yaml
base=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact
test -f "$config"
test -f "${base}/omnibelle_preprocessed/train/train.h5"
test -f "${base}/omnibelle_preprocessed/val/val.h5"
module load python
echo "Job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}: ${tag}; ${SLURM_NTASKS} ranks"
bash /global/u1/x/xziyao/OmniBelle/run_belle2_omnilearned.sh train "$config"
